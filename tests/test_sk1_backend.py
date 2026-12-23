"""Tests for the hand-written gfx1201 attention kernels, through the public `sageattn` API.

On gfx1201, head_dim 128 calls are served by the prebuilt kernels by default: first by the int8 Q·K +
int8 P·V kernels (fp16 and bf16, with their own HIP prologue), then, for a call those do not take, by the
int8 Q·K kernel (fp16) or the bf16 fp8 kernel, with K and V quantized by the prebuilt HIP prologue. These
tests check accuracy against fp32 SDPA, edge lengths, large V values, that NHD, HND and fused-QKV
inputs give the same bits, the prologue, the environment switches and the fallback. They are
skipped when there is no gfx1201 GPU or no HIP runtime.
"""
import os
import subprocess
import sys
import textwrap

import pytest
import torch
import torch.nn.functional as F


def _have_gfx1201():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
    return arch.split(":", 1)[0] == "gfx1201"


pytestmark = pytest.mark.skipif(not _have_gfx1201(), reason="needs a gfx1201 GPU and a HIP runtime")

# Relative RMS error of the quantized paths against fp32 SDPA on N(0,1) inputs is about 0.03 to 0.055.
MAX_REL_RMS = 0.08

HEAD_DIM = 128
DTYPES = [torch.float16, torch.bfloat16]


def _sageattn():
    from sageattention import sageattn
    return sageattn


def _rand_qkv(b, h, n, seed=0, layout="HND", dtype=torch.float16, head_dim=HEAD_DIM):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (b, h, n, head_dim) if layout == "HND" else (b, n, h, head_dim)
    return [torch.randn(shape, device="cuda", dtype=dtype, generator=g) for _ in range(3)]


def _rel_rms(out, ref):
    out = out.float()
    return ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


def _reference(q, k, v, causal):
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)


def _run_fresh(code, **env):
    # The SAGEATTN_* switches are read at import time, so these checks need a fresh interpreter.
    res = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=dict(os.environ, **env),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return [l for l in res.stdout.splitlines() if l.startswith("RESULT ")][-1].split()[1:]


@pytest.mark.parametrize("dtype", DTYPES)
def test_hnd_matches_sdpa(dtype):
    q, k, v = _rand_qkv(1, 8, 512, dtype=dtype)
    out = _sageattn()(q, k, v, tensor_layout="HND")
    assert out.dtype == dtype and out.shape == q.shape
    assert torch.isfinite(out).all()
    assert _rel_rms(out, _reference(q, k, v, False)) < MAX_REL_RMS


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 15, 63, 64, 65, 127, 129, 300, 1000])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("smooth_k", [True, False])
def test_edge_lengths(n, causal, smooth_k, dtype):
    q, k, v = _rand_qkv(1, 2, n, seed=n, dtype=dtype)
    out = _sageattn()(q, k, v, tensor_layout="HND", is_causal=causal, smooth_k=smooth_k)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    assert _rel_rms(out, _reference(q, k, v, causal)) < MAX_REL_RMS


@pytest.mark.parametrize("dtype", DTYPES)
def test_large_v_outlier_stays_finite(dtype):
    # All queries are identical and one key is aligned with them, so that key gets almost all of
    # the softmax weight. Its V row has |V| = 20000, far above the e4m3 maximum of 448. A kernel
    # that folds p * amax_v into the fp8 conversion without a clamp overflows here.
    n, outlier = 1024, 300
    q, k, v = _rand_qkv(1, 2, n, seed=1, dtype=dtype)
    q[:] = q[:, :, :1]
    k[:, :, outlier] = 4 * q[:, :, 0]
    v[:, :, outlier] = 20000.0
    out = _sageattn()(q, k, v, tensor_layout="HND")
    assert (~torch.isfinite(out)).sum().item() == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("which", ["q", "k", "v"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("i8pv, head_dim", [(True, 128), (False, 128), (True, 64)])
def test_non_finite_input_is_not_hidden(dtype, which, bad, i8pv, head_dim):
    # Under SDPA a bad Q element makes its query row non-finite, a bad V element its channel, and a bad K element
    # every row of the head (NaN) or the rows that score it +inf (inf). Quantising the element to a finite int8 or
    # fp8 value must not turn that into plausible output; the other heads stay finite.
    q, k, v = _rand_qkv(1, 8, 512, seed=3, dtype=dtype, head_dim=head_dim)
    dict(q=q, k=k, v=v)[which][0, 0, 9, 3] = bad
    out = _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=i8pv)
    if which == "k":
        assert not out[0, 0].isfinite().all()
    else:
        assert not {"q": out[0, 0, 9], "v": out[0, 0, :, 3]}[which].isfinite().any()
    assert out[0, 1:].isfinite().all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_fallback_error_does_not_grow_as_v_shrinks(dtype):
    # The fp8 P fold is scaled by the largest key's V scale, so small V does not fall into e4m3 subnormals.
    q, k, v = _rand_qkv(1, 8, 1024, seed=4, dtype=dtype)
    small = (v.float() * 0.01).to(dtype)
    err = [_rel_rms(_sageattn()(q, k, x, tensor_layout="HND", sk1_i8pv=False), _reference(q, k, x, False))
           for x in (v, small)]
    assert err[1] < 1.1 * err[0]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_nhd_equals_hnd_bitwise(causal, dtype):
    n = 300
    q, k, v = _rand_qkv(2, 4, n, seed=3, dtype=dtype)
    out_hnd = _sageattn()(q, k, v, tensor_layout="HND", is_causal=causal)
    qn, kn, vn = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    out_nhd = _sageattn()(qn, kn, vn, tensor_layout="NHD", is_causal=causal)
    assert out_nhd.shape == (2, n, 4, HEAD_DIM)
    assert torch.equal(out_nhd.transpose(1, 2), out_hnd)


def test_int8_is_the_fp16_default():
    # The default fp16 path computes Q·K in int8, so it differs from the fp8 kernel and should be at
    # least as close to the fp32 reference.
    q, k, v = _rand_qkv(1, 8, 1024, seed=5)
    ref = _reference(q, k, v, False)
    out_int8 = _sageattn()(q, k, v, tensor_layout="HND")
    out_fp8 = _sageattn()(q, k, v, tensor_layout="HND", sk1_int8=False)
    assert not torch.equal(out_int8, out_fp8)
    assert _rel_rms(out_int8, ref) <= 1.05 * _rel_rms(out_fp8, ref)


def test_short_calls_go_to_sdpa():
    # Below 3 * 2^30 multiply-adds (B*H*Nq*Nk*D), or with few query rows, a call is PyTorch's SDPA, bit for bit; other
    # calls stay on the kernels.
    code = """
        import torch
        import torch.nn.functional as F
        from sageattention import sageattn
        g = torch.Generator(device="cuda").manual_seed(0)
        r = lambda *s: torch.randn(*s, device="cuda", dtype=torch.float16, generator=g)
        q, k, v = r(2, 10, 1024, 64), r(2, 10, 77, 64), r(2, 10, 77, 64)
        cross = torch.equal(sageattn(q, k, v), F.scaled_dot_product_attention(q, k, v))
        q, k, v = r(1, 300, 8, 128), r(1, 300, 2, 128), r(1, 300, 2, 128)
        out = sageattn(q, k, v, tensor_layout="NHD", is_causal=True, sm_scale=0.1)
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
                                             scale=0.1, enable_gqa=True)
        nhd = out.is_contiguous() and torch.equal(out, ref.transpose(1, 2))
        q, k, v = r(1, 23, 1024, 128), r(1, 23, 1024, 128), r(1, 23, 1024, 128)
        below = torch.equal(sageattn(q, k, v), F.scaled_dot_product_attention(q, k, v))
        q, k, v = r(1, 24, 1024, 128), r(1, 24, 1024, 128), r(1, 24, 1024, 128)
        at_bar = torch.equal(sageattn(q, k, v), F.scaled_dot_product_attention(q, k, v))
        q, k, v = r(2, 20, 1024, 64), r(2, 20, 1024, 64), r(2, 20, 1024, 64)
        d64 = torch.equal(sageattn(q, k, v), F.scaled_dot_product_attention(q, k, v))
        q, k, v = r(1, 12, 2048, 64), r(1, 12, 2048, 64), r(1, 12, 2048, 64)
        d64_at_bar = torch.equal(sageattn(q, k, v), F.scaled_dot_product_attention(q, k, v))
        # above the bar with few query rows: SDPA below SDPA_ROWS, the kernels from there
        from sageattention.core import SDPA_ROWS
        rows = []
        for nq in (SDPA_ROWS[0] - 1, SDPA_ROWS[0]):
            q, k, v = r(1, 48, nq, 128), r(1, 48, 6000, 128), r(1, 48, 6000, 128)
            rows.append(torch.equal(sageattn(q, k, v), F.scaled_dot_product_attention(q, k, v)))
        m = torch.rand(SDPA_ROWS[1] - 1, 6000, device="cuda") > 0.2
        q = r(1, 48, SDPA_ROWS[1] - 1, 128)
        rows.append(torch.equal(sageattn(q, k, v, attn_mask=m), F.scaled_dot_product_attention(q, k, v, attn_mask=m)))
        print("RESULT", cross, nhd, below, at_bar, d64, d64_at_bar, *rows)
    """
    assert _run_fresh(code, SAGEATTN_SDPA_SHORT="1") == ["True", "True", "True", "False", "True", "False", "True", "False", "True"]
    assert _run_fresh(code, SAGEATTN_SDPA_SHORT="0") == ["False"] * 9


def test_int8_switch_off_gives_the_fp8_kernel():
    code = """
        import torch
        from sageattention import sageattn
        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = [torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.float16, generator=g)
                   for _ in range(3)]
        print("RESULT", torch.equal(sageattn(q, k, v), sageattn(q, k, v, sk1_int8=False)))
    """
    assert _run_fresh(code, SAGEATTN_SK1_INT8="0") == ["True"]


@pytest.mark.parametrize("env", [{"SAGEATTN_SK1_BACKEND": "0"}, {"SAGEATTN_SK1_BF16": "0"}])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_switched_off_still_works(env, dtype):
    code = """
        import torch
        import torch.nn.functional as F
        from sageattention import sageattn
        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = [torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.%s, generator=g)
                   for _ in range(3)]
        out = sageattn(q, k, v, tensor_layout="HND")
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        rel = ((out.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print("RESULT", bool(torch.isfinite(out).all()), rel)
    """ % dtype
    finite, rel = _run_fresh(code, **env)
    assert finite == "True"
    assert float(rel) < MAX_REL_RMS


# head_dim 64 on the int8 P.V objects: relative error about 0.010-0.015 on N(0,1) inputs, where PR #368's path has
# 0.031-0.039.
MAX_REL_RMS_D64 = 0.025


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [65, 100, 129, 300, 1000])
@pytest.mark.parametrize("causal", [False, True])
def test_head_dim_64_is_served_and_accurate(dtype, n, causal):
    from sageattention.sk1_backend import try_sk1_t1
    q, k, v = _rand_qkv(2, 4, n, seed=7, dtype=dtype, head_dim=64)
    out, reason = try_sk1_t1(q, k, v, tensor_layout="HND", is_causal=causal)
    assert out is not None, reason
    assert out.shape == q.shape and out.dtype == dtype
    assert _rel_rms(out, _reference(q, k, v, causal)) < MAX_REL_RMS_D64
    nhd = _sageattn()(*(t.transpose(1, 2).contiguous() for t in (q, k, v)), tensor_layout="NHD", is_causal=causal)
    assert torch.equal(nhd.transpose(1, 2), out)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", ["dominant_channel", "outlier_keys"])
def test_head_dim_64_unrotated_and_per_token_tiles(dtype, case):
    # a dominant K channel turns the head's rotation off, outlier keys give per-token K scales (the mixed object)
    q, k, v = _rand_qkv(1, 8, 2048, seed=8, dtype=dtype, head_dim=64)
    if case == "dominant_channel":
        k[..., 3] *= 30
    else:
        k[:, :, ::97] *= 12
    ref = _reference(q, k, v, False)
    err = _rel_rms(_sageattn()(q, k, v, tensor_layout="HND"), ref)
    assert err <= _rel_rms(_sageattn()(q, k, v, tensor_layout="HND", sk1_backend=False), ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("smooth_k", [True, False])
def test_fused_qkv_views_served_bitwise(dtype, smooth_k):
    # MiniMax-H3 style: one (N, 3*H*D) projection split into q, k and v, each viewed as (1, H, N, D),
    # so a row's stride is three heads wide. Served, and the same bits as the data made contiguous.
    from sageattention.sk1_backend import try_sk1_t1
    n, heads = 1000, 4
    g = torch.Generator(device="cuda").manual_seed(11)
    qkv = torch.randn(n, 3 * heads * HEAD_DIM, device="cuda", dtype=dtype, generator=g)
    q, k, v = (t.view(n, heads, HEAD_DIM).transpose(0, 1).unsqueeze(0)
               for t in qkv.split(heads * HEAD_DIM, dim=-1))
    out, reason = try_sk1_t1(q, k, v, tensor_layout="HND", smooth_k=smooth_k)
    assert out is not None, reason
    ref, _ = try_sk1_t1(q.contiguous(), k.contiguous(), v.contiguous(), tensor_layout="HND",
                        smooth_k=smooth_k)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("i8pv", [True, False])
def test_single_batch_view_with_a_batch_stride_past_int32_is_served(dtype, i8pv):
    # A (1, H, N, D) view into a fused QKV buffer of more than 2**31 elements (MiniMax-H3 past ~99,900 tokens) has a
    # batch stride past int32 that never moves an address. Served, with the bits of the same view whose batch stride
    # is short; i8pv=False covers the older objects.
    from sageattention.sk1_backend import try_sk1_t1
    n, heads = 1000, 4
    rs = 3 * heads * HEAD_DIM
    g = torch.Generator(device="cuda").manual_seed(13)
    buf = torch.randn(n * rs, device="cuda", dtype=dtype, generator=g)

    def views(bstride):
        return [buf.as_strided((1, heads, n, HEAD_DIM), (bstride, HEAD_DIM, rs, 1), i * heads * HEAD_DIM)
                for i in range(3)]

    out, reason = try_sk1_t1(*views(2 ** 31 + 2 ** 12), tensor_layout="HND", i8pv=i8pv)
    assert out is not None, reason
    ref, _ = try_sk1_t1(*views(n * rs), tensor_layout="HND", i8pv=i8pv)
    assert torch.equal(out, ref)


def test_strides_past_int32_on_longer_dims_are_still_refused():
    from sageattention.sk1_backend.sk1_loader import strided_view_reason
    t = torch.empty_strided((2, 4, 64, HEAD_DIM), (2 ** 31 + 8, 64 * HEAD_DIM, HEAD_DIM, 1), device="meta")
    assert strided_view_reason(t) == "stride_int32"


def test_triton_prologue_is_kept_from_offsets_past_int32():
    # the Triton prologues form 32-bit element offsets; MiniMax-H3's fused K at 100,000 tokens reaches past that
    from sageattention.sk1_backend import _check_triton_offsets
    rs = 3 * 56 * HEAD_DIM
    k = torch.empty_strided((1, 56, 100000, HEAD_DIM), (2 ** 33, HEAD_DIM, rs, 1), device="meta")
    with pytest.raises(RuntimeError, match="Triton"):
        _check_triton_offsets(k, k, 100032)
    k = torch.empty_strided((1, 56, 99000, HEAD_DIM), (2 ** 33, HEAD_DIM, rs, 1), device="meta")
    _check_triton_offsets(k, k, 99008)


@pytest.mark.skipif(os.environ.get("SAGEATTN_SK1_PROLOGUE", "") not in ("", "hip"),
                    reason="SAGEATTN_SK1_PROLOGUE selects another prologue")
def test_hip_prologue_is_the_default():
    from sageattention import sk1_backend as sk1
    assert sk1.SK1_PROLOGUE == "hip"
    hp = sk1._hip_prologue()
    assert hp is not None
    before = hp.n_calls
    q, k, v = _rand_qkv(1, 8, 512, seed=21)
    _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=False)
    assert hp.n_calls > before


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [128, 64])
def test_smooth_k_is_always_on(dtype, head_dim):
    # Stock ComfyUI passes smooth_k=False. Smoothing is exact, so it is applied anyway: the same bits
    # as smooth_k=True, on the kernels here and on PR #368's path (head_dim 64), and keys that share
    # one large direction stay accurate.
    q, k, v = _rand_qkv(1, 8, 1000, seed=5, dtype=dtype, head_dim=head_dim)
    k = k + 8 * torch.randn(1, 1, 1, head_dim, device="cuda", dtype=dtype)
    k_before = k.clone()
    off = _sageattn()(q, k, v, tensor_layout="HND", smooth_k=False)
    assert torch.equal(off, _sageattn()(q, k, v, tensor_layout="HND", smooth_k=True))
    assert torch.equal(k, k_before)
    assert _rel_rms(off, _reference(q, k, v, False)) < MAX_REL_RMS


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_triton_prologue_gives_the_same_bits_without_smooth_k(dtype):
    pytest.importorskip("triton")
    code = """
        import hashlib, torch
        from sageattention.sk1_backend import try_sk1_t1
        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = [torch.randn(1, 8, 777, 128, device="cuda", dtype=torch.%s, generator=g)
                   for _ in range(3)]
        out, reason = try_sk1_t1(q, k, v, tensor_layout="HND", smooth_k=False, i8pv=False)
        assert out is not None, reason
        print("RESULT", hashlib.sha256(out.float().cpu().numpy().tobytes()).hexdigest())
    """ % dtype
    assert _run_fresh(code, SAGEATTN_SK1_PROLOGUE="hip") == _run_fresh(code, SAGEATTN_SK1_PROLOGUE="triton")


@pytest.mark.parametrize("dtype", DTYPES)
def test_triton_prologue_stays_close_with_smooth_k(dtype, monkeypatch):
    # The HIP prologue takes the K mean in fp64, the Triton one in fp32 tiles, so with smooth_k the bits differ. On
    # the 18 real captures the two outputs are at most 2.3e-4 apart and equally accurate.
    pytest.importorskip("triton")
    import sageattention.sk1_backend as sk1
    q, k, v = _rand_qkv(1, 8, 777, seed=6, dtype=dtype)
    k = k + 8 * torch.randn(1, 1, 1, HEAD_DIM, device="cuda", dtype=dtype)
    hip, reason = sk1.try_sk1_t1(q, k, v, tensor_layout="HND", smooth_k=True, i8pv=False)
    assert hip is not None, reason
    monkeypatch.setitem(sk1._HIP_PS, (sk1._arch_now(), torch.cuda.current_device()), None)
    triton, reason = sk1.try_sk1_t1(q, k, v, tensor_layout="HND", smooth_k=True, i8pv=False)
    assert triton is not None, reason
    assert _rel_rms(triton, hip.float()) < 1e-3


def test_default_path_compiles_no_triton_kernel(tmp_path):
    # The HIP prologue needs no compiler at run time: a fresh process with an empty Triton cache
    # serves fp16 and bf16, with and without smooth_k, and leaves the cache empty.
    code = """
        import torch
        from sageattention import sageattn
        for dt in (torch.float16, torch.bfloat16):
            for sk in (True, False):
                g = torch.Generator(device="cuda").manual_seed(0)
                q, k, v = [torch.randn(1, 8, 512, 128, device="cuda", dtype=dt, generator=g)
                           for _ in range(3)]
                sageattn(q, k, v, tensor_layout="HND", smooth_k=sk)
        torch.cuda.synchronize()
        print("RESULT ok")
    """
    cache = tmp_path / "triton_cache"
    cache.mkdir()
    assert _run_fresh(code, TRITON_CACHE_DIR=str(cache), SAGEATTN_SK1_PROLOGUE="hip") == ["ok"]
    assert not any(cache.iterdir())


def test_gfx1200_switch_does_nothing_on_this_card():
    # The device picks its own builds; the switch only permits gfx1200, so on gfx1201 it is a no-op.
    code = """
        import hashlib, torch
        from sageattention import sageattn
        from sageattention.sk1_backend import try_sk1_t1
        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = [torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.float16, generator=g)
                   for _ in range(3)]
        served = try_sk1_t1(q, k, v, tensor_layout="HND")[0] is not None
        out = sageattn(q, k, v, tensor_layout="HND")
        print("RESULT", served, hashlib.sha256(out.float().cpu().numpy().tobytes()).hexdigest())
    """
    on = _run_fresh(code, SAGEATTN_SK1_GFX1200="1")
    assert on[0] == "True"
    assert on == _run_fresh(code, SAGEATTN_SK1_GFX1200="0")


def test_default_path_does_not_import_triton():
    # Importing Triton costs ~0.3 s where its AMD backend finds `rocm-sdk` on PATH, so the default
    # (HIP prologue) path must not import it at all.
    code = """
        import sys, torch
        from sageattention import sageattn
        for dt in (torch.float16, torch.bfloat16):
            q, k, v = [torch.randn(1, 8, 512, 128, device="cuda", dtype=dt) for _ in range(3)]
            sageattn(q, k, v, tensor_layout="HND")
            sageattn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), tensor_layout="NHD")
        torch.cuda.synchronize()
        print("RESULT", "triton" in sys.modules)
    """
    assert _run_fresh(code, SAGEATTN_SK1_PROLOGUE="hip") == ["False"]


# ---- the int8 Q.K + int8 P.V objects (attn_i8pv_*), served first for head_dim 128 ----

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_i8pv_serves_the_default_call(causal, dtype):
    q, k, v = _rand_qkv(1, 8, 1000, seed=3, dtype=dtype)
    sa = _sageattn()
    out = sa(q, k, v, tensor_layout="HND", is_causal=causal)
    assert torch.equal(out, sa(q, k, v, tensor_layout="HND", is_causal=causal, sk1_i8pv=True))
    assert not torch.equal(out, sa(q, k, v, tensor_layout="HND", is_causal=causal, sk1_i8pv=False))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_i8pv_is_more_accurate_than_fp8_pv(causal, dtype):
    # half the heads get a few extreme keys, so both the group-K and the per-token-K object serve the call
    q, k, v = _rand_qkv(1, 8, 2048, seed=5, dtype=dtype)
    k[:, :4, ::97] *= 25
    ref = _reference(q, k, v, causal)
    sa = _sageattn()
    new = sa(q, k, v, tensor_layout="HND", is_causal=causal)
    old = sa(q, k, v, tensor_layout="HND", is_causal=causal, sk1_i8pv=False)
    assert torch.isfinite(new).all()
    assert _rel_rms(new, ref) < 0.8 * _rel_rms(old, ref)


@pytest.mark.parametrize("n, scale, head_dim", [(100, None, 128), (1000, -0.05, 128), (60, None, 64), (60, None, 72), (250, None, 256)])
def test_i8pv_refusals_fall_back(n, scale, head_dim):
    # too few tokens for the prologue's per-head row (129 at head_dim 128, 65 at 64 to 96, 257 at 256) and a negative scale go to the previous objects
    q, k, v = _rand_qkv(1, 4, n, seed=7, head_dim=head_dim)
    sa = _sageattn()
    out = sa(q, k, v, tensor_layout="HND", sm_scale=scale)
    assert torch.equal(out, sa(q, k, v, tensor_layout="HND", sm_scale=scale, sk1_i8pv=False))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [24, 32, 40, 48, 56, 72, 80, 88, 96, 112, 160, 176, 192, 224, 256])
def test_i8pv_serves_every_head_dim(head_dim, dtype):
    # sizes without their own objects are zero-padded to the next one; sk1_i8pv=True raises if the call is not served
    g = torch.Generator(device="cuda").manual_seed(head_dim)
    q, k, v = (torch.randn(2, 3, 700, head_dim, device="cuda", dtype=dtype, generator=g) for _ in range(3))
    sa = _sageattn()
    for causal, nq in ((False, 700), (True, 700), (False, 130)):
        ref = F.scaled_dot_product_attention(q[:, :, :nq].double(), k.double(), v.double(), is_causal=causal)
        out = sa(q[:, :, :nq].contiguous(), k, v, tensor_layout="HND", is_causal=causal, sk1_i8pv=True)
        assert out.shape == ref.shape and out.dtype == dtype
        err = float((out.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        assert err < 0.018, (causal, nq, err)
        nhd = sa(*(t.transpose(1, 2).contiguous() for t in (q[:, :, :nq], k, v)), tensor_layout="NHD", is_causal=causal,
                 sk1_i8pv=True)
        assert torch.equal(nhd.transpose(1, 2), out)


@pytest.mark.parametrize("head_dim", [40, 48, 72, 80, 88, 96, 160, 256])
def test_i8pv_every_head_dim_keeps_a_nan_and_an_outlier_key(head_dim):
    g = torch.Generator(device="cuda").manual_seed(head_dim)
    q, k, v = (torch.randn(1, 4, 600, head_dim, device="cuda", dtype=torch.float16, generator=g) for _ in range(3))
    k[0, 1, 37] *= 100       # a key far above its 15 neighbours: that tile takes per-token scales
    q[0, 2, 5, 3] = float("nan")
    k[0, 3, 7, head_dim - 1] = float("nan")
    out = _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=True)
    ref = F.scaled_dot_product_attention(q[:, :2].double(), k[:, :2].double(), v[:, :2].double())
    assert out[0, 2, 5].isnan().all() and out[0, 3].isnan().all()
    assert out[0, :2].isfinite().all() and out[0, 2, :5].isfinite().all() and out[0, 2, 6:].isfinite().all()
    err = (out[0, :2].double() - ref[0]).pow(2).mean((1, 2)).sqrt() / ref[0].pow(2).mean((1, 2)).sqrt()
    assert float(err[0]) < 0.018 and float(err[1]) < 0.06   # one key owns most of head 1's rows: comfy-kitchen gets 0.02-0.05 there


@pytest.mark.parametrize("head_dim", [32, 40, 48])
def test_i8pv_narrow_heads_take_any_number_of_keys(head_dim):
    q = torch.randn(1, 4, 300, head_dim, device="cuda", dtype=torch.float16)
    for nk in (1, 2, 17, 63, 65):
        k, v = (torch.randn(1, 4, nk, head_dim, device="cuda", dtype=torch.float16) for _ in range(2))
        ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
        out = _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=True)
        assert float((out.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()) < 0.018, nk


def _attention_masks(b, h, nq, nk, dtype, g):
    """(name, mask) for every kind of mask the int8 P.V path takes."""
    inf, some = float("-inf"), torch.rand(b, h, nq, nk, device="cuda", generator=g) > 0.6
    some[..., -1] = True         # no row without a key
    keys = (torch.arange(nk, device="cuda") < nk - 37)[None, None, None]
    low = torch.finfo(dtype).min
    yield "keys", keys
    yield "keys, stride 0", keys.expand(b, 1, nq, nk)
    yield "keys, lowest float", torch.zeros(1, 1, 1, nk, device="cuda", dtype=dtype).masked_fill(~keys, low)
    yield "dense", some[:1, :1]
    yield "per head", some
    yield "per head, -inf", torch.zeros(b, h, nq, nk, device="cuda", dtype=dtype).masked_fill(~some, inf)
    yield "2-D tril", torch.ones(nq, nk, dtype=torch.bool, device="cuda").tril(3)
    bias = torch.randn(b, 1, nq, nk, device="cuda", generator=g)
    yield "bias", bias.to(dtype)
    yield "bias and -inf", bias.to(dtype).masked_fill(~some[:, :1], inf)
    yield "bias over the keys, fp32", bias[:1, :, :1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [40, 56, 64, 96, 128, 160, 256])
@pytest.mark.parametrize("nq, nk", [(700, 700), (150, 1217), (1290, 321)])
def test_i8pv_attention_masks(nq, nk, head_dim, dtype):
    g = torch.Generator(device="cuda").manual_seed(head_dim + nq)
    q = torch.randn(2, 3, nq, head_dim, device="cuda", dtype=dtype, generator=g)
    k, v = (torch.randn(2, 3, nk, head_dim, device="cuda", dtype=dtype, generator=g) for _ in range(2))
    k[:, 0, ::97] *= 8           # tiles with per-token scales in one head
    sa = _sageattn()
    nhd = [t.transpose(1, 2).contiguous() for t in (q, k, v)]
    for name, m in _attention_masks(2, 3, nq, nk, dtype, g):
        ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=m if m.dtype == torch.bool else m.double())
        out = sa(q, k, v, tensor_layout="HND", attn_mask=m, sk1_i8pv=True)
        assert out.shape == ref.shape and out.dtype == dtype
        assert float((out.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()) < 0.04, name
        assert torch.equal(sa(*nhd, tensor_layout="NHD", attn_mask=m, sk1_i8pv=True).transpose(1, 2), out), name


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_i8pv_a_mask_that_hides_nothing_changes_nothing(head_dim, dtype):
    q, k, v = _rand_qkv(2, 4, 1000, seed=3, dtype=dtype, head_dim=head_dim)
    k[:, 1, ::50] *= 9
    sa = _sageattn()
    out = sa(q, k, v, tensor_layout="HND", sk1_i8pv=True)
    for m in (torch.ones(1, 1, 1000, 1000, dtype=torch.bool, device="cuda"), torch.zeros(1000, device="cuda", dtype=dtype)):
        assert torch.equal(sa(q, k, v, tensor_layout="HND", attn_mask=m, sk1_i8pv=True), out)


def test_i8pv_hidden_keys_and_rows_without_a_key():
    # a hidden key takes no part in the attention, and a row that sees no key is 0, as under SDPA
    q, k, v = _rand_qkv(1, 4, 900, seed=4)
    m = torch.ones(1, 1, 900, 900, dtype=torch.bool, device="cuda")
    m[..., 300:500] = False
    m[..., 17, :] = False
    sa = _sageattn()
    out = sa(q, k, v, tensor_layout="HND", attn_mask=m, sk1_i8pv=True)
    keep = torch.cat([torch.arange(300), torch.arange(500, 900)]).cuda()
    ref = F.scaled_dot_product_attention(q.double(), k[:, :, keep].double(), v[:, :, keep].double())
    rows = torch.arange(900, device="cuda") != 17
    assert _rel_rms(out[:, :, rows], ref[:, :, rows]) < 0.03
    assert not out[:, :, 17].any() and not F.scaled_dot_product_attention(q, k, v, attn_mask=m)[:, :, 17].any()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_i8pv_mask_low_scores_after_a_hidden_tile(dtype, head_dim):
    # every other row sees no key of the first tile and only low scores after it: its frame has to start at the first tile
    # it sees, not at 0 (softmax does not change with the bias, so neither may the error)
    q, k, v = _rand_qkv(1, 8, 1000, seed=6, dtype=dtype, head_dim=head_dim)
    ref = None
    for bias in (0.0, -60.0, -200.0, -5000.0):
        m = torch.full((1000, 1000), bias, device="cuda", dtype=dtype)
        m[1::2, :64] = float("-inf")
        if ref is None:
            ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=m.double())
        out = _sageattn()(q, k, v, tensor_layout="HND", attn_mask=m, sk1_i8pv=True)
        assert _rel_rms(out[:, :, 1::2], ref[:, :, 1::2]) < 0.03 and _rel_rms(out[:, :, ::2], ref[:, :, ::2]) < 0.03, bias


def test_masked_calls_never_drop_the_mask():
    # short, over-wide, causal, differentiable and switched-off calls run SDPA with the mask, or raise
    sa = _sageattn()
    q, k, v = _rand_qkv(1, 4, 300, seed=5)
    m = torch.rand(1, 1, 300, 300, device="cuda") > 0.5
    m[..., 0] = True
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    assert torch.equal(sa(q, k, v, tensor_layout="HND", attn_mask=m, sk1_backend=False), ref)
    assert _rel_rms(sa(q, k, v, tensor_layout="HND", attn_mask=m), ref.double()) < 0.03
    wide = [torch.randn(1, 2, 600, 320, device="cuda", dtype=torch.float16) for _ in range(3)]
    mw = torch.arange(600, device="cuda") < 400
    assert torch.equal(sa(*wide, tensor_layout="HND", attn_mask=mw), F.scaled_dot_product_attention(*wide, attn_mask=mw))
    one = torch.rand(1, 1, 300, 1, device="cuda") > -1      # one column for every key
    ref_one = F.scaled_dot_product_attention(q, k, v, attn_mask=one.expand(1, 1, 300, 300).contiguous())
    assert torch.equal(sa(q, k, v, tensor_layout="HND", attn_mask=one, sk1_backend=False), ref_one)
    assert _rel_rms(ref_one, F.scaled_dot_product_attention(q.double(), k.double(), v.double())) < 0.03
    with torch.enable_grad():
        assert sa(q.clone().requires_grad_(), k, v, tensor_layout="HND", attn_mask=m).requires_grad
        assert sa(q, k, v, tensor_layout="HND", attn_mask=torch.zeros(300, 300, device="cuda", dtype=q.dtype, requires_grad=True)).requires_grad
    for backend in (None, False):      # 0 / 1 integers are not a bias
        with pytest.raises(RuntimeError):
            sa(q, k, v, tensor_layout="HND", attn_mask=m.long(), sk1_backend=backend)
    with pytest.raises(NotImplementedError):
        sys.modules[sa.__module__].sageattn_qk_int8_pv_gfx12_native(q, k, v, attn_mask=m)
    with pytest.raises(ValueError):
        sa(q, k, v, tensor_layout="HND", attn_mask=m, is_causal=True)
    with pytest.raises(NotImplementedError):
        sa(q, k, v, tensor_layout="HND", attn_mask=m, return_lse=True)
    with pytest.raises(Exception):
        sa(q, k, v, tensor_layout="HND", attn_mask=m[..., :299])


def test_i8pv_strict_raises_on_a_refusal():
    q, k, v = _rand_qkv(1, 4, 100, seed=7)
    with pytest.raises(RuntimeError):
        _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=True)


@pytest.mark.parametrize("head_dim, n_ok", [(128, 33818624), (64, 68174080)])
def test_i8pv_refuses_keys_past_the_32_bit_v_offset(head_dim, n_ok):
    # the kernels read a head's V8T at base + 32-bit offset, so (head_dim - 1) * N_pad + 48 has to stay under 2^32
    from sageattention.sk1_backend import i8pv
    q = torch.empty(1, 1, 1, head_dim, dtype=torch.float16)
    assert i8pv.refusal(q, q.expand(1, 1, n_ok, head_dim), 1.0) is None
    assert i8pv.refusal(q, q.expand(1, 1, n_ok + 1, head_dim), 1.0) == "i8pv_long"


def test_i8pv_switch_off():
    code = """
        import torch
        from sageattention import sageattn
        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = [torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.float16, generator=g)
                   for _ in range(3)]
        print("RESULT", torch.equal(sageattn(q, k, v), sageattn(q, k, v, sk1_i8pv=False)))
    """
    assert _run_fresh(code, SAGEATTN_SK1_I8PV="0") == ["True"]


@pytest.mark.parametrize("n, head_dim, int8", [(60, 64, None), (512, 128, False)])
def test_i8pv_strict_raises_where_it_cannot_serve(n, head_dim, int8):
    # a head_dim 64 call under 65 tokens, and an fp16 call that asked for fp8 Q.K, are not served by the int8 P.V
    # objects
    q, k, v = _rand_qkv(1, 4, n, seed=7, head_dim=head_dim)
    with pytest.raises(RuntimeError):
        _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=True, sk1_int8=int8)


def test_i8pv_failed_load_keeps_no_inputs_alive(monkeypatch):
    import gc
    import weakref
    from sageattention import sk1_backend as sk1
    from sageattention.sk1_backend import i8pv

    def refuse(arch):
        raise RuntimeError("no object")
    monkeypatch.setattr(i8pv, "I8pv", refuse)
    monkeypatch.setattr(sk1, "_I8PV", {})
    refs = []
    for _ in range(3):
        q = torch.zeros(1, 2, 256, 128, dtype=torch.float16)
        refs.append(weakref.ref(q))
        assert sk1._try_i8pv(q, q, q, "HND", True, False, 0.1, True, "gfx1201", False)[0] is None
        del q
    gc.collect()
    assert all(r() is None for r in refs)
    assert len(sk1._I8PV) == 1 and all(isinstance(x, str) for x in sk1._I8PV.values())


def _unequal_qkv(nq, nkv, h=4, seed=11, layout="HND", dtype=torch.float16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    def make(n):
        shape = (1, h, n, HEAD_DIM) if layout == "HND" else (1, n, h, HEAD_DIM)
        return torch.randn(shape, device="cuda", dtype=dtype, generator=g)
    return make(nq), make(nkv), make(nkv)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("nq, nkv", [(4096, 4223), (1, 300), (128, 129), (4097, 8771), (8771, 4096), (300, 129)])
def test_i8pv_q_and_kv_lengths_differ(nq, nkv, layout, dtype):
    from sageattention.sk1_backend import try_sk1_t1
    q, k, v = _unequal_qkv(nq, nkv, layout=layout, dtype=dtype)
    out, why = try_sk1_t1(q, k, v, tensor_layout=layout)
    assert why is None
    assert out.shape == q.shape
    if layout == "NHD":
        out, q, k, v = (t.transpose(1, 2) for t in (out, q, k, v))
    assert _rel_rms(out, _reference(q, k, v, False)) < MAX_REL_RMS


def test_causal_with_unequal_lengths_is_refused():
    from sageattention.sk1_backend import try_sk1_t1
    q, k, v = _unequal_qkv(128, 256)
    assert try_sk1_t1(q, k, v, tensor_layout="HND", is_causal=True) == (None, "seq_len")


@pytest.mark.parametrize("dtype", DTYPES)
def test_unequal_lengths_fall_back_without_the_i8pv_objects(dtype):
    from sageattention.sk1_backend import try_sk1_t1
    q, k, v = _unequal_qkv(512, 900, dtype=dtype)
    assert try_sk1_t1(q, k, v, tensor_layout="HND", i8pv=False) == (None, "seq_len")
    out = _sageattn()(q, k, v, tensor_layout="HND", sk1_i8pv=False)
    assert _rel_rms(out, _reference(q, k, v, False)) < MAX_REL_RMS


@pytest.mark.parametrize("dtype", DTYPES)
def test_qwen_prefix_views(dtype):
    # Qwen Image 2.1 attends target queries over [cached prefix, target]: q is a view into a fused projection,
    # k and v a concatenation, both NHD
    from sageattention.sk1_backend import try_sk1_t1
    g = torch.Generator(device="cuda").manual_seed(13)
    h, n, pre = 24, 4096, 900
    qkv = torch.randn(1, n, 3, h, HEAD_DIM, device="cuda", dtype=dtype, generator=g)
    q = qkv[:, :, 0]
    prefix = torch.randn(1, pre, 2, h, HEAD_DIM, device="cuda", dtype=dtype, generator=g)
    k = torch.cat([prefix[:, :, 0], qkv[:, :, 1]], dim=1)
    v = torch.cat([prefix[:, :, 1], qkv[:, :, 2]], dim=1)
    out, why = try_sk1_t1(q, k, v, tensor_layout="NHD")
    assert why is None
    ref = _reference(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), False)
    assert _rel_rms(out.transpose(1, 2), ref) < MAX_REL_RMS


def test_long_query_grid():
    from sageattention.sk1_backend import try_sk1_t1
    q, k, v = _unequal_qkv(70000, 512, h=2)
    out, why = try_sk1_t1(q, k, v, tensor_layout="HND")
    assert why is None
    for rows in (slice(0, 256), slice(70000 - 256, 70000)):
        assert _rel_rms(out[:, :, rows], _reference(q[:, :, rows], k, v, False)) < MAX_REL_RMS


def _spread_k_qkv(dtype, sigma=0.6, h=4, n=2048, seed=21):
    # K channels with scales spread by exp(N(0, sigma)): what the 128-point rotation of Q and K is for
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn(1, h, n, HEAD_DIM, device="cuda", generator=g) for _ in range(3))
    k = k * torch.exp(sigma * torch.randn(1, h, 1, HEAD_DIM, device="cuda", generator=g)) * 2
    return q.to(dtype), k.to(dtype), v.to(dtype)


def _rotate_flags(k, v):
    from sageattention.sk1_backend import i8pv
    from sageattention.sk1_backend.sk1_loader import torch_stream
    rt = i8pv.I8pv("gfx1201")
    _, _, _, sv, _, n_pad = rt.prologue(k, v, True, torch_stream())
    return sv[:, HEAD_DIM + 2 * (n_pad // 64) + 1].tolist()


@pytest.mark.parametrize("dtype", DTYPES)
def test_rotation_cuts_error_with_spread_k_channels(dtype):
    q, k, v = _spread_k_qkv(dtype)
    assert _rotate_flags(k, v) == [1.0] * 4
    out = _sageattn()(q, k, v, tensor_layout="HND")
    assert _rel_rms(out, _reference(q, k, v, False)) < 0.033


@pytest.mark.parametrize("dtype", DTYPES)
def test_head_with_a_dominant_k_channel_is_not_rotated(dtype):
    q, k, v = _spread_k_qkv(dtype, sigma=0.0)
    k[:, 1, :, 7] *= 60
    assert _rotate_flags(k, v) == [1.0, 0.0, 1.0, 1.0]
    out = _sageattn()(q, k, v, tensor_layout="HND")
    ref = _reference(q, k, v, False)
    err = [_rel_rms(out[:, i], ref[:, i]) for i in range(4)]
    # head 1 keeps the 0.32 it had before the rotation (K's int8 scale is set by channel 7); a head whose Q and K
    # were rotated differently would be near 1
    assert max(err[0], err[2], err[3]) < 0.033 and err[1] < 0.4
