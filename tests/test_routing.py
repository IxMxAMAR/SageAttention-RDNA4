"""Routing tests for `sageattn`: calls that must reach SDPA instead of the quantized kernels.

The first group needs no GPU. It fakes the device arch, so it checks only where a call is sent: a call that
wants gradients, a gfx12 device the native extension was not built for, and the strict switch when the
prebuilt backend cannot be imported. The second group runs the kernels and needs a gfx1201 GPU.
"""
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from sageattention import core
from sageattention import sageattn, sageattn_varlen


def _qkv(layout, b=1, h=2, h_kv=None, n=64, d=64, dtype=torch.float32, device="cpu", requires_grad=False):
    h_kv = h if h_kv is None else h_kv
    shape = (lambda heads: (b, heads, n, d)) if layout == "HND" else (lambda heads: (b, n, heads, d))
    g = torch.Generator(device=device).manual_seed(0)
    return tuple(torch.randn(shape(heads), generator=g, dtype=dtype, device=device).requires_grad_(requires_grad)
                 for heads in (h, h_kv, h_kv))


def _reference(q, k, v, layout):
    if layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, enable_gqa=q.size(1) != k.size(1))
    return out if layout == "HND" else out.transpose(1, 2)


@pytest.fixture
def arch(monkeypatch):
    """Pretend every device is `arch`, with an extension built for gfx1201 and SDPA routing of short calls off."""
    monkeypatch.setattr(core, "GFX12_NATIVE_ARCHS", ("gfx1201",))
    monkeypatch.setattr(core, "SDPA_SHORT", False)

    def set_arch(name):
        monkeypatch.setattr(core, "_device_arch", lambda index: name)
    return set_arch


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_call_that_wants_gradients_goes_to_sdpa(arch, layout):
    arch("gfx1201")
    q, k, v = _qkv(layout, requires_grad=True)
    out = sageattn(q, k, v, tensor_layout=layout)
    assert out.grad_fn is not None
    torch.testing.assert_close(out, _reference(q, k, v, layout))
    out.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_gfx12_device_without_native_code_goes_to_sdpa(arch, layout):
    arch("gfx1200")
    q, k, v = _qkv(layout, h=4, h_kv=2)
    torch.testing.assert_close(sageattn(q, k, v, tensor_layout=layout, sk1_backend=False), _reference(q, k, v, layout))


def test_gfx12_device_without_native_code_refuses_return_lse(arch):
    arch("gfx1200")
    q, k, v = _qkv("HND")
    with pytest.raises(RuntimeError, match="gfx1200"):
        sageattn(q, k, v, tensor_layout="HND", return_lse=True, sk1_backend=False)


@pytest.fixture
def unimportable_backend(monkeypatch):
    backend = types.ModuleType("sageattention.sk1_backend")

    def try_sk1_t1(*args, **kwargs):
        raise ImportError("prebuilt objects missing")
    backend.try_sk1_t1 = try_sk1_t1
    monkeypatch.setitem(sys.modules, "sageattention.sk1_backend", backend)


def test_strict_backend_reraises_import_error(arch, unimportable_backend):
    arch("gfx1200")
    q, k, v = _qkv("HND")
    with pytest.raises(ImportError, match="prebuilt objects missing"):
        sageattn(q, k, v, tensor_layout="HND", sk1_backend=True)


def test_default_backend_falls_through_on_import_error(arch, unimportable_backend, monkeypatch):
    monkeypatch.setattr(core, "SK1_BACKEND", True)
    monkeypatch.setattr(core, "SK1_BACKEND_STRICT", False)
    arch("gfx1200")
    q, k, v = _qkv("HND")
    torch.testing.assert_close(sageattn(q, k, v, tensor_layout="HND"), _reference(q, k, v, "HND"))


def _have_gfx1201():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    return (getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "").split(":", 1)[0] == "gfx1201"


gfx1201 = pytest.mark.skipif(not _have_gfx1201(), reason="needs a gfx1201 GPU and a HIP runtime")


def _rel_rms(out, ref):
    out, ref = out.float(), ref.float()
    return ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


@gfx1201
@pytest.mark.parametrize("shape", [(0, 2, 256, 128), (1, 0, 256, 128), (1, 2, 0, 128)])
def test_empty_inputs_return_empty_output(shape):
    from sageattention.sk1_backend import try_sk1_t1
    q = k = v = torch.empty(shape, dtype=torch.float16, device="cuda")
    assert try_sk1_t1(q, k, v, tensor_layout="HND") == (None, "empty")
    out = sageattn(q, k, v, tensor_layout="HND")
    assert out.shape == q.shape


@gfx1201
def test_per_thread_quant_on_the_native_path():
    pytest.importorskip("triton")
    q, k, v = _qkv("HND", h=4, n=1024, d=128, dtype=torch.float16, device="cuda")
    out = sageattn(q, k, v, tensor_layout="HND", sk1_backend=False, qk_quant_gran="per_thread")
    assert _rel_rms(out, _reference(q.float(), k.float(), v.float(), "HND")) < 0.08


@gfx1201
def test_varlen_matches_sdpa_per_sequence():
    pytest.importorskip("triton")
    lens = [300, 517]
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(sum(lens), 4, 128, generator=g, dtype=torch.float16, device="cuda") for _ in range(3))
    cu = torch.tensor([0, lens[0], sum(lens)], dtype=torch.int32, device="cuda")
    out = sageattn_varlen(q, k, v, cu, cu, max(lens), max(lens))
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
        seq = [t[s:e].transpose(0, 1).unsqueeze(0).float() for t in (q, k, v)]
        ref = F.scaled_dot_product_attention(*seq)[0].transpose(0, 1)
        assert _rel_rms(out[s:e], ref) < 0.08
