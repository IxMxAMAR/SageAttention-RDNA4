"""int8 Q.K + int8 P.V attention: `kv_prologue_i8pv` and the `attn_i8pv_{grp,mix}_{f16,bf16}[_strided]` objects
(sources `kernels/hip/attn_i8pv.h`, `kernels/hip/kv_prologue_i8pv.hip`).

A call is two prologue launches (the K mean from ~1024 sampled rows, the V statistics from every row; then the
quantisation) and two attention launches on the same prologue output. Per 64-key tile the prologue takes one K
scale per 16 keys where that costs no key more than log2(1/TAU) = 2 bits, per-token scales elsewhere; it flags
each tile, and the call when every tile took group scales. The `grp` object serves such a call (group scale and a
seeded Q.K on interior tiles); the `mix` object serves any other call, each interior tile on the path its flag
names. The one the call flag does not pick returns at once, so the call runs as one launch: two launches that
split a call's heads leave two partly idle tails.

A call with an attention mask takes one launch of `mask_i8pv`, which sorts the mask's 16-row by 64-key tiles into seen in
full, not seen, and mixed, and one of an `attn_i8pv_msk_{f16,bf16}` object, which takes every tile on its own path.

Contract: fp16 or bf16, a head dim of `WIDTHS` (128, and D for the `_dD` objects; `try_sk1_t1` pads the others up),
sm_scale > 0, q a logical (B, H, Nq, D) view and k/v (B, H, Nk, D) views that `strided_view_reason` accepts,
N_pad >= W + 2 + 2 * N_pad / 64 for N_pad = Nk rounded up to 64 and W the width V has in the kernels (Nk >= 129 at
head_dim 128 and 160, 65 at 64 to 96, 193 at 192, 257 at 256), (W - 1) * N_pad + 48 < 2^32 (the kernels address a head's V8T as a base plus
a 32-bit offset: 33.8M keys at head_dim 128), and Nq == Nk for a causal call. Nq may be anything from 1.
"""
from __future__ import annotations

import ctypes
import os

import torch

from .sk1_loader import HipRuntime, _strided_triple, torch_stream

HERE = os.path.dirname(os.path.abspath(__file__))
#: head dim -> the widths its objects compute at: (V and the output, Q.K). Channels past the head dim are zeros the
#: kernels fill in; Q and K go to the wider width before the rotation (HD and QW in attn_i8pv.h).
WIDTHS = {32: (32, 32), 40: (48, 64), 48: (48, 64), 64: (64, 64), 72: (80, 128), 80: (80, 128), 88: (96, 128),
          96: (96, 128), 128: (128, 128), 160: (160, 160), 192: (192, 192), 256: (256, 256)}
BN = 64
TAU = 0.25
K_ROWS = 1024       # rows the K mean is taken from (all of them up to this length)
MASK_CHUNK = 16     # 128-row blocks per chunk of a call with a dense mask
TAGS = {torch.float16: "f16", torch.bfloat16: "bf16"}


def suffix(head_dim):
    return "" if head_dim == 128 else "_d%d" % head_dim


def object_path(name, arch):
    return os.path.join(HERE, "%s.%s.hsaco" % (name, arch or "gfx1201"))


def width(head_dim):
    """The narrowest built head dim that holds `head_dim`, or `None` above the widest."""
    return min((w for w in WIDTHS if w >= head_dim), default=None)


def mask_view(mask, q, k):
    """`mask` as the (B, H, Nq, Nk) view `mask_i8pv` reads: bool, or additive in q's dtype, contiguous along the keys, a
    broadcast axis with stride 0. `None` if it does not broadcast to the call. A bias is read 8 keys at a time, up to 14
    bytes past the end of the last row: where that could leave its last memory page the mask is copied into a longer one."""
    B, H, Nq, Nk = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(k.size(2))
    if mask.device != q.device or mask.dim() > 4 or not (mask.dtype == torch.bool or mask.is_floating_point()):
        return None
    m = mask.reshape((1,) * (4 - mask.dim()) + tuple(mask.shape))
    if any(a not in (1, b) for a, b in zip(m.shape, (B, H, Nq, Nk))):
        return None
    if m.dtype not in (torch.bool, q.dtype):
        m = m.to(q.dtype)
    if m.size(3) != Nk or m.stride(3) != 1:
        m = m.expand(-1, -1, -1, Nk).contiguous()
    if m.dtype != torch.bool and Nk % 8:
        last = sum((n - 1) * s for n, s in zip(m.shape, m.stride()))
        if (m.data_ptr() + 2 * last + 1) % 4096 > 4096 - 16:
            m = torch.nn.functional.pad(m, (0, 8 - Nk % 8))[..., :Nk]
    return m.expand(B, H, Nq, Nk)


def refusal(q, k, sm_scale):
    """`None` if the call is inside the contract above (layout, strides and the causal length rule are checked by
    the caller's envelope), else the reason."""
    if q.dtype not in TAGS:
        return "i8pv_dtype"
    if q.size(-1) not in WIDTHS:
        return "i8pv_head_dim"
    if not sm_scale > 0:
        return "i8pv_scale"
    n_pad = (int(k.size(2)) + BN - 1) // BN * BN
    W = WIDTHS[q.size(-1)][0]
    if n_pad < W + 2 * (n_pad // BN) + 2:
        return "i8pv_short"
    if (W - 1) * n_pad + 48 >= 1 << 32:
        return "i8pv_long"
    return None


class I8pv:
    """The objects for one arch. The head_dim 128 prologue loads with it; those of the other head dims and each
    (dtype, layout, head dim) pair of attention objects load on their first call."""

    def __init__(self, arch):
        self.arch = arch
        self.rt = HipRuntime()
        self._pro = {}
        self._fns = {}
        self._keep = None
        self._keep_pro = None
        self.prologue_functions(128)

    def prologue_functions(self, hd):
        """(stats1 by dtype, quant by dtype) for one head dim."""
        fns = self._pro.get(hd)
        if fns is None:
            try:
                mod = self.rt.load_module(object_path("kv_prologue_i8pv" + suffix(hd), self.arch))
                fns = ({dt: self.rt.get_function(mod, "kv_prologue_i8pv_stats1_" + t) for dt, t in TAGS.items()},
                       {dt: self.rt.get_function(mod, "kv_prologue_i8pv_quant_" + t) for dt, t in TAGS.items()})
            except Exception as e:                                  # noqa: BLE001
                if hd == 128:
                    raise
                fns = "the head_dim %d int8 P.V prologue did not load: %s" % (hd, e)
            self._pro[hd] = fns
        if isinstance(fns, str):
            raise RuntimeError(fns)
        return fns

    def functions(self, dtype, strided, hd=128):
        """((grp_fwd, grp_fwd_causal), (mix_fwd, mix_fwd_causal)) for one dtype, layout and head dim."""
        key = (dtype, strided, hd)
        fns = self._fns.get(key)
        if fns is None:
            # a failure is cached as its message: retrying would reload (and leak) the object that did load
            try:
                pair = []
                for kind in ("grp", "mix"):
                    name = "attn_i8pv_%s_%s%s%s" % (kind, TAGS[dtype], "_strided" if strided else "", suffix(hd))
                    mod = self.rt.load_module(object_path(name, self.arch))
                    pair.append((self.rt.get_function(mod, name + "_fwd"),
                                 self.rt.get_function(mod, name + "_fwd_causal")))
                fns = tuple(pair)
            except Exception as e:                                  # noqa: BLE001
                fns = "the int8 P.V objects for %s did not load: %s" % (key, e)
            self._fns[key] = fns
        if isinstance(fns, str):
            raise RuntimeError(fns)
        return fns

    def prologue(self, k, v, smooth_k, st):
        """k, v: logical (B, H, N, D) views; st: the stream handle. Returns k8, sk, v8t, sv, vmean, n_pad."""
        B, H, N, D = (int(x) for x in k.shape)
        BH = B * H
        W, QW = WIDTHS[D]
        n_pad = (N + BN - 1) // BN * BN
        dev = k.device
        k8 = torch.empty(BH, n_pad, QW, dtype=torch.int8, device=dev)
        sk = torch.empty(BH, n_pad, dtype=torch.float32, device=dev)
        v8t = torch.empty(BH, W, n_pad, dtype=torch.int8, device=dev)
        sv = torch.empty(BH, n_pad, dtype=torch.float32, device=dev)
        kmean = torch.empty(BH, W, dtype=torch.float32, device=dev)
        vmean = torch.empty(BH, W, dtype=torch.float32, device=dev)
        P, I64 = ctypes.c_void_p, ctypes.c_int64
        strides = [I64(k.stride(0)), I64(k.stride(1)), I64(k.stride(2)), I64(v.stride(0)), I64(v.stride(1)),
                   I64(v.stride(2))]
        a1 = [P(k.data_ptr()), P(v.data_ptr()), P(kmean.data_ptr()), P(vmean.data_ptr()), P(sv.data_ptr()), I64(N),
              I64(n_pad), I64(H), I64(max(1, N // K_ROWS))] + strides
        a3 = [P(k.data_ptr()), P(v.data_ptr()), P(k8.data_ptr()), P(sk.data_ptr()), P(v8t.data_ptr()),
              P(sv.data_ptr()), P(kmean.data_ptr()), P(vmean.data_ptr()), I64(N), I64(n_pad), I64(H)] + strides + \
            [ctypes.c_float(1e-12), ctypes.c_int(1 if smooth_k else 0), ctypes.c_float(TAU)]
        f_stats, f_quant = self.prologue_functions(D)
        launches = [self.rt.launch(f_stats[k.dtype], (BH, 1, 1), (256, 1, 1), 0, st, a1),
                    self.rt.launch(f_quant[k.dtype], (n_pad // BN, BH, 1), (256, 1, 1), 0, st, a3)]
        self._keep_pro = (a1, a3, launches)
        return k8, sk, v8t, sv, vmean, n_pad

    def masked_functions(self, dtype, hd):
        """(the mask pass by mask dtype, the masked attention kernel) for one dtype and head dim."""
        key = ("mask", dtype, hd)
        fns = self._fns.get(key)
        if fns is None:
            try:
                mod = self._fns.get("mask_i8pv")
                if mod is None:
                    mod = self._fns["mask_i8pv"] = self.rt.load_module(object_path("mask_i8pv", self.arch))
                name = "attn_i8pv_msk_%s%s" % (TAGS[dtype], suffix(hd))
                att = self.rt.get_function(self.rt.load_module(object_path(name, self.arch)), name + "_fwd")
                fns = ({torch.bool: self.rt.get_function(mod, "mask_i8pv_bool"),
                        dtype: self.rt.get_function(mod, "mask_i8pv_" + TAGS[dtype])}, att)
            except Exception as e:                                  # noqa: BLE001
                fns = "the masked int8 P.V objects for %s did not load: %s" % (key[1:], e)
            self._fns[key] = fns
        if isinstance(fns, str):
            raise RuntimeError(fns)
        return fns

    def run_masked(self, qq, kk, vv, out, mask, sm_scale, smooth_k):
        """`run` with an attention mask (a `mask_view`), not causal; `out` the logical (B, H, Nq, D) view to write."""
        B, H, Nq, D = (int(x) for x in qq.shape)
        Nk = int(kk.size(2))
        f_mask, f_attn = self.masked_functions(qq.dtype, D)
        st = torch_stream()
        k8, sk, v8t, sv, vmean, n_pad = self.prologue(kk, vv, smooth_k, st)
        sb, sh, sq = (int(mask.stride(i)) if mask.size(i) > 1 else 0 for i in range(3))
        mb, mh, nqm = B if sb else 1, H if sh else 1, Nq if sq else 1
        nt, blocks, q_blocks = n_pad // BN, (nqm + 127) // 128, (Nq + 127) // 128
        chunk = min(q_blocks, MASK_CHUNK) if nqm > 1 else q_blocks      # row blocks every head takes before the next ones
        cls = torch.empty(mb * mh * blocks * nt, dtype=torch.int64, device=qq.device)
        bits = torch.empty(mb * mh * nqm * nt, dtype=torch.int64, device=qq.device)
        P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        am = [P(mask.data_ptr()), P(cls.data_ptr()), P(bits.data_ptr()), I(nqm), I(Nk), I(nt), I(mh), I64(sb), I64(sh),
              I64(sq)]
        args = [P(qq.data_ptr()), P(k8.data_ptr()), P(sk.data_ptr()), P(v8t.data_ptr()), P(sv.data_ptr()),
                P(vmean.data_ptr()), P(out.data_ptr()), I(H), I(Nq), I(Nk), I(n_pad), ctypes.c_float(float(sm_scale))]
        args += [I(x) for x in _strided_triple(qq, "q")[:3] + _strided_triple(out, "out")[:3]]
        args += [P(cls.data_ptr()), P(bits.data_ptr()), P(mask.data_ptr()), I(nqm), I(chunk), I(mh if sb else 0), I(1 if sh else 0),
                 I64(sb), I64(sh), I64(sq)]
        launches = [self.rt.launch(f_mask[mask.dtype], (blocks, (nt + 31) // 32, mb * mh), (256, 1, 1), 0, st, am),
                    self.rt.launch(f_attn, (chunk, H, B * ((q_blocks + chunk - 1) // chunk)), (256, 1, 1), 0, st, args)]
        self._keep = (am, args, launches, self._keep_pro)

    def run(self, qq, kk, vv, out, causal, sm_scale, smooth_k, contiguous_hnd):
        """qq: logical (B, H, Nq, D), kk/vv (B, H, Nk, D) views the caller's envelope accepted
        (`strided_view_reason`); `out` the (B*H, Nq, D) buffer for contiguous HND, else the logical (B, H, Nq, D) view
        to write, allocated by the caller.
        `out` is written in place. Both objects take the same arguments, so they are built once."""
        B, H, Nq, D = (int(x) for x in qq.shape)
        Nk = int(kk.size(2))
        fns = self.functions(qq.dtype, not contiguous_hnd, D)   # load (or fail) before any prologue work
        st = torch_stream()
        k8, sk, v8t, sv, vmean, n_pad = self.prologue(kk, vv, smooth_k, st)
        P, I = ctypes.c_void_p, ctypes.c_int
        args = [P(qq.data_ptr()), P(k8.data_ptr()), P(sk.data_ptr()), P(v8t.data_ptr()), P(sv.data_ptr()),
                P(vmean.data_ptr()), P(out.data_ptr()), I(H), I(Nq), I(Nk), I(n_pad), ctypes.c_float(float(sm_scale))]
        if not contiguous_hnd:
            args += [I(x) for x in _strided_triple(qq, "q")[:3] + _strided_triple(out, "out")[:3]]
        grid = ((Nq + 127) // 128, H, B)
        launches = [self.rt.launch(f[1] if causal else f[0], grid, (256, 1, 1), 0, st, args)
                    for f in fns]
        # the argument storage must outlive the asynchronous launches
        self._keep = (args, launches, self._keep_pro)
