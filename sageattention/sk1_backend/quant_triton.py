"""Triton primitives shared by the K/V prologue fallbacks (`quant_kv_v8t*.py`).

These run only when the HIP prologue (`kv_prologue*.hip`) declines a call: the hardware e4m3 pack
(`_cvt2d`) and K's sequence-axis mean for `smooth_k` (`kseq_mean_fp8`). Every division in the
prologues is floored by `EPS` (upstream issue #164: an all-equal row gives a zero scale and NaNs the
output).
"""
import torch
import triton
import triton.language as tl

SCALE_MAX = tl.constexpr(448.0)   # OCP e4m3 max normal
EPS = tl.constexpr(1e-12)


# ---------------------------------------------------------------------------
# Hardware fp32 -> e4m3 pack (see F006).
#
# Triton's default `.to(tl.float8e4nv)` does NOT use gfx1201's
# `v_cvt_pk_fp8_f32`; it lowers to ~27 bit-manipulation instructions per
# element. The prologue was paying that cost too, which is why it ran at
# ~128 GB/s instead of near memory speed.
#
# Reaching the instruction needs constraints="=v,v,v" (VGPR, not "=r") and an
# int16 output with pack=2; the fp8 bytes land in the LOW half, so the even
# int16 element carries the value and callers de-interleave by 2.
# ---------------------------------------------------------------------------
@triton.jit
def _cvt_pk_raw(x):
    return tl.inline_asm_elementwise(
        asm="v_cvt_pk_fp8_f32 $0, $1, $2",
        constraints="=v,v,v",
        args=[x],
        dtype=tl.int16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _cvt2d(x, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    """Hardware fp32->e4m3 for a (BLOCK_R, BLOCK_D) tile. BLOCK_D must be even."""
    h = _cvt_pk_raw(tl.minimum(x, 448.0))
    lo, _hi = tl.split(tl.reshape(h, (BLOCK_R, BLOCK_D // 2, 2)))
    b = lo.to(tl.uint16, bitcast=True)
    return tl.interleave((b & 0xFF).to(tl.uint8),
                         (b >> 8).to(tl.uint8)).to(tl.float8e4nv, bitcast=True)


def _next_pow2(n):
    return 1 << max(0, (n - 1).bit_length())


@triton.jit
def _kseq_partial_sum(X, P, N_SEQ, D, stride_xr, stride_xd, CHUNK: tl.constexpr,
                      BLOCK_D: tl.constexpr):
    """Stage 1 of the sequence-axis mean: partial sums over CHUNK tokens.

    Grid `(B*H, D_blocks, n_chunks)`. Writes `P[(bh, d, chunk)]`.

    DETERMINISTIC BY CONSTRUCTION -- no atomics. `tl.atomic_add` on fp32 would make
    the mean depend on block execution order, and every result is expected to be
    reproducible. A fixed partial-then-reduce order gives a
    bit-stable result for a given shape.
    """
    bh = tl.program_id(0)
    dc = tl.program_id(1)
    ck = tl.program_id(2)
    cols = dc * BLOCK_D + tl.arange(0, BLOCK_D)
    dm = cols < D
    base = bh * N_SEQ
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for r in range(0, CHUNK, 16):
        rows = ck * CHUNK + r + tl.arange(0, 16)
        rm = rows < N_SEQ
        m = rm[:, None] & dm[None, :]
        x = tl.load(X + (base + rows)[:, None] * stride_xr
                    + cols[None, :] * stride_xd, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=0)
    n_ch = tl.cdiv(N_SEQ, CHUNK)
    tl.store(P + (bh * n_ch + ck) * D + cols, acc, mask=dm)


@triton.jit
def _kseq_finalize_mean(P, MEAN, N_SEQ, D, n_ch, BLOCK_D: tl.constexpr):
    """Stage 2: sum the chunk partials and divide by N_SEQ. Grid `(B*H, D_blocks)`."""
    bh = tl.program_id(0)
    dc = tl.program_id(1)
    cols = dc * BLOCK_D + tl.arange(0, BLOCK_D)
    dm = cols < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for c in range(0, n_ch):
        acc += tl.load(P + (bh * n_ch + c) * D + cols, mask=dm, other=0.0)
    tl.store(MEAN + bh * D + cols, acc / N_SEQ, mask=dm)


def kseq_mean_fp8(k, block_d=None, chunk=1024):
    """F065 (3): K's mean over the SEQUENCE axis, shape (B, H, D), in ONE read of K.

    This replaces `torch`'s `k.float().mean(dim=2)`, which materialised a full
    `(B,H,N,D)` fp32 temporary (2x K's fp16 bytes) and was measured at **+2.69 ms,
    +286% on the prologue, 15.0% of a full non-causal call** -- far past the 5% ship
    gate. This reads K once and writes only `(B*H, D)` and `(B*H, D, n_chunks)` fp32,
    so the temporary is ~N/CHUNK times smaller and there is no separate torch pass.

    `chunk` trades the partial-buffer size against the reduction length: the partial
    buffer is `B*H*D*cdiv(N, chunk)` fp32. At B*H=48, D=128, N=8768, chunk=1024 that
    is 48*128*9*4 = 221 KB.
    """
    B, H, N, D = k.shape
    BH = B * H
    xv = k.reshape(BH, N, D)
    # F088: `_kseq_partial_sum` reconstructs the row address as `(bh*N_SEQ + row) * stride_xr` and
    # is never given `stride(0)`, i.e. it assumes `stride(0) == N*stride(1)`. On a non-contiguous
    # `(B,H,N,D)` view that assumption is false: with B == 1 a transposed `(N,D)` block reshapes to
    # a view whose stride(0) is the head stride, so every `bh >= 1` reads out of bounds. Seen on
    # gfx1201 as a hard driver abort (exit 0xC0000409) on a captured Klein activation whose V had
    # strides (4325376,128,4096,1); the same defect silently returns a NaN mean when the garbage
    # lands in mapped memory. `flash_attn_fp8` masks this with `.contiguous()`; a direct call does
    # not. `is_contiguous()` is True on the normal path, so this is a zero-copy no-op there.
    if not xv.is_contiguous():
        xv = xv.contiguous()
    bd = block_d or max(16, _next_pow2(D))
    n_ch = triton.cdiv(N, chunk)
    part = torch.empty((BH, n_ch, D), device=k.device, dtype=torch.float32)
    mean = torch.empty((BH, D), device=k.device, dtype=torch.float32)
    _kseq_partial_sum[(BH, triton.cdiv(D, bd), n_ch)](
        xv, part, N, D, xv.stride(1), xv.stride(2),
        CHUNK=chunk, BLOCK_D=bd, num_warps=4)
    _kseq_finalize_mean[(BH, triton.cdiv(D, bd))](
        part, mean, N, D, n_ch, BLOCK_D=bd, num_warps=4)
    return mean.view(B, H, D)
