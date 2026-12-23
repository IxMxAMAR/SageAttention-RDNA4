// int8 Q.K and int8 P.V attention, head_dim 128 or 64, for RDNA4. Shared body of the attn_i8pv_* objects; each
// .hip file sets three macros and includes this:
//
//   I8PV_MIX      0: serves a call whose every tile kv_prologue_i8pv gave group scales (every 16-key group kept each
//                    key's amax within a factor TAU of the group max): one K scale per 16 keys on interior tiles.
//                    1: serves any other call; each interior tile takes the group path or per-token K scales as the
//                    prologue flagged it. Launch both on the same prologue output; the one the call flag does not
//                    pick returns at once, so a call is one launch (two launches that split a call's heads leave two
//                    partly idle tails: 6 % on a real Krea2 call).
//   I8PV_STRIDED  1: Q and O addressed by (row, head, batch) element strides (strided HND views and NHD).
//   I8PV_BF16     1: bf16 Q and O; 0: fp16.
//   I8PV_MASK     1: the call has an attention mask, prepared by mask_i8pv.hip (needs I8PV_MIX and I8PV_STRIDED). Serves
//                    every such call, whatever its call flag. A tile no row of the block may attend to is skipped; of the
//                    others, a wave does nothing on one its rows do not see, takes one they see in full as without a mask,
//                    and the rest, the last partial tile too, with per-token scales and the mask on each score.
//   I8PV_NAME     symbol prefix: I8PV_NAME_fwd and I8PV_NAME_fwd_causal.
//
// Inputs (from kv_prologue_i8pv[_d64]), with HD the head dim: K8 (BH, N_pad, QW) int8 after the K mean, SK (BH, N_pad)
// its per-key scale; V8T (BH, HD, N_pad) int8 of (v - vmean) / s_d / f_j, VMEAN (BH, HD); SV (BH, N_pad) holds s_d at
// [0, HD), the tile flags at [HD, HD + nt), f_j at [HD + nt, HD + 2 nt), the head's rotation flag at HD + 1 + 2 nt
// and, in head 0's row only, the call flag (every tile of the call took group scales) at HD + 2 nt.
// Q is quantised to int8 per token here. sm_scale must be positive (the max of scaled scores is taken as the
// scaled max). Q and O have Nq rows, K and V Nk keys (N_pad = Nk rounded up to 64); the causal kernel needs
// Nq == Nk.
//
// Per 64-key tile: S = Q.K in int32 (WMMA iu8), a row max, P = u8(exp2(s - (tile max - log2 255))) so every
// tile uses the full byte range, the row sum from the same bytes (v_sad_u8), then O += (V^T P^T) in int32
// (WMMA iu8, A = V signed, B = P unsigned). The output and the row sum live in a frame R that moves only when a
// tile's reference exceeds it, and then 8 (a factor 256) past it; each tile is folded in with
// fma(pv, exp2(ref - R) * f_j, o), so the 64-wide rescale of O runs only on those moves. The P.V accumulator
// starts at the bits of 1.5*2^23, so its int32 result read as fp32 is exactly 1.5*2^23 + pv; the accumulated
// offset is tracked and cancelled every 8 tiles. On the group path the Q.K accumulator is seeded the same
// way, which removes the int -> fp32 convert of every score.
//
// The lazy rescale and the P.V seed follow comfy-kitchen's int8 attention (Apache-2.0), as do the single
// LDS buffer and the sched_barrier fences that keep its register count down.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int      i32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef float    f32x4 __attribute__((ext_vector_type(4)));
typedef float    f32x8 __attribute__((ext_vector_type(8)));
typedef int      i32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef __bf16   bf16x8 __attribute__((ext_vector_type(8)));

// I8PV_RUNS selects between two forms of the tile loop that compute the same bytes. clang schedules them differently
// and each object takes the one that measured faster (FINDINGS F190):
//   1: interior tiles in runs of 8 with the seed cancel between runs, the barrier at the end of a tile, the lane
//      exchanges in registers (v_permlanex16), group scales by scalar load from SK;
//   0: the cancel test and the barrier at the top of each tile, lane exchanges through LDS, group scales from the
//      tile's staged LDS copy of SK. The fp16 contiguous head_dim 128 objects.
#ifndef I8PV_MASK
#define I8PV_MASK 0
#endif
#ifndef I8PV_RUNS
#define I8PV_RUNS (I8PV_STRIDED || I8PV_BF16 || I8PV_HD != 128)
#endif
#define BM 128
// The barriers synchronise LDS only: nothing the kernel reads from global memory is written while it runs.
#define I8PV_SYNC() __barrier(__CLK_LOCAL_MEM_FENCE)
#define BN 64
// I8PV_HD is the head dim, a multiple of 16 up to 256: 128, or the N of an attn_i8pv_*_dN object, whose .hip file
// defines it.
#ifndef I8PV_HD
#define I8PV_HD 128
#endif
#define HD I8PV_HD
// I8PV_IN is the width of a row of Q and O: HD, or 8 less for the head dims 40, 72 and 88, which run on the HD 48, 80 and
// 96 kernels with their last 8 channels zero (K8, V8T, VMEAN and SV are HD wide).
#ifndef I8PV_IN
#define I8PV_IN HD
#endif
#define DT (HD / 16)        // 16-channel WMMA steps per row of P.V
// QW is the width of Q and K8: HD, or the next power of two for the narrow head dims between two of them. There Q and K
// are zero-padded before the rotation, which spreads each row's rounding error over more channels, while V and the
// output keep HD channels.
#if HD == 48
#define QW 64
#elif HD == 80 || HD == 96
#define QW 128
#else
#define QW HD
#endif
#define QT (QW / 16)        // 16-channel WMMA steps per row of Q.K
#define KSTRIDE (QW + 24)
// QT = QT2 * QTO, a power of two times an odd factor (1, 3 or 5): the rotation is a Hadamard one over 16 * QT2 dims
// and a Householder one over the QTO copies
#define QT2 (QT & -QT)
#define QTO (QT / QT2)
#if QT2 == 16
#define HSCALE 0.0625f                // 1 / sqrt(16 * QT2)
#elif QT2 == 8
#define HSCALE 0.08838834764831845f
#elif QT2 == 4
#define HSCALE 0.125f
#else
#define HSCALE 0.17677669529663689f
#endif
#ifndef I8PV_WAVES          // waves per SIMD the register budget is set for
#define I8PV_WAVES (HD <= 128 ? 8 : HD <= 160 ? 7 : 6)
#endif
#define VSTRIDE 72
// LDS fragment bases held in VGPRs for the whole tile loop: K_BASES of K and one per V_SPAN channels of V. The head_dim
// 256 mix objects hold fewer and add the rest at use, which takes most spill reloads out of their loop (2-6 % faster;
// the grp ones have none in the loop).
#define K_BASES (I8PV_MIX && HD > 192 ? 2 : 4)
#define V_SPAN (I8PV_MIX && HD > 192 ? 128 : 32)
#define I8_MAX 127.0f
#define LOG2E 1.4426950408889634f
#define P_LOG2 7.9943534f   // log2(255)
#define HEADROOM 8.0f       // a new frame sits this far (log2) above the tile reference that moved it
#define MAGIC_I 0x4B400000  // bits of 1.5*2^23
#define MAGIC_F 12582912.0f

#if I8PV_BF16
typedef __bf16 qo_t;
typedef bf16x8 qo8_t;
typedef bf16x8 qo8_u __attribute__((aligned(2)));
#else
typedef _Float16 qo_t;
typedef f16x8 qo8_t;
typedef f16x8 qo8_u __attribute__((aligned(2)));
#endif

// max of two non-negative floats that keeps a NaN (fmaxf drops it): non-negative floats order like their bits,
// and a NaN's bits sort above +inf. Equal to fmaxf on every finite input.
__device__ __forceinline__ float max_keep_nan(float a, float b) {
  return __int_as_float(max(__float_as_int(a), __float_as_int(b)));
}

__device__ __forceinline__ float clamp127(float x) { return fminf(fmaxf(x, -128.0f), 127.0f); }

// four already-integral floats -> four int8 in one VGPR (rint first: the hardware pack truncates)
__device__ __forceinline__ int pk4i(float a, float b, float c, float d) {
  const int ia = (int)__builtin_rintf(a);
  const int ib = (int)__builtin_rintf(b);
  const int ic = (int)__builtin_rintf(c);
  const int id = (int)__builtin_rintf(d);
  return (ia & 0xff) | ((ib & 0xff) << 8) | ((ic & 0xff) << 16) | ((id & 0xff) << 24);
}

// four probabilities -> four u8 (v_cvt_pk_u8_f32 rounds to nearest and saturates)
__device__ __forceinline__ unsigned pk4u(float a, float b, float c, float d) {
  unsigned r = __builtin_amdgcn_cvt_pk_u8_f32(a, 0, 0u);
  r = __builtin_amdgcn_cvt_pk_u8_f32(b, 1, r);
  r = __builtin_amdgcn_cvt_pk_u8_f32(c, 2, r);
  return __builtin_amdgcn_cvt_pk_u8_f32(d, 3, r);
}

__device__ __forceinline__ i32x8 wmma_i8(i32x2 a, i32x2 b, i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, true);
}

// O^T = V^T P^T: A = V signed, B = P unsigned
__device__ __forceinline__ i32x8 wmma_i8u8(i32x2 a, i32x2 b, i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false);
}

template <bool B> struct btag { static constexpr bool v = B; };

// the value of the lane 16 away (the other half of a row's lane pair)
__device__ __forceinline__ float swap16(float x) {
#if I8PV_RUNS
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
#else
  return __shfl_xor(x, 16, 32);
#endif
}

// The orthonormal QW-point Hadamard rotation of one Q row, for heads whose K the prologue rotated the same way
// (Q.K is unchanged; the rotation spreads K's channel outliers over all QW dims before int8). A lane holds dims
// 16 dt + 8 lh + e: the e and dt bits rotate in registers, the lh bit with the lane 16 away.
__device__ __forceinline__ void hadamard_q(float (&qv)[QT][8], int lh) {
#pragma unroll
  for (int s = 1; s < 8; s <<= 1)
#pragma unroll
    for (int dt = 0; dt < QT; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        if (!(e & s)) {
          const float a = qv[dt][e], b = qv[dt][e + s];
          qv[dt][e] = a + b;
          qv[dt][e + s] = a - b;
        }
#pragma unroll
  for (int s = 1; s < QT2; s <<= 1)
#pragma unroll
    for (int dt = 0; dt < QT; ++dt)
      if (!(dt & s))
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float a = qv[dt][e], b = qv[dt + s][e];
          qv[dt][e] = a + b;
          qv[dt + s][e] = a - b;
        }
#pragma unroll
  for (int dt = 0; dt < QT; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o = __shfl_xor(qv[dt][e], 16, 32);
      qv[dt][e] = (lh ? o - qv[dt][e] : qv[dt][e] + o) * HSCALE;
    }
#if QTO > 1
  // I - (2 / QTO) * ones: orthogonal, and its own inverse
#pragma unroll
  for (int p = 0; p < QT2; ++p)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float s = 0.f;
#pragma unroll
      for (int o = 0; o < QTO; ++o) s += qv[p + QT2 * o][e];
      s *= 2.0f / QTO;
#pragma unroll
      for (int o = 0; o < QTO; ++o) qv[p + QT2 * o][e] -= s;
    }
#endif
}

template <bool CAUSAL>
__device__ __forceinline__ void i8pv_body(const qo_t* __restrict__ Q, const uint8_t* __restrict__ K8,
                                          const float* __restrict__ SK, const uint8_t* __restrict__ V8T,
                                          const float* __restrict__ SV, const float* __restrict__ VMEAN,
                                          qo_t* __restrict__ O, int H, int Nq, int Nk, int N_pad, float sm_scale
#if I8PV_STRIDED
                                          , int q_rstride, int q_hstride, int q_bstride,
                                          int o_rstride, int o_hstride, int o_bstride
#endif
#if I8PV_MASK
                                          , const uint64_t* __restrict__ CLS, const unsigned* __restrict__ BITS,
                                          const qo_t* __restrict__ BIAS, int Nqm, int chunk, int m_bstride, int m_hstride,
                                          long long b_bstride, long long b_hstride, long long b_rstride
#endif
                                          ) {
  // One LDS buffer: the K tile (BN rows of KSTRIDE bytes), then the V tile (HD rows of VSTRIDE), then the tile's BN
  // key scales. A fragment address is then one per-lane register (ldk, ldv below) plus a small constant.
  __shared__ __attribute__((aligned(16))) uint8_t sAll[BN * KSTRIDE + HD * VSTRIDE + BN * sizeof(float)];
  uint8_t* const sK = sAll;
  float* const sS = (float*)(sAll + BN * KSTRIDE + HD * VSTRIDE);

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, lr = lane & 15, lh = lane >> 4;
#if I8PV_MASK
  // The grid is (chunk row blocks, H, chunks * B): every head takes one chunk of the rows before any takes the next, so the
  // part of a dense mask the heads share stays in the cache instead of being read from memory once per head.
  const int chunks = ((Nq + BM - 1) / BM + chunk - 1) / chunk;
  const int batch = blockIdx.z / chunks, start_m = blockIdx.x + (blockIdx.z % chunks) * chunk;
  if (start_m * BM >= Nq) return;
#else
  const int batch = blockIdx.z, start_m = blockIdx.x;
#endif
  const size_t bh = (size_t)batch * H + blockIdx.y;
#if I8PV_STRIDED
  const size_t qbase = (size_t)batch * (size_t)q_bstride + (size_t)blockIdx.y * (size_t)q_hstride;
  const size_t obase = (size_t)batch * (size_t)o_bstride + (size_t)blockIdx.y * (size_t)o_hstride;
#endif
  const int q0 = start_m * BM + w * 16;
  const int qrow = q0 + lr;
  const int n_tiles = N_pad / BN;
#if I8PV_MASK
  const long long mi = (long long)batch * m_bstride + (long long)blockIdx.y * m_hstride;      // which of the mask's matrices
  const int mrow = Nqm == 1 ? 0 : min(qrow, Nqm - 1);
#endif
  const int j_hi = CAUSAL ? min(n_tiles, 2 * start_m + 2) : n_tiles;
  const int full = CAUSAL ? 2 * start_m : n_tiles;
  // the call flag picks the object
#if I8PV_MIX
#if !I8PV_MASK
  if (SV[HD + 2 * n_tiles] != 0.f) return;
#endif
  const float* const tile_grp = SV + bh * N_pad + HD;
#else
  if (SV[HD + 2 * n_tiles] == 0.f) return;
#endif

  // ---- Q: raw 16-bit -> int8, one scale per token ----
  qo8_t qh[DT];
  float qv[QT][8];
#if I8PV_STRIDED
  const qo_t* qp = Q + qbase + (size_t)qrow * (size_t)q_rstride + 8 * lh;
#else
  const qo_t* qp = Q + (bh * Nq + qrow) * I8PV_IN + 8 * lh;
#endif
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    if (qrow < Nq && (I8PV_IN == HD || 16 * dt + 8 * lh < I8PV_IN)) {
      qh[dt] = *(const qo8_t*)(qp + 16 * dt);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) qh[dt][e] = (qo_t)0.f;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) qv[dt][e] = (float)qh[dt][e];
  }
#pragma unroll
  for (int dt = DT; dt < QT; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) qv[dt][e] = 0.f;
  if (SV[bh * N_pad + HD + 2 * n_tiles + 1] != 0.f) hadamard_q(qv, lh);
  float amax = 0.f;
#pragma unroll
  for (int dt = 0; dt < QT; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) amax = max_keep_nan(amax, fabsf(qv[dt][e]));
  amax = max_keep_nan(amax, __shfl_xor(amax, 16, 32));
  amax = max_keep_nan(amax, 1e-12f);
  const float qinv = I8_MAX / amax;
  const float c_q = sm_scale * LOG2E * (amax / I8_MAX);
  i32x2 qf[QT];
#pragma unroll
  for (int dt = 0; dt < QT; ++dt) {
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = clamp127(rintf(qv[dt][e] * qinv));
    qf[dt] = (i32x2){pk4i(v[0], v[1], v[2], v[3]), pk4i(v[4], v[5], v[6], v[7])};
  }

  // The LDS fragment bases (a ds_load_2addr offset reaches 2040 bytes) held in VGPRs for the whole tile loop.
  // Computed inside the loop, clang forms 3 of K's and 3 of V's again every tile.
  unsigned ldk[K_BASES], ldv[(HD + V_SPAN - 1) / V_SPAN];
#pragma unroll
  for (int q = 0; q < K_BASES; ++q) {
    ldk[q] = (unsigned)(lr * KSTRIDE + 8 * lh + q * (BN / K_BASES) * KSTRIDE);
    asm volatile("" : "+v"(ldk[q]));
  }
#pragma unroll
  for (int q = 0; q < (HD + V_SPAN - 1) / V_SPAN; ++q) {
    ldv[q] = (unsigned)(BN * KSTRIDE + lr * VSTRIDE + 8 * lh + q * V_SPAN * VSTRIDE);
    asm volatile("" : "+v"(ldv[q]));
  }
  // likewise the thread's V staging address and the base of the staged scales
#if HD == 128
  unsigned ldvd = (unsigned)(BN * KSTRIDE + (tid >> 1) * VSTRIDE + (tid & 1) * 32);
#elif HD % 64 == 0
  unsigned ldvd = (unsigned)(BN * KSTRIDE + (tid >> 2) * VSTRIDE + (tid & 3) * 16);
#else
  unsigned ldvd = (unsigned)(BN * KSTRIDE + (tid >> 3) * VSTRIDE + (tid & 7) * 8);
#endif
  asm volatile("" : "+v"(ldvd));
#if !I8PV_RUNS
  unsigned lds0 = (unsigned)(BN * KSTRIDE + HD * VSTRIDE);
  asm volatile("" : "+v"(lds0));
#endif
  // ---- K / V tile -> LDS (one buffer: barrier, load, barrier, compute) ----
  // Each staging address is (tile base, wave-uniform, SGPR pair) + (loop-invariant 32-bit per-thread byte offset,
  // VGPR): the global_load saddr + voffset form, so no 64-bit per-thread pointer is stepped every tile. The bases
  // are integers that advance one tile per stage() call (j runs 0, 1, 2, ... over both tile loops); the empty asm
  // makes each tile's base and offsets opaque (they pass through unchanged), or LSR folds the invariant offset
  // back into a per-thread pointer. The loads name address space 1 (global), which is what the pointers are.
  // Needs (HD - 1) * N_pad + 48 < 2^32.
  typedef const u32x4 __attribute__((address_space(1))) g_u32x4;
  typedef const f32x4 __attribute__((address_space(1))) g_f32x4;
#if HD == 128
  unsigned st_ko = (unsigned)((tid >> 2) * HD + (tid & 3) * 32);
  unsigned st_vo = (unsigned)(tid >> 1) * (unsigned)N_pad + (unsigned)((tid & 1) * 32);
#elif HD % 64 == 0
  unsigned st_ko = (unsigned)((tid >> 2) * HD + (tid & 3) * (HD / 4));
  unsigned st_vo = (unsigned)(tid >> 2) * (unsigned)N_pad + (unsigned)((tid & 3) * 16);
#elif HD % 32
  // K: QW / 4 contiguous bytes of one key per thread. V: HD * 8 pieces of 8 bytes, a thread takes pieces tid,
  // tid + 256, ... below that
  constexpr int NP = (HD + 31) / 32;
  unsigned st_ko = (unsigned)((tid >> 2) * QW + (tid & 3) * (QW / 4));
  unsigned st_vo = (unsigned)(tid >> 3) * (unsigned)N_pad + (unsigned)((tid & 7) * 8);
  const bool last = tid < HD * 8 - 256 * (NP - 1);
#else
  unsigned st_ko = (unsigned)((tid >> 2) * QW + (tid & 3) * (QW / 4));
  unsigned st_vo = (unsigned)(tid >> 3) * (unsigned)N_pad + (unsigned)((tid & 7) * 8);
#endif
  unsigned st_so = (unsigned)(16 * tid);
  uint64_t st_kb = (uint64_t)(K8 + bh * N_pad * QW);
  uint64_t st_vb = (uint64_t)(V8T + bh * HD * N_pad);
  uint64_t st_sb = (uint64_t)(SK + bh * N_pad);
  auto stage = [&](int j) {
    uint64_t kbj = st_kb, vbj = st_vb, sbj = st_sb;
    asm volatile("" : "+s"(kbj));
    asm volatile("" : "+s"(vbj));
    asm volatile("" : "+s"(sbj));
    // the offsets too: a zero-extend hoisted out of the loop is no longer matched as a 32-bit voffset
    asm volatile("" : "+v"(st_ko));
    asm volatile("" : "+v"(st_vo));
    asm volatile("" : "+v"(st_so));
    st_kb = kbj + BN * QW;
    st_vb = vbj + BN;
    st_sb = sbj + BN * sizeof(float);
#if HD == 128
    const u32x4 kr0 = *(g_u32x4*)(kbj + st_ko), kr1 = *(g_u32x4*)(kbj + st_ko + 16);
    const u32x4 vr0 = *(g_u32x4*)(vbj + st_vo), vr1 = *(g_u32x4*)(vbj + st_vo + 16);
    uint8_t* kd = &sK[(tid >> 2) * KSTRIDE + (tid & 3) * 32];
    *(u32x2*)(kd + 0) = kr0.xy;
    *(u32x2*)(kd + 8) = kr0.zw;
    *(u32x2*)(kd + 16) = kr1.xy;
    *(u32x2*)(kd + 24) = kr1.zw;
    uint8_t* vd = sAll + ldvd;
    *(u32x2*)(vd + 0) = vr0.xy;
    *(u32x2*)(vd + 8) = vr0.zw;
    *(u32x2*)(vd + 16) = vr1.xy;
    *(u32x2*)(vd + 24) = vr1.zw;
#elif HD == 64
    // 64 keys x 64 bytes of K and 64 channels x 64 keys of V: 16 bytes of each per thread
    const u32x4 kr = *(g_u32x4*)(kbj + st_ko);
    const u32x4 vr = *(g_u32x4*)(vbj + st_vo);
    uint8_t* kd = &sK[(tid >> 2) * KSTRIDE + (tid & 3) * 16];
    *(u32x2*)(kd + 0) = kr.xy;
    *(u32x2*)(kd + 8) = kr.zw;
    uint8_t* vd = sAll + ldvd;
    *(u32x2*)(vd + 0) = vr.xy;
    *(u32x2*)(vd + 8) = vr.zw;
#elif HD % 32
    typedef const u32x2 __attribute__((address_space(1))) g_u32x2;
    u32x4 kr[QW / 64];
    u32x2 vr[NP];
#pragma unroll
    for (int i = 0; i < QW / 64; ++i) kr[i] = *(g_u32x4*)(kbj + st_ko + 16 * i);
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < NP - 1 || last) vr[i] = *(g_u32x2*)(vbj + (uint64_t)(32 * i) * (uint64_t)N_pad + st_vo);
    uint8_t* kd = &sK[(tid >> 2) * KSTRIDE + (tid & 3) * (QW / 4)];
#pragma unroll
    for (int i = 0; i < QW / 64; ++i) {
      *(u32x2*)(kd + 16 * i) = kr[i].xy;
      *(u32x2*)(kd + 16 * i + 8) = kr[i].zw;
    }
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < NP - 1 || last) *(u32x2*)(sAll + ldvd + i * 32 * VSTRIDE) = vr[i];
#else
    // K: QW / 4 contiguous bytes of one key per thread. V: a 16-byte piece of one channel in each group of 64
    // channels, or an 8-byte piece in each group of 32 where HD is not a multiple of 64.
    typedef const u32x2 __attribute__((address_space(1))) g_u32x2;
    u32x2 kr[QW / 32], vr[HD / 32];
#pragma unroll
    for (int i = 0; i < QW / 64; ++i) {
      typedef const u32x4 __attribute__((address_space(1), aligned(8))) g_u32x4a8;
      const u32x4 x = *(g_u32x4a8*)(kbj + st_ko + 16 * i);
      kr[2 * i] = x.xy;
      kr[2 * i + 1] = x.zw;
    }
#if HD % 64 == 0
#pragma unroll
    for (int i = 0; i < HD / 64; ++i) {
      const u32x4 x = *(g_u32x4*)(vbj + (uint64_t)(64 * i) * (uint64_t)N_pad + st_vo);
      vr[2 * i] = x.xy;
      vr[2 * i + 1] = x.zw;
    }
#else
#if QW % 64
    kr[QW / 32 - 1] = *(g_u32x2*)(kbj + st_ko + 16 * (QW / 64));
#endif
#pragma unroll
    for (int i = 0; i < HD / 32; ++i) vr[i] = *(g_u32x2*)(vbj + (uint64_t)(32 * i) * (uint64_t)N_pad + st_vo);
#endif
    uint8_t* kd = &sK[(tid >> 2) * KSTRIDE + (tid & 3) * (QW / 4)];
    uint8_t* vd = sAll + ldvd;
#pragma unroll
    for (int i = 0; i < QW / 32; ++i) *(u32x2*)(kd + 8 * i) = kr[i];
#pragma unroll
    for (int i = 0; i < HD / 32; ++i) {
#if HD % 64 == 0
      *(u32x2*)(vd + (i / 2) * 64 * VSTRIDE + (i & 1) * 8) = vr[i];
#else
      *(u32x2*)(vd + i * 32 * VSTRIDE) = vr[i];
#endif
    }
#endif
    if (tid < 16)
      *(f32x4*)&sS[4 * tid] = *(g_f32x4*)(sbj + st_so);
  };

  f32x8 acc[DT];
#pragma unroll
  for (int nt = 0; nt < DT; ++nt)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[nt][e] = 0.f;
  // The WMMA seed held in 8 VGPRs for the whole tile loop. As a visible constant clang re-materialises it at each
  // use (8 moves before phase 1 and 8 before phase 3, every tile); the empty asm hides the constant, not the value.
  i32x8 seed8 = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
  asm volatile("" : "+v"(seed8));
  // A non-finite Q row has a NaN or infinite c_q. Its row sum starts as NaN, so the row comes out NaN as under SDPA
  // (the P bytes cannot carry it).
  float m_i = -INFINITY, l_i = __builtin_isfinite(c_q) ? 0.f : __builtin_nanf(""), bias_i = 0.f, R = -INFINITY;
  const float* const fb = SV + bh * N_pad + HD + n_tiles;

#if I8PV_MASK
  // 32 scores of a tile some of this wave's rows do not see in full: the mask's bias added, keys that take no part at -inf
  auto mask_scores = [&](i32x8 (&x)[2], int key0, int st, int j, bool biased) {
    // the row and the lane half made opaque here: the addresses and shifts formed from them are loop-invariant, and clang
    // would otherwise hold them in VGPRs for the whole tile loop
    int mr = mrow, l8 = 8 * lh;
    asm volatile("" : "+v"(mr));
    asm volatile("" : "+v"(l8));
    if (biased) {
      // the bias is in score units; x still lacks the factor c_q, which takes it to log2 units. A group of 8 keys past Nk
      // reads the last one again, and one that straddles Nk up to 14 bytes past the row (i8pv.py keeps those readable).
      const qo_t* const bp = BIAS + (long long)batch * b_bstride + (long long)blockIdx.y * b_hstride + (long long)mr * b_rstride;
      const float to_x = LOG2E / c_q;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const qo8_t b = *(const qo8_u*)(bp + min(key0 + kk * 16 + l8, (Nk - 1) & ~7));
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[kk][e] = __builtin_bit_cast(int, fmaf((float)b[e], to_x, __builtin_bit_cast(float, (int)x[kk][e])));
      }
      if ((j + 1) * BN <= Nk) return;      // a key that takes no part has a bias of -1e4 or less: its weight is 0 already
    }
    const unsigned on = BITS[((mi * Nqm + mr) * n_tiles + j) * 2 + st] >> l8;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        if (!((on >> (kk * 16 + e)) & 1u)) x[kk][e] = (int)0xff800000u;      // -inf
  };
#endif

  // Interior tiles (every key in range, no causal mask) run a copy of the body with no skip or mask code;
  // only those take the group path.
  auto iter = [&](auto bnd, auto g, int j, unsigned cls = 0u) {
    constexpr bool BND = decltype(bnd)::v;
    constexpr bool grp = decltype(g)::v && !BND;
    // Mixed object, interior tile: the group path if the prologue gave this tile group scales, whatever its head
    // (outlier keys are usually a few tiles of a head), else per-token scales. Both keep the score in sci, as the
    // seeded bits or as the scaled fp32 bits, so phase 2 is one code path and nothing else stays live.
    constexpr bool dyn = I8PV_MIX && !BND;
#if I8PV_MIX
    const bool tg = dyn && cls == 0u && tile_grp[j] != 0.f;
#else
    constexpr bool tg = false;
#endif
#if !I8PV_RUNS
    if (j) I8PV_SYNC();
#endif
#if !I8PV_MASK      // (there the loop stages the tile, for the waves that skip it too)
    stage(j);
    I8PV_SYNC();
#endif
    const float* const skb = &sS[8 * lh];

    // ---- phase 1: Q.K, scale, mask, one row max over 64 keys ----
    f32x8 sc[2][2];
    float gq[2][2];
    i32x8 sci[2][2];
    bool skp[2];
    float lmax = -INFINITY;
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const int base = j * BN + st * 32;
      bool skip = false, need_mask = false;
      if (BND) {
        if (CAUSAL) {
          skip = base > q0 + 15;
          need_mask = (j >= full);
        } else {
          skip = base >= Nk;
          need_mask = (base + 32 > Nk);
        }
      }
      skp[st] = skip;
      if (skip) continue;
      if (grp || dyn) {
        sci[st][0] = seed8;
        sci[st][1] = seed8;
      } else
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int e = 0; e < 8; ++e) sci[st][kk][e] = (grp || dyn) ? MAGIC_I : 0;
#pragma unroll
      for (int dt = 0; dt < QT; ++dt)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int row = st * 32 + kk * 16, per = BN / K_BASES;
          const i32x2 a = *(const i32x2*)(sAll + ldk[row / per] + row % per * KSTRIDE + dt * 16);
          sci[st][kk] = wmma_i8(a, qf[dt], sci[st][kk]);
        }
      // two accumulators in flight, without every K fragment hoisted ahead of them
      __builtin_amdgcn_sched_barrier(0);
      if (dyn && !tg) {
        // per-token scales on a seeded score: (bits - 1.5*2^23) is s exactly, so this is (float)s * scale
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const f32x4 k0 = *(const f32x4*)(skb + st * 32 + kk * 16);
          const f32x4 k1 = *(const f32x4*)(skb + st * 32 + kk * 16 + 4);
          const float skv[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float x = (__builtin_bit_cast(float, (int)sci[st][kk][e]) - MAGIC_F) * skv[e];
            sci[st][kk][e] = __builtin_bit_cast(int, x);
#if !I8PV_MASK
            lmax = fmaxf(lmax, x);
#endif
          }
        }
#if I8PV_MASK
        if (cls) mask_scores(sci[st], j * BN + st * 32, st, j, cls == 3u);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int e = 0; e < 8; ++e) lmax = fmaxf(lmax, __builtin_bit_cast(float, (int)sci[st][kk][e]));
#endif
        continue;
      }
      if (grp || tg) {
        // One scale per 16 keys (the group's first key carries it; the prologue wrote the same value for all
        // 16), read as a wave-uniform scalar load. Each seeded score read as fp32 is 1.5*2^23 + s exactly
        // (|s| <= 128*127*127 < 2^22).
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#if !I8PV_RUNS
          // the same four floats from the tile's staged copy of SK in LDS (bit copies), not from global memory
          const float g = *(const float*)(sAll + lds0 + (st * 32 + kk * 16) * sizeof(float));
#else
          const float g = SK[bh * N_pad + (size_t)j * BN + st * 32 + kk * 16];
#endif
          gq[st][kk] = c_q * g;
          // the seeded scores are positive fp32 bit patterns, which order like the integers they are
          int im = sci[st][kk][0];
#pragma unroll
          for (int e = 1; e < 8; ++e) im = max(im, (int)sci[st][kk][e]);
          const float fm = __builtin_bit_cast(float, im);
          lmax = fmaxf(lmax, (fm - MAGIC_F) * g);
        }
        continue;
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const f32x4 k0 = *(const f32x4*)(skb + st * 32 + kk * 16);
        const f32x4 k1 = *(const f32x4*)(skb + st * 32 + kk * 16 + 4);
        const float skv[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[st][kk][e] = (float)sci[st][kk][e] * skv[e];
      }
      if (need_mask) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int key = base + kk * 16 + 8 * lh + e;
            if (CAUSAL ? (key > qrow) : (key >= Nk)) sc[st][kk][e] = -INFINITY;
          }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int e = 0; e < 8; ++e) lmax = fmaxf(lmax, sc[st][kk][e]);
    }
    lmax = fmaxf(lmax, swap16(lmax));
    lmax *= c_q;  // c_q > 0, so max(x) * c_q == max(x * c_q); -inf stays -inf
    const float m_new = fmaxf(m_i, lmax);
#if I8PV_MASK
    // a row that has seen no key yet: so low a reference that its first visible tile moves the frame, however low it scores
    const float m_use = (m_new == -INFINITY) ? -1e30f : m_new;
#else
    const float m_use = (m_new == -INFINITY) ? 0.f : m_new;
#endif
    // this tile's reference: its own row max, clamped 60 below the running max
    const float r_t = fmaxf(lmax, m_use - 60.f);
    m_i = m_new;
    const bool upd = r_t > R;
    const float R_new = upd ? r_t + HEADROOM : R;
    if (__any(upd)) {
      const float g = __builtin_amdgcn_exp2f(R - R_new);
      l_i *= g;
      bias_i *= g;
#pragma unroll
      for (int nt = 0; nt < DT; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[nt][e] *= g;
    }
    R = R_new;
    const float ts = __builtin_amdgcn_exp2f(r_t - R);

    // ---- phase 2: P bytes and their row sum ----
    const float m_off = r_t - P_LOG2;
    unsigned isum = 0u;
    i32x2 pa[2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      if (skp[st]) continue;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        float p[8];
        if (grp) {
          const float cg = fmaf(-MAGIC_F, gq[st][kk], -m_off);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            p[e] = __builtin_amdgcn_exp2f(fmaf(__builtin_bit_cast(float, (int)sci[st][kk][e]), gq[st][kk], cg));
        } else if (dyn) {
          const float a = tg ? gq[st][kk] : c_q;
          const float cg = tg ? fmaf(-MAGIC_F, gq[st][kk], -m_off) : -m_off;
#pragma unroll
          for (int e = 0; e < 8; ++e)
            p[e] = __builtin_amdgcn_exp2f(fmaf(__builtin_bit_cast(float, (int)sci[st][kk][e]), a, cg));
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) p[e] = __builtin_amdgcn_exp2f(fmaf(sc[st][kk][e], c_q, -m_off));
        }
        const unsigned lo = pk4u(p[0], p[1], p[2], p[3]);
        const unsigned hi = pk4u(p[4], p[5], p[6], p[7]);
        isum = __builtin_amdgcn_sad_u8(lo, 0u, isum);
        isum = __builtin_amdgcn_sad_u8(hi, 0u, isum);
        pa[st][kk] = (i32x2){(int)lo, (int)hi};
      }
    }
    float psum = (float)isum;
    psum += swap16(psum);
    l_i = fmaf(psum, ts, l_i);
    const float tv = ts * fb[j];
    bias_i = fmaf(MAGIC_F, tv, bias_i);

    // ---- phase 3: P.V in int32 per 16 channels (seeded), folded into the fp32 output ----
#pragma unroll
    for (int nt = 0; nt < DT; ++nt) {
      i32x8 t = seed8;
#pragma unroll
      for (int st = 0; st < 2; ++st)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const i32x2 b = *(const i32x2*)(sAll + ldv[nt * 16 / V_SPAN] + nt * 16 % V_SPAN * VSTRIDE + st * 32 + kk * 16);
          t = wmma_i8u8(b, pa[st][kk], t);
        }
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[nt][e] = fmaf(__builtin_bit_cast(float, (int)t[e]), tv, acc[nt][e]);
      if (nt & 1) __builtin_amdgcn_sched_barrier(0);
    }
#if I8PV_MASK
    return;
#endif
#if I8PV_RUNS
    // The barrier that fences this tile's LDS reads from the next tile's staging, taken at the end of every tile
    // (one more per block, after the last tile) instead of at the top of every tile but the first.
    I8PV_SYNC();
    // interior tiles: the caller cancels after each run of 8 (see the loops below)
    if (!BND) return;
#endif
    // cancel the accumulated seed every 8 tiles, so it cannot grow with N
    if ((j & 7) == 7) {
#pragma unroll
      for (int nt = 0; nt < DT; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[nt][e] -= bias_i;
      bias_i = 0.f;
    }
  };
  const int j_int = min(j_hi, CAUSAL ? full : Nk / BN);
#if I8PV_MASK
  (void)j_int;
#endif
  int j = 0;
#if I8PV_MASK
  const unsigned wsh = 8u * __builtin_amdgcn_readfirstlane(w);
  const uint64_t* const cls = CLS + (mi * ((Nqm + BM - 1) / BM) + (Nqm == 1 ? 0 : start_m)) * n_tiles;
  uint64_t cnext = cls[0];      // read one tile ahead, so the scalar load is not waited for
  for (; j < n_tiles; ++j) {
    const uint64_t c8 = cnext;
    cnext = cls[min(j + 1, n_tiles - 1)];
    if (c8 != 0x0101010101010101ull) {
      stage(j);
      I8PV_SYNC();
      const unsigned c = (unsigned)(c8 >> wsh) & 0xffu;
      if (c != 1u) iter(btag<false>{}, btag<false>{}, j, c);
      I8PV_SYNC();
    } else {
      st_kb += BN * QW;
      st_vb += BN;
      st_sb += BN * sizeof(float);
    }
    if ((j & 7) == 7) {
#pragma unroll
      for (int nt = 0; nt < DT; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[nt][e] -= bias_i;
      bias_i = 0.f;
    }
  }
#elif I8PV_RUNS
  // Interior tiles in runs that end where (j & 7) == 7 or at j_int, so the tile loop carries one counter and one
  // compare; the seed cancel runs after a run that ended on a multiple of 8, which is after the same tiles.
  while (j < j_int) {
    const int je = min(j_int, (j | 7) + 1);
    for (; j < je; ++j) iter(btag<false>{}, btag<!I8PV_MIX>{}, j);
    if (!(j & 7)) {
#pragma unroll
      for (int nt = 0; nt < DT; ++nt)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[nt][e] -= bias_i;
      bias_i = 0.f;
    }
  }
#elif I8PV_MIX
  // interior tiles pick their scale kind per tile inside the body (see `dyn`)
  for (; j < j_int; ++j) iter(btag<false>{}, btag<false>{}, j);
#else
  for (; j < j_int; ++j) iter(btag<false>{}, btag<true>{}, j);
#endif
#if !I8PV_MASK
  for (; j < j_hi; ++j) iter(btag<true>{}, btag<false>{}, j);
#endif

  // ---- epilogue ----
#pragma unroll
  for (int nt = 0; nt < DT; ++nt)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[nt][e] -= bias_i;
  const float inv = l_i != 0.f ? 1.0f / l_i : 0.f;  // l_i >= 0, or NaN
  if (qrow < Nq) {
#pragma unroll
    for (int nt = 0; nt < DT; ++nt) {
      const int d0 = nt * 16 + 8 * lh;
      const f32x4 s0 = *(const f32x4*)(SV + bh * N_pad + d0), s1 = *(const f32x4*)(SV + bh * N_pad + d0 + 4);
      const float vsv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      qo8_t o;
      // Two forms that compute the same bytes; clang schedules the KV loop differently around them. VMEAN is never
      // null here: the test keeps clang from hoisting the loads above the loop, where they hold 7 more VGPRs for the
      // whole kernel. The strided objects are 0.6-2 % faster with it, the contiguous ones 0.6-0.9 % faster without
      // (kernel time, A/A within 0.3 %).
#if I8PV_MASK
      // a row that may attend to no key is 0, as under SDPA (l_i is 0 there, and > 0 or NaN for any other row)
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = (qo_t)(acc[nt][e] * inv * vsv[e] + (l_i != 0.f ? VMEAN[bh * HD + d0 + e] : 0.f));
#elif I8PV_STRIDED
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = (qo_t)(acc[nt][e] * inv * vsv[e] + (VMEAN ? VMEAN[bh * HD + d0 + e] : 0.f));
#else
      const f32x4 m0 = *(const f32x4*)(VMEAN + bh * HD + d0), m1 = *(const f32x4*)(VMEAN + bh * HD + d0 + 4);
      const float vmv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = (qo_t)(acc[nt][e] * inv * vsv[e] + vmv[e]);
#endif
      if (I8PV_IN != HD && d0 >= I8PV_IN) continue;
#if I8PV_STRIDED
      *(qo8_t*)(O + obase + (size_t)qrow * (size_t)o_rstride + d0) = o;
#else
      *(qo8_t*)(O + (bh * Nq + qrow) * I8PV_IN + d0) = o;
#endif
    }
  }
}

#define I8PV_CAT2(a, b) a##b
#define I8PV_CAT(a, b) I8PV_CAT2(a, b)

#if I8PV_STRIDED
#define I8PV_SARGS , int q_rstride, int q_hstride, int q_bstride, int o_rstride, int o_hstride, int o_bstride
#define I8PV_SPASS , q_rstride, q_hstride, q_bstride, o_rstride, o_hstride, o_bstride
#else
#define I8PV_SARGS
#define I8PV_SPASS
#endif
#if I8PV_MASK
#define I8PV_MARGS , const uint64_t *__restrict__ CLS, const unsigned *__restrict__ BITS, const qo_t *__restrict__ BIAS, \
      int Nqm, int chunk, int m_bstride, int m_hstride, long long b_bstride, long long b_hstride, long long b_rstride
#define I8PV_MPASS , CLS, BITS, BIAS, Nqm, chunk, m_bstride, m_hstride, b_bstride, b_hstride, b_rstride
#else
#define I8PV_MARGS
#define I8PV_MPASS
#endif

#define I8PV_ARGS                                                                                   \
  const qo_t *__restrict__ Q, const uint8_t *__restrict__ K8, const float *__restrict__ SK,         \
      const uint8_t *__restrict__ V8T, const float *__restrict__ SV, const float *__restrict__ VMEAN, \
      qo_t *__restrict__ O, int H, int Nq, int Nk, int N_pad, float sm_scale I8PV_SARGS I8PV_MARGS

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(I8PV_WAVES, I8PV_WAVES)))
I8PV_CAT(I8PV_NAME, _fwd)(I8PV_ARGS) {
  i8pv_body<false>(Q, K8, SK, V8T, SV, VMEAN, O, H, Nq, Nk, N_pad, sm_scale I8PV_SPASS I8PV_MPASS);
}

#if !I8PV_MASK
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(I8PV_WAVES, I8PV_WAVES)))
I8PV_CAT(I8PV_NAME, _fwd_causal)(I8PV_ARGS) {
  i8pv_body<true>(Q, K8, SK, V8T, SV, VMEAN, O, H, Nq, Nk, N_pad, sm_scale I8PV_SPASS I8PV_MPASS);
}
#endif
