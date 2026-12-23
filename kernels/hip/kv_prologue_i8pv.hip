// K/V quantisation for the attn_i8pv_* kernels. Two launches per call:
//
//   kv_prologue_i8pv_stats1_{f16,bf16} grid (B*H), block 256: the K mean (from every `step`-th row; the caller picks
//                                      ~1024 rows), the V mean and the per-channel V scale s_d = max|v - vmean| / 127
//                                      (from every row); sets the call flag (head 0's SV[HD + 2 nt]) to 1; and
//                                      the head's rotation flag SV[129 + 2 nt]: 1 when K's largest channel range (over
//                                      the same sampled rows) is under 16x the median one. Heads with one dominant K
//                                      channel lose accuracy to the rotation (Q's matching channel is large too).
//                                      K is quantised after an HD-point Hadamard rotation on flagged heads.
//   kv_prologue_i8pv_quant_{f16,bf16}  grid (N_pad/64, B*H), block 256: one 64-key tile per block.
//       K: k - kmean, per-token amax. A 16-key group's scale is the group max; the tile takes group scales if every
//          live key's amax is >= TAU * its group max (a group scale then costs any key at most log2(1/TAU) bits),
//          else per-token scales. SK holds each key's scale either way; the tile flag goes to SV[bh, HD + tile]
//          and a per-token tile clears the call flag. K8 = rne(k / scale), clamped to int8.
//       V: (v - vmean) / s_d, the tile's amax f_j = max / 127 (floored at 1e-4) to SV[bh, HD + nt + tile],
//          V8T = rint(... / f_j) clamped to [-127, 127], stored transposed (BH, HD, N_pad). HD is the head dim, 128 or 64.
//       A quotient x / s is x * y corrected once on its exact residual, y ~ 1 / s (div_y). The tile's bytes go to LDS
//       already transposed, so each thread ends with wide loads and stores of whole V8T row pieces.
//
// K and V may be any view with unit stride along the head dim (strided HND, NHD, fused QKV); padding rows get
// K8 = 0, SK = 1, V8T = 0. SV must hold N_pad >= 130 + 2 nt floats per head (true for N >= 129).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned short u16;
typedef unsigned char  u8;
typedef unsigned long long u64;
typedef _Float16       f16;

#define BN   64        // keys per quant block
#define NT   256       // quant threads per block: 64 rows x 4 lanes
// KVP_HD is the head dim, a multiple of 16 up to 256: 128 here, N in kv_prologue_i8pv_dN.hip, which defines it and
// includes this file.
#ifndef KVP_HD
#define KVP_HD 128
#endif
#define HD   KVP_HD
// KVP_IN is the width of a row of K and V: HD, or 8 less for the head dims 40, 72 and 88 (I8PV_IN in attn_i8pv.h),
// whose last 8 channels are taken as zeros.
#ifndef KVP_IN
#define KVP_IN HD
#endif
#define VT   BN        // quant: LDS row stride of the transposed V tile (bytes)
// QW is the width of K8, as in attn_i8pv.h: HD, or the next power of two for the head dims K is zero-padded at before
// the rotation. V keeps HD channels.
#if HD == 48
#define QW 64
#elif HD == 80 || HD == 96
#define QW 128
#else
#define QW HD
#endif
#define KPL  (QW / 4)       // quant: K values per lane (a row is 4 lanes)
#define WHD  ((HD + 31) / 32 * 32)   // quant: the V row the 4 lanes hold; channels HD .. WHD - 1 are zeros, not stored
#define VPL  (WHD / 4)      // quant: V values per lane
#define SXN  (HD / 8)       // stats1: lanes per row, 8 channels each
#define SYN  (256 / SXN)    // stats1: rows in flight (the 256 - SXN * SYN threads left over stay idle)
// QW / 32 = J2 * JO, a power of two times an odd factor (1, 3 or 5): the rotation is a Hadamard one over 32 * J2 dims
// and a Householder one over the JO copies, the same as attn_i8pv.h's
#define J2   ((QW / 32) & -(QW / 32))
#define JO   (QW / 32 / J2)
#if J2 == 8
#define HSCALE 0.0625f                // 1 / sqrt(32 * J2)
#elif J2 == 4
#define HSCALE 0.08838834764831845f
#elif J2 == 2
#define HSCALE 0.125f
#else
#define HSCALE 0.17677669529663689f
#endif

// max of two non-negative floats that keeps a NaN (fmaxf drops it): non-negative floats order like their bits,
// and a NaN's bits sort above +inf. Equal to fmaxf on every finite input.
__device__ __forceinline__ float max_keep_nan(float a, float b) {
  return __int_as_float(max(__float_as_int(a), __float_as_int(b)));
}

template <typename T> __device__ __forceinline__ T frombits(u16 b) {
  union { u16 u; T f; } x; x.u = b; return x.f;
}

// 8 elements = one 16-byte load
template <typename T>
__device__ __forceinline__ void load8(const T* p, float* out) {
  uint4 u = *(const uint4*)p;
  u16 hh[8];
  *(uint4*)hh = u;
  #pragma unroll
  for (int t = 0; t < 8; t++) out[t] = (float)frombits<T>(hh[t]);
}

__device__ __forceinline__ void nsum(float& s, float& c, float x) {
  const float t = s + x;
  c += (fabsf(s) >= fabsf(x)) ? ((s - t) + x) : ((x - t) + s);
  s = t;
}

// stats1 keeps SU rows in flight per thread: the loads of SU consecutive rows of a row lane are issued
// together and accumulated in row order, so every partial sum, max and min is the one the one-row loop makes.
#define SU 4
template <typename T>
__device__ __forceinline__ void acc8(uint4 u, float* s, float* c, float* mx, float* mn) {
  u16 hh[8];
  *(uint4*)hh = u;
  #pragma unroll
  for (int t = 0; t < 8; t++) {
    const float x = (float)frombits<T>(hh[t]);
    nsum(s[t], c[t], x);
    mx[t] = fmaxf(mx[t], x);
    mn[t] = fminf(mn[t], x);
  }
}

// rows n0, n0 + dn, ... below N of one row lane
template <typename T>
__device__ __forceinline__ void acc_rows(const T* __restrict__ p, long long n0, long long dn, long long N, long long sr,
                                         float* s, float* c, float* mx, float* mn) {
  long long n = n0;
  for (; n + (SU - 1) * dn < N; n += SU * dn) {
    uint4 u[SU];
    #pragma unroll
    for (int j = 0; j < SU; j++) u[j] = *(const uint4*)(p + (n + j * dn) * sr);
    #pragma unroll
    for (int j = 0; j < SU; j++) acc8<T>(u[j], s, c, mx, mn);
  }
  for (; n < N; n += dn) acc8<T>(*(const uint4*)(p + n * sr), s, c, mx, mn);
}

// One block per (b, h): per-channel K mean, V mean and V max / min, the fp32 partial sums of the 16 row lanes
// reduced in fp64 in a fixed order (deterministic). V is read in full; K only every `step`-th row.
template <typename T>
__device__ __forceinline__ void stats1_body(const T* __restrict__ K, const T* __restrict__ V, float* __restrict__ KMEAN,
                                            float* __restrict__ VMEAN, float* __restrict__ SV, long long N, long long N_pad,
                                            long long H, long long step, long long k_sb, long long k_sh, long long k_sr,
                                            long long v_sb, long long v_sh, long long v_sr) {
  __shared__ double rk[SYN][HD], rv[SYN][HD];
  __shared__ float rmx[SYN][HD], rmn[SYN][HD];
  const int tx = threadIdx.x % SXN, ty = threadIdx.x / SXN;
  const int bh = blockIdx.x;
  const int b = (int)(bh / H);
  const int h = (int)(bh - (long long)b * H);
  const long long kb = (long long)b * k_sb + (long long)h * k_sh + 8 * tx;
  const long long vb_ = (long long)b * v_sb + (long long)h * v_sh + 8 * tx;
  float ks[8], kc[8], vs[8], vc[8], mx[8], mn[8], kmx[8], kmn[8];
  #pragma unroll
  for (int t = 0; t < 8; t++) {
    ks[t] = kc[t] = vs[t] = vc[t] = 0.f;
    mx[t] = kmx[t] = -INFINITY;
    mn[t] = kmn[t] = INFINITY;
  }
  // V: every row (its channel max sets the V scale, and a missed outlier would cost its tile 5 bits).
  // K: every `step`-th row; any K mean is exact for attention, so a sample only changes the K ranges.
  const bool on = SXN * SYN == 256 || ty < SYN;
  if (on && (KVP_IN == HD || 8 * tx < KVP_IN)) {
    acc_rows<T>(V + vb_, ty, SYN, N, v_sr, vs, vc, mx, mn);
    acc_rows<T>(K + kb, ty * step, SYN * step, N, k_sr, ks, kc, kmx, kmn);
  }
  #pragma unroll
  for (int t = 0; t < 8 && on; t++) {
    rk[ty][8 * tx + t] = (double)ks[t] + (double)kc[t];
    rv[ty][8 * tx + t] = (double)vs[t] + (double)vc[t];
    rmx[ty][8 * tx + t] = mx[t];
    rmn[ty][8 * tx + t] = mn[t];
  }
  __syncthreads();
  if (threadIdx.x < HD) {
    const int d = threadIdx.x;
    double sk_ = 0.0, sv_ = 0.0;
    float m1 = -INFINITY, m0 = INFINITY;
    for (int i = 0; i < SYN; i++) { sk_ += rk[i][d]; sv_ += rv[i][d]; m1 = fmaxf(m1, rmx[i][d]); m0 = fminf(m0, rmn[i][d]); }
    KMEAN[(long long)bh * HD + d] = (float)(sk_ / (double)((N - 1) / step + 1));
    const float mu = (float)(sv_ / (double)N);
    VMEAN[(long long)bh * HD + d] = mu;
    if (d == 0 && bh == 0) SV[HD + 2 * (N_pad / BN)] = 1.0f;
    SV[(long long)bh * N_pad + d] = __fdiv_rn(fmaxf(fmaxf(m1 - mu, mu - m0), 1e-8f), 127.0f);
  }
  // the rotation flag: K's largest channel range against the median one (the lower of the middle two)
  __shared__ float krg[HD], kmed;
  __syncthreads();
  #pragma unroll
  for (int t = 0; t < 8 && on; t++) {
    rmx[ty][8 * tx + t] = kmx[t];
    rmn[ty][8 * tx + t] = kmn[t];
  }
  __syncthreads();
  if (threadIdx.x < HD) {
    const int d = threadIdx.x;
    float m1 = -INFINITY, m0 = INFINITY;
    for (int i = 0; i < SYN; i++) { m1 = fmaxf(m1, rmx[i][d]); m0 = fminf(m0, rmn[i][d]); }
    krg[d] = m1 - m0;
    if (d == 0) kmed = 0.f;   // stays 0 (no rotation) if non-finite K leaves no element at the middle rank
  }
  __syncthreads();
  if (threadIdx.x < HD) {
    const int d = threadIdx.x;
    int rank = 0;
    for (int i = 0; i < HD; i++) rank += (krg[i] < krg[d]) || (krg[i] == krg[d] && i < d);
    if (rank == HD - KVP_IN + KVP_IN / 2 - 1) kmed = krg[d];   // the channels past KVP_IN rank first (-inf)
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float kpk = 0.f;
    for (int i = 0; i < HD; i++) kpk = fmaxf(kpk, krg[i]);
    SV[(long long)bh * N_pad + HD + 2 * (N_pad / BN) + 1] = kpk < 16.0f * kmed ? 1.0f : 0.0f;
  }
}

#define STATS1_ARGS(T)                                                                                      const T* __restrict__ K, const T* __restrict__ V, float* __restrict__ KMEAN, float* __restrict__ VMEAN,           float* __restrict__ SV, long long N, long long N_pad, long long H, long long step, long long k_sb,            long long k_sh, long long k_sr, long long v_sb, long long v_sh, long long v_sr
#define STATS1_PASS K, V, KMEAN, VMEAN, SV, N, N_pad, H, step, k_sb, k_sh, k_sr, v_sb, v_sh, v_sr

extern "C" __global__ void __launch_bounds__(256) kv_prologue_i8pv_stats1_f16(STATS1_ARGS(f16)) {
  stats1_body<f16>(STATS1_PASS);
}

extern "C" __global__ void __launch_bounds__(256) kv_prologue_i8pv_stats1_bf16(STATS1_ARGS(__bf16)) {
  stats1_body<__bf16>(STATS1_PASS);
}

typedef float    f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void loadf8(const float* p, float* out) {
  const f32x4 a = *(const f32x4*)p, b = *(const f32x4*)(p + 4);
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
  out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

constexpr unsigned long long xor_sel(int m) {
  unsigned long long r = 0;
  for (int i = 0; i < 16; ++i) r |= (unsigned long long)(i ^ m) << (4 * i);
  return r;
}

// the value held by lane (lane ^ M), M a power of two below 32, without the LDS round trip of __shfl_xor
template <int M> __device__ __forceinline__ float lane_xor(float x) {
  const unsigned u = __builtin_bit_cast(unsigned, x);
  if (M == 16)
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
  return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, (unsigned)xor_sel(M),
                                                              (unsigned)(xor_sel(M) >> 32), false, false));
}

// a / b given y ~ 1 / b: the product a * y, corrected once on its exact residual. With the correctly rounded
// reciprocal (the K scale, the V tile scale) this is the correctly rounded quotient unless b's significand is all
// ones (Markstein); with the hardware reciprocal (the V channel scale) it can differ from it only within ~2^-23 ulp
// of a rounding boundary.
__device__ __forceinline__ float div_y(float a, float b, float y) {
  const float q = a * y;
  return fmaf(fmaf(-q, b, a), y, q);
}

// four fp32 values offset by +128 -> four int8 in one word. The pack rounds to nearest, saturates at 0 and 255
// (the int8 clamp) and maps a NaN to 0 (int8 -128).
__device__ __forceinline__ unsigned pk4s(float a, float b, float c, float d) {
  unsigned r = __builtin_amdgcn_cvt_pk_u8_f32(a, 0, 0u);
  r = __builtin_amdgcn_cvt_pk_u8_f32(b, 1, r);
  r = __builtin_amdgcn_cvt_pk_u8_f32(c, 2, r);
  r = __builtin_amdgcn_cvt_pk_u8_f32(d, 3, r);
  return r ^ 0x80808080u;
}

template <typename T>
__device__ __forceinline__ void quant_body(const T* __restrict__ K, const T* __restrict__ V, u8* __restrict__ K8,
                                           float* __restrict__ SK, u8* __restrict__ V8T, float* __restrict__ SV,
                                           const float* __restrict__ MEAN, const float* __restrict__ VMEAN,
                                           long long N, long long N_pad, long long H,
                                           long long k_sb, long long k_sh, long long k_sr,
                                           long long v_sb, long long v_sh, long long v_sr,
                                           float FLOOR, int SUB_MEAN, float TAU) {
  __shared__ __attribute__((aligned(16))) u8 vt[WHD * VT];
  __shared__ float wred[NT / 32];
  __shared__ float gred[NT / 32];
  __shared__ int tok[NT / 32];

  const int tid = threadIdx.x;
  const int rl  = tid >> 2;
  const int q   = tid & 3;
  const long long n = (long long)blockIdx.x * BN + rl;
  const int bh = blockIdx.y;
  const int b = (int)(bh / H);
  const int h = (int)(bh - (long long)b * H);
  const long long kbase = (long long)b * k_sb + (long long)h * k_sh;
  const long long vbase = (long long)b * v_sb + (long long)h * v_sh;
  const bool live = (n < N);
  // a padding row reads the last real row; its results are masked through krow, kinv, vmax and finv below, and
  // its codes are forced to 0 where they are written
  const long long nl = live ? n : N - 1;
  u8* const kdst_row = K8 + ((long long)bh * N_pad + n) * QW;
  const long long nt = N_pad / BN;

  // ---- K ----
  float kv[KPL];
  #pragma unroll
  for (int j = 0; j < KPL / 8; j++) {
    float tmp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (KVP_IN == QW || j * 32 + q * 8 < KVP_IN) load8<T>(K + kbase + nl * k_sr + (long long)j * 32 + (long long)q * 8, tmp);
    #pragma unroll
    for (int t = 0; t < 8; t++) kv[j * 8 + t] = tmp[t];
  }
  if (SUB_MEAN) {
    #pragma unroll
    for (int j = 0; j < KPL / 8; j++) {
      float mu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (KVP_IN == QW || j * 32 + q * 8 < KVP_IN) loadf8(MEAN + (long long)bh * HD + j * 32 + q * 8, mu);
      #pragma unroll
      for (int t = 0; t < 8; t++) kv[j * 8 + t] -= mu[t];
    }
  }
  if (SV[(long long)bh * N_pad + HD + 2 * nt + 1] != 0.0f) {
    #pragma unroll
    for (int s = 1; s < 8 * J2; s <<= 1)
      #pragma unroll
      for (int i = 0; i < KPL; i++)
        if (!(i & s)) {
          const float a = kv[i], c = kv[i + s];
          kv[i] = a + c;
          kv[i + s] = a - c;
        }
    #pragma unroll
    // o - kv or kv + o as one fma with a per-lane sign (the product by +-1 is exact)
    for (int i = 0; i < KPL; i++) kv[i] = fmaf(kv[i], (q & 1) ? -1.0f : 1.0f, lane_xor<1>(kv[i]));
    #pragma unroll
    for (int i = 0; i < KPL; i++) kv[i] = fmaf(kv[i], (q & 2) ? -1.0f : 1.0f, lane_xor<2>(kv[i]));
    #pragma unroll
    for (int i = 0; i < KPL; i++) kv[i] *= HSCALE;
#if JO > 1
    #pragma unroll
    for (int p = 0; p < 8 * J2; p++) {
      float s = 0.0f;
      #pragma unroll
      for (int o = 0; o < JO; o++) s += kv[p + 8 * J2 * o];
      s *= 2.0f / JO;
      #pragma unroll
      for (int o = 0; o < JO; o++) kv[p + 8 * J2 * o] -= s;
    }
#endif
  }
  float kmax = 0.0f;
  #pragma unroll
  for (int t = 0; t < KPL; t++) kmax = max_keep_nan(kmax, fabsf(kv[t]));
  kmax = max_keep_nan(kmax, lane_xor<1>(kmax));
  kmax = max_keep_nan(kmax, lane_xor<2>(kmax));
  const float krow = live ? kmax : 0.0f;
  kmax = krow;
  if (live && !__builtin_isfinite(krow)) {
    for (int t = 0; t < HD / 4; t++) SV[(long long)bh * N_pad + q * (HD / 4) + t] = __builtin_nanf("");
  }
  kmax = fmaxf(kmax, lane_xor<4>(kmax));
  kmax = fmaxf(kmax, lane_xor<8>(kmax));
  kmax = fmaxf(kmax, lane_xor<16>(kmax));
  if ((tid & 31) == 0) gred[tid >> 5] = kmax;
  __syncthreads();
  const float gmax = fmaxf(gred[(tid >> 5) & ~1], gred[(tid >> 5) | 1]);
  const int wall = __all((!live) || krow >= TAU * gmax);
  if ((tid & 31) == 0) tok[tid >> 5] = wall;
  __syncthreads();
  int tile_ok = 1;
  #pragma unroll
  for (int i = 0; i < NT / 32; i++) tile_ok &= tok[i];
  kmax = tile_ok ? gmax : krow;
  if (tid == 0) SV[(long long)bh * N_pad + HD + blockIdx.x] = tile_ok ? 1.0f : 0.0f;
  if (tid == 0 && !tile_ok) atomicMin((int*)&SV[HD + 2 * nt], 0);
  const float sk = fmaxf(__fdiv_rn(kmax, 127.0f), FLOOR);
  if (q == 0) SK[(long long)bh * N_pad + n] = live ? sk : 1.0f;
  const float kinv = live ? __fdiv_rn(1.0f, sk) : 0.0f;
  #pragma unroll
  for (int j = 0; j < KPL / 8; j++) {
    float x[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) {
      x[t] = rintf(div_y(kv[j * 8 + t], sk, kinv)) + 128.0f;
    }
    // (the select: a padding row's kv is the last real row's, and a non-finite one survives the multiply by 0)
    const unsigned lo = live ? pk4s(x[0], x[1], x[2], x[3]) : 0u, hi = live ? pk4s(x[4], x[5], x[6], x[7]) : 0u;
    *(u32x2*)(kdst_row + (long long)j * 32 + q * 8) = (u32x2){lo, hi};
  }

  // ---- V ----
  // (the fences keep clang from hoisting every V load above the K work, which doubles the register count)
  __builtin_amdgcn_sched_barrier(0);
  float vv[VPL];
  #pragma unroll
  for (int j = 0; j < VPL / 8; j++) {
    float tmp[8], mu[8], sd[8];
    if (KVP_IN == WHD || j * 32 + q * 8 < KVP_IN) {
      load8<T>(V + vbase + nl * v_sr + (long long)j * 32 + (long long)q * 8, tmp);
      loadf8(VMEAN + (long long)bh * HD + j * 32 + q * 8, mu);
      loadf8(SV + (long long)bh * N_pad + j * 32 + q * 8, sd);
    } else {
      #pragma unroll
      for (int t = 0; t < 8; t++) { tmp[t] = mu[t] = 0.0f; sd[t] = 1.0f; }
    }
    #pragma unroll
    for (int t = 0; t < 8; t++)
      vv[j * 8 + t] = div_y(tmp[t] - mu[t], sd[t], __builtin_amdgcn_rcpf(sd[t]));
    __builtin_amdgcn_sched_barrier(0);
  }
  float vmax = 0.0f;
  #pragma unroll
  for (int t = 0; t < VPL; t++) vmax = fmaxf(vmax, fabsf(vv[t]));
  vmax = live ? vmax : 0.0f;
  vmax = fmaxf(vmax, lane_xor<1>(vmax));
  vmax = fmaxf(vmax, lane_xor<2>(vmax));
  vmax = fmaxf(vmax, lane_xor<4>(vmax));
  vmax = fmaxf(vmax, lane_xor<8>(vmax));
  vmax = fmaxf(vmax, lane_xor<16>(vmax));
  if ((tid & 31) == 0) wred[tid >> 5] = vmax;
  __syncthreads();
  float bmax = wred[0];
  #pragma unroll
  for (int i = 1; i < NT / 32; i++) bmax = fmaxf(bmax, wred[i]);
  const float fb = fmaxf(__fdiv_rn(bmax, 127.0f), 1e-4f);
  if (tid == 0) SV[(long long)bh * N_pad + HD + nt + blockIdx.x] = fb;
  const float finv = live ? __fdiv_rn(1.0f, fb) : 0.0f;

  // channel d of key rl goes to vt[d][rl]: the tile lands in LDS already transposed
  u8* const vcol = &vt[q * 8 * VT + rl];
  // a padding row clamps to [0, 0], which also turns a NaN (from a non-finite last row, mean or scale) into 0
  const float vlo = live ? -127.0f : 0.0f, vhi = live ? 127.0f : 0.0f;
  #pragma unroll
  for (int j = 0; j < VPL / 8; j++) {
    #pragma unroll
    for (int t = 0; t < 8; t++) {
      float x = rintf(div_y(vv[j * 8 + t], fb, finv));
      x = fminf(fmaxf(x, vlo), vhi);
      vcol[(j * 32 + t) * VT] = (u8)(signed char)x;
    }
  }
  __syncthreads();
  {
#if HD == 128
    const int d  = tid >> 1;
    const int n0 = (tid & 1) * 32;
    const u32x4 r0 = *(const u32x4*)&vt[d * VT + n0], r1 = *(const u32x4*)&vt[d * VT + n0 + 16];
    u8* dst = V8T + (long long)bh * HD * N_pad + (long long)d * N_pad + (long long)blockIdx.x * BN + n0;
    *(u32x4*)(dst)      = r0;
    *(u32x4*)(dst + 16) = r1;
#elif HD % 64 == 0
    const int d  = tid >> 2;
    const int n0 = (tid & 3) * 16;
    u8* dst = V8T + (long long)bh * HD * N_pad + (long long)d * N_pad + (long long)blockIdx.x * BN + n0;
    #pragma unroll
    for (int i = 0; i < HD / 64; i++) {
      const u32x4 r0 = *(const u32x4*)&vt[(d + 64 * i) * VT + n0];
      *(u32x4*)(dst + (long long)(64 * i) * N_pad) = r0;
    }
#else
    const int d  = tid >> 3;
    const int n0 = (tid & 7) * 8;
    u8* dst = V8T + (long long)bh * HD * N_pad + (long long)d * N_pad + (long long)blockIdx.x * BN + n0;
    #pragma unroll
    for (int i = 0; i < WHD / 32; i++)
      if (HD == WHD || d + 32 * i < HD) *(u32x2*)(dst + (long long)(32 * i) * N_pad) = *(const u32x2*)&vt[(d + 32 * i) * VT + n0];
#endif
  }
}

#define QUANT_ARGS(T)                                                                                       \
  const T* __restrict__ K, const T* __restrict__ V, u8* __restrict__ K8, float* __restrict__ SK,            \
      u8* __restrict__ V8T, float* __restrict__ SV, const float* __restrict__ MEAN,                         \
      const float* __restrict__ VMEAN, long long N, long long N_pad, long long H, long long k_sb,           \
      long long k_sh, long long k_sr, long long v_sb, long long v_sh, long long v_sr, float FLOOR,           \
      int SUB_MEAN, float TAU
#define QUANT_PASS K, V, K8, SK, V8T, SV, MEAN, VMEAN, N, N_pad, H, k_sb, k_sh, k_sr, v_sb, v_sh, v_sr, FLOOR, \
                   SUB_MEAN, TAU

extern "C" __global__ void __launch_bounds__(NT) kv_prologue_i8pv_quant_f16(QUANT_ARGS(f16)) {
  quant_body<f16>(QUANT_PASS);
}

extern "C" __global__ void __launch_bounds__(NT) kv_prologue_i8pv_quant_bf16(QUANT_ARGS(__bf16)) {
  quant_body<__bf16>(QUANT_PASS);
}
