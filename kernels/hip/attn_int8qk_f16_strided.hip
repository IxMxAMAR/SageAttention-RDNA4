// attn_int8qk_f16 plus generalised Q/O addressing (explicit row, head and batch element strides).
// Derived from attn_int8qk_f16.hip by literal string substitution.
//
// attn_int8qk_f16 inherits the contiguous `(B*H, N, HD)` Q/O addressing of attn_fp8qk_f16, so it cannot be used
// on a non-contiguous HND view or on NHD `(B, N, H, D)` input.  This kernel takes the (row, head,
// batch) element strides as six integers, so the plane base is `blockIdx.z*bs + blockIdx.y*hs`
// instead of `bh*N*HD`.  With (rs, hs, bs) = (HD, N*HD, H*N*HD) the address is identical to
// attn_int8qk_f16's, and the int8 K fragment load, the iu8 QK phase, the softmax, the fp8 P.V path, the
// folds and the `S` rescale are byte-identical, so a strided or NHD call gives the same result as
// attn_int8qk_f16 on the same data made contiguous HND.
// Symbols attn_int8qk_f16_strided_fwd / _fwd_causal.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int      i32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef float    f32x4 __attribute__((ext_vector_type(4)));
typedef float    f32x8 __attribute__((ext_vector_type(8)));
typedef int      i32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));

#define BM 128
#define BN 64
#define HD 128
#define KSTRIDE 152
#define VSTRIDE 72
#define P_SCALE 448.0f
#define I8_MAX 127.0f
#define LOG2E 1.4426950408889634f

__device__ __forceinline__ int pk4(float a, float b, float c, float d) {
  int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
}

// max of two non-negative floats that keeps a NaN (fmaxf drops it): non-negative floats order like their bits,
// and a NaN's bits sort above +inf. Equal to fmaxf on every finite input.
__device__ __forceinline__ float max_keep_nan(float a, float b) {
  return __int_as_float(max(__float_as_int(a), __float_as_int(b)));
}

__device__ __forceinline__ float clamp448(float x) { return fminf(fmaxf(x, -P_SCALE), P_SCALE); }

// int8 clamp.  The caller rounds to nearest even first, as PR #368's float_to_int8_nearby_gfx12 does.
__device__ __forceinline__ float clamp127(float x) { return fminf(fmaxf(x, -128.0f), 127.0f); }

// Pack 4 already-integral floats into 4 int8 in one VGPR.
//   __builtin_rintf -> v_rndne_f32 (round to nearest even, the same tie rule as nearbyintf and
//                      torch.round; v_cvt_pk_i16_f32 truncates, so the rounding must happen in
//                      float first).
//   (int)           -> v_cvt_i32_f32, truncation, which is exact on an already-integral float.
// clang does not declare __builtin_amdgcn_cvt_pk_i16_f32 for gfx1201, and the bias and byte-select
// semantics of cvt_pk_u8_f32 do not fit, so the bytes are assembled with plain ALU ops.  This runs
// once per lane (16 groups) against a KV loop of ~778 instructions per tile, so it is off the hot
// path.
__device__ __forceinline__ int pk4i(float a, float b, float c, float d) {
  const int ia = (int)__builtin_rintf(a);
  const int ib = (int)__builtin_rintf(b);
  const int ic = (int)__builtin_rintf(c);
  const int id = (int)__builtin_rintf(d);
  return (ia & 0xff) | ((ib & 0xff) << 8) | ((ic & 0xff) << 16) | ((id & 0xff) << 24);
}

// Signed int8 x signed int8 -> int32, no negation, signed accumulator.  The argument order is
// (signA, A, signB, B, C, signAcc).
__device__ __forceinline__ i32x8 wmma_i8(i32x2 a, i32x2 b, i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, true);
}

__device__ __forceinline__ f32x8 wmma(i32x2 a, i32x2 b, f32x8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

template <bool CAUSAL>
__device__ __forceinline__ void attn_body(const _Float16* __restrict__ Q, const uint8_t* __restrict__ K8,
                                           const float* __restrict__ SK, const uint8_t* __restrict__ V8T,
                                           const float* __restrict__ SV, const float* __restrict__ VMEAN,
                                           const float* __restrict__ S,
                                           _Float16* __restrict__ O, int H, int N, int N_pad, float sm_scale,
                                           int q_rstride, int q_hstride, int q_bstride,
                                           int o_rstride, int o_hstride, int o_bstride) {
  __shared__ __attribute__((aligned(16))) uint8_t sK[2][BN * KSTRIDE];
  __shared__ __attribute__((aligned(16))) uint8_t sV[2][HD * VSTRIDE];
  __shared__ __attribute__((aligned(16))) float sS[2][BN];
  __shared__ __attribute__((aligned(16))) float sSV[2][BN];

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, lr = lane & 15, lh = lane >> 4;
  const int start_m = blockIdx.x;
  const size_t bh = (size_t)blockIdx.z * H + blockIdx.y;
  // Generalised (b,h) addressing for Q and O.  `q_rstride` is the element stride between
  // consecutive query rows, `q_hstride` between consecutive heads and `q_bstride` between
  // consecutive batches, so the plane base is not `bh*N*HD` in general.  For a contiguous HND
  // (B,H,N,D) tensor (rs,hs,bs) = (HD, N*HD, H*N*HD) and both addresses below reduce exactly to
  // the attn_int8qk_f16 form.
  const size_t qbase = (size_t)blockIdx.z * (size_t)q_bstride
                     + (size_t)blockIdx.y * (size_t)q_hstride;
  const size_t obase = (size_t)blockIdx.z * (size_t)o_bstride
                     + (size_t)blockIdx.y * (size_t)o_hstride;
  // The per-(b,h) rescale the prologue applied to SV.  CTA-uniform, one load.
  const float Sb = S[bh];
  const int q0 = start_m * BM + w * 16;
  const int qrow = q0 + lr;
  const int n_tiles = N_pad / BN;
  const int j_hi = CAUSAL ? min(n_tiles, 2 * start_m + 2) : n_tiles;
  const int full = CAUSAL ? 2 * start_m : n_tiles;

  // ---- Q: raw fp16 -> e4m3, per-token scale, 8 B fragments ----
  f16x8 qh[8];
  float amax = 0.f;
  const _Float16* qp = Q + qbase + (size_t)qrow * (size_t)q_rstride + 8 * lh;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    if (qrow < N) {
      qh[dt] = *(const f16x8*)(qp + 16 * dt);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) qh[dt][e] = (_Float16)0.f;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) amax = max_keep_nan(amax, fabsf((float)qh[dt][e]));
  }
  amax = max_keep_nan(amax, __shfl_xor(amax, 16, 32));
  amax = max_keep_nan(amax, 1e-12f);
  const float qinv = I8_MAX / amax;
  const float c_q = sm_scale * LOG2E * (amax / I8_MAX);
  i32x2 qf[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = clamp127(rintf((float)qh[dt][e] * qinv));
    qf[dt] = (i32x2){pk4i(v[0], v[1], v[2], v[3]), pk4i(v[4], v[5], v[6], v[7])};
  }

  // ---- staging ----
  u32x4 kr0, kr1, vr0, vr1;
  f32x4 sr = {0.f, 0.f, 0.f, 0.f};
  auto gload = [&](int j) {
    const uint8_t* kp = K8 + (bh * N_pad + (size_t)j * BN + (tid >> 2)) * HD + (tid & 3) * 32;
    kr0 = *(const u32x4*)kp;
    kr1 = *(const u32x4*)(kp + 16);
    const uint8_t* vp = V8T + (bh * HD + (tid >> 1)) * N_pad + (size_t)j * BN + (tid & 1) * 32;
    vr0 = *(const u32x4*)vp;
    vr1 = *(const u32x4*)(vp + 16);
    if (tid < 16)
      sr = *(const f32x4*)(SK + bh * N_pad + (size_t)j * BN + 4 * tid);
    else if (tid < 32)
      sr = *(const f32x4*)(SV + bh * N_pad + (size_t)j * BN + 4 * (tid - 16)) * P_SCALE;
  };
  auto lstore = [&](int s) {
    uint8_t* kd = &sK[s][(tid >> 2) * KSTRIDE + (tid & 3) * 32];
    *(u32x2*)(kd + 0) = kr0.xy;
    *(u32x2*)(kd + 8) = kr0.zw;
    *(u32x2*)(kd + 16) = kr1.xy;
    *(u32x2*)(kd + 24) = kr1.zw;
    uint8_t* vd = &sV[s][(tid >> 1) * VSTRIDE + (tid & 1) * 32];
    *(u32x2*)(vd + 0) = vr0.xy;
    *(u32x2*)(vd + 8) = vr0.zw;
    *(u32x2*)(vd + 16) = vr1.xy;
    *(u32x2*)(vd + 24) = vr1.zw;
    if (tid < 16)
      *(f32x4*)&sS[s][4 * tid] = sr;
    else if (tid < 32)
      *(f32x4*)&sSV[s][4 * (tid - 16)] = sr;
  };

  f32x8 acc[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[nt][e] = 0.f;
  float m_i = -INFINITY, l_i = 0.f;

  gload(0);
  lstore(0);
  __syncthreads();

  for (int j = 0; j < j_hi; ++j) {
    const int s = j & 1;
    const bool more = (j + 1 < j_hi);
    if (more) gload(j + 1);
    const uint8_t* const kb = &sK[s][lr * KSTRIDE + 8 * lh];
    const uint8_t* const vb = &sV[s][lr * VSTRIDE + 8 * lh];
    const float* const skb = &sS[s][8 * lh];
    const float* const svb = &sSV[s][8 * lh];

    // ---------------- phase 1: QK + scale + mask + ONE row max over 64 keys ----------------
    f32x8 sc[2][2];
    i32x8 sci[2][2];
    bool skp[2];
    float lmax = -INFINITY;
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const int base = j * BN + st * 32;
      bool skip, need_mask;
      if (CAUSAL) {
        skip = base > q0 + 15;
        need_mask = (j >= full);
      } else {
        skip = base >= N;
        need_mask = (base + 32 > N);
      }
      skp[st] = skip;
      if (skip) continue;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int e = 0; e < 8; ++e) sci[st][kk][e] = 0;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const i32x2 a = *(const i32x2*)(kb + (st * 32 + kk * 16) * KSTRIDE + dt * 16);
          sci[st][kk] = wmma_i8(a, qf[dt], sci[st][kk]);
        }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const f32x4 k0 = *(const f32x4*)(skb + st * 32 + kk * 16);
        const f32x4 k1 = *(const f32x4*)(skb + st * 32 + kk * 16 + 4);
        const float skv[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[st][kk][e] = (float)sci[st][kk][e] * (c_q * skv[e]);
      }
      // The mask is ONE CTA-uniform branch around the whole 32-element select, so the
      // per-element predicate and the exec scaffolding it drives are skipped entirely whenever
      // `need_mask` is false (137 of 138 iterations at N=8771 c0).  Bit-identical: the same
      // products are formed and the same elements are set to -INFINITY, and `fmaxf` is exact.
      if (need_mask) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int key = base + kk * 16 + 8 * lh + e;
            if (CAUSAL ? (key > qrow) : (key >= N)) sc[st][kk][e] = -INFINITY;
          }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int e = 0; e < 8; ++e) lmax = fmaxf(lmax, sc[st][kk][e]);
    }
    lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 32));
    const float m_new = fmaxf(m_i, lmax);
    const float m_use = (m_new == -INFINITY) ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f(m_i - m_use);
    m_i = m_new;

    // ---------------- phase 2: P = exp2(x - m_use), row sum, pack, ONE rescale ----------------
    float psum = 0.f;
    i32x2 pa[2][2];
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      if (skp[st]) continue;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const f32x4 v0 = *(const f32x4*)(svb + st * 32 + kk * 16);
        const f32x4 v1 = *(const f32x4*)(svb + st * 32 + kk * 16 + 4);
        const float svv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float p[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          p[e] = __builtin_amdgcn_exp2f(sc[st][kk][e] - m_use);
          psum += p[e];
          p[e] *= svv[e];  // svv is already x448 (folded in at staging)
        }
        pa[st][kk] = (i32x2){pk4(p[0], p[1], p[2], p[3]), pk4(p[4], p[5], p[6], p[7])};
      }
    }
    psum += __shfl_xor(psum, 16, 32);
    l_i = l_i * alpha + psum;

    float ar[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) ar[e] = __shfl(alpha, 8 * lh + e, 32);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[nt][e] *= ar[e];

    // ---------------- phase 3: PV ----------------
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      if (skp[st]) continue;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const i32x2 b = *(const i32x2*)(vb + nt * 16 * VSTRIDE + st * 32 + kk * 16);
          acc[nt] = wmma(pa[st][kk], b, acc[nt]);
        }
    }

    if (more) lstore(s ^ 1);
    __syncthreads();
  }

  // ---- epilogue ----
  float inv[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float l = __shfl(l_i, 8 * lh + e, 32);
    // acc is (448/S) * sum(p*v) because the prologue staged SV' = SV/S, so the
    // epilogue must carry S.  With Sb == 1.0f this is fl(1.0f/(l*448)) exactly.
    inv[e] = l != 0.f ? Sb / (l * P_SCALE) : 0.f;  // l >= 0, or NaN
  }
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int d = nt * 16 + lr;
    const float vm = VMEAN ? VMEAN[bh * HD + d] : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = q0 + 8 * lh + e;
      if (row < N) O[obase + (size_t)row * (size_t)o_rstride + d]
          = (_Float16)(acc[nt][e] * inv[e] + vm);
    }
  }
}

#define ATTN_ARGS                                                                                \
  const _Float16 *__restrict__ Q, const uint8_t *__restrict__ K8, const float *__restrict__ SK,   \
      const uint8_t *__restrict__ V8T, const float *__restrict__ SV, const float *__restrict__ VMEAN, \
      const float *__restrict__ S, \
      _Float16 *__restrict__ O, int H, int N, int N_pad, float sm_scale, \
      int q_rstride, int q_hstride, int q_bstride, \
      int o_rstride, int o_hstride, int o_bstride

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6)))
attn_int8qk_f16_strided_fwd(ATTN_ARGS) {
  attn_body<false>(Q, K8, SK, V8T, SV, VMEAN, S, O, H, N, N_pad, sm_scale,
                q_rstride, q_hstride, q_bstride, o_rstride, o_hstride, o_bstride);
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6)))
attn_int8qk_f16_strided_fwd_causal(ATTN_ARGS) {
  attn_body<true>(Q, K8, SK, V8T, SV, VMEAN, S, O, H, N, N_pad, sm_scale,
                q_rstride, q_hstride, q_bstride, o_rstride, o_hstride, o_bstride);
}
