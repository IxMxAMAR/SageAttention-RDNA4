// The attention mask as the attn_i8pv_msk_* kernels read it. One launch per masked call.
//
//   mask_i8pv_{bool,f16,bf16}  grid (row blocks, ceil(nt / 32), mask batch * mask heads), block 256.
//
// A mask is bool (true: the key takes part) or additive in score units (0: takes part, -inf or anything at or below
// -1e4: does not, any other value: a bias). Per 64-key tile, a wave holds 16 query rows, each lane half a row (32 keys):
//   BITS[(m * Nqm + row) * nt + tile] (64 bits): bit k is set if key k of the tile takes part in the row;
//   CLS[(m * blocks + block) * nt + tile], byte w: the tile for the 16 rows of wave w of a 128-row block:
//     0 every key takes part with no bias, 1 no key does, 2 read BITS, 3 read BITS and add the mask's values.
// Keys past Nk do not take part. A mask that is the same for every row has Nqm = 1 and one block, its byte w for all w.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef u32x4 u32x4_u __attribute__((aligned(1)));      // a row of a mask starts anywhere

struct tb {      // bool, one byte per key
  typedef uint8_t t;
  static constexpr int WORDS = 8;
  // four 0 / 1 bytes -> four bits
  static __device__ __forceinline__ void word(unsigned x, int i, unsigned& bits, bool& bias) {
    bits |= (((x & 0x01010101u) * 0x10204080u) >> 28) << (4 * i);
  }
  static __device__ __forceinline__ void one(t x, int e, unsigned& bits, bool& bias) { bits |= (unsigned)(x != 0) << e; }
};

template <unsigned NEG1E4, unsigned NEGINF> struct tf {      // a 16-bit float per key
  typedef uint16_t t;
  static constexpr int WORDS = 16;
  static __device__ __forceinline__ void one(t x, int e, unsigned& bits, bool& bias) {
    const bool off = x >= NEG1E4 && x <= NEGINF;      // -inf <= value <= -1e4: negative floats order by their bits
    bits |= (unsigned)!off << e;
    bias |= !off && (x & 0x7fff) != 0;
  }
  static __device__ __forceinline__ void word(unsigned x, int i, unsigned& bits, bool& bias) {
    one((t)x, 2 * i, bits, bias);
    one((t)(x >> 16), 2 * i + 1, bits, bias);
  }
};

template <typename M>
__device__ __forceinline__ void mask_body(const typename M::t* __restrict__ MASK, uint8_t* __restrict__ CLS,
                                          unsigned* __restrict__ BITS, int Nqm, int Nk, int nt, int mh, long long sb,
                                          long long sh, long long sq) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, lr = lane & 15, lh = lane >> 4;
  const int m = blockIdx.z, blocks = (Nqm + 127) / 128;
  const int row = Nqm == 1 ? 0 : blockIdx.x * 128 + w * 16 + lr;
  const bool real = row < Nqm;      // rows past the end agree with whatever the others say
  const typename M::t* const p = MASK + (long long)(m / mh) * sb + (long long)(m % mh) * sh + (long long)(real ? row : 0) * sq;
  const int t0 = blockIdx.y * 32, t1 = min(nt, t0 + 32);
  for (int t = t0; t < t1; ++t) {
    const int key0 = t * 64 + lh * 32;
    unsigned bits = 0u;
    bool bias = false;
    if (real) {
      if (key0 + 32 <= Nk) {
        u32x4 x[M::WORDS / 4];
#pragma unroll
        for (int i = 0; i < M::WORDS / 4; ++i) x[i] = ((const u32x4_u*)(p + key0))[i];
#pragma unroll
        for (int i = 0; i < M::WORDS; ++i) M::word(x[i / 4][i % 4], i, bits, bias);
      } else {
        for (int e = 0; e < 32 && key0 + e < Nk; ++e) M::one(p[key0 + e], e, bits, bias);
      }
      BITS[(((long long)m * Nqm + row) * nt + t) * 2 + lh] = bits;
    }
    const bool all_on = __all(!real || (bits == 0xffffffffu && !bias)), all_off = __all(!real || bits == 0u);
    const int any_bias = __any(real && bias);
    if (lane == 0)
      CLS[(((long long)m * blocks + blockIdx.x) * nt + t) * 8 + w] = all_off ? 1 : all_on ? 0 : any_bias ? 3 : 2;
  }
}

#define MASK_KERNEL(NAME, M)                                                                                       \
  extern "C" __global__ void __launch_bounds__(256)                                                                \
      NAME(const M::t* __restrict__ MASK, uint8_t* __restrict__ CLS, unsigned* __restrict__ BITS, int Nqm, int Nk, \
           int nt, int mh, long long sb, long long sh, long long sq) {                                             \
    mask_body<M>(MASK, CLS, BITS, Nqm, Nk, nt, mh, sb, sh, sq);                                                    \
  }

typedef tf<0xF0E2u, 0xFC00u> tf16;
typedef tf<0xC61Cu, 0xFF80u> tbf16;
MASK_KERNEL(mask_i8pv_bool, tb)
MASK_KERNEL(mask_i8pv_f16, tf16)
MASK_KERNEL(mask_i8pv_bf16, tbf16)
