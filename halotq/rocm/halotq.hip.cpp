// HaloTQ gfx1151 HIP kernels (v3 optimized):
//   - Wave32 DPP WHT128 + a8g128 activation quantizer (F32, F16, fused SwiGLU)
//   - M=1 dense GEMV + fused 2-tile gate+WHT128 + intra-workgroup Split-K (wo)
//   - M=2 streaming-butterfly 2-tile SuDot4 & M=2..16 2-tile wave-local LDS
//     INT8 WMMA verify (chained prev_w, 0 CU tail wave, fused gate+WHT128)
//   - M=1..16 fused MoE gate+up+SwiGLU+WHT128 & 2-tile down (SuDot4 at n=1,2;
//     2-tile WMMA at n=3..16; O(1) LDS expert grouping with folded invalid
//     zero)
//   - M>16 512-thread (16-wave) 128x256 dense & fused routed INT8 WMMA prefill
//     (100% decode utilization, register-cached B fragments, dynamic live
//     tiles, fused SwiGLU+WHT128 epilogue, coalesced float4 stores, 0 spills)
#include "halotq/rocm/halotq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace gufo::models::deepseek41_multidrive::halotq::rocm {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32x4 = __attribute__((__vector_size__(16))) int;
using i32x8 = __attribute__((__vector_size__(32))) int;

__device__ __forceinline__ u32 MadU24(u32 s, u32 a, u32 b) {
  u32 h;
  asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(h) : "v"(s), "v"(a), "v"(b));
  return h;
}

__device__ __forceinline__ int SuDot4(u32 h_u8, u32 x_i8, int acc) {
  return __builtin_amdgcn_sudot4(false, h_u8, true, x_i8, acc, false);
}

__device__ __forceinline__ u32 BroadcastByte(u32 a, int j) {
  const u32 sel = (j == 0)   ? 0x00000000U
                  : (j == 1) ? 0x01010101U
                  : (j == 2) ? 0x02020202U
                             : 0x03030303U;
  return __builtin_amdgcn_perm(0U, a, sel);
}

__device__ __forceinline__ int ByteSumCentered(u32 h) {
  return __builtin_amdgcn_sudot4(false, h & 0x3F3F3F3FU, false, 0x01010101U,
                                 -126, false);
}

// Exact bit-identical i32 -> f32 conversion for |sum| < 2^22 (HaloTQ g=128
// max magnitude is 128 * 126 * 127 = 2,048,256 < 2^21): initializing iu8
// WMMA accumulators at 0x4B400000 (1.5 * 2^23) replaces non-dual-issuing
// v_cvt_f32_i32 with dual-issuable v_sub_f32.
constexpr int kI32ToF32BiasBits = 0x4B400000;
constexpr i32x8 kI32ToF32BiasVec = {
    kI32ToF32BiasBits, kI32ToF32BiasBits, kI32ToF32BiasBits, kI32ToF32BiasBits,
    kI32ToF32BiasBits, kI32ToF32BiasBits, kI32ToF32BiasBits, kI32ToF32BiasBits};

__device__ __forceinline__ float BiasedI32ToF32(int biased) {
#pragma clang fp reassociate(off) contract(off)
  return __builtin_bit_cast(float, biased) - 12582912.0F;
}

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0F + __builtin_amdgcn_exp2f(0x1.715476p+0f * -x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + __builtin_amdgcn_exp2f(0x1.715476p+0f * -x));
}

// Bits of half(sigmoid(acc * wsc)). The product is pinned so that fast-math
// cannot fold wsc into the exponent's constant differently from one prefill
// kernel to another: a token's gate must not depend on its pass's size.
__device__ __forceinline__ u32 SigmoidHalfBits(float acc, float wsc) {
  float x = acc * wsc;
  asm volatile("" : "+v"(x));
  return __builtin_bit_cast(std::uint16_t, __float2half_rn(Sigmoid(x)));
}

// Stores two adjacent columns' halves as one word, from the even lane.
__device__ __forceinline__ void StoreHalfPair(u32 bits, int l16,
                                              __half* __restrict__ row,
                                              int col) {
  const u32 other = __shfl_xor(bits, 1);
  if ((l16 & 1) == 0)
    *reinterpret_cast<u32*>(row + col) = bits | (other << 16);
}

// =============================================================================
// 1. Wave32 DPP WHT128 + a8g128 Quantizer (0 LDS, 0 barriers, 0 spills)
// =============================================================================
__device__ __forceinline__ void Wht128WaveQuant(float v[4], u32* out_q,
                                                float* out_scale) {
  const int lane = threadIdx.x & 31;
  {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = a0 + a1;
    v[1] = a0 - a1;
    v[2] = a2 + a3;
    v[3] = a2 - a3;
  }
  {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = a0 + a2;
    v[2] = a0 - a2;
    v[1] = a1 + a3;
    v[3] = a1 - a3;
  }
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool neg = (lane & mask) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float partner = __shfl_xor(v[j], mask);
      v[j] = neg ? (partner - v[j]) : (v[j] + partner);
    }
  }

  float amax = 0.0F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] *= kInvSqrt128;
    amax = fmaxf(amax, fabsf(v[j]));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, mask));
  }

  const float scale = (amax > 0.0F) ? (amax * (1.0F / 127.0F)) : 0.0F;
  const float inv = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
  u32 packed = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int qi = max(-127, min(127, __float2int_rn(v[j] * inv)));
    packed |= (static_cast<u32>(qi) & 0xFFU) << (j * 8);
  }
  out_q[lane] = packed;
  if (lane == 0) *out_scale = scale;
}

__global__ void Wht128QuantA8F32Kernel(const float* __restrict__ x,
                                       u32* __restrict__ q,
                                       float* __restrict__ xs, int rows,
                                       int K) {
  const int n_groups = K >> 7;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= rows * n_groups) return;
  const int row = wg / n_groups;
  const int g = wg - row * n_groups;
  const float4 f4 = *reinterpret_cast<const float4*>(
      x + static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2));
  float v[4] = {f4.x, f4.y, f4.z, f4.w};
  Wht128WaveQuant(v, q + static_cast<std::size_t>(row) * (K >> 2) + (g << 5),
                  xs + static_cast<std::size_t>(row) * n_groups + g);
}

__global__ void Wht128QuantA8F16Kernel(const __half* __restrict__ x,
                                       u32* __restrict__ q,
                                       float* __restrict__ xs, int rows,
                                       int K) {
  const int n_groups = K >> 7;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= rows * n_groups) return;
  const int row = wg / n_groups;
  const int g = wg - row * n_groups;
  const uint2 raw = *reinterpret_cast<const uint2*>(
      x + static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2));
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  float v[4] = {p0.x, p0.y, p1.x, p1.y};
  Wht128WaveQuant(v, q + static_cast<std::size_t>(row) * (K >> 2) + (g << 5),
                  xs + static_cast<std::size_t>(row) * n_groups + g);
}

__global__ void SwigluWht128QuantA8Kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          const float* __restrict__ route_w,
                                          float limit, u32* __restrict__ q,
                                          float* __restrict__ xs, int rows,
                                          int K) {
  const int n_groups = K >> 7;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= rows * n_groups) return;
  const int row = wg / n_groups;
  const int g = wg - row * n_groups;
  const float rw = route_w ? route_w[row] : 1.0F;
  const std::size_t off =
      static_cast<std::size_t>(row) * K + (g << 7) + (lane << 2);
  const float4 g4 = *reinterpret_cast<const float4*>(gate + off);
  const float4 u4 = *reinterpret_cast<const float4*>(up + off);
  auto act = [&](float gv, float uv) -> float {
    if (limit > 0.0F) {
      gv = fminf(gv, limit);
      uv = fminf(fmaxf(uv, -limit), limit);
    }
    return Silu(gv) * uv * rw;
  };
  float v[4] = {act(g4.x, u4.x), act(g4.y, u4.y), act(g4.z, u4.z),
                act(g4.w, u4.w)};
  Wht128WaveQuant(v, q + static_cast<std::size_t>(row) * (K >> 2) + (g << 5),
                  xs + static_cast<std::size_t>(row) * n_groups + g);
}

// =============================================================================
// 2. Run-Group-Contiguous Bit Loader & State Extractor
// =============================================================================
template <int B>
__device__ __forceinline__ uint2 LoadColBitsGroupWithPrev(
    const u32* __restrict__ p_grp, uint2 old, int lane, u64& lo0, u32& hi0,
    u64& lo1, u32& hi1, u64& lo2, u32& hi2, u64& lo3, u32& hi3) {
  const u32 prev_w[2] = {old.x, old.y};
  constexpr int n_u16 = B / 2;
  u32 pl[n_u16][2];
#pragma unroll
  for (int p = 0; p < n_u16; ++p) {
    const uint2 z =
        *reinterpret_cast<const uint2*>(p_grp + p * 64 + (lane << 1));
    pl[p][0] = z.x;
    pl[p][1] = z.y;
  }
  u32 odd_b = 0;
  if constexpr (B & 1) {
    odd_b = p_grp[n_u16 * 64 + lane];
  }

  auto build = [&](int j, u64& lo, u32& hi) {
    const int sh = (j & 1) * 16;
    const int w = j >> 1;
    lo = 0;
    hi = 0;
#pragma unroll
    for (int p = 0; p < n_u16; ++p) {
      const u32 v16 = (pl[p][w] >> sh) & 0xFFFFU;
      const int bit = p * 16;
      if (bit < 64) {
        lo |= static_cast<u64>(v16) << bit;
      } else {
        hi |= v16 << (bit - 64);
      }
    }
    if constexpr (B & 1) {
      const u32 v8 = (odd_b >> (j * 8)) & 0xFFU;
      constexpr int bit = n_u16 * 16;
      if constexpr (bit < 64) {
        lo |= static_cast<u64>(v8) << bit;
      } else {
        hi |= v8 << (bit - 64);
      }
    }
    const u32 pv = (prev_w[w] >> sh) & 0xFFFFU;
    constexpr int pbit = B * 8;
    if constexpr (pbit <= 48) {
      lo |= static_cast<u64>(pv) << pbit;
    } else if constexpr (pbit == 56) {
      lo |= static_cast<u64>(pv & 0xFFU) << 56;
      hi |= (pv >> 8);
    } else if constexpr (pbit == 64) {
      hi |= pv;
    } else if constexpr (pbit == 80) {
      hi |= pv << 16;
    }
  };
  build(0, lo0, hi0);
  build(1, lo1, hi1);
  build(2, lo2, hi2);
  build(3, lo3, hi3);
  return make_uint2(pl[0][0], pl[0][1]);
}

template <int B>
__device__ __forceinline__ uint2 LoadColBitsGroup(
    const u32* __restrict__ p_grp, const u32* __restrict__ p_prev_grp, int lane,
    u64& lo0, u32& hi0, u64& lo1, u32& hi1, u64& lo2, u32& hi2, u64& lo3,
    u32& hi3) {
  const uint2 old = *reinterpret_cast<const uint2*>(p_prev_grp + (lane << 1));
  return LoadColBitsGroupWithPrev<B>(p_grp, old, lane, lo0, hi0, lo1, hi1, lo2,
                                     hi2, lo3, hi3);
}

__device__ __forceinline__ u32 ExtractState16(u64 lo, u32 hi, int bit_pos) {
  if (bit_pos + 16 <= 64) {
    return static_cast<u32>(lo >> bit_pos) & 0xFFFFU;
  }
  if (bit_pos >= 64) {
    return (hi >> (bit_pos - 64)) & 0xFFFFU;
  }
  return static_cast<u32>((lo >> bit_pos) |
                          (static_cast<u64>(hi) << (64 - bit_pos))) &
         0xFFFFU;
}

__device__ __forceinline__ u32 AlignBitR(u32 lo, u32 hi, int shift) {
  u32 res;
  asm("v_alignbit_b32 %0, %1, %2, %3"
      : "=v"(res)
      : "v"(hi), "v"(lo), "n"(shift));
  return res;
}

template <int BitPos>
__device__ __forceinline__ u32 ExtractState3W(u32 d0, u32 d1, u32 d2) {
  if constexpr (BitPos == 0) {
    return d0 & 0xFFFFU;
  } else if constexpr (BitPos < 16) {
    return (d0 >> BitPos) & 0xFFFFU;
  } else if constexpr (BitPos == 16) {
    return d0 >> 16;
  } else if constexpr (BitPos < 32) {
    return AlignBitR(d0, d1, BitPos) & 0xFFFFU;
  } else if constexpr (BitPos == 32) {
    return d1 & 0xFFFFU;
  } else if constexpr (BitPos < 48) {
    return (d1 >> (BitPos - 32)) & 0xFFFFU;
  } else if constexpr (BitPos == 48) {
    return d1 >> 16;
  } else if constexpr (BitPos < 64) {
    return AlignBitR(d1, d2, BitPos - 32) & 0xFFFFU;
  } else if constexpr (BitPos == 64) {
    return d2 & 0xFFFFU;
  } else {
    return (d2 >> (BitPos - 64)) & 0xFFFFU;
  }
}

__device__ __forceinline__ void LdsBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int B>
struct RawTile {
  uint2 old;
  uint2 pl[B / 2];
  u32 odd_b;
};

template <int B>
__device__ __forceinline__ RawTile<B> LoadRawTile(const u32* __restrict__ p_rg,
                                                  int tin, int lane) {
  const int pin = (tin - 1) & 15;
  const u32* p_grp = p_rg + static_cast<std::size_t>(tin) * (32 * B);
  const u32* p_prev = p_rg + static_cast<std::size_t>(pin) * (32 * B);
  RawTile<B> r;
  r.old = *reinterpret_cast<const uint2*>(p_prev + (lane << 1));
#pragma unroll
  for (int p = 0; p < B / 2; ++p) {
    r.pl[p] = *reinterpret_cast<const uint2*>(p_grp + p * 64 + (lane << 1));
  }
  if constexpr (B & 1) {
    r.odd_b = p_grp[(B / 2) * 64 + lane];
  } else {
    r.odd_b = 0;
  }
  return r;
}

template <int V, int StepBits>
__device__ __forceinline__ void DecodeRawTileToLds(
    const RawTile<(V == 1) ? (2 * StepBits) : StepBits>& r, int lane,
    u32* __restrict__ lds_tile) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  constexpr int Steps = 16 / V;
  if constexpr (V == 1 && StepBits == 5) {
    const u32 d0[4] = {
        __builtin_amdgcn_perm(r.pl[1].x, r.pl[0].x, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[1].x, r.pl[0].x, 0x07060302U),
        __builtin_amdgcn_perm(r.pl[1].y, r.pl[0].y, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[1].y, r.pl[0].y, 0x07060302U)};
    const u32 d1[4] = {
        __builtin_amdgcn_perm(r.pl[3].x, r.pl[2].x, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[3].x, r.pl[2].x, 0x07060302U),
        __builtin_amdgcn_perm(r.pl[3].y, r.pl[2].y, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[3].y, r.pl[2].y, 0x07060302U)};
    const u32 d2[4] = {__builtin_amdgcn_perm(r.old.x, r.pl[4].x, 0x05040100U),
                       __builtin_amdgcn_perm(r.old.x, r.pl[4].x, 0x07060302U),
                       __builtin_amdgcn_perm(r.old.y, r.pl[4].y, 0x05040100U),
                       __builtin_amdgcn_perm(r.old.y, r.pl[4].y, 0x07060302U)};
    auto emit_row = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5;
      const u32 s0 = ExtractState3W<bp>(d0[0], d1[0], d2[0]);
      const u32 s1 = ExtractState3W<bp>(d0[1], d1[1], d2[1]);
      const u32 s2 = ExtractState3W<bp>(d0[2], d1[2], d2[2]);
      const u32 s3 = ExtractState3W<bp>(d0[3], d1[3], d2[3]);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[StIdx * 32 + (lane ^ ((StIdx & 7) << 2))] =
          __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    };
    emit_row.template operator()<0>();
    emit_row.template operator()<1>();
    emit_row.template operator()<2>();
    emit_row.template operator()<3>();
    emit_row.template operator()<4>();
    emit_row.template operator()<5>();
    emit_row.template operator()<6>();
    emit_row.template operator()<7>();
    emit_row.template operator()<8>();
    emit_row.template operator()<9>();
    emit_row.template operator()<10>();
    emit_row.template operator()<11>();
    emit_row.template operator()<12>();
    emit_row.template operator()<13>();
    emit_row.template operator()<14>();
    emit_row.template operator()<15>();
    return;
  }
  if constexpr (V == 2 && StepBits == 8) {
    const u32 d0[4] = {
        __builtin_amdgcn_perm(r.pl[1].x, r.pl[0].x, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[1].x, r.pl[0].x, 0x07060302U),
        __builtin_amdgcn_perm(r.pl[1].y, r.pl[0].y, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[1].y, r.pl[0].y, 0x07060302U)};
    const u32 d1[4] = {
        __builtin_amdgcn_perm(r.pl[3].x, r.pl[2].x, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[3].x, r.pl[2].x, 0x07060302U),
        __builtin_amdgcn_perm(r.pl[3].y, r.pl[2].y, 0x05040100U),
        __builtin_amdgcn_perm(r.pl[3].y, r.pl[2].y, 0x07060302U)};
    const u32 d2[4] = {r.old.x & 0xFFFFU, r.old.x >> 16, r.old.y & 0xFFFFU,
                       r.old.y >> 16};
    auto state_at = [&](int j, int st_i) -> u32 {
      switch (st_i) {
        case 0:
          return __builtin_amdgcn_alignbyte(d2[j], d1[j], 3) & 0xFFFFU;
        case 1:
          return d1[j] >> 16;
        case 2:
          return (d1[j] >> 8) & 0xFFFFU;
        case 3:
          return d1[j] & 0xFFFFU;
        case 4:
          return __builtin_amdgcn_alignbyte(d1[j], d0[j], 3) & 0xFFFFU;
        case 5:
          return d0[j] >> 16;
        case 6:
          return (d0[j] >> 8) & 0xFFFFU;
        default:
          return d0[j] & 0xFFFFU;
      }
    };
#pragma unroll
    for (int st_i = 0; st_i < 8; ++st_i) {
      const u32 s0 = state_at(0, st_i);
      const u32 s1 = state_at(1, st_i);
      const u32 s2 = state_at(2, st_i);
      const u32 s3 = state_at(3, st_i);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 pa01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 pa23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      const int r0 = st_i * 2;
      lds_tile[r0 * 32 + (lane ^ ((r0 & 7) << 2))] =
          __builtin_amdgcn_perm(pa23, pa01, 0x05040100U);

      const u32 b0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA1, kB1)));
      const u32 b1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA1, kB1)));
      const u32 b2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA1, kB1)));
      const u32 b3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA1, kB1)));
      const u32 pb01 = __builtin_amdgcn_perm(b1, b0, 0x00000400U);
      const u32 pb23 = __builtin_amdgcn_perm(b3, b2, 0x00000400U);
      const int r1 = r0 + 1;
      lds_tile[r1 * 32 + (lane ^ ((r1 & 7) << 2))] =
          __builtin_amdgcn_perm(pb23, pb01, 0x05040100U);
    }
    return;
  }

  constexpr int n_u16 = B / 2;
  const u32 prev_w[2] = {r.old.x, r.old.y};
  u64 lo[4];
  u32 hi[4];
  auto build = [&](int j, u64& lo_j, u32& hi_j) {
    const int sh = (j & 1) * 16;
    const int w = j >> 1;
    lo_j = 0;
    hi_j = 0;
#pragma unroll
    for (int p = 0; p < n_u16; ++p) {
      const u32 pw = (w == 0) ? r.pl[p].x : r.pl[p].y;
      const u32 v16 = (pw >> sh) & 0xFFFFU;
      const int bit = p * 16;
      if (bit < 64) {
        lo_j |= static_cast<u64>(v16) << bit;
      } else {
        hi_j |= v16 << (bit - 64);
      }
    }
    if constexpr (B & 1) {
      const u32 v8 = (r.odd_b >> (j * 8)) & 0xFFU;
      constexpr int bit = n_u16 * 16;
      if constexpr (bit < 64) {
        lo_j |= static_cast<u64>(v8) << bit;
      } else {
        hi_j |= v8 << (bit - 64);
      }
    }
    const u32 pv = (prev_w[w] >> sh) & 0xFFFFU;
    constexpr int pbit = B * 8;
    if constexpr (pbit <= 48) {
      lo_j |= static_cast<u64>(pv) << pbit;
    } else if constexpr (pbit == 56) {
      lo_j |= static_cast<u64>(pv & 0xFFU) << 56;
      hi_j |= (pv >> 8);
    } else if constexpr (pbit == 64) {
      hi_j |= pv;
    } else if constexpr (pbit == 80) {
      hi_j |= pv << 16;
    }
  };
  build(0, lo[0], hi[0]);
  build(1, lo[1], hi[1]);
  build(2, lo[2], hi[2]);
  build(3, lo[3], hi[3]);

#pragma unroll
  for (int st_i = 0; st_i < Steps; ++st_i) {
    const int bp = (Steps - 1 - st_i) * StepBits;
    const u32 s0 = ExtractState16(lo[0], hi[0], bp);
    const u32 s1 = ExtractState16(lo[1], hi[1], bp);
    const u32 s2 = ExtractState16(lo[2], hi[2], bp);
    const u32 s3 = ExtractState16(lo[3], hi[3], bp);
    if constexpr (V == 1) {
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[st_i * 32 + (lane ^ ((st_i & 7) << 2))] =
          __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    } else {
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 pa01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 pa23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      const int r0 = st_i * 2;
      lds_tile[r0 * 32 + (lane ^ ((r0 & 7) << 2))] =
          __builtin_amdgcn_perm(pa23, pa01, 0x05040100U);

      const u32 b0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA1, kB1)));
      const u32 b1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA1, kB1)));
      const u32 b2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA1, kB1)));
      const u32 b3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA1, kB1)));
      const u32 pb01 = __builtin_amdgcn_perm(b1, b0, 0x00000400U);
      const u32 pb23 = __builtin_amdgcn_perm(b3, b2, 0x00000400U);
      const int r1 = r0 + 1;
      lds_tile[r1 * 32 + (lane ^ ((r1 & 7) << 2))] =
          __builtin_amdgcn_perm(pb23, pb01, 0x05040100U);
    }
  }
}

template <int V, int StepBits>
__device__ __forceinline__ void DecodeTileToLds(const u32* __restrict__ p_rg,
                                                int tin, int lane,
                                                u32* __restrict__ lds_tile) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  DecodeRawTileToLds<V, StepBits>(LoadRawTile<B>(p_rg, tin, lane), lane,
                                  lds_tile);
}

template<int V, int StepBits>
__device__ __forceinline__ uint2
DecodeTileWithPrevToLds(const u32* __restrict__ p_grp, uint2 old, int lane,
                        u32* __restrict__ lds_tile) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  if constexpr (V == 1 && StepBits == 5) {
    const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
    const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
    const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
    const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
    const uint2 p4 = *reinterpret_cast<const uint2*>(p_grp + 256 + (lane << 1));
    const u32 d0[4] = {
        (p0.x & 0xFFFFU) | (p1.x << 16), (p0.x >> 16) | (p1.x & 0xFFFF0000U),
        (p0.y & 0xFFFFU) | (p1.y << 16), (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
    const u32 d1[4] = {
        (p2.x & 0xFFFFU) | (p3.x << 16), (p2.x >> 16) | (p3.x & 0xFFFF0000U),
        (p2.y & 0xFFFFU) | (p3.y << 16), (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
    const u32 d2[4] = {
        (p4.x & 0xFFFFU) | (old.x << 16), (p4.x >> 16) | (old.x & 0xFFFF0000U),
        (p4.y & 0xFFFFU) | (old.y << 16), (p4.y >> 16) | (old.y & 0xFFFF0000U)};
    auto emit_row = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5;
      const u32 s0 = ExtractState3W<bp>(d0[0], d1[0], d2[0]);
      const u32 s1 = ExtractState3W<bp>(d0[1], d1[1], d2[1]);
      const u32 s2 = ExtractState3W<bp>(d0[2], d1[2], d2[2]);
      const u32 s3 = ExtractState3W<bp>(d0[3], d1[3], d2[3]);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[StIdx * 32 + (lane ^ ((StIdx & 7) << 2))] =
          __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    };
    emit_row.template operator()<0>();
    emit_row.template operator()<1>();
    emit_row.template operator()<2>();
    emit_row.template operator()<3>();
    emit_row.template operator()<4>();
    emit_row.template operator()<5>();
    emit_row.template operator()<6>();
    emit_row.template operator()<7>();
    emit_row.template operator()<8>();
    emit_row.template operator()<9>();
    emit_row.template operator()<10>();
    emit_row.template operator()<11>();
    emit_row.template operator()<12>();
    emit_row.template operator()<13>();
    emit_row.template operator()<14>();
    emit_row.template operator()<15>();
    return p0;
  }
  if constexpr (V == 2 && StepBits == 8) {
    const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
    const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
    const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
    const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
    const u32 d0[4] = {
        (p0.x & 0xFFFFU) | (p1.x << 16), (p0.x >> 16) | (p1.x & 0xFFFF0000U),
        (p0.y & 0xFFFFU) | (p1.y << 16), (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
    const u32 d1[4] = {
        (p2.x & 0xFFFFU) | (p3.x << 16), (p2.x >> 16) | (p3.x & 0xFFFF0000U),
        (p2.y & 0xFFFFU) | (p3.y << 16), (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
    const u32 d2[4] = {old.x & 0xFFFFU, old.x >> 16, old.y & 0xFFFFU,
                       old.y >> 16};
    auto state_at = [&](int j, int st_i) -> u32 {
      switch (st_i) {
        case 0:
          return __builtin_amdgcn_alignbyte(d2[j], d1[j], 3) & 0xFFFFU;
        case 1:
          return d1[j] >> 16;
        case 2:
          return (d1[j] >> 8) & 0xFFFFU;
        case 3:
          return d1[j] & 0xFFFFU;
        case 4:
          return __builtin_amdgcn_alignbyte(d1[j], d0[j], 3) & 0xFFFFU;
        case 5:
          return d0[j] >> 16;
        case 6:
          return (d0[j] >> 8) & 0xFFFFU;
        default:
          return d0[j] & 0xFFFFU;
      }
    };
#pragma unroll
    for (int st_i = 0; st_i < 8; ++st_i) {
      const u32 s0 = state_at(0, st_i);
      const u32 s1 = state_at(1, st_i);
      const u32 s2 = state_at(2, st_i);
      const u32 s3 = state_at(3, st_i);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 pa01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 pa23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      const int r0 = st_i * 2;
      lds_tile[r0 * 32 + (lane ^ ((r0 & 7) << 2))] =
          __builtin_amdgcn_perm(pa23, pa01, 0x05040100U);

      const u32 b0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA1, kB1)));
      const u32 b1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA1, kB1)));
      const u32 b2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA1, kB1)));
      const u32 b3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA1, kB1)));
      const u32 pb01 = __builtin_amdgcn_perm(b1, b0, 0x00000400U);
      const u32 pb23 = __builtin_amdgcn_perm(b3, b2, 0x00000400U);
      const int r1 = r0 + 1;
      lds_tile[r1 * 32 + (lane ^ ((r1 & 7) << 2))] =
          __builtin_amdgcn_perm(pb23, pb01, 0x05040100U);
    }
    return p0;
  }
  RawTile<B> r;
  r.old = old;
#pragma unroll
  for (int p = 0; p < B / 2; ++p) {
    r.pl[p] = *reinterpret_cast<const uint2*>(p_grp + p * 64 + (lane << 1));
  }
  if constexpr (B & 1) {
    r.odd_b = p_grp[(B / 2) * 64 + lane];
  } else {
    r.odd_b = 0;
  }
  DecodeRawTileToLds<V, StepBits>(r, lane, lds_tile);
  return r.pl[0];
}

__device__ __forceinline__ uint2 LoadAndAccum1D5WithPrev(
    const u32* __restrict__ p_grp, uint2 old, int lane, u32 a, int corr,
    int part[16]) {
  const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
  const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
  const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
  const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  const uint2 p4 = *reinterpret_cast<const uint2*>(p_grp + 256 + (lane << 1));
  const u32 d0[4] = {(p0.x & 0xFFFFU) | (p1.x << 16),
                     (p0.x >> 16) | (p1.x & 0xFFFF0000U),
                     (p0.y & 0xFFFFU) | (p1.y << 16),
                     (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
  const u32 d1[4] = {(p2.x & 0xFFFFU) | (p3.x << 16),
                     (p2.x >> 16) | (p3.x & 0xFFFF0000U),
                     (p2.y & 0xFFFFU) | (p3.y << 16),
                     (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
  const u32 d2[4] = {(p4.x & 0xFFFFU) | (old.x << 16),
                     (p4.x >> 16) | (old.x & 0xFFFF0000U),
                     (p4.y & 0xFFFFU) | (old.y << 16),
                     (p4.y >> 16) | (old.y & 0xFFFF0000U)};
  int acc[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 ax = ((a >> (8 * j)) & 0xFFU) * 0x01010101U;
    auto step = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5;
      const u32 s = ExtractState3W<bp>(d0[j], d1[j], d2[j]);
      acc[StIdx] = SuDot4(MadU24(s, kA0, kB0) & 0x3F3F3F3FU, ax, acc[StIdx]);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    step.template operator()<4>();
    step.template operator()<5>();
    step.template operator()<6>();
    step.template operator()<7>();
    step.template operator()<8>();
    step.template operator()<9>();
    step.template operator()<10>();
    step.template operator()<11>();
    step.template operator()<12>();
    step.template operator()<13>();
    step.template operator()<14>();
    step.template operator()<15>();
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    part[i] = acc[i] - corr;
  }
  return p0;
}

__device__ __forceinline__ uint2 LoadAndAccumB8WithPrev(
    const u32* __restrict__ p_grp, uint2 old, int lane, u32 a, int corr,
    int part[16]) {
  const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
  const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
  const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
  const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  const u32 d0[4] = {(p0.x & 0xFFFFU) | (p1.x << 16),
                     (p0.x >> 16) | (p1.x & 0xFFFF0000U),
                     (p0.y & 0xFFFFU) | (p1.y << 16),
                     (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
  const u32 d1[4] = {(p2.x & 0xFFFFU) | (p3.x << 16),
                     (p2.x >> 16) | (p3.x & 0xFFFF0000U),
                     (p2.y & 0xFFFFU) | (p3.y << 16),
                     (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
  const u32 d2[4] = {old.x & 0xFFFFU, old.x >> 16, old.y & 0xFFFFU,
                     old.y >> 16};
  int acc[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 ax = ((a >> (8 * j)) & 0xFFU) * 0x01010101U;
    const u32 s[8] = {
        __builtin_amdgcn_alignbyte(d2[j], d1[j], 3) & 0xFFFFU,
        d1[j] >> 16,
        (d1[j] >> 8) & 0xFFFFU,
        d1[j] & 0xFFFFU,
        __builtin_amdgcn_alignbyte(d1[j], d0[j], 3) & 0xFFFFU,
        d0[j] >> 16,
        (d0[j] >> 8) & 0xFFFFU,
        d0[j] & 0xFFFFU,
    };
#pragma unroll
    for (int st_i = 0; st_i < 8; ++st_i) {
      acc[st_i * 2] =
          SuDot4(MadU24(s[st_i], kA0, kB0) & 0x3F3F3F3FU, ax, acc[st_i * 2]);
      acc[st_i * 2 + 1] = SuDot4(MadU24(s[st_i], kA1, kB1) & 0x3F3F3F3FU, ax,
                                 acc[st_i * 2 + 1]);
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    part[i] = acc[i] - corr;
  }
  return p0;
}

template <int V, int StepBits>
__device__ __forceinline__ void AccumTileGemv(const u64 lo[4], const u32 hi[4],
                                              u32 a, int corr,
                                              int part[16]) {
  constexpr int Steps = 16 / V;
  int acc[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 ax = ((a >> (8 * j)) & 0xFFU) * 0x01010101U;
    const u64 lj = lo[j];
    const u32 hj = hi[j];
#pragma unroll
    for (int st_i = 0; st_i < Steps; ++st_i) {
      const u32 state = ExtractState16(lj, hj, (Steps - 1 - st_i) * StepBits);
      if constexpr (V == 1) {
        acc[st_i] =
            SuDot4(MadU24(state, kA0, kB0) & 0x3F3F3F3FU, ax, acc[st_i]);
      } else {
        acc[st_i * 2] =
            SuDot4(MadU24(state, kA0, kB0) & 0x3F3F3F3FU, ax, acc[st_i * 2]);
        acc[st_i * 2 + 1] = SuDot4(MadU24(state, kA1, kB1) & 0x3F3F3F3FU, ax,
                                   acc[st_i * 2 + 1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    part[i] = acc[i] - corr;
  }
}

// Progressive butterfly wave32 reduction: collapses 16 outputs across 32 lanes
// using DPP quad_perm (zero LDS/bpermute) for widths 1 & 2, then 3 shuffles
// (16 total cross-lane ops vs 80 ds_bpermute_b32, plus coalesced loads/stores).
//
// The reduction runs on each 128-column group's integer partial sums, before
// the float accumulate. Integer addition is exact in any order, so one-token
// GEMV gets the same total per group as the verify kernels' iu8 WMMA and then
// takes the same float steps: verify passes match one-token decoding bit for
// bit (`hy4_eval_probe --passcheck N`), whatever the lane count or row count.
__device__ __forceinline__ int DppQuadXor1(int x) {
  return __builtin_amdgcn_mov_dpp(x, 0xB1, 0xF, 0xF, true);
}

__device__ __forceinline__ int DppQuadXor2(int x) {
  return __builtin_amdgcn_mov_dpp(x, 0x4E, 0xF, 0xF, true);
}

__device__ __forceinline__ int Reduce16HalfWave(const int s[16], int lane) {
  int t1[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int send = (lane & 1) ? s[2 * k] : s[2 * k + 1];
    const int keep = (lane & 1) ? s[2 * k + 1] : s[2 * k];
    t1[k] = keep + DppQuadXor1(send);
  }
  int t2[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int send = (lane & 2) ? t1[2 * k] : t1[2 * k + 1];
    const int keep = (lane & 2) ? t1[2 * k + 1] : t1[2 * k];
    t2[k] = keep + DppQuadXor2(send);
  }
  int t3[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int send = (lane & 4) ? t2[2 * k] : t2[2 * k + 1];
    const int keep = (lane & 4) ? t2[2 * k + 1] : t2[2 * k];
    t3[k] = keep + __shfl_xor(send, 4);
  }
  const int send = (lane & 8) ? t3[0] : t3[1];
  const int keep = (lane & 8) ? t3[1] : t3[0];
  return keep + __shfl_xor(send, 8);
}

// Returns full 32-lane sum of s[lane & 15] in every lane (coalesced on 0..15).
__device__ __forceinline__ int Reduce16To16Lanes(const int s[16], int lane) {
  const int half = Reduce16HalfWave(s, lane);
  return half + __shfl_xor(half, 16);
}

// Returns full 32-lane sum of s0[lane] (lanes 0..15) and s1[lane-16] (lanes 16..31).
__device__ __forceinline__ int Reduce32To32Lanes(const int s0[16],
                                                   const int s1[16],
                                                   int lane) {
  const int h0 = Reduce16HalfWave(s0, lane);
  const int h1 = Reduce16HalfWave(s1, lane);
  const int send = (lane & 16) ? h0 : h1;
  const int keep = (lane & 16) ? h1 : h0;
  return keep + __shfl_xor(send, 16);
}

// Streaming-butterfly 1D5 (V=1, StepBits=5) for R rows over 1 tile (16
// outputs). Progressively collapses via DPP/shfl so live accumulator VGPRs stay
// minimal, and returns p0 for register-chained prev_w.
template<int R>
__device__ __forceinline__ uint2 Stream1D5Tile(const u32* __restrict__ p_grp,
                                               uint2 old, int lane,
                                               const u32 a[R],
                                               const int corr[R],
                                               int half_out[R]) {
  const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
  const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
  const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
  const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  const uint2 p4 = *reinterpret_cast<const uint2*>(p_grp + 256 + (lane << 1));
  const u32 d0[4] = {
      (p0.x & 0xFFFFU) | (p1.x << 16), (p0.x >> 16) | (p1.x & 0xFFFF0000U),
      (p0.y & 0xFFFFU) | (p1.y << 16), (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
  const u32 d1[4] = {
      (p2.x & 0xFFFFU) | (p3.x << 16), (p2.x >> 16) | (p3.x & 0xFFFF0000U),
      (p2.y & 0xFFFFU) | (p3.y << 16), (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
  const u32 d2[4] = {
      (p4.x & 0xFFFFU) | (old.x << 16), (p4.x >> 16) | (old.x & 0xFFFF0000U),
      (p4.y & 0xFFFFU) | (old.y << 16), (p4.y >> 16) | (old.y & 0xFFFF0000U)};

  auto eval_out = [&]<int StIdx>(int out[R]) {
    constexpr int bp = (15 - StIdx) * 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
      out[r] = -corr[r];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const u32 s = ExtractState3W<bp>(d0[j], d1[j], d2[j]);
      const u32 w = MadU24(s, kA0, kB0) & 0x3F3F3F3FU;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        out[r] = SuDot4(w, BroadcastByte(a[r], j), out[r]);
      }
    }
  };

  auto pair2 = [&]<int Base>(int t1[R]) {
    int e0[R], e1[R];
    eval_out.template operator()<Base>(e0);
    eval_out.template operator()<Base + 1>(e1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int send = (lane & 1) ? e0[r] : e1[r];
      const int keep = (lane & 1) ? e1[r] : e0[r];
      t1[r] = keep + DppQuadXor1(send);
    }
  };

  auto quad4 = [&]<int Base>(int t2[R]) {
    int a0[R], a1[R];
    pair2.template operator()<Base>(a0);
    pair2.template operator()<Base + 2>(a1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int send = (lane & 2) ? a0[r] : a1[r];
      const int keep = (lane & 2) ? a1[r] : a0[r];
      t2[r] = keep + DppQuadXor2(send);
    }
  };

  auto oct8 = [&]<int Base>(int t3[R]) {
    int q0[R], q1[R];
    quad4.template operator()<Base>(q0);
    quad4.template operator()<Base + 4>(q1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int send = (lane & 4) ? q0[r] : q1[r];
      const int keep = (lane & 4) ? q1[r] : q0[r];
      t3[r] = keep + __shfl_xor(send, 4);
    }
  };

  int o0[R], o1[R];
  oct8.template operator()<0>(o0);
  oct8.template operator()<8>(o1);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int send = (lane & 8) ? o0[r] : o1[r];
    const int keep = (lane & 8) ? o1[r] : o0[r];
    half_out[r] = keep + __shfl_xor(send, 8);
  }
  return p0;
}

// Streaming-butterfly B8 (V=2, StepBits=8) for R rows over 1 tile (16 outputs).
template<int R>
__device__ __forceinline__ uint2 StreamB8Tile(const u32* __restrict__ p_grp,
                                              uint2 old, int lane,
                                              const u32 a[R], const int corr[R],
                                              int half_out[R]) {
  const uint2 p0 = *reinterpret_cast<const uint2*>(p_grp + (lane << 1));
  const uint2 p1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
  const uint2 p2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
  const uint2 p3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  const u32 d0[4] = {
      (p0.x & 0xFFFFU) | (p1.x << 16), (p0.x >> 16) | (p1.x & 0xFFFF0000U),
      (p0.y & 0xFFFFU) | (p1.y << 16), (p0.y >> 16) | (p1.y & 0xFFFF0000U)};
  const u32 d1[4] = {
      (p2.x & 0xFFFFU) | (p3.x << 16), (p2.x >> 16) | (p3.x & 0xFFFF0000U),
      (p2.y & 0xFFFFU) | (p3.y << 16), (p2.y >> 16) | (p3.y & 0xFFFF0000U)};
  const u32 d2[4] = {old.x & 0xFFFFU, old.x >> 16, old.y & 0xFFFFU,
                     old.y >> 16};

  auto step_pair = [&]<int StI>(int t1[R]) {
    int ev[R], od[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ev[r] = -corr[r];
      od[r] = -corr[r];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      u32 s;
      if constexpr (StI == 0)
        s = __builtin_amdgcn_alignbyte(d2[j], d1[j], 3) & 0xFFFFU;
      else if constexpr (StI == 1)
        s = d1[j] >> 16;
      else if constexpr (StI == 2)
        s = (d1[j] >> 8) & 0xFFFFU;
      else if constexpr (StI == 3)
        s = d1[j] & 0xFFFFU;
      else if constexpr (StI == 4)
        s = __builtin_amdgcn_alignbyte(d1[j], d0[j], 3) & 0xFFFFU;
      else if constexpr (StI == 5)
        s = d0[j] >> 16;
      else if constexpr (StI == 6)
        s = (d0[j] >> 8) & 0xFFFFU;
      else
        s = d0[j] & 0xFFFFU;
      const u32 w0 = MadU24(s, kA0, kB0) & 0x3F3F3F3FU;
      const u32 w1 = MadU24(s, kA1, kB1) & 0x3F3F3F3FU;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const u32 ax = BroadcastByte(a[r], j);
        ev[r] = SuDot4(w0, ax, ev[r]);
        od[r] = SuDot4(w1, ax, od[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int send = (lane & 1) ? ev[r] : od[r];
      const int keep = (lane & 1) ? od[r] : ev[r];
      t1[r] = keep + DppQuadXor1(send);
    }
  };

  auto quad4 = [&]<int Base>(int t2[R]) {
    int a0[R], a1[R];
    step_pair.template operator()<Base>(a0);
    step_pair.template operator()<Base + 1>(a1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int send = (lane & 2) ? a0[r] : a1[r];
      const int keep = (lane & 2) ? a1[r] : a0[r];
      t2[r] = keep + DppQuadXor2(send);
    }
  };

  auto oct8 = [&]<int Base>(int t3[R]) {
    int q0[R], q1[R];
    quad4.template operator()<Base>(q0);
    quad4.template operator()<Base + 2>(q1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int send = (lane & 4) ? q0[r] : q1[r];
      const int keep = (lane & 4) ? q1[r] : q0[r];
      t3[r] = keep + __shfl_xor(send, 4);
    }
  };

  int o0[R], o1[R];
  oct8.template operator()<0>(o0);
  oct8.template operator()<4>(o1);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int send = (lane & 8) ? o0[r] : o1[r];
    const int keep = (lane & 8) ? o1[r] : o0[r];
    half_out[r] = keep + __shfl_xor(send, 8);
  }
  return p0;
}

// Row scale and optional addend, shared by the dense decode and verify kernels:
// the explicit fma keeps contraction from differing between them.
__device__ __forceinline__ void StoreDense(float acc, float wsc,
                                           std::size_t idx,
                                           float* __restrict__ y_f32,
                                           __half* __restrict__ y_f16,
                                           float* __restrict__ gate_y,
                                           const float* __restrict__ add) {
  if (gate_y) {
    gate_y[idx] *= Sigmoid(acc * wsc);
    return;
  }
  const float val = add ? __builtin_fmaf(acc, wsc, add[idx]) : acc * wsc;
  if (y_f32) y_f32[idx] = val;
  if (y_f16) y_f16[idx] = __float2half_rn(val);
}

// Split-K: both dense kernels cut the K groups into the same kSplitParts
// ranges and add the partial sums in the same order.
constexpr int kSplitParts = 8;

__device__ __forceinline__ float AddOrdered(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
  return a + b;
}

// =============================================================================
// 3. M=1 Dense GEMV (standard + intra-workgroup Split-K for low-N wide-K)
// =============================================================================
template <int V, int StepBits>
__global__ void HaloTqGemvM1Kernel(const u32* __restrict__ w,
                                   const float* __restrict__ ws,
                                   const u32* __restrict__ x,
                                   const float* __restrict__ xs,
                                   float* __restrict__ y_f32,
                                   __half* __restrict__ y_f16,
                                   float* __restrict__ gate_y,
                                   const float* __restrict__ add, int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int run = t >> 4;
  const int tin = t & 15;
  const int pin = (tin - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);

  float sum = 0.0F;
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const int col = (g << 7) + (lane << 2);
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[col >> 2];
    int part[16];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin) * (32 * 10) + (lane << 1));
      LoadAndAccum1D5WithPrev(p_rg + static_cast<std::size_t>(tin) * (32 * 10),
                              old0, lane, a, corr, part);
    } else if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin) * (32 * 8) + (lane << 1));
      LoadAndAccumB8WithPrev(p_rg + static_cast<std::size_t>(tin) * (32 * 8),
                             old0, lane, a, corr, part);
    } else {
      u64 lo[4];
      u32 hi[4];
      LoadColBitsGroup<B>(p_rg + static_cast<std::size_t>(tin) * (32 * B),
                          p_rg + static_cast<std::size_t>(pin) * (32 * B), lane,
                          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3],
                          hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part);
    }
    sum = __builtin_fmaf(
        static_cast<float>(Reduce16To16Lanes(part, lane)), xs[g], sum);
  }

  if (lane < 16) {
    const std::size_t idx = static_cast<std::size_t>(t) * 16 + lane;
    StoreDense(sum, ws[idx], idx, y_f32, y_f16, gate_y, add);
  }
}

// Intra-workgroup Split-K=8 2-tile-per-wave M=1 GEMV for low-N wide-K dense
// matrices (e.g., wo 3072x16384: 96 blocks x 8 waves = 768 waves = 9.6
// waves/SIMD, 1 KiB LDS, register-chained prev_w halves p_prev_grp loads!).
template <int V, int StepBits, int S>
__global__ void __launch_bounds__(S * 32)
    HaloTqGemvM1SplitKKernel(const u32* __restrict__ w,
                             const float* __restrict__ ws,
                             const u32* __restrict__ x,
                             const float* __restrict__ xs,
                             float* __restrict__ y_f32,
                             __half* __restrict__ y_f16,
                             float* __restrict__ gate_y,
                             const float* __restrict__ add, int K) {
  static_assert(S == kSplitParts);
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  __shared__ float partial[S][32];

  const int pair = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int run = pair >> 3;
  const int tin0 = (pair & 7) * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);

  const int ng = K >> 7;
  const int chunk = (ng + S - 1) / S;
  const int g0 = wave * chunk;
  const int g1 = min(ng, g0 + chunk);
  float sum = 0.0F;
#pragma unroll 1
  for (int g = g0; g < g1; ++g) {
    const int col = (g << 7) + (lane << 2);
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[col >> 2];
    int part0[16];
    int part1[16];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 10) + (lane << 1));
      const uint2 next_prev = LoadAndAccum1D5WithPrev(
          p_rg + static_cast<std::size_t>(tin0) * (32 * 10), old0, lane, a, corr,
          part0);
      LoadAndAccum1D5WithPrev(p_rg + static_cast<std::size_t>(tin1) * (32 * 10),
                              next_prev, lane, a, corr, part1);
    } else if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 8) + (lane << 1));
      const uint2 next_prev = LoadAndAccumB8WithPrev(
          p_rg + static_cast<std::size_t>(tin0) * (32 * 8), old0, lane, a, corr,
          part0);
      LoadAndAccumB8WithPrev(p_rg + static_cast<std::size_t>(tin1) * (32 * 8),
                             next_prev, lane, a, corr, part1);
    } else {
      u64 lo[4];
      u32 hi[4];
      const uint2 next_prev = LoadColBitsGroup<B>(
          p_rg + static_cast<std::size_t>(tin0) * (32 * B),
          p_rg + static_cast<std::size_t>(pin0) * (32 * B), lane, lo[0], hi[0],
          lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part0);
      LoadColBitsGroupWithPrev<B>(
          p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part1);
    }
    sum = __builtin_fmaf(
        static_cast<float>(Reduce32To32Lanes(part0, part1, lane)), xs[g], sum);
  }

  partial[wave][lane] = sum;
  __syncthreads();

  if (wave == 0) {
    float tot = 0.0F;
#pragma unroll
    for (int s = 0; s < S; ++s) tot = AddOrdered(tot, partial[s][lane]);
    const std::size_t idx = static_cast<std::size_t>(pair) * 32 + lane;
    StoreDense(tot, ws[idx], idx, y_f32, y_f16, gate_y, add);
  }
}

// M=1 2-tile-per-wave GEMV with fused gate_y *= sigmoid(out) -> WHT128 ->
// a8g128: 128 cols/block = 1 exact WHT128 group, chained prev_w, zero global
// gate_y writes.
template<int V, int StepBits>
__global__ void HaloTqGemvM1GateQuant2TileKernel(
    const u32* __restrict__ w, const float* __restrict__ ws,
    const u32* __restrict__ x, const float* __restrict__ xs,
    const float* __restrict__ gate_y, u32* __restrict__ q_xq,
    float* __restrict__ q_xs, int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  __shared__ float s_val[128];

  const int blk_x = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);

  float sum = 0.0F;
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[(g << 5) + lane];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    int tot = 0;
    if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 10) + (lane << 1));
      const u32 av[1] = {a};
      const int cv[1] = {corr};
      int h0[1], h1[1];
      const uint2 next_prev =
          Stream1D5Tile<1>(p_rg + static_cast<std::size_t>(tin0) * (32 * 10),
                           old0, lane, av, cv, h0);
      Stream1D5Tile<1>(p_rg + static_cast<std::size_t>(tin1) * (32 * 10),
                       next_prev, lane, av, cv, h1);
      const int send = (lane & 16) ? h0[0] : h1[0];
      const int keep = (lane & 16) ? h1[0] : h0[0];
      tot = keep + __shfl_xor(send, 16);
    } else if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 8) + (lane << 1));
      const u32 av[1] = {a};
      const int cv[1] = {corr};
      int h0[1], h1[1];
      const uint2 next_prev =
          StreamB8Tile<1>(p_rg + static_cast<std::size_t>(tin0) * (32 * 8),
                          old0, lane, av, cv, h0);
      StreamB8Tile<1>(p_rg + static_cast<std::size_t>(tin1) * (32 * 8),
                      next_prev, lane, av, cv, h1);
      const int send = (lane & 16) ? h0[0] : h1[0];
      const int keep = (lane & 16) ? h1[0] : h0[0];
      tot = keep + __shfl_xor(send, 16);
    } else {
      u64 lo[4];
      u32 hi[4];
      int part0[16];
      int part1[16];
      const uint2 next_prev = LoadColBitsGroup<B>(
          p_rg + static_cast<std::size_t>(tin0) * (32 * B),
          p_rg + static_cast<std::size_t>(pin0) * (32 * B), lane, lo[0], hi[0],
          lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part0);
      LoadColBitsGroupWithPrev<B>(
          p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part1);
      tot = Reduce32To32Lanes(part0, part1, lane);
    }
    sum = __builtin_fmaf(static_cast<float>(tot), xs[g], sum);
  }

  const int col_local = wave * 32 + lane;
  const std::size_t idx = static_cast<std::size_t>(blk_x) * 128 + col_local;
  s_val[col_local] = gate_y[idx] * Sigmoid(sum * ws[idx]);
  LdsBarrier();
  if (wave == 0) {
    const float4 f4 = *reinterpret_cast<const float4*>(&s_val[lane << 2]);
    float v[4] = {f4.x, f4.y, f4.z, f4.w};
    Wht128WaveQuant(v, q_xq + (blk_x << 5), q_xs + blk_x);
  }
}

// M=2 streaming-butterfly 2-tile-per-wave GEMV for 1D5 (V=1, StepBits=5):
// 128 cols/block (0 CU tail wave on N=16384), chained prev_w, optional fused
// gate_y -> WHT128 -> quant_out.
__global__ void HaloTqDenseGemv2Row2Tile1D5Kernel(
    const u32* __restrict__ w, const float* __restrict__ ws,
    const u32* __restrict__ x, const float* __restrict__ xs,
    float* __restrict__ y_f32, __half* __restrict__ y_f16,
    float* __restrict__ gate_y, const float* __restrict__ add,
    u32* __restrict__ q_xq, float* __restrict__ q_xs, int N, int K) {
  constexpr int B = 10;
  __shared__ float s_val[2][128];

  const int blk_x = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const int n_groups = K >> 7;
  const int k_words = K >> 2;

  float sum[2] = {};
#pragma unroll 1
  for (int g = 0; g < n_groups; ++g) {
    const int col_w = (g << 5) + lane;
    const u32 a[2] = {x[col_w], x[k_words + col_w]};
    const int corr[2] = {SuDot4(0x7E7E7E7EU, a[0], 0),
                         SuDot4(0x7E7E7E7EU, a[1], 0)};
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const uint2 old0 = *reinterpret_cast<const uint2*>(
        p_rg + static_cast<std::size_t>(pin0) * (32 * B) + (lane << 1));
    int h0[2], h1[2];
    const uint2 next_prev =
        Stream1D5Tile<2>(p_rg + static_cast<std::size_t>(tin0) * (32 * B), old0,
                         lane, a, corr, h0);
    Stream1D5Tile<2>(p_rg + static_cast<std::size_t>(tin1) * (32 * B),
                     next_prev, lane, a, corr, h1);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int send = (lane & 16) ? h0[r] : h1[r];
      const int keep = (lane & 16) ? h1[r] : h0[r];
      const int tot = keep + __shfl_xor(send, 16);
      const float s = xs[static_cast<std::size_t>(r) * n_groups + g];
      sum[r] = __builtin_fmaf(static_cast<float>(tot), s, sum[r]);
    }
  }

  const int col_local = wave * 32 + lane;
  const int col_n = blk_x * 128 + col_local;
  const float wsc = ws[col_n];
  if (q_xq) {
    s_val[0][col_local] = gate_y[col_n] * Sigmoid(sum[0] * wsc);
    s_val[1][col_local] =
        gate_y[static_cast<std::size_t>(N) + col_n] * Sigmoid(sum[1] * wsc);
    LdsBarrier();
    if (wave < 2) {
      const float4 f4 =
          *reinterpret_cast<const float4*>(&s_val[wave][lane << 2]);
      float v[4] = {f4.x, f4.y, f4.z, f4.w};
      Wht128WaveQuant(
          v, q_xq + static_cast<std::size_t>(wave) * (N >> 2) + (blk_x << 5),
          q_xs + static_cast<std::size_t>(wave) * (N >> 7) + blk_x);
    }
    return;
  }
  StoreDense(sum[0], wsc, col_n, y_f32, y_f16, gate_y, add);
  StoreDense(sum[1], wsc, static_cast<std::size_t>(N) + col_n, y_f32, y_f16,
             gate_y, add);
}

// =============================================================================
// 4. M=2..16 2-Tile-Per-Wave Wave-Local LDS INT8 WMMA Verify Kernel:
//    128 cols/block (0 CU tail wave on N=16384), chained prev_w halves old-tile
//    reads, BiasedI32ToF32 avoids v_cvt_f32_i32, optional fused gate_y ->
//    WHT128.
// =============================================================================
template<int V, int StepBits>
__global__ void HaloTqVerifyWmma16TwoTileKernel(
    const u32* __restrict__ w, const float* __restrict__ ws,
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    float* __restrict__ Y_f32, __half* __restrict__ Y_f16,
    float* __restrict__ gate_y, const float* __restrict__ add,
    u32* __restrict__ q_xq, float* __restrict__ q_xs, int M, int N, int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  union Shared {
    alignas(16) u32 lds_w[4][16][32];  // 8 KiB
    float epi[4][128];                 // 2 KiB
  };
  __shared__ Shared smem;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const int n_groups = K >> 7;
  const int row_x = (l16 < M) ? l16 : 0;
  const std::int8_t* x_base = X + static_cast<std::size_t>(row_x) * K;

  float acc0[8] = {};
  float acc1[8] = {};
#pragma unroll 1
  for (int g = 0; g < n_groups; ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const uint2 old0 = *reinterpret_cast<const uint2*>(
        p_rg + static_cast<std::size_t>(pin0) * (32 * B) + (lane << 1));
    const uint2 next_prev = DecodeTileWithPrevToLds<V, StepBits>(
        p_rg + static_cast<std::size_t>(tin0) * (32 * B), old0, lane,
        &smem.lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c0 = kI32ToF32BiasVec;
    const std::int8_t* x_ptr = x_base + (g << 7);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
          &smem.lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
      c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                      c0, false);
    }

    DecodeTileWithPrevToLds<V, StepBits>(
        p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
        &smem.lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
          &smem.lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
      c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                      c1, false);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 2 * e + half;
      const float s =
          (m < M) ? xs[static_cast<std::size_t>(m) * n_groups + g] : 0.0F;
      acc0[e] = __builtin_fmaf(BiasedI32ToF32(c0[e]), s, acc0[e]);
      acc1[e] = __builtin_fmaf(BiasedI32ToF32(c1[e]), s, acc1[e]);
    }
  }

  const int col_local0 = wave * 32 + l16;
  const int col_local1 = col_local0 + 16;
  const int col0 = blk_x * 128 + col_local0;
  const int col1 = col0 + 16;
  const float wsc0 = ws[col0];
  const float wsc1 = ws[col1];
  if (q_xq) {
    for (int base_r = 0; base_r < M; base_r += 4) {
      LdsBarrier();
      const int e0 = base_r >> 1;
#pragma unroll
      for (int de = 0; de < 2; ++de) {
        const int e = e0 + de;
        const int m = 2 * e + half;
        if (m < M) {
          const int lr = m - base_r;
          const std::size_t row_off = static_cast<std::size_t>(m) * N;
          smem.epi[lr][col_local0] =
              gate_y[row_off + col0] * Sigmoid(acc0[e] * wsc0);
          smem.epi[lr][col_local1] =
              gate_y[row_off + col1] * Sigmoid(acc1[e] * wsc1);
        }
      }
      LdsBarrier();
      const int r = base_r + wave;
      if (r < M) {
        const float4 f4 =
            *reinterpret_cast<const float4*>(&smem.epi[wave][lane << 2]);
        float v[4] = {f4.x, f4.y, f4.z, f4.w};
        Wht128WaveQuant(
            v, q_xq + static_cast<std::size_t>(r) * (N >> 2) + (blk_x << 5),
            q_xs + static_cast<std::size_t>(r) * (N >> 7) + blk_x);
      }
    }
    return;
  }

#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int m = 2 * e + half;
    if (m < M) {
      const std::size_t row_off = static_cast<std::size_t>(m) * N;
      StoreDense(acc0[e], wsc0, row_off + col0, Y_f32, Y_f16, gate_y, add);
      StoreDense(acc1[e], wsc1, row_off + col1, Y_f32, Y_f16, gate_y, add);
    }
  }
}

// Intra-workgroup Split-K M=2..16 WMMA verify for low-N wide-K dense
// matrices (e.g., wo 3072x16384: 192 blocks x 4 waves = 768 waves = 19.2/CU!).
template<int V, int StepBits, int S>
__global__ void __launch_bounds__(S * 32) HaloTqVerifyWmma16SplitKKernel(
    const u32* __restrict__ w, const float* __restrict__ ws,
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    float* __restrict__ Y_f32, __half* __restrict__ Y_f16,
    float* __restrict__ gate_y, const float* __restrict__ add, int M, int N,
    int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  static_assert(kSplitParts % S == 0);
  constexpr int kParts = kSplitParts / S;  // GEMV parts per wave

  union SharedMem {
    alignas(16) u32 lds_w[S][16][32];
    float partial[kSplitParts][16][16];
  };
  __shared__ SharedMem smem;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.x);
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int run = t >> 4;
  const int tin = t & 15;
  const u32* p_run =
      w + static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const int n_groups = K >> 7;
  const int chunk = (n_groups + kSplitParts - 1) / kSplitParts;

  const int row_x = (l16 < M) ? l16 : 0;
  const std::int8_t* x_base = X + static_cast<std::size_t>(row_x) * K;

  float acc[kParts][8] = {};
#pragma unroll
  for (int p = 0; p < kParts; ++p) {
    const int g0 = (wave * kParts + p) * chunk;
    const int g1 = min(n_groups, g0 + chunk);
#pragma unroll 1
    for (int g = g0; g < g1; ++g) {
      const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
      DecodeTileToLds<V, StepBits>(p_rg, tin, lane, &smem.lds_w[wave][0][0]);
      __builtin_amdgcn_wave_barrier();

      i32x8 c = kI32ToF32BiasVec;
      const std::int8_t* x_ptr = x_base + (g << 7);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
        const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
            &smem.lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                       c, false);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 2 * e + half;
        const float s =
            (m < M) ? xs[static_cast<std::size_t>(m) * n_groups + g] : 0.0F;
        acc[p][e] = __builtin_fmaf(BiasedI32ToF32(c[e]), s, acc[p][e]);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int p = 0; p < kParts; ++p) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      smem.partial[wave * kParts + p][2 * e + half][l16] = acc[p][e];
    }
  }
  __syncthreads();

  if (wave == 0) {
    const int col_n = t * 16 + l16;
    const float wsc = ws[col_n];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 2 * e + half;
      if (m < M) {
        float tot = 0.0F;
#pragma unroll
        for (int s = 0; s < kSplitParts; ++s) {
          tot = AddOrdered(tot, smem.partial[s][m][l16]);
        }
        const std::size_t idx = static_cast<std::size_t>(m) * N + col_n;
        StoreDense(tot, wsc, idx, Y_f32, Y_f16, gate_y, add);
      }
    }
  }
}

// Compact 64x128 (8-wave, 25 KiB LDS, 32 acc VGPRs) Dense Prefill for low-N
// matrices like wo (3072x16384): 24 blocks at M<=64, 48 blocks at M=128 with
// full 16 waves/CU occupancy and software-pipelined X + W prefetching!
template<int V, int StepBits, bool OutSigmoidF16 = false>
__global__ void __launch_bounds__(256, 2)
    HaloTqWmmaPrefill64x128Kernel(const std::int8_t* __restrict__ X,
                                  const float* __restrict__ xs,
                                  const u32* __restrict__ w,
                                  const float* __restrict__ ws,
                                  float* __restrict__ Y_f32,
                                  __half* __restrict__ Y_f16, int M, int N,
                                  int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  __shared__ alignas(16) u32 lds_x[64][32];
  __shared__ alignas(16) u32 lds_w[8][16][32];
  __shared__ float s_xs[64];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run_blk = blk_x >> 1;
  const int tin = (blk_x & 1) * 8 + wave;
  const int m_block = static_cast<int>(blockIdx.y) * 64;
  const int m_cnt = min(64, M - m_block);
  const int live = (m_cnt + 15) >> 4;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;         // 0..31
  const int load_c = (tid & 7) << 2;   // 0, 4, ..., 28

  const u32* p_run =
      w + static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);

  const int gr0 = m_block + load_r;
  const int gr1 = gr0 + 32;
  const int gr_s = m_block + tid;
  const std::int8_t* xp0 =
      (gr0 < M) ? (X + static_cast<std::size_t>(gr0) * K + load_c * 4) : nullptr;
  const std::int8_t* xp1 =
      (gr1 < M) ? (X + static_cast<std::size_t>(gr1) * K + load_c * 4) : nullptr;
  const float* xsp =
      (tid < 64 && gr_s < M) ? (xs + static_cast<std::size_t>(gr_s) * n_groups)
                             : nullptr;

  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, tin, lane);

  float acc[4][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const int sw_load_c = load_c ^ ((load_r & 7) << 2);
    *reinterpret_cast<uint4*>(&lds_x[load_r][sw_load_c]) = xv0;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 32][sw_load_c]) = xv1;
    if (tid < 64) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &lds_w[wave][0][0]);
    LdsBarrier();

    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), tin, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int t0 = p * 2;
      if (t0 >= live) break;
      const int t1 = t0 + 1;
      const bool has1 = (t1 < live);
      const int xm0 = t0 * 16 + l16;
      const int xm1 = t1 * 16 + l16;
      i32x8 c0 = kI32ToF32BiasVec;
      i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const i32x4 b_vec =
            *reinterpret_cast<const i32x4*>(&lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
        const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][(ks ^ (l16 & 7)) * 4]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b_vec,
                                                        c0, false);
        if (has1) {
          const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][(ks ^ (l16 & 7)) * 4]);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b_vec,
                                                          c1, false);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t0][e] = __builtin_fmaf(BiasedI32ToF32(c0[e]),
                                    s_xs[t0 * 16 + 2 * e + half], acc[t0][e]);
        if (has1) {
          acc[t1][e] = __builtin_fmaf(BiasedI32ToF32(c1[e]),
                                      s_xs[t1 * 16 + 2 * e + half], acc[t1][e]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  const int col_n = blk_x * 128 + wave * 16 + l16;
  const float wsc = ws[col_n];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t >= live) break;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row_m = m_block + t * 16 + 2 * e + half;
      if (row_m < M) {
        const std::size_t row_at = static_cast<std::size_t>(row_m) * N;
        if constexpr (OutSigmoidF16) {
          StoreHalfPair(SigmoidHalfBits(acc[t][e], wsc), l16, Y_f16 + row_at,
                        col_n);
        } else {
          const float val = acc[t][e] * wsc;
          if (Y_f32)
            Y_f32[row_at + col_n] = val;
          if (Y_f16)
            Y_f16[row_at + col_n] = __float2half_rn(val);
        }
      }
    }
  }
}

// =============================================================================
// 5. M>16 Dense Prefill: 512-Thread (16-Wave) 128x256 INT8 WMMA
//    All 16 waves decode 1 HaloTQ tile each (= 1 full 256-row run), cache
//    b_vec[8] in VGPRs, and iterate over live 16-row M tiles.
// =============================================================================
template<int V, int StepBits, bool OutSigmoidF16 = false>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqWmmaPrefill128x256Kernel(const std::int8_t* __restrict__ X,
                                   const float* __restrict__ xs,
                                   const u32* __restrict__ w,
                                   const float* __restrict__ ws,
                                   float* __restrict__ Y_f32,
                                   __half* __restrict__ Y_f16, int M, int N,
                                   int K) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  __shared__ alignas(16) u32 lds_x[128][32];
  __shared__ alignas(16) u32 lds_w[16][16][32];
  __shared__ float s_xs[128];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  // L2-swizzled block order: sweep 4 weight runs across all M tiles so each
  // 256-row run stays hot in L2 across all M tiles (up to 16x less DRAM traffic).
  const int n_runs = N >> 8;
  const int m_tiles = (M + 127) >> 7;
  const int lin = static_cast<int>(blockIdx.y) * n_runs +
                  static_cast<int>(blockIdx.x);
  constexpr int kChunkN = 4;
  const int grp = lin / (kChunkN * m_tiles);
  const int rem = lin - grp * (kChunkN * m_tiles);
  const int n_here = min(kChunkN, n_runs - grp * kChunkN);
  const int m_tile = rem / n_here;
  const int run_blk = grp * kChunkN + (rem - m_tile * n_here);

  const int m_block = m_tile * 128;
  const int m_cnt = min(128, M - m_block);
  const int live = (m_cnt + 15) >> 4;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const u32* p_run =
      w + static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);

  const int gr0 = m_block + load_r;
  const int gr1 = gr0 + 64;
  const int gr_s = m_block + tid;
  const std::int8_t* xp0 =
      (gr0 < M) ? (X + static_cast<std::size_t>(gr0) * K + load_c * 4) : nullptr;
  const std::int8_t* xp1 =
      (gr1 < M) ? (X + static_cast<std::size_t>(gr1) * K + load_c * 4) : nullptr;
  const float* xsp =
      (tid < 128 && gr_s < M) ? (xs + static_cast<std::size_t>(gr_s) * n_groups)
                              : nullptr;

  // Software-pipelined prefetch for g = 0
  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, wave, lane);

  float acc[8][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const int sw_load_c = load_c ^ ((load_r & 7) << 2);
    *reinterpret_cast<uint4*>(&lds_x[load_r][sw_load_c]) = xv0;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 64][sw_load_c]) = xv1;
    if (tid < 128) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &lds_w[wave][0][0]);
    LdsBarrier();

    // Overlap g+1 global loads with g's WMMA phase (LdsBarrier does not wait vmcnt!)
    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), wave, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t0 = p * 2;
      if (t0 >= live) break;
      const int t1 = t0 + 1;
      const bool has1 = (t1 < live);
      const int xm0 = t0 * 16 + l16;
      const int xm1 = t1 * 16 + l16;
      i32x8 c0 = kI32ToF32BiasVec;
      i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const i32x4 b_vec =
            *reinterpret_cast<const i32x4*>(&lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
        const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][(ks ^ (l16 & 7)) * 4]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b_vec,
                                                        c0, false);
        if (has1) {
          const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][(ks ^ (l16 & 7)) * 4]);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b_vec,
                                                          c1, false);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t0][e] = __builtin_fmaf(BiasedI32ToF32(c0[e]),
                                    s_xs[t0 * 16 + 2 * e + half], acc[t0][e]);
        if (has1) {
          acc[t1][e] = __builtin_fmaf(BiasedI32ToF32(c1[e]),
                                      s_xs[t1 * 16 + 2 * e + half], acc[t1][e]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  const int col_n = run_blk * 256 + wave * 16 + l16;
  const float wsc = ws[col_n];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live) break;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row_m = m_block + t * 16 + 2 * e + half;
      if (row_m < M) {
        const std::size_t row_at = static_cast<std::size_t>(row_m) * N;
        if constexpr (OutSigmoidF16) {
          StoreHalfPair(SigmoidHalfBits(acc[t][e], wsc), l16, Y_f16 + row_at,
                        col_n);
        } else {
          const float val = acc[t][e] * wsc;
          if (Y_f32)
            Y_f32[row_at + col_n] = val;
          if (Y_f16)
            Y_f16[row_at + col_n] = __float2half_rn(val);
        }
      }
    }
  }
}

// =============================================================================
// 5b. M>=256 Dense Prefill (V=1, StepBits=5): 512-Thread (16-Wave) 256x128
//     2-wave split decode (8 rows/wave, 4 uint2 loads/wave = half decode VALU)
//     and 4x2 wave tiling (4 M-tiles x 2 N-tiles/wave, 64 ds_load_b128/g).
//     SwizM sweeps N within each M-tile (keeps X hot in L2 for wo 3072x16384);
//     !SwizM uses kChunkN=8 swizzle (keeps W hot in L2 for N=8192/16384).
// =============================================================================
struct HalfRaw1D5 {
  uint2 a0, a1, a2, a3;
};

__device__ __forceinline__ HalfRaw1D5 LoadHalf1D5(const u32* __restrict__ p_rg,
                                                  int tin, int lane,
                                                  bool hi_half) {
  const u32* p_grp = p_rg + static_cast<std::size_t>(tin) * 320;
  HalfRaw1D5 r;
  if (hi_half) {
    const int pin = (tin - 1) & 15;
    const u32* p_prev = p_rg + static_cast<std::size_t>(pin) * 320;
    r.a0 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
    r.a1 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
    r.a2 = *reinterpret_cast<const uint2*>(p_grp + 256 + (lane << 1));
    r.a3 = *reinterpret_cast<const uint2*>(p_prev + (lane << 1));
  } else {
    r.a0 = *reinterpret_cast<const uint2*>(p_grp + 0 + (lane << 1));
    r.a1 = *reinterpret_cast<const uint2*>(p_grp + 64 + (lane << 1));
    r.a2 = *reinterpret_cast<const uint2*>(p_grp + 128 + (lane << 1));
    r.a3 = *reinterpret_cast<const uint2*>(p_grp + 192 + (lane << 1));
  }
  return r;
}

__device__ __forceinline__ void DecodeHalf1D5ToLds(const HalfRaw1D5& r,
                                                   int lane, bool hi_half,
                                                   u32* __restrict__ lds_tile) {
  const u32 w0[4] = {
      __builtin_amdgcn_perm(r.a1.x, r.a0.x, 0x05040100U),
      __builtin_amdgcn_perm(r.a1.x, r.a0.x, 0x07060302U),
      __builtin_amdgcn_perm(r.a1.y, r.a0.y, 0x05040100U),
      __builtin_amdgcn_perm(r.a1.y, r.a0.y, 0x07060302U),
  };
  const u32 w1[4] = {
      __builtin_amdgcn_perm(r.a3.x, r.a2.x, 0x05040100U),
      __builtin_amdgcn_perm(r.a3.x, r.a2.x, 0x07060302U),
      __builtin_amdgcn_perm(r.a3.y, r.a2.y, 0x05040100U),
      __builtin_amdgcn_perm(r.a3.y, r.a2.y, 0x07060302U),
  };
  if (hi_half) {
    auto emit_hi = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5 - 32;
      const u32 s0 = ExtractState3W<bp>(w0[0], w1[0], 0);
      const u32 s1 = ExtractState3W<bp>(w0[1], w1[1], 0);
      const u32 s2 = ExtractState3W<bp>(w0[2], w1[2], 0);
      const u32 s3 = ExtractState3W<bp>(w0[3], w1[3], 0);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[StIdx * 32 + (lane ^ ((StIdx & 7) << 2))] =
          __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    };
    emit_hi.template operator()<0>();
    emit_hi.template operator()<1>();
    emit_hi.template operator()<2>();
    emit_hi.template operator()<3>();
    emit_hi.template operator()<4>();
    emit_hi.template operator()<5>();
    emit_hi.template operator()<6>();
    emit_hi.template operator()<7>();
  } else {
    auto emit_lo = [&]<int StIdx>() {
      constexpr int bp = (15 - StIdx) * 5;
      const u32 s0 = ExtractState3W<bp>(w0[0], w1[0], 0);
      const u32 s1 = ExtractState3W<bp>(w0[1], w1[1], 0);
      const u32 s2 = ExtractState3W<bp>(w0[2], w1[2], 0);
      const u32 s3 = ExtractState3W<bp>(w0[3], w1[3], 0);
      const u32 a0 = static_cast<u32>(ByteSumCentered(MadU24(s0, kA0, kB0)));
      const u32 a1 = static_cast<u32>(ByteSumCentered(MadU24(s1, kA0, kB0)));
      const u32 a2 = static_cast<u32>(ByteSumCentered(MadU24(s2, kA0, kB0)));
      const u32 a3 = static_cast<u32>(ByteSumCentered(MadU24(s3, kA0, kB0)));
      const u32 p01 = __builtin_amdgcn_perm(a1, a0, 0x00000400U);
      const u32 p23 = __builtin_amdgcn_perm(a3, a2, 0x00000400U);
      lds_tile[StIdx * 32 + (lane ^ ((StIdx & 7) << 2))] =
          __builtin_amdgcn_perm(p23, p01, 0x05040100U);
    };
    emit_lo.template operator()<8>();
    emit_lo.template operator()<9>();
    emit_lo.template operator()<10>();
    emit_lo.template operator()<11>();
    emit_lo.template operator()<12>();
    emit_lo.template operator()<13>();
    emit_lo.template operator()<14>();
    emit_lo.template operator()<15>();
  }
}

// Fast full-tile (M % 256 == 0, FP32 output) 256x128 2-wave split-decode
// 4x2 WMMA kernel: prefetches xv0+xv1 and raw_w, loads xv2+xv3 at top of loop
// -> 186-188 VGPRs (8 waves/SIMD, 0 spills, ~41-43 TOP/s on gfx1151).
template<bool SwizM, bool OutSigmoidF16 = false>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqWmmaPrefill256x128F32Kernel1D5(const std::int8_t* __restrict__ X,
                                         const float* __restrict__ xs,
                                         const u32* __restrict__ w,
                                         const float* __restrict__ ws,
                                         void* __restrict__ Y_void, int M,
                                         int N, int K) {
  constexpr int B = 10;

  __shared__ alignas(16) u32 lds_x[256][32];
  __shared__ alignas(16) u32 lds_w[8][16][32];
  __shared__ float s_xs[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;

  const int n_blks = N >> 7;
  const int m_tiles = M >> 8;
  int m_tile;
  int blk_x;
  if constexpr (SwizM) {
    m_tile = static_cast<int>(blockIdx.y);
    blk_x = static_cast<int>(blockIdx.x);
  } else {
    const int lin =
        static_cast<int>(blockIdx.y) * n_blks + static_cast<int>(blockIdx.x);
    constexpr int kChunkN = 8;
    const int grp = lin / (kChunkN * m_tiles);
    const int rem = lin - grp * (kChunkN * m_tiles);
    const int n_here = min(kChunkN, n_blks - grp * kChunkN);
    m_tile = rem / n_here;
    blk_x = grp * kChunkN + (rem - m_tile * n_here);
  }

  const int run_blk = blk_x >> 1;
  const int tin_base = (blk_x & 1) * 8;
  const int dec_t = wave >> 1;
  const bool dec_hi = (wave & 1) == 0;

  const int nw = wave >> 2;
  const int mw = wave & 3;
  const int wn0 = nw * 2;
  const int wn1 = wn0 + 1;
  const int m_base = mw * 4;

  const int m_block = m_tile * 256;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;
  const int sw_load_c = load_c ^ ((load_r & 7) << 2);

  const u32* p_run = w + static_cast<std::size_t>(run_blk) *
                             (static_cast<std::size_t>(K) * 4 * B);
  const std::size_t stride64 = static_cast<std::size_t>(64) * K;
  const std::int8_t* xp =
      X + static_cast<std::size_t>(m_block + load_r) * K + load_c * 4;
  const float* xsp =
      (tid < 256) ? (xs + static_cast<std::size_t>(m_block + tid) * n_groups)
                  : nullptr;

  uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
  uint4 xv1 = *reinterpret_cast<const uint4*>(xp + stride64);
  HalfRaw1D5 raw_w = LoadHalf1D5(p_run, tin_base + dec_t, lane, dec_hi);

  float acc[4][2][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const std::int8_t* pg = xp + (g << 7);
    const uint4 xv2 = *reinterpret_cast<const uint4*>(pg + stride64 * 2);
    const uint4 xv3 = *reinterpret_cast<const uint4*>(pg + stride64 * 3);
    *reinterpret_cast<uint4*>(&lds_x[load_r][sw_load_c]) = xv0;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 64][sw_load_c]) = xv1;
    if (tid < 256)
      s_xs[tid] = xsp[g];
    DecodeHalf1D5ToLds(raw_w, lane, dec_hi, &lds_w[dec_t][0][0]);
    *reinterpret_cast<uint4*>(&lds_x[load_r + 128][sw_load_c]) = xv2;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 192][sw_load_c]) = xv3;
    LdsBarrier();

    if (g + 1 < n_groups) {
      const std::int8_t* pn = xp + ((g + 1) << 7);
      xv0 = *reinterpret_cast<const uint4*>(pn);
      xv1 = *reinterpret_cast<const uint4*>(pn + stride64);
      raw_w = LoadHalf1D5(p_run + static_cast<std::size_t>(g + 1) * (512 * B),
                          tin_base + dec_t, lane, dec_hi);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int t0 = p * 2;
      const int xm0 = (m_base + t0) * 16 + l16;
      const int xm1 = xm0 + 16;
      i32x8 c00 = kI32ToF32BiasVec;
      i32x8 c01 = kI32ToF32BiasVec;
      i32x8 c10 = kI32ToF32BiasVec;
      i32x8 c11 = kI32ToF32BiasVec;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int sw = (ks ^ (l16 & 7)) * 4;
        const i32x4 b0 = *reinterpret_cast<const i32x4*>(&lds_w[wn0][l16][sw]);
        const i32x4 b1 = *reinterpret_cast<const i32x4*>(&lds_w[wn1][l16][sw]);
        const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][sw]);
        const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][sw]);
        c00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0,
                                                         c00, false);
        c01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1,
                                                         c01, false);
        c10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0,
                                                         c10, false);
        c11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1,
                                                         c11, false);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float s0 = s_xs[(m_base + t0) * 16 + 2 * e + half];
        const float s1 = s_xs[(m_base + t0 + 1) * 16 + 2 * e + half];
        acc[t0][0][e] =
            __builtin_fmaf(BiasedI32ToF32(c00[e]), s0, acc[t0][0][e]);
        acc[t0][1][e] =
            __builtin_fmaf(BiasedI32ToF32(c01[e]), s0, acc[t0][1][e]);
        acc[t0 + 1][0][e] =
            __builtin_fmaf(BiasedI32ToF32(c10[e]), s1, acc[t0 + 1][0][e]);
        acc[t0 + 1][1][e] =
            __builtin_fmaf(BiasedI32ToF32(c11[e]), s1, acc[t0 + 1][1][e]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  const int col_n0 = blk_x * 128 + wn0 * 16 + l16;
  const int col_n1 = col_n0 + 16;
  const float wsc0 = ws[col_n0];
  const float wsc1 = ws[col_n1];
  if constexpr (OutSigmoidF16) {
    auto* Y_h = static_cast<__half*>(Y_void);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row_m = m_block + (m_base + t) * 16 + 2 * e + half;
        __half* row = Y_h + static_cast<std::size_t>(row_m) * N;
        StoreHalfPair(SigmoidHalfBits(acc[t][0][e], wsc0), l16, row, col_n0);
        StoreHalfPair(SigmoidHalfBits(acc[t][1][e], wsc1), l16, row, col_n1);
      }
    }
  } else {
    auto* Y_f32 = static_cast<float*>(Y_void);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row_m = m_block + (m_base + t) * 16 + 2 * e + half;
        const std::size_t base_idx = static_cast<std::size_t>(row_m) * N;
        Y_f32[base_idx + col_n0] = acc[t][0][e] * wsc0;
        Y_f32[base_idx + col_n1] = acc[t][1][e] * wsc1;
      }
    }
  }
}

template<bool SwizM, bool OutSigmoidF16 = false>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqWmmaPrefill256x128Kernel1D5(const std::int8_t* __restrict__ X,
                                      const float* __restrict__ xs,
                                      const u32* __restrict__ w,
                                      const float* __restrict__ ws,
                                      float* __restrict__ Y_f32,
                                      __half* __restrict__ Y_f16, int M, int N,
                                      int K) {
  constexpr int B = 10;

  __shared__ alignas(16) u32 lds_x[256][32];
  __shared__ alignas(16) u32 lds_w[8][16][32];
  __shared__ float s_xs[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;

  const int n_blks = N >> 7;
  const int m_tiles = (M + 255) >> 8;
  int m_tile;
  int blk_x;
  if constexpr (SwizM) {
    m_tile = static_cast<int>(blockIdx.y);
    blk_x = static_cast<int>(blockIdx.x);
  } else {
    const int lin =
        static_cast<int>(blockIdx.y) * n_blks + static_cast<int>(blockIdx.x);
    constexpr int kChunkN = 8;
    const int grp = lin / (kChunkN * m_tiles);
    const int rem = lin - grp * (kChunkN * m_tiles);
    const int n_here = min(kChunkN, n_blks - grp * kChunkN);
    m_tile = rem / n_here;
    blk_x = grp * kChunkN + (rem - m_tile * n_here);
  }

  const int run_blk = blk_x >> 1;
  const int tin_base = (blk_x & 1) * 8;
  const int dec_t = wave >> 1;
  const bool dec_hi = (wave & 1) == 0;

  const int nw = wave >> 2;
  const int mw = wave & 3;
  const int wn0 = nw * 2;
  const int wn1 = wn0 + 1;
  const int m_base = mw * 4;

  const int m_block = m_tile * 256;
  const int m_cnt = min(256, M - m_block);
  const int live = (m_cnt + 15) >> 4;
  const int my_live = min(4, max(0, live - m_base));
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;
  const int sw_load_c = load_c ^ ((load_r & 7) << 2);

  const u32* p_run = w + static_cast<std::size_t>(run_blk) *
                             (static_cast<std::size_t>(K) * 4 * B);
  const std::size_t stride64 = static_cast<std::size_t>(64) * K;
  const std::int8_t* xp =
      X + static_cast<std::size_t>(m_block + load_r) * K + load_c * 4;
  const int r_rem = M - (m_block + load_r);
  const float* xsp =
      (tid < 256 && m_block + tid < M)
          ? (xs + static_cast<std::size_t>(m_block + tid) * n_groups)
          : nullptr;

  uint4 xv0 = (r_rem > 0) ? *reinterpret_cast<const uint4*>(xp)
                          : make_uint4(0, 0, 0, 0);
  uint4 xv1 = (r_rem > 64) ? *reinterpret_cast<const uint4*>(xp + stride64)
                           : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  HalfRaw1D5 raw_w = LoadHalf1D5(p_run, tin_base + dec_t, lane, dec_hi);

  float acc[4][2][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const std::int8_t* pg = xp + (g << 7);
    const uint4 xv2 = (r_rem > 128)
                          ? *reinterpret_cast<const uint4*>(pg + stride64 * 2)
                          : make_uint4(0, 0, 0, 0);
    const uint4 xv3 = (r_rem > 192)
                          ? *reinterpret_cast<const uint4*>(pg + stride64 * 3)
                          : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&lds_x[load_r][sw_load_c]) = xv0;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 64][sw_load_c]) = xv1;
    if (tid < 256)
      s_xs[tid] = xsv;
    DecodeHalf1D5ToLds(raw_w, lane, dec_hi, &lds_w[dec_t][0][0]);
    *reinterpret_cast<uint4*>(&lds_x[load_r + 128][sw_load_c]) = xv2;
    *reinterpret_cast<uint4*>(&lds_x[load_r + 192][sw_load_c]) = xv3;
    LdsBarrier();

    if (g + 1 < n_groups) {
      const std::int8_t* pn = xp + ((g + 1) << 7);
      xv0 = (r_rem > 0) ? *reinterpret_cast<const uint4*>(pn)
                        : make_uint4(0, 0, 0, 0);
      xv1 = (r_rem > 64) ? *reinterpret_cast<const uint4*>(pn + stride64)
                         : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadHalf1D5(p_run + static_cast<std::size_t>(g + 1) * (512 * B),
                          tin_base + dec_t, lane, dec_hi);
    }
    __builtin_amdgcn_sched_barrier(0);

    if (my_live == 4) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int t0 = p * 2;
        const int xm0 = (m_base + t0) * 16 + l16;
        const int xm1 = xm0 + 16;
        i32x8 c00 = kI32ToF32BiasVec;
        i32x8 c01 = kI32ToF32BiasVec;
        i32x8 c10 = kI32ToF32BiasVec;
        i32x8 c11 = kI32ToF32BiasVec;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int sw = (ks ^ (l16 & 7)) * 4;
          const i32x4 b0 =
              *reinterpret_cast<const i32x4*>(&lds_w[wn0][l16][sw]);
          const i32x4 b1 =
              *reinterpret_cast<const i32x4*>(&lds_w[wn1][l16][sw]);
          const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm0][sw]);
          const i32x4 a1 = *reinterpret_cast<const i32x4*>(&lds_x[xm1][sw]);
          c00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0,
                                                           c00, false);
          c01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1,
                                                           c01, false);
          c10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0,
                                                           c10, false);
          c11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1,
                                                           c11, false);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float s0 = s_xs[(m_base + t0) * 16 + 2 * e + half];
          const float s1 = s_xs[(m_base + t0 + 1) * 16 + 2 * e + half];
          acc[t0][0][e] =
              __builtin_fmaf(BiasedI32ToF32(c00[e]), s0, acc[t0][0][e]);
          acc[t0][1][e] =
              __builtin_fmaf(BiasedI32ToF32(c01[e]), s0, acc[t0][1][e]);
          acc[t0 + 1][0][e] =
              __builtin_fmaf(BiasedI32ToF32(c10[e]), s1, acc[t0 + 1][0][e]);
          acc[t0 + 1][1][e] =
              __builtin_fmaf(BiasedI32ToF32(c11[e]), s1, acc[t0 + 1][1][e]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    } else if (my_live > 0) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t >= my_live)
          break;
        const int xm = (m_base + t) * 16 + l16;
        i32x8 c0 = kI32ToF32BiasVec;
        i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int sw = (ks ^ (l16 & 7)) * 4;
          const i32x4 b0 =
              *reinterpret_cast<const i32x4*>(&lds_w[wn0][l16][sw]);
          const i32x4 b1 =
              *reinterpret_cast<const i32x4*>(&lds_w[wn1][l16][sw]);
          const i32x4 a0 = *reinterpret_cast<const i32x4*>(&lds_x[xm][sw]);
          c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0,
                                                          c0, false);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1,
                                                          c1, false);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float s0 = s_xs[(m_base + t) * 16 + 2 * e + half];
          acc[t][0][e] =
              __builtin_fmaf(BiasedI32ToF32(c0[e]), s0, acc[t][0][e]);
          acc[t][1][e] =
              __builtin_fmaf(BiasedI32ToF32(c1[e]), s0, acc[t][1][e]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    LdsBarrier();
  }

  const int col_n0 = blk_x * 128 + wn0 * 16 + l16;
  const int col_n1 = col_n0 + 16;
  const float wsc0 = ws[col_n0];
  const float wsc1 = ws[col_n1];
  if constexpr (OutSigmoidF16) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t >= my_live)
        break;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row_m = m_block + (m_base + t) * 16 + 2 * e + half;
        if (row_m < M) {
          __half* row = Y_f16 + static_cast<std::size_t>(row_m) * N;
          StoreHalfPair(SigmoidHalfBits(acc[t][0][e], wsc0), l16, row, col_n0);
          StoreHalfPair(SigmoidHalfBits(acc[t][1][e], wsc1), l16, row, col_n1);
        }
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t >= my_live)
        break;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row_m = m_block + (m_base + t) * 16 + 2 * e + half;
        if (row_m < M) {
          const std::size_t base_idx = static_cast<std::size_t>(row_m) * N;
          if (Y_f32) {
            Y_f32[base_idx + col_n0] = acc[t][0][e] * wsc0;
            Y_f32[base_idx + col_n1] = acc[t][1][e] * wsc1;
          }
          if (Y_f16) {
            Y_f16[base_idx + col_n0] = __float2half_rn(acc[t][0][e] * wsc0);
            Y_f16[base_idx + col_n1] = __float2half_rn(acc[t][1][e] * wsc1);
          }
        }
      }
    }
  }
}

// =============================================================================
// 6. Batched MoE Decode/Verify (n = 1..16):
//    - n=1: Fused Gate+Up+SwiGLU+WHT128 (256T = 4w gate + 4w up, 2 tiles/wave,
//      chained prev_w, 128 cols/block = 1 WHT128 group) + 2-tile Down
//    - n=2 (B2_8): Streaming-butterfly 2-tile SuDot4 fused Gate+Up + Down
//    - n=2..16: 2-tile-per-wave WMMA fused Gate+Up+SwiGLU+WHT128 + 2-tile Down
//      (chained prev_w, BiasedI32ToF32, O(1) LDS grouping with folded zeroing)
// =============================================================================
// Codes of expert `e`: from the address list when there is one (streamed
// experts sit anywhere in the cache), else from the packed tensor.
__device__ __forceinline__ const u32* ExpertCodes(
    const u32* __restrict__ w, const u32* const* __restrict__ table, int e,
    std::size_t expert_words) {
  return table ? table[e] : w + static_cast<std::size_t>(e) * expert_words;
}

template<int V, int StepBits>
__global__ void HaloTqMoeFusedGateUpM1Kernel(
    const u32* __restrict__ wg_all, const u32* const* __restrict__ wg_all_tab,
    const float* __restrict__ wsg_all, const u32* __restrict__ wu_all,
    const u32* const* __restrict__ wu_all_tab,
    const float* __restrict__ wsu_all, const std::int32_t* __restrict__ ids,
    const u32* __restrict__ x_all, const float* __restrict__ xs_all,
    const float* __restrict__ route_w, float limit, u32* __restrict__ out_xq,
    float* __restrict__ out_xs, int N, int K, int x_div, int n_experts) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  const int slot = static_cast<int>(blockIdx.y);
  const int exp_id = ids[slot];
  if (exp_id < 0 || exp_id >= n_experts)
    return;

  __shared__ float s_g[128];
  __shared__ float s_u[128];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const bool is_up = (wave >= 4);
  const int w4 = wave & 3;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + w4 * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(is_up ? wu_all : wg_all, is_up ? wu_all_tab : wg_all_tab,
                  exp_id, exp_u32) +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws =
      (is_up ? wsu_all : wsg_all) + static_cast<std::size_t>(exp_id) * N;
  const int x_row = slot / x_div;
  const u32* x = x_all + static_cast<std::size_t>(x_row) * (K >> 2);
  const float* xs = xs_all + static_cast<std::size_t>(x_row) * (K >> 7);

  float sum = 0.0F;
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[(g << 5) + lane];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    int tot = 0;
    if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 8) + (lane << 1));
      const u32 av[1] = {a};
      const int cv[1] = {corr};
      int h0[1], h1[1];
      const uint2 next_prev =
          StreamB8Tile<1>(p_rg + static_cast<std::size_t>(tin0) * (32 * 8),
                          old0, lane, av, cv, h0);
      StreamB8Tile<1>(p_rg + static_cast<std::size_t>(tin1) * (32 * 8),
                      next_prev, lane, av, cv, h1);
      const int send = (lane & 16) ? h0[0] : h1[0];
      const int keep = (lane & 16) ? h1[0] : h0[0];
      tot = keep + __shfl_xor(send, 16);
    } else if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 10) + (lane << 1));
      const u32 av[1] = {a};
      const int cv[1] = {corr};
      int h0[1], h1[1];
      const uint2 next_prev =
          Stream1D5Tile<1>(p_rg + static_cast<std::size_t>(tin0) * (32 * 10),
                           old0, lane, av, cv, h0);
      Stream1D5Tile<1>(p_rg + static_cast<std::size_t>(tin1) * (32 * 10),
                       next_prev, lane, av, cv, h1);
      const int send = (lane & 16) ? h0[0] : h1[0];
      const int keep = (lane & 16) ? h1[0] : h0[0];
      tot = keep + __shfl_xor(send, 16);
    } else {
      u64 lo[4];
      u32 hi[4];
      int part0[16];
      int part1[16];
      const uint2 next_prev = LoadColBitsGroup<B>(
          p_rg + static_cast<std::size_t>(tin0) * (32 * B),
          p_rg + static_cast<std::size_t>(pin0) * (32 * B), lane, lo[0], hi[0],
          lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part0);
      LoadColBitsGroupWithPrev<B>(
          p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part1);
      tot = Reduce32To32Lanes(part0, part1, lane);
    }
    sum = __builtin_fmaf(static_cast<float>(tot), xs[g], sum);
  }

  const int col_local = w4 * 32 + lane;
  const float val = sum * ws[blk_x * 128 + col_local];
  if (!is_up) {
    s_g[col_local] = val;
  } else {
    s_u[col_local] = val;
  }
  LdsBarrier();
  if (wave == 0) {
    const float rw = route_w ? route_w[slot] : 1.0F;
    const float4 g4 = *reinterpret_cast<const float4*>(&s_g[lane << 2]);
    const float4 u4 = *reinterpret_cast<const float4*>(&s_u[lane << 2]);
    auto act = [&](float gv, float uv) -> float {
      if (limit > 0.0F) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
      }
      return Silu(gv) * uv * rw;
    };
    float v[4] = {act(g4.x, u4.x), act(g4.y, u4.y), act(g4.z, u4.z),
                  act(g4.w, u4.w)};
    Wht128WaveQuant(
        v, out_xq + static_cast<std::size_t>(slot) * (N >> 2) + (blk_x << 5),
        out_xs + static_cast<std::size_t>(slot) * (N >> 7) + blk_x);
  }
}

template<int V, int StepBits>
__global__ void HaloTqMoeSingle2TileKernel(
    const u32* __restrict__ w_all, const u32* const* __restrict__ w_all_tab,
    const float* __restrict__ ws_all, const std::int32_t* __restrict__ ids,
    const u32* __restrict__ x_all, const float* __restrict__ xs_all,
    float* __restrict__ y_all, int N, int K, int x_div, int n_experts,
    bool keep_skipped) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int slot = static_cast<int>(blockIdx.y);
  const int exp_id = ids[slot];
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;
  if (exp_id < 0 || exp_id >= n_experts) {
    if (keep_skipped)
      return;
    float* y = y_all + static_cast<std::size_t>(slot) * N;
    const int base0 = run * 256 + tin0 * 16;
    y[base0 + lane] = 0.0F;
    return;
  }

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(w_all, w_all_tab, exp_id, exp_u32) +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(exp_id) * N;
  const int x_row = slot / x_div;
  const u32* x = x_all + static_cast<std::size_t>(x_row) * (K >> 2);
  const float* xs = xs_all + static_cast<std::size_t>(x_row) * (K >> 7);

  float sum = 0.0F;
#pragma unroll 1
  for (int g = 0; g < (K >> 7); ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const u32 a = x[(g << 5) + lane];
    const int corr = SuDot4(0x7E7E7E7EU, a, 0);
    int tot = 0;
    if constexpr (V == 2 && StepBits == 8) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 8) + (lane << 1));
      const u32 av[1] = {a};
      const int cv[1] = {corr};
      int h0[1], h1[1];
      const uint2 next_prev =
          StreamB8Tile<1>(p_rg + static_cast<std::size_t>(tin0) * (32 * 8),
                          old0, lane, av, cv, h0);
      StreamB8Tile<1>(p_rg + static_cast<std::size_t>(tin1) * (32 * 8),
                      next_prev, lane, av, cv, h1);
      const int send = (lane & 16) ? h0[0] : h1[0];
      const int keep = (lane & 16) ? h1[0] : h0[0];
      tot = keep + __shfl_xor(send, 16);
    } else if constexpr (V == 1 && StepBits == 5) {
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * 10) + (lane << 1));
      const u32 av[1] = {a};
      const int cv[1] = {corr};
      int h0[1], h1[1];
      const uint2 next_prev =
          Stream1D5Tile<1>(p_rg + static_cast<std::size_t>(tin0) * (32 * 10),
                           old0, lane, av, cv, h0);
      Stream1D5Tile<1>(p_rg + static_cast<std::size_t>(tin1) * (32 * 10),
                       next_prev, lane, av, cv, h1);
      const int send = (lane & 16) ? h0[0] : h1[0];
      const int keep = (lane & 16) ? h1[0] : h0[0];
      tot = keep + __shfl_xor(send, 16);
    } else {
      u64 lo[4];
      u32 hi[4];
      int part0[16];
      int part1[16];
      const uint2 next_prev = LoadColBitsGroup<B>(
          p_rg + static_cast<std::size_t>(tin0) * (32 * B),
          p_rg + static_cast<std::size_t>(pin0) * (32 * B), lane, lo[0], hi[0],
          lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part0);
      LoadColBitsGroupWithPrev<B>(
          p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
          lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]);
      AccumTileGemv<V, StepBits>(lo, hi, a, corr, part1);
      tot = Reduce32To32Lanes(part0, part1, lane);
    }
    sum = __builtin_fmaf(static_cast<float>(tot), xs[g], sum);
  }

  float* y = y_all + static_cast<std::size_t>(slot) * N;
  const int base0 = run * 256 + tin0 * 16;
  y[base0 + lane] = sum * ws[base0 + lane];
}

// =============================================================================
// 6b. Expert-Grouped Speculative MoE Verify (n = 2..16, slots <= 256):
//     Groups repeated expert IDs across draft tokens in ~0.7 us (1 workgroup,
//     O(1) LDS bucketing for E <= 512, folded invalid-slot zeroing) so each
//     active expert is decoded ONCE and multiplied against all cnt slots.
// =============================================================================
struct alignas(4) MoeVerifyGroup {
  std::int32_t exp_id;
  std::uint32_t cnt;
  std::int16_t slot[16];
};

struct alignas(4) MoeVerifyGroupTable {
  std::uint32_t n_groups;
  std::uint32_t n_invalid;
  MoeVerifyGroup groups[256];
};

constexpr std::size_t kMoeVerifyTableWords =
    (sizeof(MoeVerifyGroupTable) + sizeof(u32) - 1U) / sizeof(u32);

__global__ void GroupVerifySlotsKernel(const std::int32_t* __restrict__ ids,
                                       int slots, int n_experts,
                                       int max_group_size,
                                       MoeVerifyGroupTable* __restrict__ tbl,
                                       float* __restrict__ out_slots,
                                       int out_dim) {
  __shared__ std::int32_t s_id[256];
  __shared__ std::uint32_t s_cnt[512];
  __shared__ std::int16_t s_grp[512];
  __shared__ std::uint32_t s_gcnt[256];
  __shared__ std::uint32_t s_n_groups;
  __shared__ std::uint32_t s_n_invalid;
  __shared__ std::uint32_t s_overflow;

  const int tid = threadIdx.x;
  if (tid == 0) {
    s_n_groups = 0;
    s_n_invalid = 0;
    s_overflow = (n_experts <= 512) ? 0U : 1U;
  }
  int my_id = -1;
  if (tid < slots) {
    const int e = ids[tid];
    if (e >= 0 && e < n_experts) {
      my_id = e;
    } else {
      atomicAdd(&s_n_invalid, 1U);
    }
  }
  s_id[tid] = my_id;
  if (n_experts <= 512) {
    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    s_grp[tid] = -1;
    s_grp[tid + 256] = -1;
    s_gcnt[tid] = 0;
  }
  __syncthreads();

  if (n_experts <= 512) {
    if (my_id >= 0) {
      const std::uint32_t prev = atomicAdd(&s_cnt[my_id], 1U);
      if (prev == 0U) {
        const std::uint32_t g = atomicAdd(&s_n_groups, 1U);
        s_grp[my_id] = static_cast<std::int16_t>(g);
        tbl->groups[g].exp_id = my_id;
      }
      if (prev >= static_cast<std::uint32_t>(max_group_size)) {
        s_overflow = 1U;
      }
    }
    __syncthreads();
  }

  if (s_overflow == 0U) {
    if (my_id >= 0) {
      const int g = s_grp[my_id];
      const std::uint32_t pos = atomicAdd(&s_gcnt[g], 1U);
      tbl->groups[g].slot[pos] = static_cast<std::int16_t>(tid);
    }
    __syncthreads();
    if (tid < static_cast<int>(s_n_groups)) {
      tbl->groups[tid].cnt = s_gcnt[tid];
    }
  } else {
    if (tid == 0)
      s_n_groups = 0;
    __syncthreads();
    if (tid < slots && my_id >= 0) {
      int earlier = 0;
      for (int j = 0; j < tid; ++j) {
        if (s_id[j] == my_id)
          ++earlier;
      }
      if ((earlier % max_group_size) == 0) {
        const std::uint32_t g = atomicAdd(&s_n_groups, 1U);
        MoeVerifyGroup& dst = tbl->groups[g];
        dst.exp_id = my_id;
        std::uint32_t cnt = 0;
        for (int j = tid;
             j < slots && cnt < static_cast<std::uint32_t>(max_group_size);
             ++j) {
          if (s_id[j] == my_id) {
            dst.slot[cnt++] = static_cast<std::int16_t>(j);
          }
        }
        dst.cnt = cnt;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    tbl->n_groups = s_n_groups;
    tbl->n_invalid = s_n_invalid;
  }
  if (s_n_invalid > 0U && out_slots != nullptr) {
    for (int s = 0; s < slots; ++s) {
      if (s_id[s] < 0) {
        float* dst = out_slots + static_cast<std::size_t>(s) * out_dim;
        for (int i = tid; i < out_dim; i += 256)
          dst[i] = 0.0F;
      }
    }
  }
}

// n=2 streaming-butterfly 2-tile SuDot4 fused MoE Gate+Up+SwiGLU+WHT128 (B2_8).
template<int MaxR>
__global__ void HaloTqMoeFusedGateUpGemv2TileB8Kernel(
    const u32* __restrict__ wg, const u32* const* __restrict__ wg_tab,
    const float* __restrict__ wsg, const u32* __restrict__ wu,
    const u32* const* __restrict__ wu_tab, const float* __restrict__ wsu,
    const MoeVerifyGroupTable* __restrict__ tbl, const u32* __restrict__ x_all,
    const float* __restrict__ xs_all, const float* __restrict__ route_w,
    float limit, u32* __restrict__ out_xq, float* __restrict__ out_xs, int N,
    int K, int x_div) {
  constexpr int B = 8;
  const int g_idx = static_cast<int>(blockIdx.y);
  if (static_cast<u32>(g_idx) >= tbl->n_groups)
    return;

  __shared__ float s_g[MaxR][128];
  __shared__ float s_u[MaxR][128];
  __shared__ int s_slot[MaxR];
  __shared__ int s_xrow[MaxR];

  const int tid = threadIdx.x;
  const int exp_id = tbl->groups[g_idx].exp_id;
  const int cnt = static_cast<int>(tbl->groups[g_idx].cnt);
  if (tid < MaxR) {
    const int sl =
        (tid < cnt) ? static_cast<int>(tbl->groups[g_idx].slot[tid]) : -1;
    s_slot[tid] = sl;
    s_xrow[tid] =
        (sl >= 0) ? (sl / x_div) : (tbl->groups[g_idx].slot[0] / x_div);
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const bool is_up = (wave >= 4);
  const int w4 = wave & 3;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + w4 * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(is_up ? wu : wg, is_up ? wu_tab : wg_tab, exp_id, exp_u32) +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = (is_up ? wsu : wsg) + static_cast<std::size_t>(exp_id) * N;
  const int n_groups = K >> 7;
  const int k_words = K >> 2;
  const int col_local = w4 * 32 + lane;
  const float wsc = ws[blk_x * 128 + col_local];

  auto run_r = [&]<int R>() {
    float sum[R] = {};
    int xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
      xr[r] = s_xrow[r];
#pragma unroll 1
    for (int g = 0; g < n_groups; ++g) {
      const int col_w = (g << 5) + lane;
      u32 a[R];
      int corr[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        a[r] = x_all[static_cast<std::size_t>(xr[r]) * k_words + col_w];
        corr[r] = SuDot4(0x7E7E7E7EU, a[r], 0);
      }
      const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * B) + (lane << 1));
      int h0[R], h1[R];
      const uint2 next_prev =
          StreamB8Tile<R>(p_rg + static_cast<std::size_t>(tin0) * (32 * B),
                          old0, lane, a, corr, h0);
      StreamB8Tile<R>(p_rg + static_cast<std::size_t>(tin1) * (32 * B),
                      next_prev, lane, a, corr, h1);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int send = (lane & 16) ? h0[r] : h1[r];
        const int keep = (lane & 16) ? h1[r] : h0[r];
        const int tot = keep + __shfl_xor(send, 16);
        const float s = xs_all[static_cast<std::size_t>(xr[r]) * n_groups + g];
        sum[r] = __builtin_fmaf(static_cast<float>(tot), s, sum[r]);
      }
    }
    if (!is_up) {
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < cnt)
          s_g[r][col_local] = sum[r] * wsc;
    } else {
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < cnt)
          s_u[r][col_local] = sum[r] * wsc;
    }
  };

  if (cnt == 1) {
    run_r.template operator()<1>();
  } else {
    run_r.template operator()<MaxR>();
  }

  LdsBarrier();
  if (wave < cnt) {
    const int sl = s_slot[wave];
    const float rw = route_w ? route_w[sl] : 1.0F;
    const float4 g4 = *reinterpret_cast<const float4*>(&s_g[wave][lane << 2]);
    const float4 u4 = *reinterpret_cast<const float4*>(&s_u[wave][lane << 2]);
    auto act = [&](float gv, float uv) -> float {
      if (limit > 0.0F) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
      }
      return Silu(gv) * uv * rw;
    };
    float v[4] = {act(g4.x, u4.x), act(g4.y, u4.y), act(g4.z, u4.z),
                  act(g4.w, u4.w)};
    Wht128WaveQuant(
        v, out_xq + static_cast<std::size_t>(sl) * (N >> 2) + (blk_x << 5),
        out_xs + static_cast<std::size_t>(sl) * (N >> 7) + blk_x);
  }
}

// n=2 streaming-butterfly 2-tile SuDot4 MoE Down (B2_8).
template<int MaxR>
__global__ void HaloTqMoeDownGemv2TileB8Kernel(
    const u32* __restrict__ wd, const u32* const* __restrict__ wd_tab,
    const float* __restrict__ wsd, const MoeVerifyGroupTable* __restrict__ tbl,
    const u32* __restrict__ x_all, const float* __restrict__ xs_all,
    float* __restrict__ y_all, int N, int K) {
  constexpr int B = 8;
  const int g_idx = static_cast<int>(blockIdx.y);
  if (static_cast<u32>(g_idx) >= tbl->n_groups)
    return;

  __shared__ int s_slot[MaxR];
  const int tid = threadIdx.x;
  const int exp_id = tbl->groups[g_idx].exp_id;
  const int cnt = static_cast<int>(tbl->groups[g_idx].cnt);
  if (tid < MaxR) {
    s_slot[tid] = (tid < cnt) ? static_cast<int>(tbl->groups[g_idx].slot[tid])
                              : static_cast<int>(tbl->groups[g_idx].slot[0]);
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(wd, wd_tab, exp_id, exp_u32) +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = wsd + static_cast<std::size_t>(exp_id) * N;
  const int n_groups = K >> 7;
  const int k_words = K >> 2;
  const int col_n = run * 256 + tin0 * 16 + lane;
  const float wsc = ws[col_n];

  auto run_r = [&]<int R>() {
    float sum[R] = {};
    int sl[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
      sl[r] = s_slot[r];
#pragma unroll 1
    for (int g = 0; g < n_groups; ++g) {
      const int col_w = (g << 5) + lane;
      u32 a[R];
      int corr[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        a[r] = x_all[static_cast<std::size_t>(sl[r]) * k_words + col_w];
        corr[r] = SuDot4(0x7E7E7E7EU, a[r], 0);
      }
      const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
      const uint2 old0 = *reinterpret_cast<const uint2*>(
          p_rg + static_cast<std::size_t>(pin0) * (32 * B) + (lane << 1));
      int h0[R], h1[R];
      const uint2 next_prev =
          StreamB8Tile<R>(p_rg + static_cast<std::size_t>(tin0) * (32 * B),
                          old0, lane, a, corr, h0);
      StreamB8Tile<R>(p_rg + static_cast<std::size_t>(tin1) * (32 * B),
                      next_prev, lane, a, corr, h1);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int send = (lane & 16) ? h0[r] : h1[r];
        const int keep = (lane & 16) ? h1[r] : h0[r];
        const int tot = keep + __shfl_xor(send, 16);
        const float s = xs_all[static_cast<std::size_t>(sl[r]) * n_groups + g];
        sum[r] = __builtin_fmaf(static_cast<float>(tot), s, sum[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < cnt) {
        y_all[static_cast<std::size_t>(sl[r]) * N + col_n] = sum[r] * wsc;
      }
    }
  };

  if (cnt == 1) {
    run_r.template operator()<1>();
  } else {
    run_r.template operator()<MaxR>();
  }
}

// n=2..16 Fused MoE Gate+Up+SwiGLU+WHT128 2-tile-per-wave WMMA (all modes).
// 256 threads (4w gate + 4w up) x 2 tiles/wave = 128 cols/block = 1 WHT128
// group.
template<int V, int StepBits>
__global__ void HaloTqMoeFusedGateUpWmma2TileKernel(
    const u32* __restrict__ wg, const u32* const* __restrict__ wg_tab,
    const float* __restrict__ wsg, const u32* __restrict__ wu,
    const u32* const* __restrict__ wu_tab, const float* __restrict__ wsu,
    const MoeVerifyGroupTable* __restrict__ tbl,
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    const float* __restrict__ route_w, float limit, u32* __restrict__ out_xq,
    float* __restrict__ out_xs, int N, int K, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  const int g_idx = static_cast<int>(blockIdx.y);
  if (static_cast<u32>(g_idx) >= tbl->n_groups)
    return;

  union Shared {
    alignas(16) u32 lds_w[8][16][32];  // 16 KiB
    struct {
      float g[8][128];  // 4 KiB
      float u[8][128];  // 4 KiB
    } epi;
  };
  __shared__ Shared smem;
  __shared__ std::int32_t s_slot[16];
  __shared__ std::int32_t s_xrow[16];

  const int tid = threadIdx.x;
  const int exp_id = tbl->groups[g_idx].exp_id;
  const int cnt = static_cast<int>(tbl->groups[g_idx].cnt);
  if (tid < 16) {
    const int sl =
        (tid < cnt) ? static_cast<int>(tbl->groups[g_idx].slot[tid]) : -1;
    s_slot[tid] = sl;
    s_xrow[tid] =
        (sl >= 0) ? (sl / x_div) : (tbl->groups[g_idx].slot[0] / x_div);
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const bool is_up = (wave >= 4);
  const int w4 = wave & 3;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + w4 * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(is_up ? wu : wg, is_up ? wu_tab : wg_tab, exp_id, exp_u32) +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = (is_up ? wsu : wsg) + static_cast<std::size_t>(exp_id) * N;
  const int n_groups = K >> 7;
  const std::int8_t* x_base = X + static_cast<std::size_t>(s_xrow[l16]) * K;

  float acc0[8] = {};
  float acc1[8] = {};
#pragma unroll 1
  for (int g = 0; g < n_groups; ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const uint2 old0 = *reinterpret_cast<const uint2*>(
        p_rg + static_cast<std::size_t>(pin0) * (32 * B) + (lane << 1));
    const uint2 next_prev = DecodeTileWithPrevToLds<V, StepBits>(
        p_rg + static_cast<std::size_t>(tin0) * (32 * B), old0, lane,
        &smem.lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c0 = kI32ToF32BiasVec;
    const std::int8_t* x_ptr = x_base + (g << 7);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
          &smem.lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
      c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                      c0, false);
    }

    DecodeTileWithPrevToLds<V, StepBits>(
        p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
        &smem.lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
          &smem.lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
      c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                      c1, false);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 2 * e + half;
      const float s =
          (m < cnt) ? xs[static_cast<std::size_t>(s_xrow[m]) * n_groups + g]
                    : 0.0F;
      acc0[e] = __builtin_fmaf(BiasedI32ToF32(c0[e]), s, acc0[e]);
      acc1[e] = __builtin_fmaf(BiasedI32ToF32(c1[e]), s, acc1[e]);
    }
  }

  const int col_local0 = w4 * 32 + l16;
  const int col_local1 = col_local0 + 16;
  const float wsc0 = ws[blk_x * 128 + col_local0];
  const float wsc1 = ws[blk_x * 128 + col_local1];

  for (int base_r = 0; base_r < cnt; base_r += 8) {
    LdsBarrier();
    const int e0 = base_r >> 1;
#pragma unroll
    for (int de = 0; de < 4; ++de) {
      const int e = e0 + de;
      const int m = 2 * e + half;
      if (m < cnt) {
        const int lr = m - base_r;
        if (!is_up) {
          smem.epi.g[lr][col_local0] = acc0[e] * wsc0;
          smem.epi.g[lr][col_local1] = acc1[e] * wsc1;
        } else {
          smem.epi.u[lr][col_local0] = acc0[e] * wsc0;
          smem.epi.u[lr][col_local1] = acc1[e] * wsc1;
        }
      }
    }
    LdsBarrier();
    const int r = base_r + wave;
    if (r < cnt) {
      const int sl = s_slot[r];
      const float rw = route_w ? route_w[sl] : 1.0F;
      const float4 g4 =
          *reinterpret_cast<const float4*>(&smem.epi.g[wave][lane << 2]);
      const float4 u4 =
          *reinterpret_cast<const float4*>(&smem.epi.u[wave][lane << 2]);
      auto act = [&](float gv, float uv) -> float {
        if (limit > 0.0F) {
          gv = fminf(gv, limit);
          uv = fminf(fmaxf(uv, -limit), limit);
        }
        return Silu(gv) * uv * rw;
      };
      float v[4] = {act(g4.x, u4.x), act(g4.y, u4.y), act(g4.z, u4.z),
                    act(g4.w, u4.w)};
      Wht128WaveQuant(
          v, out_xq + static_cast<std::size_t>(sl) * (N >> 2) + (blk_x << 5),
          out_xs + static_cast<std::size_t>(sl) * (N >> 7) + blk_x);
    }
  }
}

// n=2..16 Single-matrix 2-tile-per-wave grouped verify WMMA (Down & fallback).
template<int V, int StepBits, bool UnitXDiv>
__global__ void HaloTqMoeSingleWmma2TileKernel(
    const u32* __restrict__ w_all, const u32* const* __restrict__ w_all_tab,
    const float* __restrict__ ws_all,
    const MoeVerifyGroupTable* __restrict__ tbl,
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    float* __restrict__ Y, int N, int K, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;
  const int g_idx = static_cast<int>(blockIdx.y);
  if (static_cast<u32>(g_idx) >= tbl->n_groups)
    return;

  __shared__ alignas(16) u32 lds_w[4][16][32];
  __shared__ std::int32_t s_slot[16];
  __shared__ std::int32_t s_xrow[16];

  const int tid = threadIdx.x;
  const int exp_id = tbl->groups[g_idx].exp_id;
  const int cnt = static_cast<int>(tbl->groups[g_idx].cnt);
  if (tid < 16) {
    const int sl = (tid < cnt) ? static_cast<int>(tbl->groups[g_idx].slot[tid])
                               : static_cast<int>(tbl->groups[g_idx].slot[0]);
    s_slot[tid] = sl;
    s_xrow[tid] = UnitXDiv ? sl : (sl / x_div);
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run = blk_x >> 1;
  const int tin0 = (blk_x & 1) * 8 + wave * 2;
  const int tin1 = tin0 + 1;
  const int pin0 = (tin0 - 1) & 15;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(w_all, w_all_tab, exp_id, exp_u32) +
      static_cast<std::size_t>(run) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(exp_id) * N;
  const int n_groups = K >> 7;
  const std::int8_t* x_base = X + static_cast<std::size_t>(s_xrow[l16]) * K;

  float acc0[8] = {};
  float acc1[8] = {};
#pragma unroll 1
  for (int g = 0; g < n_groups; ++g) {
    const u32* p_rg = p_run + static_cast<std::size_t>(g) * (512 * B);
    const uint2 old0 = *reinterpret_cast<const uint2*>(
        p_rg + static_cast<std::size_t>(pin0) * (32 * B) + (lane << 1));
    const uint2 next_prev = DecodeTileWithPrevToLds<V, StepBits>(
        p_rg + static_cast<std::size_t>(tin0) * (32 * B), old0, lane,
        &lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c0 = kI32ToF32BiasVec;
    const std::int8_t* x_ptr = x_base + (g << 7);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
          &lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
      c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                      c0, false);
    }

    DecodeTileWithPrevToLds<V, StepBits>(
        p_rg + static_cast<std::size_t>(tin1) * (32 * B), next_prev, lane,
        &lds_w[wave][0][0]);
    __builtin_amdgcn_wave_barrier();

    i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const i32x4 a_vec = *reinterpret_cast<const i32x4*>(x_ptr + ks * 16);
      const i32x4 b_vec = *reinterpret_cast<const i32x4*>(
          &lds_w[wave][l16][(ks ^ (l16 & 7)) * 4]);
      c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec,
                                                      c1, false);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 2 * e + half;
      const float s =
          (m < cnt) ? xs[static_cast<std::size_t>(s_xrow[m]) * n_groups + g]
                    : 0.0F;
      acc0[e] = __builtin_fmaf(BiasedI32ToF32(c0[e]), s, acc0[e]);
      acc1[e] = __builtin_fmaf(BiasedI32ToF32(c1[e]), s, acc1[e]);
    }
  }

  const int col0 = run * 256 + tin0 * 16 + l16;
  const int col1 = col0 + 16;
  const float wsc0 = ws[col0];
  const float wsc1 = ws[col1];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int m = 2 * e + half;
    if (m < cnt) {
      const std::size_t row_off = static_cast<std::size_t>(s_slot[m]) * N;
      Y[row_off + col0] = acc0[e] * wsc0;
      Y[row_off + col1] = acc1[e] * wsc1;
    }
  }
}

// =============================================================================
// 7. Routed MoE Prefill: 512-Thread (16-Wave) INT8 WMMA Kernels
//    - Fused Gate+Up+SwiGLU+WHT128+a8g128: waves 0..7 gate, waves 8..15 up
//      (128 N cols/block -> exact WHT128 group, skips empty 16-slot tiles!)
//    - Single (Down & fallback): 256 N cols/block (= 1 full run), coalesced
//      float4 stores via LDS, skips empty 16-slot tiles!
// =============================================================================
template<int V, int StepBits>
__global__ void __launch_bounds__(512,
                                  2) __attribute__((amdgpu_waves_per_eu(8, 8)))
HaloTqRoutedGateUpFusedWmmaKernel(
    const std::int8_t* __restrict__ X, const float* __restrict__ xs,
    const u32* __restrict__ wg_all, const u32* const* __restrict__ wg_all_tab,
    const float* __restrict__ wsg_all, const u32* __restrict__ wu_all,
    const u32* const* __restrict__ wu_all_tab,
    const float* __restrict__ wsu_all, const std::int32_t* __restrict__ d_rows,
    const std::int32_t* __restrict__ d_bounds,
    const std::int32_t* __restrict__ d_tiles, const float* __restrict__ route_w,
    float limit, u32* __restrict__ out_xq, float* __restrict__ out_xs, int N,
    int K, int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int tile = d_tiles[blockIdx.y];
  if (tile < 0) return;
  const int expert = tile & 0xFFFF;
  const int m_start = d_bounds[expert] + (tile >> 16) * 128;
  const int m_end = min(d_bounds[expert + 1], m_start + 128);
  const int m_cnt = m_end - m_start;
  if (m_cnt <= 0) return;
  const int live = (m_cnt + 15) >> 4;

  union SharedMem {
    struct {
      alignas(16) u32 x[128][32];     // 16,384 B
      alignas(16) u32 w[16][16][32];  // 32,768 B
    } main;
    float epi[32][132];  // 16,896 B (2 M-tiles of post-SwiGLU activations)
  };
  __shared__ SharedMem smem;
  __shared__ std::int32_t s_slot[128];
  __shared__ float s_xs[128];
  __shared__ float s_rw[128];

  const int tid = threadIdx.x;
  if (tid < 128) {
    const int sl = (tid < m_cnt) ? d_rows[m_start + tid] : -1;
    s_slot[tid] = sl;
    s_rw[tid] = (sl >= 0 && route_w) ? route_w[sl] : 1.0F;
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int mw =
      wave >> 3;  // 0: decodes gate & computes even M-tiles; 1: up & odd
  const int w8 = wave & 7;
  const int blk_x = static_cast<int>(blockIdx.x);
  const int run_blk = blk_x >> 1;
  const int tin = (blk_x & 1) * 8 + w8;
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(mw ? wu_all : wg_all, mw ? wu_all_tab : wg_all_tab, expert,
                  exp_u32) +
      static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);

  const int live_rows = live * 16;
  const int sl0 = (load_r < live_rows) ? s_slot[load_r] : -1;
  const int sl1 = (load_r + 64 < live_rows) ? s_slot[load_r + 64] : -1;
  const int sls = (tid < live_rows) ? s_slot[tid] : -1;
  const std::int8_t* xp0 =
      (sl0 >= 0) ? (X + static_cast<std::size_t>(sl0 / x_div) * K + load_c * 4)
                 : nullptr;
  const std::int8_t* xp1 =
      (sl1 >= 0) ? (X + static_cast<std::size_t>(sl1 / x_div) * K + load_c * 4)
                 : nullptr;
  const float* xsp =
      (sls >= 0) ? (xs + static_cast<std::size_t>(sls / x_div) * n_groups)
                 : nullptr;

  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, tin, lane);

  float acc_g[4][8] = {};
  float acc_u[4][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const int sw_load_c = load_c ^ ((load_r & 7) << 2);
    if (load_r < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r][sw_load_c]) = xv0;
    if (load_r + 64 < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r + 64][sw_load_c]) = xv1;
    if (tid < live_rows) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &smem.main.w[wave][0][0]);
    LdsBarrier();

    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), tin, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t = p * 2 + mw;
      if (t >= live)
        break;
      const int xm = t * 16 + l16;
      i32x8 cg = kI32ToF32BiasVec;
      i32x8 cu = kI32ToF32BiasVec;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int sw_c = (ks ^ (l16 & 7)) * 4;
        const i32x4 a = *reinterpret_cast<const i32x4*>(&smem.main.x[xm][sw_c]);
        const i32x4 bg =
            *reinterpret_cast<const i32x4*>(&smem.main.w[w8][l16][sw_c]);
        const i32x4 bu =
            *reinterpret_cast<const i32x4*>(&smem.main.w[8 + w8][l16][sw_c]);
        cg = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, bg, cg,
                                                        false);
        cu = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, bu, cu,
                                                        false);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float sc = s_xs[t * 16 + 2 * e + half];
        acc_g[p][e] = __builtin_fmaf(BiasedI32ToF32(cg[e]), sc, acc_g[p][e]);
        acc_u[p][e] = __builtin_fmaf(BiasedI32ToF32(cu[e]), sc, acc_u[p][e]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  // Fused in-register SwiGLU + WHT128 + a8g128 epilogue: two 16-slot tiles per
  // barrier, halving epilogue LDS traffic and synchronization.
  const int col_local = w8 * 16 + l16;
  const std::size_t ws_off =
      static_cast<std::size_t>(expert) * N + blk_x * 128 + col_local;
  const float wsg = wsg_all[ws_off];
  const float wsu = wsu_all[ws_off];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int t0 = p * 2;
    if (t0 >= live)
      break;
    const int my_t = t0 + mw;
    if (my_t < live) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r_in_tile = 2 * e + half;
        float gv = acc_g[p][e] * wsg;
        float uv = acc_u[p][e] * wsu;
        if (limit > 0.0F) {
          gv = fminf(gv, limit);
          uv = fminf(fmaxf(uv, -limit), limit);
        }
        smem.epi[mw * 16 + r_in_tile][col_local] =
            Silu(gv) * uv * s_rw[my_t * 16 + r_in_tile];
      }
    }
    LdsBarrier();

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int local_r = (t0 + sub) * 16 + wave;
      if (local_r < m_cnt && s_slot[local_r] >= 0) {
        const int b_row = m_start + local_r;
        const float4 f4 = *reinterpret_cast<const float4*>(
            &smem.epi[sub * 16 + wave][lane << 2]);
        float v[4] = {f4.x, f4.y, f4.z, f4.w};
        Wht128WaveQuant(
            v,
            out_xq + static_cast<std::size_t>(b_row) * (N >> 2) + (blk_x << 5),
            out_xs + static_cast<std::size_t>(b_row) * (N >> 7) + blk_x);
      }
    }
    LdsBarrier();
  }
}

template<int V, int StepBits, bool BucketIn = false, bool OutHalf = false>
__global__ void __launch_bounds__(512, 2)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
    HaloTqRoutedSingleWmmaKernel(const std::int8_t* __restrict__ X,
                                 const float* __restrict__ xs,
                                 const u32* __restrict__ w_all,
                                 const u32* const* __restrict__ w_all_tab,
                                 const float* __restrict__ ws_all,
                                 const std::int32_t* __restrict__ d_rows,
                                 const std::int32_t* __restrict__ d_bounds,
                                 const std::int32_t* __restrict__ d_tiles,
                                 void* __restrict__ Y_void, int N, int K,
                                 int x_div) {
  constexpr int B = (V == 1) ? (2 * StepBits) : StepBits;

  const int tile = d_tiles[blockIdx.y];
  if (tile < 0) return;
  const int expert = tile & 0xFFFF;
  const int m_start = d_bounds[expert] + (tile >> 16) * 128;
  const int m_end = min(d_bounds[expert + 1], m_start + 128);
  const int m_cnt = m_end - m_start;
  if (m_cnt <= 0) return;
  const int live = (m_cnt + 15) >> 4;

  union SharedMem {
    struct {
      alignas(16) u32 x[128][32];     // 16,384 B
      alignas(16) u32 w[16][16][32];  // 32,768 B
    } main;
    float stage[16][260];  // 16,640 B
  };
  __shared__ SharedMem smem;
  __shared__ std::int32_t s_slot[128];
  __shared__ float s_xs[128];

  const int tid = threadIdx.x;
  if (tid < 128) {
    s_slot[tid] = (tid < m_cnt) ? d_rows[m_start + tid] : -1;
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int run_blk = static_cast<int>(blockIdx.x);
  const int n_groups = K >> 7;

  const int load_r = tid >> 3;
  const int load_c = (tid & 7) << 2;

  const std::size_t exp_u32 =
      static_cast<std::size_t>(N >> 8) * (static_cast<std::size_t>(K) * 4 * B);
  const u32* p_run =
      ExpertCodes(w_all, w_all_tab, expert, exp_u32) +
      static_cast<std::size_t>(run_blk) * (static_cast<std::size_t>(K) * 4 * B);
  const float* ws = ws_all + static_cast<std::size_t>(expert) * N;

  const int live_rows = live * 16;
  const std::int8_t* xp0 = nullptr;
  const std::int8_t* xp1 = nullptr;
  const float* xsp = nullptr;
  if constexpr (BucketIn) {
    if (load_r < m_cnt)
      xp0 = X + static_cast<std::size_t>(m_start + load_r) * K + load_c * 4;
    if (load_r + 64 < m_cnt)
      xp1 =
          X + static_cast<std::size_t>(m_start + load_r + 64) * K + load_c * 4;
    if (tid < m_cnt)
      xsp = xs + static_cast<std::size_t>(m_start + tid) * n_groups;
  } else {
    const int sl0 = (load_r < live_rows) ? s_slot[load_r] : -1;
    const int sl1 = (load_r + 64 < live_rows) ? s_slot[load_r + 64] : -1;
    const int sls = (tid < live_rows) ? s_slot[tid] : -1;
    xp0 = (sl0 >= 0)
              ? (X + static_cast<std::size_t>(sl0 / x_div) * K + load_c * 4)
              : nullptr;
    xp1 = (sl1 >= 0)
              ? (X + static_cast<std::size_t>(sl1 / x_div) * K + load_c * 4)
              : nullptr;
    xsp = (sls >= 0)
              ? (xs + static_cast<std::size_t>(sls / x_div) * n_groups)
              : nullptr;
  }

  uint4 xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0, 0, 0, 0);
  uint4 xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0, 0, 0, 0);
  float xsv = xsp ? xsp[0] : 0.0F;
  RawTile<B> raw_w = LoadRawTile<B>(p_run, wave, lane);

  float acc[8][8] = {};
  for (int g = 0; g < n_groups; ++g) {
    const int sw_load_c = load_c ^ ((load_r & 7) << 2);
    if (load_r < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r][sw_load_c]) = xv0;
    if (load_r + 64 < live_rows)
      *reinterpret_cast<uint4*>(&smem.main.x[load_r + 64][sw_load_c]) = xv1;
    if (tid < live_rows) s_xs[tid] = xsv;
    DecodeRawTileToLds<V, StepBits>(raw_w, lane, &smem.main.w[wave][0][0]);
    LdsBarrier();

    if (g + 1 < n_groups) {
      const int kn = (g + 1) << 7;
      xv0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kn)
                : make_uint4(0, 0, 0, 0);
      xv1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kn)
                : make_uint4(0, 0, 0, 0);
      xsv = xsp ? xsp[g + 1] : 0.0F;
      raw_w = LoadRawTile<B>(
          p_run + static_cast<std::size_t>(g + 1) * (512 * B), wave, lane);
    }
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t0 = p * 2;
      if (t0 >= live) break;
      const int t1 = t0 + 1;
      const bool has1 = (t1 < live);
      const int xm0 = t0 * 16 + l16;
      const int xm1 = t1 * 16 + l16;
      i32x8 c0 = kI32ToF32BiasVec;
      i32x8 c1 = kI32ToF32BiasVec;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int sw_c = (ks ^ (l16 & 7)) * 4;
        const i32x4 b_vec =
            *reinterpret_cast<const i32x4*>(&smem.main.w[wave][l16][sw_c]);
        const i32x4 a0 =
            *reinterpret_cast<const i32x4*>(&smem.main.x[xm0][sw_c]);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b_vec,
                                                        c0, false);
        if (has1) {
          const i32x4 a1 =
              *reinterpret_cast<const i32x4*>(&smem.main.x[xm1][sw_c]);
          c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b_vec,
                                                          c1, false);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[t0][e] = __builtin_fmaf(BiasedI32ToF32(c0[e]),
                                    s_xs[t0 * 16 + 2 * e + half], acc[t0][e]);
        if (has1) {
          acc[t1][e] = __builtin_fmaf(BiasedI32ToF32(c1[e]),
                                      s_xs[t1 * 16 + 2 * e + half], acc[t1][e]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
  }

  // Coalesced float4 stores via LDS staging (16 tokens x 256 cols per tile).
  const int col_local = wave * 16 + l16;
  const float wsc = ws[run_blk * 256 + col_local];
  const int s_col = lane * 8;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live) break;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      smem.stage[2 * e + half][col_local] = acc[t][e] * wsc;
    LdsBarrier();

    const int slot = s_slot[t * 16 + wave];
    if (slot >= 0) {
      const float4 lo =
          *reinterpret_cast<const float4*>(&smem.stage[wave][s_col]);
      const float4 hi =
          *reinterpret_cast<const float4*>(&smem.stage[wave][s_col + 4]);
      if constexpr (OutHalf) {
        const auto clamp_h = [](float v) {
          return __float2half(fmaxf(-65504.0F, fminf(65504.0F, v)));
        };
        const __half2 h0 = __halves2half2(clamp_h(lo.x), clamp_h(lo.y));
        const __half2 h1 = __halves2half2(clamp_h(lo.z), clamp_h(lo.w));
        const __half2 h2 = __halves2half2(clamp_h(hi.x), clamp_h(hi.y));
        const __half2 h3 = __halves2half2(clamp_h(hi.z), clamp_h(hi.w));
        const uint4 pack = make_uint4(
            __builtin_bit_cast(u32, h0), __builtin_bit_cast(u32, h1),
            __builtin_bit_cast(u32, h2), __builtin_bit_cast(u32, h3));
        __half* dst = static_cast<__half*>(Y_void) +
                      static_cast<std::size_t>(slot) * N + run_blk * 256 +
                      s_col;
        *reinterpret_cast<uint4*>(dst) = pack;
      } else {
        float* dst = static_cast<float*>(Y_void) +
                     static_cast<std::size_t>(slot) * N + run_blk * 256 + s_col;
        *reinterpret_cast<float4*>(dst) = lo;
        *reinterpret_cast<float4*>(dst + 4) = hi;
      }
    }
    LdsBarrier();
  }
}

template <typename Fn>
bool DispatchMode(int v, int step_bits, Fn&& fn) {
  if (v == 2 && step_bits == 5) {
    fn.template operator()<2, 5>();
    return true;
  }
  if (v == 2 && step_bits == 6) {
    fn.template operator()<2, 6>();
    return true;
  }
  if (v == 2 && step_bits == 7) {
    fn.template operator()<2, 7>();
    return true;
  }
  if (v == 2 && step_bits == 8) {
    fn.template operator()<2, 8>();
    return true;
  }
  if (v == 1 && step_bits == 3) {
    fn.template operator()<1, 3>();
    return true;
  }
  if (v == 1 && step_bits == 4) {
    fn.template operator()<1, 4>();
    return true;
  }
  if (v == 1 && step_bits == 5) {
    fn.template operator()<1, 5>();
    return true;
  }
  return false;
}

}  // namespace

bool HaloTqQuantizeInput(const float* x_f32, const __half* x_f16,
                         std::uint32_t rows, std::uint32_t k,
                         const HaloTqScratch& scratch, hipStream_t stream) {
  if (rows == 0 || k == 0 || (k % 128) != 0) return false;
  const std::size_t need_xq = static_cast<std::size_t>(rows) * (k / 4);
  const std::size_t need_xs = static_cast<std::size_t>(rows) * (k / 128);
  if (!scratch.xq || !scratch.xs || need_xq > scratch.xq_words ||
      need_xs > scratch.xs_floats)
    return false;
  const std::uint32_t total_waves = rows * (k / 128);
  const std::uint32_t blocks = (total_waves + 7U) / 8U;
  if (x_f16) {
    Wht128QuantA8F16Kernel<<<blocks, 256, 0, stream>>>(
        x_f16, scratch.xq, scratch.xs, static_cast<int>(rows),
        static_cast<int>(k));
  } else if (x_f32) {
    Wht128QuantA8F32Kernel<<<blocks, 256, 0, stream>>>(
        x_f32, scratch.xq, scratch.xs, static_cast<int>(rows),
        static_cast<int>(k));
  } else {
    return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool HaloTqSwigluQuantizeInput(const float* gate, const float* up,
                               const float* route_w, float limit,
                               std::uint32_t rows, std::uint32_t k,
                               const HaloTqScratch& scratch,
                               hipStream_t stream) {
  if (!gate || !up || rows == 0 || k == 0 || (k % 128) != 0) return false;
  const std::size_t need_xq = static_cast<std::size_t>(rows) * (k / 4);
  const std::size_t need_xs = static_cast<std::size_t>(rows) * (k / 128);
  if (!scratch.xq || !scratch.xs || need_xq > scratch.xq_words ||
      need_xs > scratch.xs_floats)
    return false;
  const std::uint32_t total_waves = rows * (k / 128);
  const std::uint32_t blocks = (total_waves + 7U) / 8U;
  SwigluWht128QuantA8Kernel<<<blocks, 256, 0, stream>>>(
      gate, up, route_w, limit, scratch.xq, scratch.xs, static_cast<int>(rows),
      static_cast<int>(k));
  return hipGetLastError() == hipSuccess;
}

__global__ void ZeroOutIfSkippedSlotsKernel(const std::int32_t* __restrict__ d_bounds,
                                            int n_experts, int slots,
                                            float* __restrict__ out_slots,
                                            int out_dim) {
  // Fast path: when all slots are valid, d_bounds[n_experts] == slots -> 0 writes!
  if (d_bounds[n_experts] >= slots) return;
  const std::size_t total = static_cast<std::size_t>(slots) * out_dim;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    out_slots[i] = 0.0F;
  }
}

__global__ void ZeroOutIfSkippedSlotsHalfKernel(
    const std::int32_t* __restrict__ d_bounds, int n_experts, int slots,
    __half* __restrict__ out_slots, int out_dim) {
  if (d_bounds[n_experts] >= slots)
    return;
  const std::size_t total = static_cast<std::size_t>(slots) * out_dim;
  const __half z = __float2half(0.0F);
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    out_slots[i] = z;
  }
}

// Vectorized slot reduction over FP16 out_slots [n][used][dim] -> FP16
// out_sum [n][dim] (dim % 8 == 0). Deterministic slot-0..used-1 FP32 sum.
__global__ void HaloTqSumSlotsHalfKernel(const __half* __restrict__ slots_f16,
                                         __half* __restrict__ out_f16,
                                         std::uint32_t used,
                                         std::uint32_t dim_vec8) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= dim_vec8)
    return;
  const auto* src = reinterpret_cast<const uint4*>(slots_f16) +
                    static_cast<std::size_t>(t) * used * dim_vec8 + c8;
  float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
  float a4 = 0.0F, a5 = 0.0F, a6 = 0.0F, a7 = 0.0F;
  for (std::uint32_t s = 0; s < used; ++s) {
    const uint4 v = src[static_cast<std::size_t>(s) * dim_vec8];
    const float2 p0 = __half22float2(__builtin_bit_cast(__half2, v.x));
    const float2 p1 = __half22float2(__builtin_bit_cast(__half2, v.y));
    const float2 p2 = __half22float2(__builtin_bit_cast(__half2, v.z));
    const float2 p3 = __half22float2(__builtin_bit_cast(__half2, v.w));
    a0 += p0.x;
    a1 += p0.y;
    a2 += p1.x;
    a3 += p1.y;
    a4 += p2.x;
    a5 += p2.y;
    a6 += p3.x;
    a7 += p3.y;
  }
  const uint4 out_v =
      make_uint4(__builtin_bit_cast(
                     u32, __halves2half2(__float2half(a0), __float2half(a1))),
                 __builtin_bit_cast(
                     u32, __halves2half2(__float2half(a2), __float2half(a3))),
                 __builtin_bit_cast(
                     u32, __halves2half2(__float2half(a4), __float2half(a5))),
                 __builtin_bit_cast(
                     u32, __halves2half2(__float2half(a6), __float2half(a7))));
  reinterpret_cast<uint4*>(
      out_f16)[static_cast<std::size_t>(t) * dim_vec8 + c8] = out_v;
}

// Batched dense launch: the tile shape depends on the pass, the results do not.
// OutSigmoidF16 stores half(sigmoid(y)) in y_f16 instead of y.
template<int V, int StepBits, bool OutSigmoidF16>
void LaunchDensePrefill(const HaloTqWeights& w, const std::int8_t* x_i8,
                        const float* xs, float* y_f32, __half* y_f16,
                        std::uint32_t rows, hipStream_t stream) {
  const int m = static_cast<int>(rows), n = static_cast<int>(w.out),
            k = static_cast<int>(w.in);
  if constexpr (V == 1 && StepBits == 5) {
    const std::uint32_t m_tiles_256 = (rows + 255U) / 256U;
    if (rows >= 256U && (w.out / 128U) * m_tiles_256 >= 64U) {
      dim3 grid(w.out / 128U, m_tiles_256);
      const bool swiz_m = (w.out <= 4096U);
      const bool one_out =
          OutSigmoidF16 || (y_f32 != nullptr && y_f16 == nullptr);
      if ((rows % 256U) == 0U && one_out) {
        void* y = OutSigmoidF16 ? static_cast<void*>(y_f16)
                                : static_cast<void*>(y_f32);
        if (swiz_m)
          HaloTqWmmaPrefill256x128F32Kernel1D5<true, OutSigmoidF16>
              <<<grid, 512, 0, stream>>>(x_i8, xs, w.codes, w.scales, y, m, n,
                                         k);
        else
          HaloTqWmmaPrefill256x128F32Kernel1D5<false, OutSigmoidF16>
              <<<grid, 512, 0, stream>>>(x_i8, xs, w.codes, w.scales, y, m, n,
                                         k);
      } else if (swiz_m) {
        HaloTqWmmaPrefill256x128Kernel1D5<true, OutSigmoidF16>
            <<<grid, 512, 0, stream>>>(x_i8, xs, w.codes, w.scales, y_f32,
                                       y_f16, m, n, k);
      } else {
        HaloTqWmmaPrefill256x128Kernel1D5<false, OutSigmoidF16>
            <<<grid, 512, 0, stream>>>(x_i8, xs, w.codes, w.scales, y_f32,
                                       y_f16, m, n, k);
      }
      return;
    }
  }
  const std::uint32_t m_tiles_128 = (rows + 127U) / 128U;
  // 128x256 uses 49.7 KiB LDS (1 block/CU = 40 blocks/wave on gfx1151),
  // so grids in [41..63] (notably wo 3072x16384 at M=512: 12x4 = 48 blocks)
  // hit a severe 40+8 CU tail wave; use 64x128 (2 blocks/CU) below 64.
  if ((w.out / 256U) * m_tiles_128 < 64U) {
    dim3 grid(w.out / 128U, (rows + 63U) / 64U);
    HaloTqWmmaPrefill64x128Kernel<V, StepBits, OutSigmoidF16>
        <<<grid, 256, 0, stream>>>(x_i8, xs, w.codes, w.scales, y_f32, y_f16, m,
                                   n, k);
  } else {
    dim3 grid(w.out / 256U, m_tiles_128);
    HaloTqWmmaPrefill128x256Kernel<V, StepBits, OutSigmoidF16>
        <<<grid, 512, 0, stream>>>(x_i8, xs, w.codes, w.scales, y_f32, y_f16, m,
                                   n, k);
  }
}

bool HaloTqDense(const HaloTqWeights& w, const float* x_f32,
                 const __half* x_f16, float* y_f32, __half* y_f16,
                 std::uint32_t rows, bool batched, const HaloTqScratch& scratch,
                 hipStream_t stream, float* gate_y, const float* add,
                 bool input_ready, const HaloTqScratch* quant_out) {
  if (!w.codes || !w.scales || !ValidMode(w.v, w.step_bits) ||
      (w.out % 256) != 0 || (w.in % 128) != 0 || rows == 0)
    return false;
  // Dense prefill (rows > 16) does not implement fused gate_y or add; fail
  // explicitly rather than silently dropping the requested operation.
  if (rows > 16U &&
      (gate_y != nullptr || add != nullptr || quant_out != nullptr))
    return false;
  if (quant_out != nullptr) {
    const std::size_t need_xq = static_cast<std::size_t>(rows) * (w.out / 4U);
    const std::size_t need_xs = static_cast<std::size_t>(rows) * (w.out / 128U);
    if (batched || gate_y == nullptr || add != nullptr || y_f32 != nullptr ||
        y_f16 != nullptr || !quant_out->xq || !quant_out->xs ||
        need_xq > quant_out->xq_words || need_xs > quant_out->xs_floats)
      return false;
  }
  if (!input_ready &&
      !HaloTqQuantizeInput(x_f32, x_f16, rows, w.in, scratch, stream))
    return false;

  const auto* x_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
  const bool use_m1 = (rows == 1) && !batched;
  const bool low_n_splitk =
      (quant_out == nullptr) && (w.out / 16U) < 512U && (w.in / 128U) >= 8U;
  // Prompt passes keep the prefill tiles at any size: split-K sums in another
  // order, so a short tail pass would differ from the same rows in a long one.
  const bool use_verify = (rows <= 16) && (!batched || gate_y || add);
  u32* q_xq = quant_out ? quant_out->xq : nullptr;
  float* q_xs = quant_out ? quant_out->xs : nullptr;
  const bool ok = DispatchMode(w.v, w.step_bits, [&]<int V, int StepBits>() {
    if (use_m1) {
      if (quant_out != nullptr) {
        HaloTqGemvM1GateQuant2TileKernel<V, StepBits>
            <<<w.out / 128U, 128, 0, stream>>>(w.codes, w.scales, scratch.xq,
                                               scratch.xs, gate_y, q_xq, q_xs,
                                               static_cast<int>(w.in));
      } else if (low_n_splitk) {
        HaloTqGemvM1SplitKKernel<V, StepBits, 8><<<w.out / 32U, 256, 0, stream>>>(
            w.codes, w.scales, scratch.xq, scratch.xs, y_f32, y_f16, gate_y,
            add, static_cast<int>(w.in));
      } else {
        HaloTqGemvM1Kernel<V, StepBits><<<w.out / 64U, 128, 0, stream>>>(
            w.codes, w.scales, scratch.xq, scratch.xs, y_f32, y_f16, gate_y,
            add, static_cast<int>(w.in));
      }
    } else if (use_verify) {
      if (low_n_splitk) {
        HaloTqVerifyWmma16SplitKKernel<V, StepBits, 4>
            <<<w.out / 16U, 128, 0, stream>>>(
                w.codes, w.scales, x_i8, scratch.xs, y_f32, y_f16, gate_y, add,
                static_cast<int>(rows), static_cast<int>(w.out),
                static_cast<int>(w.in));
      } else if (rows == 2U && V == 1 && StepBits == 5) {
        HaloTqDenseGemv2Row2Tile1D5Kernel<<<w.out / 128U, 128, 0, stream>>>(
            w.codes, w.scales, scratch.xq, scratch.xs, y_f32, y_f16, gate_y,
            add, q_xq, q_xs, static_cast<int>(w.out), static_cast<int>(w.in));
      } else {
        HaloTqVerifyWmma16TwoTileKernel<V, StepBits>
            <<<w.out / 128U, 128, 0, stream>>>(
                w.codes, w.scales, x_i8, scratch.xs, y_f32, y_f16, gate_y, add,
                q_xq, q_xs, static_cast<int>(rows), static_cast<int>(w.out),
                static_cast<int>(w.in));
      }
    } else {
      LaunchDensePrefill<V, StepBits, false>(w, x_i8, scratch.xs, y_f32, y_f16,
                                             rows, stream);
    }
  });
  return ok && hipGetLastError() == hipSuccess;
}

bool HaloTqDensePair(const HaloTqWeights& w1, float* y1,
                     const HaloTqWeights& w2, float* y2, const float* x_f32,
                     const __half* x_f16, std::uint32_t rows, bool batched,
                     const HaloTqScratch& scratch, hipStream_t stream) {
  if (w1.in != w2.in) return false;
  if (!HaloTqQuantizeInput(x_f32, x_f16, rows, w1.in, scratch, stream))
    return false;
  return HaloTqDense(w1, nullptr, nullptr, y1, nullptr, rows, batched, scratch,
                     stream, nullptr, nullptr, /*input_ready=*/true) &&
         HaloTqDense(w2, nullptr, nullptr, y2, nullptr, rows, batched, scratch,
                     stream, nullptr, nullptr, /*input_ready=*/true);
}

namespace {

// The routed plan of a grouped linear, where slot s = row * groups + group:
// every group's rows in order, in tiles of 128.
__global__ void GroupedPlanKernel(std::int32_t* __restrict__ d_rows,
                                  std::int32_t* __restrict__ d_bounds,
                                  std::int32_t* __restrict__ d_tiles, int rows,
                                  int groups) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < rows * groups)
    d_rows[i] = (i % rows) * groups + i / rows;
  if (i <= groups)
    d_bounds[i] = i * rows;
  const int per_group = (rows + 127) / 128;
  if (i < per_group * groups)
    d_tiles[i] = (i / per_group) | ((i % per_group) << 16);
}

std::size_t GroupedPlanInts(std::uint32_t rows, std::uint32_t groups) noexcept {
  return static_cast<std::size_t>(rows) * groups + groups + 1U +
         static_cast<std::size_t>((rows + 127U) / 128U) * groups;
}

}  // namespace

std::size_t HaloTqGroupedWords(const HaloTqWeights& w, std::uint32_t rows,
                               bool batched) noexcept {
  return static_cast<std::size_t>(rows) * w.experts * (w.in / 4U) +
         (batched || rows > 16U ? GroupedPlanInts(rows, w.experts)
                                : kMoeVerifyTableWords);
}

bool HaloTqGrouped(const HaloTqWeights& w, const float* x, float* y,
                   std::uint32_t rows, bool batched, const std::int32_t* ids,
                   const HaloTqScratch& scratch, hipStream_t stream) {
  if (!w.codes || !w.scales || !ValidMode(w.v, w.step_bits) || rows == 0 ||
      rows > 65535U * 128U || w.experts == 0 || w.experts > 16U ||
      (w.out % 256) != 0 || (w.in % 128) != 0 ||
      scratch.xq_words < HaloTqGroupedWords(w, rows, batched))
    return false;
  const std::uint32_t slots = rows * w.experts;
  if (!HaloTqQuantizeInput(x, nullptr, slots, w.in, scratch, stream))
    return false;
  const auto* x_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
  u32* const behind = scratch.xq + static_cast<std::size_t>(slots) * (w.in / 4U);
  const int out = static_cast<int>(w.out), in = static_cast<int>(w.in);
  bool ok = false;
  if (batched || rows > 16U) {
    auto* const d_rows = reinterpret_cast<std::int32_t*>(behind);
    std::int32_t* const d_bounds = d_rows + slots;
    std::int32_t* const d_tiles = d_bounds + w.experts + 1U;
    const std::uint32_t tiles = (rows + 127U) / 128U * w.experts;
    GroupedPlanKernel<<<(slots + 1U + 255U) / 256U, 256, 0, stream>>>(
        d_rows, d_bounds, d_tiles, static_cast<int>(rows),
        static_cast<int>(w.experts));
    if (hipGetLastError() != hipSuccess)
      return false;
    ok = DispatchMode(w.v, w.step_bits, [&]<int V, int StepBits>() {
      HaloTqRoutedSingleWmmaKernel<V, StepBits>
          <<<dim3(w.out / 256U, tiles), 512, 0, stream>>>(
              x_i8, scratch.xs, w.codes, nullptr, w.scales, d_rows, d_bounds,
              d_tiles, y, out, in, 1);
    });
  } else if (rows == 1U) {
    ok = DispatchMode(w.v, w.step_bits, [&]<int V, int StepBits>() {
      HaloTqMoeSingle2TileKernel<V, StepBits>
          <<<dim3(w.out / 128U, slots), 128, 0, stream>>>(
              w.codes, nullptr, w.scales, ids, scratch.xq, scratch.xs, y, out,
              in, 1, static_cast<int>(w.experts), false);
    });
  } else {
    auto* const tbl = reinterpret_cast<MoeVerifyGroupTable*>(behind);
    GroupVerifySlotsKernel<<<1, 256, 0, stream>>>(
        ids, static_cast<int>(slots), static_cast<int>(w.experts), 16, tbl,
        nullptr, out);
    if (hipGetLastError() != hipSuccess)
      return false;
    ok = DispatchMode(w.v, w.step_bits, [&]<int V, int StepBits>() {
      HaloTqMoeSingleWmma2TileKernel<V, StepBits, true>
          <<<dim3(w.out / 128U, w.experts), 128, 0, stream>>>(
              w.codes, nullptr, w.scales, tbl, x_i8, scratch.xs, y, out, in, 1);
    });
  }
  return ok && hipGetLastError() == hipSuccess;
}

std::size_t HaloTqMoeDecodeWords(std::uint32_t n, std::uint32_t used,
                                 std::uint32_t in, std::uint32_t mid) noexcept {
  return std::max(static_cast<std::size_t>(n) * (in / 4U),
                  static_cast<std::size_t>(n) * used * (mid / 4U)) +
         kMoeVerifyTableWords;
}

bool HaloTqMoeDecode(const HaloTqWeights& gate_w, const HaloTqWeights& up_w,
                     const HaloTqWeights& down_w, const float* latent,
                     const std::int32_t* ids, const float* route_w, float limit,
                     std::uint32_t n, std::uint32_t used, float* ffn_a,
                     float* ffn_b, float* out_slots,
                     const HaloTqScratch& scratch, hipStream_t stream,
                     const HaloTqMoePass& pass) {
  if (n == 0 || used == 0 || !ffn_a || gate_w.experts == 0 ||
      gate_w.experts != up_w.experts || gate_w.experts != down_w.experts ||
      gate_w.in != up_w.in || gate_w.out != up_w.out || down_w.in != gate_w.out)
    return false;
  const std::uint32_t slots = n * used;
  // Gate and up of different sizes take the SwiGLU's rows through `scratch`,
  // so the second launch of a split batch can't reuse the input there.
  const bool same_gu =
      (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits);
  if (!(pass.input_ready && same_gu) &&
      !HaloTqQuantizeInput(latent, nullptr, n, gate_w.in, scratch, stream))
    return false;

  const std::size_t max_xq_used = std::max(
      static_cast<std::size_t>(n) * (gate_w.in / 4U),
      static_cast<std::size_t>(slots) * (down_w.in / 4U));
  if (n >= 2U && n <= 16U && slots <= 256U &&
      scratch.xq_words >= max_xq_used + kMoeVerifyTableWords) {
    const bool use_sudot4_n2 = same_gu && (n == 2U) && gate_w.v == 2 &&
                               gate_w.step_bits == 8 && down_w.v == 2 &&
                               down_w.step_bits == 8;
    const int max_group = use_sudot4_n2 ? 2 : 16;
    auto* tbl = reinterpret_cast<MoeVerifyGroupTable*>(
        scratch.xq + (scratch.xq_words - kMoeVerifyTableWords));
    GroupVerifySlotsKernel<<<1, 256, 0, stream>>>(
        ids, static_cast<int>(slots), static_cast<int>(gate_w.experts),
        max_group, tbl, pass.keep_skipped ? nullptr : out_slots,
        static_cast<int>(down_w.out));
    if (hipGetLastError() != hipSuccess) return false;

    if (use_sudot4_n2) {
      auto* mid_xq = reinterpret_cast<u32*>(ffn_a);
      float* mid_xs =
          ffn_a + static_cast<std::size_t>(slots) * (gate_w.out / 4U);
      HaloTqMoeFusedGateUpGemv2TileB8Kernel<2>
          <<<dim3(gate_w.out / 128U, slots), 256, 0, stream>>>(
              gate_w.codes, gate_w.table, gate_w.scales, up_w.codes, up_w.table,
              up_w.scales, tbl, scratch.xq, scratch.xs, route_w, limit, mid_xq,
              mid_xs, static_cast<int>(gate_w.out), static_cast<int>(gate_w.in),
              static_cast<int>(used));
      if (hipGetLastError() != hipSuccess)
        return false;
      HaloTqMoeDownGemv2TileB8Kernel<2>
          <<<dim3(down_w.out / 128U, slots), 128, 0, stream>>>(
              down_w.codes, down_w.table, down_w.scales, tbl, mid_xq, mid_xs,
              out_slots, static_cast<int>(down_w.out),
              static_cast<int>(down_w.in));
      return hipGetLastError() == hipSuccess;
    }

    const auto* x_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
    const std::int8_t* down_i8 = nullptr;
    const float* down_xs = nullptr;
    if (same_gu) {
      auto* mid_xq = reinterpret_cast<u32*>(ffn_a);
      float* mid_xs =
          ffn_a + static_cast<std::size_t>(slots) * (gate_w.out / 4U);
      const bool ok =
          DispatchMode(gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
            HaloTqMoeFusedGateUpWmma2TileKernel<V, StepBits>
                <<<dim3(gate_w.out / 128U, slots), 256, 0, stream>>>(
                    gate_w.codes, gate_w.table, gate_w.scales, up_w.codes,
                    up_w.table, up_w.scales, tbl, x_i8, scratch.xs, route_w,
                    limit, mid_xq, mid_xs, static_cast<int>(gate_w.out),
                    static_cast<int>(gate_w.in), static_cast<int>(used));
          });
      if (!ok || hipGetLastError() != hipSuccess) return false;
      down_i8 = reinterpret_cast<const std::int8_t*>(mid_xq);
      down_xs = mid_xs;
    } else {
      if (!ffn_b)
        return false;
      const bool ok_g =
          DispatchMode(gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
            HaloTqMoeSingleWmma2TileKernel<V, StepBits, false>
                <<<dim3(gate_w.out / 128U, slots), 128, 0, stream>>>(
                    gate_w.codes, gate_w.table, gate_w.scales, tbl, x_i8,
                    scratch.xs, ffn_a, static_cast<int>(gate_w.out),
                    static_cast<int>(gate_w.in), static_cast<int>(used));
          });
      const bool ok_u =
          DispatchMode(up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
            HaloTqMoeSingleWmma2TileKernel<V, StepBits, false>
                <<<dim3(up_w.out / 128U, slots), 128, 0, stream>>>(
                    up_w.codes, up_w.table, up_w.scales, tbl, x_i8, scratch.xs,
                    ffn_b, static_cast<int>(up_w.out),
                    static_cast<int>(up_w.in), static_cast<int>(used));
          });
      if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;
      if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots,
                                     down_w.in, scratch, stream))
        return false;
      down_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
      down_xs = scratch.xs;
    }

    const bool ok_d =
        DispatchMode(down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeSingleWmma2TileKernel<V, StepBits, true>
              <<<dim3(down_w.out / 128U, slots), 128, 0, stream>>>(
                  down_w.codes, down_w.table, down_w.scales, tbl, down_i8,
                  down_xs, out_slots, static_cast<int>(down_w.out),
                  static_cast<int>(down_w.in), 1);
        });
    return ok_d && hipGetLastError() == hipSuccess;
  }

  const u32* down_xq = scratch.xq;
  const float* down_xs = scratch.xs;
  if (same_gu) {
    auto* mid_xq = reinterpret_cast<u32*>(ffn_a);
    float* mid_xs = ffn_a + static_cast<std::size_t>(slots) * (gate_w.out / 4U);
    const bool ok =
        DispatchMode(gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeFusedGateUpM1Kernel<V, StepBits>
              <<<dim3(gate_w.out / 128U, slots), 256, 0, stream>>>(
                  gate_w.codes, gate_w.table, gate_w.scales, up_w.codes,
                  up_w.table, up_w.scales, ids, scratch.xq, scratch.xs, route_w,
                  limit, mid_xq, mid_xs, static_cast<int>(gate_w.out),
                  static_cast<int>(gate_w.in), static_cast<int>(used),
                  static_cast<int>(gate_w.experts));
        });
    if (!ok || hipGetLastError() != hipSuccess) return false;
    down_xq = mid_xq;
    down_xs = mid_xs;
  } else {
    if (!ffn_b)
      return false;
    const bool ok_g =
        DispatchMode(gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeSingle2TileKernel<V, StepBits>
              <<<dim3(gate_w.out / 128U, slots), 128, 0, stream>>>(
                  gate_w.codes, gate_w.table, gate_w.scales, ids, scratch.xq,
                  scratch.xs, ffn_a, static_cast<int>(gate_w.out),
                  static_cast<int>(gate_w.in), static_cast<int>(used),
                  static_cast<int>(gate_w.experts), false);
        });
    const bool ok_u =
        DispatchMode(up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqMoeSingle2TileKernel<V, StepBits>
              <<<dim3(up_w.out / 128U, slots), 128, 0, stream>>>(
                  up_w.codes, up_w.table, up_w.scales, ids, scratch.xq,
                  scratch.xs, ffn_b, static_cast<int>(up_w.out),
                  static_cast<int>(up_w.in), static_cast<int>(used),
                  static_cast<int>(up_w.experts), false);
        });
    if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;
    if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots,
                                   down_w.in, scratch, stream))
      return false;
  }

  const bool ok_d =
      DispatchMode(down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
        HaloTqMoeSingle2TileKernel<V, StepBits>
            <<<dim3(down_w.out / 128U, slots), 128, 0, stream>>>(
                down_w.codes, down_w.table, down_w.scales, ids, down_xq,
                down_xs, out_slots, static_cast<int>(down_w.out),
                static_cast<int>(down_w.in), 1,
                static_cast<int>(down_w.experts), pass.keep_skipped);
      });
  return ok_d && hipGetLastError() == hipSuccess;
}

bool HaloTqDenseSigmoidF16(const HaloTqWeights& w, const float* x_f32,
                           const __half* x_f16, __half* y_sig_f16,
                           std::uint32_t rows, const HaloTqScratch& scratch,
                           hipStream_t stream) {
  if (!w.codes || !w.scales || !y_sig_f16 || w.v != 1 || w.step_bits != 5 ||
      (w.out % 256) != 0 || (w.in % 128) != 0 || rows == 0)
    return false;
  if (!HaloTqQuantizeInput(x_f32, x_f16, rows, w.in, scratch, stream))
    return false;
  LaunchDensePrefill<1, 5, true>(
      w, reinterpret_cast<const std::int8_t*>(scratch.xq), scratch.xs, nullptr,
      y_sig_f16, rows, stream);
  return hipGetLastError() == hipSuccess;
}

bool HaloTqMoePrefill(const HaloTqWeights& gate_w, const HaloTqWeights& up_w,
                      const HaloTqWeights& down_w, const __half* latent_f16,
                      const std::int32_t* d_rows, const std::int32_t* d_bounds,
                      const std::int32_t* d_tiles, std::uint32_t max_tiles,
                      const float* route_w, float limit, std::uint32_t n,
                      std::uint32_t used, float* ffn_a, float* ffn_b,
                      float* out_slots, const HaloTqScratch& scratch,
                      hipStream_t stream, __half* out_sum_f16,
                      const HaloTqMoePass& pass) {
  if (n == 0 || used == 0 || max_tiles == 0 || gate_w.experts == 0 ||
      gate_w.experts != up_w.experts || gate_w.experts != down_w.experts ||
      gate_w.in != up_w.in || gate_w.out != up_w.out || down_w.in != gate_w.out)
    return false;
  const std::uint32_t slots = n * used;
  const bool half_slots = (out_sum_f16 != nullptr) && ((down_w.out % 8U) == 0U);
  // Guard skipped slots (invalid expert IDs filtered out by routed_plan_kernel)
  // with zero cost when all slots are valid.
  if (pass.keep_skipped) {
    // The batch's other launch fills them.
  } else if (half_slots) {
    ZeroOutIfSkippedSlotsHalfKernel<<<160, 256, 0, stream>>>(
        d_bounds, static_cast<int>(down_w.experts), static_cast<int>(slots),
        reinterpret_cast<__half*>(out_slots), static_cast<int>(down_w.out));
  } else {
    ZeroOutIfSkippedSlotsKernel<<<160, 256, 0, stream>>>(
        d_bounds, static_cast<int>(down_w.experts), static_cast<int>(slots),
        out_slots, static_cast<int>(down_w.out));
  }
  if (hipGetLastError() != hipSuccess) return false;
  const bool same_gu =
      (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits);
  if (!(pass.input_ready && same_gu) &&
      !HaloTqQuantizeInput(nullptr, latent_f16, n, gate_w.in, scratch, stream))
    return false;

  const auto* x_i8 = reinterpret_cast<const std::int8_t*>(scratch.xq);
  const std::int8_t* down_xi8 = x_i8;
  const float* down_xs = scratch.xs;

  if (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits) {
    // Pack fused SwiGLU+WHT128+a8g128 activations inside ffn_b (caller passes
    // s.ffn_c so s.ffn_b stays exclusive to overlap_shared on side_stream_!).
    auto* mid_xq = reinterpret_cast<u32*>(ffn_b);
    float* mid_xs =
        ffn_b + static_cast<std::size_t>(slots) * (gate_w.out / 4U);
    const bool ok =
        DispatchMode(gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqRoutedGateUpFusedWmmaKernel<V, StepBits>
              <<<dim3(gate_w.out / 128U, max_tiles), 512, 0, stream>>>(
                  x_i8, scratch.xs, gate_w.codes, gate_w.table, gate_w.scales,
                  up_w.codes, up_w.table, up_w.scales, d_rows, d_bounds,
                  d_tiles, route_w, limit, mid_xq, mid_xs,
                  static_cast<int>(gate_w.out), static_cast<int>(gate_w.in),
                  static_cast<int>(used));
        });
    if (!ok || hipGetLastError() != hipSuccess) return false;
    down_xi8 = reinterpret_cast<const std::int8_t*>(mid_xq);
    down_xs = mid_xs;
  } else {
    const bool ok_g =
        DispatchMode(gate_w.v, gate_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqRoutedSingleWmmaKernel<V, StepBits>
              <<<dim3(gate_w.out / 256U, max_tiles), 512, 0, stream>>>(
                  x_i8, scratch.xs, gate_w.codes, gate_w.table, gate_w.scales,
                  d_rows, d_bounds, d_tiles, ffn_a,
                  static_cast<int>(gate_w.out), static_cast<int>(gate_w.in),
                  static_cast<int>(used));
        });
    const bool ok_u =
        DispatchMode(up_w.v, up_w.step_bits, [&]<int V, int StepBits>() {
          HaloTqRoutedSingleWmmaKernel<V, StepBits>
              <<<dim3(up_w.out / 256U, max_tiles), 512, 0, stream>>>(
                  x_i8, scratch.xs, up_w.codes, up_w.table, up_w.scales, d_rows,
                  d_bounds, d_tiles, ffn_b, static_cast<int>(up_w.out),
                  static_cast<int>(up_w.in), static_cast<int>(used));
        });
    if (!ok_g || !ok_u || hipGetLastError() != hipSuccess) return false;
    if (!HaloTqSwigluQuantizeInput(ffn_a, ffn_b, route_w, limit, slots,
                                   down_w.in, scratch, stream))
      return false;
  }

  const bool fused_bucket =
      (gate_w.v == up_w.v && gate_w.step_bits == up_w.step_bits);
  const bool ok_d =
      DispatchMode(down_w.v, down_w.step_bits, [&]<int V, int StepBits>() {
        if (half_slots) {
          if (fused_bucket) {
            HaloTqRoutedSingleWmmaKernel<V, StepBits, true, true>
                <<<dim3(down_w.out / 256U, max_tiles), 512, 0, stream>>>(
                    down_xi8, down_xs, down_w.codes, down_w.table,
                    down_w.scales, d_rows, d_bounds, d_tiles, out_slots,
                    static_cast<int>(down_w.out), static_cast<int>(down_w.in),
                    1);
          } else {
            HaloTqRoutedSingleWmmaKernel<V, StepBits, false, true>
                <<<dim3(down_w.out / 256U, max_tiles), 512, 0, stream>>>(
                    down_xi8, down_xs, down_w.codes, down_w.table,
                    down_w.scales, d_rows, d_bounds, d_tiles, out_slots,
                    static_cast<int>(down_w.out), static_cast<int>(down_w.in),
                    1);
          }
        } else if (fused_bucket) {
          HaloTqRoutedSingleWmmaKernel<V, StepBits, true, false>
              <<<dim3(down_w.out / 256U, max_tiles), 512, 0, stream>>>(
                  down_xi8, down_xs, down_w.codes, down_w.table, down_w.scales,
                  d_rows, d_bounds, d_tiles, out_slots,
                  static_cast<int>(down_w.out), static_cast<int>(down_w.in), 1);
        } else {
          HaloTqRoutedSingleWmmaKernel<V, StepBits, false, false>
              <<<dim3(down_w.out / 256U, max_tiles), 512, 0, stream>>>(
                  down_xi8, down_xs, down_w.codes, down_w.table, down_w.scales,
                  d_rows, d_bounds, d_tiles, out_slots,
                  static_cast<int>(down_w.out), static_cast<int>(down_w.in), 1);
        }
      });
  if (!ok_d || hipGetLastError() != hipSuccess)
    return false;
  if (half_slots) {
    const std::uint32_t dim_vec8 = down_w.out / 8U;
    const std::uint32_t blk =
        dim_vec8 <= 256U ? ((dim_vec8 + 31U) & ~31U) : 256U;
    const std::uint32_t gx = (dim_vec8 + blk - 1U) / blk;
    HaloTqSumSlotsHalfKernel<<<dim3(gx, n), blk, 0, stream>>>(
        reinterpret_cast<const __half*>(out_slots), out_sum_f16, used,
        dim_vec8);
  }
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::deepseek41_multidrive::halotq::rocm
