// GPU unit tests for HaloTQ kernels on gfx1151:
// Validates all 7 (V, StepBits) modes across:
//   - HaloTqDense: M=1 (GEMV), M=4 & M=16 (VerifyWmma16), M=130 (Prefill128x64, non-multiple!)
//   - F16 inputs/outputs, fused gate_y *= sigmoid(out), fused out += add
//   - HaloTqMoeDecode (M=1 and M=4) and HaloTqMoePrefill (M=64, routed plan)
// against an exact host reference decoder + WHT128 + a8g128 oracle.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "halotq/format.hpp"
#include "halotq/rocm/halotq.hpp"
#include "kernels/rocm/ds41_v41.h"

namespace halotq = gufo::models::deepseek41_multidrive::halotq;
namespace rocm = gufo::models::deepseek41_multidrive::halotq::rocm;

namespace {

#define CHECK_HIP(expr)                                                  \
  do {                                                                   \
    const hipError_t e_ = (expr);                                        \
    if (e_ != hipSuccess) {                                              \
      std::fprintf(stderr, "%s:%d hip error: %s\n", __FILE__, __LINE__,  \
                   hipGetErrorString(e_));                               \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

#define CHECK(cond, msg)                                                 \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "%s:%d FAILED: %s\n", __FILE__, __LINE__,     \
                   (msg));                                               \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

void HostQuantizeWht128(const float* x, std::uint32_t rows, std::uint32_t k,
                        std::vector<std::int8_t>& xq, std::vector<float>& xs) {
  const std::uint32_t ng = k / 128;
  xq.resize(static_cast<std::size_t>(rows) * k);
  xs.resize(static_cast<std::size_t>(rows) * ng);
  std::vector<float> buf(128);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t g = 0; g < ng; ++g) {
      for (int i = 0; i < 128; ++i)
        buf[i] = x[static_cast<std::size_t>(r) * k + g * 128 + i];
      halotq::HostWht128InPlace(buf.data());
      float amax = 0.0F;
      for (float v : buf) amax = std::max(amax, std::fabs(v));
      const float sc = (amax > 0.0F) ? (amax / 127.0F) : 0.0F;
      const float inv = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
      xs[static_cast<std::size_t>(r) * ng + g] = sc;
      for (int i = 0; i < 128; ++i) {
        const int q = std::clamp(static_cast<int>(std::lrintf(buf[i] * inv)),
                                 -127, 127);
        xq[static_cast<std::size_t>(r) * k + g * 128 + i] =
            static_cast<std::int8_t>(q);
      }
    }
  }
}

void HostMatmulRef(const std::int8_t* xq, const float* xs,
                   const std::int8_t* wq, const float* ws, std::uint32_t rows,
                   std::uint32_t out, std::uint32_t in, float* y) {
  const std::uint32_t ng = in / 128;
  for (std::uint32_t m = 0; m < rows; ++m) {
    for (std::uint32_t n = 0; n < out; ++n) {
      float acc = 0.0F;
      for (std::uint32_t g = 0; g < ng; ++g) {
        int s = 0;
        for (int k = 0; k < 128; ++k) {
          s += static_cast<int>(xq[static_cast<std::size_t>(m) * in + g * 128 + k]) *
               static_cast<int>(wq[static_cast<std::size_t>(n) * in + g * 128 + k]);
        }
        acc = std::fma(static_cast<float>(s), xs[static_cast<std::size_t>(m) * ng + g], acc);
      }
      y[static_cast<std::size_t>(m) * out + n] = acc * ws[n];
    }
  }
}

void TestDenseMode(int v, int step_bits, rocm::HaloTqScratch& sc,
                   hipStream_t st, std::uint32_t N = 512,
                   std::uint32_t K = 384) {
  const std::size_t words = halotq::ExpertCodeWords(v, step_bits, N, K);
  std::mt19937 rng(1000 + v * 37 + step_bits);
  std::vector<std::uint32_t> hCodes(words);
  for (auto& u : hCodes) u = rng();
  std::vector<float> hScales(N);
  std::uniform_real_distribution<float> ud(0.001F, 0.02F);
  for (auto& f : hScales) f = ud(rng);

  std::vector<std::int8_t> hWq(static_cast<std::size_t>(N) * K);
  halotq::HostDecodeRunGroupInt8(hCodes.data(), N, K, v, step_bits, hWq.data());

  std::uint32_t* dCodes = nullptr;
  float* dScales = nullptr;
  CHECK_HIP(hipMalloc(&dCodes, words * 4));
  CHECK_HIP(hipMalloc(&dScales, N * 4));
  CHECK_HIP(hipMemcpy(dCodes, hCodes.data(), words * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dScales, hScales.data(), N * 4, hipMemcpyHostToDevice));
  rocm::HaloTqWeights w{dCodes, dScales, K, N, 1, v, step_bits};

  std::normal_distribution<float> nd(0.0F, 1.0F);
  for (std::uint32_t M : {1U, 4U, 16U, 24U, 64U, 130U}) {
    std::vector<float> hX(static_cast<std::size_t>(M) * K);
    for (auto& f : hX) f = nd(rng);
    std::vector<std::int8_t> hXq;
    std::vector<float> hXs;
    HostQuantizeWht128(hX.data(), M, K, hXq, hXs);
    std::vector<float> hRef(static_cast<std::size_t>(M) * N);
    HostMatmulRef(hXq.data(), hXs.data(), hWq.data(), hScales.data(), M, N, K,
                  hRef.data());

    float *dX = nullptr, *dY = nullptr;
    CHECK_HIP(hipMalloc(&dX, hX.size() * 4));
    CHECK_HIP(hipMalloc(&dY, hRef.size() * 4));
    CHECK_HIP(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    const bool batched = (M > 16U);
    CHECK(rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, M, batched, sc, st),
          "HaloTqDense failed");
    CHECK_HIP(hipStreamSynchronize(st));
    std::vector<float> hY(hRef.size());
    CHECK_HIP(hipMemcpy(hY.data(), dY, hY.size() * 4, hipMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (std::size_t i = 0; i < hRef.size(); ++i) {
      CHECK(std::isfinite(hY[i]) && std::isfinite(hRef[i]),
            "Non-finite value in Dense output or reference");
      const double err = std::fabs(hY[i] - hRef[i]);
      const double rel = err / std::max(1e-3, static_cast<double>(std::fabs(hRef[i])));
      max_rel = std::max(max_rel, rel);
    }
    // Small 1-LSB int8 rounding differences in WHT quantization are bounded well below 3%
    // (on identical quantized inputs, GEMV/WMMA match to 1e-4).
    if (max_rel > 0.05) {
      std::fprintf(stderr, "Dense (V=%d,S=%d,M=%u) max_rel=%.5f\n", v, step_bits, M, max_rel);
      std::exit(1);
    }
    CHECK_HIP(hipFree(dX));
    CHECK_HIP(hipFree(dY));
  }

  // Speculative verify passes must compute what one-token decoding computes:
  // every row of an M-row pass equals the same row run alone, bit for bit,
  // for the plain, gated and added outputs.
  {
    constexpr std::uint32_t kRows = 16;
    std::vector<float> hX(static_cast<std::size_t>(kRows) * K);
    for (auto& f : hX) f = nd(rng);
    std::vector<float> hSide(static_cast<std::size_t>(kRows) * N);
    for (auto& f : hSide) f = nd(rng);
    const std::size_t out_bytes = hSide.size() * 4;
    float *dX = nullptr, *dY = nullptr, *dSide = nullptr;
    CHECK_HIP(hipMalloc(&dX, hX.size() * 4));
    CHECK_HIP(hipMalloc(&dY, out_bytes));
    CHECK_HIP(hipMalloc(&dSide, out_bytes));
    CHECK_HIP(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dSide, hSide.data(), out_bytes, hipMemcpyHostToDevice));
    enum Op { kPlain, kGate, kAdd };
    for (const Op op : {kPlain, kGate, kAdd}) {
      auto run = [&](std::uint32_t rows_per_pass) {
        // The gated output multiplies in place, so it starts from hSide.
        CHECK_HIP(hipMemcpy(dY, hSide.data(), out_bytes, hipMemcpyHostToDevice));
        for (std::uint32_t r = 0; r < kRows; r += rows_per_pass) {
          const std::uint32_t m = std::min(rows_per_pass, kRows - r);
          float* y = dY + static_cast<std::size_t>(r) * N;
          CHECK(rocm::HaloTqDense(
                    w, dX + static_cast<std::size_t>(r) * K, nullptr,
                    op == kGate ? nullptr : y, nullptr, m, false, sc, st,
                    op == kGate ? y : nullptr,
                    op == kAdd ? dSide + static_cast<std::size_t>(r) * N
                               : nullptr),
                "HaloTqDense (exactness) failed");
        }
        CHECK_HIP(hipStreamSynchronize(st));
        std::vector<float> out(hSide.size());
        CHECK_HIP(hipMemcpy(out.data(), dY, out_bytes, hipMemcpyDeviceToHost));
        return out;
      };
      const std::vector<float> one = run(1);
      for (const std::uint32_t m : {2U, 3U, 5U, 8U, 16U}) {
        const std::vector<float> many = run(m);
        if (std::memcmp(one.data(), many.data(), out_bytes) != 0) {
          std::size_t bad = 0;
          for (std::size_t i = 0; i < one.size(); ++i) bad += one[i] != many[i];
          std::fprintf(stderr,
                       "Dense (V=%d,S=%d,%ux%u) op=%d: %u-row pass differs "
                       "from one-row passes in %zu of %zu outputs\n",
                       v, step_bits, N, K, static_cast<int>(op), m, bad,
                       one.size());
          std::exit(1);
        }
      }
    }
    // Fused gate_y -> WHT128 -> quant_out must match separate gate_y +
    // HaloTqQuantizeInput bit for bit (when not Split-K) and match M=1 fused
    // bit for bit across M = 2, 3, 4, 8, 16 for all shapes, without modifying
    // gate_y.
    {
      const bool ref_splitk = (N / 16U) < 512U && (K / 128U) >= 8U;
      const std::size_t q_words = static_cast<std::size_t>(kRows) * (N / 4U);
      const std::size_t s_floats = static_cast<std::size_t>(kRows) * (N / 128U);
      std::uint32_t *dQRef = nullptr, *dQFused = nullptr;
      float *dSRef = nullptr, *dSFused = nullptr;
      CHECK_HIP(hipMalloc(&dQRef, q_words * 4));
      CHECK_HIP(hipMalloc(&dQFused, q_words * 4));
      CHECK_HIP(hipMalloc(&dSRef, s_floats * 4));
      CHECK_HIP(hipMalloc(&dSFused, s_floats * 4));
      rocm::HaloTqScratch q_ref{dQRef, q_words, dSRef, s_floats};
      rocm::HaloTqScratch q_fused{dQFused, q_words, dSFused, s_floats};
      std::vector<std::uint32_t> hQOne(q_words);
      std::vector<float> hSOne(s_floats);
      for (std::uint32_t r = 0; r < kRows; ++r) {
        rocm::HaloTqScratch q_row{
            dQFused + static_cast<std::size_t>(r) * (N / 4U), N / 4U,
            dSFused + static_cast<std::size_t>(r) * (N / 128U), N / 128U};
        CHECK(rocm::HaloTqDense(w, dX + static_cast<std::size_t>(r) * K,
                                nullptr, nullptr, nullptr, 1, false, sc, st,
                                dSide + static_cast<std::size_t>(r) * N,
                                nullptr, false, &q_row),
              "HaloTqDense (fused M=1) failed");
      }
      CHECK_HIP(hipStreamSynchronize(st));
      CHECK_HIP(
          hipMemcpy(hQOne.data(), dQFused, q_words * 4, hipMemcpyDeviceToHost));
      CHECK_HIP(hipMemcpy(hSOne.data(), dSFused, s_floats * 4,
                          hipMemcpyDeviceToHost));
      for (const std::uint32_t m : {1U, 2U, 3U, 4U, 8U, 16U}) {
        const std::size_t m_out = static_cast<std::size_t>(m) * N;
        const std::size_t m_qw = static_cast<std::size_t>(m) * (N / 4U);
        const std::size_t m_sf = static_cast<std::size_t>(m) * (N / 128U);
        CHECK_HIP(
            hipMemcpy(dY, hSide.data(), m_out * 4, hipMemcpyHostToDevice));
        CHECK(rocm::HaloTqDense(w, dX, nullptr, nullptr, nullptr, m, false, sc,
                                st, dY, nullptr, false, &q_fused),
              "HaloTqDense (fused gate+quant) failed");
        CHECK_HIP(hipStreamSynchronize(st));
        std::vector<std::uint32_t> hQ1(m_qw);
        std::vector<float> hS1(m_sf), hGateAfter(m_out);
        CHECK_HIP(
            hipMemcpy(hQ1.data(), dQFused, m_qw * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(
            hipMemcpy(hS1.data(), dSFused, m_sf * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(
            hipMemcpy(hGateAfter.data(), dY, m_out * 4, hipMemcpyDeviceToHost));
        CHECK(std::memcmp(hQOne.data(), hQ1.data(), m_qw * 4) == 0,
              "Fused gate+quant xq mismatch vs M=1");
        CHECK(std::memcmp(hSOne.data(), hS1.data(), m_sf * 4) == 0,
              "Fused gate+quant xs mismatch vs M=1");
        CHECK(std::memcmp(hGateAfter.data(), hSide.data(), m_out * 4) == 0,
              "Fused gate+quant unexpectedly modified gate_y");
        if (!ref_splitk) {
          CHECK(rocm::HaloTqDense(w, dX, nullptr, nullptr, nullptr, m, false,
                                  sc, st, dY, nullptr),
                "HaloTqDense (ref gate) failed");
          CHECK(rocm::HaloTqQuantizeInput(dY, nullptr, m, N, q_ref, st),
                "HaloTqQuantizeInput (ref gate) failed");
          CHECK_HIP(hipStreamSynchronize(st));
          std::vector<std::uint32_t> hQ0(m_qw);
          std::vector<float> hS0(m_sf);
          CHECK_HIP(
              hipMemcpy(hQ0.data(), dQRef, m_qw * 4, hipMemcpyDeviceToHost));
          CHECK_HIP(
              hipMemcpy(hS0.data(), dSRef, m_sf * 4, hipMemcpyDeviceToHost));
          CHECK(std::memcmp(hQ0.data(), hQ1.data(), m_qw * 4) == 0,
                "Fused gate+quant xq mismatch vs unfused");
          CHECK(std::memcmp(hS0.data(), hS1.data(), m_sf * 4) == 0,
                "Fused gate+quant xs mismatch vs unfused");
        }
      }
      CHECK_HIP(hipFree(dQRef));
      CHECK_HIP(hipFree(dQFused));
      CHECK_HIP(hipFree(dSRef));
      CHECK_HIP(hipFree(dSFused));
    }
    CHECK_HIP(hipFree(dX));
    CHECK_HIP(hipFree(dY));
    CHECK_HIP(hipFree(dSide));
  }

  CHECK_HIP(hipFree(dCodes));
  CHECK_HIP(hipFree(dScales));
  std::printf("  Dense V=%d StepBits=%d (%ux%u) [M=1,4,16,24,64,130] OK\n", v,
              step_bits, N, K);
}

void HostMoeSlotRef(const float* latent_row, int exp_id, float route_w,
                    float limit, std::uint32_t N, std::uint32_t K,
                    std::uint32_t E,
                    const std::vector<std::vector<std::int8_t>>& hQg,
                    const std::vector<float>& hSg,
                    const std::vector<std::vector<std::int8_t>>& hQu,
                    const std::vector<float>& hSu,
                    const std::vector<std::vector<std::int8_t>>& hQd,
                    const std::vector<float>& hSd, float* out_row) {
  if (exp_id < 0 || static_cast<std::uint32_t>(exp_id) >= E) {
    std::fill(out_row, out_row + K, 0.0F);
    return;
  }
  std::vector<std::int8_t> xq;
  std::vector<float> xs;
  HostQuantizeWht128(latent_row, 1, K, xq, xs);
  std::vector<float> g_out(N), u_out(N), mid(N);
  HostMatmulRef(xq.data(), xs.data(), hQg[exp_id].data(),
                hSg.data() + static_cast<std::size_t>(exp_id) * N, 1, N, K,
                g_out.data());
  HostMatmulRef(xq.data(), xs.data(), hQu[exp_id].data(),
                hSu.data() + static_cast<std::size_t>(exp_id) * N, 1, N, K,
                u_out.data());
  for (std::uint32_t i = 0; i < N; ++i) {
    float g = std::min(g_out[i], limit);
    float u = std::clamp(u_out[i], -limit, limit);
    float silu = g / (1.0F + std::exp(-g));
    mid[i] = silu * u * route_w;
  }
  std::vector<std::int8_t> mq;
  std::vector<float> ms;
  HostQuantizeWht128(mid.data(), 1, N, mq, ms);
  HostMatmulRef(mq.data(), ms.data(), hQd[exp_id].data(),
                hSd.data() + static_cast<std::size_t>(exp_id) * K, 1, K, N,
                out_row);
}

void TestMoeCase(rocm::HaloTqScratch& sc, hipStream_t st, const char* label,
                 std::uint32_t E, std::uint32_t N, std::uint32_t K,
                 std::uint32_t used, std::uint32_t M_pre, int vg, int sbg,
                 int vu, int sbu, int vd, int sbd, bool skewed_routing,
                 bool inject_invalid_ids, bool check_cpu_ref) {
  std::mt19937 rng(777 + E * 13 + N + sbg * 7 + sbu * 3);
  std::uniform_real_distribution<float> ud(0.002F, 0.015F);
  std::normal_distribution<float> nd(0.0F, 0.7F);

  auto make_stack = [&](int v, int sb, std::uint32_t out_d, std::uint32_t in_d,
                        std::vector<std::uint32_t>& hC, std::vector<float>& hS,
                        std::vector<std::vector<std::int8_t>>& hQ) {
    const std::size_t ew = halotq::ExpertCodeWords(v, sb, out_d, in_d);
    hC.resize(static_cast<std::size_t>(E) * ew);
    for (auto& u : hC) u = rng();
    hS.resize(static_cast<std::size_t>(E) * out_d);
    for (auto& f : hS) f = ud(rng);
    if (check_cpu_ref) {
      hQ.resize(E);
      for (std::uint32_t e = 0; e < E; ++e) {
        hQ[e].resize(static_cast<std::size_t>(out_d) * in_d);
        halotq::HostDecodeRunGroupInt8(hC.data() + static_cast<std::size_t>(e) * ew,
                                       out_d, in_d, v, sb, hQ[e].data());
      }
    }
  };

  std::vector<std::uint32_t> hCg, hCu, hCd;
  std::vector<float> hSg, hSu, hSd;
  std::vector<std::vector<std::int8_t>> hQg, hQu, hQd;
  make_stack(vg, sbg, N, K, hCg, hSg, hQg);
  make_stack(vu, sbu, N, K, hCu, hSu, hQu);
  make_stack(vd, sbd, K, N, hCd, hSd, hQd);

  std::uint32_t *dCg = nullptr, *dCu = nullptr, *dCd = nullptr;
  float *dSg = nullptr, *dSu = nullptr, *dSd = nullptr;
  CHECK_HIP(hipMalloc(&dCg, hCg.size() * 4));
  CHECK_HIP(hipMalloc(&dCu, hCu.size() * 4));
  CHECK_HIP(hipMalloc(&dCd, hCd.size() * 4));
  CHECK_HIP(hipMalloc(&dSg, hSg.size() * 4));
  CHECK_HIP(hipMalloc(&dSu, hSu.size() * 4));
  CHECK_HIP(hipMalloc(&dSd, hSd.size() * 4));
  CHECK_HIP(hipMemcpy(dCg, hCg.data(), hCg.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dCu, hCu.data(), hCu.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dCd, hCd.data(), hCd.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dSg, hSg.data(), hSg.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dSu, hSu.data(), hSu.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dSd, hSd.data(), hSd.size() * 4, hipMemcpyHostToDevice));

  rocm::HaloTqWeights wg{dCg, dSg, K, N, E, vg, sbg};
  rocm::HaloTqWeights wu{dCu, dSu, K, N, E, vu, sbu};
  rocm::HaloTqWeights wd{dCd, dSd, N, K, E, vd, sbd};

  const std::uint32_t slots = M_pre * used;
  std::vector<float> hLat(static_cast<std::size_t>(M_pre) * K);
  std::vector<__half> hLat16(static_cast<std::size_t>(M_pre) * K);
  for (std::size_t i = 0; i < hLat.size(); ++i) {
    hLat16[i] = __float2half_rn(nd(rng));
    hLat[i] = __half2float(hLat16[i]);
  }
  std::vector<std::int32_t> hIds(slots);
  std::vector<float> hRw(slots);
  if (skewed_routing) {
    // Force exact multi-tile counts: expert 0 gets 127, expert 1 gets 128, expert 2 gets 129.
    std::uint32_t s = 0;
    for (int i = 0; i < 127 && s < slots; ++i, ++s) { hIds[s] = 0; hRw[s] = 0.25F; }
    for (int i = 0; i < 128 && s < slots; ++i, ++s) { hIds[s] = 1; hRw[s] = 0.25F; }
    for (int i = 0; i < 129 && s < slots; ++i, ++s) { hIds[s] = 2; hRw[s] = 0.25F; }
    for (; s < slots; ++s) {
      hIds[s] = static_cast<std::int32_t>(3 + (rng() % (E - 3)));
      hRw[s] = 0.25F;
    }
  } else {
    for (std::uint32_t s = 0; s < slots; ++s) {
      hIds[s] = static_cast<std::int32_t>(rng() % E);
      hRw[s] = 0.25F;
    }
  }
  if (inject_invalid_ids && slots >= 4) {
    hIds[1] = -1;
    hIds[3] = static_cast<std::int32_t>(E);
  }

  float *dLat = nullptr, *dRw = nullptr, *dFa = nullptr, *dFb = nullptr,
        *dOutDec = nullptr, *dOutPre = nullptr;
  __half* dLat16 = nullptr;
  std::int32_t *dIds = nullptr, *dRows = nullptr, *dBounds = nullptr, *dTiles = nullptr;
  const std::uint32_t max_tiles =
      std::min<std::uint32_t>(slots, slots / 128U + E);
  CHECK_HIP(hipMalloc(&dLat, hLat.size() * 4));
  CHECK_HIP(hipMalloc(&dLat16, hLat16.size() * 2));
  CHECK_HIP(hipMalloc(&dIds, slots * 4));
  CHECK_HIP(hipMalloc(&dRw, slots * 4));
  CHECK_HIP(hipMalloc(&dFa, static_cast<std::size_t>(slots) * N * 4));
  CHECK_HIP(hipMalloc(&dFb, static_cast<std::size_t>(slots) * N * 4));
  CHECK_HIP(hipMalloc(&dOutDec, static_cast<std::size_t>(slots) * K * 4));
  CHECK_HIP(hipMalloc(&dOutPre, static_cast<std::size_t>(slots) * K * 4));
  CHECK_HIP(hipMalloc(&dRows, slots * 4));
  CHECK_HIP(hipMalloc(&dBounds, (E + 1) * 4));
  CHECK_HIP(hipMalloc(&dTiles, max_tiles * 4));
  // Pre-poison outputs with sentinel non-zero values to catch stale skipped slots!
  std::vector<float> hPoison(static_cast<std::size_t>(slots) * K, 12345.0F);
  CHECK_HIP(hipMemcpy(dOutDec, hPoison.data(), hPoison.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dOutPre, hPoison.data(), hPoison.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dLat, hLat.data(), hLat.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dLat16, hLat16.data(), hLat16.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dIds, hIds.data(), slots * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dRw, hRw.data(), slots * 4, hipMemcpyHostToDevice));

  CHECK(md41_v41_routed_plan_device(dIds, slots, E, dRows, dBounds, dTiles,
                                    128) == 0,
        "routed plan failed");
  CHECK(rocm::HaloTqMoePrefill(wg, wu, wd, dLat16, dRows, dBounds, dTiles, max_tiles,
                               dRw, 7.0F, M_pre, used, dFa, dFb, dOutPre, sc, st),
        "HaloTqMoePrefill failed");
  for (std::uint32_t t = 0; t < M_pre; ++t) {
    CHECK(rocm::HaloTqMoeDecode(wg, wu, wd, dLat + static_cast<std::size_t>(t) * K,
                                dIds + static_cast<std::size_t>(t) * used,
                                dRw + static_cast<std::size_t>(t) * used, 7.0F, 1, used,
                                dFa, dFb,
                                dOutDec + static_cast<std::size_t>(t) * used * K, sc, st),
          "HaloTqMoeDecode failed");
  }
  CHECK_HIP(hipStreamSynchronize(st));

  std::vector<float> yDec(static_cast<std::size_t>(slots) * K);
  std::vector<float> yPre(static_cast<std::size_t>(slots) * K);
  CHECK_HIP(hipMemcpy(yDec.data(), dOutDec, yDec.size() * 4, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(yPre.data(), dOutPre, yPre.size() * 4, hipMemcpyDeviceToHost));

  double max_row_rel = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
  std::size_t worst_i = 0;
  for (std::uint32_t s = 0; s < slots; ++s) {
    double row_sq = 0.0;
    for (std::uint32_t c = 0; c < K; ++c) {
      const float vd_v = yDec[static_cast<std::size_t>(s) * K + c];
      const float vp_v = yPre[static_cast<std::size_t>(s) * K + c];
      CHECK(std::isfinite(vd_v) && std::isfinite(vp_v),
            "Non-finite value in MoE Decode or Prefill output");
      row_sq += static_cast<double>(vd_v) * static_cast<double>(vd_v);
    }
    const double row_rms = std::sqrt(row_sq / K);
    const double denom = std::max(1e-3, row_rms);
    for (std::uint32_t c = 0; c < K; ++c) {
      const std::size_t i = static_cast<std::size_t>(s) * K + c;
      const double d = static_cast<double>(std::fabs(yDec[i] - yPre[i]));
      sum_sq_err += d * d;
      sum_sq_ref += static_cast<double>(yDec[i]) * static_cast<double>(yDec[i]);
      const double r = d / denom;
      if (r > max_row_rel) {
        max_row_rel = r;
        worst_i = i;
      }
    }
  }
  const double rms_rel = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
  if (max_row_rel >= 1e-2 || rms_rel >= 1e-3) {
    std::fprintf(stderr,
                 "  [FAIL %s] max_row_rel=%.6g rms_rel=%.6g at slot=%zu col=%zu (id=%d) dec=%.6g pre=%.6g\n",
                 label, max_row_rel, rms_rel, worst_i / K, worst_i % K,
                 hIds[worst_i / K], yDec[worst_i], yPre[worst_i]);
  }
  CHECK(max_row_rel < 1e-2 && rms_rel < 1e-3, "MoE Decode vs Prefill diverged!");

  if (inject_invalid_ids) {
    for (std::uint32_t bad_s : {1U, 3U}) {
      for (std::uint32_t c = 0; c < K; ++c) {
        CHECK(yDec[static_cast<std::size_t>(bad_s) * K + c] == 0.0F,
              "Invalid expert slot in MoE Decode not zeroed");
        CHECK(yPre[static_cast<std::size_t>(bad_s) * K + c] == 0.0F,
              "Invalid expert slot in MoE Prefill retained stale data");
      }
    }
  }

  // Independent CPU MoE oracle verification on first 2 tokens!
  double max_cpu_rel = 0.0;
  if (check_cpu_ref) {
    const std::uint32_t check_toks = std::min<std::uint32_t>(2, M_pre);
    std::vector<float> ref_row(K);
    for (std::uint32_t t = 0; t < check_toks; ++t) {
      for (std::uint32_t u = 0; u < used; ++u) {
        const std::uint32_t s = t * used + u;
        HostMoeSlotRef(hLat.data() + static_cast<std::size_t>(t) * K, hIds[s],
                       hRw[s], 7.0F, N, K, E, hQg, hSg, hQu, hSu, hQd, hSd,
                       ref_row.data());
        double row_sq = 0.0;
        for (std::uint32_t c = 0; c < K; ++c) {
          row_sq += static_cast<double>(ref_row[c]) * static_cast<double>(ref_row[c]);
        }
        const double denom = std::max(1e-3, std::sqrt(row_sq / K));
        for (std::uint32_t c = 0; c < K; ++c) {
          const float got = yDec[static_cast<std::size_t>(s) * K + c];
          const float ref = ref_row[c];
          CHECK(std::isfinite(got) && std::isfinite(ref), "Non-finite CPU MoE ref");
          const double rel = std::fabs(got - ref) / denom;
          max_cpu_rel = std::max(max_cpu_rel, rel);
        }
      }
    }
    CHECK(max_cpu_rel < 1e-2, "MoE GPU output diverged from independent CPU oracle!");
  }

  // Verify batch n=2, 4, 8 grouped verify vs n=1 decode (including pre-poisoned
  // invalid slots!).
  for (const std::uint32_t vn : {2U, 4U, 8U}) {
    if (M_pre < vn)
      continue;
    const std::size_t v_elems = static_cast<std::size_t>(vn * used) * K;
    CHECK_HIP(
        hipMemcpy(dOutPre, hPoison.data(), v_elems * 4, hipMemcpyHostToDevice));
    CHECK(rocm::HaloTqMoeDecode(wg, wu, wd, dLat, dIds, dRw, 7.0F, vn, used,
                                dFa, dFb, dOutPre, sc, st),
          "HaloTqMoeDecode(verify) failed");
    CHECK_HIP(hipStreamSynchronize(st));
    CHECK_HIP(
        hipMemcpy(yPre.data(), dOutPre, v_elems * 4, hipMemcpyDeviceToHost));
    // Exact, as for the dense kernels: a verify pass must not move the logits.
    std::size_t moe_bad = 0;
    for (std::size_t i = 0; i < v_elems; ++i) {
      CHECK(std::isfinite(yPre[i]), "Non-finite value in MoE verify");
      moe_bad += yDec[i] != yPre[i];
    }
    if (moe_bad != 0) {
      std::fprintf(stderr,
                   "  [FAIL %s] n=%u verify differs from n=1 in %zu outputs\n",
                   label, vn, moe_bad);
      std::exit(1);
    }
    if (inject_invalid_ids) {
      for (std::uint32_t bad_s : {1U, 3U}) {
        for (std::uint32_t c = 0; c < K; ++c) {
          CHECK(yPre[static_cast<std::size_t>(bad_s) * K + c] == 0.0F,
                "Invalid expert slot in MoE Verify not zeroed");
        }
      }
    }
  }

  std::printf("  MoE [%s] (M=%u, E=%u, %ux%u, top-%u): max_row_rel=%.3e rms_rel=%.3e cpu_rel=%.3e OK\n",
              label, M_pre, E, N, K, used, max_row_rel, rms_rel, max_cpu_rel);

  CHECK_HIP(hipFree(dCg));
  CHECK_HIP(hipFree(dCu));
  CHECK_HIP(hipFree(dCd));
  CHECK_HIP(hipFree(dSg));
  CHECK_HIP(hipFree(dSu));
  CHECK_HIP(hipFree(dSd));
  CHECK_HIP(hipFree(dLat));
  CHECK_HIP(hipFree(dLat16));
  CHECK_HIP(hipFree(dIds));
  CHECK_HIP(hipFree(dRw));
  CHECK_HIP(hipFree(dFa));
  CHECK_HIP(hipFree(dFb));
  CHECK_HIP(hipFree(dOutDec));
  CHECK_HIP(hipFree(dOutPre));
  CHECK_HIP(hipFree(dRows));
  CHECK_HIP(hipFree(dBounds));
  CHECK_HIP(hipFree(dTiles));
}

void TestDenseRow16vs17Guard(rocm::HaloTqScratch& sc, hipStream_t st) {
  constexpr std::uint32_t N = 256, K = 256;
  const std::size_t words = halotq::ExpertCodeWords(1, 5, N, K);
  std::vector<std::uint32_t> hC(words, 0x12345678U);
  std::vector<float> hS(N, 0.01F);
  std::uint32_t* dC = nullptr;
  float *dS = nullptr, *dX = nullptr, *dY = nullptr, *dAux = nullptr;
  CHECK_HIP(hipMalloc(&dC, words * 4));
  CHECK_HIP(hipMalloc(&dS, N * 4));
  CHECK_HIP(hipMalloc(&dX, 17U * K * 4));
  CHECK_HIP(hipMalloc(&dY, 17U * N * 4));
  CHECK_HIP(hipMalloc(&dAux, 17U * N * 4));
  CHECK_HIP(hipMemcpy(dC, hC.data(), words * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dS, hS.data(), N * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemset(dX, 0, 17U * K * 4));
  CHECK_HIP(hipMemset(dAux, 0, 17U * N * 4));

  rocm::HaloTqWeights w{dC, dS, K, N, 1, 1, 5};
  // rows=16 with gate_y or add MUST succeed (uses VerifyWmma16).
  CHECK(rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, 16, false, sc, st, dAux, nullptr),
        "Dense rows=16 with gate_y should succeed");
  CHECK(rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, 16, false, sc, st, nullptr, dAux),
        "Dense rows=16 with add should succeed");
  // rows=17 with gate_y or add MUST fail explicitly rather than silently drop!
  CHECK(!rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, 17, true, sc, st, dAux, nullptr),
        "Dense rows=17 with gate_y MUST be rejected");
  CHECK(!rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, 17, true, sc, st, nullptr, dAux),
        "Dense rows=17 with add MUST be rejected");
  CHECK(rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, 17, true, sc, st, nullptr, nullptr),
        "Dense rows=17 without gate_y/add should succeed");
  CHECK_HIP(hipStreamSynchronize(st));

  CHECK_HIP(hipFree(dC));
  CHECK_HIP(hipFree(dS));
  CHECK_HIP(hipFree(dX));
  CHECK_HIP(hipFree(dY));
  CHECK_HIP(hipFree(dAux));
  std::printf("  Dense rows=16 vs rows=17 gate_y/add guard OK\n");
}

void TestDense256x128SplitDecode(rocm::HaloTqScratch& sc, hipStream_t st) {
  std::mt19937 rng(777);
  // Test both SwizM=true (N=3072 <= 4096, M=768 -> 24*3=72>=64) and SwizM=false
  // (N=8192 > 4096, M=256 and M=300 -> 64*1/2>=64) covering FullM and partial
  // M.
  struct Case {
    std::uint32_t N, K, M;
  };
  for (const Case tc :
       {Case{8192, 256, 256}, Case{8192, 256, 300}, Case{3072, 256, 768}}) {
    const std::size_t words = halotq::ExpertCodeWords(1, 5, tc.N, tc.K);
    std::vector<std::uint32_t> hCodes(words);
    for (auto& u : hCodes)
      u = rng();
    std::vector<float> hScales(tc.N);
    std::uniform_real_distribution<float> ud(0.001F, 0.02F);
    for (auto& f : hScales)
      f = ud(rng);
    std::vector<std::int8_t> hWq(static_cast<std::size_t>(tc.N) * tc.K);
    halotq::HostDecodeRunGroupInt8(hCodes.data(), tc.N, tc.K, 1, 5, hWq.data());

    std::uint32_t* dCodes = nullptr;
    float *dScales = nullptr, *dX = nullptr, *dY = nullptr;
    CHECK_HIP(hipMalloc(&dCodes, words * 4));
    CHECK_HIP(hipMalloc(&dScales, tc.N * 4));
    CHECK_HIP(
        hipMemcpy(dCodes, hCodes.data(), words * 4, hipMemcpyHostToDevice));
    CHECK_HIP(
        hipMemcpy(dScales, hScales.data(), tc.N * 4, hipMemcpyHostToDevice));
    rocm::HaloTqWeights w{dCodes, dScales, tc.K, tc.N, 1, 1, 5};

    std::vector<float> hX(static_cast<std::size_t>(tc.M) * tc.K);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    for (auto& f : hX)
      f = nd(rng);
    CHECK_HIP(hipMalloc(&dX, hX.size() * 4));
    CHECK_HIP(hipMalloc(&dY, static_cast<std::size_t>(tc.M) * tc.N * 4));
    CHECK_HIP(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    CHECK(rocm::HaloTqDense(w, dX, nullptr, dY, nullptr, tc.M, true, sc, st),
          "HaloTqDense 256x128 failed");
    CHECK_HIP(hipStreamSynchronize(st));
    std::vector<float> hY(static_cast<std::size_t>(tc.M) * tc.N);
    CHECK_HIP(hipMemcpy(hY.data(), dY, hY.size() * 4, hipMemcpyDeviceToHost));

    // Verify spot rows (first, middle, last) bit-exact against M=1 using the
    // exact same quantized activations in scratch.
    for (const std::uint32_t row : {0U, tc.M / 2U, tc.M - 1U}) {
      rocm::HaloTqScratch row_sc{
          sc.xq + static_cast<std::size_t>(row) * (tc.K / 4U), tc.K / 4U,
          sc.xs + static_cast<std::size_t>(row) * (tc.K / 128U), tc.K / 128U};
      CHECK(rocm::HaloTqDense(w, nullptr, nullptr, dY, nullptr, 1, false,
                              row_sc, st, nullptr, nullptr,
                              /*input_ready=*/true),
            "HaloTqDense M=1 ref failed");
      CHECK_HIP(hipStreamSynchronize(st));
      std::vector<float> hRef(tc.N);
      CHECK_HIP(hipMemcpy(hRef.data(), dY, tc.N * 4, hipMemcpyDeviceToHost));
      CHECK(std::memcmp(hY.data() + static_cast<std::size_t>(row) * tc.N,
                        hRef.data(), tc.N * 4) == 0,
            "256x128 split-decode mismatch vs M=1");
    }
    CHECK_HIP(hipFree(dCodes));
    CHECK_HIP(hipFree(dScales));
    CHECK_HIP(hipFree(dX));
    CHECK_HIP(hipFree(dY));
  }
  std::printf("  Dense 256x128 split-decode (FullM/partial, SwizM/SwizN) OK\n");
}

struct DeviceWeights {
  rocm::HaloTqWeights w;
  std::uint32_t* codes;
  float* scales;
};

// Random codes and scales for `experts` stacked [out][in] HaloTQ matrices.
DeviceWeights MakeRandomWeights(int v, int step_bits, std::uint32_t out,
                                std::uint32_t in, std::uint32_t experts,
                                std::uint32_t seed) {
  std::mt19937 rng(seed);
  const std::size_t ew = halotq::ExpertCodeWords(v, step_bits, out, in);
  std::vector<std::uint32_t> hc(static_cast<std::size_t>(experts) * ew);
  for (auto& u : hc)
    u = rng();
  std::vector<float> hs(static_cast<std::size_t>(experts) * out);
  std::uniform_real_distribution<float> ud(0.002F, 0.015F);
  for (auto& f : hs)
    f = ud(rng);
  DeviceWeights d{};
  CHECK_HIP(hipMalloc(&d.codes, hc.size() * 4));
  CHECK_HIP(hipMalloc(&d.scales, hs.size() * 4));
  CHECK_HIP(
      hipMemcpy(d.codes, hc.data(), hc.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(
      hipMemcpy(d.scales, hs.data(), hs.size() * 4, hipMemcpyHostToDevice));
  d.w = rocm::HaloTqWeights{d.codes, d.scales, in, out, experts, v, step_bits};
  return d;
}

void FreeWeights(DeviceWeights& d) {
  CHECK_HIP(hipFree(d.codes));
  CHECK_HIP(hipFree(d.scales));
}

void TestDenseSigmoidAndHalfSlotSum(const rocm::HaloTqScratch& sc,
                                    hipStream_t st) {
  // 1) HaloTqDenseSigmoidF16 vs HaloTqDense + CPU sigmoid + FP16 round
  const std::uint32_t N = 256, K = 256;
  auto dw = MakeRandomWeights(1, 5, N, K, 1, 90123);
  for (std::uint32_t M : {64U, 256U, 300U}) {
    std::mt19937 rng(777 + M);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<__half> hx(std::size_t{M} * K);
    for (auto& v : hx)
      v = __float2half(ud(rng));
    __half *dx = nullptr, *dy_sig = nullptr;
    float* dy_ref = nullptr;
    CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dy_sig, std::size_t{M} * N * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dy_ref, std::size_t{M} * N * sizeof(float)));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(__half),
                        hipMemcpyHostToDevice));
    if (!rocm::HaloTqDense(dw.w, nullptr, dx, dy_ref, nullptr, M, true, sc,
                           st) ||
        !rocm::HaloTqDenseSigmoidF16(dw.w, nullptr, dx, dy_sig, M, sc, st)) {
      std::fprintf(stderr, "FAIL TestDenseSigmoidF16 launch M=%u\n", M);
      std::exit(1);
    }
    CHECK_HIP(hipStreamSynchronize(st));
    std::vector<float> href(std::size_t{M} * N);
    std::vector<__half> hsig(std::size_t{M} * N);
    CHECK_HIP(
        hipMemcpy(href.data(), dy_ref, href.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(
        hipMemcpy(hsig.data(), dy_sig, hsig.size() * 2, hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (std::size_t i = 0; i < href.size(); ++i) {
      const float want = 1.0f / (1.0f + std::exp(-href[i]));
      max_err = std::max(max_err, std::fabs(__half2float(hsig[i]) - want));
    }
    if (max_err > 1e-3f) {
      std::fprintf(stderr, "FAIL TestDenseSigmoidF16 M=%u max_err=%g\n", M,
                   max_err);
      std::exit(1);
    }
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dy_sig));
    CHECK_HIP(hipFree(dy_ref));
  }
  FreeWeights(dw);

  // The gate's bits must not depend on the pass's size, i.e. on which tile
  // shape computed it: 64x128 (narrow matrix), 128x256 and 256x128 (partial
  // and full tiles) against the 512-row pass.
  for (const std::uint32_t out : {256U, 4096U, 16384U}) {
    const std::uint32_t in = 384, rows_max = 512;
    auto gw = MakeRandomWeights(1, 5, out, in, 1, 5150 + out);
    std::mt19937 rng(31 + out);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<__half> hx(std::size_t{rows_max} * in);
    for (auto& v : hx)
      v = __float2half(nd(rng));
    __half *dx = nullptr, *dy = nullptr;
    const std::size_t elems = std::size_t{rows_max} * out;
    CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dy, elems * sizeof(__half)));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(__half),
                        hipMemcpyHostToDevice));
    std::vector<__half> want(elems), got(elems);
    for (const std::uint32_t rows :
         {512U, 1U, 16U, 17U, 64U, 113U, 128U, 255U, 256U, 300U, 399U}) {
      CHECK_HIP(hipMemset(dy, 0xff, elems * sizeof(__half)));
      CHECK(rocm::HaloTqDenseSigmoidF16(gw.w, nullptr, dx, dy, rows, sc, st),
            "HaloTqDenseSigmoidF16 launch failed");
      CHECK_HIP(hipStreamSynchronize(st));
      auto& to = rows == rows_max ? want : got;
      CHECK_HIP(hipMemcpy(to.data(), dy, elems * sizeof(__half),
                          hipMemcpyDeviceToHost));
      CHECK(std::memcmp(to.data(), want.data(),
                        std::size_t{rows} * out * sizeof(__half)) == 0,
            "sigmoid gate depends on the pass size");
      for (std::size_t i = std::size_t{rows} * out; i < elems; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, &to[i], 2);
        CHECK(bits == 0xffffU, "sigmoid gate wrote past its rows");
      }
    }
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dy));
    FreeWeights(gw);
  }

  // Prompt passes of a narrow matrix (wo's shape, split-K when decoding) do not
  // depend on the pass's size either.
  {
    const std::uint32_t out = 256, in = 1024, rows_max = 64;
    auto ww = MakeRandomWeights(1, 5, out, in, 1, 6160);
    std::mt19937 rng(61);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> hx(std::size_t{rows_max} * in);
    for (auto& v : hx)
      v = nd(rng);
    const std::size_t elems = std::size_t{rows_max} * out;
    float *dx = nullptr, *dy = nullptr;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 4));
    CHECK_HIP(hipMalloc(&dy, elems * 4));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> want(elems), got(elems);
    for (const std::uint32_t rows : {64U, 1U, 8U, 16U, 17U}) {
      CHECK(
          rocm::HaloTqDense(ww.w, dx, nullptr, dy, nullptr, rows, true, sc, st),
          "HaloTqDense short prompt pass failed");
      CHECK_HIP(hipStreamSynchronize(st));
      auto& to = rows == rows_max ? want : got;
      CHECK_HIP(hipMemcpy(to.data(), dy, std::size_t{rows} * out * 4,
                          hipMemcpyDeviceToHost));
      CHECK(
          std::memcmp(to.data(), want.data(), std::size_t{rows} * out * 4) == 0,
          "dense prompt pass depends on its size");
    }
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dy));
    FreeWeights(ww);
  }

  // 2) HaloTqMoePrefill half-slot sum vs FP32 slot sum
  const std::uint32_t E = 8, F = 256, D = 256, topk = 4, M = 32;
  const std::uint32_t slots = M * topk;
  auto wg = MakeRandomWeights(2, 8, F, D, E, 1001);
  auto wu = MakeRandomWeights(2, 8, F, D, E, 2002);
  auto wd = MakeRandomWeights(2, 8, D, F, E, 3003);
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
  std::vector<__half> hx(std::size_t{M} * D);
  for (auto& v : hx)
    v = __float2half(ud(rng));
  std::vector<std::int32_t> hids(slots);
  std::vector<float> hrw(slots);
  for (std::uint32_t t = 0; t < M; ++t) {
    for (std::uint32_t k = 0; k < topk; ++k) {
      hids[t * topk + k] =
          (t == 5 && k == 2) ? -1 : static_cast<std::int32_t>((t + k) % E);
      hrw[t * topk + k] = 0.25f;
    }
  }
  const std::uint32_t max_tiles =
      std::min<std::uint32_t>(slots, slots / 128U + E);
  std::vector<std::int32_t> hrows(slots), hbounds(E + 1), htiles(max_tiles, -1);
  (void)md41_v41_routed_plan(hids.data(), slots, E, hrows.data(),
                             hbounds.data(), htiles.data(), 128);
  __half *dx = nullptr, *dsum_f16 = nullptr;
  std::int32_t *drows = nullptr, *dbounds = nullptr, *dtiles = nullptr;
  float *drw = nullptr, *dffna = nullptr, *dffnb = nullptr, *dout_f32 = nullptr;
  CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
  CHECK_HIP(hipMalloc(&drows, slots * 4));
  CHECK_HIP(hipMalloc(&dbounds, (E + 1) * 4));
  CHECK_HIP(hipMalloc(&dtiles, max_tiles * 4));
  CHECK_HIP(hipMalloc(&drw, slots * 4));
  CHECK_HIP(hipMalloc(&dffna, std::size_t{slots} * F * 4));
  CHECK_HIP(hipMalloc(&dffnb, std::size_t{slots} * F * 4));
  CHECK_HIP(hipMalloc(&dout_f32, std::size_t{slots} * D * 4));
  CHECK_HIP(hipMalloc(&dsum_f16, std::size_t{M} * D * 2));
  CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(drows, hrows.data(), slots * 4, hipMemcpyHostToDevice));
  CHECK_HIP(
      hipMemcpy(dbounds, hbounds.data(), (E + 1) * 4, hipMemcpyHostToDevice));
  CHECK_HIP(
      hipMemcpy(dtiles, htiles.data(), max_tiles * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(drw, hrw.data(), slots * 4, hipMemcpyHostToDevice));
  if (!rocm::HaloTqMoePrefill(wg.w, wu.w, wd.w, dx, drows, dbounds, dtiles,
                              max_tiles, drw, 0.0f, M, topk, dffna, dffnb,
                              dout_f32, sc, st, nullptr) ||
      !rocm::HaloTqMoePrefill(wg.w, wu.w, wd.w, dx, drows, dbounds, dtiles,
                              max_tiles, drw, 0.0f, M, topk, dffna, dffnb,
                              dffna, sc, st, dsum_f16)) {
    std::fprintf(stderr, "FAIL TestHalfSlotSum launch\n");
    std::exit(1);
  }
  CHECK_HIP(hipStreamSynchronize(st));
  std::vector<float> hslots(std::size_t{slots} * D);
  std::vector<__half> hsum(std::size_t{M} * D);
  CHECK_HIP(hipMemcpy(hslots.data(), dout_f32, hslots.size() * 4,
                      hipMemcpyDeviceToHost));
  CHECK_HIP(
      hipMemcpy(hsum.data(), dsum_f16, hsum.size() * 2, hipMemcpyDeviceToHost));
  float max_rel = 0.0f;
  for (std::uint32_t t = 0; t < M; ++t) {
    float row_max = 1e-4f;
    for (std::uint32_t c = 0; c < D; ++c) {
      float ref = 0.0f;
      for (std::uint32_t s = 0; s < topk; ++s)
        ref += hslots[(t * topk + s) * D + c];
      row_max = std::max(row_max, std::fabs(ref));
    }
    for (std::uint32_t c = 0; c < D; ++c) {
      float ref = 0.0f;
      for (std::uint32_t s = 0; s < topk; ++s)
        ref += hslots[(t * topk + s) * D + c];
      max_rel = std::max(
          max_rel, std::fabs(__half2float(hsum[t * D + c]) - ref) / row_max);
    }
  }
  if (max_rel > 2e-3f) {
    std::fprintf(stderr, "FAIL TestHalfSlotSum max_rel=%g\n", max_rel);
    std::exit(1);
  }
  CHECK_HIP(hipFree(dx));
  CHECK_HIP(hipFree(drows));
  CHECK_HIP(hipFree(dbounds));
  CHECK_HIP(hipFree(dtiles));
  CHECK_HIP(hipFree(drw));
  CHECK_HIP(hipFree(dffna));
  CHECK_HIP(hipFree(dffnb));
  CHECK_HIP(hipFree(dout_f32));
  CHECK_HIP(hipFree(dsum_f16));
  FreeWeights(wg);
  FreeWeights(wu);
  FreeWeights(wd);
  std::printf("PASS TestDenseSigmoidAndHalfSlotSum (max_rel=%.2e)\n", max_rel);
}

/// The store's view of a batch: experts in any order in memory, found by an
/// address list, and the slots split between a launch over the experts in
/// memory and one over those just read. Must equal one launch over the packed
/// tensors bit for bit, for one token, drafts and prompts.
void TestSplitPass(rocm::HaloTqScratch& sc, hipStream_t st, const char* label,
                   int sbg, int sbd) {
  constexpr std::uint32_t kE = 24, kFf = 2304, kDim = 5120, kUsed = 6;
  constexpr std::uint32_t kPrompt = 200;
  constexpr float kLimit = 10.0F;
  std::mt19937 rng(4242 + sbg * 10 + sbd);
  DeviceWeights g = MakeRandomWeights(2, sbg, kFf, kDim, kE,
                                      static_cast<std::uint32_t>(rng()));
  DeviceWeights u = MakeRandomWeights(2, sbg, kFf, kDim, kE,
                                      static_cast<std::uint32_t>(rng()));
  DeviceWeights d = MakeRandomWeights(2, sbd, kDim, kFf, kE,
                                      static_cast<std::uint32_t>(rng()));
  // Scatter the experts' codes; the scales stay in expert order.
  auto scatter = [&](const DeviceWeights& w, std::uint32_t** moved,
                     const std::uint32_t*** table) {
    const std::size_t words = w.w.ExpertWords();
    constexpr std::size_t kGap = 1024;
    std::vector<std::uint32_t> place(kE);
    for (std::uint32_t e = 0; e < kE; ++e)
      place[e] = e;
    std::shuffle(place.begin(), place.end(), rng);
    CHECK_HIP(hipMalloc(moved, kE * (words + kGap) * 4));
    CHECK_HIP(hipMalloc(table, kE * sizeof(void*)));
    std::vector<const std::uint32_t*> host(kE);
    for (std::uint32_t e = 0; e < kE; ++e) {
      std::uint32_t* to = *moved + place[e] * (words + kGap);
      CHECK_HIP(hipMemcpy(to, w.codes + e * words, words * 4,
                          hipMemcpyDeviceToDevice));
      host[e] = to;
    }
    CHECK_HIP(hipMemcpy(*table, host.data(), kE * sizeof(void*),
                        hipMemcpyHostToDevice));
    rocm::HaloTqWeights out = w.w;
    out.codes = nullptr;  // a launch that ignores the list must fail
    out.table = *table;
    return out;
  };
  std::uint32_t* moved[3] = {};
  const std::uint32_t** table[3] = {};
  const auto tg = scatter(g, &moved[0], &table[0]);
  const auto tu = scatter(u, &moved[1], &table[1]);
  const auto td = scatter(d, &moved[2], &table[2]);

  constexpr std::uint32_t kSlots = kPrompt * kUsed;
  std::normal_distribution<float> nd(0.0F, 0.7F);
  std::uniform_real_distribution<float> weight(0.05F, 0.4F);
  std::vector<__half> x16(static_cast<std::size_t>(kPrompt) * kDim);
  std::vector<float> x(x16.size()), rw(kSlots);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x16[i] = __float2half_rn(nd(rng));
    x[i] = __half2float(x16[i]);
  }
  std::vector<std::int32_t> ids[3];  // all, in memory, just read
  for (auto& v : ids)
    v.resize(kSlots);
  for (std::uint32_t t = 0; t < kPrompt; ++t) {
    std::vector<std::int32_t> order(kE);
    for (std::uint32_t e = 0; e < kE; ++e)
      order[e] = static_cast<std::int32_t>(e);
    std::shuffle(order.begin(), order.end(), rng);
    for (std::uint32_t j = 0; j < kUsed; ++j) {
      const std::uint32_t s = t * kUsed + j;
      const std::int32_t e = order[j];
      rw[s] = weight(rng);
      ids[0][s] = e;
      ids[1][s] = e % 3 != 0 ? e : -1;
      ids[2][s] = e % 3 == 0 ? e : -1;
    }
  }
  float *dx = nullptr, *drw = nullptr, *fa = nullptr, *fb = nullptr;
  float *whole = nullptr, *split = nullptr;
  __half* dx16 = nullptr;
  std::int32_t *dids[3] = {}, *rows = nullptr, *bounds = nullptr,
               *tiles = nullptr;
  const std::uint32_t max_tiles = std::min(kSlots, kSlots / 128U + kE);
  const std::size_t out = static_cast<std::size_t>(kSlots) * kDim;
  CHECK_HIP(hipMalloc(&dx, x.size() * 4));
  CHECK_HIP(hipMalloc(&dx16, x16.size() * 2));
  CHECK_HIP(hipMalloc(&drw, kSlots * 4));
  CHECK_HIP(hipMalloc(&fa, static_cast<std::size_t>(kSlots) * kFf * 4));
  CHECK_HIP(hipMalloc(&fb, static_cast<std::size_t>(kSlots) * kFf * 4));
  CHECK_HIP(hipMalloc(&whole, out * 4));
  CHECK_HIP(hipMalloc(&split, out * 4));
  CHECK_HIP(hipMalloc(&rows, kSlots * 4));
  CHECK_HIP(hipMalloc(&bounds, (kE + 1) * 4));
  CHECK_HIP(hipMalloc(&tiles, max_tiles * 4));
  CHECK_HIP(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx16, x16.data(), x16.size() * 2, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(drw, rw.data(), kSlots * 4, hipMemcpyHostToDevice));
  for (int i = 0; i < 3; ++i) {
    CHECK_HIP(hipMalloc(&dids[i], kSlots * 4));
    CHECK_HIP(
        hipMemcpy(dids[i], ids[i].data(), kSlots * 4, hipMemcpyHostToDevice));
  }
  std::vector<float> a(out), b(out);
  auto same = [&](std::uint32_t n, const char* what) {
    const std::size_t values = static_cast<std::size_t>(n) * kUsed * kDim;
    CHECK_HIP(hipStreamSynchronize(st));
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(a.data(), whole, values * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(b.data(), split, values * 4, hipMemcpyDeviceToHost));
    std::size_t bad = 0, zero = 0;
    for (std::size_t i = 0; i < values; ++i) {
      bad += std::memcmp(&a[i], &b[i], 4) != 0 || !std::isfinite(a[i]);
      zero += a[i] == 0.0F;
    }
    if (bad != 0 || zero > values / 100) {
      std::fprintf(stderr, "  [FAIL %s] %s n=%u: %zu differ, %zu zero of %zu\n",
                   label, what, n, bad, zero, values);
      std::exit(1);
    }
  };
  for (const std::uint32_t n : {1U, 2U, 3U, 4U, 6U, 8U, 16U}) {
    CHECK_HIP(hipMemsetAsync(split, 0x4B, out * 4, st));
    CHECK(rocm::HaloTqMoeDecode(g.w, u.w, d.w, dx, dids[0], drw, kLimit, n,
                                kUsed, fa, fb, whole, sc, st),
          "whole decode launch failed");
    CHECK(rocm::HaloTqMoeDecode(tg, tu, td, dx, dids[1], drw, kLimit, n, kUsed,
                                fa, fb, split, sc, st),
          "first decode launch failed");
    CHECK(rocm::HaloTqMoeDecode(tg, tu, td, dx, dids[2], drw, kLimit, n, kUsed,
                                fa, fb, split, sc, st,
                                {.input_ready = true, .keep_skipped = true}),
          "second decode launch failed");
    same(n, "decode");
  }
  auto plan = [&](const std::int32_t* p) {
    CHECK_HIP(hipStreamSynchronize(st));
    CHECK(md41_v41_routed_plan_device(p, kSlots, kE, rows, bounds, tiles,
                                      128) == 0,
          "routed plan failed");
    CHECK_HIP(hipDeviceSynchronize());
  };
  CHECK_HIP(hipMemsetAsync(split, 0x4B, out * 4, st));
  plan(dids[0]);
  CHECK(rocm::HaloTqMoePrefill(g.w, u.w, d.w, dx16, rows, bounds, tiles,
                               max_tiles, drw, kLimit, kPrompt, kUsed, fa, fb,
                               whole, sc, st),
        "whole prompt launch failed");
  plan(dids[1]);
  CHECK(rocm::HaloTqMoePrefill(tg, tu, td, dx16, rows, bounds, tiles, max_tiles,
                               drw, kLimit, kPrompt, kUsed, fa, fb, split, sc,
                               st),
        "first prompt launch failed");
  plan(dids[2]);
  CHECK(rocm::HaloTqMoePrefill(tg, tu, td, dx16, rows, bounds, tiles, max_tiles,
                               drw, kLimit, kPrompt, kUsed, fa, fb, split, sc,
                               st, nullptr,
                               {.input_ready = true, .keep_skipped = true}),
        "second prompt launch failed");
  same(kPrompt, "prompt");
  std::printf("  split batch over scattered experts [%s]: exact OK\n", label);

  for (void* p : {static_cast<void*>(dx), static_cast<void*>(dx16),
                  static_cast<void*>(drw), static_cast<void*>(fa),
                  static_cast<void*>(fb), static_cast<void*>(whole),
                  static_cast<void*>(split), static_cast<void*>(rows),
                  static_cast<void*>(bounds), static_cast<void*>(tiles)})
    CHECK_HIP(hipFree(p));
  for (int i = 0; i < 3; ++i) {
    CHECK_HIP(hipFree(dids[i]));
    CHECK_HIP(hipFree(moved[i]));
    CHECK_HIP(hipFree(table[i]));
  }
  FreeWeights(g);
  FreeWeights(u);
  FreeWeights(d);
}

// A grouped linear equals its groups run one by one, and a row of a small batch
// the same row alone, bit for bit.
void TestGrouped(hipStream_t st) {
  constexpr std::uint32_t kGroups = 8, kIn = 4096, kOut = 1024, kRows = 300;
  std::mt19937 rng(77);
  std::normal_distribution<float> nd;
  const std::size_t words = gufo::models::deepseek41_multidrive::halotq::ExpertCodeWords(1, 5, kOut, kIn);
  std::vector<std::uint32_t> codes(words * kGroups);
  for (auto& c : codes) c = rng();
  std::vector<float> scales(kGroups * kOut), x(std::size_t{kRows} * kGroups * kIn);
  for (auto& v : scales) v = 0.001F * (1.0F + std::fabs(nd(rng)));
  for (auto& v : x) v = nd(rng);
  std::vector<std::int32_t> ids(16 * kGroups);
  for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(i % kGroups);
  const std::size_t out = std::size_t{kRows} * kGroups * kOut;
  std::uint32_t* dc = nullptr;
  float *ds = nullptr, *dx = nullptr, *dy = nullptr;
  std::int32_t* di = nullptr;
  CHECK_HIP(hipMalloc(&dc, codes.size() * 4));
  CHECK_HIP(hipMalloc(&ds, scales.size() * 4));
  CHECK_HIP(hipMalloc(&dx, x.size() * 4));
  CHECK_HIP(hipMalloc(&dy, out * 4));
  CHECK_HIP(hipMalloc(&di, ids.size() * 4));
  CHECK_HIP(hipMemcpy(dc, codes.data(), codes.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(ds, scales.data(), scales.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(di, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
  rocm::HaloTqScratch big{};
  big.xq_words = std::size_t{kRows} * kGroups * kIn / 4 + 16384;
  big.xs_floats = std::size_t{kRows} * kGroups * kIn / 128;
  CHECK_HIP(hipMalloc(&big.xq, big.xq_words * 4));
  CHECK_HIP(hipMalloc(&big.xs, big.xs_floats * 4));
  const rocm::HaloTqWeights w{dc, ds, kIn, kOut, kGroups, 1, 5};
  auto run = [&](std::uint32_t first, std::uint32_t n, bool batched) {
    std::vector<float> y(std::size_t{n} * kGroups * kOut);
    CHECK_HIP(hipMemsetAsync(dy, 0x4B, y.size() * 4, st));
    CHECK(rocm::HaloTqGrouped(w, dx + std::size_t{first} * kGroups * kIn, dy, n,
                              batched, di, big, st),
          "grouped launch failed");
    CHECK_HIP(hipStreamSynchronize(st));
    CHECK_HIP(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    return y;
  };
  const std::size_t row = std::size_t{kGroups} * kOut;
  const std::vector<float> prompt = run(0, kRows, true);
  for (const std::uint32_t n : {2U, 3U, 4U, 8U, 16U}) {
    const std::vector<float> y = run(0, n, false);
    for (std::uint32_t r = 0; r < n; ++r)
      CHECK(std::memcmp(run(r, 1, false).data(), y.data() + r * row, row * 4) == 0,
            "a grouped row depends on its batch");
  }
  // Against the CPU decoder, both for one row and inside the prompt batch.
  std::vector<std::int8_t> q(std::size_t{kOut} * kIn);
  double worst = 0;
  for (std::uint32_t g = 0; g < kGroups; ++g) {
    gufo::models::deepseek41_multidrive::halotq::HostDecodeRunGroupInt8(codes.data() + g * words, kOut, kIn, 1, 5, q.data());
    for (const std::uint32_t r : {0U, 129U, kRows - 1U}) {
      std::vector<float> xr(x.begin() + (std::size_t{r} * kGroups + g) * kIn,
                            x.begin() + (std::size_t{r} * kGroups + g + 1) * kIn);
      for (std::uint32_t j = 0; j < kIn; j += 128) gufo::models::deepseek41_multidrive::halotq::HostWht128InPlace(&xr[j]);
      const std::vector<float> one = run(r, 1, false);
      double e1 = 0, e2 = 0, ref = 0;
      for (std::uint32_t o = 0; o < kOut; ++o) {
        double v = 0;
        for (std::uint32_t j = 0; j < kIn; ++j)
          v += static_cast<double>(q[std::size_t{o} * kIn + j]) * xr[j];
        v *= scales[g * kOut + o];
        const double a = one[g * kOut + o] - v,
                     b = prompt[r * row + g * kOut + o] - v;
        e1 += a * a, e2 += b * b, ref += v * v;
      }
      worst = std::max({worst, std::sqrt(e1 / ref), std::sqrt(e2 / ref)});
    }
  }
  std::printf("  grouped 8 x 1024 x 4096 [1D_5]: rows exact, CPU rel %.5f\n", worst);
  CHECK(worst < 0.02, "grouped output differs from the CPU decoder");
  for (void* p : {static_cast<void*>(dc), static_cast<void*>(ds), static_cast<void*>(dx),
                  static_cast<void*>(dy), static_cast<void*>(di), static_cast<void*>(big.xq),
                  static_cast<void*>(big.xs)})
    CHECK_HIP(hipFree(p));
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::fprintf(stderr, "no HIP device\n");
    return 77;
  }
  hipStream_t st = nullptr;
  CHECK_HIP(hipStreamCreate(&st));
  rocm::HaloTqScratch sc{};
  sc.xq_words = 1U << 21;
  sc.xs_floats = 1U << 17;
  CHECK_HIP(hipMalloc(&sc.xq, sc.xq_words * 4));
  CHECK_HIP(hipMalloc(&sc.xs, sc.xs_floats * 4));

  TestDenseMode(2, 5, sc, st);
  TestDenseMode(2, 6, sc, st);
  TestDenseMode(2, 7, sc, st);
  TestDenseMode(2, 8, sc, st);
  TestDenseMode(1, 3, sc, st);
  TestDenseMode(1, 4, sc, st);
  TestDenseMode(1, 5, sc, st);
  TestDenseMode(1, 5, sc, st, 256, 1024);   // Split-K GEMV/Verify + 128x64 Prefill (wo shape)
  TestDenseMode(1, 5, sc, st, 8192, 256);   // Standard GEMV/Verify + 128x256 Prefill (qb shape)
  TestGrouped(st);
  TestDenseRow16vs17Guard(sc, st);
  TestDense256x128SplitDecode(sc, st);
  TestDenseSigmoidAndHalfSlotSum(sc, st);

  // 1) Small MoE with independent CPU reference + invalid expert IDs (-1, E)
  TestMoeCase(sc, st, "small-B2_7/7/8+invalid", 8, 256, 256, 4, 48, 2, 7, 2, 7, 2, 8,
              /*skewed=*/false, /*invalid=*/true, /*cpu_ref=*/true);
  // 2) Distinct gate (B2_7) vs up (B2_8) exercises unfused fallback in decode & prefill
  TestMoeCase(sc, st, "distinct-B2_7/8/8", 8, 256, 256, 4, 32, 2, 7, 2, 8, 2, 8,
              /*skewed=*/false, /*invalid=*/false, /*cpu_ref=*/true);
  // 3) Skewed routing (127, 128, 129 slots hitting experts 0, 1, 2)
  TestMoeCase(sc, st, "skewed-127-128-129", 8, 256, 256, 4, 100, 2, 8, 2, 8, 2, 8,
              /*skewed=*/true, /*invalid=*/false, /*cpu_ref=*/false);
  // 4) Production Hy4.1 shape (1536x1536, top-16, B2_8/B2_8/B2_8) with CPU oracle!
  TestMoeCase(sc, st, "prod-1536-top16-B2_8", 32, 1536, 1536, 16, 16, 2, 8, 2, 8, 2, 8,
              /*skewed=*/false, /*invalid=*/false, /*cpu_ref=*/true);

  // 5) DeepSeek V4.1's experts (gate/up 2304x5120, down 5120x2304, top-6) at
  // the sizes of its recipe, against the CPU reference.
  TestMoeCase(sc, st, "ds41-B2_5/5/8", 16, 2304, 5120, 6, 48, 2, 5, 2, 5, 2, 8,
              /*skewed=*/false, /*invalid=*/true, /*cpu_ref=*/true);
  TestMoeCase(sc, st, "ds41-B2_6/6/6", 16, 2304, 5120, 6, 48, 2, 6, 2, 6, 2, 6,
              /*skewed=*/false, /*invalid=*/true, /*cpu_ref=*/true);
  TestSplitPass(sc, st, "B2_5/5/8", 5, 8);
  TestSplitPass(sc, st, "B2_6/6/6", 6, 6);
  TestSplitPass(sc, st, "B2_8/8/8", 8, 8);

  CHECK_HIP(hipFree(sc.xq));
  CHECK_HIP(hipFree(sc.xs));
  CHECK_HIP(hipStreamDestroy(st));
  std::printf("ALL HaloTQ ops tests PASSED!\n");
  return 0;
}
