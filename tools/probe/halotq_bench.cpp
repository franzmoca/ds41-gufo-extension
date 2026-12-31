// Speed of a layer's six routed experts in HaloTQ against the GGUF types of
// UD-Q4_K_XL (MXFP4) and UD-IQ2_XXS: gate, up, SwiGLU and down for one token
// and for the batches the drafter makes. Experts are found by an address list,
// as when streaming, and rotate through all 384, so weights come from DRAM.
// Random weights: the times don't depend on the values.
//   halotq_bench [repeats] [prompt]
// With `prompt`, prompts of 512 and 4096 tokens through the tiled kernels.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ds41_v41.h"
#include "halotq/rocm/halotq.hpp"

namespace {

namespace halotq = gufo::models::deepseek41_multidrive::halotq;
namespace rocm = halotq::rocm;

constexpr std::uint32_t kFf = 2304, kDim = 5120, kExperts = 384, kUsed = 6;
constexpr int kRounds = 64;
constexpr float kLimit = 10.0F;

struct Format {
  const char* name;
  int gate_up, down;  // HaloTQ B2 step bits, or a ggml type with a block size
  int gate_up_block = 0, down_block = 0;
};

constexpr Format kFormats[] = {
    {"HaloTQ 2.5/2.5/4.0", 5, 8}, {"HaloTQ 3.0/3.0/3.0", 6, 6},
    {"HaloTQ 3.5/3.5/3.5", 7, 7}, {"HaloTQ 4.0/4.0/4.0", 8, 8},
    {"IQ2_XXS", 16, 16, 66, 66},  {"MXFP4", 39, 39, 136, 136},
};

void Check(bool ok, const char* what) {
  if (ok && hipGetLastError() == hipSuccess)
    return;
  std::fprintf(stderr, "halotq_bench: %s failed\n", what);
  std::exit(1);
}

template<typename T>
T* Alloc(std::size_t count) {
  void* p = nullptr;
  Check(hipMalloc(&p, count * sizeof(T)) == hipSuccess, "hipMalloc");
  return static_cast<T*>(p);
}

/// 384 experts of random bytes and their address list.
struct Matrix {
  std::uint8_t* data;
  const void** table;
  std::size_t expert_bytes;

  Matrix(std::size_t bytes, const std::vector<std::uint8_t>& noise)
      : data(Alloc<std::uint8_t>(bytes * kExperts)),
        table(Alloc<const void*>(kExperts)),
        expert_bytes(bytes) {
    std::vector<const void*> host(kExperts);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      host[e] = data + e * bytes;
      Check(hipMemcpy(data + e * bytes, noise.data() + e * 64, bytes,
                      hipMemcpyHostToDevice) == hipSuccess,
            "copy");
    }
    Check(hipMemcpy(table, host.data(), kExperts * sizeof(void*),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy");
  }
  ~Matrix() {
    (void)hipFree(data);
    (void)hipFree(table);
  }
};

std::size_t ExpertBytes(const Format& f, bool down) {
  const int block = down ? f.down_block : f.gate_up_block;
  if (block != 0)
    return std::size_t{kFf} * kDim / 256 * block;
  return down ? halotq::ExpertCodeWords(2, f.down, kDim, kFf) * 4
              : halotq::ExpertCodeWords(2, f.gate_up, kFf, kDim) * 4;
}

rocm::HaloTqWeights Weights(const Matrix& m, const float* scales, int bits,
                            std::uint32_t out, std::uint32_t in) {
  rocm::HaloTqWeights w{nullptr, scales, in, out, kExperts, 2, bits};
  w.table = reinterpret_cast<const std::uint32_t* const*>(m.table);
  return w;
}

/// Median time of `launches` calls of launch(i), in us per call.
template<typename Launch>
double Time(int repeats, int launches, Launch&& launch) {
  std::vector<double> us;
  hipEvent_t a = nullptr, b = nullptr;
  (void)hipEventCreate(&a);
  (void)hipEventCreate(&b);
  for (int k = 0; k <= repeats; ++k) {
    (void)hipEventRecord(a, nullptr);
    for (int r = 0; r < launches; ++r)
      Check(launch(r), "launch");
    (void)hipEventRecord(b, nullptr);
    (void)hipEventSynchronize(b);
    float ms = 0;
    (void)hipEventElapsedTime(&ms, a, b);
    if (k > 0)  // the first repeat warms up
      us.push_back(ms * 1000.0 / launches);
  }
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

/// Prompts: planning included, as each layer plans its own.
void Prompt(int repeats, const std::vector<std::uint8_t>& noise,
            const float* scales) {
  constexpr std::uint32_t kLengths[] = {512, 4096};
  constexpr std::uint32_t kMax = 4096, kSlots = kMax * kUsed;
  std::mt19937 rng(5);
  std::normal_distribution<float> normal;
  std::vector<__half> hx(std::size_t{kMax} * kDim);
  for (auto& v : hx)
    v = __float2half_rn(normal(rng));
  std::vector<std::int32_t> hid(kSlots);
  std::vector<float> hw(kSlots, 0.2F);
  for (std::uint32_t t = 0; t < kMax; ++t)
    for (std::uint32_t j = 0; j < kUsed;) {
      const auto e = static_cast<std::int32_t>(rng() % kExperts);
      const auto* first = &hid[t * kUsed];
      if (std::find(first, first + j, e) == first + j)
        hid[t * kUsed + j++] = e;
    }
  auto* x = Alloc<__half>(hx.size());
  auto* ids = Alloc<std::int32_t>(kSlots);
  auto* route = Alloc<float>(kSlots);
  auto* mid = Alloc<float>(std::size_t{kSlots} * kFf);
  auto* mid_b = Alloc<float>(std::size_t{kSlots} * kFf);
  auto* y = Alloc<float>(std::size_t{kSlots} * kDim);
  auto* rows = Alloc<std::int32_t>(kSlots);
  auto* bounds = Alloc<std::int32_t>(kExperts + 1);
  auto* tiles = Alloc<std::int32_t>(kSlots / 64 + kExperts);
  Check(hipMemcpy(x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess &&
            hipMemcpy(ids, hid.data(), kSlots * 4, hipMemcpyHostToDevice) ==
                hipSuccess &&
            hipMemcpy(route, hw.data(), kSlots * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
        "copy");
  const std::size_t words = std::size_t{kMax} * kDim / 4;
  const rocm::HaloTqScratch scratch{Alloc<std::uint32_t>(words), words,
                                    Alloc<float>(words / 32), words / 32};
  std::printf("%-20s", "prompt, ms per layer");
  for (const auto n : kLengths)
    std::printf("  %5u tokens", n);
  std::printf("   (median of %d)\n", repeats);
  for (const Format& f : kFormats) {
    const bool halo = f.gate_up_block == 0;
    const std::size_t gu = ExpertBytes(f, false), dn = ExpertBytes(f, true);
    const Matrix gate(gu, noise), up(gu, noise), down(dn, noise);
    std::printf("%-20s", f.name);
    for (const std::uint32_t n : kLengths) {
      const std::uint32_t slots = n * kUsed;
      const std::uint32_t width =
          halo ? 128 : md41_v41_routed_tile_slots(slots, kExperts);
      const std::uint32_t n_tiles = std::min(slots, slots / width + kExperts);
      const double us = Time(repeats, 4, [&](int) {
        if (md41_v41_routed_plan_device(ids, slots, kExperts, rows, bounds,
                                        tiles, width) != 0)
          return false;
        if (halo)
          return rocm::HaloTqMoePrefill(
              Weights(gate, scales, f.gate_up, kFf, kDim),
              Weights(up, scales, f.gate_up, kFf, kDim),
              Weights(down, scales, f.down, kDim, kFf), x, rows, bounds, tiles,
              n_tiles, route, kLimit, n, kUsed, mid, mid_b, y, scratch,
              nullptr);
        auto* mid16 = reinterpret_cast<std::uint16_t*>(mid);
        return md41_v41_routed_f16(f.gate_up, gate.table, up.table, gu,
                                   reinterpret_cast<const std::uint16_t*>(x),
                                   kUsed, rows, bounds, tiles, n_tiles, width,
                                   route, kLimit, mid16, 1, kFf, kDim,
                                   gate.table, up.table) == 0 &&
               md41_v41_routed_f16(f.down, down.table, nullptr, dn, mid16, 1,
                                   rows, bounds, tiles, n_tiles, width, nullptr,
                                   0.0F, y, 0, kDim, kFf, down.table) == 0;
      });
      std::printf("  %12.2f", us / 1e3);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int repeats = argc > 1 ? std::atoi(argv[1]) : 5;
  const bool prompt = argc > 2 && std::strcmp(argv[2], "prompt") == 0;
  std::mt19937_64 rng(11);
  std::vector<std::uint8_t> noise((9u << 20) + kExperts * 64);
  for (std::size_t i = 0; i + 8 <= noise.size(); i += 8)
    *reinterpret_cast<std::uint64_t*>(&noise[i]) = rng();

  constexpr std::uint32_t kWidths[] = {1, 2, 3, 4, 6};
  constexpr std::uint32_t kMaxN = 6, kMaxSlots = kMaxN * kUsed;
  auto* x = Alloc<float>(kMaxN * kDim);
  auto* weights = Alloc<float>(kMaxSlots);
  auto* mid = Alloc<float>(kMaxSlots * kFf);
  auto* mid_b = Alloc<float>(kMaxSlots * kFf);
  auto* y = Alloc<float>(kMaxSlots * kDim);
  auto* scales = Alloc<float>(kExperts * kDim);
  std::vector<float> h(kExperts * kDim, 0.01F);
  Check(hipMemcpy(scales, h.data(), h.size() * 4, hipMemcpyHostToDevice) ==
            hipSuccess,
        "copy");
  if (prompt) {
    Prompt(repeats, noise, scales);
    return 0;
  }
  std::normal_distribution<float> normal;
  for (auto& v : h)
    v = normal(rng);
  Check(hipMemcpy(x, h.data(), kMaxN * kDim * 4, hipMemcpyHostToDevice) ==
            hipSuccess,
        "copy");
  Check(hipMemcpy(weights, h.data(), kMaxSlots * 4, hipMemcpyHostToDevice) ==
            hipSuccess,
        "copy");
  rocm::HaloTqScratch scratch{Alloc<std::uint32_t>(1u << 20), 1u << 20,
                              Alloc<float>(1u << 16), 1u << 16};
  // Top-6 routes per token; tokens of a batch share some experts, as drafts do.
  std::vector<std::int32_t> ids[std::size(kWidths)];
  std::int32_t *dev_ids[std::size(kWidths)], *plans[std::size(kWidths)] = {};
  double distinct[std::size(kWidths)] = {};
  for (std::size_t i = 0; i < std::size(kWidths); ++i) {
    const std::uint32_t slots = kWidths[i] * kUsed;
    std::int32_t next = 0;
    for (int r = 0; r < kRounds; ++r) {
      std::vector<std::int32_t> seen;
      for (std::uint32_t t = 0; t < kWidths[i]; ++t)
        for (std::uint32_t j = 0; j < kUsed; ++j) {
          // One in three of a later token's experts was used by the first.
          const bool repeat = t > 0 && j % 3 == 0;
          const std::int32_t e = repeat ? seen[j] : (next += 61) % kExperts;
          if (!repeat)
            seen.push_back(e);
          ids[i].push_back(e);
        }
      std::sort(seen.begin(), seen.end());
      distinct[i] += static_cast<double>(std::unique(seen.begin(), seen.end()) -
                                         seen.begin());
    }
    distinct[i] /= kRounds;
    dev_ids[i] = Alloc<std::int32_t>(ids[i].size());
    Check(hipMemcpy(dev_ids[i], ids[i].data(), ids[i].size() * 4,
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy");
    plans[i] = Alloc<std::int32_t>(DS41_V41_EXPERT_PLAN_INTS(slots));
  }

  std::printf("%-20s %6s", "", "MB");
  for (const auto n : kWidths)
    std::printf("   n=%u: us  GB/s", n);
  std::printf("   (median of %d)\n", repeats);
  for (const Format& f : kFormats) {
    const bool halo = f.gate_up_block == 0;
    const std::size_t gu = ExpertBytes(f, false), dn = ExpertBytes(f, true);
    const Matrix gate(gu, noise), up(gu, noise), down(dn, noise);
    std::printf("%-20s %6.2f", f.name, (2 * gu + dn) / 1e6);
    for (std::size_t i = 0; i < std::size(kWidths); ++i) {
      const std::uint32_t n = kWidths[i], slots = n * kUsed;
      auto launch = [&](int r) {
        const std::int32_t* id =
            dev_ids[i] + static_cast<std::size_t>(r) * slots;
        if (halo)
          return rocm::HaloTqMoeDecode(
              Weights(gate, scales, f.gate_up, kFf, kDim),
              Weights(up, scales, f.gate_up, kFf, kDim),
              Weights(down, scales, f.down, kDim, kFf), x, id, weights, kLimit,
              n, kUsed, mid, mid_b, y, scratch, nullptr);
        if (n == 1)
          return md41_v41_gemv_experts_swiglu(f.gate_up, gate.table, up.table,
                                              gu, id, slots, x, 0, 1, weights,
                                              kLimit, mid, kFf, kDim,
                                              gate.table, up.table) == 0 &&
                 md41_v41_gemv_experts(f.down, down.table, dn, id, slots, mid,
                                       kFf, 1, y, kDim, kFf, down.table) == 0;
        return md41_v41_expert_plan(id, slots, plans[i]) == 0 &&
               md41_v41_gemv_experts_grouped(f.gate_up, gate.table, up.table,
                                             weights, kLimit, gu, plans[i],
                                             slots, n, x, kDim, kUsed, mid, kFf,
                                             kDim, gate.table, up.table) == 0 &&
               md41_v41_gemv_experts_grouped(
                   f.down, down.table, nullptr, nullptr, 0.0F, dn, plans[i],
                   slots, n, mid, kFf, 1, y, kDim, kFf, down.table) == 0;
      };
      const double t = Time(repeats, kRounds, launch);
      std::printf("  %7.1f %6.1f", t, distinct[i] * (2 * gu + dn) / t / 1e3);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}
