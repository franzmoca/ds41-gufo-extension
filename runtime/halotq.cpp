/* HaloTQ expert layers beside a split GGUF. layer_NN.htq holds the codes and
 * row scales of a layer's gate, up and down experts, layer_NN.meta.json where
 * they are. The codes stream like a GGUF's experts; the row scales, 15 MB a
 * layer, stay on the device. */
#include <hip/hip_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/host.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "halotq/format.hpp"
#include "model_data_internal.h"
#include "tensor_types.h"

namespace {

namespace halotq = gufo::models::deepseek41_multidrive::halotq;
namespace json = gufo::json;

constexpr uint64_t kShardGap = 2ull << 20;  // as model_open leaves

[[noreturn]] void Reject(const std::string& file, const std::string& what) {
  throw std::runtime_error("HaloTQ file " + file + ": " + what);
}

uint64_t Number(const json::Value& object, const char* key,
                const std::string& file) {
  const json::Value* value = object.find(key);
  const double number = value && value->is_number() ? value->as_double() : -1.0;
  if (!(number >= 0.0 && number < 9007199254740992.0) ||
      std::floor(number) != number)
    Reject(file, std::string("no whole number '") + key + "'");
  return (uint64_t)number;
}

md41_tensor* Find(const md41_model* m, std::string_view name) {
  for (uint64_t i = 0; i < m->n_tensors; ++i)
    if (std::string_view(m->tensors[i].name.ptr, m->tensors[i].name.len) ==
        name)
      return &m->tensors[i];
  return nullptr;
}

/* Points the GGUF's tensor at its HaloTQ codes and returns where its row
 * scales are. `base` and `size`: the file's place in the combined layout. */
uint64_t Replace(const md41_model* m, const std::string& name,
                 const json::Value& entry, const std::string& file,
                 uint64_t base, uint64_t size) {
  md41_tensor* const t = Find(m, name);
  if (!t || t->ndim != 3)
    Reject(file, "the GGUF has no experts " + name);
  const uint64_t v = Number(entry, "v", file);
  const uint64_t bits = Number(entry, "step_bits", file);
  if (v != 2 || bits > 8 || !halotq::ValidMode((int)v, (int)bits))
    Reject(file, name + " has a size the expert kernels do not take");
  if (Number(entry, "in", file) != t->dim[0] ||
      Number(entry, "out", file) != t->dim[1] ||
      Number(entry, "experts", file) != t->dim[2])
    Reject(file, name + " has other dimensions than the GGUF's");
  const uint64_t codes = Number(entry, "codes_offset", file);
  const uint64_t scales = Number(entry, "scales_offset", file);
  const uint64_t codes_bytes =
      halotq::ExpertCodeWords((int)v, (int)bits, (uint32_t)t->dim[1],
                              (uint32_t)t->dim[0]) *
      sizeof(uint32_t) * t->dim[2];
  const uint64_t scales_bytes = t->dim[1] * t->dim[2] * sizeof(float);
  if (Number(entry, "codes_bytes", file) != codes_bytes ||
      Number(entry, "scales_bytes", file) != scales_bytes || codes > size ||
      codes_bytes > size - codes || scales > size ||
      scales_bytes > size - scales || scales % sizeof(float) != 0)
    Reject(file, name + " does not lie where its description says");
  t->type = md41_halotq_type((int)v, (int)bits);
  t->abs_offset = base + codes;
  t->rel_offset = codes;
  t->bytes = codes_bytes;
  return base + scales;
}

std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  if (!in)
    Reject(path.string(), "cannot be read");
  return text.str();
}

}  // namespace

void md41_model_add_halotq(md41_model* m, const std::string& dir) {
  std::string descriptions, recipe;
  for (uint32_t il = 0; il < DS41_N_LAYER; ++il) {
    char stem[16];
    snprintf(stem, sizeof(stem), "layer_%02u", il);
    const std::filesystem::path at = std::filesystem::path(dir) / stem;
    const std::string path = at.string() + ".htq";
    std::error_code ec;
    if (!std::filesystem::exists(path, ec))
      continue;
    const std::string text = ReadText(at.string() + ".meta.json");
    json::Value meta;
    try {
      meta = json::parse(text);
    } catch (const std::exception& e) {
      Reject(path, std::string("its description is not JSON: ") + e.what());
    }
    const json::Value* tensors = meta.find("tensors");
    if (!tensors || !tensors->is_object())
      Reject(path, "its description names no tensors");
    /* Layers of two recipes would run, but as a model nobody measured. */
    const std::string of = meta.member_str("recipe_sha256");
    if (m->halotq_layers != 0 && of != recipe)
      Reject(path, "it comes from another recipe than the layers before it");
    recipe = of;

    if (m->n_shards >= DS41_MAX_SHARDS)
      Reject(path, "too many model files");
    const uint32_t s = m->n_shards;
    std::string error;
    m->shard_fd[s] = gufo::platform::OpenReadFile(path, &error);
    /* Counted before the checks, so closing the model closes it too. */
    ++m->n_shards;
    if (!gufo::platform::FileValid(m->shard_fd[s]) ||
        !m->shard_map[s].Open(path, gufo::platform::MapHint::kNone, &error))
      Reject(path, "cannot be opened: " + error);
    m->shard_data[s] = static_cast<const uint8_t*>(m->shard_map[s].data);
    m->shard_offset[s] = m->size;
    m->shard_size[s] = (uint64_t)m->shard_map[s].size;
    m->size = md41_align_up(m->size + m->shard_size[s], kShardGap) + kShardGap;
    if (Number(meta, "shard_bytes", path) != m->shard_size[s])
      Reject(path, "it is not as long as its description says");

    constexpr const char* kParts[] = {"gate", "up", "down"};
    for (int part = 0; part < 3; ++part) {
      const std::string name =
          "blk." + std::to_string(il) + ".ffn_" + kParts[part] + "_exps.weight";
      const json::Value* entry = tensors->find(name);
      if (!entry || !entry->is_object())
        Reject(path, "its description lacks " + name);
      m->halotq_scales[il][part] =
          Replace(m, name, *entry, path, m->shard_offset[s], m->shard_size[s]);
    }
    /* The kernels run gate and up in one pass over one quantized input. */
    const std::string stem_name = "blk." + std::to_string(il) + ".ffn_";
    if (Find(m, stem_name + "gate_exps.weight")->type !=
        Find(m, stem_name + "up_exps.weight")->type)
      Reject(path, "gate and up have different sizes");
    descriptions += text;
    ++m->halotq_layers;
  }
  if (m->halotq_layers == 0)
    return;
  const std::string id = gufo::crypto::Sha256Hex(
      {reinterpret_cast<const uint8_t*>(descriptions.data()),
       descriptions.size()});
  snprintf(m->halotq_id, sizeof(m->halotq_id), "%s", id.c_str());
  gufo::server::Logger::LogFormatted(gufo::server::LogLevel::kInfo, "ds41",
                                     "HaloTQ experts in %u of %u layers",
                                     m->halotq_layers, DS41_N_LAYER);
}

uint64_t md41_halotq_scale_bytes(const md41_weights* w) {
  uint64_t bytes = 0;
  for (const md41_layer_weights& l : w->layer)
    for (const md41_tensor* t :
         {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps})
      if (t && md41_type_is_halotq(t->type))
        bytes += t->dim[1] * t->dim[2] * sizeof(float);
  return bytes;
}

bool md41_halotq_upload_scales(md41_weights* w, const md41_model* m) {
  const uint64_t total = md41_halotq_scale_bytes(w);
  if (total == 0)
    return true;
  void* device = nullptr;
  if (hipMalloc(&device, total) != hipSuccess)
    return false;
  w->halotq_scales = static_cast<float*>(device);
  float* to = w->halotq_scales;
  for (uint32_t il = 0; il < DS41_N_LAYER; ++il) {
    md41_layer_weights& l = w->layer[il];
    const md41_tensor* const tensors[] = {l.ffn_gate_exps, l.ffn_up_exps,
                                          l.ffn_down_exps};
    for (int part = 0; part < 3; ++part) {
      const md41_tensor* t = tensors[part];
      if (!md41_type_is_halotq(t->type))
        continue;
      const uint64_t values = t->dim[1] * t->dim[2];
      const uint8_t* from = md41_model_bytes(m, m->halotq_scales[il][part]);
      for (uint64_t i = 0; i < values; ++i) {
        float value;
        memcpy(&value, from + i * sizeof(value), sizeof(value));
        if (!std::isfinite(value)) {
          fprintf(stderr, "ds41: %.*s has a row scale that is not finite\n",
                  (int)t->name.len, t->name.ptr);
          return false;
        }
      }
      if (hipMemcpy(to, from, values * sizeof(float), hipMemcpyHostToDevice) !=
          hipSuccess)
        return false;
      l.expert_scales[part] = to;
      to += values;
    }
  }
  return true;
}
