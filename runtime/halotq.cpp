/* HaloTQ layers beside a split GGUF. layer_NN.htq holds the codes and row
 * scales of a layer's gate, up and down experts, layer_NN.meta.json where they
 * are. The codes stream like a GGUF's experts; the row scales, 15 MB a layer,
 * stay on the device. layer_NN_attn.htq holds attn_q_b, attn_output_a and
 * attn_output_b, which are resident like the tensors they replace. */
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
/* Rows of a small batch times the groups of attn_output_a. */
constexpr uint32_t kGroupIds = 16 * DS41_N_OUT_GROUP;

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
  if (!t || (t->ndim != 3 && t->ndim != 2))
    Reject(file, "the GGUF has no matrices " + name);
  const bool experts = t->ndim == 3;
  const uint64_t v = Number(entry, "v", file);
  const uint64_t bits = Number(entry, "step_bits", file);
  if (v != (experts ? 2 : 1) || bits > 8 ||
      !halotq::ValidMode((int)v, (int)bits))
    Reject(file, name + " has a size the kernels do not take");
  if (Number(entry, "in", file) != t->dim[0] ||
      Number(entry, "out", file) != t->dim[1] ||
      Number(entry, "experts", file) != (experts ? t->dim[2] : 1))
    Reject(file, name + " has other dimensions than the GGUF's");
  const uint64_t codes = Number(entry, "codes_offset", file);
  const uint64_t scales = Number(entry, "scales_offset", file);
  const uint64_t codes_bytes =
      halotq::ExpertCodeWords((int)v, (int)bits, (uint32_t)t->dim[1],
                              (uint32_t)t->dim[0]) *
      sizeof(uint32_t) * (experts ? t->dim[2] : 1);
  const uint64_t scales_bytes =
      t->dim[1] * (experts ? t->dim[2] : 1) * sizeof(float);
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
  /* Maps one file behind the GGUF's shards and points its three tensors at
   * their codes. False without the file. */
  const auto add = [&](const std::string& stem, uint32_t il,
                       const char* const(&names)[3], uint64_t (&scales)[3]) {
    const std::filesystem::path at = std::filesystem::path(dir) / stem;
    const std::string path = at.string() + ".htq";
    std::error_code ec;
    if (!std::filesystem::exists(path, ec))
      return false;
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
    /* Files of two recipes would run, but as a model nobody measured. */
    const std::string of = meta.member_str("recipe_sha256");
    if (m->halotq_files != 0 && of != recipe)
      Reject(path, "it comes from another recipe than the files before it");
    recipe = of;

    if (m->n_shards >= DS41_MAX_SHARDS)
      Reject(path, "too many model files");
    const uint32_t s = m->n_shards;
    std::string error;
    m->shard_fd[s] = gufo::platform::OpenReadFile(path, &error);
    /* Counted before the checks, so closing the model closes it too. */
    ++m->n_shards;
    ++m->halotq_files;
    if (!gufo::platform::FileValid(m->shard_fd[s]) ||
        !m->shard_map[s].Open(path, gufo::platform::MapHint::kNone, &error))
      Reject(path, "cannot be opened: " + error);
    m->shard_data[s] = static_cast<const uint8_t*>(m->shard_map[s].data);
    m->shard_offset[s] = m->size;
    m->shard_size[s] = (uint64_t)m->shard_map[s].size;
    m->size = md41_align_up(m->size + m->shard_size[s], kShardGap) + kShardGap;
    if (Number(meta, "shard_bytes", path) != m->shard_size[s])
      Reject(path, "it is not as long as its description says");
    for (int part = 0; part < 3; ++part) {
      const std::string name =
          "blk." + std::to_string(il) + "." + names[part] + ".weight";
      const json::Value* entry = tensors->find(name);
      if (!entry || !entry->is_object())
        Reject(path, "its description lacks " + name);
      scales[part] =
          Replace(m, name, *entry, path, m->shard_offset[s], m->shard_size[s]);
    }
    descriptions += text;
    return true;
  };

  constexpr const char* kExperts[] = {"ffn_gate_exps", "ffn_up_exps",
                                      "ffn_down_exps"};
  constexpr const char* kAttention[] = {"attn_q_b", "attn_output_a",
                                        "attn_output_b"};
  for (uint32_t il = 0; il < DS41_N_LAYER; ++il) {
    char stem[16];
    snprintf(stem, sizeof(stem), "layer_%02u", il);
    if (add(stem, il, kExperts, m->halotq_scales[il])) {
      /* The kernels run gate and up in one pass over one quantized input. */
      const std::string blk = "blk." + std::to_string(il) + ".ffn_";
      if (Find(m, blk + "gate_exps.weight")->type !=
          Find(m, blk + "up_exps.weight")->type)
        Reject(std::string(stem) + ".htq", "gate and up have different sizes");
      ++m->halotq_layers;
    }
    if (add(std::string(stem) + "_attn", il, kAttention,
            m->halotq_attention_scales[il]))
      ++m->halotq_attention_layers;
  }
  if (m->halotq_files == 0)
    return;
  const std::string id = gufo::crypto::Sha256Hex(
      {reinterpret_cast<const uint8_t*>(descriptions.data()),
       descriptions.size()});
  snprintf(m->halotq_id, sizeof(m->halotq_id), "%s", id.c_str());
  gufo::server::Logger::LogFormatted(
      gufo::server::LogLevel::kInfo, "ds41",
      "HaloTQ experts in %u of %u layers, attention in %u", m->halotq_layers,
      DS41_N_LAYER, m->halotq_attention_layers);
}

namespace {

/* The HaloTQ tensors of a layer with the file offsets and the device slots of
 * their row scales. */
template<typename Fn>
bool EachHalotq(md41_weights* w, const md41_model* m, Fn&& fn) {
  for (uint32_t il = 0; il < DS41_N_LAYER; ++il) {
    md41_layer_weights& l = w->layer[il];
    const md41_tensor* const experts[] = {l.ffn_gate_exps, l.ffn_up_exps,
                                          l.ffn_down_exps};
    const md41_tensor* const attention[] = {l.attn_q_b, l.attn_output_a,
                                            l.attn_output_b};
    for (int part = 0; part < 3; ++part) {
      if (experts[part] && md41_type_is_halotq(experts[part]->type) &&
          !fn(experts[part], m ? m->halotq_scales[il][part] : 0,
              &l.expert_scales[part]))
        return false;
      if (attention[part] && md41_type_is_halotq(attention[part]->type) &&
          !fn(attention[part], m ? m->halotq_attention_scales[il][part] : 0,
              &l.attention_scales[part]))
        return false;
    }
  }
  return true;
}

uint64_t RowScales(const md41_tensor* t) {
  return t->dim[1] * (t->ndim == 3 ? t->dim[2] : 1);
}

}  // namespace

uint64_t md41_halotq_scale_bytes(md41_weights* w) {
  uint64_t values = 0;
  (void)EachHalotq(w, nullptr,
                   [&](const md41_tensor* t, uint64_t, const float**) {
                     values += RowScales(t);
                     return true;
                   });
  return values == 0 ? 0 : values * sizeof(float) + kGroupIds * sizeof(int32_t);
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
  const bool ok = EachHalotq(
      w, m, [&](const md41_tensor* t, uint64_t at, const float** scales) {
        const uint64_t values = RowScales(t);
        const uint8_t* from = md41_model_bytes(m, at);
        for (uint64_t i = 0; i < values; ++i) {
          float value;
          memcpy(&value, from + i * sizeof(value), sizeof(value));
          if (!std::isfinite(value)) {
            fprintf(stderr, "ds41: %.*s has a row scale that is not finite\n",
                    (int)t->name.len, t->name.ptr);
            return false;
          }
        }
        if (hipMemcpy(to, from, values * sizeof(float),
                      hipMemcpyHostToDevice) != hipSuccess)
          return false;
        *scales = to;
        to += values;
        return true;
      });
  if (!ok)
    return false;
  int32_t groups[kGroupIds];
  for (uint32_t i = 0; i < kGroupIds; ++i)
    groups[i] = (int32_t)(i % DS41_N_OUT_GROUP);
  w->halotq_groups = reinterpret_cast<const int32_t*>(to);
  return hipMemcpy(to, groups, sizeof(groups), hipMemcpyHostToDevice) ==
         hipSuccess;
}
