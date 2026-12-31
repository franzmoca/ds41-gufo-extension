// HaloTQ layers beside a GGUF: the loader points a layer's experts at its .htq
// file, leaves the other layers alone and refuses files that do not fit.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/model_data_internal.h"
#include "runtime/tensor_types.h"
#include "store/store_setup.hpp"

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kFf = 2304, kDim = 5120, kExperts = 384;
int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

struct Part {
  const char* name;
  uint64_t in, out;
  int step_bits;
  uint64_t codes, codes_bytes, scales, scales_bytes;
};

/// The parts of a 2.5/2.5/4.0 bpw layer, laid out as the quantizer does.
std::vector<Part> Layout() {
  std::vector<Part> parts = {
      {"gate", kDim, kFf, 5}, {"up", kDim, kFf, 5}, {"down", kFf, kDim, 8}};
  uint64_t at = 0;
  for (Part& p : parts) {
    p.codes = at;
    p.codes_bytes = kExperts * p.in * p.out * p.step_bits / 2 / 8;
    p.scales = p.codes + p.codes_bytes;
    p.scales_bytes = kExperts * p.out * 4;
    at = p.scales + p.scales_bytes;
  }
  return parts;
}

struct Fixture {
  fs::path dir;
  std::vector<std::string> names;
  std::vector<md41_tensor> tensors;
  md41_model model{};

  explicit Fixture(const fs::path& where) : dir(where) {
    names.reserve(std::size_t{DS41_N_LAYER} * 3 + 3);
    for (uint32_t il = 0; il < DS41_N_LAYER; ++il)
      for (const Part& p : Layout()) {
        names.push_back("blk." + std::to_string(il) + ".ffn_" + p.name +
                        "_exps.weight");
        md41_tensor t{};
        t.name = {names.back().data(), names.back().size()};
        t.type = DS41_TENSOR_MXFP4;
        t.ndim = 3;
        t.dim[0] = p.in;
        t.dim[1] = p.out;
        t.dim[2] = kExperts;
        t.abs_offset = 4096;
        t.bytes = 1;
        tensors.push_back(t);
      }
    // The GGUF shards' extent; no file is needed for them here.
    model.size = 64ull << 20;
    model.tensors = tensors.data();
    model.n_tensors = tensors.size();
  }
  ~Fixture() {
    for (uint32_t s = 0; s < model.n_shards; ++s) {
      model.shard_map[s].Close();
      if (gufo::platform::FileValid(model.shard_fd[s]))
        gufo::platform::CloseFile(model.shard_fd[s]);
    }
  }
};

/// Adds the GGUF's attention tensors of layer `il` and writes their .htq file.
void WriteAttention(Fixture& f, uint32_t il, const char* recipe) {
  struct {
    const char* name;
    uint64_t in, out;
  } const parts[] = {{"attn_q_b", 1280, 32768},
                     {"attn_output_a", 4096, 8192},
                     {"attn_output_b", 8192, 5120}};
  uint64_t at = 0;
  std::string text;
  for (const auto& p : parts) {
    f.names.push_back("blk." + std::to_string(il) + "." + p.name + ".weight");
    md41_tensor t{};
    t.name = {f.names.back().data(), f.names.back().size()};
    t.type = DS41_TENSOR_Q8_0;
    t.ndim = 2;
    t.dim[0] = p.in;
    t.dim[1] = p.out;
    f.tensors.push_back(t);
    const uint64_t codes = p.in * p.out * 5 / 8;
    text += std::string(at == 0 ? "" : ", ") + "\"" + f.names.back() +
            "\": {\"v\": 1, \"step_bits\": 5, \"experts\": 1, \"out\": " +
            std::to_string(p.out) + ", \"in\": " + std::to_string(p.in) +
            ", \"codes_offset\": " + std::to_string(at) +
            ", \"codes_bytes\": " + std::to_string(codes) +
            ", \"scales_offset\": " + std::to_string(at + codes) +
            ", \"scales_bytes\": " + std::to_string(p.out * 4) + "}";
    at += codes + p.out * 4;
  }
  f.model.tensors = f.tensors.data();
  f.model.n_tensors = f.tensors.size();
  char stem[24];
  std::snprintf(stem, sizeof(stem), "layer_%02u_attn", il);
  const fs::path file = f.dir / (std::string(stem) + ".htq");
  std::ofstream(file).close();
  fs::resize_file(file, at);
  std::ofstream(f.dir / (std::string(stem) + ".meta.json"))
      << "{\"shard_bytes\": " << at << ", \"recipe_sha256\": \"" << recipe
      << "\", \"tensors\": {" << text << "}}";
}

/// Writes layer `il` as a sparse file; `change` edits the description.
void Write(const fs::path& dir, uint32_t il,
           const std::function<void(std::string&)>& change = {}) {
  char stem[16];
  std::snprintf(stem, sizeof(stem), "layer_%02u", il);
  const std::vector<Part> parts = Layout();
  const uint64_t size = parts.back().scales + parts.back().scales_bytes;
  const fs::path file = dir / (std::string(stem) + ".htq");
  std::ofstream(file).close();
  fs::resize_file(file, size);
  std::string text = "{\"shard_bytes\": " + std::to_string(size) +
                     ", \"recipe_sha256\": \"r1\", \"tensors\": {";
  for (const Part& p : parts) {
    text += std::string(&p == &parts.front() ? "" : ", ") + "\"blk." +
            std::to_string(il) + ".ffn_" + p.name + "_exps.weight\": {" +
            "\"v\": 2, \"step_bits\": " + std::to_string(p.step_bits) +
            ", \"experts\": 384, \"out\": " + std::to_string(p.out) +
            ", \"in\": " + std::to_string(p.in) +
            ", \"codes_offset\": " + std::to_string(p.codes) +
            ", \"codes_bytes\": " + std::to_string(p.codes_bytes) +
            ", \"scales_offset\": " + std::to_string(p.scales) +
            ", \"scales_bytes\": " + std::to_string(p.scales_bytes) + "}";
  }
  text += "}}";
  if (change)
    change(text);
  std::ofstream(dir / (std::string(stem) + ".meta.json")) << text;
}

std::string Add(Fixture& f) {
  try {
    md41_model_add_halotq(&f.model, f.dir.string());
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void Swap(std::string& text, const std::string& from, const std::string& to) {
  const std::size_t at = text.find(from);
  Expect(at != std::string::npos, "the fixture holds " + from);
  if (at != std::string::npos)
    text.replace(at, from.size(), to);
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() /
                        ("ds41_halotq_loader_" + std::to_string(getpid()));
  const auto fresh = [&](const char* name) {
    fs::create_directories(root / name);
    return root / name;
  };

  {
    Fixture f(fresh("none"));
    Expect(Add(f).empty() && f.model.halotq_layers == 0 &&
               f.model.n_shards == 0 && f.model.halotq_id[0] == '\0',
           "a folder without .htq files changes nothing");
  }
  {
    Fixture f(fresh("two"));
    Write(f.dir, 5);
    Write(f.dir, 30);
    const std::string error = Add(f);
    Expect(error.empty(), "two layers load: " + error);
    Expect(f.model.halotq_layers == 2 && f.model.n_shards == 2, "both count");
    Expect(std::string(f.model.halotq_id).size() == 64, "they have an id");
    const std::vector<Part> parts = Layout();
    for (uint32_t il = 0; il < DS41_N_LAYER; ++il)
      for (int i = 0; i < 3; ++i) {
        const md41_tensor& t = f.tensors[il * 3 + i];
        const std::string at = f.names[il * 3 + i];
        if (il != 5 && il != 30) {
          Expect(t.type == DS41_TENSOR_MXFP4 && t.abs_offset == 4096,
                 at + " keeps its GGUF weights");
          continue;
        }
        const uint32_t s = il == 5 ? 0 : 1;
        Expect(t.type == md41_halotq_type(2, parts[i].step_bits) &&
                   md41_type_is_halotq(t.type) && md41_halotq_v(t.type) == 2 &&
                   md41_halotq_step_bits(t.type) == parts[i].step_bits,
               at + " has its HaloTQ type");
        Expect(f.model.halotq_scales[il][i] ==
                   f.model.shard_offset[s] + parts[i].scales,
               at + " knows its row scales");
        gufo::md41_store::Shard shards[2];
        for (int k = 0; k < 2; ++k)
          shards[k] = {f.model.shard_fd[k], f.model.shard_offset[k],
                       f.model.shard_size[k]};
        gufo::md41_store::Piece piece;
        Expect(gufo::md41_store::FindPiece(shards, 2, t.abs_offset, t.bytes,
                                           kExperts, &piece) &&
                   piece.file == f.model.shard_fd[s] &&
                   piece.offset == parts[i].codes &&
                   piece.bytes == parts[i].codes_bytes / kExperts &&
                   piece.bytes % 4096 == 0,
               at + " streams from its own file");
      }
  }
  {
    Fixture f(fresh("attention"));
    Write(f.dir, 5);
    WriteAttention(f, 5, "r1");
    const std::string error = Add(f);
    Expect(error.empty(), "a layer with attention loads: " + error);
    Expect(f.model.halotq_layers == 1 && f.model.halotq_attention_layers == 1 &&
               f.model.halotq_files == 2 && f.model.n_shards == 2,
           "experts and attention count apart");
    const md41_tensor& t = f.tensors[f.tensors.size() - 2];
    Expect(t.type == md41_halotq_type(1, 5) && t.bytes == 20971520 &&
               t.abs_offset == f.model.shard_offset[1] + 26345472 &&
               f.model.halotq_attention_scales[5][1] == t.abs_offset + t.bytes,
           "attn_output_a points at its codes and row scales");
  }
  {
    Fixture f(fresh("attention_recipe"));
    Write(f.dir, 5);
    WriteAttention(f, 5, "r2");
    Expect(Add(f).find("another recipe") != std::string::npos,
           "attention of another recipe is refused");
  }
  const auto refuses = [&](const char* name, const char* says, uint32_t il,
                           const std::function<void(std::string&)>& change) {
    Fixture f(fresh(name));
    Write(f.dir, il, change);
    const std::string error = Add(f);
    Expect(error.find(says) != std::string::npos,
           std::string(name) + " is refused, got: " + error);
  };
  refuses("size", "not as long", 3, [](std::string& t) {
    Swap(t, "\"shard_bytes\": ", "\"shard_bytes\": 1");
  });
  refuses("dims", "other dimensions", 3,
          [](std::string& t) { Swap(t, "\"out\": 2304", "\"out\": 2048"); });
  refuses("bits", "do not take", 3, [](std::string& t) {
    Swap(t, "\"step_bits\": 5", "\"step_bits\": 4");
  });
  refuses("bytes", "does not lie", 3, [](std::string& t) {
    Swap(t, "\"step_bits\": 5", "\"step_bits\": 6");
  });
  refuses("offset", "does not lie", 3, [](std::string& t) {
    Swap(t, "\"codes_offset\": 0", "\"codes_offset\": 5000000000");
  });
  refuses("lacks", "lacks blk.3", 3, [](std::string& t) {
    Swap(t, "blk.3.ffn_up_exps", "blk.4.ffn_up_exps");
  });
  refuses("text", "not JSON", 3, [](std::string& t) { t.resize(100); });
  {
    Fixture f(fresh("recipes"));
    Write(f.dir, 1);
    Write(f.dir, 2, [](std::string& t) { Swap(t, "r1", "r2"); });
    Expect(Add(f).find("another recipe") != std::string::npos,
           "layers of two recipes are refused");
  }
  {
    Fixture f(fresh("bare"));
    Write(f.dir, 1);
    fs::remove(f.dir / "layer_01.meta.json");
    Expect(Add(f).find("cannot be read") != std::string::npos,
           "a layer without its description is refused");
  }
  fs::remove_all(root);
  if (failures == 0)
    std::puts("HaloTQ loader tests passed");
  return failures == 0 ? 0 : 1;
}
