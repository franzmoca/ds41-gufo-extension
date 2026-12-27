#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::deepseek41_multidrive {

bool ProbeDeepSeek41Gguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture").value_or("") ==
         "deepseek41";
}

std::string BackboneInDirectory(std::string_view model_root) {
  try {
    const std::filesystem::path root(model_root);
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec))
      return {};
    std::string found;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
      const auto& path = entry.path();
      const std::string name = path.filename().string();
      // Of a split model only the first shard has the metadata.
      if (path.extension() != ".gguf" || !entry.is_regular_file(ec) ||
          (name.find("-of-") != std::string::npos &&
           name.find("-00001-of-") == std::string::npos))
        continue;
      std::string error;
      const auto reader = core::GgufReader::OpenFile(
          path.string(), &error, {.allow_unsized_tensors = true});
      if (reader == nullptr || !ProbeDeepSeek41Gguf(*reader))
        continue;
      if (!found.empty())
        return {};  // two models: the directory does not name one
      found = path.string();
    }
    return found;
  } catch (...) {
    return {};
  }
}

bool ProbeDeepSeek41(std::string_view model_root) {
  return !BackboneInDirectory(model_root).empty();
}

}  // namespace gufo::models::deepseek41_multidrive
