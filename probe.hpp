#ifndef DEEPSEEK41FLASH_PROBE_HPP_
#define DEEPSEEK41FLASH_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>

namespace gufo::models::deepseek41_multidrive {

/// A `deepseek41` backbone GGUF. DSpark drafters and the vision sidecar are
/// artifacts of their backbone, not models of their own, so they do not match.
[[nodiscard]] bool ProbeDeepSeek41Gguf(const core::GgufReader& reader);
/// The first shard of the one `deepseek41` backbone in the directory
/// `model_root`, or empty. Gufo's built-in provider takes the GGUF file itself,
/// so a directory selects this extension.
[[nodiscard]] std::string BackboneInDirectory(std::string_view model_root);
/// Whether `model_root` is a directory with a backbone.
[[nodiscard]] bool ProbeDeepSeek41(std::string_view model_root);

}  // namespace gufo::models::deepseek41_multidrive

#endif  // DEEPSEEK41FLASH_PROBE_HPP_
