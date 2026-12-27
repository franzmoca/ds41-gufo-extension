#include <gufo/ext/experimental/text_tp.hpp>
#include <gufo/ext/generated/deepseek41multidrive_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>
#include <utility>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

namespace {

namespace ds41 = gufo::models::deepseek41_multidrive;

// The engine opens the first shard and finds the others, the stripes and the
// histogram by its name.
gufo::ext::TextRunnerOptions OnBackbone(gufo::ext::TextRunnerOptions options) {
  if (auto path = ds41::BackboneInDirectory(options.model_path); !path.empty())
    options.model_path = std::move(path);
  return options;
}

std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  return ds41::CreateDeepSeekTextRunner(OnBackbone(options), error);
}

std::shared_ptr<gufo::ext::TextModelRunner> CreateTpRunner(
    const gufo::ext::TextRunnerOptions& options,
    const gufo::ext::experimental::TpPair& pair, std::string* error) {
  return ds41::CreateDeepSeekTpTextRunner(OnBackbone(options), pair, error);
}

}  // namespace

void deepseek41multidrive_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_deepseek41multidrive::
                           kProvider_deepseek41_multidrive);
  // Gufo passes the drivers and `sampling_defaults` a GGUF reader, which a
  // model directory does not have. The shared runner serves those commands and
  // gives the sampling defaults.
  registry.AddTextProvider({
      .id = "deepseek41-multidrive",
      .probe = &ds41::ProbeDeepSeek41,
      .probe_gguf = nullptr,
      .create = &CreateRunner,
      // MXFP8 Engram tables (type 43): the runtime's own GGUF parser sizes
      // and loads them.
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "dspark",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
      .bench_concurrency = true,
  });
  // `--tp-world-size 2` finds the factory by the text provider's id.
  gufo::ext::experimental::RegisterTpTextRunnerFactory("deepseek41-multidrive",
                                                       &CreateTpRunner);
}
