#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "text_contract.hpp"

// The tool dialect is host-side and registers in every build, before any
// runner is created. HIP builds register the provider from
// gufo_deepseek41multidrive_text (provider.cpp); without HIP the probes register
// with no execution factories.
void deepseek41multidrive_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(
      gufo::models::deepseek41_multidrive::ToolDialect());
#if !defined(ENGINE_ENABLE_HIP)
  namespace ds41 = gufo::models::deepseek41_multidrive;
  registry.AddTextProvider({
      .id = "deepseek41-multidrive",
      .probe = &ds41::ProbeDeepSeek41,
      .probe_gguf = nullptr,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
  });
#else
  (void)registry;
#endif
}
