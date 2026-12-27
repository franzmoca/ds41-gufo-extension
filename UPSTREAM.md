# DeepSeek V4.1 Flash sources

V4.1 semantics (CSA2 KV/index sharing, YoCo layout, shifted mHC, Engram,
sqrtsoftplus routing, the DSpark drafter) follow the official
DeepSeek-V4.1-Flash-1017 `inference/model.py` and `inference/engram.py`, and
the GGUF layout follows the `deepseek41` architecture of the ISTA-DASLab
GSQ-RCO builds.

## Origin

The engine, its kernels and the expert store are copies of Gufo's
`src/models/deepseek41flash` and `src/runtime/hip/expert_stream`, last imported at
`696492c49`. Parts of them derive from DS4 commit
`84cc882352757baf628a1776badf7cc54d584e28` ([LICENSE.ds4](LICENSE.ds4)).

`tools/import_gufo.py` renames what would clash with Gufo's built-in copy in one
executable: `ds41_` symbols become `md41_`, and the namespaces become
`gufo::models::deepseek41_multidrive` and `gufo::md41_store`. File names stay.

## Importing a newer Gufo

`gufo-import` is a branch with unmodified imports only. Import there and merge:

```sh
git switch gufo-import
python3 tools/import_gufo.py /path/to/gufo   # a checkout at the wanted commit
git add -A && git commit -m "chore: import Gufo at <commit>"
git switch - && git merge gufo-import
```

The changes of this extension are its provider (`provider.cpp`, `probe.cpp`,
`extension.*`), the stripe store (`store/`), and its use in `runtime/`, `kernels/rocm/`
and `vision/`.

## Layout

- `engine.hpp` and `engine.cpp` are the Gufo-owned C++20 API that product code
  uses for model loading, tokenization, request sessions, snapshots, logits
  and cancellation.
- `runtime/` holds the V4.1 decoder (`v41_decode.cpp`), request sessions and
  the DSpark policy (`v41_session.cpp`), the drafter (`v41_dspark.cpp`), SSD
  expert streaming (the DeepSeek layout and policy, in `expert_store.cpp`,
  for Gufo's experimental expert store), GGUF loading and the tokenizer.
- `kernels/rocm/` holds every V4.1 kernel (`ds41_v41.h` lists them) and the
  vendored llama.cpp quantized matrix kernels in `mmq/`
  ([VENDOR.md](kernels/rocm/mmq/VENDOR.md)).
- `vision/` holds the ViT encoder and image prompt construction; its BF16
  projections use Qwen's hipBLASLt GEMM wrapper
  (`src/models/qwen/hip/ops/gemm.hpp`).
- `continuation_adapter.cpp` connects the decoder state to the component
  continuation cache.
- `tools/` holds the model-file tools, streaming simulators, CPU references and
  kernel benchmarks ([tools/README.md](tools/README.md)). `tools/gufo/gguf.py` and
  `tools/bench/build.sh` are copied unchanged from Gufo `0fb50ce4`.
- `docs/models/deepseek-v4.1-flash/` holds the model documentation and its
  measurement artifacts.

DeepSeek kernels are private to this package: a change here must not alter
another model's output or performance.
