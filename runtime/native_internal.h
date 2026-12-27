#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_NATIVE_INTERNAL_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_NATIVE_INTERNAL_H_

#include <cstddef>
#include <cstdint>

#include "../kernels/rocm/ds41_v41.h"
#include "model.h"
#include "model_data_internal.h"

struct md41_dspark_model;
struct md41_engram_tables;
struct md41_expert_store;
struct md41_model;
struct md41_session;
struct md41_vocab;
struct md41_weights;

struct md41_string_view {
  const char* ptr;
  uint64_t len;
};

struct md41_string_iterator {
  const md41_model* model;
  uint64_t pos;
  uint64_t remaining;
};

struct md41_engine {
  md41_model* model;
  md41_vocab* vocab;
  md41_weights* weights;
  md41_dspark_model* dspark;
  md41_engram_tables* engram;
  md41_expert_store* expert_store;
  bool rocm_ready;
  uint32_t prefill_batch;  // most tokens per prefill batch
  uint32_t sessions;       // the caller will create
  bool exact_prefill;      // no decoder SWA bounded replay
  float* image_bias;       // device [layer][expert], or NULL without vision
  struct md41_tp* tp;      // this rank of a TP2 pair, or NULL
  /* Sessions whose latest frontier logits stay only on the device until read
   * or displaced by another session's evaluation. */
  md41_session* dirty_logits[DS41_DECODER_MAX_JOINT];
  uint32_t n_dirty_logits;
  /* The output head's sketch and its screen's device words, or NULL
   * (md41_engine_prepare_head_sketch). */
  void* head_sketch;
  void* head_scratch;
};

/* Maps the GGUF at `path` (the first shard of a split build) and parses its
 * metadata and tensor directory; throws std::runtime_error when the file is
 * invalid, leaving `model` closed. */
void md41_model_open(md41_model* model, const char* path);
void md41_model_close(md41_model* model);

bool md41_model_string_array_begin(const md41_model* model, const char* key,
                                   md41_string_iterator* iterator);
bool md41_model_string_array_next(md41_string_iterator* iterator,
                                  md41_string_view* value);

md41_vocab* md41_vocab_create(const md41_model* model);
void md41_vocab_destroy(md41_vocab* vocab);
void md41_vocab_tokenize(const md41_vocab* vocab, const char* text, size_t len,
                         md41_tokens* tokens);
void md41_vocab_tokenize_rendered_chat(const md41_vocab* vocab,
                                       const char* text, size_t len,
                                       md41_tokens* tokens,
                                       const md41_text_span* literal = nullptr,
                                       size_t n_literal = 0,
                                       bool grounding = false);
char* md41_vocab_token_text(const md41_vocab* vocab, int token, size_t* length);
int md41_vocab_size(const md41_vocab* vocab);
int md41_vocab_eos(const md41_vocab* vocab);
int md41_vocab_think_end(const md41_vocab* vocab);
bool md41_vocab_is_stop(const md41_vocab* vocab, int token);

void md41_tokens_push(md41_tokens* tokens, int token);
void md41_tokens_copy(md41_tokens* destination, const md41_tokens* source);
bool md41_tokens_starts_with(const md41_tokens* tokens,
                             const md41_tokens* prefix);

int md41_sample_argmax(const float* logits, uint32_t vocabulary_size);
int md41_sample_top_p_min_p(const float* logits, uint32_t vocabulary_size,
                            float temperature, int top_k, float top_p,
                            float min_p, uint64_t* rng_state);

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_NATIVE_INTERNAL_H_
