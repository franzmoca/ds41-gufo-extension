/* DeepSeek V4.1 Flash DSpark drafter (internal).
 *
 * Follows the official inference/model.py DSparkBlock: the hc-mean of the
 * target's residual stream entering each target layer is concatenated,
 * projected and normalized (main_x); each of the three stages keeps a
 * 128-row ring of its main KV rows (kv_norm(wkv(main_x)), roped at the row's
 * position, FP8). A draft embeds [anchor, noise x (block - 1)] at the next
 * positions, runs the stages (block rows attend every ring row and every
 * block row, with sinks; 128-expert routed MoE), collapses the hc streams
 * through the target's output head and adds the Markov bias of the previous
 * token row by row. */
#pragma once

#include <cstdint>
#include <vector>

#include "model_data_internal.h"

namespace gufo::hip {
struct LoadCount;
}

struct md41_v41_proposal;
struct md41_v41_sample_result;
struct md41_v41_draws;

struct md41_decoder;
struct md41_engine;
struct md41_dspark_sampler;

inline constexpr uint32_t DS41_DSPARK_STAGES = 3;
inline constexpr uint32_t DS41_DSPARK_BLOCK = 5;
/* Sessions one md41_dspark_draft_batch takes. */
inline constexpr uint32_t DS41_DSPARK_MAX_BATCH = 8;
inline constexpr uint32_t DS41_DSPARK_TARGET_LAYERS = 3;
inline constexpr uint32_t DS41_DSPARK_EXPERTS = 128;
inline constexpr uint32_t DS41_DSPARK_EXPERTS_USED = 3;
inline constexpr uint32_t DS41_DSPARK_MARKOV_RANK = 256;
inline constexpr int DS41_DSPARK_NOISE_TOKEN = 128799;
inline constexpr uint32_t DS41_DSPARK_TARGET_LAYER[DS41_DSPARK_TARGET_LAYERS] =
    {37, 38, 39};

/* A device tensor: `rows` rows of `k` values of GGUF `type`. */
struct md41_dspark_tensor {
  const void* p = nullptr;
  uint32_t type = 0;
  uint32_t k = 0;
  uint64_t rows = 0;
};

struct md41_dspark_stage {
  md41_dspark_tensor hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm;
  md41_dspark_tensor q_a, q_a_norm, q_b, kv, kv_a_norm, sinks, o_a, o_b;
  md41_dspark_tensor hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm;
  md41_dspark_tensor gate_inp, probs_b, gate_shexp, up_shexp, down_shexp;
  md41_dspark_tensor gate_exps, up_exps, down_exps;
};

/* Host binding of one GGUF tensor before upload; F16 tensors convert to F32. */
struct md41_dspark_source {
  md41_dspark_tensor* dst;
  const md41_tensor* src;
};

struct md41_dspark_model {
  md41_model file;
  std::vector<md41_dspark_source> sources;
  void* device = nullptr;
  uint64_t device_bytes = 0;
  md41_dspark_stage stage[DS41_DSPARK_STAGES];
  md41_dspark_tensor fc, main_norm, out_norm, markov_w1, markov_w2;
  /* Optional learned acceptance head: sigmoid(w . [pre-norm hidden; W1 row]
   * + bias). p is null when the drafter ships none. */
  md41_dspark_tensor confidence, confidence_bias;
  /* Draft-only 2-bit LM head (Q2_S64) and MALL-resident 4-bit Markov W2
   * (Q4_M256), with the exact target output head kept for top-128 reranking. */
  void* draft_head = nullptr;
  uint64_t draft_head_bytes = 0;
  uint32_t draft_head_exact_type = 0;
  const void* draft_head_exact_p = nullptr;
  /* A TP2 rank's copy of the whole output weight (draft_head_exact_p),
   * owned. */
  void* full_head = nullptr;
  uint64_t full_head_bytes = 0;
  uint32_t* markov_w2_qs = nullptr;
  uint16_t* markov_w2_scales = nullptr;
  struct md41_dspark_scratch* scratch = nullptr;
};

/* Uploads the bound sources into one device allocation and allocates the
 * engine-wide draft scratch. Returns false on failure. */
bool md41_dspark_upload(md41_dspark_model* m);
/* Adds what the draft scratch and a session's drafter state would allocate to
 * `count`, without a device. */
void md41_dspark_count(gufo::hip::LoadCount& count);
/* Quantizes the target's output head into the draft-only Q2_S64 head.
 * Failure leaves draft_head NULL (falls back to the exact target head). */
bool md41_dspark_prepare_head(md41_engine* engine);
/* The device bytes md41_dspark_prepare_head allocates: its 2-bit head, and on
 * a TP2 rank, whose output weight holds its vocabulary rows only, a copy of
 * the whole output weight for the exact reranking. */
uint64_t md41_dspark_head_bytes(const md41_engine* engine);
void md41_dspark_free(md41_dspark_model* m);

/* Per-session drafter state: the stage rings, valid for positions
 * [ring_start, ring_end). */
struct md41_dspark_state;
md41_dspark_state* md41_dspark_state_create(md41_engine* engine,
                                            md41_decoder* decoder);
void md41_dspark_state_destroy(md41_dspark_state* s);
void md41_dspark_state_reset(md41_dspark_state* s, uint32_t pos);
uint32_t md41_dspark_state_end(const md41_dspark_state* s);
/* The device rings ([stage][128][head_dim] floats) and their positions. */
float* md41_dspark_state_ring(md41_dspark_state* s, uint64_t* bytes);
void md41_dspark_state_range(const md41_dspark_state* s, uint32_t* start,
                             uint32_t* end);
bool md41_dspark_state_set_range(md41_dspark_state* s, uint32_t start,
                                 uint32_t end);
/* Appends the main KV rows of the decoder's captured features of positions
 * [pos0, pos0 + rows); rows that do not continue the ring restart it. */
bool md41_dspark_inject(md41_dspark_state* s, uint32_t pos0, uint32_t rows);
struct md41_dspark_inject_item {
  md41_dspark_state* state = nullptr;
  uint32_t pos0 = 0;
  uint32_t rows = 0;
};
bool md41_dspark_inject_batch(const md41_dspark_inject_item* items,
                              uint32_t count);
/* Draft count tokens (1..DS41_DSPARK_BLOCK) after `anchor`, the token at
 * position md41_dspark_state_end. Writes exactly count IDs. An optional
 * sampler proposes from post-Markov candidates (writing q's top probability
 * per row to `top`, if given); otherwise each row takes its argmax. */
bool md41_dspark_draft(md41_dspark_state* s, int anchor, int32_t* drafts,
                       uint32_t count,
                       const md41_dspark_sampler* sampler = nullptr,
                       float* top = nullptr, float* confidence = nullptr);
/* One session's md41_dspark_draft in a batch; `drafted` reports whether it
 * drafted (false where md41_dspark_draft would return false). */
struct md41_dspark_draft_request {
  md41_dspark_state* state = nullptr;
  int32_t* drafts = nullptr;
  const md41_dspark_sampler* sampler = nullptr;
  /* Draft i proposes the token that row i of the verification is most likely
   * to draw under its key; `top` then receives the drafter's softmax of the
   * largest candidate and `margin` the score that the proposal leads by. */
  const md41_v41_draws* draws = nullptr;
  float* top = nullptr;
  float* margin = nullptr;
  float* confidence = nullptr;
  int anchor = -1;
  uint32_t count = 0;
  bool drafted = false;
};
/* md41_dspark_draft for up to DS41_DSPARK_MAX_BATCH distinct sessions of one
 * engine in one drafter pass: each session's drafts, proposals, top and
 * confidence are those of its own md41_dspark_draft. False on a device
 * failure. */
bool md41_dspark_draft_batch(md41_dspark_draft_request* requests, uint32_t n);
/* The session's last sampled draft's device proposals, one per drafted row. */
const md41_v41_proposal* md41_dspark_proposals(const md41_dspark_state* s);
/* Whether the drafter has a usable learned acceptance head; without one,
 * md41_dspark_draft writes -1 confidences. */
bool md41_dspark_has_confidence(const md41_dspark_model* m);
/* The last draft's target-head logits before the Markov bias (tests): rows
 * row0 .. row0 + rows - 1, the drafted rows of a batch's sessions in turn. */
bool md41_dspark_copy_logits(const md41_engine* engine, float* out,
                             uint32_t row0 = 0,
                             uint32_t rows = DS41_DSPARK_BLOCK);
/* Ring bytes, and their copy to/from host memory (with ring_start/end). */
uint64_t md41_dspark_state_bytes(const md41_dspark_state* s);
bool md41_dspark_state_save(const md41_dspark_state* s,
                            std::vector<uint8_t>* out);
bool md41_dspark_state_load(md41_dspark_state* s, const uint8_t* data,
                            uint64_t size, uint64_t* consumed);

/* Decoder hooks (v41_decode.cpp). Capture keeps the hc-mean features of the
 * target layers for the last rows of every evaluation. */
inline constexpr uint32_t DS41_DSPARK_FEATURE_ROWS = 128;
bool md41_decoder_enable_features(md41_decoder* d);
/* Device bytes that call allocates. */
uint64_t md41_decoder_features_bytes();
/* md41_v41_sample_row on row `row` of the last evaluation's logits, while
 * resident (evaluations of at most 64 logit rows). A non-null `mask` is the
 * host's packed grammar mask of `mask_words` words, one bit per token. */
bool md41_decoder_sample(md41_decoder* d, uint32_t row,
                         const md41_v41_proposal* q, const uint32_t* mask,
                         uint32_t mask_words, float temperature, double u,
                         double u2, md41_v41_sample_result* out);
/* md41_v41_softmax_totals on the same resident row. */
bool md41_decoder_softmax_totals(md41_decoder* d, uint32_t row,
                                 float temperature, double* maximum,
                                 double* sum);
/* Copy resident logit row `row` to `out` (DS41_N_VOCAB floats). */
/* The first finite maximum of row `row` of the last evaluation's resident
 * logits (as md41_sample_argmax finds it, -1 when none), found on the device
 * without downloading the row. */
bool md41_decoder_argmax(md41_decoder* d, uint32_t row, int32_t* token);
bool md41_decoder_copy_logits(md41_decoder* d, uint32_t row, float* out);
/* md41_decoder_eval of `n` tokens with optional device argmax and optional
 * host logits download (logits may be NULL when logit_rows <= 64). */
int md41_decoder_eval_argmax(md41_decoder* d, const int* tokens, uint32_t n,
                             float* logits, uint32_t logit_rows,
                             int32_t* argmax,
                             const md41_v41_draws* draws = nullptr);
/* The selection of `draws`' first row from row `row` of the last evaluation,
 * or from `host_row` when that is no longer on the device. */
bool md41_decoder_draw(md41_decoder* d, uint32_t row, const float* host_row,
                       const md41_v41_draws& draws, int32_t* token);
/* The output head's two-bit sketch (md41_v41_head_sketch), with which an
 * evaluation given draws selects its tokens without the logits. 0 bytes and
 * false where there is none: a TP2 rank, or a head format without one. */
uint64_t md41_engine_head_sketch_bytes(const md41_engine* engine);
bool md41_engine_prepare_head_sketch(md41_engine* engine);
/* Device features [rows][3 * dim] of positions [*pos0, *pos0 + *rows). */
const float* md41_decoder_features(const md41_decoder* d, uint32_t* pos0,
                                   uint32_t* rows);
/* Row-major out[t] = W x[t] for a [rows, k] weight of GGUF `type`. */
bool md41_v41_linear(uint32_t type, const void* w, uint32_t rows, uint32_t k,
                     const float* x, float* out, uint32_t n);
/* The target's output head and token embedding. */
bool md41_decoder_output_head(const md41_decoder* d, const float* x,
                              float* logits, uint32_t n);
bool md41_engine_output_weight(const md41_engine* engine, uint32_t* type,
                               const void** dev_ptr, uint32_t* rows,
                               uint32_t* k);
bool md41_decoder_embed(const md41_decoder* d, const int* tokens, uint32_t n,
                        float* host_rows);
const float* md41_decoder_freq_plain(const md41_decoder* d);
