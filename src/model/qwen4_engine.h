#pragma once

#include "core/types.h"
#include "core/memory.h"
#include "core/gguf_loader.h"
#include "core/safetensors_loader.h"
#include "core/tokenizer.h"
#include "model/prefix_cache.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strix {

struct GdnReplayLayerDesc;

struct LayerWeights {
    bool is_recurrent = true;
    bool has_ple      = false;

    // Hyper-Connections (pre-attention & pre-FFN)
    float*       hc_attn_norm        = nullptr; // [8192]
    WeightMatrix hc_attn_down_inject;           // [260, 8192]
    WeightMatrix hc_attn_up;                    // [8192, 256]
    float*       hc_ffn_norm         = nullptr; // [8192]
    WeightMatrix hc_ffn_down_inject;            // [260, 8192]
    WeightMatrix hc_ffn_up;                     // [8192, 256]

    // Gated DeltaNet (30 layers)
    WeightMatrix attn_qkv_gate;                 // [12288, 2048]
    WeightMatrix ssm_beta_alpha;                // [64, 2048]
    float*       ssm_conv1d          = nullptr; // [8192 * 4]
    float*       ssm_a               = nullptr; // [32] (-exp(A_log))
    float*       ssm_dt_bias         = nullptr; // [32]
    float*       ssm_norm            = nullptr; // [128]
    WeightMatrix ssm_out;                       // [2048, 4096]

    // QSA Full Attention (10 layers + MTP)
    WeightMatrix attn_q;                        // [8192, 2048] interleaved [q|gate]
    WeightMatrix attn_k;                        // [512, 2048]
    WeightMatrix attn_v;                        // [512, 2048]
    WeightMatrix attn_output;                   // [2048, 4096]
    float*       attn_q_norm         = nullptr; // [256]
    float*       attn_k_norm         = nullptr; // [256]
    WeightMatrix idx_q_proj;                    // [512, 2048]
    WeightMatrix idx_k_proj;                    // [128, 2048]
    float*       idx_q_norm          = nullptr; // [128]
    float*       idx_k_norm          = nullptr; // [128]

    // PLE / Engram (Layer 1 only)
    WeightMatrix ple_key;                       // [8192, 2048]
    WeightMatrix ple_value;                     // [2048, 2048]
    float*       ple_norm_key        = nullptr; // [8192]
    float*       ple_norm_query      = nullptr; // [8192]
    float*       ple_norm_conv       = nullptr; // [8192]
    float*       ple_conv1d          = nullptr; // [8192 * 4]

    // MoE + Shared Expert (all layers)
    WeightMatrix ffn_gate_inp;                  // [256, 2048]
    float*       ffn_gate_inp_shexp  = nullptr; // [2048]
    WeightMatrix ffn_gate_exps;                 // [256, 512, 2048]
    WeightMatrix ffn_up_exps;                   // [256, 512, 2048]
    WeightMatrix ffn_down_exps;                 // [256, 2048, 512]
    WeightMatrix ffn_gate_shexp;                // [512, 2048]
    WeightMatrix ffn_up_shexp;                  // [512, 2048]
    WeightMatrix ffn_down_shexp;                // [2048, 512]
};

struct MtpHeadWeights {
    bool         available    = false;
    float*       enorm        = nullptr; // [2048]
    float*       hnorm        = nullptr; // [8192]
    WeightMatrix eh_proj;                // [2048, 4096]
    float*       hc_head_norm = nullptr; // [8192]
    WeightMatrix hc_head_down;           // [256, 8192]
    WeightMatrix hc_head_up;             // [8192, 256]
    LayerWeights layer;                  // blk.40 (QSA + MoE + HC)
};

struct DFlash2LayerWeights {
    float*       input_layernorm          = nullptr; // [2048]
    float*       post_attention_layernorm = nullptr; // [2048]
    float*       attn_conv_base           = nullptr; // [2 * 2 * 2048]
    WeightMatrix attn_conv_proj;                     // [512, 2048]
    float*       mlp_conv_base            = nullptr; // [2 * 2 * 2048]
    WeightMatrix mlp_conv_proj;                      // [512, 2048]
    WeightMatrix q_proj;                             // [2048, 2048]
    WeightMatrix k_proj;                             // [256, 2048]
    WeightMatrix v_proj;                             // [256, 2048]
    WeightMatrix o_proj;                             // [2048, 2048]
    float*       q_norm                   = nullptr; // [128]
    float*       k_norm                   = nullptr; // [128]
    WeightMatrix gate_proj;                          // [6144, 2048]
    WeightMatrix up_proj;                            // [6144, 2048]
    WeightMatrix down_proj;                          // [2048, 6144]
};

struct DFlash2Weights {
    bool          available   = false;
    DFlash2Config cfg;
    int32_t       active_block = 8;                  // Runtime block size (2..cfg.block_size)
    WeightMatrix  fc;                                // [2048, 10240]
    float*        hidden_norm = nullptr;             // [2048]
    float*        norm        = nullptr;             // [2048]
    std::vector<DFlash2LayerWeights> layers;         // 5 layers
    WeightMatrix  sel_hidden_proj;                   // [256, 2048]
    uint16_t*     pred_codebook = nullptr;           // [248320, 256] BF16
    uint16_t*     succ_codebook = nullptr;           // [248320, 256] BF16
    int32_t       tap_slot_for_layer[64];            // -1 or k in [0..n_taps-1] when il == target[k] + 1
};

struct DFlash2Cache {
    int32_t ring_cap      = 4096; // Power of 2 >= sliding_window + 16
    int32_t min_valid_pos = 0;
    std::vector<__half*> k_rings; // [ring_cap, n_kv=2, head_dim=128] per layer
    std::vector<__half*> v_rings;
    float* mask_emb_dev   = nullptr; // [7, 2048] pre-cached <|MASK|> embeddings
};

// Runtime KV + Recurrent + PLE Cache
struct LayerCache {
    bool is_recurrent = true;

    // GDN states: committed + tentative (for zero-copy pointer swap on MTP full accept!)
    float* gdn_state_comm  = nullptr; // [32 * 8 * 2 * 64 * 16] = 524,288 floats (2 MB)
    float* gdn_state_tent  = nullptr; // [524,288 floats]
    float* conv_state_comm = nullptr; // [8192 * 3]
    float* conv_state_tent = nullptr; // [8192 * 3]

    // Cached per-step inputs for fast MALL replay on partial MTP acceptance (max K+1=8 tokens)
    float* replay_qkvz     = nullptr; // [8 * 12288] (raw pre-conv for conv rewind)
    float* replay_k        = nullptr; // [8 * 16 * 128]
    float* replay_v        = nullptr; // [8 * 32 * 128]
    float* replay_beta     = nullptr; // [8 * 32]
    float* replay_decay    = nullptr; // [8 * 32]

    // QSA KV + Indexer caches
    __half* k_cache        = nullptr; // [max_ctx * 2 * 256]
    __half* v_cache        = nullptr; // [max_ctx * 2 * 256]
    __half* idx_k_raw      = nullptr; // [max_ctx * 128]
    __half* idx_k_pool     = nullptr; // [(max_ctx/4) * 128]
};

struct GenerationStats {
    int32_t prompt_tokens        = 0;
    int32_t cached_prompt_tokens = 0;
    int32_t generated_tokens     = 0;
    double  cache_restore_ms     = 0.0;
    size_t  cache_kv_copied_b    = 0;
    double  prefill_ms           = 0.0;
    double  decode_ms            = 0.0;
    double  draft_ms             = 0.0;
    double  verify_ms            = 0.0;
    double  commit_ms            = 0.0;
    int32_t mtp_steps            = 0;
    int32_t mtp_drafted          = 0;
    int32_t mtp_accepted         = 0;
    std::string spec_mode        = "none"; // "none", "mtp", or "dflash2"
    double  prefill_tok_per_s() const {
        int32_t eval_toks = prompt_tokens - cached_prompt_tokens;
        return (prefill_ms > 0 && eval_toks > 0) ? (eval_toks * 1000.0 / prefill_ms) : 0.0;
    }
    double  decode_tok_per_s()  const { return decode_ms  > 0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
    double  mean_accepted_len() const { return mtp_steps  > 0 ? ((double)(mtp_accepted + mtp_steps) / mtp_steps) : 1.0; }
};

struct CheckpointHint {
    int32_t pos       = 0;
    bool    is_system = false;
};

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    bool load(const EngineOptions& opts);
    void reset_state();

    // Run full prompt prefill + autoregressive / MTP speculative generation (greedy default for CLI/bench)
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        int32_t max_new_tokens,
        GenerationStats& stats,
        std::function<void(int32_t)> on_token = nullptr);

    // Full-featured generation with Qwen4 sampling (lossless stochastic MTP),
    // SOTA Hybrid Radix Prefix Cache (with boundary checkpoint hints), and prefill+decode cancellation.
    std::vector<int32_t> generate_sampled(
        const std::vector<int32_t>& prompt_ids,
        int32_t max_new_tokens,
        const SamplingParams& sampling,
        GenerationStats& stats,
        std::function<bool(int32_t)> on_token = nullptr,
        bool reuse_prefix = false,
        const std::vector<CheckpointHint>* cp_hints = nullptr,
        std::function<bool()> should_cancel = nullptr);

    PrefixCacheStats prefix_cache_stats() const { return prefix_cache_.stats(); }
    void clear_prefix_cache() { prefix_cache_.clear(); }

    // Objective quality benchmark: evaluates exact cross-entropy NLL & Perplexity over token sequence
    // in chunks of chunk_m (default 6, matching MTP verify batch size!)
    struct PplResult {
        int32_t n_tokens = 0;
        double  nll      = 0.0;
        double  ppl      = 0.0;
        double  ms       = 0.0;
    };
    PplResult eval_perplexity(const std::vector<int32_t>& tokens, int32_t chunk_m = 6);

    // Direct forward pass (raw pointer zero-alloc core + std::vector convenience wrapper)
    // Returns argmax next token ID for the last position (and populates last 4-stream h).
    int32_t forward_backbone(
        const int32_t* tokens,
        int32_t M,
        int32_t start_pos,
        bool commit_immediately,
        bool save_replay_bufs,
        bool compute_all_logits,
        float* h_out_dev,
        int32_t* argmax_ids_host,
        bool capture_dflash_taps = false,
        int32_t topk_k = 0,
        const SamplingParams* sp = nullptr,
        float* topk_vals_host = nullptr,
        int32_t* topk_ids_host = nullptr,
        int32_t n_batch_prefix = 0,
        bool skip_head = false);

    int32_t forward_backbone(
        const std::vector<int32_t>& tokens,
        int32_t start_pos,
        bool commit_immediately,
        bool save_replay_bufs,
        bool compute_all_logits,
        float* h_out_dev,
        int32_t* argmax_ids_host,
        bool capture_dflash_taps = false,
        int32_t topk_k = 0,
        const SamplingParams* sp = nullptr,
        float* topk_vals_host = nullptr,
        int32_t* topk_ids_host = nullptr,
        int32_t n_batch_prefix = 0)
    {
        return forward_backbone(tokens.data(), (int32_t)tokens.size(), start_pos,
                                commit_immediately, save_replay_bufs, compute_all_logits,
                                h_out_dev, argmax_ids_host, capture_dflash_taps,
                                topk_k, sp, topk_vals_host, topk_ids_host, n_batch_prefix);
    }

    // Forward pass of built-in MTP head (blk.40)
    void forward_mtp(
        const int32_t* tokens,
        int32_t M,
        const float* h_in_dev,
        int32_t start_pos,
        bool use_draft_lm_head,
        float* h_out_dev,
        int32_t* argmax_ids_host,
        float* argmax_prob_host = nullptr,
        int32_t topk_k = 0,
        const SamplingParams* sp = nullptr,
        float* topk_vals_host = nullptr,
        int32_t* topk_ids_host = nullptr,
        const int32_t* batch_prefix_host = nullptr,
        int32_t n_batch_prefix = 0);

    void forward_mtp(
        const std::vector<int32_t>& tokens,
        const float* h_in_dev,
        int32_t start_pos,
        bool use_draft_lm_head,
        float* h_out_dev,
        int32_t* argmax_ids_host,
        float* argmax_prob_host = nullptr,
        int32_t topk_k = 0,
        const SamplingParams* sp = nullptr,
        float* topk_vals_host = nullptr,
        int32_t* topk_ids_host = nullptr,
        const int32_t* batch_prefix_host = nullptr,
        int32_t n_batch_prefix = 0)
    {
        forward_mtp(tokens.data(), (int32_t)tokens.size(), h_in_dev, start_pos, use_draft_lm_head,
                    h_out_dev, argmax_ids_host, argmax_prob_host, topk_k, sp,
                    topk_vals_host, topk_ids_host, batch_prefix_host, n_batch_prefix);
    }

    // DFlash2: commit target taps into sliding-window ring KV cache (async on stream_)
    void dflash2_commit_taps(const float* taps_dev, int32_t start_pos, int32_t n_tokens);

    // DFlash2: draft (block_size - 1) tokens in ONE parallel 5-layer pass + selector walk
    void dflash2_draft(int32_t anchor_tok, int32_t pos, int32_t* draft_ids_host,
                       bool sync_stream = true, int32_t block_override = 0);

    void init_draft_vocab();
    void note_draft_vocab_tokens(const int32_t* ids, int32_t count);

    const Qwen4Config&  config()    const { return cfg_; }
    const BpeTokenizer& tokenizer() const { return tok_; }

private:
    void allocate_caches_and_scratch();
    void gather_token_embeddings(const int32_t* tokens, int32_t M, float* dst_host);
    void gather_token_embeddings(const std::vector<int32_t>& tokens, float* dst_host) {
        gather_token_embeddings(tokens.data(), (int32_t)tokens.size(), dst_host);
    }
    void gather_ple_engram(const int32_t* tokens, int32_t M, int32_t history_len, float* dst_host);
    void gather_ple_engram(const std::vector<int32_t>& tokens, int32_t history_len, float* dst_host) {
        gather_ple_engram(tokens.data(), (int32_t)tokens.size(), history_len, dst_host);
    }
    void enqueue_output_head(const float* hidden, int rows, bool normalized,
                             int topk_k, const SamplingParams* penalties, int prefix);
    void run_hc_mix(
        const float* res_hc, const float* w_norm,
        const WeightMatrix& w_down, const WeightMatrix& w_up,
        bool has_inject, float* mixed_f32, ActQ8 mixed_q8, float* inject_scaled,
        int32_t M, bool skip_rmsnorm = false, bool fwht_out = false);
    void run_decoder_layer(
        int32_t layer_idx, const LayerWeights& lw, LayerCache& lc,
        float* res_hc, int32_t start_pos, int32_t M,
        bool commit_immediately, bool save_replay_bufs,
        const int32_t* start_pos_dev = nullptr,
        bool capture_dflash_taps = false,
        bool attn_norm_ready = false,
        const float* next_hc_norm = nullptr,
        bool next_hc_fwht = false);
    bool load_dflash2(const std::string& dir_path);
    void commit_speculative_states(int32_t n_accept, int32_t total_verified);
    void destroy_graphs();

    EngineOptions opts_;
    GgufArchive   gguf_;
    Qwen4Config   cfg_;
    BpeTokenizer  tok_;

    WeightPool    weight_pool_;
    WeightPool    kv_pool_;       // Slab allocator for QSA KV caches (supports 1M context in <=1.1GB BOs!)
    GpuArena      cache_arena_;   // Small zero-resettable arena for GDN recurrent + PLE conv states (~180 MB)
    GpuArena      scratch_arena_;
    hipStream_t   stream_ = nullptr;

    // Host mmap'd embeddings (zero GPU RAM!)
    const GgufTensorInfo* tok_embd_src_  = nullptr;
    const GgufTensorInfo* ple_embd_src_  = nullptr;

    // Repacked GPU weights
    std::vector<LayerWeights> layers_;
    float*       output_hc_norm_ = nullptr;
    WeightMatrix output_hc_down_;
    WeightMatrix output_hc_up_;
    WeightMatrix lm_head_;
    WeightMatrix lm_head_draft_; // Optional compact SQ4A_G32 shadow head for lossless MTP/DFlash2 drafting
    MtpHeadWeights mtp_;
    DFlash2Weights dflash_;

    // Caches
    std::vector<LayerCache> caches_;
    LayerCache mtp_cache_;
    DFlash2Cache df_cache_;
    float* ple_conv_comm_ = nullptr; // [8192 * 9]
    float* ple_conv_tent_ = nullptr; // [8192 * 9]
    float* ple_replay_in_ = nullptr; // [8 * 8192]
    std::vector<int32_t> ple_tok_history_; // Committed token history for exact n-gram hashing
    std::vector<int32_t> committed_tokens_; // Exact committed token IDs (0..seq_pos_-1) for prefix reuse
    std::vector<int32_t> active_kv_tokens_; // Exact tokens currently resident in live GPU kv_pool_
    int32_t              active_mtp_valid_ = 0; // Valid prefix length in live GPU mtp_cache_
    float*               buf_h_last_committed_ = nullptr; // [8192] h_backbone[seq_pos_-1] for MTP prefix sync
    bool                 has_last_h_committed_ = false;

    // Multi-session / multi-branch Hybrid SSM+QSA Radix Prefix Cache (content-addressed KV blocks + 63MB GDN checkpoints!)
    HybridPrefixCache    prefix_cache_;
    const std::vector<GdnLayerPtrs>& live_gdn_ptrs() const { return gdn_ptrs_by_parity_[state_parity_ & 1]; }
    std::vector<GdnLayerPtrs> gdn_ptrs_by_parity_[2];
    GdnReplayLayerDesc*       d_gdn_replay_desc_[2] = {nullptr, nullptr};
    int32_t                   n_gdn_layers_ = 0;
    std::vector<int32_t>      ple_win_scratch_; // Pre-reserved scratch for M > 14 prefill PLE gather
    void                 save_current_checkpoint(bool is_system_boundary);

    int32_t seq_pos_ = 0;
    int32_t mtp_pos_ = 0;
    int32_t state_parity_ = 0;

    // HIP Graph execution cache (eliminates ~955 kernel launches/tok on decode & MTP!)
    std::unordered_map<uint64_t, hipGraphExec_t> graph_cache_;
    std::unordered_set<uint64_t>                 graph_warmed_;
    ZeroCopyBuffer zc_pos_;          // 4-byte pinned host staging for dynamic start_pos
    int32_t*       d_pos_ = nullptr; // 4-byte GPU-private start_pos updated inside HIP Graph!
    float*         buf_mtp_h_in_  = nullptr; // [8192] fixed input slot for MTP M=1 graph
    float*         buf_mtp_h_out_ = nullptr; // [8192] fixed output slot for MTP M=1 graph

    // Zero-copy host<->GPU staging buffers
    ZeroCopyBuffer zc_tok_emb_;      // [max_batch * H]
    ZeroCopyBuffer zc_ple_emb_;      // [max_batch * H]
    ZeroCopyBuffer zc_argmax_ids_;   // [max_batch]
    ZeroCopyBuffer zc_argmax_probs_; // [max_v] exact online-softmax top-1 prob for adaptive MTP!
    ZeroCopyBuffer zc_topk_vals_;    // [max_v * TOPK_MAX_K]
    ZeroCopyBuffer zc_topk_ids_;     // [max_v * TOPK_MAX_K]
    ZeroCopyBuffer zc_seen_tokens_;  // [vocab_size] uint8 presence mask for generated tokens
    ZeroCopyBuffer zc_batch_toks_;   // [16] int32 speculative batch tokens for exact penalty

    // Pre-carved lifetime-aliased scratch pointers (MALL-hot GPU-private buffers!)
    float*   buf_res_hc_      = nullptr; // [max_batch * 8192]
    float*   buf_xn_          = nullptr; // [max_batch * 8192] (overlay branch 1: HC mix)
    float*   buf_lo_inject_   = nullptr; // [max_batch * 260]  (overlay branch 1: HC mix)
    float*   buf_inject_      = nullptr; // [max_batch * 4]
    float*   buf_gate_hc_     = nullptr; // [max_batch * 8192] (overlay branch 1: HC fallback)
    float*   buf_mixed_       = nullptr; // [max_batch * 2048]
    float*   buf_sub_out_     = nullptr; // [max_batch * 2048]
    float*   buf_qkvz_        = nullptr; // [max_batch * 12288] (overlay branch 3a: GDN)
    float*   buf_ba_          = nullptr; // [max_batch * 64]
    float*   buf_gdn_q_       = nullptr; // [max_batch * 2048]
    float*   buf_gdn_k_       = nullptr; // [max_batch * 2048]
    float*   buf_gdn_v_       = nullptr; // [max_batch * 4096]
    float*   buf_gdn_z_       = nullptr; // [max_batch * 4096]
    float*   buf_gdn_beta_    = nullptr; // [max_batch * 32]
    float*   buf_gdn_decay_   = nullptr; // [max_batch * 32]
    float*   buf_attn_out_    = nullptr; // [max_batch * 4096] (overlay branch 3b: GDN)
    float*   buf_qsa_qgate_   = nullptr; // [max_batch * 8192] (overlay branch 4a: QSA)
    float*   buf_qsa_q_       = nullptr; // [max_batch * 4096]
    float*   buf_qsa_gate_    = nullptr; // [max_batch * 4096]
    float*   buf_qsa_k_       = nullptr; // [max_batch * 512]
    float*   buf_qsa_v_       = nullptr; // [max_batch * 512]
    float*   buf_idx_q_raw_   = nullptr; // [max_batch * 512]
    float*   buf_idx_q_       = nullptr; // [max_batch * 512]
    float*   buf_idx_k_       = nullptr; // [max_batch * 128]
    float*   buf_idx_scores_  = nullptr; // [min(max_batch, 128) * (max_ctx/4)] (overlay branch 4b1)
    int32_t* buf_idx_sel_     = nullptr; // [max_batch * 512]
    int32_t* buf_idx_nsel_    = nullptr; // [max_batch]
    float*   buf_qsa_attn_out_= nullptr; // [max_batch * 4096] (overlay branch 4b2)
    int32_t* buf_moe_ids_     = nullptr; // [max_batch * 8]
    float*   buf_moe_weights_ = nullptr; // [max_batch * 8]
    float*   buf_shexp_gate_  = nullptr; // [max_batch]
    float*   buf_moe_scratch_ = nullptr; // Prefill + decode MoE intermediate scratch (overlay branch 5)
    float*   buf_ple_key_     = nullptr; // [max_batch * 8192] (overlay branch 2: PLE)
    float*   buf_ple_val_     = nullptr; // [max_batch * 2048]
    float*   buf_ple_conv_in_ = nullptr; // [max_batch * 8192]
    float*   buf_logits_      = nullptr; // [max_verify_logits * vocab_size]
    float*   buf_argmax_v_    = nullptr; // [max_verify_logits * 128]
    int32_t* buf_argmax_i_    = nullptr; // [max_verify_logits * 128]
    float*   buf_topk_v_      = nullptr; // [max_verify_logits * TOPK_STAGE1_BLOCKS * TOPK_MAX_K]
    int32_t* buf_topk_i_      = nullptr; // [max_verify_logits * TOPK_STAGE1_BLOCKS * TOPK_MAX_K]
    float*   buf_h_backbone_  = nullptr; // [max_batch * 8192] (for MTP prefill & verify!)
    float*   buf_h_mtp_a_     = nullptr; // [8 * 8192]
    float*   buf_h_mtp_b_     = nullptr; // [8 * 8192]
    float*   buf_eh_cat_      = nullptr; // [max_batch * 4 * 4096]

    // DFlash2 scratch buffers
    float*   buf_df_taps_       = nullptr; // [max_batch * 5 * 2048]
    float*   buf_df_ctx_        = nullptr; // [max_batch * 2048]
    float*   buf_df_x_          = nullptr; // [8 * 2048]
    float*   buf_df_xn_         = nullptr; // [8 * 2048]
    float*   buf_df_conv_delta_ = nullptr; // [8 * 512]
    float*   buf_df_conv_in_    = nullptr; // [8 * 2048]
    float*   buf_df_q_          = nullptr; // [8 * 2048]
    float*   buf_df_q_prep_     = nullptr; // [8 * 2048]
    float*   buf_df_k_          = nullptr; // [max_batch * 256]
    float*   buf_df_v_          = nullptr; // [max_batch * 256]
    float*   buf_df_gate_       = nullptr; // [8 * 6144]
    float*   buf_df_up_         = nullptr; // [8 * 6144]
    float*   buf_df_mlp_in_     = nullptr; // [8 * 6144]
    float*   buf_df_sel_h_      = nullptr; // [8 * 256]
    float*   buf_df_topk_cv_    = nullptr; // [8 * 256 * 16]
    int32_t* buf_df_topk_ci_    = nullptr; // [8 * 256 * 16]
    float*   buf_df_cand_v_     = nullptr; // [8 * 16]
    int32_t* buf_df_cand_i_     = nullptr; // [8 * 16]

    // Lossless hot + dynamic-context draft vocabulary (shared by DFlash2 and MTP!)
    int32_t  draft_vocab_base_n_    = 0;
    int32_t  draft_vocab_active_n_  = 0;
    int32_t  draft_vocab_ctx_max_   = 1024;
    int32_t  draft_vocab_ctx_cur_   = 0;
    std::vector<uint8_t>  draft_vocab_in_base_;
    std::vector<int32_t>  draft_vocab_ids_;
    std::vector<int16_t>  draft_vocab_ctx_slot_; // Flat O(1) lookup [vocab_size], -1 if absent (0 heap nodes!)
    int32_t* d_draft_vocab_ids_     = nullptr;

    // Quantized activation scratch buffers (ActQ8_G32)
    ActQ8 q8_10240_;     // [max_batch, 10240] (DFlash2 fc)
    ActQ8 q8_8192_;      // [max_batch, 8192]
    ActQ8 q8_6144_;      // [8, 6144] (DFlash2 MLP down)
    ActQ8 q8_4096_;      // [max_batch * 4, 4096]
    ActQ8 q8_2048_;      // [max_batch, 2048]
    ActQ8 q8_512_;       // [max_batch * 9, 512]
    ActQ8 q8_256_;       // [max_batch, 256]
};

} // namespace strix
