#include "model/qwen4_engine.h"
#include "core/repacker.h"
#include "core/iq4.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>

namespace strix {

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

void Qwen4Engine::destroy_graphs() {
    for (auto& kv : graph_cache_) {
        if (kv.second) (void)hipGraphExecDestroy(kv.second);
    }
    graph_cache_.clear();
    graph_warmed_.clear();
}

Qwen4Engine::~Qwen4Engine() {
    destroy_graphs();
    gdn_set_wy_workspace(nullptr);
    qsa_set_split_workspace(nullptr);
    moe_set_workspaces(nullptr);
    dflash2_set_attn_workspace(nullptr);
    if (stream_) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

// Warm a mapped embedding table. Keep pages reclaimable under memory pressure.
static void warm_embeddings(const GgufTensorInfo& table) {
    const double start = now_ms();
    const size_t page = getpagesize();
    const size_t offset = reinterpret_cast<uintptr_t>(table.data) % page;
    auto* base = const_cast<uint8_t*>(table.data) - offset;
    const size_t bytes = table.nbytes + offset;
    constexpr size_t chunk = 64ULL << 20;
    // The loader uses MADV_RANDOM for inference. Enable readahead for this scan.
    ::madvise(base, bytes, MADV_NORMAL);
    int failed = 0;
    #pragma omp parallel for num_threads(8) schedule(dynamic) reduction(+:failed)
    for (size_t i = 0; i < bytes; i += chunk) {
        if (::madvise(base + i, std::min(chunk, bytes - i), MADV_POPULATE_READ) != 0) ++failed;
    }
    ::madvise(base, bytes, MADV_RANDOM);
    fprintf(stderr, "[strix-qwen4] %s warmup %.2f GB in %.2f s (%d chunks left to demand paging)\n",
            table.name.c_str(), table.nbytes / 1e9, (now_ms() - start) / 1000.0, failed);
}

bool Qwen4Engine::load(const EngineOptions& opts) {
    opts_ = opts;
    double t0 = now_ms();

    if (!gguf_.load(opts.model_path, opts.engram_path)) {
        fprintf(stderr, "[strix-qwen4] Failed to load GGUF model: %s\n", opts.model_path.c_str());
        return false;
    }
    cfg_ = gguf_.config();
    cfg_.max_context = opts.max_context;
    if (!tok_.init(gguf_.tokenizer())) {
        fprintf(stderr, "[strix-qwen4] Failed to initialize BPE tokenizer from GGUF\n");
        return false;
    }

    HIP_CHECK(hipStreamCreate(&stream_));

    tok_embd_src_ = &gguf_.require_tensor("token_embd.weight");
    ple_embd_src_ = opts.use_engram ? gguf_.find_tensor("per_layer_token_embd.weight") : nullptr;

    printf("[strix-qwen4] Parsed Qwen4-35B-A3B: %d backbone layers + %d MTP | H=%d, hc=%d, vocab=%d | Engram=%s\n",
           cfg_.num_layers, cfg_.num_mtp_layers, cfg_.hidden_size, cfg_.hc_count, cfg_.vocab_size,
           ple_embd_src_ ? "mmap'd (zero-copy host)" : "disabled");
    printf("[strix-qwen4] Repacking GGUF weights -> gfx1151 Wave32-native SQ* formats (turbo_w4=%d, higgs_w4=%d, draft_lm_w4=%d)...\n",
           (int)opts_.turbo_w4, (int)opts_.higgs_w4, (int)opts_.draft_lm_w4);

    const bool h4 = opts_.higgs_w4 && !opts_.turbo_w4;
    auto load_layer_weights = [&](int il, LayerWeights& lw) {
        std::string p = "blk." + std::to_string(il) + ".";
        lw.is_recurrent = (il < (int)cfg_.is_recurrent.size()) ? (cfg_.is_recurrent[il] != 0) : false;
        lw.has_ple      = (il == cfg_.ple_layer_idx && ple_embd_src_ != nullptr && gguf_.find_tensor(p + "ple_key.weight") != nullptr);
        // Apply HIGGS FWHT_32 4-bit only to large Q8_0 backbone layers; keep MTP (blk.40) & tiny K/V projections 100% lossless!
        const bool lh4  = h4 && (il < cfg_.num_layers);

        // HyperConnections
        lw.hc_attn_norm        = upload_f32_vector(gguf_.require_tensor(p + "hc_attn_norm.weight"), weight_pool_);
        lw.hc_attn_down_inject = repack_tensor_to_gpu(gguf_.require_tensor(p + "hc_attn_down_inject.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
        lw.hc_attn_up          = repack_tensor_to_gpu(gguf_.require_tensor(p + "hc_attn_up.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
        lw.hc_ffn_norm         = upload_f32_vector(gguf_.require_tensor(p + "hc_ffn_norm.weight"), weight_pool_);
        lw.hc_ffn_down_inject  = repack_tensor_to_gpu(gguf_.require_tensor(p + "hc_ffn_down_inject.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
        lw.hc_ffn_up           = repack_tensor_to_gpu(gguf_.require_tensor(p + "hc_ffn_up.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);

        if (lw.is_recurrent) {
            lw.attn_qkv_gate  = repack_tensor_to_gpu(gguf_.require_tensor(p + "attn_qkv_gate.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
            lw.ssm_beta_alpha = repack_tensor_to_gpu(gguf_.require_tensor(p + "ssm_beta_alpha.weight"), weight_pool_, false, lh4);
            lw.ssm_conv1d     = upload_f32_vector(gguf_.require_tensor(p + "ssm_conv1d.weight"), weight_pool_);
            lw.ssm_a          = upload_f32_vector(gguf_.require_tensor(p + "ssm_a"), weight_pool_);
            lw.ssm_dt_bias    = upload_f32_vector(gguf_.require_tensor(p + "ssm_dt.bias"), weight_pool_);
            lw.ssm_norm       = upload_f32_vector(gguf_.require_tensor(p + "ssm_norm.weight"), weight_pool_);
            lw.ssm_out        = repack_tensor_to_gpu(gguf_.require_tensor(p + "ssm_out.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
        } else {
            lw.attn_q      = repack_tensor_to_gpu(gguf_.require_tensor(p + "attn_q.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
            // Keep tiny 1.1 MB QSA K/V projections F16 when attn_q is FWHT-rotated (reads unrotated buf_mixed_!)
            lw.attn_k      = repack_tensor_to_gpu(gguf_.require_tensor(p + "attn_k.weight"), weight_pool_, opts_.turbo_w4, lh4);
            lw.attn_v      = repack_tensor_to_gpu(gguf_.require_tensor(p + "attn_v.weight"), weight_pool_, opts_.turbo_w4, lh4);
            lw.attn_output = repack_tensor_to_gpu(gguf_.require_tensor(p + "attn_output.weight"), weight_pool_, opts_.turbo_w4, false, false, lh4);
            lw.attn_q_norm = upload_f32_vector(gguf_.require_tensor(p + "attn_q_norm.weight"), weight_pool_);
            lw.attn_k_norm = upload_f32_vector(gguf_.require_tensor(p + "attn_k_norm.weight"), weight_pool_);
            lw.idx_q_proj  = repack_tensor_to_gpu(gguf_.require_tensor(p + "indexer.q_proj.weight"), weight_pool_, false, true);
            lw.idx_k_proj  = repack_tensor_to_gpu(gguf_.require_tensor(p + "indexer.k_proj.weight"), weight_pool_, false, true);
            lw.idx_q_norm  = upload_f32_vector(gguf_.require_tensor(p + "indexer.q_norm.weight"), weight_pool_);
            lw.idx_k_norm  = upload_f32_vector(gguf_.require_tensor(p + "indexer.k_norm.weight"), weight_pool_);
        }

        if (lw.has_ple) {
            lw.ple_key        = repack_tensor_to_gpu(gguf_.require_tensor(p + "ple_key.weight"), weight_pool_, opts_.turbo_w4, !opts_.turbo_w4);
            lw.ple_value      = repack_tensor_to_gpu(gguf_.require_tensor(p + "ple_value.weight"), weight_pool_, opts_.turbo_w4, !opts_.turbo_w4);
            lw.ple_norm_key   = upload_f32_vector(gguf_.require_tensor(p + "ple_norm_key.weight"), weight_pool_);
            lw.ple_norm_query = upload_f32_vector(gguf_.require_tensor(p + "ple_norm_query.weight"), weight_pool_);
            lw.ple_norm_conv  = upload_f32_vector(gguf_.require_tensor(p + "ple_norm_conv.weight"), weight_pool_);
            lw.ple_conv1d     = upload_f32_vector(gguf_.require_tensor(p + "ple_conv1d.weight"), weight_pool_);
        }

        // MoE
        lw.ffn_gate_inp       = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_gate_inp.weight"), weight_pool_, false, true);
        lw.ffn_gate_inp_shexp = upload_f32_vector(gguf_.require_tensor(p + "ffn_gate_inp_shexp.weight"), weight_pool_);
        lw.ffn_gate_exps      = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_gate_exps.weight"), weight_pool_, opts_.turbo_w4);
        lw.ffn_up_exps        = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_up_exps.weight"), weight_pool_, opts_.turbo_w4);
        lw.ffn_down_exps      = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_down_exps.weight"), weight_pool_, opts_.turbo_w4);
        lw.ffn_gate_shexp     = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_gate_shexp.weight"), weight_pool_, opts_.turbo_w4);
        lw.ffn_up_shexp       = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_up_shexp.weight"), weight_pool_, opts_.turbo_w4);
        lw.ffn_down_shexp     = repack_tensor_to_gpu(gguf_.require_tensor(p + "ffn_down_shexp.weight"), weight_pool_, opts_.turbo_w4);
    };

    layers_.resize(cfg_.num_layers);
    for (int il = 0; il < cfg_.num_layers; ++il) {
        load_layer_weights(il, layers_[il]);
        if (opts_.verbose && ((il + 1) % 10 == 0)) {
            printf("  repacked %d/%d backbone layers (%.2f GB GPU)...\n",
                   il + 1, cfg_.num_layers, weight_pool_.total_allocated() / 1e9);
        }
    }

    output_hc_norm_ = upload_f32_vector(gguf_.require_tensor("output_hc_norm.weight"), weight_pool_);
    output_hc_down_ = repack_tensor_to_gpu(gguf_.require_tensor("output_hc_down.weight"), weight_pool_, opts_.turbo_w4);
    output_hc_up_   = repack_tensor_to_gpu(gguf_.require_tensor("output_hc_up.weight"), weight_pool_, opts_.turbo_w4);
    const auto& out_w_src = gguf_.require_tensor("output.weight");
    lm_head_ = repack_tensor_to_gpu(out_w_src, weight_pool_, opts_.turbo_w4);

    // Load DFlash2 block-diffusion drafter if requested, else load built-in MTP (blk.40)
    const bool want_dflash2 = !opts_.dflash2_dir.empty();
    if (want_dflash2) {
        if (!load_dflash2(opts_.dflash2_dir)) {
            return false;
        }
        if (opts_.draft_lm_w4 && lm_head_.fmt != WeightFormat::SQ4A_G32) {
            lm_head_draft_ = repack_tensor_to_gpu(out_w_src, weight_pool_, true);
        }
    } else if (cfg_.num_mtp_layers > 0 && opts_.mtp_draft_k != 0 && gguf_.find_tensor("blk.40.nextn.eh_proj.weight")) {
        int mtp_il = cfg_.num_layers; // 40
        std::string p = "blk." + std::to_string(mtp_il) + ".";
        mtp_.available    = true;
        mtp_.enorm        = upload_f32_vector(gguf_.require_tensor(p + "nextn.enorm.weight"), weight_pool_);
        mtp_.hnorm        = upload_f32_vector(gguf_.require_tensor(p + "nextn.hnorm.weight"), weight_pool_);
        mtp_.eh_proj      = repack_tensor_to_gpu(gguf_.require_tensor(p + "nextn.eh_proj.weight"), weight_pool_, opts_.turbo_w4);
        mtp_.hc_head_norm = upload_f32_vector(gguf_.require_tensor(p + "nextn.hc_head_norm.weight"), weight_pool_);
        mtp_.hc_head_down = repack_tensor_to_gpu(gguf_.require_tensor(p + "nextn.hc_head_down.weight"), weight_pool_, opts_.turbo_w4);
        mtp_.hc_head_up   = repack_tensor_to_gpu(gguf_.require_tensor(p + "nextn.hc_head_up.weight"), weight_pool_, opts_.turbo_w4);
        load_layer_weights(mtp_il, mtp_.layer);

        if (opts_.draft_lm_w4 && lm_head_.fmt != WeightFormat::SQ4A_G32) {
            lm_head_draft_ = repack_tensor_to_gpu(out_w_src, weight_pool_, true);
        }
    }

    // Free temporary pinned repacking staging buffer immediately after weight upload
    release_repack_staging();

    if (opts.warm_embeddings) {
        warm_embeddings(*tok_embd_src_);
        if (ple_embd_src_) warm_embeddings(*ple_embd_src_);
    }
    allocate_caches_and_scratch();
    init_draft_vocab();
    reset_state();

    double elapsed_s = (now_ms() - t0) / 1000.0;
    const char* spec_str = dflash_.available ? "DFlash2" : (mtp_.available ? "MTP (blk.40)" : "OFF");
    printf("[strix-qwen4] Ready in %.2f s | GPU Weights: %.2f GB | KV Pool: %.2f GB | State Arena: %.1f MB | Scratch Arena: %.1f MB | PrefixCache: %.1f GB | MaxCtx: %d | Spec: %s%s",
           elapsed_s,
           weight_pool_.total_allocated() / 1e9,
           kv_pool_.total_allocated() / 1e9,
           cache_arena_.used() / 1e6,
           scratch_arena_.used() / 1e6,
           opts_.cache_ram_mb / 1024.0,
           cfg_.max_context,
           spec_str,
           (lm_head_draft_.fmt == WeightFormat::SQ4A_G32) ? " + W4 Draft Head" : "");
    if (d_draft_vocab_ids_) {
        printf(" (DraftVocab=%d+%dctx)", draft_vocab_base_n_, draft_vocab_ctx_max_);
    }
    printf("\n");
    return true;
}

void Qwen4Engine::init_draft_vocab() {
    draft_vocab_base_n_ = 0;
    draft_vocab_active_n_ = 0;
    d_draft_vocab_ids_ = nullptr;
    if ((!dflash_.available && !mtp_.available) || opts_.draft_vocab <= 0 || opts_.draft_vocab >= cfg_.vocab_size) {
        return;
    }
    const int32_t V = cfg_.vocab_size;
    const int32_t base_target = std::min(opts_.draft_vocab, V - draft_vocab_ctx_max_);
    draft_vocab_in_base_.assign(V, 0);
    draft_vocab_ids_.clear();
    draft_vocab_ids_.reserve(base_target + draft_vocab_ctx_max_);

    // 1. Always include Qwen4 control / special tokens (EOS, im_end, think, tool_call, etc.)
    const int32_t sp_lo = std::min(248040, V);
    const int32_t sp_hi = std::min(248168, V);
    for (int32_t id = sp_lo; id < sp_hi; ++id) {
        draft_vocab_in_base_[id] = 1;
        draft_vocab_ids_.push_back(id);
    }
    // 2. Fill remaining base slots with lowest BPE merge IDs (highest corpus frequency in Byte-Level BPE!)
    for (int32_t id = 0; id < V && (int32_t)draft_vocab_ids_.size() < base_target; ++id) {
        if (!draft_vocab_in_base_[id]) {
            draft_vocab_in_base_[id] = 1;
            draft_vocab_ids_.push_back(id);
        }
    }
    std::sort(draft_vocab_ids_.begin(), draft_vocab_ids_.end());
    draft_vocab_base_n_   = (int32_t)draft_vocab_ids_.size();
    draft_vocab_active_n_ = draft_vocab_base_n_;
    draft_vocab_ids_.resize(draft_vocab_base_n_ + draft_vocab_ctx_max_, 0);
    draft_vocab_ctx_slot_.assign(V, -1);

    size_t max_bytes = (size_t)(draft_vocab_base_n_ + draft_vocab_ctx_max_) * sizeof(int32_t);
    d_draft_vocab_ids_ = static_cast<int32_t*>(weight_pool_.alloc(max_bytes));
    // Copy full padded buffer (0-padded tail) so fixed-size HIP Graph capture is 100% safe!
    gpu_memcpy_h2d(d_draft_vocab_ids_, draft_vocab_ids_.data(), max_bytes);
}

void Qwen4Engine::note_draft_vocab_tokens(const int32_t* ids, int32_t count) {
    if (!d_draft_vocab_ids_ || count <= 0) return;
    int32_t first_dirty = -1, last_dirty = -1;
    // Scan from tail if huge prompt so the most recent context tokens always stay resident
    int32_t start = std::max(0, count - draft_vocab_ctx_max_ * 4);
    for (int32_t i = start; i < count; ++i) {
        int32_t tok = ids[i];
        if (tok < 0 || tok >= cfg_.vocab_size) continue;
        if (draft_vocab_in_base_[tok]) continue;
        if (draft_vocab_ctx_slot_[tok] >= 0) continue;

        int32_t slot = draft_vocab_ctx_cur_;
        draft_vocab_ctx_cur_ = (draft_vocab_ctx_cur_ + 1) % draft_vocab_ctx_max_;
        int32_t abs_idx = draft_vocab_base_n_ + slot;
        if (abs_idx < draft_vocab_active_n_) {
            int32_t evicted = draft_vocab_ids_[abs_idx];
            if (evicted >= 0 && evicted < cfg_.vocab_size) draft_vocab_ctx_slot_[evicted] = -1;
        } else {
            draft_vocab_active_n_ = abs_idx + 1;
        }
        draft_vocab_ids_[abs_idx] = tok;
        draft_vocab_ctx_slot_[tok] = (int16_t)slot;
        if (first_dirty < 0 || slot < first_dirty) first_dirty = slot;
        if (slot > last_dirty) last_dirty = slot;
    }
    if (first_dirty >= 0) {
        int32_t n_up = last_dirty - first_dirty + 1;
        HIP_CHECK(hipMemcpyAsync(
            d_draft_vocab_ids_ + draft_vocab_base_n_ + first_dirty,
            draft_vocab_ids_.data() + draft_vocab_base_n_ + first_dirty,
            (size_t)n_up * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    }
}

bool Qwen4Engine::load_dflash2(const std::string& dir_path) {
    std::string cfg_path = dir_path + "/config.json";
    std::string st_path  = dir_path + "/model.safetensors";

    if (!parse_dflash2_config_json(cfg_path, dflash_.cfg)) return false;
    SafetensorsFile sf;
    if (!sf.open(st_path)) return false;

    const auto& dc = dflash_.cfg;
    if (dc.hidden_size != cfg_.hidden_size || dc.vocab_size != cfg_.vocab_size) {
        fprintf(stderr, "[dflash2] Dimension mismatch: draft H=%d V=%d vs target H=%d V=%d\n",
                dc.hidden_size, dc.vocab_size, cfg_.hidden_size, cfg_.vocab_size);
        return false;
    }

    WeightFormat wfmt = WeightFormat::SQ8_G32;
    if (opts_.dflash2_quant == "sq4" || opts_.dflash2_quant == "w4") wfmt = WeightFormat::SQ4A_G32;
    else if (opts_.dflash2_quant == "f16" || opts_.dflash2_quant == "fp16") wfmt = WeightFormat::F16;

    int32_t blk = (opts_.dflash2_block > 0) ? opts_.dflash2_block
                : ((opts_.dflash2_block < 0) ? std::min(6, dc.block_size) : dc.block_size);
    if (blk < 2) blk = 2;
    if (blk > dc.block_size) blk = dc.block_size;
    dflash_.active_block = blk;

    for (int i = 0; i < 64; ++i) dflash_.tap_slot_for_layer[i] = -1;
    for (size_t k = 0; k < dc.target_layer_ids.size(); ++k) {
        int32_t tap_layer = dc.target_layer_ids[k] + 1;
        if (tap_layer < 1 || tap_layer >= cfg_.num_layers) {
            fprintf(stderr, "[dflash2] Unsupported target_layer_id %d (needs 0..%d)\n",
                    dc.target_layer_ids[k], cfg_.num_layers - 2);
            return false;
        }
        dflash_.tap_slot_for_layer[tap_layer] = (int32_t)k;
    }

    auto load_mat = [&](const std::string& name, WeightFormat fmt) -> WeightMatrix {
        const auto& t = sf.require(name);
        if (t.dtype != "BF16" || t.shape.size() != 2) {
            fprintf(stderr, "[dflash2] Unexpected tensor %s (%s, ndim=%zu)\n",
                    name.c_str(), t.dtype.c_str(), t.shape.size());
            std::abort();
        }
        return repack_bf16_to_gpu(reinterpret_cast<const uint16_t*>(t.data),
                                  (int32_t)t.shape[0], (int32_t)t.shape[1], weight_pool_, fmt);
    };
    auto load_f32 = [&](const std::string& name) -> float* {
        const auto& t = sf.require(name);
        size_t ne = t.nbytes / 2;
        return upload_bf16_as_f32(reinterpret_cast<const uint16_t*>(t.data), ne, weight_pool_);
    };

    size_t bytes_before = weight_pool_.total_allocated();

    dflash_.fc          = load_mat("fc.weight", wfmt);
    dflash_.hidden_norm = load_f32("hidden_norm.weight");
    dflash_.norm        = load_f32("norm.weight");

    dflash_.layers.resize(dc.num_layers);
    for (int l = 0; l < dc.num_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = dflash_.layers[l];
        lw.input_layernorm          = load_f32(p + "input_layernorm.weight");
        lw.post_attention_layernorm = load_f32(p + "post_attention_layernorm.weight");
        lw.attn_conv_base           = load_f32(p + "attention_conv.base_kernel");
        lw.attn_conv_proj           = load_mat(p + "attention_conv.kernel_projection.weight", wfmt);
        lw.mlp_conv_base            = load_f32(p + "mlp_conv.base_kernel");
        lw.mlp_conv_proj            = load_mat(p + "mlp_conv.kernel_projection.weight", wfmt);
        lw.q_proj                   = load_mat(p + "self_attn.q_proj.weight", wfmt);
        lw.k_proj                   = load_mat(p + "self_attn.k_proj.weight", wfmt);
        lw.v_proj                   = load_mat(p + "self_attn.v_proj.weight", wfmt);
        lw.o_proj                   = load_mat(p + "self_attn.o_proj.weight", wfmt);
        lw.q_norm                   = load_f32(p + "self_attn.q_norm.weight");
        lw.k_norm                   = load_f32(p + "self_attn.k_norm.weight");
        lw.gate_proj                = load_mat(p + "mlp.gate_proj.weight", wfmt);
        lw.up_proj                  = load_mat(p + "mlp.up_proj.weight", wfmt);
        lw.down_proj                = load_mat(p + "mlp.down_proj.weight", wfmt);
    }

    // Keep selector projection in SQ8/F16 (tiny 0.5 MB) and codebooks in EXACT BF16 (254 MB, 60 KB read/step!)
    dflash_.sel_hidden_proj = load_mat("candidate_selector.hidden_projection.weight",
                                       (wfmt == WeightFormat::F16) ? WeightFormat::F16 : WeightFormat::SQ8_G32);
    const auto& pred_t = sf.require("candidate_selector.predecessor_codebook");
    const auto& succ_t = sf.require("candidate_selector.successor_codebook");
    dflash_.pred_codebook = static_cast<uint16_t*>(upload_raw_to_gpu(pred_t.data, pred_t.nbytes, weight_pool_));
    dflash_.succ_codebook = static_cast<uint16_t*>(upload_raw_to_gpu(succ_t.data, succ_t.nbytes, weight_pool_));

    // Pre-cache constant <|MASK|> embeddings in WeightPool (survives reset_state!)
    int32_t max_d1 = dc.block_size - 1;
    std::vector<int32_t> mask_ids(max_d1, dc.mask_token_id);
    std::vector<float>   h_mask((size_t)max_d1 * cfg_.hidden_size);
    gather_token_embeddings(mask_ids.data(), max_d1, h_mask.data());
    df_cache_.mask_emb_dev = static_cast<float*>(upload_raw_to_gpu(h_mask.data(), h_mask.size() * sizeof(float), weight_pool_));

    dflash_.available = true;
    size_t df_bytes = weight_pool_.total_allocated() - bytes_before;
    printf("[dflash2] Loaded %d-layer DFlash2 (%s, block=%d, window=%d, causal=%d, taps=[",
           dc.num_layers, weight_format_name(wfmt), dflash_.active_block, dc.sliding_window, (int)dc.is_causal);
    for (size_t k = 0; k < dc.target_layer_ids.size(); ++k) {
        printf("%s%d", k ? "," : "", dc.target_layer_ids[k]);
    }
    printf("], GPU=%.1f MB)\n", df_bytes / 1e6);
    return true;
}

void Qwen4Engine::allocate_caches_and_scratch() {
    const int32_t max_ctx = cfg_.max_context;
    const int32_t max_b   = std::min(opts_.max_batch, max_ctx);
    opts_.max_batch       = max_b;
    const int32_t max_v   = std::max(8, opts_.mtp_draft_k + 2);
    const int32_t H       = cfg_.hidden_size;
    const int32_t hc_dim  = cfg_.hc_dim();
    const int32_t I       = cfg_.moe_inter_size;
    const int32_t max_blk = max_ctx / cfg_.idx_compress;

    // 1. Small Zero-Resettable Recurrent State Arena (30 GDN layers + PLE + optional DFlash2 ring)
    //    Large QSA KV caches live in kv_pool_ (<= 1.07 GB BOs) so 1M context fits cleanly & reset_state() is < 0.3 ms!
    int32_t n_gdn_layers = 0;
    for (int il = 0; il < cfg_.num_layers; ++il) {
        if (layers_[il].is_recurrent) n_gdn_layers++;
    }
    size_t gdn_per_layer = (size_t)2 * 524288 * 4 + (size_t)2 * 8192 * 3 * 4
                         + (size_t)max_v * (12288 + 2048 + 4096 + 64) * 4 + (1ULL << 20);
    size_t df_cache_bytes = 0;
    if (dflash_.available) {
        int32_t rc = 1;
        while (rc < dflash_.cfg.sliding_window + dflash_.cfg.block_size + 16) rc <<= 1;
        df_cache_.ring_cap = rc; // 4096 for window=2048
        df_cache_bytes = (size_t)dflash_.cfg.num_layers * 2 * rc * dflash_.cfg.num_kv_heads * dflash_.cfg.head_dim * sizeof(__half) + (4ULL << 20);
    }
    size_t cache_cap = (size_t)(n_gdn_layers + 1) * gdn_per_layer + df_cache_bytes + (16ULL << 20);
    cache_arena_.init(cache_cap, "recurrent_state_cache");

    caches_.resize(cfg_.num_layers);
    for (int il = 0; il < cfg_.num_layers; ++il) {
        auto& c = caches_[il];
        c.is_recurrent = layers_[il].is_recurrent;
        if (c.is_recurrent) {
            c.gdn_state_comm  = (float*)cache_arena_.alloc(524288 * sizeof(float));
            c.gdn_state_tent  = (float*)cache_arena_.alloc(524288 * sizeof(float));
            c.conv_state_comm = (float*)cache_arena_.alloc(8192 * 3 * sizeof(float));
            c.conv_state_tent = (float*)cache_arena_.alloc(8192 * 3 * sizeof(float));
            c.replay_qkvz     = (float*)cache_arena_.alloc((size_t)max_v * 12288 * sizeof(float));
            c.replay_k        = (float*)cache_arena_.alloc((size_t)max_v * cfg_.gdn_k_dim() * sizeof(float));
            c.replay_v        = (float*)cache_arena_.alloc((size_t)max_v * cfg_.gdn_v_dim() * sizeof(float));
            c.replay_beta     = (float*)cache_arena_.alloc((size_t)max_v * cfg_.gdn_num_v_heads * sizeof(float));
            c.replay_decay    = (float*)cache_arena_.alloc((size_t)max_v * cfg_.gdn_num_v_heads * sizeof(float));
        } else {
            c.k_cache    = (__half*)kv_pool_.alloc((size_t)max_ctx * cfg_.num_kv_heads * cfg_.head_dim * sizeof(__half));
            c.v_cache    = (__half*)kv_pool_.alloc((size_t)max_ctx * cfg_.num_kv_heads * cfg_.head_dim * sizeof(__half));
            c.idx_k_raw  = (__half*)kv_pool_.alloc((size_t)max_ctx * cfg_.idx_head_dim * sizeof(__half));
            c.idx_k_pool = (__half*)kv_pool_.alloc((size_t)max_blk * cfg_.idx_head_dim * sizeof(__half));
        }
    }
    if (mtp_.available) {
        mtp_cache_.is_recurrent = false;
        mtp_cache_.k_cache    = (__half*)kv_pool_.alloc((size_t)max_ctx * cfg_.num_kv_heads * cfg_.head_dim * sizeof(__half));
        mtp_cache_.v_cache    = (__half*)kv_pool_.alloc((size_t)max_ctx * cfg_.num_kv_heads * cfg_.head_dim * sizeof(__half));
        mtp_cache_.idx_k_raw  = (__half*)kv_pool_.alloc((size_t)max_ctx * cfg_.idx_head_dim * sizeof(__half));
        mtp_cache_.idx_k_pool = (__half*)kv_pool_.alloc((size_t)max_blk * cfg_.idx_head_dim * sizeof(__half));
    }
    if (dflash_.available) {
        const auto& dc = dflash_.cfg;
        const size_t ring_bytes = (size_t)df_cache_.ring_cap * dc.num_kv_heads * dc.head_dim * sizeof(__half);
        df_cache_.k_rings.resize(dc.num_layers);
        df_cache_.v_rings.resize(dc.num_layers);
        for (int l = 0; l < dc.num_layers; ++l) {
            df_cache_.k_rings[l] = (__half*)cache_arena_.alloc(ring_bytes);
            df_cache_.v_rings[l] = (__half*)cache_arena_.alloc(ring_bytes);
        }
    }
    ple_conv_comm_ = (float*)cache_arena_.alloc((size_t)hc_dim * 9 * sizeof(float));
    ple_conv_tent_ = (float*)cache_arena_.alloc((size_t)hc_dim * 9 * sizeof(float));
    ple_replay_in_ = (float*)cache_arena_.alloc((size_t)max_v * hc_dim * sizeof(float));

    // Prebuild 2 parity-indexed GDN descriptor tables in GPU memory for 1-launch batched commit
    // + 2 cached host pointer lists for zero-alloc prefix cache save/restore!
    n_gdn_layers_ = n_gdn_layers;
    gdn_ptrs_by_parity_[0].clear();
    gdn_ptrs_by_parity_[1].clear();
    gdn_ptrs_by_parity_[0].reserve(n_gdn_layers);
    gdn_ptrs_by_parity_[1].reserve(n_gdn_layers);
    std::vector<GdnReplayLayerDesc> h_desc0, h_desc1;
    h_desc0.reserve(n_gdn_layers);
    h_desc1.reserve(n_gdn_layers);
    for (int il = 0; il < cfg_.num_layers; ++il) {
        const auto& c = caches_[il];
        if (!c.is_recurrent) continue;
        gdn_ptrs_by_parity_[0].push_back({c.gdn_state_comm, c.conv_state_comm});
        gdn_ptrs_by_parity_[1].push_back({c.gdn_state_tent, c.conv_state_tent});
        GdnReplayLayerDesc d0{};
        d0.replay_k     = c.replay_k;
        d0.replay_v     = c.replay_v;
        d0.replay_beta  = c.replay_beta;
        d0.replay_decay = c.replay_decay;
        d0.replay_qkvz  = c.replay_qkvz;
        d0.gdn_state    = c.gdn_state_comm;
        d0.conv_state   = c.conv_state_comm;
        h_desc0.push_back(d0);
        GdnReplayLayerDesc d1 = d0;
        d1.gdn_state  = c.gdn_state_tent;
        d1.conv_state = c.conv_state_tent;
        h_desc1.push_back(d1);
    }
    if (n_gdn_layers > 0) {
        size_t desc_bytes = (size_t)n_gdn_layers * sizeof(GdnReplayLayerDesc);
        d_gdn_replay_desc_[0] = static_cast<GdnReplayLayerDesc*>(weight_pool_.alloc(desc_bytes, 256));
        d_gdn_replay_desc_[1] = static_cast<GdnReplayLayerDesc*>(weight_pool_.alloc(desc_bytes, 256));
        gpu_memcpy_h2d(d_gdn_replay_desc_[0], h_desc0.data(), desc_bytes);
        gpu_memcpy_h2d(d_gdn_replay_desc_[1], h_desc1.data(), desc_bytes);
    }

    // 2. Lifetime-Aliased MALL-Hot GPU Activation Scratch Arena (2-pass exact sizing!)
    //    Carves persistent buffers once, then overlays the 6 mutually exclusive sublayer
    //    branches (HC fallback, PLE, GDN+WY, QSA+SplitKV, MoE+PrefillWS, MTP eh_cat)
    //    and absorbs ALL previously lazy static hipMalloc workspaces (0 cold-start stalls!).
    const int32_t top_k = cfg_.num_experts_tok;
    const int32_t q8_512_rows = std::max(max_b, max_v * (top_k + 1));
    const int32_t idx_score_rows = std::min(max_b, QSA_IDX_SCORE_STRIP);
    const int32_t moe_cap_pairs = std::max(4096, max_b * top_k);
    const int32_t moe_cap_tiles = std::max(1024, (moe_cap_pairs + 15) / 16 + cfg_.num_experts);
    const size_t  moe_s_floats  = std::max((size_t)max_v * (top_k + 1) * std::max(I, H), (size_t)max_b * 2 * I);

    PreallocGdnWyWs      gdn_ws{};
    PreallocQsaSplitWs   qsa_ws{};
    PreallocMoeWs        moe_ws{};
    PreallocDFlash2AttnWs df2_ws{};

    auto layout_scratch = [&](bool commit) -> size_t {
        size_t cursor = 0;
        size_t peak   = 0;
        uint8_t* base = commit ? static_cast<uint8_t*>(scratch_arena_.base()) : nullptr;

        auto alloc_b = [&](size_t bytes, size_t align = 256) -> void* {
            size_t off = (cursor + align - 1) & ~(align - 1);
            cursor = off + bytes;
            if (cursor > peak) peak = cursor;
            return commit ? static_cast<void*>(base + off) : nullptr;
        };
        auto alloc_q8 = [&](int32_t max_rows, int32_t K) -> ActQ8 {
            ActQ8 a;
            a.M = max_rows;
            a.K = K;
            int32_t ng = K >> 5;
            a.qs    = static_cast<int8_t*>  (alloc_b((size_t)max_rows * K));
            a.d     = static_cast<uint16_t*>(alloc_b((size_t)max_rows * ng * 2));
            a.sum16 = static_cast<uint32_t*>(alloc_b((size_t)max_rows * ng * 4));
            return a;
        };

        // --- A. Persistent scratch (live across sublayers / forward steps) ---
        buf_res_hc_           = (float*)  alloc_b((size_t)max_b * hc_dim * 4);
        buf_inject_           = (float*)  alloc_b((size_t)max_b * cfg_.hc_count * 4);
        buf_mixed_            = (float*)  alloc_b((size_t)max_b * H * 4);
        buf_sub_out_          = (float*)  alloc_b((size_t)max_b * H * 4);
        buf_h_backbone_       = (float*)  alloc_b((size_t)max_b * hc_dim * 4);
        buf_h_last_committed_ = (float*)  alloc_b((size_t)hc_dim * 4);
        buf_h_mtp_a_          = (float*)  alloc_b((size_t)max_v * hc_dim * 4);
        buf_h_mtp_b_          = (float*)  alloc_b((size_t)max_v * hc_dim * 4);
        d_pos_                = (int32_t*)alloc_b(sizeof(int32_t));
        buf_mtp_h_in_         = (float*)  alloc_b((size_t)hc_dim * 4);
        buf_mtp_h_out_        = (float*)  alloc_b((size_t)hc_dim * 4);
        buf_logits_           = (float*)  alloc_b((size_t)max_v * cfg_.vocab_size * 4);
        buf_argmax_v_         = (float*)  alloc_b((size_t)max_v * 256 * 4);
        buf_argmax_i_         = (int32_t*)alloc_b((size_t)max_v * 128 * 4);
        buf_topk_v_           = (float*)  alloc_b((size_t)max_v * TOPK_STAGE1_BLOCKS * TOPK_MAX_K * 4);
        buf_topk_i_           = (int32_t*)alloc_b((size_t)max_v * TOPK_STAGE1_BLOCKS * TOPK_MAX_K * 4);
        buf_moe_ids_          = (int32_t*)alloc_b((size_t)max_b * top_k * 4);
        buf_moe_weights_      = (float*)  alloc_b((size_t)max_b * top_k * 4);
        buf_shexp_gate_       = (float*)  alloc_b((size_t)max_b * 4);

        // Preallocated MoE router + dedup table (persistent across router -> decode/prefill)
        moe_ws.dedup_table       = alloc_b(4224, 256);
        moe_ws.cap_router_floats = (size_t)max_b * cfg_.num_experts;
        moe_ws.router_logits     = (float*)alloc_b(moe_ws.cap_router_floats * sizeof(float));

        q8_8192_ = alloc_q8(max_b, hc_dim);
        q8_4096_ = alloc_q8(max_b * cfg_.hc_count, 4096);
        q8_2048_ = alloc_q8(max_b, H);
        q8_512_  = alloc_q8(q8_512_rows, I);
        q8_256_  = alloc_q8(max_b, cfg_.hc_lowrank);

        if (dflash_.available) {
            const auto& dc = dflash_.cfg;
            const int32_t n_taps = (int32_t)dc.target_layer_ids.size();
            const int32_t tap_dim = n_taps * H;
            const int32_t B_max = dc.block_size;
            const int32_t n_chunks = (cfg_.vocab_size + 1023) / 1024;
            buf_df_taps_       = (float*)  alloc_b((size_t)max_b * tap_dim * 4);
            buf_df_ctx_        = (float*)  alloc_b((size_t)max_b * H * 4);
            buf_df_x_          = (float*)  alloc_b((size_t)B_max * H * 4);
            buf_df_xn_         = (float*)  alloc_b((size_t)B_max * H * 4);
            buf_df_conv_delta_ = (float*)  alloc_b((size_t)B_max * (4 * (H / dc.conv_group_size)) * 4);
            buf_df_conv_in_    = (float*)  alloc_b((size_t)B_max * H * 4);
            buf_df_q_          = (float*)  alloc_b((size_t)B_max * (dc.num_q_heads * dc.head_dim) * 4);
            buf_df_q_prep_     = (float*)  alloc_b((size_t)B_max * (dc.num_q_heads * dc.head_dim) * 4);
            buf_df_k_          = (float*)  alloc_b((size_t)max_b * (dc.num_kv_heads * dc.head_dim) * 4);
            buf_df_v_          = (float*)  alloc_b((size_t)max_b * (dc.num_kv_heads * dc.head_dim) * 4);
            buf_df_gate_       = (float*)  alloc_b((size_t)B_max * dc.intermediate_size * 4);
            buf_df_up_         = (float*)  alloc_b((size_t)B_max * dc.intermediate_size * 4);
            buf_df_mlp_in_     = (float*)  alloc_b((size_t)B_max * dc.intermediate_size * 4);
            buf_df_sel_h_      = (float*)  alloc_b((size_t)B_max * dc.selector_rank * 4);
            buf_df_topk_cv_    = (float*)  alloc_b((size_t)B_max * n_chunks * dc.selector_top_k * 4);
            buf_df_topk_ci_    = (int32_t*)alloc_b((size_t)B_max * n_chunks * dc.selector_top_k * 4);
            buf_df_cand_v_     = (float*)  alloc_b((size_t)B_max * dc.selector_top_k * 4);
            buf_df_cand_i_     = (int32_t*)alloc_b((size_t)B_max * dc.selector_top_k * 4);
            q8_10240_          = alloc_q8(max_b, tap_dim);
            q8_6144_           = alloc_q8(B_max, dc.intermediate_size);
            df2_ws.part_o      = (float*)alloc_b((size_t)PreallocDFlash2AttnWs::MAX_SPLITS * 8 * 16 * 128 * sizeof(float));
            df2_ws.part_m      = (float*)alloc_b((size_t)PreallocDFlash2AttnWs::MAX_SPLITS * 8 * 16 * sizeof(float));
            df2_ws.part_l      = (float*)alloc_b((size_t)PreallocDFlash2AttnWs::MAX_SPLITS * 8 * 16 * sizeof(float));
        }

        // --- B. Mutually Exclusive Sublayer Overlay Branches ---
        const size_t overlay_base = (cursor + 255) & ~size_t(255);

        // Branch 1: HC mix + up-projection fallback (dead during PLE, GDN, QSA, MoE, MTP eh_proj!)
        cursor = overlay_base;
        buf_xn_        = (float*)alloc_b((size_t)max_b * hc_dim * 4);
        buf_lo_inject_ = (float*)alloc_b((size_t)max_b * (cfg_.hc_lowrank + cfg_.hc_count) * 4);
        buf_gate_hc_   = (float*)alloc_b((size_t)max_b * hc_dim * 4);

        // Branch 2: PLE / Engram (Layer 1 pre-attention)
        cursor = overlay_base;
        buf_ple_key_     = (float*)alloc_b((size_t)max_b * hc_dim * 4);
        buf_ple_val_     = (float*)alloc_b((size_t)max_b * H * 4);
        buf_ple_conv_in_ = (float*)alloc_b((size_t)max_b * hc_dim * 4);

        // Branch 3: GDN Token Mixer (q/k/v/z/beta/decay shared; {qkvz, ba} aliased with {attn_out, WY ws})
        cursor = overlay_base;
        buf_gdn_q_     = (float*)alloc_b((size_t)max_b * cfg_.gdn_k_dim() * 4);
        buf_gdn_k_     = (float*)alloc_b((size_t)max_b * cfg_.gdn_k_dim() * 4);
        buf_gdn_v_     = (float*)alloc_b((size_t)max_b * cfg_.gdn_v_dim() * 4);
        buf_gdn_z_     = (float*)alloc_b((size_t)max_b * cfg_.gdn_v_dim() * 4);
        buf_gdn_beta_  = (float*)alloc_b((size_t)max_b * cfg_.gdn_num_v_heads * 4);
        buf_gdn_decay_ = (float*)alloc_b((size_t)max_b * cfg_.gdn_num_v_heads * 4);
        const size_t gdn_sub_base = (cursor + 255) & ~size_t(255);
        // 3a: pre_conv_norm inputs
        cursor = gdn_sub_base;
        buf_qkvz_ = (float*)alloc_b((size_t)max_b * 12288 * 4);
        buf_ba_   = (float*)alloc_b((size_t)max_b * 64 * 4);
        // 3b: recurrence + WY prefill workspace + ssm_out input
        cursor = gdn_sub_base;
        buf_attn_out_ = (float*)alloc_b((size_t)max_b * 4096 * 4);
        {
            constexpr size_t mat_bytes = (size_t)PreallocGdnWyWs::MAX_CHUNKS * 32 * 32 * 128 * sizeof(uint16_t);
            constexpr size_t m_bytes   = (size_t)PreallocGdnWyWs::MAX_CHUNKS * 32 * 32 * 32 * sizeof(uint16_t);
            constexpr size_t d_bytes   = (size_t)PreallocGdnWyWs::MAX_CHUNKS * 32 * sizeof(float);
            gdn_ws.W       = alloc_b(mat_bytes);
            gdn_ws.U0      = alloc_b(mat_bytes);
            gdn_ws.Qs      = alloc_b(mat_bytes);
            gdn_ws.Kt      = alloc_b(mat_bytes);
            gdn_ws.Mcausal = alloc_b(m_bytes);
            gdn_ws.cdecay  = (float*)alloc_b(d_bytes);
        }

        // Branch 4: QSA Full Attention + Incremental Indexer
        cursor = overlay_base;
        buf_qsa_q_    = (float*)alloc_b((size_t)max_b * 4096 * 4);
        buf_qsa_gate_ = (float*)alloc_b((size_t)max_b * 4096 * 4);
        buf_idx_q_    = (float*)alloc_b((size_t)max_b * 512 * 4);
        const size_t qsa_sub_base = (cursor + 255) & ~size_t(255);
        // 4a: prep_and_pool inputs
        cursor = qsa_sub_base;
        buf_qsa_qgate_ = (float*)alloc_b((size_t)max_b * 8192 * 4);
        buf_qsa_k_     = (float*)alloc_b((size_t)max_b * 512 * 4);
        buf_qsa_v_     = (float*)alloc_b((size_t)max_b * 512 * 4);
        buf_idx_q_raw_ = (float*)alloc_b((size_t)max_b * 512 * 4);
        buf_idx_k_     = (float*)alloc_b((size_t)max_b * 128 * 4);
        // 4b: indexer select -> flash attn -> attn_output
        cursor = qsa_sub_base;
        buf_idx_sel_  = (int32_t*)alloc_b((size_t)max_b * 512 * 4);
        buf_idx_nsel_ = (int32_t*)alloc_b((size_t)max_b * 4);
        const size_t qsa_sub4b_base = (cursor + 255) & ~size_t(255);
        // 4b1: strip-mined block_scores (dead after launch_qsa_indexer_select)
        cursor = qsa_sub4b_base;
        buf_idx_scores_ = (float*)alloc_b((size_t)idx_score_rows * max_blk * 4);
        // 4b2: flash_attn split-KV workspace + attn_output input
        cursor = qsa_sub4b_base;
        buf_qsa_attn_out_ = (float*)alloc_b((size_t)max_b * 4096 * 4);
        qsa_ws.part_o     = (float*)alloc_b((size_t)PreallocQsaSplitWs::MAX_TOTAL_SPLITS * 16 * 256 * sizeof(float));
        qsa_ws.part_m     = (float*)alloc_b((size_t)PreallocQsaSplitWs::MAX_TOTAL_SPLITS * 16 * sizeof(float));
        qsa_ws.part_l     = (float*)alloc_b((size_t)PreallocQsaSplitWs::MAX_TOTAL_SPLITS * 16 * sizeof(float));

        // Branch 5: MoE Decode / Grouped Prefill Workspace
        // The fused combine reads all MoE slots while writing the first
        // eight rows of buf_xn_ at overlay_base. Keep those lifetimes disjoint.
        cursor = overlay_base + (size_t)8 * hc_dim * sizeof(float);
        buf_moe_scratch_   = (float*)alloc_b(moe_s_floats * sizeof(float));
        moe_ws.cap_pairs   = moe_cap_pairs;
        moe_ws.cap_tiles   = moe_cap_tiles;
        moe_ws.cap_H       = std::max(2048, H);
        moe_ws.tile_meta   = (int32_t*)alloc_b((size_t)moe_cap_tiles * 3 * sizeof(int32_t));
        moe_ws.total_tiles = (int32_t*)alloc_b(sizeof(int32_t));
        moe_ws.sorted_tok  = (int32_t*)alloc_b((size_t)moe_cap_pairs * sizeof(int32_t));
        moe_ws.sorted_pair = (int32_t*)alloc_b((size_t)moe_cap_pairs * sizeof(int32_t));
        moe_ws.sorted_w    = (float*)  alloc_b((size_t)moe_cap_pairs * sizeof(float));
        moe_ws.h_qs        = (int8_t*) alloc_b((size_t)moe_cap_pairs * I);
        moe_ws.h_d         = alloc_b((size_t)moe_cap_pairs * (I >> 5) * sizeof(__half));
        moe_ws.h_sum16     = alloc_b((size_t)moe_cap_pairs * (I >> 5) * sizeof(__half2));
        moe_ws.partial_out = (float*)  alloc_b((size_t)moe_cap_pairs * moe_ws.cap_H * sizeof(float));

        // Branch 6: MTP eh_proj input prep (F32 fallback only)
        cursor = overlay_base;
        buf_eh_cat_ = (float*)alloc_b((size_t)max_b * cfg_.hc_count * (2 * H) * 4);

        return peak;
    };

    const size_t exact_scratch_bytes = layout_scratch(false);
    scratch_arena_.init(exact_scratch_bytes + 4096, "activation_scratch");
    const size_t used_scratch = layout_scratch(true);
    scratch_arena_.set_offset(used_scratch);

    // Register preallocated GPU workspaces (eliminates ALL 22 lazy static hipMalloc calls!)
    gdn_set_wy_workspace(&gdn_ws);
    qsa_set_split_workspace(&qsa_ws);
    moe_set_workspaces(&moe_ws);
    if (dflash_.available) {
        dflash2_set_attn_workspace(&df2_ws);
    }

    // Pre-reserve host scratch for large-batch prefill PLE n-gram window
    ple_win_scratch_.reserve((size_t)(cfg_.ple_ngram_size - 1) + max_b);

    // 3. Tiny Zero-Copy Pinned Staging Buffers (CPU <-> GPU with zero PCIe transfer!)
    zc_tok_emb_.alloc((size_t)max_b * H * sizeof(float));
    if (ple_embd_src_) {
        const size_t row = packed_ple() ? H / iq4_block_width * iq4_block_bytes : H * sizeof(float);
        zc_ple_emb_.alloc(max_b * row);
    }
    zc_argmax_ids_.alloc((size_t)max_v * sizeof(int32_t));
    zc_argmax_probs_.alloc((size_t)max_v * sizeof(float));
    zc_topk_vals_.alloc((size_t)max_v * TOPK_MAX_K * sizeof(float));
    zc_topk_ids_.alloc((size_t)max_v * TOPK_MAX_K * sizeof(int32_t));
    zc_seen_tokens_.alloc((size_t)cfg_.vocab_size * sizeof(uint8_t));
    zc_batch_toks_.alloc(16 * sizeof(int32_t));
    zc_pos_.alloc(16);

    // 4. Initialize SOTA Hybrid SSM (GDN+PLE) + QSA Radix Prefix Cache (lazy pinned allocation up to budget!)
    if (opts_.cache_ram_mb > 0) {
        std::vector<QsaLayerPtrs> qsa_ptrs;
        for (int il = 0; il < cfg_.num_layers; ++il) {
            if (!caches_[il].is_recurrent) {
                qsa_ptrs.push_back({caches_[il].k_cache, caches_[il].v_cache,
                                    caches_[il].idx_k_raw, caches_[il].idx_k_pool});
            }
        }
        if (mtp_.available) {
            qsa_ptrs.push_back({mtp_cache_.k_cache, mtp_cache_.v_cache,
                                mtp_cache_.idx_k_raw, mtp_cache_.idx_k_pool});
        }
        prefix_cache_.init(
            opts_.cache_ram_mb * (1024ULL * 1024ULL),
            qsa_ptrs, live_gdn_ptrs(), ple_conv_comm_, buf_h_last_committed_,
            cfg_.num_kv_heads * cfg_.head_dim, cfg_.idx_head_dim, cfg_.idx_compress, hc_dim);
    }
}

void Qwen4Engine::save_current_checkpoint(bool is_system_boundary) {
    if (!prefix_cache_.enabled() || committed_tokens_.empty()) return;
    if (mtp_.available && !has_last_h_committed_) return;
    prefix_cache_.save_checkpoint(committed_tokens_, is_system_boundary,
                                  live_gdn_ptrs(), ple_conv_comm_, stream_);
}

void Qwen4Engine::reset_state() {
    if (state_parity_ != 0) {
        for (auto& c : caches_) {
            if (c.is_recurrent) {
                std::swap(c.gdn_state_comm,  c.gdn_state_tent);
                std::swap(c.conv_state_comm, c.conv_state_tent);
            }
        }
        std::swap(ple_conv_comm_, ple_conv_tent_);
        state_parity_ = 0;
    }
    gpu_memset_zero(cache_arena_.base(), cache_arena_.used());
    ple_tok_history_.assign(cfg_.ple_ngram_size - 1, cfg_.ple_eos_token_id);
    committed_tokens_.clear();
    active_kv_tokens_.clear();
    active_mtp_valid_ = 0;
    has_last_h_committed_ = false;
    seq_pos_ = 0;
    mtp_pos_ = 0;
    df_cache_.min_valid_pos = 0;
    if (!draft_vocab_ctx_slot_.empty()) {
        for (int32_t i = draft_vocab_base_n_; i < draft_vocab_active_n_; ++i) {
            int32_t tok = draft_vocab_ids_[i];
            if (tok >= 0 && tok < cfg_.vocab_size) draft_vocab_ctx_slot_[tok] = -1;
        }
    }
    draft_vocab_ctx_cur_  = 0;
    draft_vocab_active_n_ = draft_vocab_base_n_;
}

// ============================================================================
// Zero-Copy Host Token Embedding Lookup (IQ4_NL -> pinned buffer)
// ============================================================================
void Qwen4Engine::gather_token_embeddings(const int32_t* tokens, int32_t M, float* dst_host) {
    const int32_t H = cfg_.hidden_size;
    const size_t  row_bytes = ggml_type_row_bytes(tok_embd_src_->type, (uint64_t)H);
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int32_t m = 0; m < M; ++m) {
        int32_t tid = std::max(0, std::min(tokens[m], cfg_.vocab_size - 1));
        dequant_gguf_row(tok_embd_src_->type, tok_embd_src_->data + (size_t)tid * row_bytes, dst_host + (size_t)m * H, H);
    }
}

// ============================================================================
// Zero-Copy Host 20B Engram (PLE) N-Gram Hash + IQ4_NL Gather
// Exact bit-for-bit match to Qwen4ExpTextNGramEmbedding (with EOS segment reset!)
// ============================================================================
bool Qwen4Engine::packed_ple() const {
    return ple_embd_src_ && ple_embd_src_->type == GgmlType::IQ4_NL &&
           cfg_.ple_head_dim == 128 && cfg_.ple_n_heads() * 128 == cfg_.hidden_size;
}

void Qwen4Engine::stage_ple(int32_t M) {
    if (packed_ple()) {
        launch_expand_iq4(static_cast<const uint8_t*>(zc_ple_emb_.dev_ptr), buf_mixed_,
                          M * cfg_.hidden_size, stream_);
    } else {
        HIP_CHECK(hipMemcpyAsync(buf_mixed_, zc_ple_emb_.host_ptr,
                                 (size_t)M * cfg_.hidden_size * sizeof(float), hipMemcpyHostToDevice, stream_));
    }
}

void Qwen4Engine::gather_ple_engram(const int32_t* tokens, int32_t M, int32_t history_len) {
    if (!ple_embd_src_ || M <= 0) return;
    const bool packed = packed_ple();
    const int32_t ctx_len = cfg_.ple_ngram_size - 1; // 2
    const int32_t eos_id  = cfg_.ple_eos_token_id;
    const int32_t h_per_n = cfg_.ple_heads_ngram;    // 8
    const int32_t hd      = cfg_.ple_head_dim;       // 128
    const int32_t n_heads = cfg_.ple_n_heads();      // 16
    const size_t  row_bytes = ggml_type_row_bytes(ple_embd_src_->type, (uint64_t)hd);

    const uint64_t m0 = cfg_.ple_multipliers[0];
    const uint64_t m1 = cfg_.ple_multipliers[1];
    const uint64_t m2 = cfg_.ple_multipliers[2];

    // Zero-alloc stack window on decode/verify (ctx_len + M <= 16), pre-reserved member vector on prefill!
    int32_t stack_win[16];
    int32_t* window = stack_win;
    const int32_t win_len = ctx_len + M;
    if (win_len > 16) {
        if ((int32_t)ple_win_scratch_.size() < win_len) ple_win_scratch_.resize(win_len);
        window = ple_win_scratch_.data();
    }
    for (int32_t i = 0; i < ctx_len; ++i) {
        int32_t idx = history_len - ctx_len + i;
        window[i] = (idx >= 0 && idx < (int32_t)ple_tok_history_.size()) ? ple_tok_history_[idx] : eos_id;
    }
    std::memcpy(window + ctx_len, tokens, (size_t)M * sizeof(int32_t));

    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int32_t m = 0; m < M; ++m) {
        int32_t p = ctx_len + m;
        int32_t s0 = window[p];
        int32_t s1 = (window[p - 1] == eos_id) ? eos_id : window[p - 1];
        int32_t s2 = (window[p - 1] == eos_id || window[p - 2] == eos_id) ? eos_id : window[p - 2];

        uint64_t mix2 = ((uint64_t)(uint32_t)s0 * m0) ^ ((uint64_t)(uint32_t)s1 * m1);
        uint64_t mix3 = mix2 ^ ((uint64_t)(uint32_t)s2 * m2);

        auto gather = [&](int head, int64_t index) {
            const uint8_t* src = ple_embd_src_->data + (size_t)index * row_bytes;
            const size_t row = (size_t)m * n_heads + head;
            if (packed) {
                constexpr size_t bytes = 128 / iq4_block_width * iq4_block_bytes;
                std::memcpy(static_cast<uint8_t*>(zc_ple_emb_.host_ptr) + row * bytes, src, bytes);
            } else {
                auto* dst = static_cast<float*>(zc_ple_emb_.host_ptr) + row * hd;
                dequant_gguf_row(ple_embd_src_->type, src, dst, hd);
            }
        };
        for (int32_t h = 0; h < h_per_n; ++h) {
            int64_t r2 = (int64_t)(mix2 % (uint64_t)cfg_.ple_head_vocab_sizes[h]) + cfg_.ple_head_offsets[h];
            gather(h, r2);

            int32_t h3 = h_per_n + h;
            int64_t r3 = (int64_t)(mix3 % (uint64_t)cfg_.ple_head_vocab_sizes[h3]) + cfg_.ple_head_offsets[h3];
            gather(h3, r3);
        }
    }
}

// ============================================================================
// Hyper-Connection Mix Sub-graph (used 82x per forward pass -> 2-3 kernels!)
// ============================================================================
void Qwen4Engine::run_hc_mix(
    const float* res_hc, const float* w_norm,
    const WeightMatrix& w_down, const WeightMatrix& w_up,
    bool has_inject, float* mixed_f32, ActQ8 mixed_q8, float* inject_scaled,
    int32_t M, bool skip_rmsnorm, bool fwht_out)
{
    const int32_t H      = cfg_.hidden_size;
    const int32_t hc_dim = cfg_.hc_dim();
    const bool fwht_down = (w_down.fmt == WeightFormat::SQ4H_G32);
    const bool fwht_up   = (w_up.fmt   == WeightFormat::SQ4H_G32);
    // 1. Grouped RMSNorm(res_hc) -> xn_f32 + q8_8192_ (skipped when fused into prior hc_combine!)
    if (!skip_rmsnorm) {
        launch_rmsnorm_q8(res_hc, w_norm, buf_xn_, q8_8192_, M, hc_dim, H, cfg_.rms_norm_eps, stream_, fwht_down);
    }
    // 2-3. Fused HC_DOWN_INJECT + scale(1/4) + SiLU + inject(2*sigmoid) + q8_256_
    if (!launch_hc_down_split_silu_q8(w_down, q8_8192_, buf_lo_inject_, inject_scaled, q8_256_,
                                      M, cfg_.hc_lowrank, cfg_.hc_count, has_inject, stream_)) {
        launch_linear(w_down, q8_8192_, buf_xn_, buf_lo_inject_, M, stream_);
        launch_hc_split_silu_q8(buf_lo_inject_, inject_scaled, q8_256_, M, cfg_.hc_lowrank, cfg_.hc_count, has_inject, stream_, fwht_up);
    }
    // 4-5. Fused 128-bit HalfWave/QuarterWave HC_UP + sigmoid(gate)*xn + 4-stream collapse + ActQ8
    if (!launch_hc_up_collapse_q8(w_up, q8_256_, buf_xn_, mixed_f32, mixed_q8, M, H, cfg_.hc_count, stream_, fwht_out)) {
        launch_linear(w_up, q8_256_, nullptr, buf_gate_hc_, M, stream_);
        launch_hc_gate_collapse_q8(buf_xn_, buf_gate_hc_, mixed_f32, mixed_q8, M, H, cfg_.hc_count, stream_, fwht_out);
    }
}

// ============================================================================
// Single Decoder Layer Execution (Backbone 0..39 OR MTP 40)
// ============================================================================
void Qwen4Engine::run_decoder_layer(
    int32_t layer_idx, const LayerWeights& lw, LayerCache& lc,
    float* res_hc, int32_t start_pos, int32_t M,
    bool commit_immediately, bool save_replay_bufs,
    const int32_t* start_pos_dev,
    bool capture_dflash_taps,
    bool attn_norm_ready,
    const float* next_hc_norm,
    bool next_hc_fwht)
{
    const int32_t H = cfg_.hidden_size;

    // 0. Optional PLE / Engram Injection (Layer 1 only! Modifies res_hc in-place!)
    //    Stage once into GPU-private buf_mixed_ so ple_key/ple_value (2560 WGs) hit MALL with zero Zen 5 L3 snooping!
    if (lw.has_ple) {
        stage_ple(M);
        const bool ple_needs_q8 = (lw.ple_key.fmt   != WeightFormat::F16 && lw.ple_key.fmt   != WeightFormat::F32)
                               || (lw.ple_value.fmt != WeightFormat::F16 && lw.ple_value.fmt != WeightFormat::F32);
        if (ple_needs_q8) {
            launch_quantize_act_q8(buf_mixed_, q8_2048_, M, H, stream_);
        }
        launch_linear(lw.ple_key,   q8_2048_, buf_mixed_, buf_ple_key_, M, stream_);
        launch_linear(lw.ple_value, q8_2048_, buf_mixed_, buf_ple_val_, M, stream_);

        float* ple_st_out = commit_immediately ? ple_conv_comm_ : ple_conv_tent_;
        float* conv_in_dst = save_replay_bufs ? ple_replay_in_ : buf_ple_conv_in_;
        launch_ple_gate_and_conv(
            res_hc, buf_ple_key_, buf_ple_val_,
            lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv, lw.ple_conv1d,
            ple_conv_comm_, ple_st_out, conv_in_dst,
            M, H, cfg_.hc_count, cfg_.ple_conv_kernel, cfg_.ple_ngram_size, cfg_.rms_norm_eps, stream_);
    }

    // 1. Attention HyperConnection Mix (skip rmsnorm if fused into previous layer's FFN combine!)
    const bool fwht_attn_in = lw.is_recurrent
        ? (lw.attn_qkv_gate.fmt == WeightFormat::SQ4H_G32)
        : (lw.attn_q.fmt        == WeightFormat::SQ4H_G32);
    run_hc_mix(res_hc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
               true, buf_mixed_, q8_2048_, buf_inject_, M, attn_norm_ready && !lw.has_ple, fwht_attn_in);

    // 1b. Optional DFlash2 Target Layer Tap (captures mixed HC block input for layer t+1)
    if (capture_dflash_taps && dflash_.available && layer_idx >= 0 && layer_idx < 64) {
        int32_t tap_slot = dflash_.tap_slot_for_layer[layer_idx];
        if (tap_slot >= 0) {
            launch_dflash2_pack_tap(buf_mixed_, buf_df_taps_, M, H,
                                    (int32_t)dflash_.cfg.target_layer_ids.size(), tap_slot, stream_);
        }
    }

    // 2. Hybrid Token Mixer: Gated DeltaNet (30 layers) OR QSA Full Attention (10 + MTP layers)
    if (lw.is_recurrent) {
        float* qkvz_dst = save_replay_bufs ? lc.replay_qkvz : buf_qkvz_;
        float* k_dst    = save_replay_bufs ? lc.replay_k    : buf_gdn_k_;
        float* v_dst    = save_replay_bufs ? lc.replay_v    : buf_gdn_v_;
        float* b_dst    = save_replay_bufs ? lc.replay_beta : buf_gdn_beta_;
        float* d_dst    = save_replay_bufs ? lc.replay_decay: buf_gdn_decay_;

        launch_linear(lw.attn_qkv_gate,  q8_2048_, buf_mixed_, qkvz_dst, M, stream_);
        launch_linear(lw.ssm_beta_alpha, q8_2048_, buf_mixed_, buf_ba_,  M, stream_);

        float* conv_out  = commit_immediately ? lc.conv_state_comm : lc.conv_state_tent;
        float* state_out = commit_immediately ? lc.gdn_state_comm  : lc.gdn_state_tent;

        launch_gdn_pre_conv_norm(
            qkvz_dst, buf_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias,
            lc.conv_state_comm, conv_out,
            buf_gdn_q_, k_dst, v_dst, buf_gdn_z_, b_dst, d_dst,
            M, cfg_.gdn_num_k_heads, cfg_.gdn_num_v_heads, cfg_.gdn_head_dim,
            cfg_.rms_norm_eps, stream_);

        const bool fwht_ssm_out = (lw.ssm_out.fmt == WeightFormat::SQ4H_G32);
        launch_gdn_recurrence_fused(
            buf_gdn_q_, k_dst, v_dst, buf_gdn_z_, b_dst, d_dst, lw.ssm_norm,
            lc.gdn_state_comm, state_out, buf_attn_out_,
            M, cfg_.gdn_num_k_heads, cfg_.gdn_num_v_heads, cfg_.gdn_head_dim,
            cfg_.rms_norm_eps, stream_, fwht_ssm_out ? nullptr : &q8_4096_);
        if (fwht_ssm_out) {
            launch_quantize_act_q8(buf_attn_out_, q8_4096_, M, 4096, stream_, /*fwht=*/true);
        }

        launch_linear(lw.ssm_out, q8_4096_, buf_attn_out_, buf_sub_out_, M, stream_);
    } else {
        const int32_t block_topk = cfg_.idx_budget / cfg_.idx_compress; // 512
        const bool use_sparse = !start_pos_dev && (((start_pos + M) / cfg_.idx_compress) > block_topk);
        // QSA Full Attention + Incremental Indexer
        launch_linear(lw.attn_q,     q8_2048_, buf_mixed_, buf_qsa_qgate_, M, stream_);
        launch_linear(lw.attn_k,     q8_2048_, buf_mixed_, buf_qsa_k_,     M, stream_);
        launch_linear(lw.attn_v,     q8_2048_, buf_mixed_, buf_qsa_v_,     M, stream_);
        // Dense attention still needs cached index keys for future sparse steps.
        if (use_sparse) launch_linear(lw.idx_q_proj, q8_2048_, buf_mixed_, buf_idx_q_raw_, M, stream_);
        launch_linear(lw.idx_k_proj, q8_2048_, buf_mixed_, buf_idx_k_,     M, stream_);

        launch_qsa_prep_and_pool(
            buf_qsa_qgate_, buf_qsa_k_, buf_qsa_v_, buf_idx_q_raw_, buf_idx_k_,
            lw.attn_q_norm, lw.attn_k_norm, lw.idx_q_norm, lw.idx_k_norm,
            buf_qsa_q_, buf_qsa_gate_, lc.k_cache, lc.v_cache,
            buf_idx_q_, lc.idx_k_raw, lc.idx_k_pool,
            start_pos, M,
            cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rope_dim,
            use_sparse ? cfg_.idx_n_heads : 0, cfg_.idx_head_dim, cfg_.idx_compress,
            cfg_.rope_theta, cfg_.rms_norm_eps, stream_, start_pos_dev);

        if (use_sparse) {
            launch_qsa_indexer_select(
                buf_idx_q_, lc.idx_k_pool, buf_idx_scores_, buf_idx_sel_, buf_idx_nsel_,
                start_pos, M, cfg_.idx_n_heads, cfg_.idx_head_dim,
                cfg_.idx_compress, block_topk, stream_);
        }

        launch_qsa_flash_attn_gated(
            buf_qsa_q_, buf_qsa_gate_, lc.k_cache, lc.v_cache,
            buf_idx_sel_, buf_idx_nsel_, buf_qsa_attn_out_,
            start_pos, M, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim,
            cfg_.idx_compress, block_topk, use_sparse, stream_, start_pos_dev);

        launch_quantize_act_q8(buf_qsa_attn_out_, q8_4096_, M, 4096, stream_, /*fwht=*/(lw.attn_output.fmt == WeightFormat::SQ4H_G32));
        launch_linear(lw.attn_output, q8_4096_, buf_qsa_attn_out_, buf_sub_out_, M, stream_);
    }

    // 3-4. Fused Attention HC Combine + FFN Grouped RMSNorm -> FFN HC Mix!
    launch_hc_combine_rmsnorm_q8(
        res_hc, buf_sub_out_, buf_inject_, lw.hc_ffn_norm, buf_xn_, q8_8192_,
        M, H, cfg_.hc_count, cfg_.rms_norm_eps, stream_, /*fwht=*/(lw.hc_ffn_down_inject.fmt == WeightFormat::SQ4H_G32));
    run_hc_mix(res_hc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
               true, buf_mixed_, q8_2048_, buf_inject_, M, /*skip_rmsnorm=*/true, /*fwht_out=*/false);

    // 5. MoE Router + Top-8 Experts + Sigmoid-Gated Shared Expert
    launch_moe_router_topk(
        buf_mixed_, lw.ffn_gate_inp, lw.ffn_gate_inp_shexp,
        buf_moe_ids_, buf_moe_weights_, buf_shexp_gate_,
        M, H, cfg_.num_experts, cfg_.num_experts_tok, stream_);

    const bool fuse_moe = M <= 8 && H == 2048 && cfg_.hc_count == 4 &&
                          cfg_.num_experts_tok == 8 && next_hc_norm && !next_hc_fwht;
    if (M <= 8) {
        // Zero-sync fused GPU MoE decode/verify path!
        const bool dedup_ready = (M > 1 && cfg_.num_experts == 256 && cfg_.num_experts_tok == 8 && (H % 256 == 0));
        launch_moe_decode_fused(
            q8_2048_, buf_mixed_,
            lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
            lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
            buf_moe_ids_, buf_moe_weights_, buf_shexp_gate_,
            buf_moe_scratch_, q8_512_, fuse_moe ? nullptr : buf_sub_out_,
            M, cfg_.num_experts_tok, stream_, dedup_ready);
    } else {
        // 100% GPU-native zero-sync grouped MoE prefill (3 launches/layer vs 1,280!)
        launch_moe_prefill_grouped(
            q8_2048_, buf_mixed_,
            lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
            lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
            buf_moe_ids_, buf_moe_weights_, buf_shexp_gate_,
            buf_moe_scratch_, q8_512_, buf_sub_out_,
            M, cfg_.num_experts_tok, cfg_.num_experts, stream_);
    }

    // 6. FFN HyperConnection Combine (optionally fused with next layer's Attention RMSNorm!)
    if (fuse_moe) {
        launch_moe_combine(res_hc, buf_moe_scratch_, buf_inject_, next_hc_norm,
                           buf_xn_, q8_8192_, M, cfg_.rms_norm_eps, stream_);
    } else if (next_hc_norm) {
        launch_hc_combine_rmsnorm_q8(
            res_hc, buf_sub_out_, buf_inject_, next_hc_norm, buf_xn_, q8_8192_,
            M, H, cfg_.hc_count, cfg_.rms_norm_eps, stream_, next_hc_fwht);
    } else {
        launch_hc_combine(res_hc, buf_sub_out_, buf_inject_, M, H, cfg_.hc_count, stream_);
    }
}

// ============================================================================
// Full 40-Layer Backbone Forward Pass
// ============================================================================
void Qwen4Engine::enqueue_output_head(const float* hidden, int rows, bool normalized,
                                      int topk_k, const SamplingParams* penalties, int prefix) {
    run_hc_mix(hidden, output_hc_norm_, output_hc_down_, output_hc_up_,
               false, buf_mixed_, q8_2048_, nullptr, rows, /*skip_rmsnorm=*/normalized);

    launch_linear(lm_head_, q8_2048_, buf_mixed_, buf_logits_, rows, stream_);

    if (topk_k > 0) {
        launch_topk_logits_batch(
            buf_logits_,
            static_cast<float*>(zc_topk_vals_.dev_ptr),
            static_cast<int32_t*>(zc_topk_ids_.dev_ptr),
            buf_topk_v_, buf_topk_i_,
            rows, cfg_.vocab_size, topk_k, stream_,
            nullptr,
            penalties ? static_cast<const uint8_t*>(zc_seen_tokens_.dev_ptr) : nullptr,
            (penalties && prefix > 0) ? static_cast<const int32_t*>(zc_batch_toks_.dev_ptr) : nullptr,
            penalties ? prefix : 0,
            penalties ? penalties->presence_penalty : 0.0f,
            penalties ? penalties->repetition_penalty : 1.0f);
    } else {
        launch_argmax_batch(
            buf_logits_, static_cast<int32_t*>(zc_argmax_ids_.dev_ptr),
            buf_argmax_v_, buf_argmax_i_, rows, cfg_.vocab_size, stream_);
    }
}

int32_t Qwen4Engine::forward_backbone(
    const int32_t* tokens,
    int32_t M,
    int32_t start_pos,
    bool commit_immediately,
    bool save_replay_bufs,
    bool compute_all_logits,
    float* h_out_dev,
    int32_t* argmax_ids_host,
    bool capture_dflash_taps,
    int32_t topk_k,
    const SamplingParams* sp,
    float* topk_vals_host,
    int32_t* topk_ids_host,
    int32_t n_batch_prefix,
    bool skip_head)
{
    const int32_t H = cfg_.hidden_size;
    const bool want_topk = (topk_k > 0);
    const bool use_pen   = want_topk && sp && (sp->presence_penalty != 0.0f || sp->repetition_penalty != 1.0f);

    // Do not expand token rows on the host just to broadcast them on the GPU.
    const bool packed_tokens = tok_embd_src_->type == GgmlType::IQ4_NL && H == 2048 && cfg_.hc_count == 4;
    if (packed_tokens) {
        constexpr size_t bytes = 2048 / iq4_block_width * iq4_block_bytes;
        auto* rows = static_cast<uint8_t*>(zc_tok_emb_.host_ptr);
        #pragma omp parallel for schedule(static) if(M >= 8)
        for (int m = 0; m < M; ++m) {
            const int id = std::clamp(tokens[m], 0, cfg_.vocab_size - 1);
            std::memcpy(rows + m * bytes, tok_embd_src_->data + id * bytes, bytes);
        }
    } else {
        gather_token_embeddings(tokens, M, static_cast<float*>(zc_tok_emb_.host_ptr));
    }
    if (ple_embd_src_) {
        gather_ple_engram(tokens, M, (int32_t)ple_tok_history_.size());
    }
    if (use_pen && n_batch_prefix > 0) {
        int32_t nb = std::min(n_batch_prefix, std::min(M, 16));
        std::memcpy(zc_batch_toks_.host_ptr, tokens, (size_t)nb * sizeof(int32_t));
    }

    const int32_t block_topk = cfg_.idx_budget / cfg_.idx_compress;
    const bool use_sparse    = ((start_pos + M) / cfg_.idx_compress) > block_topk;
    const bool use_split_kv  = (start_pos + M) > 128;
    const bool graph_ok      = opts_.use_hip_graph && !want_topk && (M <= 8) && !use_sparse
                            && (h_out_dev == nullptr || h_out_dev == buf_h_backbone_);

    // Write directly into h_out_dev when requested (eliminates 67 MB D2D copy on prefill & D2D on verify!)
    float* res_hc = h_out_dev ? h_out_dev : buf_res_hc_;

    auto enqueue_backbone = [&](const int32_t* pos_dev) {
        if (pos_dev) {
            HIP_CHECK(hipMemcpyAsync(d_pos_, zc_pos_.host_ptr, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        }
        if (packed_tokens) {
            launch_iq4_hc_init(static_cast<const uint8_t*>(zc_tok_emb_.dev_ptr), res_hc, M, stream_);
        } else {
            const float* tok_emb_dev = static_cast<const float*>(zc_tok_emb_.dev_ptr);
            if (M > 8) {
                HIP_CHECK(hipMemcpyAsync(buf_sub_out_, zc_tok_emb_.host_ptr, (size_t)M * H * sizeof(float),
                                         hipMemcpyHostToDevice, stream_));
                tok_emb_dev = buf_sub_out_;
            }
            launch_hc_init(tok_emb_dev, res_hc, M, H, cfg_.hc_count, stream_);
        }

        const bool fuse_final_norm = !skip_head && (compute_all_logits || M == 1);
        for (int il = 0; il < cfg_.num_layers; ++il) {
            bool attn_ready = (il > 0 && !layers_[il].has_ple);
            const float* next_norm = nullptr;
            bool next_fwht = false;
            if (il + 1 < cfg_.num_layers) {
                next_norm = layers_[il + 1].has_ple ? nullptr : layers_[il + 1].hc_attn_norm;
                next_fwht = (layers_[il + 1].hc_attn_down_inject.fmt == WeightFormat::SQ4H_G32);
            } else if (fuse_final_norm) {
                next_norm = output_hc_norm_;
                next_fwht = (output_hc_down_.fmt == WeightFormat::SQ4H_G32);
            }
            run_decoder_layer(il, layers_[il], caches_[il], res_hc, start_pos, M,
                              commit_immediately, save_replay_bufs, pos_dev, capture_dflash_taps,
                              attn_ready, next_norm, next_fwht);
        }

        // Only the final prefill chunk needs a next-token prediction.
        if (skip_head) return;
        const int32_t n_logit_toks = compute_all_logits ? M : 1;
        const float*  hc_for_head  = compute_all_logits ? res_hc : (res_hc + (size_t)(M - 1) * cfg_.hc_dim());

        enqueue_output_head(hc_for_head, n_logit_toks, fuse_final_norm, topk_k,
                            use_pen ? sp : nullptr, std::min({n_batch_prefix, M, 16}));
    };

    const int32_t n_logit_toks = compute_all_logits ? M : 1;

    if (graph_ok) {
        *static_cast<int32_t*>(zc_pos_.host_ptr) = start_pos;
        uint64_t key = ((uint64_t)skip_head << 7) | ((uint64_t)M << 8)
                     | ((uint64_t)use_split_kv        << 6)
                     | ((uint64_t)capture_dflash_taps << 5)
                     | ((uint64_t)commit_immediately  << 4)
                     | ((uint64_t)save_replay_bufs    << 3)
                     | ((uint64_t)compute_all_logits  << 2)
                     | ((uint64_t)(h_out_dev != nullptr) << 1)
                     | (uint64_t)(state_parity_ & 1);
        auto it = graph_cache_.find(key);
        if (it != graph_cache_.end()) {
            HIP_CHECK(hipGraphLaunch(it->second, stream_));
        } else if (graph_warmed_.count(key)) {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            enqueue_backbone(d_pos_);
            HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
            graph_cache_[key] = exec;
            HIP_CHECK(hipGraphLaunch(exec, stream_));
        } else {
            enqueue_backbone(d_pos_);
            graph_warmed_.insert(key);
        }
    } else {
        enqueue_backbone(nullptr);
    }

    HIP_CHECK(hipStreamSynchronize(stream_));

    int32_t last_best_id = 0;
    if (want_topk) {
        const float*   tv = static_cast<const float*>(zc_topk_vals_.host_ptr);
        const int32_t* ti = static_cast<const int32_t*>(zc_topk_ids_.host_ptr);
        if (topk_vals_host) std::memcpy(topk_vals_host, tv, (size_t)n_logit_toks * topk_k * sizeof(float));
        if (topk_ids_host)  std::memcpy(topk_ids_host,  ti, (size_t)n_logit_toks * topk_k * sizeof(int32_t));
        if (argmax_ids_host) {
            for (int32_t r = 0; r < n_logit_toks; ++r) argmax_ids_host[r] = ti[(size_t)r * topk_k];
        }
        last_best_id = ti[(size_t)(n_logit_toks - 1) * topk_k];
    } else if (!skip_head) {
        const int32_t* ids_ptr = static_cast<const int32_t*>(zc_argmax_ids_.host_ptr);
        if (argmax_ids_host) {
            std::memcpy(argmax_ids_host, ids_ptr, (size_t)n_logit_toks * sizeof(int32_t));
        }
        last_best_id = ids_ptr[n_logit_toks - 1];
    }
    if (commit_immediately) {
        ple_tok_history_.insert(ple_tok_history_.end(), tokens, tokens + M);
        committed_tokens_.insert(committed_tokens_.end(), tokens, tokens + M);
        if ((int32_t)active_kv_tokens_.size() > start_pos) active_kv_tokens_.resize((size_t)start_pos);
        active_kv_tokens_.insert(active_kv_tokens_.end(), tokens, tokens + M);
        if (!mtp_.available) active_mtp_valid_ = start_pos + M;
        else active_mtp_valid_ = std::min(active_mtp_valid_, start_pos);
        seq_pos_ = start_pos + M;
    } else {
        // Tentative speculative forward overwrites KV slots >= start_pos
        if ((int32_t)active_kv_tokens_.size() > start_pos) active_kv_tokens_.resize((size_t)start_pos);
        active_mtp_valid_ = std::min(active_mtp_valid_, start_pos);
    }
    return last_best_id;
}

// ============================================================================
// Built-in MTP Layer (blk.40) Forward Pass
// ============================================================================
void Qwen4Engine::forward_mtp(
    const int32_t* tokens,
    int32_t M,
    const float* h_in_dev,
    int32_t start_pos,
    bool use_draft_lm_head,
    float* h_out_dev,
    int32_t* argmax_ids_host,
    float* argmax_prob_host,
    int32_t topk_k,
    const SamplingParams* sp,
    float* topk_vals_host,
    int32_t* topk_ids_host,
    const int32_t* batch_prefix_host,
    int32_t n_batch_prefix)
{
    const int32_t H = cfg_.hidden_size;
    const bool want_topk = (topk_k > 0);
    const bool want_head = (want_topk || argmax_ids_host != nullptr || argmax_prob_host != nullptr);
    const bool use_pen   = want_topk && sp && (sp->presence_penalty != 0.0f || sp->repetition_penalty != 1.0f);

    gather_token_embeddings(tokens, M, static_cast<float*>(zc_tok_emb_.host_ptr));
    if (use_pen && batch_prefix_host && n_batch_prefix > 0) {
        int32_t nb = std::min(n_batch_prefix, 16);
        std::memcpy(zc_batch_toks_.host_ptr, batch_prefix_host, (size_t)nb * sizeof(int32_t));
    }

    const int32_t block_topk = cfg_.idx_budget / cfg_.idx_compress;
    const bool use_sparse    = ((start_pos + M) / cfg_.idx_compress) > block_topk;
    const bool use_split_kv  = (start_pos + M) > 128;
    const bool want_prob     = (argmax_prob_host != nullptr);
    const bool graph_ok      = opts_.use_hip_graph && !want_topk && want_head && (M == 1) && !use_sparse;
    const bool eh_needs_f32  = (mtp_.eh_proj.fmt == WeightFormat::F16 || mtp_.eh_proj.fmt == WeightFormat::F32
                             || mtp_.eh_proj.fmt == WeightFormat::SQ4H_G32);

    auto enqueue_mtp = [&](const float* h_src, float* h_dst, const int32_t* pos_dev) {
        if (pos_dev) {
            HIP_CHECK(hipMemcpyAsync(d_pos_, zc_pos_.host_ptr, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        }

        // Zero-copy zc_tok_emb_.dev_ptr on decode/draft (M<=8 -> 1-8 WGs read 8KB once into LDS s_e_row, 0 blit sync!)
        // Skip dead buf_eh_cat_ F32 writes when eh_proj consumes ActQ8 directly!
        const float* mtp_emb_dev = static_cast<const float*>(zc_tok_emb_.dev_ptr);
        if (M > 8) {
            HIP_CHECK(hipMemcpyAsync(buf_sub_out_, zc_tok_emb_.host_ptr, (size_t)M * H * sizeof(float), hipMemcpyHostToDevice, stream_));
            mtp_emb_dev = buf_sub_out_;
        }
        launch_mtp_eh_prep(
            mtp_emb_dev, h_src,
            mtp_.enorm, mtp_.hnorm,
            eh_needs_f32 ? buf_eh_cat_ : nullptr, q8_4096_, M, H, cfg_.hc_count, cfg_.rms_norm_eps, stream_);
        if (mtp_.eh_proj.fmt == WeightFormat::SQ4H_G32) {
            launch_quantize_act_q8(buf_eh_cat_, q8_4096_, M * cfg_.hc_count, 4096, stream_, /*fwht=*/true);
        }

        // For M==1 with distinct h_dst, run eh_proj + blk.40 directly in h_dst (eliminates D2D copy!)
        const bool direct_dst = (M == 1 && h_dst != nullptr && h_dst != h_src);
        float* work_hc = direct_dst ? h_dst : buf_res_hc_;

        launch_linear(mtp_.eh_proj, q8_4096_, eh_needs_f32 ? buf_eh_cat_ : nullptr, work_hc, M * cfg_.hc_count, stream_);

        run_decoder_layer(cfg_.num_layers, mtp_.layer, mtp_cache_, work_hc, start_pos, M, true, false, pos_dev);

        const float* last_hc = work_hc + (size_t)(M - 1) * cfg_.hc_dim();
        if (h_dst && !direct_dst) {
            HIP_CHECK(hipMemcpyAsync(h_dst, last_hc, (size_t)cfg_.hc_dim() * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }

        // Skip LM head completely if caller only wanted to sync MTP KV cache (neither argmax nor topk requested)
        if (!want_head) return;

        run_hc_mix(last_hc, mtp_.hc_head_norm, mtp_.hc_head_down, mtp_.hc_head_up,
                   false, buf_mixed_, q8_2048_, nullptr, 1);

        float* prob_dev = want_prob ? static_cast<float*>(zc_argmax_probs_.dev_ptr) : nullptr;
        const WeightMatrix& head_w = (use_draft_lm_head && lm_head_draft_.fmt != WeightFormat::NONE)
                                     ? lm_head_draft_ : lm_head_;
        const bool use_sub = use_draft_lm_head && d_draft_vocab_ids_
            && (head_w.fmt == WeightFormat::SQ4A_G32 || head_w.fmt == WeightFormat::SQ6_G16 || head_w.fmt == WeightFormat::SQ8_G32);
        const int32_t v_eff = use_sub
            ? (pos_dev ? (draft_vocab_base_n_ + draft_vocab_ctx_max_) : draft_vocab_active_n_)
            : cfg_.vocab_size;
        const int32_t* rids = use_sub ? d_draft_vocab_ids_ : nullptr;

        if (use_sub) {
            launch_gemv_dot4_indexed(head_w, q8_2048_, d_draft_vocab_ids_, v_eff, buf_logits_, 1, stream_);
        } else {
            launch_linear(head_w, q8_2048_, buf_mixed_, buf_logits_, 1, stream_);
        }

        if (want_topk) {
            launch_topk_logits_batch(
                buf_logits_,
                static_cast<float*>(zc_topk_vals_.dev_ptr),
                static_cast<int32_t*>(zc_topk_ids_.dev_ptr),
                buf_topk_v_, buf_topk_i_,
                1, v_eff, topk_k, stream_,
                rids,
                use_pen ? static_cast<const uint8_t*>(zc_seen_tokens_.dev_ptr) : nullptr,
                (use_pen && batch_prefix_host && n_batch_prefix > 0) ? static_cast<const int32_t*>(zc_batch_toks_.dev_ptr) : nullptr,
                use_pen ? std::min(n_batch_prefix, 16) : 0,
                use_pen ? sp->presence_penalty : 0.0f,
                use_pen ? sp->repetition_penalty : 1.0f);
        } else {
            launch_argmax_batch(
                buf_logits_, static_cast<int32_t*>(zc_argmax_ids_.dev_ptr),
                buf_argmax_v_, buf_argmax_i_, 1, v_eff, stream_, rids, prob_dev);
        }
    };

    if (graph_ok) {
        *static_cast<int32_t*>(zc_pos_.host_ptr) = start_pos;
        // Zero-copy direct ping-pong HIP Graph slots for the 3 hot draft/sync pointer pairs!
        uint64_t h_mode = 3;
        const float* g_in  = buf_mtp_h_in_;
        float*       g_out = buf_mtp_h_out_;
        if (h_in_dev == buf_h_mtp_a_ && h_out_dev == buf_h_mtp_b_) {
            h_mode = 0; g_in = buf_h_mtp_a_; g_out = buf_h_mtp_b_;
        } else if (h_in_dev == buf_h_mtp_b_ && h_out_dev == buf_h_mtp_a_) {
            h_mode = 1; g_in = buf_h_mtp_b_; g_out = buf_h_mtp_a_;
        } else if (h_in_dev == buf_h_backbone_ && h_out_dev == buf_h_mtp_a_) {
            h_mode = 2; g_in = buf_h_backbone_; g_out = buf_h_mtp_a_;
        } else {
            HIP_CHECK(hipMemcpyAsync(buf_mtp_h_in_, h_in_dev, (size_t)cfg_.hc_dim() * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }

        uint64_t key = (1ULL << 32) | (h_mode << 4) | ((uint64_t)use_split_kv << 3)
                     | ((uint64_t)want_prob << 2) | ((uint64_t)use_draft_lm_head << 1) | 1ULL;
        auto it = graph_cache_.find(key);
        if (it != graph_cache_.end()) {
            HIP_CHECK(hipGraphLaunch(it->second, stream_));
        } else if (graph_warmed_.count(key)) {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            enqueue_mtp(g_in, g_out, d_pos_);
            HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
            graph_cache_[key] = exec;
            HIP_CHECK(hipGraphLaunch(exec, stream_));
        } else {
            enqueue_mtp(g_in, g_out, d_pos_);
            graph_warmed_.insert(key);
        }
        if (h_mode == 3 && h_out_dev) {
            HIP_CHECK(hipMemcpyAsync(h_out_dev, buf_mtp_h_out_, (size_t)cfg_.hc_dim() * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }
    } else {
        enqueue_mtp(h_in_dev, h_out_dev, nullptr);
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
    if (want_topk) {
        const float*   tv = static_cast<const float*>(zc_topk_vals_.host_ptr);
        const int32_t* ti = static_cast<const int32_t*>(zc_topk_ids_.host_ptr);
        if (topk_vals_host) std::memcpy(topk_vals_host, tv, (size_t)topk_k * sizeof(float));
        if (topk_ids_host)  std::memcpy(topk_ids_host,  ti, (size_t)topk_k * sizeof(int32_t));
        if (argmax_ids_host) *argmax_ids_host = ti[0];
    } else {
        if (argmax_ids_host) {
            *argmax_ids_host = static_cast<const int32_t*>(zc_argmax_ids_.host_ptr)[0];
        }
        if (argmax_prob_host) {
            *argmax_prob_host = static_cast<const float*>(zc_argmax_probs_.host_ptr)[0];
        }
    }
}

// ============================================================================
// DFlash2 Context Tap Commit: fc -> hidden_norm -> 5x(k_proj, k_norm, NeoX RoPE, v_proj) -> Ring KV
// ============================================================================
void Qwen4Engine::dflash2_commit_taps(const float* taps_dev, int32_t start_pos, int32_t n_tokens) {
    if (!dflash_.available || n_tokens <= 0) return;
    const auto& dc = dflash_.cfg;
    const int32_t H = dc.hidden_size;
    const int32_t tap_dim = (int32_t)dc.target_layer_ids.size() * H;

    if (dflash_.fc.fmt != WeightFormat::F16 && dflash_.fc.fmt != WeightFormat::F32) {
        launch_quantize_act_q8(taps_dev, q8_10240_, n_tokens, tap_dim, stream_);
    }
    launch_linear(dflash_.fc, q8_10240_, taps_dev, buf_df_ctx_, n_tokens, stream_);
    launch_rmsnorm_q8(buf_df_ctx_, dflash_.hidden_norm, buf_df_ctx_, q8_2048_,
                      n_tokens, H, H, dc.rms_norm_eps, stream_);

    for (int l = 0; l < dc.num_layers; ++l) {
        const auto& lw = dflash_.layers[l];
        launch_linear(lw.k_proj, q8_2048_, buf_df_ctx_, buf_df_k_, n_tokens, stream_);
        launch_linear(lw.v_proj, q8_2048_, buf_df_ctx_, buf_df_v_, n_tokens, stream_);
        launch_dflash2_kv_commit_prep(
            buf_df_k_, buf_df_v_, lw.k_norm,
            df_cache_.k_rings[l], df_cache_.v_rings[l],
            start_pos, n_tokens, dc.num_kv_heads, df_cache_.ring_cap,
            dc.rope_theta, dc.rms_norm_eps, stream_);
    }
}

// ============================================================================
// DFlash2 Single-Pass Parallel Block Draft (5 Layers + Top-16 + Rank-256 Selector Walk)
// ============================================================================
void Qwen4Engine::dflash2_draft(int32_t anchor_tok, int32_t pos, int32_t* draft_ids_host,
                                bool sync_stream, int32_t block_override) {
    const auto& dc  = dflash_.cfg;
    const int32_t B  = (block_override >= 2 && block_override <= dc.block_size) ? block_override : dflash_.active_block;
    const int32_t D1 = B - 1;
    const int32_t H  = dc.hidden_size;
    const int32_t I  = dc.intermediate_size;

    // 1. Stage [anchor_emb, MASK_emb x D1] into buf_df_x_ (only 1 host gather!)
    gather_token_embeddings(&anchor_tok, 1, static_cast<float*>(zc_tok_emb_.host_ptr));
    HIP_CHECK(hipMemcpyAsync(buf_df_x_, zc_tok_emb_.host_ptr, (size_t)H * sizeof(float), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(buf_df_x_ + H, df_cache_.mask_emb_dev, (size_t)D1 * H * sizeof(float), hipMemcpyDeviceToDevice, stream_));

    // 2. Run 5 Sliding-Window Grouped-Conv Transformer Layers over all B rows in parallel
    for (int l = 0; l < dc.num_layers; ++l) {
        const auto& lw = dflash_.layers[l];

        // Attention sublayer wrapped in 2-tap grouped dynamic conv
        launch_rmsnorm_q8(buf_df_x_, lw.input_layernorm, buf_df_xn_, q8_2048_, B, H, H, dc.rms_norm_eps, stream_);
        launch_linear(lw.attn_conv_proj, q8_2048_, buf_df_xn_, buf_df_conv_delta_, B, stream_);
        launch_dflash2_grouped_conv_in(buf_df_xn_, buf_df_conv_delta_, lw.attn_conv_base,
                                       buf_df_conv_in_, q8_2048_, B, H, dc.conv_group_size, stream_);

        launch_linear(lw.q_proj, q8_2048_, buf_df_conv_in_, buf_df_q_, B, stream_);
        launch_linear(lw.k_proj, q8_2048_, buf_df_conv_in_, buf_df_k_, B, stream_);
        launch_linear(lw.v_proj, q8_2048_, buf_df_conv_in_, buf_df_v_, B, stream_);

        launch_dflash2_qkv_prep(
            buf_df_q_, buf_df_k_, buf_df_v_, lw.q_norm, lw.k_norm,
            buf_df_q_prep_, df_cache_.k_rings[l], df_cache_.v_rings[l],
            pos, B, dc.num_q_heads, dc.num_kv_heads, df_cache_.ring_cap,
            dc.rope_theta, dc.rms_norm_eps, stream_);

        launch_dflash2_window_attn(
            buf_df_q_prep_, df_cache_.k_rings[l], df_cache_.v_rings[l], buf_df_conv_in_,
            pos, df_cache_.min_valid_pos, B,
            dc.num_q_heads, dc.num_kv_heads, dc.sliding_window, df_cache_.ring_cap,
            dc.is_causal, stream_);

        if (lw.o_proj.fmt != WeightFormat::F16 && lw.o_proj.fmt != WeightFormat::F32) {
            launch_quantize_act_q8(buf_df_conv_in_, q8_2048_, B, H, stream_);
        }
        launch_linear(lw.o_proj, q8_2048_, buf_df_conv_in_, buf_df_xn_, B, stream_);
        launch_dflash2_grouped_conv_add(buf_df_xn_, buf_df_conv_delta_, lw.attn_conv_base,
                                        buf_df_x_, B, H, dc.conv_group_size, stream_);

        // SwiGLU MLP sublayer wrapped in 2-tap grouped dynamic conv
        launch_rmsnorm_q8(buf_df_x_, lw.post_attention_layernorm, buf_df_xn_, q8_2048_, B, H, H, dc.rms_norm_eps, stream_);
        launch_linear(lw.mlp_conv_proj, q8_2048_, buf_df_xn_, buf_df_conv_delta_, B, stream_);
        launch_dflash2_grouped_conv_in(buf_df_xn_, buf_df_conv_delta_, lw.mlp_conv_base,
                                       buf_df_conv_in_, q8_2048_, B, H, dc.conv_group_size, stream_);

        launch_linear(lw.gate_proj, q8_2048_, buf_df_conv_in_, buf_df_gate_, B, stream_);
        launch_linear(lw.up_proj,   q8_2048_, buf_df_conv_in_, buf_df_up_,   B, stream_);
        launch_dflash2_swiglu_q8(buf_df_gate_, buf_df_up_, buf_df_mlp_in_, q8_6144_, B, I, stream_);
        launch_linear(lw.down_proj, q8_6144_, buf_df_mlp_in_, buf_df_xn_, B, stream_);
        launch_dflash2_grouped_conv_add(buf_df_xn_, buf_df_conv_delta_, lw.mlp_conv_base,
                                        buf_df_x_, B, H, dc.conv_group_size, stream_);
    }

    // 3. Final RMSNorm on the D1 mask rows (rows 1 .. B-1)
    launch_rmsnorm_q8(buf_df_x_ + H, dflash_.norm, buf_df_xn_, q8_2048_, D1, H, H, dc.rms_norm_eps, stream_);

    // 4. Shared Target LM Head (or compact W4 shadow draft head + optional lossless hot+context vocab subset!)
    const WeightMatrix& head_w = (opts_.draft_lm_w4 && lm_head_draft_.fmt != WeightFormat::NONE)
                                 ? lm_head_draft_ : lm_head_;
    if (d_draft_vocab_ids_ && (head_w.fmt == WeightFormat::SQ4A_G32 || head_w.fmt == WeightFormat::SQ6_G16 || head_w.fmt == WeightFormat::SQ8_G32)) {
        launch_gemv_dot4_indexed(head_w, q8_2048_, d_draft_vocab_ids_, draft_vocab_active_n_, buf_logits_, D1, stream_);
        launch_dflash2_topk(buf_logits_, buf_df_topk_cv_, buf_df_topk_ci_,
                            buf_df_cand_v_, buf_df_cand_i_,
                            D1, draft_vocab_active_n_, dc.selector_top_k, dc.output_multiplier, stream_,
                            d_draft_vocab_ids_);
    } else {
        launch_linear(head_w, q8_2048_, buf_df_xn_, buf_logits_, D1, stream_);
        launch_dflash2_topk(buf_logits_, buf_df_topk_cv_, buf_df_topk_ci_,
                            buf_df_cand_v_, buf_df_cand_i_,
                            D1, cfg_.vocab_size, dc.selector_top_k, dc.output_multiplier, stream_);
    }

    // 5. Rank-256 Candidate Selector Projection + Bilinear Greedy Path Walk
    launch_linear(dflash_.sel_hidden_proj, q8_2048_, buf_df_xn_, buf_df_sel_h_, D1, stream_);
    launch_dflash2_selector_walk(
        buf_df_cand_i_, buf_df_cand_v_, buf_df_sel_h_,
        dflash_.pred_codebook, dflash_.succ_codebook,
        anchor_tok, D1, dc.selector_top_k, dc.selector_rank,
        static_cast<int32_t*>(zc_argmax_ids_.dev_ptr), stream_);

    if (sync_stream) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (draft_ids_host) {
            std::memcpy(draft_ids_host, zc_argmax_ids_.host_ptr, (size_t)D1 * sizeof(int32_t));
        }
    }
}

// ============================================================================
// Speculative Rollback / Commit for GDN + PLE Conv States
//   - Full acceptance (n_accept == total_verified): O(1) pointer swap + flip parity!
//   - Partial acceptance (n_accept < total_verified): MALL replay keeping parity fixed!
// ============================================================================
void Qwen4Engine::commit_speculative_states(int32_t n_accept, int32_t total_verified) {
    if (n_accept == total_verified) {
        for (auto& c : caches_) {
            if (c.is_recurrent) {
                std::swap(c.gdn_state_comm,  c.gdn_state_tent);
                std::swap(c.conv_state_comm, c.conv_state_tent);
            }
        }
        std::swap(ple_conv_comm_, ple_conv_tent_);
        state_parity_ ^= 1;
        return;
    }

    // Partial accept: update committed buffers IN PLACE (keeping parity fixed for HIP Graph stability!)
    // Batched 30-layer GDN replay + 30-layer in-place SoA conv rewind + 1 in-place PLE rewind:
    // Collapses 92 GPU dispatches (61 kernels + 31 D2D memcpys) -> 3 kernel launches, 0 memcpys!
    if (n_gdn_layers_ > 0) {
        const GdnReplayLayerDesc* descs = d_gdn_replay_desc_[state_parity_ & 1];
        launch_gdn_state_replay_batched(
            descs, n_gdn_layers_, n_accept,
            cfg_.gdn_num_k_heads, cfg_.gdn_num_v_heads, cfg_.gdn_head_dim, stream_);
        launch_conv_state_rewind_batched(
            descs, n_gdn_layers_, n_accept,
            cfg_.gdn_qkv_dim(), 12288, cfg_.gdn_conv_kernel - 1, stream_);
    }
    if (ple_embd_src_) {
        launch_conv_state_rewind(
            ple_replay_in_, ple_conv_comm_, ple_conv_comm_,
            n_accept, cfg_.hc_dim(), cfg_.hc_dim(), (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size, stream_);
    }
}

// ============================================================================
// Exact Top-K Sampling & Lossless Stochastic Speculative Verification Helpers
// ============================================================================
namespace {

struct TopKDist {
    int32_t n = 0;
    int32_t ids[TOPK_MAX_K];
    float   probs[TOPK_MAX_K];
};

static void build_sampling_dist(
    const float* vals, const int32_t* ids, int32_t k_in,
    const SamplingParams& sp, TopKDist& dist)
{
    int32_t n = std::max(1, std::min(k_in, TOPK_MAX_K));
    if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;

    const float inv_t = 1.0f / std::max(1e-5f, sp.temperature);
    const float max_s = vals[0] * inv_t;

    float w[TOPK_MAX_K];
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (vals[i] <= -1e30f) { n = std::max(1, i); break; }
        float wi = std::exp(vals[i] * inv_t - max_s);
        w[i] = wi;
        sum += (double)wi;
    }
    double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    for (int32_t i = 0; i < n; ++i) w[i] = (float)(w[i] * inv_sum);

    // min_p filter (relative to top-1 prob)
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        float thresh = sp.min_p * w[0];
        int32_t keep = 1;
        while (keep < n && w[keep] >= thresh) keep++;
        n = keep;
    }

    // top_p nucleus filter (always keep at least top-1)
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        int32_t keep = 0;
        for (int32_t i = 0; i < n; ++i) {
            cum += (double)w[i];
            keep = i + 1;
            if (cum >= (double)sp.top_p) break;
        }
        n = std::max(1, keep);
    }

    // Final renormalization over filtered support
    double fsum = 0.0;
    for (int32_t i = 0; i < n; ++i) fsum += (double)w[i];
    double finv = (fsum > 0.0) ? (1.0 / fsum) : 1.0;
    dist.n = n;
    for (int32_t i = 0; i < n; ++i) {
        dist.ids[i]   = ids[i];
        dist.probs[i] = (float)(w[i] * finv);
    }
}

static int32_t sample_from_dist(const TopKDist& dist, std::mt19937_64& rng, float* out_prob = nullptr) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double u = u01(rng);
    double cum = 0.0;
    for (int32_t i = 0; i < dist.n; ++i) {
        cum += (double)dist.probs[i];
        if (u < cum || i == dist.n - 1) {
            if (out_prob) *out_prob = dist.probs[i];
            return dist.ids[i];
        }
    }
    if (out_prob) *out_prob = dist.probs[0];
    return dist.ids[0];
}

static float lookup_prob(const TopKDist& dist, int32_t tok_id) {
    for (int32_t i = 0; i < dist.n; ++i) {
        if (dist.ids[i] == tok_id) return dist.probs[i];
    }
    return 0.0f;
}

// Residual distribution r(x) = norm(max(0, p(x) - q(x))) (Leviathan et al. 2023)
static int32_t sample_residual_dist(const TopKDist& p, const TopKDist& q, std::mt19937_64& rng) {
    TopKDist r;
    r.n = p.n;
    double sum = 0.0;
    for (int32_t i = 0; i < p.n; ++i) {
        float diff = p.probs[i] - lookup_prob(q, p.ids[i]);
        if (diff < 0.0f) diff = 0.0f;
        r.ids[i]   = p.ids[i];
        r.probs[i] = diff;
        sum += (double)diff;
    }
    if (sum <= 1e-12) {
        return sample_from_dist(p, rng);
    }
    double inv = 1.0 / sum;
    for (int32_t i = 0; i < r.n; ++i) r.probs[i] = (float)(r.probs[i] * inv);
    return sample_from_dist(r, rng);
}

} // namespace

// ============================================================================
// End-to-End Prompt Prefill + Autoregressive / Native MTP Generation Loop
// ============================================================================
std::vector<int32_t> Qwen4Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    int32_t max_new_tokens,
    GenerationStats& stats,
    std::function<void(int32_t)> on_token)
{
    SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;
    std::function<bool(int32_t)> cb;
    if (on_token) {
        cb = [on_token = std::move(on_token)](int32_t id) -> bool {
            on_token(id);
            return true;
        };
    }
    return generate_sampled(prompt_ids, max_new_tokens, greedy_sp, stats, std::move(cb), /*reuse_prefix=*/false);
}

// When the target and the first MTP draft continue an earlier passage,
// propose its suffix in one pass. The target still verifies every token.
static int lookup_continuation(const std::vector<int32_t>& history, int32_t root,
                               int32_t draft, int32_t* out, int capacity, int source_end, int min_match) {
    constexpr int max_match = 32;
    constexpr int window = 16384;
    const int end = static_cast<int>(history.size());
    int best = min_match - 1;
    int source = -1;
    for (int i = source_end - 2; i >= std::max(min_match + 1, source_end - window); --i) {
        if (history[i] != draft || history[i - 1] != root) continue;
        int n = 0;
        while (n < max_match && n < i - 1 && history[i - 2 - n] == history[end - 1 - n]) ++n;
        if (n > best) {
            source = i + 1;
            best = n;
            if (n == max_match) break;
        }
    }
    if (source < 0) return 0;
    const int count = std::min(capacity, source_end - source);
    std::copy_n(history.data() + source, count, out);
    return count;
}

std::vector<int32_t> Qwen4Engine::generate_sampled(
    const std::vector<int32_t>& prompt_ids,
    int32_t max_new_tokens,
    const SamplingParams& sampling,
    GenerationStats& stats,
    std::function<bool(int32_t)> on_token,
    bool reuse_prefix,
    const std::vector<CheckpointHint>* cp_hints,
    std::function<bool()> should_cancel)
{
    stats = {};
    stats.prompt_tokens = (int32_t)prompt_ids.size();
    std::vector<int32_t> generated;
    if (prompt_ids.empty() || max_new_tokens <= 0) return generated;
    generated.reserve(std::min(max_new_tokens, 4096));
    if ((int32_t)prompt_ids.size() + 16 >= cfg_.max_context) {
        fprintf(stderr, "[strix-qwen4] Prompt length (%zu tokens) exceeds allocated max_context (%d). Increase -c / --ctx.\n",
                prompt_ids.size(), cfg_.max_context);
        return generated;
    }

    const bool is_greedy    = sampling.greedy();
    const bool use_df2      = dflash_.available && is_greedy;
    const bool adaptive_df2 = use_df2 && (opts_.dflash2_block < 0);
    const bool adaptive_mtp = !use_df2 && mtp_.available && (opts_.mtp_draft_k < 0);
    const bool use_mtp      = !use_df2 && mtp_.available && (opts_.mtp_draft_k != 0);
    const int32_t K         = adaptive_mtp ? 7 : opts_.mtp_draft_k;
    stats.spec_mode = use_df2 ? (adaptive_df2 ? "dflash2-auto" : "dflash2")
                    : (use_mtp ? (adaptive_mtp ? "mtp-auto" : "mtp") : "none");

    // Effective GPU Top-K extraction width for stochastic sampling (<= 64, exact for Qwen4 top_k=20!)
    const int32_t topk_k = is_greedy ? 0
                         : ((sampling.top_k > 0 && sampling.top_k <= TOPK_MAX_K) ? sampling.top_k : TOPK_MAX_K);
    const bool use_pen   = !is_greedy && (sampling.presence_penalty != 0.0f || sampling.repetition_penalty != 1.0f);
    uint8_t* seen_host   = static_cast<uint8_t*>(zc_seen_tokens_.host_ptr);
    if (use_pen) {
        std::memset(seen_host, 0, (size_t)cfg_.vocab_size);
    }
    auto mark_seen = [&](int32_t tok) {
        if (use_pen && tok >= 0 && tok < cfg_.vocab_size) seen_host[tok] = 1;
    };

    std::mt19937_64 rng(sampling.seed != 0 ? sampling.seed : std::random_device{}());
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // ------------------------------------------------------------------------
    // 0. SOTA Hybrid Radix Prefix Cache Lookup & Zero-Copy Active Fast Path
    // ------------------------------------------------------------------------
    int32_t prefill_start = 0;
    const int32_t L = (int32_t)prompt_ids.size();
    // Replaying a single MTP position can change the proposal and RNG
    // consumption compared with a batched prefill. Preserve seeded retries.
    const bool allow_exact = use_mtp && (is_greedy || sampling.seed == 0);
    bool active_exact_hit = reuse_prefix && !use_df2 && !committed_tokens_.empty()
                         && (int32_t)committed_tokens_.size() <= L - (allow_exact ? 0 : 1)
                         && (!use_mtp || has_last_h_committed_)
                         && std::equal(committed_tokens_.begin(), committed_tokens_.end(), prompt_ids.begin());

    if (active_exact_hit) {
        prefill_start = (int32_t)committed_tokens_.size();
        stats.cached_prompt_tokens = prefill_start;
    } else if (reuse_prefix && !use_df2 && prefix_cache_.enabled()) {
        int32_t restored = prefix_cache_.match_and_restore(
            prompt_ids, active_kv_tokens_, active_mtp_valid_,
            live_gdn_ptrs(), ple_conv_comm_, stream_,
            &stats.cache_restore_ms, &stats.cache_kv_copied_b, allow_exact);
        if (restored > 0) {
            committed_tokens_.assign(prompt_ids.begin(), prompt_ids.begin() + restored);
            active_kv_tokens_ = committed_tokens_;
            ple_tok_history_.assign(cfg_.ple_ngram_size - 1, cfg_.ple_eos_token_id);
            ple_tok_history_.insert(ple_tok_history_.end(), committed_tokens_.begin(), committed_tokens_.end());
            seq_pos_ = restored;
            mtp_pos_ = restored - 1;
            active_mtp_valid_ = use_mtp ? (restored - 1) : restored;
            has_last_h_committed_ = true;
            prefill_start = restored;
            stats.cached_prompt_tokens = restored;
        } else {
            reset_state();
            prefill_start = 0;
        }
    } else {
        reset_state();
        prefill_start = 0;
    }

    // Build sorted checkpoint split points inside (prefill_start, L)
    std::vector<CheckpointHint> save_pts;
    if (reuse_prefix && !use_df2 && prefix_cache_.enabled()) {
        int32_t last_non_sys = prefill_start;
        if (cp_hints) {
            for (const auto& h : *cp_hints) {
                if (h.pos <= prefill_start || h.pos >= L - 16) continue;
                bool near_tail = (L - h.pos) <= 4096;
                bool spaced    = (h.pos - last_non_sys) >= 2048;
                if (h.is_system || near_tail || spaced) {
                    save_pts.push_back(h);
                    if (!h.is_system) last_non_sys = h.pos;
                }
            }
        }
        // Also add periodic 8192-token stride checkpoints for giant single-block prefills
        for (int32_t p = ((prefill_start / 8192) + 1) * 8192; p < L - 512; p += 8192) {
            save_pts.push_back({p, false});
        }
        std::sort(save_pts.begin(), save_pts.end(),
                  [](const CheckpointHint& a, const CheckpointHint& b) {
                      return (a.pos != b.pos) ? (a.pos < b.pos) : (a.is_system && !b.is_system);
                  });
        // Deduplicate close points (< 64 tokens apart, preferring is_system or later boundary)
        std::vector<CheckpointHint> dedup;
        for (const auto& h : save_pts) {
            if (!dedup.empty() && h.pos == dedup.back().pos) {
                dedup.back().is_system = dedup.back().is_system || h.is_system;
            } else if (!dedup.empty() && !h.is_system && !dedup.back().is_system && (h.pos - dedup.back().pos) < 64) {
                dedup.back() = h;
            } else {
                dedup.push_back(h);
            }
        }
        save_pts = std::move(dedup);
    }

    // Seed dynamic draft vocabulary with unique non-base prompt tokens (zero-cost lossless boost!)
    if (d_draft_vocab_ids_) {
        note_draft_vocab_tokens(prompt_ids.data() + prefill_start, L - prefill_start);
    }

    // ------------------------------------------------------------------------
    // 1. Chunked Prompt Prefill (only evaluates suffix [prefill_start .. L-1]!)
    // ------------------------------------------------------------------------
    double t_pf0 = now_ms();
    if (prefill_start > 0 && prefill_start < L && use_mtp) {
        // Sync the 1 boundary MTP position (prefill_start - 1) using saved h_backbone[prefill_start - 1]
        forward_mtp(&prompt_ids[prefill_start], 1, buf_h_last_committed_, prefill_start - 1,
                    true, nullptr, nullptr, nullptr);
        mtp_pos_ = prefill_start;
        active_mtp_valid_ = prefill_start;
    }

    int32_t next_tok = 0;
    TopKDist first_draft_dist;
    int32_t  first_draft_tok  = 0;
    float    first_draft_prob = 1.0f;
    float    first_draft_conf = 1.0f;
    float    tmp_topk_v[TOPK_MAX_K];
    int32_t  tmp_topk_i[TOPK_MAX_K];

    auto seed_mtp = [&](const int32_t* tokens, int len, const float* hidden, int off) {
        if (!is_greedy) {
            mark_seen(next_tok);
            forward_mtp(tokens, len, hidden, off, true, buf_h_mtp_a_,
                        nullptr, nullptr, topk_k, &sampling, tmp_topk_v, tmp_topk_i, nullptr, 0);
            build_sampling_dist(tmp_topk_v, tmp_topk_i, topk_k, sampling, first_draft_dist);
            first_draft_tok  = sample_from_dist(first_draft_dist, rng, &first_draft_prob);
            first_draft_conf = first_draft_dist.probs[0];
        } else {
            forward_mtp(tokens, len, hidden, off, true, buf_h_mtp_a_,
                        &first_draft_tok, adaptive_mtp ? &first_draft_conf : nullptr);
        }
    };

    // A retry can sample anew from the final hidden state. The last MTP
    // cache slot depends on the *new* first token, so always overwrite it.
    const bool exact_hit = allow_exact && L > 0 && prefill_start == L;
    if (exact_hit) {
        if (should_cancel && should_cancel()) return generated;
        enqueue_output_head(buf_h_last_committed_, 1, false, topk_k, nullptr, 0);
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (is_greedy) {
            next_tok = *static_cast<const int32_t*>(zc_argmax_ids_.host_ptr);
        } else {
            TopKDist p0;
            build_sampling_dist(static_cast<const float*>(zc_topk_vals_.host_ptr),
                                static_cast<const int32_t*>(zc_topk_ids_.host_ptr), topk_k, sampling, p0);
            next_tok = sample_from_dist(p0, rng);
        }
        seed_mtp(&next_tok, 1, buf_h_last_committed_, L - 1);
        mtp_pos_ = active_mtp_valid_ = L;
    }

    const int32_t chunk_sz = opts_.max_batch;
    const int32_t df_commit_start = use_df2 ? std::max(0, L - dflash_.cfg.sliding_window) : 0;
    if (use_df2) df_cache_.min_valid_pos = df_commit_start;

    std::vector<int32_t> mtp_last_chunk_toks;
    size_t sp_idx = 0;
    bool cancelled_prefill = false;

    for (int32_t off = prefill_start; off < L; ) {
        if (should_cancel && should_cancel()) {
            cancelled_prefill = true;
            if (reuse_prefix && !use_df2 && off - prefill_start >= 1024) {
                save_current_checkpoint(false);
            }
            break;
        }

        int32_t next_end = std::min(L, off + chunk_sz);
        bool hit_cp = false;
        bool cp_is_sys = false;
        while (sp_idx < save_pts.size() && save_pts[sp_idx].pos <= off) sp_idx++;
        if (sp_idx < save_pts.size() && save_pts[sp_idx].pos <= next_end) {
            next_end  = save_pts[sp_idx].pos;
            hit_cp    = true;
            cp_is_sys = save_pts[sp_idx].is_system;
            sp_idx++;
        }

        const int32_t len = next_end - off;
        const int32_t* chunk_ptr = prompt_ids.data() + off;
        const bool is_last = (next_end == L);
        float* h_save = use_mtp ? buf_h_backbone_ : nullptr;
        int32_t ov_lo = use_df2 ? std::max(off, df_commit_start) : next_end;
        bool tap_chunk = use_df2 && (ov_lo < next_end);

        if (is_last && !is_greedy) {
            forward_backbone(chunk_ptr, len, off, true, false, false, h_save, nullptr, tap_chunk,
                             topk_k, &sampling, tmp_topk_v, tmp_topk_i, 0);
            TopKDist p0;
            build_sampling_dist(tmp_topk_v, tmp_topk_i, topk_k, sampling, p0);
            next_tok = sample_from_dist(p0, rng);
        } else {
            next_tok = forward_backbone(chunk_ptr, len, off, true, false, false, h_save, nullptr, tap_chunk,
                                        0, nullptr, nullptr, nullptr, 0, /*skip_head=*/!is_last);
        }

        if ((is_last || hit_cp) && use_mtp) {
            const float* last_h = buf_h_backbone_ + (size_t)(len - 1) * cfg_.hc_dim();
            HIP_CHECK(hipMemcpyAsync(buf_h_last_committed_, last_h,
                                     (size_t)cfg_.hc_dim() * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            has_last_h_committed_ = true;
        } else if (is_last || hit_cp) {
            has_last_h_committed_ = true;
        }

        if (tap_chunk) {
            const int32_t tap_dim = (int32_t)dflash_.cfg.target_layer_ids.size() * cfg_.hidden_size;
            const float* taps_ptr = buf_df_taps_ + (size_t)(ov_lo - off) * tap_dim;
            dflash2_commit_taps(taps_ptr, ov_lo, next_end - ov_lo);
            HIP_CHECK(hipStreamSynchronize(stream_));
        }

        // Sync MTP KV cache on this prompt chunk (zero-copy pointer on intermediate chunks!)
        if (use_mtp) {
            if (!is_last) {
                // Intermediate prefill chunk: prompt_ids[off+1 .. off+len] is already contiguous!
                forward_mtp(prompt_ids.data() + off + 1, len, buf_h_backbone_, off, true, nullptr, nullptr, nullptr);
            } else {
                int32_t stack_mtp[16];
                int32_t* mtp_ptr = stack_mtp;
                if (len > 16) {
                    mtp_last_chunk_toks.resize(len);
                    mtp_ptr = mtp_last_chunk_toks.data();
                }
                if (len > 1) {
                    std::memcpy(mtp_ptr, prompt_ids.data() + off + 1, (size_t)(len - 1) * sizeof(int32_t));
                }
                mtp_ptr[len - 1] = next_tok;

                seed_mtp(mtp_ptr, len, buf_h_backbone_, off);
            }
            mtp_pos_ = next_end;
            active_mtp_valid_ = next_end;
        }

        if (hit_cp && reuse_prefix && !use_df2) {
            save_current_checkpoint(cp_is_sys);
        }
        off = next_end;
    }
    stats.prefill_ms = now_ms() - t_pf0;

    if (cancelled_prefill) {
        stats.generated_tokens = 0;
        return generated;
    }

    // Always checkpoint end-of-prefill L (0.7 ms -> guarantees instant rollback on cancel/trim/retry!)
    if (reuse_prefix && !use_df2) {
        save_current_checkpoint(false);
    }

    // Emit first generated token (from prefill)
    if (!is_greedy) mark_seen(next_tok);
    if (d_draft_vocab_ids_) note_draft_vocab_tokens(&next_tok, 1);
    generated.push_back(next_tok);
    bool keep_going = true;
    if (on_token) keep_going = on_token(next_tok);
    if (!keep_going || tok_.is_stop_token(next_tok) || (int32_t)generated.size() >= max_new_tokens) {
        stats.generated_tokens = (int32_t)generated.size();
        return generated;
    }

    // Helper to finalize MTP state cleanly at end-of-turn & save post-generation checkpoint!
    auto finalize_mtp_prefix_state = [&](const int32_t* verify_batch, int32_t prev_seq_pos, int32_t n_commit) {
        if (n_commit > 1) {
            forward_mtp(verify_batch + 1, n_commit - 1, buf_h_backbone_, prev_seq_pos, true, nullptr, nullptr, nullptr);
        }
        const float* last_h = buf_h_backbone_ + (size_t)(n_commit - 1) * cfg_.hc_dim();
        HIP_CHECK(hipMemcpyAsync(buf_h_last_committed_, last_h,
                                 (size_t)cfg_.hc_dim() * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        mtp_pos_ = seq_pos_ - 1;
        active_mtp_valid_ = std::max(0, seq_pos_ - 1);
        has_last_h_committed_ = true;
        if (reuse_prefix && !use_df2 && (int32_t)generated.size() >= 16) {
            save_current_checkpoint(false);
        }
    };

    // ------------------------------------------------------------------------
    // 2. Decode Loop (100% Zero-Allocation Hot Loop!)
    // ------------------------------------------------------------------------
    double t_dec0 = now_ms();

    if (use_df2) {
        // DFlash2 Block-Diffusion Speculative Decode Loop (greedy)
        const int32_t max_B = dflash_.cfg.block_size;
        int32_t cur_B = dflash_.active_block;
        float ema_matched = 3.0f;
        int32_t verify_batch[16];
        int32_t target_toks[16];

        double td0 = now_ms();
        verify_batch[0] = next_tok;
        dflash2_draft(next_tok, seq_pos_, verify_batch + 1, true, cur_B);
        stats.draft_ms += (now_ms() - td0);

        while ((int32_t)generated.size() < max_new_tokens && seq_pos_ + cur_B + 1 < cfg_.max_context) {
            const int32_t B  = cur_B;
            const int32_t D1 = B - 1;

            double tv0 = now_ms();
            forward_backbone(verify_batch, B, seq_pos_, false, true, true, nullptr, target_toks, true);
            stats.verify_ms += (now_ms() - tv0);

            int32_t n_matched = 0;
            for (int32_t s = 0; s < D1; ++s) {
                if (target_toks[s] == verify_batch[s + 1]) n_matched++;
                else break;
            }
            int32_t n_accept = n_matched + 1;
            int32_t bonus    = target_toks[n_matched];

            stats.mtp_steps++;
            stats.mtp_drafted  += D1;
            stats.mtp_accepted += n_matched;

            bool hit_stop = false;
            for (int32_t i = 0; i < n_matched; ++i) {
                int32_t tok = verify_batch[i + 1];
                if ((int32_t)generated.size() < max_new_tokens) {
                    generated.push_back(tok);
                    if (on_token && !on_token(tok)) { hit_stop = true; break; }
                    if (tok_.is_stop_token(tok)) { hit_stop = true; break; }
                }
            }
            if (!hit_stop && (int32_t)generated.size() < max_new_tokens) {
                generated.push_back(bonus);
                if (on_token && !on_token(bonus)) hit_stop = true;
                if (tok_.is_stop_token(bonus)) hit_stop = true;
            }

            int32_t prev_seq_pos = seq_pos_;
            for (int32_t i = 0; i < n_accept; ++i) {
                ple_tok_history_.push_back(verify_batch[i]);
                committed_tokens_.push_back(verify_batch[i]);
            }
            seq_pos_ += n_accept;
            next_tok  = bonus;

            if (adaptive_df2) {
                ema_matched = 0.65f * ema_matched + 0.35f * (float)n_matched;
                if (n_matched >= D1 - 1 && cur_B < max_B) {
                    cur_B = std::min(max_B, cur_B + 2);
                } else if (ema_matched < 1.8f && cur_B > 4) {
                    cur_B = 4;
                } else if (ema_matched < 3.4f && cur_B > 6) {
                    cur_B = 6;
                }
            }
            int32_t rem_ctx = cfg_.max_context - seq_pos_ - 2;
            if (cur_B > rem_ctx) cur_B = std::max(2, rem_ctx);

            if (hit_stop || (int32_t)generated.size() >= max_new_tokens || seq_pos_ + cur_B + 1 >= cfg_.max_context) {
                commit_speculative_states(n_accept, B);
                HIP_CHECK(hipStreamSynchronize(stream_));
                break;
            }

            double tc0 = now_ms();
            if (d_draft_vocab_ids_) note_draft_vocab_tokens(&bonus, 1);
            commit_speculative_states(n_accept, B);
            dflash2_commit_taps(buf_df_taps_, prev_seq_pos, n_accept);
            stats.commit_ms += (now_ms() - tc0);

            double td1 = now_ms();
            verify_batch[0] = next_tok;
            dflash2_draft(next_tok, seq_pos_, verify_batch + 1, true, cur_B);
            stats.draft_ms += (now_ms() - td1);
        }
    } else if (!use_mtp) {
        // Standard 1-token bare-metal decode (greedy or exact Top-K sampled)
        while ((int32_t)generated.size() < max_new_tokens && seq_pos_ + 1 < cfg_.max_context) {
            if (is_greedy) {
                next_tok = forward_backbone(&next_tok, 1, seq_pos_, true, false, false, nullptr, nullptr);
            } else {
                forward_backbone(&next_tok, 1, seq_pos_, true, false, false, nullptr, nullptr, false,
                                 topk_k, &sampling, tmp_topk_v, tmp_topk_i, 0);
                TopKDist p_cur;
                build_sampling_dist(tmp_topk_v, tmp_topk_i, topk_k, sampling, p_cur);
                next_tok = sample_from_dist(p_cur, rng);
                mark_seen(next_tok);
            }
            generated.push_back(next_tok);
            if (on_token && !on_token(next_tok)) break;
            if (tok_.is_stop_token(next_tok)) break;
        }
        if (reuse_prefix && (int32_t)generated.size() >= 16) {
            save_current_checkpoint(false);
        }
    } else if (is_greedy) {
        // Native Qwen4 Greedy MTP Speculative Decode Loop (calibrated confidence-gated K in [1..7]!)
        int32_t first_draft = first_draft_tok;
        float   first_prob  = first_draft_conf;
        float   ema_tok_ms  = 0.105f;
        float   mtp_cal     = 0.85f;
        float* h_cur  = buf_h_mtp_a_;
        float* h_next = buf_h_mtp_b_;
        int32_t verify_batch[16];
        int32_t target_toks[16];
        int32_t mtp_sync_toks[16];

        while ((int32_t)generated.size() < max_new_tokens && seq_pos_ + 3 < cfg_.max_context) {
            // The verifier supplies the bonus token. Never draft past the output budget.
            const int32_t remaining = max_new_tokens - static_cast<int32_t>(generated.size());
            const int32_t step_max_k = std::min({K, remaining - 1,
                                                 std::max(1, cfg_.max_context - seq_pos_ - 3)});
            double td0 = now_ms();
            int32_t vb_len = 0;
            verify_batch[vb_len++] = next_tok;
            if (step_max_k > 0) verify_batch[vb_len++] = first_draft;

            int32_t draft_pos = mtp_pos_;
            int32_t prev_d = first_draft;
            float   p_cum  = first_prob * mtp_cal;
            const float stop_prob = std::clamp(3.35f * ema_tok_ms, 0.36f, 0.56f);

            const int copied = adaptive_mtp && step_max_k > 1
                ? lookup_continuation(committed_tokens_, next_tok, first_draft,
                                      verify_batch + vb_len, step_max_k - 1, seq_pos_, 6) : 0;
            vb_len += copied;
            for (int32_t s = 1; !copied && s < step_max_k; ++s) {
                if (adaptive_mtp && p_cum < stop_prob) break;
                int32_t next_d = 0;
                float   next_p = 1.0f;
                forward_mtp(&prev_d, 1, h_cur, draft_pos, true, h_next, &next_d, adaptive_mtp ? &next_p : nullptr);
                verify_batch[vb_len++] = next_d;
                prev_d = next_d;
                p_cum *= (next_p * mtp_cal);
                draft_pos++;
                std::swap(h_cur, h_next);
            }
            const int32_t cur_k = vb_len - 1;
            double dt_draft = now_ms() - td0;
            stats.draft_ms += dt_draft;

            double tv0 = now_ms();
            forward_backbone(verify_batch, vb_len, seq_pos_, false, true, true, buf_h_backbone_, target_toks);
            double dt_verify = now_ms() - tv0;
            stats.verify_ms += dt_verify;

            int32_t n_matched = 0;
            for (int32_t s = 0; s < cur_k; ++s) {
                if (target_toks[s] == verify_batch[s + 1]) n_matched++;
                else break;
            }
            int32_t new_root = target_toks[n_matched];

            stats.mtp_steps++;
            stats.mtp_drafted  += cur_k;
            stats.mtp_accepted += n_matched;
            if (cur_k > 0) {
                float step_acc = (float)n_matched / (float)cur_k;
                float target_cal = std::clamp(0.76f + 0.21f * step_acc, 0.78f, 0.96f);
                mtp_cal = 0.80f * mtp_cal + 0.20f * target_cal;
            }

            // Emit tokens FIRST and compute exact n_commit stopping cleanly BEFORE <|im_end|>!
            double tc0 = now_ms();
            bool hit_stop = false;
            int32_t n_commit = 1; // verify_batch[0] was emitted on previous step
            int32_t mtp_sync_len = 0;
            for (int32_t i = 0; i < n_matched; ++i) {
                int32_t tok = verify_batch[i + 1];
                if ((int32_t)generated.size() >= max_new_tokens) { hit_stop = true; break; }
                generated.push_back(tok);
                bool stop_tok = tok_.is_stop_token(tok);
                bool cont = (!on_token) ? true : on_token(tok);
                if (stop_tok || !cont) { hit_stop = true; break; }
                mtp_sync_toks[mtp_sync_len++] = tok;
                n_commit = i + 2;
            }
            if (!hit_stop) {
                if ((int32_t)generated.size() < max_new_tokens) {
                    generated.push_back(new_root);
                    bool stop_tok = tok_.is_stop_token(new_root);
                    bool cont = (!on_token) ? true : on_token(new_root);
                    if (stop_tok || !cont) hit_stop = true;
                    else mtp_sync_toks[mtp_sync_len++] = new_root;
                } else {
                    hit_stop = true;
                }
                n_commit = n_matched + 1;
            }

            if (d_draft_vocab_ids_) note_draft_vocab_tokens(&new_root, 1);
            commit_speculative_states(n_commit, cur_k + 1);
            int32_t prev_seq_pos = seq_pos_;
            if ((int32_t)active_kv_tokens_.size() > prev_seq_pos) active_kv_tokens_.resize((size_t)prev_seq_pos);
            for (int32_t i = 0; i < n_commit; ++i) {
                ple_tok_history_.push_back(verify_batch[i]);
                committed_tokens_.push_back(verify_batch[i]);
                active_kv_tokens_.push_back(verify_batch[i]);
            }
            seq_pos_ += n_commit;

            if (hit_stop || (int32_t)generated.size() >= max_new_tokens) {
                finalize_mtp_prefix_state(verify_batch, prev_seq_pos, n_commit);
                stats.commit_ms += (now_ms() - tc0);
                break;
            }

            forward_mtp(mtp_sync_toks, mtp_sync_len, buf_h_backbone_, prev_seq_pos, true, buf_h_mtp_a_,
                        &first_draft, adaptive_mtp ? &first_prob : nullptr);
            double dt_commit = now_ms() - tc0;
            stats.commit_ms += dt_commit;
            double step_ms = dt_draft + dt_verify + dt_commit;
            if (step_ms > 1.0) {
                ema_tok_ms = 0.80f * ema_tok_ms + 0.20f * (float)((double)n_commit / step_ms);
            }
            mtp_pos_ = seq_pos_;
            active_mtp_valid_ = seq_pos_;
            h_cur  = buf_h_mtp_a_;
            h_next = buf_h_mtp_b_;
            next_tok = new_root;
        }
    } else {
        // ====================================================================
        // Lossless Stochastic Speculative Decoding (Leviathan et al. 2023)
        // Exact target sampling distribution (temperature, top_k, top_p, min_p,
        // presence_penalty, repetition_penalty) with calibrated MTP-auto [1..7]!
        // ====================================================================
        TopKDist cur_first_dist = first_draft_dist;
        int32_t  first_draft    = first_draft_tok;
        float    first_d_prob   = first_draft_prob;
        float    first_conf     = first_draft_conf;
        float    ema_tok_ms     = 0.100f;
        float    mtp_cal        = 0.85f;
        float*   h_cur          = buf_h_mtp_a_;
        float*   h_next         = buf_h_mtp_b_;

        TopKDist draft_dists[8];
        float    draft_probs[8];
        float    target_topk_v[8 * TOPK_MAX_K];
        int32_t  target_topk_i[8 * TOPK_MAX_K];
        int32_t  verify_batch[16];
        int32_t  mtp_sync_toks[16];

        while ((int32_t)generated.size() < max_new_tokens && seq_pos_ + 3 < cfg_.max_context) {
            const int32_t step_max_k = std::min(K, std::max(1, cfg_.max_context - seq_pos_ - 3));
            double td0 = now_ms();
            int32_t vb_len = 0;
            verify_batch[vb_len++] = next_tok;
            verify_batch[vb_len++] = first_draft;

            draft_dists[0] = cur_first_dist;
            draft_probs[0] = first_d_prob;

            int32_t draft_pos = mtp_pos_;
            int32_t prev_d = first_draft;
            float   p_cum  = first_conf * mtp_cal;
            const float stop_prob = std::clamp(3.35f * ema_tok_ms, 0.34f, 0.56f);

            // A history continuation is a point-mass proposal: q(x)=1 for
            // the copied token. Keep the ordinary target acceptance and
            // residual sampling path even when the source text looks certain.
            const int copied = adaptive_mtp && first_conf == 1.0f && step_max_k > 1
                ? lookup_continuation(committed_tokens_, next_tok, first_draft,
                                      verify_batch + vb_len, step_max_k - 1, L, 24) : 0;
            for (int s = 1; s <= copied; ++s) {
                draft_dists[s].n = 1;
                draft_dists[s].ids[0] = verify_batch[vb_len];
                draft_dists[s].probs[0] = 1.0f;
                // Consume one proposal draw just as the neural drafter would.
                verify_batch[vb_len++] = sample_from_dist(draft_dists[s], rng, &draft_probs[s]);
            }
            for (int32_t s = 1; !copied && s < step_max_k; ++s) {
                if (adaptive_mtp && p_cum < stop_prob) break;
                forward_mtp(&prev_d, 1, h_cur, draft_pos, true, h_next,
                            nullptr, nullptr, topk_k, &sampling, tmp_topk_v, tmp_topk_i,
                            verify_batch, vb_len);
                build_sampling_dist(tmp_topk_v, tmp_topk_i, topk_k, sampling, draft_dists[s]);
                float dq = 1.0f;
                int32_t next_d = sample_from_dist(draft_dists[s], rng, &dq);
                draft_probs[s] = dq;
                verify_batch[vb_len++] = next_d;
                prev_d = next_d;
                p_cum *= (draft_dists[s].probs[0] * mtp_cal);
                draft_pos++;
                std::swap(h_cur, h_next);
            }
            const int32_t cur_k = vb_len - 1;
            double dt_draft = now_ms() - td0;
            stats.draft_ms += dt_draft;

            // Parallel Backbone Verification Pass -> exact top-K target logits for all (cur_k + 1) rows!
            double tv0 = now_ms();
            forward_backbone(verify_batch, vb_len, seq_pos_, false, true, true, buf_h_backbone_, nullptr, false,
                             topk_k, &sampling, target_topk_v, target_topk_i, cur_k + 1);
            double dt_verify = now_ms() - tv0;
            stats.verify_ms += dt_verify;

            // Exact Rejection + Residual Sampling (mathematically identical to non-MTP target distribution!)
            int32_t n_matched = 0;
            int32_t new_root  = 0;
            bool    rejected  = false;
            TopKDist p_cur;
            for (int32_t s = 0; s < cur_k; ++s) {
                build_sampling_dist(target_topk_v + (size_t)s * topk_k,
                                    target_topk_i + (size_t)s * topk_k,
                                    topk_k, sampling, p_cur);
                int32_t x_s = verify_batch[s + 1];
                float   p_x = lookup_prob(p_cur, x_s);
                float   q_x = draft_probs[s];
                double  u   = u01(rng);
                if (q_x > 0.0f && u * (double)q_x <= (double)p_x) {
                    n_matched++;
                } else {
                    new_root = sample_residual_dist(p_cur, draft_dists[s], rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                build_sampling_dist(target_topk_v + (size_t)cur_k * topk_k,
                                    target_topk_i + (size_t)cur_k * topk_k,
                                    topk_k, sampling, p_cur);
                new_root = sample_from_dist(p_cur, rng);
            }

            stats.mtp_steps++;
            stats.mtp_drafted  += cur_k;
            stats.mtp_accepted += n_matched;
            if (cur_k > 0) {
                float step_acc = (float)n_matched / (float)cur_k;
                float target_cal = std::clamp(0.76f + 0.21f * step_acc, 0.78f, 0.96f);
                mtp_cal = 0.80f * mtp_cal + 0.20f * target_cal;
            }

            // Emit tokens FIRST & stop commit cleanly BEFORE <|im_end|> (zero over-commit!)
            double tc0 = now_ms();
            bool hit_stop = false;
            int32_t n_commit = 1;
            int32_t mtp_sync_len = 0;
            for (int32_t i = 0; i < n_matched; ++i) {
                int32_t tok = verify_batch[i + 1];
                if ((int32_t)generated.size() >= max_new_tokens) { hit_stop = true; break; }
                mark_seen(tok);
                generated.push_back(tok);
                bool stop_tok = tok_.is_stop_token(tok);
                bool cont = (!on_token) ? true : on_token(tok);
                if (stop_tok || !cont) { hit_stop = true; break; }
                mtp_sync_toks[mtp_sync_len++] = tok;
                n_commit = i + 2;
            }
            if (!hit_stop) {
                if ((int32_t)generated.size() < max_new_tokens) {
                    mark_seen(new_root);
                    generated.push_back(new_root);
                    bool stop_tok = tok_.is_stop_token(new_root);
                    bool cont = (!on_token) ? true : on_token(new_root);
                    if (stop_tok || !cont) hit_stop = true;
                    else mtp_sync_toks[mtp_sync_len++] = new_root;
                } else {
                    hit_stop = true;
                }
                n_commit = n_matched + 1;
            }

            if (d_draft_vocab_ids_) note_draft_vocab_tokens(&new_root, 1);
            commit_speculative_states(n_commit, cur_k + 1);
            int32_t prev_seq_pos = seq_pos_;
            if ((int32_t)active_kv_tokens_.size() > prev_seq_pos) active_kv_tokens_.resize((size_t)prev_seq_pos);
            for (int32_t i = 0; i < n_commit; ++i) {
                ple_tok_history_.push_back(verify_batch[i]);
                committed_tokens_.push_back(verify_batch[i]);
                active_kv_tokens_.push_back(verify_batch[i]);
            }
            seq_pos_ += n_commit;

            if (hit_stop || (int32_t)generated.size() >= max_new_tokens) {
                finalize_mtp_prefix_state(verify_batch, prev_seq_pos, n_commit);
                stats.commit_ms += (now_ms() - tc0);
                break;
            }

            // Sync all n_commit exact (tok, h_backbone) pairs & sample next step's first draft token!
            forward_mtp(mtp_sync_toks, mtp_sync_len, buf_h_backbone_, prev_seq_pos, true, buf_h_mtp_a_,
                        nullptr, nullptr, topk_k, &sampling, tmp_topk_v, tmp_topk_i, nullptr, 0);
            build_sampling_dist(tmp_topk_v, tmp_topk_i, topk_k, sampling, cur_first_dist);
            first_draft  = sample_from_dist(cur_first_dist, rng, &first_d_prob);
            first_conf   = cur_first_dist.probs[0];

            double dt_commit = now_ms() - tc0;
            stats.commit_ms += dt_commit;
            double step_ms = dt_draft + dt_verify + dt_commit;
            if (step_ms > 1.0) {
                ema_tok_ms = 0.80f * ema_tok_ms + 0.20f * (float)((double)n_commit / step_ms);
            }
            mtp_pos_ = seq_pos_;
            active_mtp_valid_ = seq_pos_;
            h_cur  = buf_h_mtp_a_;
            h_next = buf_h_mtp_b_;
            next_tok = new_root;
        }
    }

    stats.decode_ms = now_ms() - t_dec0;
    stats.generated_tokens = (int32_t)generated.size() - 1;
    if (stats.generated_tokens < 0) stats.generated_tokens = 0;
    return generated;
}

// ============================================================================
// Objective Cross-Entropy NLL & Perplexity Evaluator (chunks of M <= 8)
// ============================================================================
Qwen4Engine::PplResult Qwen4Engine::eval_perplexity(const std::vector<int32_t>& tokens, int32_t chunk_m) {
    PplResult res;
    if (tokens.size() < 2) return res;
    if (chunk_m < 1) chunk_m = 1;
    if (chunk_m > 8) chunk_m = 8;

    reset_state();
    const int32_t V = cfg_.vocab_size;
    std::vector<float> host_logits((size_t)chunk_m * V);
    double sum_nll = 0.0;
    int32_t n_eval = 0;
    const int32_t N = std::min((int32_t)tokens.size(), cfg_.max_context - 2);
    double t0 = now_ms();

    for (int32_t off = 0; off + 1 < N; ) {
        int32_t len = std::min(chunk_m, N - 1 - off);
        forward_backbone(tokens.data() + off, len, off, true, false, true, nullptr, nullptr);
        HIP_CHECK(hipMemcpy(host_logits.data(), buf_logits_, (size_t)len * V * sizeof(float), hipMemcpyDeviceToHost));
        for (int32_t m = 0; m < len; ++m) {
            int32_t target = tokens[off + m + 1];
            const float* row = host_logits.data() + (size_t)m * V;
            float max_v = row[0];
            for (int32_t i = 1; i < V; ++i) {
                if (row[i] > max_v) max_v = row[i];
            }
            double sum_exp = 0.0;
            for (int32_t i = 0; i < V; ++i) sum_exp += std::exp((double)(row[i] - max_v));
            double log_p = (double)(row[target] - max_v) - std::log(sum_exp);
            sum_nll += -log_p;
            n_eval++;
        }
        off += len;
    }
    res.ms       = now_ms() - t0;
    res.n_tokens = n_eval;
    res.nll      = (n_eval > 0) ? (sum_nll / n_eval) : 0.0;
    res.ppl      = std::exp(res.nll);
    return res;
}

} // namespace strix
