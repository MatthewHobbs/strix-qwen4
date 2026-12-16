#pragma once

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define STRIX_HD __host__ __device__
#else
#define STRIX_HD
#endif

namespace strix {

// ============================================================================
// Hardware-native gfx1151 (RDNA 3.5) Quantized Tensor Formats
// ============================================================================
// All formats use K-contiguous row-major layout [N, K] (or [E, N, K] for MoE)
// aligned for 128-bit coalesced Wave32 uint4 loads and direct hardware
// v_dot4_i32_iu8 (decode/verify) + v_wmma_i32_16x16x16_iu8_w32 (prefill).
// ============================================================================
enum class WeightFormat : uint8_t {
    NONE     = 0,
    F32      = 1,  // 4.000 B/w: small 1D norms, conv1d, ssm_a, dt_bias
    F16      = 2,  // 2.000 B/w: tiny linear projections (router, indexer, PLE proj)
    SQ8_G32  = 3,  // 1.0625 B/w: lossless repack of Q8_0 (int8 qs[N,K] + fp16 d[N,K/32])
    SQ4A_G32 = 4,  // 0.5625 B/w: lossless repack of Q4_K (u4 qs[N,K/2] + compact 16B super-block scales[N,K/256])
    SQ5A_G32 = 5,  // 0.6875 B/w: lossless repack of Q5_K (u4 ql[N,K/2] + u32 qh[N,K/32] + compact 16B scales[N,K/256])
    SQ6_G16  = 6,  // 0.8203 B/w: lossless repack of Q6_K (u4 ql[N,K/2] + u2 qh[N,K/4] + i8 sc[N,K/16] + fp16 d[N,K/256])
    IQ4_NL_HOST = 7, // 0.5625 B/w: host-mmap'd IQ4_NL table (token_embd, 20B Engram PLE)
    SQ4H_G32 = 8,  // 0.5625 B/w: HIGGS FWHT_32 Hadamard + Lloyd-Max 16-level sign-mag 4-bit (u4 qs[N,K/2] + fp16 d[N,K/32])
};

inline const char* weight_format_name(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::F32: return "F32";
        case WeightFormat::F16: return "F16";
        case WeightFormat::SQ8_G32: return "SQ8_G32";
        case WeightFormat::SQ4A_G32: return "SQ4A_G32";
        case WeightFormat::SQ5A_G32: return "SQ5A_G32";
        case WeightFormat::SQ6_G16: return "SQ6_G16";
        case WeightFormat::IQ4_NL_HOST: return "IQ4_NL_HOST";
        case WeightFormat::SQ4H_G32: return "SQ4H_G32";
        default: return "NONE";
    }
}

// ============================================================================
// Device Weight Matrix Descriptor (2D [N, K] or 3D [E, N, K])
// ============================================================================
// For 3D expert tensors (E=256), expert e starts at:
//   qs + e * stride_qs, qh + e * stride_qh, scales + e * stride_scales
// ============================================================================
struct WeightMatrix {
    WeightFormat fmt = WeightFormat::NONE;
    int32_t E = 1;       // Number of experts (1 for dense 2D weights)
    int32_t N = 0;       // Output features (rows)
    int32_t K = 0;       // Input features (cols, multiple of 32 for SQ*)

    // For SQ8 input projections only, qh holds optional low-byte and two-bit
    // code planes and d_super points at their FP16 dictionary in the same slab.
    void* qs      = nullptr; // Main quantized payloads (int8 / u4 / f16 / f32)
    void* qh      = nullptr; // High bits (SQ5A: uint32_t[N, K/32], SQ6: uint32_t[N, K/16])
    void* scales  = nullptr; // Scales (SQ8: half[N,K/32], SQ4A/SQ5A: uint4[N,K/256], SQ6: int8_t[N,K/16])
    void* d_super = nullptr; // Super-block scale (SQ6: half[N,K/256])

    size_t stride_qs      = 0; // Bytes per expert in qs
    size_t stride_qh      = 0; // Bytes per expert in qh
    size_t stride_scales  = 0; // Bytes per expert in scales
    size_t stride_d_super = 0; // Bytes per expert in d_super
    size_t total_bytes    = 0;
};

// ============================================================================
// Dynamic On-The-Fly Quantized Activation Buffer (ActQ8_G32)
// ============================================================================
// Group size = 32. Shared across all 4 quantized weight kernels!
//   qs[m, k]      : int8_t  [M, K]
//   d[m, g]       : half    [M, K/32]   (quantization scale: x ≈ d * qs)
//   sum16[m, g]   : half2   [M, K/32]   (.x = sum(x[0..15]), .y = sum(x[16..31]))
// ============================================================================
struct ActQ8 {
    int8_t*   qs    = nullptr;
    uint16_t* d     = nullptr; // __half*
    uint32_t* sum16 = nullptr; // __half2*
    int32_t   M     = 0;
    int32_t   K     = 0;
};

// ============================================================================
// Qwen4-35B-A3B Architectural Hyperparameters (parsed from GGUF)
// ============================================================================
struct Qwen4Config {
    int32_t vocab_size       = 248320;
    int32_t hidden_size      = 2048;
    int32_t num_layers       = 40;     // Backbone layers (0..39)
    int32_t num_mtp_layers   = 1;      // Layer 40 (blk.40.*)
    int32_t max_context      = 32768;  // Runtime KV capacity (model supports 1M)

    // Hyper-Connections (4-stream gated residual)
    int32_t hc_count         = 4;
    int32_t hc_lowrank       = 256;

    // QSA Full Attention (layers 3, 7, ..., 39 + MTP layer 40)
    int32_t num_q_heads      = 16;
    int32_t num_kv_heads     = 2;
    int32_t head_dim         = 256;
    int32_t rope_dim         = 64;     // partial_rotary_factor = 0.25
    float   rope_theta       = 10000000.0f;
    float   rms_norm_eps     = 1e-6f;

    // QSA Block-Pooled Indexer
    int32_t idx_n_heads      = 4;
    int32_t idx_kv_heads     = 1;
    int32_t idx_head_dim     = 128;
    int32_t idx_budget       = 2048;   // max selected tokens
    int32_t idx_compress     = 4;      // 4 tokens per pooled block -> 512 top blocks

    // Gated DeltaNet (30 recurrent linear attention layers)
    int32_t gdn_conv_kernel  = 4;
    int32_t gdn_num_k_heads  = 16;
    int32_t gdn_num_v_heads  = 32;
    int32_t gdn_head_dim     = 128;    // both k_head_dim and v_head_dim = 128

    // Mixture of Experts
    int32_t num_experts      = 256;
    int32_t num_experts_tok  = 8;
    int32_t moe_inter_size   = 512;
    int32_t shexp_inter_size = 512;

    // Per-Layer N-gram Embedding (PLE / Engram at layer idx 1 = 1-indexed layer 2)
    int32_t ple_layer_idx    = 1;      // 0-indexed layer index
    int32_t ple_ngram_size   = 3;
    int32_t ple_heads_ngram  = 8;      // 8 bigram + 8 trigram = 16 heads
    int32_t ple_head_dim     = 128;    // 16 * 128 = 2048
    int32_t ple_conv_kernel  = 4;
    int32_t ple_eos_token_id = 248044;
    int32_t eos_token_id     = 248046; // <|im_end|>
    std::vector<uint64_t> ple_multipliers;
    std::vector<int64_t>  ple_head_offsets;
    std::vector<int64_t>  ple_head_vocab_sizes;

    // Layer map: true = Gated DeltaNet (recurrent), false = QSA Full Attention
    std::vector<uint8_t> is_recurrent; // length num_layers + num_mtp_layers

    int32_t hc_dim()      const { return hc_count * hidden_size; }
    int32_t gdn_k_dim()   const { return gdn_num_k_heads * gdn_head_dim; }
    int32_t gdn_v_dim()   const { return gdn_num_v_heads * gdn_head_dim; }
    int32_t gdn_qkv_dim() const { return gdn_k_dim() * 2 + gdn_v_dim(); }
    int32_t ple_n_heads() const { return (ple_ngram_size - 1) * ple_heads_ngram; }
};

// Sampling parameters (defaults match official Qwen4-35B-A3B model card recommendations!)
struct SamplingParams {
    float    temperature        = 0.0f;  // 0.0 = exact greedy argmax (CLI bench default)
    float    top_p              = 0.95f;
    int32_t  top_k              = 20;    // Qwen4 model card: 20 (0 = disabled)
    float    min_p              = 0.0f;  // Qwen4 model card: 0.0
    float    presence_penalty   = 0.0f;  // Thinking: 0.0 | Non-thinking: 1.5
    float    repetition_penalty = 1.0f;  // Qwen4 model card: 1.0
    uint64_t seed               = 0;     // 0 = random_device seed

    bool greedy() const { return temperature <= 1e-6f; }

    static SamplingParams qwen4_thinking() {
        SamplingParams p;
        p.temperature        = 1.0f;
        p.top_p              = 0.95f;
        p.top_k              = 20;
        p.min_p              = 0.0f;
        p.presence_penalty   = 0.0f;
        p.repetition_penalty = 1.0f;
        return p;
    }

    static SamplingParams qwen4_non_thinking() {
        SamplingParams p;
        p.temperature        = 0.7f;
        p.top_p              = 0.80f;
        p.top_k              = 20;
        p.min_p              = 0.0f;
        p.presence_penalty   = 1.5f;
        p.repetition_penalty = 1.0f;
        return p;
    }
};

// Runtime options
struct EngineOptions {
    std::string model_path;            // Path to split 1 (00001-of-00002.gguf)
    std::string engram_path;           // Optional explicit path to split 2 (auto-detected if empty)
    std::string dflash2_dir;           // Optional HuggingFace DFlash2 draft model directory
    int32_t     dflash2_block = -1;    // Override DFlash2 block size (-1 = adaptive auto 4/6/8, 0 = config 8, 2..8 = fixed)
    std::string dflash2_quant = "sq8"; // DFlash2 weight quant: "sq8", "sq4", or "f16"
    int32_t     max_context   = 8192;  // Allocated QSA KV cache capacity
    int32_t     max_batch     = 2048;  // Max prefill chunk tokens (amortizes 23.35 GB MoE weights 4x!)
    int32_t     mtp_draft_k   = -1;    // Speculative draft tokens (-1 = adaptive auto 1..7, 0 = disable, 1..7 = fixed)
    bool        draft_lm_w4   = true;  // Lossless compact W4 shadow lm_head for MTP/DFlash2 drafting
    int32_t     draft_vocab   = 32768; // Lossless hot+context draft vocab size (0 = full 248K vocab)
    bool        turbo_w4      = false; // Re-quantize all layers to SQ4A_G32 for peak tok/s
    bool        higgs_w4      = false; // HIGGS FWHT_32 Hadamard + Lloyd-Max 4-bit on Q8_0 dense backbone layers (keeps MoE, MTP & lm_head lossless!)
    bool        warm_embeddings   = false; // Fault in mapped embedding tables before serving
    bool        use_engram    = true;  // Enable 20B Engram PLE table
    bool        use_hip_graph = false; // Optional HIP Graph capture for decode/MTP (--hip-graph)
    size_t      cache_ram_mb  = 12288; // Hybrid Radix Prefix Cache RAM budget in MB (default: 12 GB, 0 = off)
    bool        verbose       = false;
};

} // namespace strix
