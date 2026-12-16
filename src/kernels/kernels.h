#pragma once

#include "core/types.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace strix {

#if defined(__HIPCC__)
// ============================================================================
// Compact Lossless Super-Block Scale Unpack Helpers (Wave32 Broadcast-Friendly)
// ============================================================================
// SQ4A_G32 / SQ5A_G32: 1 uint4 (16B) per 256-elem super-block (8 groups of 32).
//   sb.x = half2(d, dmin), sb.y = sc_lo4[0..7], sb.z = mn_lo4[0..7],
//   sb.w = sc_hi2[0..7] (bits 0..15) | mn_hi2[0..7] (bits 16..31).
__device__ __forceinline__ float2 unpack_k4_scale(uint4 sb, int32_t sub) {
    const uint32_t sh4 = (uint32_t)(sub << 2);
    const uint32_t sh2 = (uint32_t)(sub << 1);
    const uint32_t sc  = ((sb.y >> sh4) & 0xFu) | (((sb.w >> sh2) & 0x3u) << 4);
    const uint32_t mn  = ((sb.z >> sh4) & 0xFu) | (((sb.w >> (sh2 + 16u)) & 0x3u) << 4);
    const float2   dd  = __half22float2(*reinterpret_cast<const __half2*>(&sb.x));
    return make_float2(dd.x * (float)sc, dd.y * (float)mn);
}

// Cooperative 8-lane super-block load: each lane loads 1 uint32 (4B instead of 16B!)
// and broadcasts across its 8-lane sub-group via single-cycle ds_swizzle_b32!
// Precondition: lanes (lane & ~7)..(lane | 7) share the same super-block address sb_ptr,
//               and sub == (lane & 7).
__device__ __forceinline__ float2 load_unpack_k4_scale_w8(const uint4* sb_ptr, int32_t sub) {
    const uint32_t w = reinterpret_cast<const uint32_t*>(sb_ptr)[sub & 3];
    uint4 sb;
    sb.x = __shfl(w, 0, 8);
    sb.y = __shfl(w, 1, 8);
    sb.z = __shfl(w, 2, 8);
    sb.w = __shfl(w, 3, 8);
    return unpack_k4_scale(sb, sub);
}

// SQ6_G16: int8_t[2] packed in uint16_t per 32-elem group + fp16 super-scale d per 256 elems.
__device__ __forceinline__ float2 unpack_k6_scale(uint16_t sc2, __half d_h) {
    const float  d  = __half2float(d_h);
    const int8_t s0 = (int8_t)(sc2 & 0xFFu);
    const int8_t s1 = (int8_t)(sc2 >> 8);
    return make_float2(d * (float)s0, d * (float)s1);
}

// HIGGS SQ4H_G32: 5-cycle register-only decode of 4 packed sign-magnitude nibbles
// into 4 signed int8 Lloyd-Max Gaussian codebook values via hardware v_perm_b32!
// Codebook magnitudes: {6, 18, 31, 44, 58, 75, 96, 127}, bit 3 = sign (1 = negative).
__device__ __forceinline__ int32_t decode_higgs4_x4(uint32_t nib4) {
    constexpr uint32_t LUT_LO = 0x2C1F1206u; // {6, 18, 31, 44}
    constexpr uint32_t LUT_HI = 0x7F604B3Au; // {58, 75, 96, 127}
    uint32_t mag  = __builtin_amdgcn_perm(LUT_HI, LUT_LO, nib4 & 0x07070707u);
    uint32_t sbit = (nib4 >> 3) & 0x01010101u;
    uint32_t smsk = sbit * 0xFFu;
    return (int32_t)((mag ^ smsk) + sbit);
}

// Exact 5-cycle Wave32 normalized Walsh-Hadamard transform (FWHT_32) in registers!
__device__ __forceinline__ float fwht32_wave(float v, int32_t lane) {
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float peer = __shfl_xor(v, stride, 32);
        v = (lane & stride) ? (peer - v) : (v + peer);
    }
    return v * 0.17677669529663688f; // 1 / sqrt(32)
}
#endif

// ============================================================================
// 1. Activation Quantization, RMSNorm, Argmax (quant_act.hip)
// ============================================================================
void launch_quantize_act_q8(
    const float* x, ActQ8 out, int32_t M, int32_t K, hipStream_t stream, bool fwht = false);

void launch_rmsnorm(
    const float* x, const float* w, float* out,
    int32_t M, int32_t D, int32_t group_size, float eps, hipStream_t stream);

void launch_rmsnorm_q8(
    const float* x, const float* w, float* out_f32, ActQ8 out_q8,
    int32_t M, int32_t D, int32_t group_size, float eps, hipStream_t stream, bool fwht = false);

void launch_argmax_batch(
    const float* logits, int32_t* out_ids, float* scratch_vals, int32_t* scratch_ids,
    int32_t M, int32_t V, hipStream_t stream, const int32_t* row_ids = nullptr,
    float* out_probs = nullptr);

// Exact 2-stage GPU Top-K logit extractor (1 <= K <= 64, single global pass over [M, V]!)
// Fuses presence_penalty + repetition_penalty (with exact per-row verify_batch awareness!).
constexpr int32_t TOPK_MAX_K = 64;
constexpr int32_t TOPK_STAGE1_BLOCKS = 64;

void launch_topk_logits_batch(
    const float* logits,
    float* out_vals, int32_t* out_ids,
    float* scratch_vals, int32_t* scratch_ids,
    int32_t M, int32_t V, int32_t K,
    hipStream_t stream,
    const int32_t* row_ids = nullptr,
    const uint8_t* seen_mask = nullptr,
    const int32_t* batch_tokens = nullptr,
    int32_t n_batch_prefix = 0,
    float presence_penalty = 0.0f,
    float repetition_penalty = 1.0f);

// ============================================================================
// 2. Hardware-Native Linear Dispatch: v_dot4 GEMV (M<=8) & v_wmma_i8 GEMM (M>=16)
// ============================================================================
// Computes Y[M, N] = X[M, K] @ W[N, K]^T (using ActQ8 for SQ* or float X for F16/F32)
void launch_gemv_dot4(
    const WeightMatrix& W, const ActQ8& X_q8, const float* X_f32,
    float* Y, int32_t M, hipStream_t stream,
    int32_t expert_idx = 0, float scale_out = 1.0f, bool accumulate = false);

// Indexed subset GEMV for lossless hot+context draft vocabulary (reads W[row_ids[0..V_sub-1], :])
void launch_gemv_dot4_indexed(
    const WeightMatrix& W, const ActQ8& X_q8,
    const int32_t* row_ids, int32_t V_sub,
    float* Y, int32_t M, hipStream_t stream);

void launch_gemm_wmma(
    const WeightMatrix& W, const ActQ8& X_q8, const float* X_f32,
    float* Y, int32_t M, hipStream_t stream,
    int32_t expert_idx = 0, float scale_out = 1.0f, bool accumulate = false);

// Smart dispatcher: selects v_dot4 GEMV (M<=12) or v_wmma_i8 GEMM (M>12)
inline void launch_linear(
    const WeightMatrix& W, const ActQ8& X_q8, const float* X_f32,
    float* Y, int32_t M, hipStream_t stream,
    int32_t expert_idx = 0, float scale_out = 1.0f, bool accumulate = false)
{
    if (M <= 12 || W.fmt == WeightFormat::F32) {
        launch_gemv_dot4(W, X_q8, X_f32, Y, M, stream, expert_idx, scale_out, accumulate);
    } else {
        launch_gemm_wmma(W, X_q8, X_f32, Y, M, stream, expert_idx, scale_out, accumulate);
    }
}

// ============================================================================
// 3. Fused Hyper-Connections (4-Stream Gated Residual) & MTP Input Prep
// ============================================================================
// Expand [M,2048] IQ4_NL directly into [M,4,2048] FP32 residuals.
void launch_iq4_hc_init(const uint8_t* packed, float* streams, int rows, hipStream_t stream);

void launch_hc_init(
    const float* emb, float* res_hc, int32_t M, int32_t H, int32_t hc_count, hipStream_t stream);

void launch_hc_split_silu_q8(
    const float* lo_inject, float* inject_scaled, ActQ8 lo_q8,
    int32_t M, int32_t hc_lowrank, int32_t hc_count, bool has_inject, hipStream_t stream, bool fwht = false);

void launch_hc_gate_collapse_q8(
    const float* xn, const float* gate, float* mixed_f32, ActQ8 mixed_q8,
    int32_t M, int32_t H, int32_t hc_count, hipStream_t stream, bool fwht = false);

// Fused HC_UP GEMV (K=256->8192) + sigmoid(gate)*xn + 4-stream mean collapse + ActQ8 (M <= 8)
// Fused HC_DOWN_INJECT (WPR=4, channel-swizzled) + Split + SiLU + Inject + ActQ8 in ONE kernel!
bool launch_hc_down_split_silu_q8(
    const WeightMatrix& w_down, ActQ8 xn_q8, float* lo_inject_scratch,
    float* inject_scaled, ActQ8 lo_q8,
    int32_t M, int32_t hc_lowrank, int32_t hc_count, bool has_inject, hipStream_t stream);

// Eliminates buf_gate_hc_ global traffic AND 80+ kernel launches per decode pass!
bool launch_hc_up_collapse_q8(
    const WeightMatrix& w_up, ActQ8 lo_q8, const float* xn,
    float* mixed_f32, ActQ8 mixed_q8,
    int32_t M, int32_t H, int32_t hc_count, hipStream_t stream, bool fwht_out = false);

void launch_hc_combine(
    float* res_hc, const float* sublayer_out, const float* inject_scaled,
    int32_t M, int32_t H, int32_t hc_count, hipStream_t stream);

// Decode only: sum nine MoE slots, inject into four streams, normalize and quantize.
// partial [M,9,2048] and xn [M,4,2048] must not overlap.
void launch_moe_combine(float* res, const float* partial, const float* inject, const float* norm,
                        float* xn, ActQ8 q, int M, float eps, hipStream_t stream);

void launch_hc_combine_rmsnorm_q8(
    float* res_hc, const float* sublayer_out, const float* inject_scaled,
    const float* next_norm_w, float* xn_f32, ActQ8 xn_q8,
    int32_t M, int32_t H, int32_t hc_count, float eps, hipStream_t stream, bool fwht = false);

void launch_mtp_eh_prep(
    const float* tok_emb, const float* h_4stream,
    const float* enorm_w, const float* hnorm_w,
    float* eh_cat_f32, ActQ8 eh_cat_q8,
    int32_t M, int32_t H, int32_t hc_count, float eps, hipStream_t stream);

// ============================================================================
// 4. Fused Multi-Token Register-Resident Gated DeltaNet
// ============================================================================
void launch_gdn_pre_conv_norm(
    const float* qkvz,          // [M, 12288] (first 8192 = qkv, last 4096 = z)
    const float* ba,            // [M, 64]    (first 32 = beta, last 32 = alpha)
    const float* conv_w,        // [8192, 4]  (GGUF layout [4, 8192] -> channel-major)
    const float* ssm_a,         // [32]       (-exp(A_log))
    const float* dt_bias,       // [32]
    const float* conv_state_in, // [8192, 3]  (3 previous tokens per channel)
    float* conv_state_out,      // [8192, 3]
    float* q_out,               // [M, 16, 128] (L2-normed & scaled by 1/sqrt(128))
    float* k_out,               // [M, 16, 128] (L2-normed)
    float* v_out,               // [M, 32, 128]
    float* z_out,               // [M, 32, 128]
    float* beta_out,            // [M, 32]
    float* decay_out,           // [M, 32] (exp(g))
    int32_t M, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    float eps, hipStream_t stream);

void launch_gdn_recurrence_fused(
    const float* q,             // [M, 16, 128]
    const float* k,             // [M, 16, 128]
    const float* v,             // [M, 32, 128]
    const float* z,             // [M, 32, 128]
    const float* beta,          // [M, 32]
    const float* decay,         // [M, 32]
    const float* ssm_norm_w,    // [128]
    const float* state_in,      // [32, 8, 2, 64, 16] (register-coalesced layout)
    float* state_out,           // [32, 8, 2, 64, 16] (may alias state_in)
    float* out_f32,             // [M, 4096]
    int32_t M, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    float eps, hipStream_t stream,
    const ActQ8* out_q8 = nullptr);

// Fast state-only replay for MTP partial acceptance rollback (a < K+1)
void launch_gdn_state_replay(
    const float* k, const float* v, const float* beta, const float* decay,
    float* state_inout, int32_t n_accept, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    hipStream_t stream);

// Fast conv1d state rewind for MTP partial acceptance (SoA [hist_len, channels], supports in-place!)
void launch_conv_state_rewind(
    const float* qkvz_batch, const float* prev_conv_state, float* new_conv_state,
    int32_t n_accept, int32_t channels, int32_t qkvz_stride, int32_t hist_len,
    hipStream_t stream);

// Preallocated 64B-aligned per-layer descriptor for 1-launch batched 30-layer speculative commit!
struct alignas(64) GdnReplayLayerDesc {
    const float* replay_k;
    const float* replay_v;
    const float* replay_beta;
    const float* replay_decay;
    const float* replay_qkvz;
    float*       gdn_state;
    float*       conv_state;
    uint64_t     pad0;
};

void launch_gdn_state_replay_batched(
    const GdnReplayLayerDesc* descs_dev, int32_t n_layers,
    int32_t n_accept, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    hipStream_t stream);

void launch_conv_state_rewind_batched(
    const GdnReplayLayerDesc* descs_dev, int32_t n_layers,
    int32_t n_accept, int32_t channels, int32_t qkvz_stride, int32_t hist_len,
    hipStream_t stream);

// Preallocated external GPU workspace hooks (eliminates all runtime lazy hipMalloc stalls!)
struct PreallocGdnWyWs {
    static constexpr int MAX_CHUNKS = 64;
    void* W       = nullptr; // [MAX_CHUNKS * 32 * 32 * 128] fp16
    void* U0      = nullptr; // [MAX_CHUNKS * 32 * 32 * 128] fp16
    void* Qs      = nullptr; // [MAX_CHUNKS * 32 * 32 * 128] fp16
    void* Kt      = nullptr; // [MAX_CHUNKS * 32 * 32 * 128] fp16
    void* Mcausal = nullptr; // [MAX_CHUNKS * 32 * 32 * 32]  fp16
    float* cdecay = nullptr; // [MAX_CHUNKS * 32]            fp32
};
void gdn_set_wy_workspace(const PreallocGdnWyWs* ws);

// ============================================================================
// 5. Qwen Sparse Attention (QSA) + Incremental Block-Pooled Indexer
// ============================================================================
void launch_qsa_prep_and_pool(
    const float* q_gate,       // [M, 16 * 512] interleaved [q(256) | gate(256)] per head
    const float* k_in,         // [M, 2 * 256]
    const float* v_in,         // [M, 2 * 256]
    const float* idx_q_in,     // [M, 4 * 128]
    const float* idx_k_in,     // [M, 128]
    const float* q_norm_w,     // [256]
    const float* k_norm_w,     // [256]
    const float* idx_q_norm_w, // [128]
    const float* idx_k_norm_w, // [128]
    float*  q_out,             // [M, 16, 256]
    float*  gate_out,          // [M, 16, 256]
    __half* k_cache,           // [max_ctx, 2, 256]
    __half* v_cache,           // [max_ctx, 2, 256]
    float*  idx_q_out,         // [M, 4, 128]
    __half* idx_k_raw_cache,   // [max_ctx, 128]
    __half* idx_k_pool_cache,  // [max_ctx / 4, 128]
    int32_t start_pos, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t rope_dim,
    int32_t idx_n_heads, int32_t idx_head_dim, int32_t compress_ratio,
    float rope_theta, float eps, hipStream_t stream,
    const int32_t* start_pos_dev = nullptr);

constexpr int32_t QSA_IDX_SCORE_STRIP = 128;

void launch_qsa_indexer_select(
    const float*  idx_q,           // [M, 4, 128]
    const __half* idx_k_pool_cache,// [max_blocks, 128]
    float*        block_scores,    // [M, max_blocks] scratch
    int32_t*      selected_blocks, // [M, 512] output top block ids
    int32_t*      num_selected,    // [M] count of selected blocks
    int32_t start_pos, int32_t M, int32_t idx_n_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t block_topk, hipStream_t stream);

void launch_qsa_flash_attn_gated(
    const float*   q,               // [M, 16, 256]
    const float*   gate,            // [M, 16, 256]
    const __half*  k_cache,         // [max_ctx, 2, 256]
    const __half*  v_cache,         // [max_ctx, 2, 256]
    const int32_t* selected_blocks, // [M, 512] (ignored if use_sparse == false)
    const int32_t* num_selected,    // [M]
    float*         out,             // [M, 4096]
    int32_t start_pos, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t compress_ratio, int32_t block_topk, bool use_sparse, hipStream_t stream,
    const int32_t* start_pos_dev = nullptr);

struct PreallocQsaSplitWs {
    static constexpr int MAX_TOTAL_SPLITS = 144;
    float* part_o = nullptr; // [MAX_TOTAL_SPLITS * 16 * 256]
    float* part_m = nullptr; // [MAX_TOTAL_SPLITS * 16]
    float* part_l = nullptr; // [MAX_TOTAL_SPLITS * 16]
};
void qsa_set_split_workspace(const PreallocQsaSplitWs* ws);

// ============================================================================
// 6. Fused MoE Router + Top-8 Routed Experts + Sigmoid-Gated Shared Expert
// ============================================================================
void launch_moe_router_topk(
    const float*  x,               // [M, 2048]
    const WeightMatrix& router_w,  // [256, 2048] F16/F32
    const float*  shexp_gate_w,    // [2048] F32
    int32_t*      topk_ids,        // [M, 8]
    float*        topk_weights,    // [M, 8]
    float*        shexp_gate_out,  // [M] (already sigmoided!)
    int32_t M, int32_t H, int32_t num_experts, int32_t top_k, hipStream_t stream);

void launch_moe_decode_fused(
    const ActQ8& X_q8,
    const float* X_f32,
    const WeightMatrix& gate_exps,
    const WeightMatrix& up_exps,
    const WeightMatrix& down_exps,
    const WeightMatrix& gate_shexp,
    const WeightMatrix& up_shexp,
    const WeightMatrix& down_shexp,
    const int32_t* topk_ids,       // [M, 8]
    const float*   topk_weights,   // [M, 8]
    const float*   shexp_gate,     // [M]
    float*         inter_f32,      // scratch [M * 9, 2048], holds the nine partial outputs
    ActQ8          inter_q8,       // scratch [M * 9, 512]
    float*         out_f32,        // [M, 2048], null defers reduction to launch_moe_combine
    int32_t M, int32_t top_k, hipStream_t stream,
    bool dedup_ready = false);

void launch_moe_prefill_grouped(
    const ActQ8&   X_q8,           // [M, 2048] already quantized by HC mix!
    const float*   X_f32,          // [M, 2048]
    const WeightMatrix& gate_exps,
    const WeightMatrix& up_exps,
    const WeightMatrix& down_exps,
    const WeightMatrix& gate_shexp,
    const WeightMatrix& up_shexp,
    const WeightMatrix& down_shexp,
    const int32_t* topk_ids_dev,   // [M, 8] GPU device pointer (ZERO host sync!)
    const float*   topk_w_dev,     // [M, 8] GPU device pointer
    const float*   shexp_gate,     // [M] device
    float*         scratch_buf,    // scratch for shared expert gate/up
    ActQ8          scratch_q8_inter,
    float*         out_f32,        // [M, 2048]
    int32_t M, int32_t top_k, int32_t num_experts, hipStream_t stream);

struct PreallocMoeWs {
    void*    dedup_table        = nullptr; // >= 4224 bytes, 128B aligned
    float*   router_logits      = nullptr; // [cap_router_floats]
    size_t   cap_router_floats  = 0;
    int32_t  cap_pairs          = 0;
    int32_t  cap_tiles          = 0;
    int32_t  cap_H              = 0;
    int32_t* tile_meta          = nullptr; // [cap_tiles * 3]
    int32_t* total_tiles        = nullptr; // [1]
    int32_t* sorted_tok         = nullptr; // [cap_pairs]
    int32_t* sorted_pair        = nullptr; // [cap_pairs]
    float*   sorted_w           = nullptr; // [cap_pairs]
    int8_t*  h_qs               = nullptr; // [cap_pairs * 512]
    void*    h_d                = nullptr; // [cap_pairs * 16] __half
    void*    h_sum16            = nullptr; // [cap_pairs * 16] __half2
    float*   partial_out        = nullptr; // [cap_pairs * cap_H]
};
void moe_set_workspaces(const PreallocMoeWs* ws);

// ============================================================================
// 7. Per-Layer N-Gram Embedding (PLE / Engram) Gate + Dilated Causal Conv1D
// ============================================================================
// Input contains value_count / 32 contiguous 18-byte IQ4_NL blocks.
void launch_expand_iq4(const uint8_t* packed, float* values, int value_count, hipStream_t stream);

void launch_ple_gate_and_conv(
    float*       res_hc,          // [M, 8192] in/out (adds gated + silu(conv))
    const float* ple_key_in,      // [M, 8192]
    const float* ple_val_in,      // [M, 2048]
    const float* norm_key_w,      // [8192]
    const float* norm_query_w,    // [8192]
    const float* norm_conv_w,     // [8192]
    const float* conv_w,          // [8192, 4] (GGUF [4, 8192] channel-major)
    const float* conv_state_in,   // [8192, 9] (hist = (4-1)*3 = 9)
    float*       conv_state_out,  // [8192, 9]
    float*       normed_hist_tmp, // [M, 8192] scratch for causal dilated conv
    int32_t M, int32_t H, int32_t hc_count, int32_t kernel_size, int32_t dilation,
    float eps, hipStream_t stream);

// ============================================================================
// 8. DFlash2 Block-Diffusion Speculative Drafter Kernels (dflash2.hip)
// ============================================================================
void launch_dflash2_pack_tap(
    const float* src, float* dst,
    int32_t M, int32_t H, int32_t n_taps, int32_t tap_idx, hipStream_t stream);

void launch_dflash2_grouped_conv_in(
    const float* x_norm, const float* delta, const float* base_kernel,
    float* out_f32, ActQ8 out_q8,
    int32_t B, int32_t H, int32_t group_size, hipStream_t stream);

void launch_dflash2_grouped_conv_add(
    const float* sub_out, const float* delta, const float* base_kernel,
    float* x_inout, int32_t B, int32_t H, int32_t group_size, hipStream_t stream);

void launch_dflash2_kv_commit_prep(
    const float* k_in, const float* v_in, const float* k_norm_w,
    __half* k_ring, __half* v_ring,
    int32_t start_pos, int32_t M, int32_t n_kv, int32_t ring_cap,
    float rope_theta, float eps, hipStream_t stream);

void launch_dflash2_qkv_prep(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, __half* k_ring, __half* v_ring,
    int32_t start_pos, int32_t B, int32_t n_q, int32_t n_kv, int32_t ring_cap,
    float rope_theta, float eps, hipStream_t stream);

void launch_dflash2_window_attn(
    const float* q, const __half* k_ring, const __half* v_ring, float* out,
    int32_t start_pos, int32_t min_valid_pos, int32_t B,
    int32_t n_q, int32_t n_kv, int32_t window, int32_t ring_cap, bool is_causal,
    hipStream_t stream);

void launch_dflash2_swiglu_q8(
    const float* gate, const float* up, float* out_f32, ActQ8 out_q8,
    int32_t B, int32_t I, hipStream_t stream);

void launch_dflash2_topk(
    const float* logits, float* chunk_vals, int32_t* chunk_ids,
    float* top_vals, int32_t* top_ids,
    int32_t D1, int32_t V, int32_t K, float output_multiplier, hipStream_t stream,
    const int32_t* row_ids = nullptr);

void launch_dflash2_selector_walk(
    const int32_t* cand_ids, const float* unary_logits, const float* sel_h,
    const uint16_t* pred_cb, const uint16_t* succ_cb,
    int32_t anchor_tok, int32_t D1, int32_t K, int32_t R,
    int32_t* draft_ids_out, hipStream_t stream);

struct PreallocDFlash2AttnWs {
    static constexpr int MAX_SPLITS = 20;
    float* part_o = nullptr; // [MAX_SPLITS * 8 * 16 * 128]
    float* part_m = nullptr; // [MAX_SPLITS * 8 * 16]
    float* part_l = nullptr; // [MAX_SPLITS * 8 * 16]
};
void dflash2_set_attn_workspace(const PreallocDFlash2AttnWs* ws);

} // namespace strix
