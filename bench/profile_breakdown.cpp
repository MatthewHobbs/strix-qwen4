#define private public
#include "model/qwen4_engine.h"
#undef private
#include "kernels/kernels.h"
#include <cstdio>
#include <vector>

using namespace strix;

struct Timer {
    hipEvent_t s, e;
    Timer()  { (void)hipEventCreate(&s); (void)hipEventCreate(&e); }
    ~Timer() { (void)hipEventDestroy(s); (void)hipEventDestroy(e); }
    void start(hipStream_t st) { (void)hipEventRecord(s, st); }
    float stop(hipStream_t st) {
        (void)hipEventRecord(e, st);
        (void)hipEventSynchronize(e);
        float ms = 0; (void)hipEventElapsedTime(&ms, s, e);
        return ms;
    }
};

static void profile_batch(Qwen4Engine& eng, int M, int start_pos, const char* label) {
    eng.reset_state();
    std::vector<int32_t> toks(M, 760);
    // Warmup 1 pass
    eng.forward_backbone(toks, 0, true, false, false, nullptr, nullptr);
    eng.reset_state();

    Timer tm;
    double t_hc = 0, t_gdn_proj = 0, t_gdn_rec = 0, t_qsa_proj = 0, t_qsa_attn = 0;
    double t_moe_router = 0, t_moe_ffn = 0, t_ple = 0, t_lmhead = 0, t_other = 0;

    auto& cfg = eng.cfg_;
    auto st = eng.stream_;
    const int H = cfg.hidden_size;

    eng.gather_token_embeddings(toks, (float*)eng.zc_tok_emb_.host_ptr);
    if (eng.ple_embd_src_) eng.gather_ple_engram(toks, (int32_t)eng.ple_tok_history_.size(), (float*)eng.zc_ple_emb_.host_ptr);

    tm.start(st);
    (void)hipMemcpyAsync(eng.buf_sub_out_, eng.zc_tok_emb_.host_ptr, (size_t)M*H*4, hipMemcpyHostToDevice, st);
    launch_hc_init(eng.buf_sub_out_, eng.buf_res_hc_, M, H, cfg.hc_count, st);
    t_other += tm.stop(st);

    for (int il = 0; il < cfg.num_layers; ++il) {
        auto& lw = eng.layers_[il];
        auto& lc = eng.caches_[il];

        if (lw.has_ple) {
            tm.start(st);
            (void)hipMemcpyAsync(eng.buf_mixed_, eng.zc_ple_emb_.host_ptr, (size_t)M*H*4, hipMemcpyHostToDevice, st);
            const bool ple_needs_q8 = (lw.ple_key.fmt != WeightFormat::F16 && lw.ple_key.fmt != WeightFormat::F32)
                                   || (lw.ple_value.fmt != WeightFormat::F16 && lw.ple_value.fmt != WeightFormat::F32);
            if (ple_needs_q8) launch_quantize_act_q8(eng.buf_mixed_, eng.q8_2048_, M, H, st);
            launch_linear(lw.ple_key, eng.q8_2048_, eng.buf_mixed_, eng.buf_ple_key_, M, st);
            launch_linear(lw.ple_value, eng.q8_2048_, eng.buf_mixed_, eng.buf_ple_val_, M, st);
            launch_ple_gate_and_conv(eng.buf_res_hc_, eng.buf_ple_key_, eng.buf_ple_val_,
                lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv, lw.ple_conv1d,
                eng.ple_conv_comm_, eng.ple_conv_comm_, eng.buf_ple_conv_in_,
                M, H, cfg.hc_count, cfg.ple_conv_kernel, cfg.ple_ngram_size, cfg.rms_norm_eps, st);
            t_ple += tm.stop(st);
        }

        tm.start(st);
        eng.run_hc_mix(eng.buf_res_hc_, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                       true, eng.buf_mixed_, eng.q8_2048_, eng.buf_inject_, M);
        t_hc += tm.stop(st);

        if (lw.is_recurrent) {
            tm.start(st);
            launch_linear(lw.attn_qkv_gate, eng.q8_2048_, eng.buf_mixed_, eng.buf_qkvz_, M, st);
            launch_linear(lw.ssm_beta_alpha, eng.q8_2048_, eng.buf_mixed_, eng.buf_ba_, M, st);
            t_gdn_proj += tm.stop(st);

            tm.start(st);
            launch_gdn_pre_conv_norm(eng.buf_qkvz_, eng.buf_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias,
                lc.conv_state_comm, lc.conv_state_comm,
                eng.buf_gdn_q_, eng.buf_gdn_k_, eng.buf_gdn_v_, eng.buf_gdn_z_, eng.buf_gdn_beta_, eng.buf_gdn_decay_,
                M, cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_head_dim, cfg.rms_norm_eps, st);
            launch_gdn_recurrence_fused(eng.buf_gdn_q_, eng.buf_gdn_k_, eng.buf_gdn_v_, eng.buf_gdn_z_,
                eng.buf_gdn_beta_, eng.buf_gdn_decay_, lw.ssm_norm, lc.gdn_state_comm, lc.gdn_state_comm, eng.buf_attn_out_,
                M, cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_head_dim, cfg.rms_norm_eps, st, &eng.q8_4096_);
            t_gdn_rec += tm.stop(st);

            tm.start(st);
            launch_linear(lw.ssm_out, eng.q8_4096_, eng.buf_attn_out_, eng.buf_sub_out_, M, st);
            t_gdn_proj += tm.stop(st);
        } else {
            tm.start(st);
            launch_linear(lw.attn_q, eng.q8_2048_, eng.buf_mixed_, eng.buf_qsa_qgate_, M, st);
            launch_linear(lw.attn_k, eng.q8_2048_, eng.buf_mixed_, eng.buf_qsa_k_, M, st);
            launch_linear(lw.attn_v, eng.q8_2048_, eng.buf_mixed_, eng.buf_qsa_v_, M, st);
            launch_linear(lw.idx_q_proj, eng.q8_2048_, eng.buf_mixed_, eng.buf_idx_q_raw_, M, st);
            launch_linear(lw.idx_k_proj, eng.q8_2048_, eng.buf_mixed_, eng.buf_idx_k_, M, st);
            t_qsa_proj += tm.stop(st);

            tm.start(st);
            launch_qsa_prep_and_pool(eng.buf_qsa_qgate_, eng.buf_qsa_k_, eng.buf_qsa_v_, eng.buf_idx_q_raw_, eng.buf_idx_k_,
                lw.attn_q_norm, lw.attn_k_norm, lw.idx_q_norm, lw.idx_k_norm, eng.buf_qsa_q_, eng.buf_qsa_gate_,
                lc.k_cache, lc.v_cache, eng.buf_idx_q_, lc.idx_k_raw, lc.idx_k_pool,
                start_pos, M, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rope_dim,
                cfg.idx_n_heads, cfg.idx_head_dim, cfg.idx_compress, cfg.rope_theta, cfg.rms_norm_eps, st);
            launch_qsa_flash_attn_gated(eng.buf_qsa_q_, eng.buf_qsa_gate_, lc.k_cache, lc.v_cache,
                eng.buf_idx_sel_, eng.buf_idx_nsel_, eng.buf_qsa_attn_out_,
                start_pos, M, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.idx_compress, 512, false, st);
            t_qsa_attn += tm.stop(st);

            tm.start(st);
            launch_quantize_act_q8(eng.buf_qsa_attn_out_, eng.q8_4096_, M, 4096, st);
            launch_linear(lw.attn_output, eng.q8_4096_, eng.buf_qsa_attn_out_, eng.buf_sub_out_, M, st);
            t_qsa_proj += tm.stop(st);
        }

        tm.start(st);
        launch_hc_combine(eng.buf_res_hc_, eng.buf_sub_out_, eng.buf_inject_, M, H, cfg.hc_count, st);
        eng.run_hc_mix(eng.buf_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                       true, eng.buf_mixed_, eng.q8_2048_, eng.buf_inject_, M);
        t_hc += tm.stop(st);

        tm.start(st);
        launch_moe_router_topk(eng.buf_mixed_, lw.ffn_gate_inp, lw.ffn_gate_inp_shexp,
            eng.buf_moe_ids_, eng.buf_moe_weights_, eng.buf_shexp_gate_,
            M, H, cfg.num_experts, cfg.num_experts_tok, st);
        t_moe_router += tm.stop(st);

        tm.start(st);
        if (M <= 8) {
            launch_moe_decode_fused(eng.q8_2048_, eng.buf_mixed_,
                lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
                lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                eng.buf_moe_ids_, eng.buf_moe_weights_, eng.buf_shexp_gate_,
                eng.buf_moe_scratch_, eng.q8_512_, eng.buf_sub_out_, M, cfg.num_experts_tok, st);
        } else {
            launch_moe_prefill_grouped(eng.q8_2048_, eng.buf_mixed_,
                lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
                lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                eng.buf_moe_ids_, eng.buf_moe_weights_,
                eng.buf_shexp_gate_, eng.buf_moe_scratch_, eng.q8_512_,
                eng.buf_sub_out_, M, 8, cfg.num_experts, st);
        }
        t_moe_ffn += tm.stop(st);

        tm.start(st);
        launch_hc_combine(eng.buf_res_hc_, eng.buf_sub_out_, eng.buf_inject_, M, H, cfg.hc_count, st);
        t_hc += tm.stop(st);
    }

    tm.start(st);
    int n_log = (M <= 8) ? M : 1;
    eng.run_hc_mix(eng.buf_res_hc_, eng.output_hc_norm_, eng.output_hc_down_, eng.output_hc_up_,
                   false, eng.buf_mixed_, eng.q8_2048_, nullptr, n_log);
    launch_linear(eng.lm_head_, eng.q8_2048_, eng.buf_mixed_, eng.buf_logits_, n_log, st);
    launch_argmax_batch(eng.buf_logits_, (int32_t*)eng.zc_argmax_ids_.dev_ptr,
                        eng.buf_argmax_v_, eng.buf_argmax_i_, n_log, cfg.vocab_size, st);
    t_lmhead += tm.stop(st);

    double tot = t_hc + t_gdn_proj + t_gdn_rec + t_qsa_proj + t_qsa_attn + t_moe_router + t_moe_ffn + t_ple + t_lmhead + t_other;
    printf("\n=== PROFILE: %s (M=%d, total=%.2f ms, %.1f tok/s) ===\n", label, M, tot, M * 1000.0 / tot);
    printf("  HyperConnections (80x) : %6.2f ms (%4.1f%%)\n", t_hc,         100*t_hc/tot);
    printf("  GDN Projections  (30x) : %6.2f ms (%4.1f%%)\n", t_gdn_proj,   100*t_gdn_proj/tot);
    printf("  GDN Recurrence   (30x) : %6.2f ms (%4.1f%%)\n", t_gdn_rec,    100*t_gdn_rec/tot);
    printf("  QSA Projections  (10x) : %6.2f ms (%4.1f%%)\n", t_qsa_proj,   100*t_qsa_proj/tot);
    printf("  QSA Attention    (10x) : %6.2f ms (%4.1f%%)\n", t_qsa_attn,   100*t_qsa_attn/tot);
    printf("  MoE Router       (40x) : %6.2f ms (%4.1f%%)\n", t_moe_router, 100*t_moe_router/tot);
    printf("  MoE FFN + Shared (40x) : %6.2f ms (%4.1f%%)\n", t_moe_ffn,    100*t_moe_ffn/tot);
    printf("  PLE Engram       ( 1x) : %6.2f ms (%4.1f%%)\n", t_ple,        100*t_ple/tot);
    printf("  LM Head + Argmax ( 1x) : %6.2f ms (%4.1f%%)\n", t_lmhead,     100*t_lmhead/tot);
}

int main(int argc, char** argv) {
    EngineOptions opts;
    const char* home = std::getenv("HOME");
    std::string default_model = (home ? std::string(home) : ".")
        + "/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    opts.model_path = (argc > 1 && argv[1][0] != '-') ? argv[1] : default_model;
    opts.mtp_draft_k = 3;
    Qwen4Engine eng;
    if (!eng.load(opts)) return 1;

    // Run heavy M=512 first so SMU DPM boosts sclk to 2900 MHz before profiling M=1/4/8!
    profile_batch(eng, 512,   0, "Prefill M=512");
    profile_batch(eng, 128,   0, "Prefill M=128");
    profile_batch(eng, 8,   128, "DFlash2 Verify M=8");
    profile_batch(eng, 4,   128, "MTP Verify M=4");
    profile_batch(eng, 1,   128, "Decode M=1");
    return 0;
}
