#include "kernels/moe_layout.h"
#include "core/types.h"
#include "core/memory.h"
#include "core/repacker.h"
#include "kernels/kernels.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strix;

static float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float ref_silu(float x) { return x / (1.0f + std::exp(-x)); }
static float ref_softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

static ActQ8 make_act_q8(GpuArena& a, int M, int K) {
    ActQ8 q;
    q.M = M; q.K = K;
    q.qs    = (int8_t*)  a.alloc((size_t)M * K);
    q.d     = (uint16_t*)a.alloc((size_t)M * (K / 32) * 2);
    q.sum16 = (uint32_t*)a.alloc((size_t)M * (K / 32) * 4);
    return q;
}

// ============================================================================
// Test 1: Synthetic GGUF Q8_0 / Q4_K / Q5_K / Q6_K Repack + GEMV (M=1,4) + WMMA (M=64,512)
//         Verifies numerical correctness AND benchmarks sustained GB/s & TOPS!
// ============================================================================
static bool test_quant_gemv_and_wmma(WeightPool& wp, GpuArena& arena, hipStream_t stream) {
    printf("\n=== Test 1: SQ8 / SQ4A / SQ5A / SQ6 Repack + v_dot4 GEMV + v_wmma_i8 GEMM ===\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    const int N = 4096, K = 2048;
    const int M_max = 512;

    std::vector<float> hX((size_t)M_max * K);
    for (auto& v : hX) v = udist(rng);

    float* dX = (float*)arena.alloc((size_t)M_max * K * 4);
    float* dY = (float*)arena.alloc((size_t)M_max * N * 4);
    ActQ8  qX = make_act_q8(arena, M_max, K);
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    launch_quantize_act_q8(dX, qX, M_max, K, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    struct TestCase { const char* name; GgmlType gtype; size_t blk_bytes; int blk_elems; };
    TestCase cases[] = {
        { "Q8_0 -> SQ8_G32 ", GgmlType::Q8_0,  34,  32 },
        { "Q4_K -> SQ4A_G32", GgmlType::Q4_K, 144, 256 },
        { "Q5_K -> SQ5A_G32", GgmlType::Q5_K, 176, 256 },
        { "Q6_K -> SQ6_G16 ", GgmlType::Q6_K, 210, 256 },
    };

    bool all_ok = true;
    for (auto& tc : cases) {
        size_t row_bytes = (size_t)(K / tc.blk_elems) * tc.blk_bytes;
        std::vector<uint8_t> raw((size_t)N * row_bytes);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t)bdist(rng);

        // Set well-conditioned FP16 scales in every block so values stay finite & O(1)
        for (int r = 0; r < N; ++r) {
            uint8_t* rp = raw.data() + r * row_bytes;
            int nb = K / tc.blk_elems;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = rp + b * tc.blk_bytes;
                uint16_t sc16 = fp32_to_fp16(0.01f + 0.02f * std::fabs(udist(rng)));
                uint16_t mn16 = fp32_to_fp16(0.01f + 0.02f * std::fabs(udist(rng)));
                if (tc.gtype == GgmlType::Q8_0) {
                    std::memcpy(bp, &sc16, 2);
                } else if (tc.gtype == GgmlType::Q4_K || tc.gtype == GgmlType::Q5_K) {
                    std::memcpy(bp, &sc16, 2);
                    std::memcpy(bp + 2, &mn16, 2);
                } else if (tc.gtype == GgmlType::Q6_K) {
                    std::memcpy(bp + 208, &sc16, 2);
                }
            }
        }

        GgufTensorInfo ti;
        ti.name = tc.name; ti.n_dims = 2; ti.dims[0] = K; ti.dims[1] = N;
        ti.type = tc.gtype; ti.data = raw.data(); ti.nbytes = raw.size();

        WeightMatrix W = repack_tensor_to_gpu(ti, wp);

        // Compute FP64 reference on first 16 rows of M=64
        const int check_M = 64, check_N = 128;
        std::vector<float> fW((size_t)check_N * K);
        for (int n = 0; n < check_N; ++n) {
            dequant_gguf_row(tc.gtype, raw.data() + n * row_bytes, fW.data() + n * K, K);
        }
        std::vector<float> refY((size_t)check_M * check_N, 0.0f);
        for (int m = 0; m < check_M; ++m) {
            for (int n = 0; n < check_N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)hX[(size_t)m * K + k] * (double)fW[(size_t)n * K + k];
                refY[(size_t)m * check_N + n] = (float)s;
            }
        }

        auto check_err = [&](int M_run, bool use_wmma) -> double {
            if (use_wmma) launch_gemm_wmma(W, qX, dX, dY, M_run, stream);
            else          launch_gemv_dot4(W, qX, dX, dY, M_run, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> got((size_t)M_run * N);
            HIP_CHECK(hipMemcpy(got.data(), dY, got.size() * 4, hipMemcpyDeviceToHost));
            double num = 0.0, den = 0.0;
            int cm = std::min(M_run, check_M);
            for (int m = 0; m < cm; ++m) {
                for (int n = 0; n < check_N; ++n) {
                    double diff = got[(size_t)m * N + n] - refY[(size_t)m * check_N + n];
                    double rval = refY[(size_t)m * check_N + n];
                    num += diff * diff;
                    den += rval * rval;
                }
            }
            return std::sqrt(num / (den + 1e-12));
        };

        double rel_m1   = check_err(1,  false);
        double rel_m4   = check_err(4,  false);
        double rel_wmma = check_err(64, true);

        // Benchmark M=1 GEMV BW, M=4 GEMV BW, and M=512 WMMA TOPS!
        auto bench = [&](int M_b, bool use_wmma, int reps) -> float {
            hipEvent_t s, e;
            HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
            for (int i = 0; i < 3; ++i) {
                if (use_wmma) launch_gemm_wmma(W, qX, dX, dY, M_b, stream);
                else          launch_gemv_dot4(W, qX, dX, dY, M_b, stream);
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipEventRecord(s, stream));
            for (int i = 0; i < reps; ++i) {
                if (use_wmma) launch_gemm_wmma(W, qX, dX, dY, M_b, stream);
                else          launch_gemv_dot4(W, qX, dX, dY, M_b, stream);
            }
            HIP_CHECK(hipEventRecord(e, stream));
            HIP_CHECK(hipEventSynchronize(e));
            float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, s, e));
            HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
            return ms / reps;
        };

        // Note: 4096x2048 weight fits in 32MB MALL, so also report effective BW
        float ms_m1   = bench(1,   false, 50);
        float ms_m4   = bench(4,   false, 50);
        float ms_m512 = bench(512, true,  20);
        double bw_m1  = (double)W.total_bytes / (ms_m1 * 1e6);
        double bw_m4  = (double)W.total_bytes / (ms_m4 * 1e6);
        double tops   = (2.0 * 512.0 * N * K) / (ms_m512 * 1e9);

        bool pass = (rel_m1 < 0.015 && rel_m4 < 0.015 && rel_wmma < 0.015);
        if (!pass) all_ok = false;
        printf("  [%s] %s | rel_err(M1=%.5f, M4=%.5f, WMMA64=%.5f) | M1=%.1f GB/s (%.3fms) | M4=%.1f GB/s (%.3fms) | WMMA512=%.2f TOPS (%.3fms)\n",
               pass ? "PASS" : "FAIL", tc.name, rel_m1, rel_m4, rel_wmma, bw_m1, ms_m1, bw_m4, ms_m4, tops, ms_m512);

        // Also verify HIGGS FWHT_32 Hadamard + Lloyd-Max 4-bit (SQ4H_G32) against the exact same Q8_0 reference!
        if (tc.gtype == GgmlType::Q8_0) {
            WeightMatrix Wh = repack_tensor_to_gpu(ti, wp, false, false, false, /*force_higgs_w4=*/true);
            ActQ8 qXh = make_act_q8(arena, M_max, K);
            launch_quantize_act_q8(dX, qXh, M_max, K, stream, /*fwht=*/true);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> got_m1, got_wm;
            auto check_h = [&](int M_run, bool use_wmma, std::vector<float>* save_row0 = nullptr) -> double {
                if (use_wmma) launch_gemm_wmma(Wh, qXh, dX, dY, M_run, stream);
                else          launch_gemv_dot4(Wh, qXh, dX, dY, M_run, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> got((size_t)M_run * N);
                HIP_CHECK(hipMemcpy(got.data(), dY, got.size() * 4, hipMemcpyDeviceToHost));
                if (save_row0) save_row0->assign(got.begin(), got.begin() + N);
                double num = 0.0, den = 0.0;
                int cm = std::min(M_run, check_M);
                for (int m = 0; m < cm; ++m) {
                    for (int n = 0; n < check_N; ++n) {
                        double diff = got[(size_t)m * N + n] - refY[(size_t)m * check_N + n];
                        double rval = refY[(size_t)m * check_N + n];
                        num += diff * diff;
                        den += rval * rval;
                    }
                }
                return std::sqrt(num / (den + 1e-12));
            };
            double hm1 = check_h(1, false, &got_m1), hm4 = check_h(4, false), hwm = check_h(64, true, &got_wm);
            double num_mw = 0.0, den_mw = 0.0;
            for (int n = 0; n < N; ++n) {
                double d = got_m1[n] - got_wm[n];
                num_mw += d * d; den_mw += (double)got_wm[n] * got_wm[n];
            }
            double rel_mw = std::sqrt(num_mw / (den_mw + 1e-12));
            auto bench_h = [&](int M_b, bool use_wmma, int reps) -> float {
                hipEvent_t s, e;
                HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
                for (int i = 0; i < 3; ++i) {
                    if (use_wmma) launch_gemm_wmma(Wh, qXh, dX, dY, M_b, stream);
                    else          launch_gemv_dot4(Wh, qXh, dX, dY, M_b, stream);
                }
                HIP_CHECK(hipStreamSynchronize(stream));
                HIP_CHECK(hipEventRecord(s, stream));
                for (int i = 0; i < reps; ++i) {
                    if (use_wmma) launch_gemm_wmma(Wh, qXh, dX, dY, M_b, stream);
                    else          launch_gemv_dot4(Wh, qXh, dX, dY, M_b, stream);
                }
                HIP_CHECK(hipEventRecord(e, stream));
                HIP_CHECK(hipEventSynchronize(e));
                float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, s, e));
                HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
                return ms / reps;
            };
            float h_m1 = bench_h(1, false, 50), h_m4 = bench_h(4, false, 50), h_m512 = bench_h(512, true, 20);
            // Theoretical 4-bit Lloyd-Max Gaussian SQNR with g=32 LSQ is ~21.4 dB (rel_err ~0.085 vs FP32 Q8_0),
            // and GEMV vs WMMA must agree to <1e-4!
            bool hpass = (hm1 < 0.095 && hm4 < 0.095 && hwm < 0.095 && rel_mw < 1e-4);
            if (!hpass) all_ok = false;
            printf("  [%s] Q8_0 -> SQ4H_G32 | rel_err(M1=%.5f, M4=%.5f, WMMA64=%.5f, M1vW=%.2e) | M1=%.1f GB/s (%.3fms) | M4=%.1f GB/s (%.3fms) | WMMA512=%.2f TOPS (%.3fms)\n",
                   hpass ? "PASS" : "FAIL", hm1, hm4, hwm, rel_mw,
                   (double)Wh.total_bytes / (h_m1 * 1e6), h_m1,
                   (double)Wh.total_bytes / (h_m4 * 1e6), h_m4,
                   (2.0 * 512.0 * N * K) / (h_m512 * 1e9), h_m512);
        }
    }
    return all_ok;
}

// ============================================================================
// Test 2: Register-Resident Multi-Token Gated DeltaNet + Speculative Replay
//         Verifies exact FP32 match to modeling_qwen4_exp.py lines 442-454!
// ============================================================================
static bool test_gated_deltanet(GpuArena& arena, hipStream_t stream) {
    printf("\n=== Test 2: Fused Register-Resident Gated DeltaNet + Speculative Replay ===\n");
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);

    const int M = 4, nk = 16, nv = 32, hd = 128;
    const int key_dim = nk * hd, val_dim = nv * hd, conv_dim = key_dim * 2 + val_dim;
    const float eps = 1e-6f;

    std::vector<float> h_qkvz(M * 12288), h_ba(M * 64), h_cw(conv_dim * 4);
    std::vector<float> h_a(nv), h_dt(nv), h_norm(hd), h_cstate(conv_dim * 3, 0.0f);
    for (auto& v : h_qkvz) v = udist(rng);
    for (auto& v : h_ba)   v = udist(rng);
    for (auto& v : h_cw)   v = udist(rng);
    for (auto& v : h_a)    v = -std::exp(udist(rng));
    for (auto& v : h_dt)   v = udist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * udist(rng);
    for (auto& v : h_cstate) v = udist(rng); // non-zero initial conv state (SoA [3, conv_dim] on GPU!)

    // CPU exact reference
    std::vector<float> ref_conv_out(M * conv_dim, 0.0f);
    std::vector<float> cs = h_cstate;
    for (int t = 0; t < M; ++t) {
        for (int c = 0; c < conv_dim; ++c) {
            float x = h_qkvz[t * 12288 + c];
            float y = ref_silu(cs[0 * conv_dim + c]*h_cw[c*4+0] + cs[1 * conv_dim + c]*h_cw[c*4+1] + cs[2 * conv_dim + c]*h_cw[c*4+2] + x*h_cw[c*4+3]);
            ref_conv_out[t * conv_dim + c] = y;
            cs[0 * conv_dim + c] = cs[1 * conv_dim + c]; cs[1 * conv_dim + c] = cs[2 * conv_dim + c]; cs[2 * conv_dim + c] = x;
        }
    }
    std::vector<float> S(nv * hd * hd, 0.0f);
    std::vector<float> S_after_2(nv * hd * hd, 0.0f);
    std::vector<float> ref_out(M * val_dim, 0.0f);

    for (int t = 0; t < M; ++t) {
        for (int vh = 0; vh < nv; ++vh) {
            int kh = vh % nk;
            float q[128], k[128], v[128], z[128];
            float qsq = 0, ksq = 0;
            for (int d = 0; d < 128; ++d) {
                q[d] = ref_conv_out[t * conv_dim + kh * 128 + d];
                k[d] = ref_conv_out[t * conv_dim + key_dim + kh * 128 + d];
                v[d] = ref_conv_out[t * conv_dim + 2 * key_dim + vh * 128 + d];
                z[d] = h_qkvz[t * 12288 + conv_dim + vh * 128 + d];
                qsq += q[d] * q[d]; ksq += k[d] * k[d];
            }
            float iq = 1.0f / std::sqrt(qsq + eps) / std::sqrt(128.0f);
            float ik = 1.0f / std::sqrt(ksq + eps);
            for (int d = 0; d < 128; ++d) { q[d] *= iq; k[d] *= ik; }

            float beta  = ref_sigmoid(h_ba[t * 64 + vh]);
            float decay = std::exp(h_a[vh] * ref_softplus(h_ba[t * 64 + nv + vh] + h_dt[vh]));

            float* Sh = S.data() + vh * 128 * 128;
            for (int i = 0; i < 128 * 128; ++i) Sh[i] *= decay;
            float kv_mem[128] = {};
            for (int ki = 0; ki < 128; ++ki)
                for (int vi = 0; vi < 128; ++vi)
                    kv_mem[vi] += Sh[ki * 128 + vi] * k[ki];
            for (int ki = 0; ki < 128; ++ki)
                for (int vi = 0; vi < 128; ++vi)
                    Sh[ki * 128 + vi] += k[ki] * ((v[vi] - kv_mem[vi]) * beta);
            float ov[128] = {};
            float osq = 0;
            for (int ki = 0; ki < 128; ++ki)
                for (int vi = 0; vi < 128; ++vi)
                    ov[vi] += Sh[ki * 128 + vi] * q[ki];
            for (int vi = 0; vi < 128; ++vi) osq += ov[vi] * ov[vi];
            float inv_r = 1.0f / std::sqrt(osq / 128.0f + eps);
            for (int vi = 0; vi < 128; ++vi) {
                ref_out[t * val_dim + vh * 128 + vi] = ov[vi] * inv_r * h_norm[vi] * ref_sigmoid(z[vi]);
            }
        }
        if (t == 1) S_after_2 = S;
    }

    // Run GPU kernels
    arena.reset();
    float *d_qkvz = (float*)arena.alloc(h_qkvz.size()*4);
    float *d_ba   = (float*)arena.alloc(h_ba.size()*4);
    float *d_cw   = (float*)arena.alloc(h_cw.size()*4);
    float *d_a    = (float*)arena.alloc(nv*4);
    float *d_dt   = (float*)arena.alloc(nv*4);
    float *d_norm = (float*)arena.alloc(hd*4);
    float *d_cs0  = (float*)arena.alloc(conv_dim*3*4);
    float *d_cs1  = (float*)arena.alloc(conv_dim*3*4);
    float *d_q    = (float*)arena.alloc(M*key_dim*4);
    float *d_k    = (float*)arena.alloc(M*key_dim*4);
    float *d_v    = (float*)arena.alloc(M*val_dim*4);
    float *d_z    = (float*)arena.alloc(M*val_dim*4);
    float *d_beta = (float*)arena.alloc(M*nv*4);
    float *d_dec  = (float*)arena.alloc(M*nv*4);
    float *d_s0   = (float*)arena.alloc(nv*hd*hd*4);
    float *d_s1   = (float*)arena.alloc(nv*hd*hd*4);
    float *d_out  = (float*)arena.alloc(M*val_dim*4);

    HIP_CHECK(hipMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ba,   h_ba.data(),   h_ba.size()*4,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cw,   h_cw.data(),   h_cw.size()*4,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_a,    h_a.data(),    nv*4,            hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dt,   h_dt.data(),   nv*4,            hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_norm, h_norm.data(), hd*4,            hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cs0, h_cstate.data(), conv_dim*3*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_s0,  0, nv*hd*hd*4));

    launch_gdn_pre_conv_norm(d_qkvz, d_ba, d_cw, d_a, d_dt, d_cs0, d_cs1, d_q, d_k, d_v, d_z, d_beta, d_dec, M, nk, nv, hd, eps, stream);
    launch_gdn_recurrence_fused(d_q, d_k, d_v, d_z, d_beta, d_dec, d_norm, d_s0, d_s1, d_out, M, nk, nv, hd, eps, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> got_out(M * val_dim);
    HIP_CHECK(hipMemcpy(got_out.data(), d_out, got_out.size()*4, hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) max_err = std::max(max_err, std::fabs(got_out[i] - ref_out[i]));

    // Test speculative replay of n_accept = 2 on d_s0 (which is still 0!)
    launch_gdn_state_replay(d_k, d_v, d_beta, d_dec, d_s0, 2, nk, nv, hd, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> got_s2(nv * hd * hd);
    HIP_CHECK(hipMemcpy(got_s2.data(), d_s0, got_s2.size()*4, hipMemcpyDeviceToHost));
    float max_s_err = 0.0f;
    for (int vh = 0; vh < nv; ++vh) {
        for (int ki = 0; ki < 128; ++ki) {
            for (int vi = 0; vi < 128; ++vi) {
                int vt = vi / 16, vl = vi % 16, khf = ki / 64, kl = ki % 64;
                size_t idx = ((((size_t)vh * 8 + vt) * 2 + khf) * 64 + kl) * 16 + vl;
                max_s_err = std::max(max_s_err, std::fabs(got_s2[idx] - S_after_2[(vh*128 + ki)*128 + vi]));
            }
        }
    }

    // Verify batched GDN replay + in-place SoA conv_state_rewind_batched (non-zero init conv state!)
    float* d_s_bat = (float*)arena.alloc(nv * hd * hd * 4);
    float* d_cs_bat = (float*)arena.alloc(conv_dim * 3 * 4);
    GdnReplayLayerDesc* d_desc = (GdnReplayLayerDesc*)arena.alloc(sizeof(GdnReplayLayerDesc));
    HIP_CHECK(hipMemset(d_s_bat, 0, nv * hd * hd * 4));
    std::vector<float> init_cs_soa(conv_dim * 3);
    for (size_t i = 0; i < init_cs_soa.size(); ++i) init_cs_soa[i] = udist(rng);
    HIP_CHECK(hipMemcpy(d_cs_bat, init_cs_soa.data(), init_cs_soa.size() * 4, hipMemcpyHostToDevice));
    GdnReplayLayerDesc h_desc{};
    h_desc.replay_k = d_k; h_desc.replay_v = d_v; h_desc.replay_beta = d_beta;
    h_desc.replay_decay = d_dec; h_desc.replay_qkvz = d_qkvz;
    h_desc.gdn_state = d_s_bat; h_desc.conv_state = d_cs_bat;
    HIP_CHECK(hipMemcpy(d_desc, &h_desc, sizeof(h_desc), hipMemcpyHostToDevice));
    launch_gdn_state_replay_batched(d_desc, 1, 2, nk, nv, hd, stream);
    launch_conv_state_rewind_batched(d_desc, 1, 2, conv_dim, 12288, 3, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> got_s_bat(nv * hd * hd), got_cs_bat(conv_dim * 3);
    HIP_CHECK(hipMemcpy(got_s_bat.data(), d_s_bat, got_s_bat.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_cs_bat.data(), d_cs_bat, got_cs_bat.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < got_s2.size(); ++i) max_s_err = std::max(max_s_err, std::fabs(got_s_bat[i] - got_s2[i]));
    float max_cs_err = 0.0f;
    // After n_accept=2 with hist_len=3: slot 0 = old slot 2, slot 1 = qkvz[0], slot 2 = qkvz[1]
    for (int c = 0; c < conv_dim; ++c) {
        max_cs_err = std::max(max_cs_err, std::fabs(got_cs_bat[0 * conv_dim + c] - init_cs_soa[2 * conv_dim + c]));
        max_cs_err = std::max(max_cs_err, std::fabs(got_cs_bat[1 * conv_dim + c] - h_qkvz[0 * 12288 + c]));
        max_cs_err = std::max(max_cs_err, std::fabs(got_cs_bat[2 * conv_dim + c] - h_qkvz[1 * 12288 + c]));
    }
    max_s_err = std::max(max_s_err, max_cs_err);

    // Benchmark 30-layer equivalent GDN throughput at M=1 and M=4!
    auto bench_gdn = [&](int Mb) -> float {
        hipEvent_t s, e; HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
        for (int i = 0; i < 5; ++i)
            launch_gdn_recurrence_fused(d_q, d_k, d_v, d_z, d_beta, d_dec, d_norm, d_s0, d_s1, d_out, Mb, nk, nv, hd, eps, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipEventRecord(s, stream));
        for (int i = 0; i < 100; ++i)
            launch_gdn_recurrence_fused(d_q, d_k, d_v, d_z, d_beta, d_dec, d_norm, d_s0, d_s1, d_out, Mb, nk, nv, hd, eps, stream);
        HIP_CHECK(hipEventRecord(e, stream)); HIP_CHECK(hipEventSynchronize(e));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, s, e));
        HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
        return ms / 100.0f;
    };
    float ms1 = bench_gdn(1);
    float ms4 = bench_gdn(4);
    double bw1 = (2.0 * nv * hd * hd * 4.0) / (ms1 * 1e6);
    bool pass = (max_err < 1e-4f && max_s_err < 1e-4f);
    printf("  [%s] GDN M=4 out_max_err=%.2e | Replay(a=2) state_max_err=%.2e | M=1: %.4f ms (%.1f GB/s) | M=4: %.4f ms (%.2fx amort)\n",
           pass ? "PASS" : "FAIL", max_err, max_s_err, ms1, bw1, ms4, (4.0f * ms1) / ms4);

    // Test 2B: Exact Chunked WY Parallel FP16 WMMA GDN (M=75 non-mult-32 accuracy + M=512 speed!)
    {
        std::uniform_real_distribution<float> u_dist(-1.0f, 1.0f);
        const int Mwy = 75;
        std::vector<float> hq(Mwy * key_dim), hk(Mwy * key_dim), hv(Mwy * val_dim), hz(Mwy * val_dim);
        std::vector<float> hb(Mwy * nv), hdec(Mwy * nv), s_ref(nv * 128 * 128, 0.0f);
        std::vector<float> wy_ref(Mwy * val_dim, 0.0f);
        for (int t = 0; t < Mwy; ++t) {
            for (int kh = 0; kh < nk; ++kh) {
                float qsq = 0, ksq = 0;
                for (int d = 0; d < 128; ++d) {
                    float qv = u_dist(rng), kv = u_dist(rng);
                    hq[(t*nk + kh)*128 + d] = qv; hk[(t*nk + kh)*128 + d] = kv;
                    qsq += qv*qv; ksq += kv*kv;
                }
                float iq = 1.0f / std::sqrt(qsq + eps) / std::sqrt(128.0f);
                float ik = 1.0f / std::sqrt(ksq + eps);
                for (int d = 0; d < 128; ++d) {
                    hq[(t*nk + kh)*128 + d] *= iq; hk[(t*nk + kh)*128 + d] *= ik;
                }
            }
            for (int vh = 0; vh < nv; ++vh) {
                hb[t*nv + vh] = ref_sigmoid(u_dist(rng));
                hdec[t*nv + vh] = std::exp(-0.2f * ref_softplus(u_dist(rng)));
                for (int d = 0; d < 128; ++d) {
                    hv[(t*nv + vh)*128 + d] = u_dist(rng);
                    hz[(t*nv + vh)*128 + d] = u_dist(rng);
                }
            }
        }
        // CPU exact reference over all 75 steps
        for (int t = 0; t < Mwy; ++t) {
            for (int vh = 0; vh < nv; ++vh) {
                int kh = vh % nk;
                const float* q = &hq[(t*nk + kh)*128];
                const float* k = &hk[(t*nk + kh)*128];
                const float* v = &hv[(t*nv + vh)*128];
                const float* z = &hz[(t*nv + vh)*128];
                float b = hb[t*nv + vh], dec = hdec[t*nv + vh];
                float* Sh = s_ref.data() + vh * 128 * 128;
                for (int i = 0; i < 128*128; ++i) Sh[i] *= dec;
                float kv_mem[128] = {};
                for (int ki = 0; ki < 128; ++ki)
                    for (int vi = 0; vi < 128; ++vi) kv_mem[vi] += Sh[ki*128 + vi] * k[ki];
                for (int ki = 0; ki < 128; ++ki)
                    for (int vi = 0; vi < 128; ++vi) Sh[ki*128 + vi] += k[ki] * ((v[vi] - kv_mem[vi]) * b);
                float ov[128] = {}, osq = 0;
                for (int ki = 0; ki < 128; ++ki)
                    for (int vi = 0; vi < 128; ++vi) ov[vi] += Sh[ki*128 + vi] * q[ki];
                for (int vi = 0; vi < 128; ++vi) osq += ov[vi] * ov[vi];
                float inv_r = 1.0f / std::sqrt(osq / 128.0f + eps);
                for (int vi = 0; vi < 128; ++vi)
                    wy_ref[t*val_dim + vh*128 + vi] = ov[vi] * inv_r * h_norm[vi] * ref_sigmoid(z[vi]);
            }
        }
        arena.reset();
        const int M512 = 512;
        float *dq = (float*)arena.alloc(M512 * key_dim * 4);
        float *dk = (float*)arena.alloc(M512 * key_dim * 4);
        float *dv = (float*)arena.alloc(M512 * val_dim * 4);
        float *dz = (float*)arena.alloc(M512 * val_dim * 4);
        float *db = (float*)arena.alloc(M512 * nv * 4);
        float *dd = (float*)arena.alloc(M512 * nv * 4);
        float *dn = (float*)arena.alloc(hd * 4);
        float *ds0 = (float*)arena.alloc(nv * hd * hd * 4);
        float *ds1 = (float*)arena.alloc(nv * hd * hd * 4);
        float *dout = (float*)arena.alloc(M512 * val_dim * 4);
        HIP_CHECK(hipMemset(dq, 0, M512 * key_dim * 4));
        HIP_CHECK(hipMemset(dk, 0, M512 * key_dim * 4));
        HIP_CHECK(hipMemset(dv, 0, M512 * val_dim * 4));
        HIP_CHECK(hipMemset(dz, 0, M512 * val_dim * 4));
        HIP_CHECK(hipMemset(db, 0, M512 * nv * 4));
        HIP_CHECK(hipMemset(dd, 0, M512 * nv * 4));
        HIP_CHECK(hipMemcpy(dq, hq.data(), hq.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dk, hk.data(), hk.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dv, hv.data(), hv.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dz, hz.data(), hz.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db, hb.data(), hb.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dd, hdec.data(), hdec.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dn, h_norm.data(), hd*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(ds0, 0, nv*hd*hd*4));

        launch_gdn_recurrence_fused(dq, dk, dv, dz, db, dd, dn, ds0, ds1, dout, Mwy, nk, nv, hd, eps, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got_wy(Mwy * val_dim), got_swy(nv * hd * hd);
        HIP_CHECK(hipMemcpy(got_wy.data(), dout, got_wy.size()*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_swy.data(), ds1, got_swy.size()*4, hipMemcpyDeviceToHost));

        float wy_out_err = 0.0f, wy_st_err = 0.0f;
        for (size_t i = 0; i < wy_ref.size(); ++i) wy_out_err = std::max(wy_out_err, std::fabs(got_wy[i] - wy_ref[i]));
        for (int vh = 0; vh < nv; ++vh)
            for (int ki = 0; ki < 128; ++ki)
                for (int vi = 0; vi < 128; ++vi) {
                    int vt = vi/16, vl = vi%16, khf = ki/64, kl = ki%64;
                    size_t idx = ((((size_t)vh*8 + vt)*2 + khf)*64 + kl)*16 + vl;
                    wy_st_err = std::max(wy_st_err, std::fabs(got_swy[idx] - s_ref[(vh*128 + ki)*128 + vi]));
                }

        // Benchmark M=512 Chunked WY WMMA!
        hipEvent_t s, e; HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
        for (int i = 0; i < 3; ++i)
            launch_gdn_recurrence_fused(dq, dk, dv, dz, db, dd, dn, ds0, ds1, dout, M512, nk, nv, hd, eps, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipEventRecord(s, stream));
        for (int i = 0; i < 30; ++i)
            launch_gdn_recurrence_fused(dq, dk, dv, dz, db, dd, dn, ds0, ds1, dout, M512, nk, nv, hd, eps, stream);
        HIP_CHECK(hipEventRecord(e, stream)); HIP_CHECK(hipEventSynchronize(e));
        float ms512 = 0; HIP_CHECK(hipEventElapsedTime(&ms512, s, e)); ms512 /= 30.0f;
        HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));

        bool wy_pass = (wy_out_err < 5e-3f && wy_st_err < 5e-3f);
        printf("  [%s] GDN Chunked-WY WMMA (M=75) out_max_err=%.2e | state_max_err=%.2e | M=512: %.4f ms (30L=%.1f ms!)\n",
               wy_pass ? "PASS" : "FAIL", wy_out_err, wy_st_err, ms512, ms512 * 30.0f);
        pass = pass && wy_pass;
    }
    return pass;
}

// ============================================================================
// Test 3: PLE Dilated Causal Conv1D (k=4, dilation=3, hist=9) + Gate Verification
// ============================================================================
static bool test_ple_engram(GpuArena& arena, hipStream_t stream) {
    printf("\n=== Test 3: PLE Engram Gated Injection + Dilated Conv1D (k=4, d=3) ===\n");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);

    const int M = 6, H = 2048, hc = 4, hc_dim = H * hc, K = 4, D = 3, hist = 9;
    const float eps = 1e-6f;
    std::vector<float> h_res(M * hc_dim), h_key(M * hc_dim), h_val(M * H);
    std::vector<float> h_nk(hc_dim), h_nq(hc_dim), h_nc(hc_dim), h_cw(hc_dim * K);
    for (auto& v : h_res) v = udist(rng);
    for (auto& v : h_key) v = udist(rng);
    for (auto& v : h_val) v = udist(rng);
    for (auto& v : h_nk)  v = 1.0f + 0.1f * udist(rng);
    for (auto& v : h_nq)  v = 1.0f + 0.1f * udist(rng);
    for (auto& v : h_nc)  v = 1.0f + 0.1f * udist(rng);
    for (auto& v : h_cw)  v = udist(rng);

    // CPU exact ref
    std::vector<float> ref_res = h_res;
    std::vector<float> conv_in(M * hc_dim);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < hc; ++c) {
            float sqk = 0, sqq = 0;
            for (int d = 0; d < H; ++d) {
                float kv = h_key[m*hc_dim + c*H + d], qv = h_res[m*hc_dim + c*H + d];
                sqk += kv*kv; sqq += qv*qv;
            }
            float ik = 1.0f / std::sqrt(sqk / H + eps);
            float iq = 1.0f / std::sqrt(sqq / H + eps);
            float dot = 0;
            for (int d = 0; d < H; ++d) {
                dot += (h_key[m*hc_dim + c*H + d] * ik * h_nk[c*H + d])
                     * (h_res[m*hc_dim + c*H + d] * iq * h_nq[c*H + d]);
            }
            float s = dot / std::sqrt((float)H);
            float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            float g = ref_sigmoid((s > 0 ? mag : (s < 0 ? -mag : 0.0f)));
            float sqg = 0;
            for (int d = 0; d < H; ++d) { float gv = g * h_val[m*H + d]; sqg += gv*gv; }
            float ig = 1.0f / std::sqrt(sqg / H + eps);
            for (int d = 0; d < H; ++d) {
                float gv = g * h_val[m*H + d];
                ref_res[m*hc_dim + c*H + d] += gv;
                conv_in[m*hc_dim + c*H + d] = gv * ig * h_nc[c*H + d];
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int ch = 0; ch < hc_dim; ++ch) {
            float acc = 0;
            for (int k = 0; k < K; ++k) {
                int src_t = m - (K - 1 - k) * D;
                float x = (src_t >= 0) ? conv_in[src_t * hc_dim + ch] : 0.0f;
                acc += x * h_cw[ch * K + k];
            }
            ref_res[m * hc_dim + ch] += ref_silu(acc);
        }
    }

    arena.reset();
    float *d_res = (float*)arena.alloc(h_res.size()*4);
    float *d_key = (float*)arena.alloc(h_key.size()*4);
    float *d_val = (float*)arena.alloc(h_val.size()*4);
    float *d_nk  = (float*)arena.alloc(hc_dim*4);
    float *d_nq  = (float*)arena.alloc(hc_dim*4);
    float *d_nc  = (float*)arena.alloc(hc_dim*4);
    float *d_cw  = (float*)arena.alloc(hc_dim*K*4);
    float *d_cs0 = (float*)arena.alloc(hc_dim*hist*4);
    float *d_cs1 = (float*)arena.alloc(hc_dim*hist*4);
    float *d_tmp = (float*)arena.alloc(M*hc_dim*4);

    HIP_CHECK(hipMemcpy(d_res, h_res.data(), h_res.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_key, h_key.data(), h_key.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_val, h_val.data(), h_val.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nk,  h_nk.data(),  hc_dim*4,       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nq,  h_nq.data(),  hc_dim*4,       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nc,  h_nc.data(),  hc_dim*4,       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cw,  h_cw.data(),  hc_dim*K*4,     hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_cs0, 0, hc_dim*hist*4));

    launch_ple_gate_and_conv(d_res, d_key, d_val, d_nk, d_nq, d_nc, d_cw, d_cs0, d_cs1, d_tmp, M, H, hc, K, D, eps, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> got_res(M * hc_dim);
    HIP_CHECK(hipMemcpy(got_res.data(), d_res, got_res.size()*4, hipMemcpyDeviceToHost));
    float max_err = 0;
    for (size_t i = 0; i < ref_res.size(); ++i) max_err = std::max(max_err, std::fabs(got_res[i] - ref_res[i]));
    bool pass = max_err < 1e-4f;
    printf("  [%s] PLE Gate + Dilated Conv1D (M=6, k=4, d=3): max_err = %.2e\n", pass ? "PASS" : "FAIL", max_err);
    return pass;
}

// ============================================================================
// Test 4: DFlash2 Kernels (Grouped Conv2, NeoX RoPE Window GQA, Top-16, Selector Walk)
// ============================================================================
static bool test_dflash2_kernels(GpuArena& arena, hipStream_t stream) {
    printf("\n=== Test 4: DFlash2 Grouped Conv2 + NeoX RoPE Sliding-Window GQA + Top-16 + Selector Walk ===\n");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int B = 8, H = 2048, G = 16, nG = H / G;
    std::vector<float> h_xn(B * H), h_delta(B * 4 * nG), h_base(4 * H), h_sub(B * H), h_res(B * H);
    for (auto& v : h_xn)    v = dist(rng);
    for (auto& v : h_delta) v = dist(rng) * 0.2f;
    for (auto& v : h_base)  v = dist(rng) * 0.5f;
    for (auto& v : h_sub)   v = dist(rng);
    for (auto& v : h_res)   v = dist(rng);

    std::vector<float> ref_in(B * H), ref_add = h_res;
    for (int t = 0; t < B; ++t) {
        for (int c = 0; c < H; ++c) {
            int g = c / G;
            float y = (h_base[c] + h_delta[t * 4 * nG + g]) * h_xn[t * H + c];
            if (t > 0) y += (h_base[H + c] + h_delta[t * 4 * nG + nG + g]) * h_xn[(t - 1) * H + c];
            ref_in[t * H + c] = y;
            float z = (h_base[2 * H + c] + h_delta[t * 4 * nG + 2 * nG + g]) * h_sub[t * H + c];
            if (t > 0) z += (h_base[3 * H + c] + h_delta[t * 4 * nG + 3 * nG + g]) * h_sub[(t - 1) * H + c];
            ref_add[t * H + c] += z;
        }
    }

    arena.reset();
    float *d_xn    = (float*)arena.alloc(h_xn.size()*4);
    float *d_delta = (float*)arena.alloc(h_delta.size()*4);
    float *d_base  = (float*)arena.alloc(h_base.size()*4);
    float *d_in    = (float*)arena.alloc(h_xn.size()*4);
    float *d_sub   = (float*)arena.alloc(h_sub.size()*4);
    float *d_res   = (float*)arena.alloc(h_res.size()*4);
    ActQ8 q8; q8.M = B; q8.K = H;
    q8.qs    = (int8_t*)  arena.alloc(B * H);
    q8.d     = (uint16_t*)arena.alloc(B * (H / 32) * 2);
    q8.sum16 = (uint32_t*)arena.alloc(B * (H / 32) * 4);

    HIP_CHECK(hipMemcpy(d_xn,    h_xn.data(),    h_xn.size()*4,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_delta, h_delta.data(), h_delta.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_base,  h_base.data(),  h_base.size()*4,  hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sub,   h_sub.data(),   h_sub.size()*4,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_res,   h_res.data(),   h_res.size()*4,   hipMemcpyHostToDevice));

    launch_dflash2_grouped_conv_in(d_xn, d_delta, d_base, d_in, q8, B, H, G, stream);
    launch_dflash2_grouped_conv_add(d_sub, d_delta, d_base, d_res, B, H, G, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> got_in(B * H), got_add(B * H);
    HIP_CHECK(hipMemcpy(got_in.data(),  d_in,  B * H * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_add.data(), d_res, B * H * 4, hipMemcpyDeviceToHost));
    float err_in = 0, err_add = 0;
    for (int i = 0; i < B * H; ++i) {
        err_in  = std::max(err_in,  std::fabs(got_in[i]  - ref_in[i]));
        err_add = std::max(err_add, std::fabs(got_add[i] - ref_add[i]));
    }

    // Top-16 + Rank-256 Bilinear Selector Walk test
    const int D1 = 7, V = 4096, K = 16, R = 256;
    std::vector<float>    h_logits(D1 * V), h_selh(D1 * R);
    std::vector<uint16_t> h_pred(V * R), h_succ(V * R);
    auto f32_to_bf16 = [](float x) -> uint16_t { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t)(u >> 16); };
    for (auto& v : h_logits) v = dist(rng) * 5.0f;
    for (auto& v : h_selh)   v = dist(rng) * 0.5f;
    for (auto& v : h_pred)   v = f32_to_bf16(dist(rng) * 0.5f);
    for (auto& v : h_succ)   v = f32_to_bf16(dist(rng) * 0.5f);

    // CPU exact Top-16 + greedy bilinear walk
    std::vector<int32_t> ref_cids(D1 * K), ref_path(D1);
    std::vector<float>   ref_cvals(D1 * K);
    int32_t anchor = 42, prev = anchor;
    for (int e = 0; e < D1; ++e) {
        std::vector<int32_t> idx(V);
        for (int i = 0; i < V; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            float va = h_logits[e * V + a], vb = h_logits[e * V + b];
            return (va != vb) ? (va > vb) : (a < b);
        });
        int best_c = 0; float best_s = -1e30f;
        for (int c = 0; c < K; ++c) {
            int cid = idx[c];
            ref_cids[e * K + c]  = cid;
            ref_cvals[e * K + c] = h_logits[e * V + cid];
            float dot = 0.0f;
            for (int r = 0; r < R; ++r) {
                dot += bf16_to_fp32(h_pred[prev * R + r]) * h_selh[e * R + r] * bf16_to_fp32(h_succ[cid * R + r]);
            }
            float sc = ref_cvals[e * K + c] + dot;
            if (sc > best_s) { best_s = sc; best_c = c; }
        }
        ref_path[e] = ref_cids[e * K + best_c];
        prev = ref_path[e];
    }

    float*    d_log  = (float*)   arena.alloc(h_logits.size() * 4);
    float*    d_cv   = (float*)   arena.alloc(D1 * 16 * K * 4);
    int32_t*  d_ci   = (int32_t*) arena.alloc(D1 * 16 * K * 4);
    float*    d_tv   = (float*)   arena.alloc(D1 * K * 4);
    int32_t*  d_ti   = (int32_t*) arena.alloc(D1 * K * 4);
    float*    d_sh   = (float*)   arena.alloc(h_selh.size() * 4);
    uint16_t* d_pr   = (uint16_t*)arena.alloc(h_pred.size() * 2);
    uint16_t* d_su   = (uint16_t*)arena.alloc(h_succ.size() * 2);
    int32_t*  d_outp = (int32_t*) arena.alloc(D1 * 4);

    HIP_CHECK(hipMemcpy(d_log, h_logits.data(), h_logits.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sh,  h_selh.data(),   h_selh.size()*4,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pr,  h_pred.data(),   h_pred.size()*2,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_su,  h_succ.data(),   h_succ.size()*2,   hipMemcpyHostToDevice));

    launch_dflash2_topk(d_log, d_cv, d_ci, d_tv, d_ti, D1, V, K, 1.0f, stream);
    launch_dflash2_selector_walk(d_ti, d_tv, d_sh, d_pr, d_su, anchor, D1, K, R, d_outp, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<int32_t> got_path(D1);
    HIP_CHECK(hipMemcpy(got_path.data(), d_outp, D1 * 4, hipMemcpyDeviceToHost));
    bool path_ok = (got_path == ref_path);

    // Sliding-Window GQA FlashAttention (16:2, head_dim=128, window=2048, ring_cap=4096, wraparound start_pos=5000!)
    const int nQ = 16, nKV = 2, HD = 128, win = 2048, rcap = 4096, spos = 5000, minp = spos - win;
    std::vector<float>    h_q(B * nQ * HD);
    std::vector<uint16_t> h_kr(rcap * nKV * HD), h_vr(rcap * nKV * HD);
    for (auto& v : h_q)  v = dist(rng) * 0.5f;
    for (auto& v : h_kr) v = fp32_to_fp16(dist(rng) * 0.5f);
    for (auto& v : h_vr) v = fp32_to_fp16(dist(rng) * 0.5f);

    std::vector<float> ref_attn(B * nQ * HD, 0.0f);
    const float sc = 1.0f / std::sqrt((float)HD);
    for (int t = 0; t < B; ++t) {
        int qpos = spos + t;
        int lo = std::max(minp, qpos - win + 1);
        int hi = qpos;
        for (int qh = 0; qh < nQ; ++qh) {
            int kh = qh / (nQ / nKV);
            float m = -1e30f;
            std::vector<float> scs(hi - lo + 1);
            for (int p = lo; p <= hi; ++p) {
                int slot = p & (rcap - 1);
                float dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += h_q[(t * nQ + qh) * HD + d] * fp16_to_fp32(h_kr[(slot * nKV + kh) * HD + d]);
                scs[p - lo] = dot * sc;
                m = std::max(m, scs[p - lo]);
            }
            float l = 0;
            for (int p = lo; p <= hi; ++p) { scs[p - lo] = std::exp(scs[p - lo] - m); l += scs[p - lo]; }
            for (int p = lo; p <= hi; ++p) {
                int slot = p & (rcap - 1);
                float w = scs[p - lo] / l;
                for (int d = 0; d < HD; ++d)
                    ref_attn[(t * nQ + qh) * HD + d] += w * fp16_to_fp32(h_vr[(slot * nKV + kh) * HD + d]);
            }
        }
    }

    float*  d_aq  = (float*) arena.alloc(h_q.size() * 4);
    __half* d_akr = (__half*)arena.alloc(h_kr.size() * 2);
    __half* d_avr = (__half*)arena.alloc(h_vr.size() * 2);
    float*  d_ao  = (float*) arena.alloc(h_q.size() * 4);
    HIP_CHECK(hipMemcpy(d_aq,  h_q.data(),  h_q.size()*4,  hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_akr, h_kr.data(), h_kr.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_avr, h_vr.data(), h_vr.size()*2, hipMemcpyHostToDevice));

    launch_dflash2_window_attn(d_aq, d_akr, d_avr, d_ao, spos, minp, B, nQ, nKV, win, rcap, true, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> got_attn(B * nQ * HD);
    HIP_CHECK(hipMemcpy(got_attn.data(), d_ao, got_attn.size()*4, hipMemcpyDeviceToHost));
    float attn_err = 0;
    for (size_t i = 0; i < ref_attn.size(); ++i) attn_err = std::max(attn_err, std::fabs(got_attn[i] - ref_attn[i]));

    hipEvent_t ea0, ea1; HIP_CHECK(hipEventCreate(&ea0)); HIP_CHECK(hipEventCreate(&ea1));
    HIP_CHECK(hipEventRecord(ea0, stream));
    for (int i = 0; i < 50; ++i)
        launch_dflash2_window_attn(d_aq, d_akr, d_avr, d_ao, spos, minp, B, nQ, nKV, win, rcap, true, stream);
    HIP_CHECK(hipEventRecord(ea1, stream)); HIP_CHECK(hipEventSynchronize(ea1));
    float attn_ms = 0; HIP_CHECK(hipEventElapsedTime(&attn_ms, ea0, ea1));
    HIP_CHECK(hipEventDestroy(ea0)); HIP_CHECK(hipEventDestroy(ea1));
    attn_ms /= 50.0f;

    bool pass = (err_in < 1e-5f && err_add < 1e-5f && path_ok && attn_err < 1e-4f);
    printf("  [%s] DFlash2 Conv2(in=%.2e, add=%.2e) | Top-16 + Selector: %s | WinAttn(2048): err=%.2e (%.3f ms/L, 5L=%.2f ms)\n",
           pass ? "PASS" : "FAIL", err_in, err_add, path_ok ? "EXACT (7/7)" : "FAIL", attn_err, attn_ms, 5.0f * attn_ms);
    return pass;
}

// ============================================================================
// Test 5: QSA 40-CU Split-KV Sparse Attention (ctx=8192, top-512 blocks, M=1 & M=8)
// ============================================================================
static bool test_qsa_split_kv(GpuArena& arena, hipStream_t stream) {
    printf("\n=== Test 5: QSA 40-CU Split-KV Sparse Attention (ctx=8192, top-512 blocks) ===\n");
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int M = 1, nQ = 16, nKV = 2, HD = 256, comp = 4, topk = 512, spos = 8190;
    const int max_ctx = 8196;
    std::vector<float>    h_q(M * nQ * HD), h_g(M * nQ * HD);
    std::vector<uint16_t> h_k(max_ctx * nKV * HD), h_v(max_ctx * nKV * HD);
    std::vector<int32_t>  h_sel(M * topk), h_nsel(M, topk);
    for (auto& v : h_q) v = dist(rng);
    for (auto& v : h_g) v = dist(rng);
    for (auto& v : h_k) v = fp32_to_fp16(dist(rng));
    for (auto& v : h_v) v = fp32_to_fp16(dist(rng));
    for (int i = 0; i < topk; ++i) h_sel[i] = i * 3 + 1; // strided sparse blocks across 8K ctx

    // Reference CPU sparse attention
    std::vector<float> ref_out(M * nQ * HD, 0.0f);
    const float sc = 1.0f / std::sqrt((float)HD);
    int n_comp = (spos + 1) / comp;
    std::vector<int> kv_list;
    for (int i = 0; i < topk; ++i)
        for (int c = 0; c < comp; ++c) kv_list.push_back(h_sel[i] * comp + c);
    for (int p = n_comp * comp; p <= spos; ++p) kv_list.push_back(p);

    for (int qh = 0; qh < nQ; ++qh) {
        int kh = qh / (nQ / nKV);
        float mx = -1e30f;
        std::vector<float> scs(kv_list.size());
        for (size_t idx = 0; idx < kv_list.size(); ++idx) {
            int p = kv_list[idx];
            float dot = 0;
            for (int d = 0; d < HD; ++d) dot += h_q[qh * HD + d] * fp16_to_fp32(h_k[(p * nKV + kh) * HD + d]);
            scs[idx] = dot * sc;
            mx = std::max(mx, scs[idx]);
        }
        float l = 0;
        for (size_t idx = 0; idx < kv_list.size(); ++idx) { scs[idx] = std::exp(scs[idx] - mx); l += scs[idx]; }
        for (size_t idx = 0; idx < kv_list.size(); ++idx) {
            int p = kv_list[idx];
            float w = scs[idx] / l;
            for (int d = 0; d < HD; ++d) ref_out[qh * HD + d] += w * fp16_to_fp32(h_v[(p * nKV + kh) * HD + d]);
        }
        for (int d = 0; d < HD; ++d) ref_out[qh * HD + d] *= ref_sigmoid(h_g[qh * HD + d]);
    }

    arena.reset();
    float*   d_q    = (float*)  arena.alloc(h_q.size() * 4);
    float*   d_g    = (float*)  arena.alloc(h_g.size() * 4);
    __half*  d_k    = (__half*) arena.alloc(h_k.size() * 2);
    __half*  d_v    = (__half*) arena.alloc(h_v.size() * 2);
    int32_t* d_sel  = (int32_t*)arena.alloc(h_sel.size() * 4);
    int32_t* d_nsel = (int32_t*)arena.alloc(h_nsel.size() * 4);
    float*   d_out  = (float*)  arena.alloc(h_q.size() * 4);
    HIP_CHECK(hipMemcpy(d_q,    h_q.data(),    h_q.size()*4,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_g,    h_g.data(),    h_g.size()*4,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k,    h_k.data(),    h_k.size()*2,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v,    h_v.data(),    h_v.size()*2,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sel,  h_sel.data(),  h_sel.size()*4,  hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nsel, h_nsel.data(), h_nsel.size()*4, hipMemcpyHostToDevice));

    launch_qsa_flash_attn_gated(d_q, d_g, d_k, d_v, d_sel, d_nsel, d_out, spos, M, nQ, nKV, HD, comp, topk, true, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> got(h_q.size());
    HIP_CHECK(hipMemcpy(got.data(), d_out, got.size()*4, hipMemcpyDeviceToHost));
    float err = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) err = std::max(err, std::fabs(got[i] - ref_out[i]));

    hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < 50; ++i)
        launch_qsa_flash_attn_gated(d_q, d_g, d_k, d_v, d_sel, d_nsel, d_out, spos, M, nQ, nKV, HD, comp, topk, true, stream);
    HIP_CHECK(hipEventRecord(e1, stream)); HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
    ms /= 50.0f;

    bool pass = (err < 1e-4f);
    printf("  [%s] QSA Split-KV Sparse (ctx=8190, M=1, top-512): err=%.2e | %.3f ms/L (10L=%.2f ms!)\n",
           pass ? "PASS" : "FAIL", err, ms, 10.0f * ms);
    return pass;
}

// ============================================================================
// Test 6: Exact 2-Stage GPU Top-K Logit Extractor + Fused Penalties (V=248320, M=7, K=20)
// ============================================================================
static bool test_topk_logits(GpuArena& arena, hipStream_t stream, int V, int K, bool indexed) {
    std::mt19937 rng(2026);
    std::normal_distribution<float> ndist(0.0f, 3.0f);

    const int32_t M = 7;
    std::vector<int32_t> ids(V);
    for (int i = 0; i < V; ++i) ids[i] = indexed ? V - 1 - i : i;
    const float pres_pen = 1.5f;
    std::vector<float> h_logits((size_t)M * V);
    for (auto& x : h_logits) x = ndist(rng);
    // Inject deliberate ties & extreme values across different blocks
    for (int m = 0; m < M; ++m) {
        h_logits[(size_t)m * V + 100]    = 18.5f;
        h_logits[(size_t)m * V + V / 2]  = 18.5f;
        h_logits[(size_t)m * V + V - 2] = 19.25f;
    }

    std::vector<uint8_t> h_seen(V, 0);
    h_seen[ids[V / 2]] = 1;
    std::vector<int32_t> h_batch = { ids[V - 2], ids[100], 17, 42, 999, 12345, 77777 };

    arena.reset();
    int32_t* d_ids = indexed ? (int32_t*)arena.alloc(V * sizeof(int32_t)) : nullptr;
    if (indexed) HIP_CHECK(hipMemcpy(d_ids, ids.data(), V * sizeof(int32_t), hipMemcpyHostToDevice));
    float*   d_logits = (float*)  arena.alloc((size_t)M * V * 4);
    float*   d_out_v  = (float*)  arena.alloc((size_t)M * K * 4);
    int32_t* d_out_i  = (int32_t*)arena.alloc((size_t)M * K * 4);
    float*   d_scr_v  = (float*)  arena.alloc((size_t)M * TOPK_STAGE1_BLOCKS * TOPK_MAX_K * 4);
    int32_t* d_scr_i  = (int32_t*)arena.alloc((size_t)M * TOPK_STAGE1_BLOCKS * TOPK_MAX_K * 4);
    uint8_t* d_seen   = (uint8_t*)arena.alloc((size_t)V);
    int32_t* d_batch  = (int32_t*)arena.alloc((size_t)M * 4);

    HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_seen,   h_seen.data(),   h_seen.size(),       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_batch,  h_batch.data(),  h_batch.size() * 4,  hipMemcpyHostToDevice));

    launch_topk_logits_batch(d_logits, d_out_v, d_out_i, d_scr_v, d_scr_i,
                             M, V, K, stream, d_ids, d_seen, d_batch, M, pres_pen, 1.0f);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float>   got_v((size_t)M * K);
    std::vector<int32_t> got_i((size_t)M * K);
    HIP_CHECK(hipMemcpy(got_v.data(), d_out_v, got_v.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_i.data(), d_out_i, got_i.size() * 4, hipMemcpyDeviceToHost));

    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        std::vector<std::pair<float, int32_t>> ref(V);
        for (int i = 0; i < V; ++i) {
            float v = h_logits[(size_t)m * V + i];
            bool seen = (h_seen[ids[i]] != 0);
            for (int b = 0; b <= m; ++b) if (h_batch[b] == ids[i]) seen = true;
            if (seen) v -= pres_pen;
            ref[i] = {v, ids[i]};
        }
        std::partial_sort(ref.begin(), ref.begin() + K, ref.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                          });
        for (int r = 0; r < K; ++r) {
            if (got_i[m * K + r] != ref[r].second || std::fabs(got_v[m * K + r] - ref[r].first) > 1e-5f) {
                mismatches++;
            }
        }
    }

    hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < 50; ++i) {
        launch_topk_logits_batch(d_logits, d_out_v, d_out_i, d_scr_v, d_scr_i,
                                 M, V, K, stream, d_ids, d_seen, d_batch, M, pres_pen, 1.0f);
    }
    HIP_CHECK(hipEventRecord(e1, stream)); HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
    ms /= 50.0f;

    bool pass = (mismatches == 0);
    printf("  [%s] GPU Top-K (M=7, V=%d, K=%d, pen=1.5): mismatches=%d | %.3f ms (%.1f us/row)\n",
           pass ? "PASS" : "FAIL", V, K, mismatches, ms, ms * 1000.0f / M);
    return pass;
}

// ============================================================================
// Test 7: HIGGS SQ4H_G32 + FWHT_32 HyperConnection Fused Kernels (M=1, M=4 HW vs M=64 WMMA)
// ============================================================================
static bool test_higgs_hc_kernels(WeightPool& wp, GpuArena& arena, hipStream_t stream) {
    printf("\n=== Test 7: HIGGS SQ4H_G32 + FWHT_32 HyperConnection Kernels (M=1,4 HW vs M=64 WMMA) ===\n");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    const int32_t M = 64, H = 2048, hc = 4, K_lo = 256, N_up = hc * H;
    // Build synthetic Q8_0 hc_up weight [8192, 256] and repack to SQ4H_G32
    const size_t row_bytes = (size_t)(K_lo / 32) * 34;
    std::vector<uint8_t> raw((size_t)N_up * row_bytes);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (int r = 0; r < N_up; ++r) {
        for (int b = 0; b < K_lo / 32; ++b) {
            uint8_t* bp = raw.data() + (size_t)r * row_bytes + b * 34;
            uint16_t sc16 = fp32_to_fp16(0.01f + 0.02f * std::fabs(udist(rng)));
            std::memcpy(bp, &sc16, 2);
            for (int i = 0; i < 32; ++i) ((int8_t*)(bp + 2))[i] = (int8_t)qdist(rng);
        }
    }
    GgufTensorInfo ti;
    ti.name = "hc_up_sq4h"; ti.n_dims = 2; ti.dims[0] = K_lo; ti.dims[1] = N_up;
    ti.type = GgmlType::Q8_0; ti.data = raw.data(); ti.nbytes = raw.size();

    WeightMatrix W_sq8 = repack_tensor_to_gpu(ti, wp, false, false, false, false);
    WeightMatrix W_h4  = repack_tensor_to_gpu(ti, wp, false, false, false, true);

    std::vector<float> h_lo((size_t)M * (K_lo + hc)), h_xn((size_t)M * N_up);
    for (auto& v : h_lo) v = udist(rng);
    for (auto& v : h_xn) v = udist(rng);

    arena.reset();
    float* d_lo       = (float*)arena.alloc(h_lo.size() * 4);
    float* d_inj      = (float*)arena.alloc((size_t)M * hc * 4);
    float* d_xn       = (float*)arena.alloc(h_xn.size() * 4);
    float* d_mix_ref  = (float*)arena.alloc((size_t)M * H * 4);
    float* d_mix_hw1  = (float*)arena.alloc((size_t)M * H * 4);
    float* d_mix_hw4  = (float*)arena.alloc((size_t)M * H * 4);
    float* d_mix_wmma = (float*)arena.alloc((size_t)M * H * 4);
    ActQ8  q_lo_plain = make_act_q8(arena, M, K_lo);
    ActQ8  q_lo_fwht  = make_act_q8(arena, M, K_lo);
    ActQ8  q_out_ref  = make_act_q8(arena, M, H);
    ActQ8  q_out_hw1  = make_act_q8(arena, M, H);
    ActQ8  q_out_wmma = make_act_q8(arena, M, H);

    HIP_CHECK(hipMemcpy(d_lo, h_lo.data(), h_lo.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xn, h_xn.data(), h_xn.size() * 4, hipMemcpyHostToDevice));

    // Reference SQ8 path (no FWHT) vs SQ4H_G32 + FWHT path across M=1 (HW), M=4 (HW), M=64 (WMMA)
    launch_hc_split_silu_q8(d_lo, d_inj, q_lo_plain, M, K_lo, hc, true, stream, /*fwht=*/false);
    launch_hc_split_silu_q8(d_lo, d_inj, q_lo_fwht,  M, K_lo, hc, true, stream, /*fwht=*/true);

    bool ok_ref  = launch_hc_up_collapse_q8(W_sq8, q_lo_plain, d_xn, d_mix_ref,  q_out_ref,  M, H, hc, stream, true);
    bool ok_hw1  = launch_hc_up_collapse_q8(W_h4,  q_lo_fwht,  d_xn, d_mix_hw1,  q_out_hw1,  1, H, hc, stream, true);
    bool ok_hw4  = launch_hc_up_collapse_q8(W_h4,  q_lo_fwht,  d_xn, d_mix_hw4,  q_out_hw1,  4, H, hc, stream, true);
    bool ok_wmma = launch_hc_up_collapse_q8(W_h4,  q_lo_fwht,  d_xn, d_mix_wmma, q_out_wmma, M, H, hc, stream, true);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> ref(M * H), hw1(H), hw4(4 * H), wm(M * H);
    std::vector<int8_t> oq_hw1(H), oq_wm(H);
    HIP_CHECK(hipMemcpy(ref.data(),    d_mix_ref,  ref.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hw1.data(),    d_mix_hw1,  hw1.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hw4.data(),    d_mix_hw4,  hw4.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(wm.data(),     d_mix_wmma, wm.size()  * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(oq_hw1.data(), q_out_hw1.qs,  H, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(oq_wm.data(),  q_out_wmma.qs, H, hipMemcpyDeviceToHost));

    auto rel_l2 = [](const float* a, const float* b, int n) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n; ++i) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return std::sqrt(num / (den + 1e-12));
    };
    double err_vs_sq8 = rel_l2(wm.data(), ref.data(), M * H);
    double err_m1_wm  = rel_l2(hw1.data(), wm.data(), H);
    double err_m4_wm  = rel_l2(hw4.data(), wm.data(), 4 * H);
    int max_q_diff = 0;
    for (int i = 0; i < H; ++i) max_q_diff = std::max(max_q_diff, std::abs((int)oq_hw1[i] - (int)oq_wm[i]));

    bool pass = ok_ref && ok_hw1 && ok_hw4 && ok_wmma
             && (err_vs_sq8 < 0.05) && (err_m1_wm < 1e-4) && (err_m4_wm < 1e-4) && (max_q_diff <= 1);
    printf("  [%s] HC_UP SQ4H_G32+FWHT | vs_SQ8=%.5f | M1vWMMA=%.2e | M4vWMMA=%.2e | FWHT_Q8_maxdiff=%d\n",
           pass ? "PASS" : "FAIL", err_vs_sq8, err_m1_wm, err_m4_wm, max_q_diff);
    return pass;
}

// Synthetic one-hot inputs let us choose every token's exact eight experts.
static bool test_router_slots(GpuArena& arena, hipStream_t stream) {
    constexpr int H = 2048;
    arena.reset();
    PreallocMoeWs ws;
    ws.dedup_table = arena.alloc(sizeof(MoeDedupTable));
    ws.cap_router_floats = 8 * 256;
    ws.router_logits = static_cast<float*>(arena.alloc(ws.cap_router_floats * sizeof(float)));
    moe_set_workspaces(&ws);
    WeightMatrix w;
    w.fmt = WeightFormat::F32;
    w.N = 256;
    w.K = H;
    w.qs = arena.alloc(256 * H * sizeof(float));
    auto* x = static_cast<float*>(arena.alloc(8 * H * sizeof(float)));
    auto* ids = static_cast<int*>(arena.alloc(64 * sizeof(int)));
    auto* weights = static_cast<float*>(arena.alloc(64 * sizeof(float)));
    auto* gates = static_cast<float*>(arena.alloc(8 * sizeof(float)));
    std::vector<float> input(8 * H), router(256 * H);
    for (int m = 0; m < 8; ++m) input[m * H + m] = 1;
    HIP_CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
    bool pass = true;
    // Complete overlap, partial overlap and all 64 experts distinct.
    for (int stride : {0, 3, 8}) {
        std::fill(router.begin(), router.end(), 0);
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 8; ++k) router[(m * stride + k) * H + m] = 10 - k;
        HIP_CHECK(hipMemcpy(w.qs, router.data(), router.size() * sizeof(float), hipMemcpyHostToDevice));
        for (int M = 2; M <= 8; ++M) {
            launch_moe_router_topk(x, w, x, ids, weights, gates, M, H, 256, 8, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            MoeDedupTable table;
            float scores[64];
            HIP_CHECK(hipMemcpy(&table, ws.dedup_table, sizeof(table), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(scores, weights, M * 8 * sizeof(float), hipMemcpyDeviceToHost));
            const int count = (M - 1) * stride + 8;
            pass &= table.n_uniq == count;
            for (int e = 0; e < count; ++e) {
                const auto& slot = table.slots[e];
                pass &= slot.exp_id == e;
                int n = 0;
                for (int m = 0; m < M; ++m) {
                    const int k = e - m * stride;
                    if (k < 0 || k >= 8) continue;
                    pass &= slot.tok_ids[n] == m && slot.inter_rows[n] == m * 9 + k
                         && slot.weights[n] == scores[m * 8 + k];
                    ++n;
                }
                pass &= slot.tok_cnt == n;
            }
        }
    }
    moe_set_workspaces(nullptr);
    printf("  [%s] MoE expert grouping, 21 routing patterns\n", pass ? "PASS" : "FAIL");
    return pass;
}

// Probe the three score-cache sizes and the streamed tail, including ties
// at the selection boundary. Only channel zero contributes to the dot product.
static bool test_indexer(GpuArena& arena, hipStream_t stream) {
    constexpr int M = 7, blocks = 65536, D = 128, heads = 4, keep = 512;
    arena.reset();
    std::vector<float> q(M * heads * D);
    std::vector<__half> k(blocks * D, __float2half(0.0f));
    for (int m = 0; m < M; ++m) q[m * heads * D] = m == 1 ? 0.0f : 1.0f;
    auto score = [](int b) { return (b * 37) % 1024; };
    for (int b = 0; b < blocks; ++b) k[b * D] = __float2half(static_cast<float>(score(b)));
    auto* query = static_cast<float*>(arena.alloc(q.size() * sizeof(float)));
    auto* keys = static_cast<__half*>(arena.alloc(k.size() * sizeof(__half)));
    auto* scores = static_cast<float*>(arena.alloc(M * blocks * sizeof(float)));
    auto* ids = static_cast<int*>(arena.alloc(M * keep * sizeof(int)));
    auto* counts = static_cast<int*>(arena.alloc(M * sizeof(int)));
    HIP_CHECK(hipMemcpy(query, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(keys, k.data(), k.size() * sizeof(__half), hipMemcpyHostToDevice));
    bool pass = true;
    for (int end : {2052, 8192, 8196, 32768, 32772, 131072, 131076, 262144}) {
        launch_qsa_indexer_select(query, keys, scores, ids, counts, end - M, M, heads, D, 4, keep, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        int selected[M][keep], sizes[M];
        HIP_CHECK(hipMemcpy(selected, ids, sizeof(selected), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(sizes, counts, sizeof(sizes), hipMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            const int valid = (end - M + m + 1) / 4;
            const int n = std::min(valid, keep);
            std::vector<int> reference(valid);
            for (int b = 0; b < valid; ++b) reference[b] = b;
            if (m != 1) {
                std::partial_sort(reference.begin(), reference.begin() + n, reference.end(),
                                  [&](int a, int b) {
                                      return score(a) == score(b) ? a < b : score(a) > score(b);
                                  });
                std::sort(reference.begin(), reference.begin() + n);
            }
            pass &= sizes[m] == n && std::equal(reference.begin(), reference.begin() + n, selected[m]);
        }
    }
    printf("  [%s] Sparse index selection, 56 rows including all-equal scores\n", pass ? "PASS" : "FAIL");
    return pass;
}

// Compare the compressed and plain SQ8 paths on the same weight bytes.
static bool test_scale_dictionary(WeightPool& pool, GpuArena& arena, hipStream_t stream) {
    arena.reset();
    constexpr int K = 2048, N = 12288, M = 5;
    constexpr size_t groups = N * K / 32;
    std::vector<uint8_t> raw(groups * 34);
    std::mt19937 rng(103);
    for (auto& b : raw) b = static_cast<uint8_t>(rng());
    for (size_t g = 0; g < groups; ++g) {
        const uint16_t bits = 0x1800 + (g < 1024 ? g : rng() % 1024);
        std::memcpy(raw.data() + g * 34, &bits, sizeof(bits));
    }
    GgufTensorInfo t;
    t.type = GgmlType::Q8_0;
    t.n_dims = 2;
    t.dims[0] = K;
    t.dims[1] = N;
    t.data = raw.data();
    t.nbytes = raw.size();
    WeightMatrix packed = repack_tensor_to_gpu(t, pool);
    WeightMatrix plain = packed;
    plain.qh = plain.d_super = nullptr;
    bool pass = packed.qh && packed.d_super;
    std::vector<float> x(M * K);
    for (auto& f : x) f = (int(rng() % 8192) - 4096) / 4096.f;
    auto* input = static_cast<float*>(arena.alloc(x.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(input, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    ActQ8 q = make_act_q8(arena, M, K);
    launch_quantize_act_q8(input, q, M, K, stream);
    auto* output = static_cast<float*>(arena.alloc(M * N * sizeof(float)));
    std::vector<float> ref(M * N), got(M * N);
    for (int m = 1; m <= M; ++m) {
        const size_t bytes = m * N * sizeof(float);
        launch_linear(plain, q, input, output, m, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(ref.data(), output, bytes, hipMemcpyDeviceToHost));
        launch_linear(packed, q, input, output, m, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(got.data(), output, bytes, hipMemcpyDeviceToHost));
        pass &= std::memcmp(ref.data(), got.data(), bytes) == 0;
    }
    const uint16_t extra = 0x2000;
    std::memcpy(raw.data() + 1024 * 34, &extra, sizeof(extra));
    auto fallback = repack_tensor_to_gpu(t, pool);
    pass &= !fallback.qh && !fallback.d_super;
    printf("  [%s] SQ8 dictionary, 1024/1025 scales and M=1..5\n", pass ? "PASS" : "FAIL");
    return pass;
}

static bool test_iq4_staging(GpuArena& arena, hipStream_t stream) {
    arena.reset();
    constexpr int rows = 7, H = 2048;
    std::vector<uint8_t> packed(rows * H / 32 * 18);
    std::mt19937 rng(777);
    for (auto& c : packed) c = static_cast<uint8_t>(rng());
    for (size_t offset = 0; offset < packed.size(); offset += 18) {
        uint16_t bits = static_cast<uint16_t>(rng() % 0x3800);
        if (offset % 36) bits |= 0x8000;
        std::memcpy(&packed[offset], &bits, sizeof(bits));
    }
    std::vector<float> ref(rows * H), got(4 * rows * H);
    dequant_gguf_row(GgmlType::IQ4_NL, packed.data(), ref.data(), rows * H);
    auto* input = static_cast<uint8_t*>(arena.alloc(packed.size()));
    auto* out = static_cast<float*>(arena.alloc(got.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(input, packed.data(), packed.size(), hipMemcpyHostToDevice));
    bool pass = true;
    for (int copies : {1, 4}) {
        if (copies == 1) launch_expand_iq4(input, out, rows * H, stream);
        else launch_iq4_hc_init(input, out, rows, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(got.data(), out, copies * rows * H * sizeof(float), hipMemcpyDeviceToHost));
        for (int row = 0; row < rows * copies; ++row) {
            pass &= std::memcmp(got.data() + row * H, ref.data() + row / copies * H, H * sizeof(float)) == 0;
        }
    }
    printf("  [%s] IQ4_NL embedding expansion and four-stream initialization\n", pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    WeightPool wp;
    GpuArena arena;
    arena.init(256ULL << 20, "test_arena");

    bool ok1 = test_quant_gemv_and_wmma(wp, arena, stream);
    bool ok2 = test_gated_deltanet(arena, stream);
    bool ok3 = test_ple_engram(arena, stream);
    bool ok4 = test_dflash2_kernels(arena, stream);
    bool ok5 = test_qsa_split_kv(arena, stream);
    bool ok6 = test_topk_logits(arena, stream, 248320, 20, false);
    ok6 &= test_topk_logits(arena, stream, 33792, 20, true);
    ok6 &= test_topk_logits(arena, stream, 49152, 1, true);
    ok6 &= test_topk_logits(arena, stream, 49153, 21, true);
    ok6 &= test_topk_logits(arena, stream, 248320, 64, false);
    bool ok7 = test_higgs_hc_kernels(wp, arena, stream);

    bool ok8 = test_router_slots(arena, stream);
    bool ok9 = test_indexer(arena, stream);
    bool ok10 = test_scale_dictionary(wp, arena, stream);
    bool ok11 = test_iq4_staging(arena, stream);
    HIP_CHECK(hipStreamDestroy(stream));
    bool all = ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9 && ok10 && ok11;
    printf("\nOverall Kernel Verification: %s\n", all ? "ALL PASSED" : "FAILED");
    return all ? 0 : 1;
}
