#include "kernels/moe_layout.h"
#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <vector>

namespace strix {

using moe_i8x4_vec = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using moe_i8_out   = __attribute__((__vector_size__(8 * sizeof(int32_t)))) int32_t;
using moe_f8_vec   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ float moe_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float moe_w32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float moe_h16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float moe_w16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float moe_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float moe_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1. 40-CU Single-Pass Multi-Token MoE Router GEMV (WPR=4 + 4KB Swizzle)
//    + Fused 1-Block Softmax Top-8 & Dedup Table Builder (100% Hardware Coherent!)
//    - Kernel 1 reads router_w ONCE for all M <= 8 tokens (zero atomics!)
//    - Kernel 2 computes Softmax + Top-8 + MoeDedupTable in 1 block (~3 us in MALL!)
// ============================================================================
static MoeDedupTable* g_prealloc_dedup_tbl      = nullptr;
static float*         g_prealloc_router_logits  = nullptr;
static size_t         g_prealloc_router_cap     = 0;

static MoeDedupTable* get_dedup_table() {
    if (g_prealloc_dedup_tbl) return g_prealloc_dedup_tbl;
    static MoeDedupTable* ptr = nullptr;
    if (!ptr) (void)hipMalloc(&ptr, sizeof(MoeDedupTable));
    return ptr;
}

template <typename WType, int MB>
__global__ void moe_router_gemv_wpr4_kernel(
    const float* __restrict__ X,
    const WType* __restrict__ router_w,
    const float* __restrict__ shexp_gate_w,
    float*       __restrict__ logits,
    float*       __restrict__ shexp_gate_out,
    int32_t H, int32_t num_experts)
{
    const int32_t row    = blockIdx.x; // 0..num_experts-1 = routed, num_experts = shared gate
    const int32_t wid    = threadIdx.x >> 5;
    const int32_t lane   = threadIdx.x & 31;
    const int32_t lstart = wid * 32 + lane; // 0..127 (WPR = 4)

    float acc[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) acc[t] = 0.0f;

    if (row < num_experts) {
        if constexpr (sizeof(WType) == 2) {
            const int32_t k_u4  = H >> 3;
            const bool    pow2  = (k_u4 & (k_u4 - 1)) == 0;
            const int32_t swz   = pow2 ? (((row & 7) << 5) & (k_u4 - 1)) : 0;
            const int32_t smask = pow2 ? (k_u4 - 1) : 0x7FFFFFFF;
            const uint4*  w_u4  = reinterpret_cast<const uint4*>(router_w + (size_t)row * H);

            for (int32_t i = lstart; i < k_u4; i += 128) {
                int32_t k8 = (i + swz) & smask;
                uint4 h8 = w_u4[k8];
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
                float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));

                #pragma unroll
                for (int t = 0; t < MB; t += 2) {
                    const float4* xf0 = reinterpret_cast<const float4*>(X + (size_t)t * H);
                    float4 x0a = xf0[k8 * 2 + 0];
                    float4 x1a = xf0[k8 * 2 + 1];
                    float4 x0b, x1b;
                    if (t + 1 < MB) {
                        const float4* xf1 = reinterpret_cast<const float4*>(X + (size_t)(t + 1) * H);
                        x0b = xf1[k8 * 2 + 0];
                        x1b = xf1[k8 * 2 + 1];
                    }
                    float d0 = fmaf(f0.x, x0a.x, fmaf(f0.y, x0a.y, fmaf(f1.x, x0a.z, fmaf(f1.y, x0a.w,
                               fmaf(f2.x, x1a.x, fmaf(f2.y, x1a.y, fmaf(f3.x, x1a.z, f3.y * x1a.w)))))));
                    acc[t] += d0;
                    if (t + 1 < MB) {
                        float d1 = fmaf(f0.x, x0b.x, fmaf(f0.y, x0b.y, fmaf(f1.x, x0b.z, fmaf(f1.y, x0b.w,
                                   fmaf(f2.x, x1b.x, fmaf(f2.y, x1b.y, fmaf(f3.x, x1b.z, f3.y * x1b.w)))))));
                        acc[t + 1] += d1;
                    }
                }
            }
        } else {
            const int32_t k_f4 = H >> 2;
            const float4* w_f4 = reinterpret_cast<const float4*>(router_w + (size_t)row * H);
            for (int32_t k4 = lstart; k4 < k_f4; k4 += 128) {
                float4 wv = w_f4[k4];
                #pragma unroll
                for (int t = 0; t < MB; ++t) {
                    float4 xv = reinterpret_cast<const float4*>(X + (size_t)t * H)[k4];
                    float d0 = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
                    acc[t] += d0;
                }
            }
        }
    } else {
        const int32_t k_f4 = H >> 2;
        const float4* w_f4 = reinterpret_cast<const float4*>(shexp_gate_w);
        for (int32_t k4 = lstart; k4 < k_f4; k4 += 128) {
            float4 wv = w_f4[k4];
            #pragma unroll
            for (int t = 0; t < MB; ++t) {
                float4 xv = reinterpret_cast<const float4*>(X + (size_t)t * H)[k4];
                float d0 = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
                acc[t] += d0;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MB; ++t) acc[t] = moe_w32_sum(acc[t]);

    __shared__ float sp[4][MB];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < MB; ++t) sp[wid][t] = acc[t];
    }
    __syncthreads();

    if (wid == 0 && lane == 0) {
        if (row < num_experts) {
            #pragma unroll
            for (int t = 0; t < MB; ++t) {
                logits[(size_t)t * num_experts + row] = sp[0][t] + sp[1][t] + sp[2][t] + sp[3][t];
            }
        } else {
            #pragma unroll
            for (int t = 0; t < MB; ++t) {
                shexp_gate_out[t] = moe_sigmoid(sp[0][t] + sp[1][t] + sp[2][t] + sp[3][t]);
            }
        }
    }
}

template <int MB>
__global__ void moe_softmax_topk_dedup_256_kernel(
    const float*   __restrict__ logits,
    int32_t*       __restrict__ topk_ids,
    float*         __restrict__ topk_weights,
    MoeDedupTable* __restrict__ tbl)
{
    const int32_t wid  = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;

    __shared__ int32_t s_ids[MB][8];
    __shared__ float   s_wts[MB][8];
    // Within one token all eight selected experts are distinct.
    __shared__ int16_t rank[MB][256];
    if constexpr (MB > 1) {
        for (int m = 0; m < MB; ++m) {
            rank[m][threadIdx.x] = -1;
            rank[m][threadIdx.x + 128] = -1;
        }
    }

    for (int32_t m = wid; m < MB; m += 4) {
        const float* row = logits + (size_t)m * 256;
        float v[8];
        float local_max = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = row[i * 32 + lane];
            local_max = fmaxf(local_max, v[i]);
        }
        float gmax = moe_w32_max(local_max);

        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = expf(v[i] - gmax);
            local_sum += v[i];
        }
        float inv_sum = 1.0f / moe_w32_sum(local_sum);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

        float   sel_w[8];
        int32_t sel_id[8];
        float   top_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float   best_v = -1.0f;
            int32_t best_e = 0, best_i = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (v[i] > best_v) { best_v = v[i]; best_e = i * 32 + lane; best_i = i; }
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float   ov = __shfl_xor(best_v, off, 32);
                int32_t oe = __shfl_xor(best_e, off, 32);
                if (ov > best_v || (ov == best_v && oe < best_e)) { best_v = ov; best_e = oe; }
            }
            if (lane == 0) { sel_id[k] = best_e; sel_w[k] = best_v; top_sum += best_v; }
            if ((best_e & 31) == lane && (best_e >> 5) == best_i) v[best_i] = -1.0f;
        }
        if (lane == 0) {
            float inv_top = (top_sum > 1e-12f) ? (1.0f / top_sum) : 0.125f;
            for (int k = 0; k < 8; ++k) {
                float w = sel_w[k] * inv_top;
                topk_ids[(size_t)m * 8 + k]     = sel_id[k];
                topk_weights[(size_t)m * 8 + k] = w;
                if constexpr (MB > 1) { s_ids[m][k] = sel_id[k]; s_wts[m][k] = w; }
            }
        }
    }

    if constexpr (MB > 1) {
        __syncthreads();
        const int pair = threadIdx.x;
        const int m = pair / 8;
        const int k = pair % 8;
        const bool valid = m < MB;
        const int e = valid ? s_ids[m][k] : 0;
        if (valid) rank[m][e] = k;
        __syncthreads();

        // Elect the earliest token for each expert, then compact the leaders
        // in original pair order across the two possible Wave32 groups.
        unsigned mask = 0;
        #pragma unroll
        for (int t = 0; t < MB; ++t) {
            if (rank[t][e] >= 0) mask |= 1u << t;
        }
        const bool leader = valid && !(mask & ((1u << m) - 1));
        const unsigned leaders = __ballot(leader);
        __shared__ int counts[2];
        if (lane == 0 && wid < 2) counts[wid] = __popc(leaders);
        __syncthreads();
        if (!tbl) return;
        if (pair == 0) tbl->n_uniq = counts[0] + counts[1];
        if (leader) {
            const int offset = wid == 0 ? 0 : counts[0];
            const int slot = offset + __popc(leaders & ((1u << lane) - 1));
            MoeExpertSlot& sl = tbl->slots[slot];
            sl.exp_id = e;
            sl.tok_cnt = __popc(mask);
            int n = 0;
            for (int t = 0; t < MB; ++t) {
                const int r = rank[t][e];
                if (r < 0) continue;
                sl.tok_ids[n] = t;
                sl.inter_rows[n] = t * 9 + r;
                sl.weights[n++] = s_wts[t][r];
            }
        }
    }
}

template <typename WType>
__global__ void moe_router_gemv_kernel(
    const float* __restrict__ x,
    const WType* __restrict__ router_w,
    const float* __restrict__ shexp_gate_w,
    float*       __restrict__ logits_out,
    float*       __restrict__ shexp_gate_out,
    int32_t M, int32_t H, int32_t num_experts)
{
    int32_t m    = blockIdx.y;
    int32_t wid  = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row  = blockIdx.x * 4 + wid;
    if (m >= M || row > num_experts) return;

    const float* xm = x + (size_t)m * H;
    float acc = 0.0f;
    if (row < num_experts) {
        if constexpr (sizeof(WType) == 2) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(router_w + (size_t)row * H);
            const float4* x_f4 = reinterpret_cast<const float4*>(xm);
            for (int32_t k8 = lane; k8 < (H >> 3); k8 += 32) {
                uint4 h8 = w_u4[k8];
                float4 x0 = x_f4[k8 * 2 + 0];
                float4 x1 = x_f4[k8 * 2 + 1];
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
                float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
                acc += f0.x*x0.x + f0.y*x0.y + f1.x*x0.z + f1.y*x0.w
                     + f2.x*x1.x + f2.y*x1.y + f3.x*x1.z + f3.y*x1.w;
            }
        } else {
            const float4* w_f4 = reinterpret_cast<const float4*>(router_w + (size_t)row * H);
            const float4* x_f4 = reinterpret_cast<const float4*>(xm);
            for (int32_t k4 = lane; k4 < (H >> 2); k4 += 32) {
                float4 wv = w_f4[k4], xv = x_f4[k4];
                acc += wv.x*xv.x + wv.y*xv.y + wv.z*xv.z + wv.w*xv.w;
            }
        }
        acc = moe_w32_sum(acc);
        if (lane == 0) logits_out[(size_t)m * num_experts + row] = acc;
    } else {
        const float4* w_f4 = reinterpret_cast<const float4*>(shexp_gate_w);
        const float4* x_f4 = reinterpret_cast<const float4*>(xm);
        for (int32_t k4 = lane; k4 < (H >> 2); k4 += 32) {
            float4 wv = w_f4[k4], xv = x_f4[k4];
            acc += wv.x*xv.x + wv.y*xv.y + wv.z*xv.z + wv.w*xv.w;
        }
        acc = moe_w32_sum(acc);
        if (lane == 0) shexp_gate_out[m] = moe_sigmoid(acc);
    }
}

__global__ void moe_softmax_topk_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t M, int32_t num_experts, int32_t top_k)
{
    int32_t m    = blockIdx.x;
    int32_t lane = threadIdx.x;
    if (m >= M) return;

    const float* row = logits + (size_t)m * num_experts;
    float v[8];
    float local_max = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t e = i * 32 + lane;
        v[i] = (e < num_experts) ? row[e] : -1e30f;
        local_max = fmaxf(local_max, v[i]);
    }
    float gmax = moe_w32_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t e = i * 32 + lane;
        v[i] = (e < num_experts) ? expf(v[i] - gmax) : 0.0f;
        local_sum += v[i];
    }
    float inv_sum = 1.0f / moe_w32_sum(local_sum);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

    float sel_w[8];
    int32_t sel_id[8];
    float top_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1.0f;
        int32_t best_e = 0, best_i = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best_v) { best_v = v[i]; best_e = i * 32 + lane; best_i = i; }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov   = __shfl_xor(best_v, off, 32);
            int32_t oe = __shfl_xor(best_e, off, 32);
            if (ov > best_v || (ov == best_v && oe < best_e)) { best_v = ov; best_e = oe; }
        }
        if (lane == 0) { sel_id[k] = best_e; sel_w[k] = best_v; top_sum += best_v; }
        if ((best_e & 31) == lane && (best_e >> 5) == best_i) v[best_i] = -1.0f;
    }

    if (lane == 0) {
        float inv_top = (top_sum > 1e-12f) ? (1.0f / top_sum) : (1.0f / (float)top_k);
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t)m * top_k + k]     = sel_id[k];
            topk_weights[(size_t)m * top_k + k] = sel_w[k] * inv_top;
        }
    }
}

static float* get_router_logits_buf(int32_t M, int32_t num_experts) {
    size_t need = (size_t)M * num_experts;
    if (g_prealloc_router_logits && need <= g_prealloc_router_cap) {
        return g_prealloc_router_logits;
    }
    static float* ptr = nullptr;
    static size_t cap = 0;
    if (need > cap) {
        if (ptr) (void)hipFree(ptr);
        cap = (need < 1024ULL * 256) ? (1024ULL * 256) : need;
        (void)hipMalloc(&ptr, cap * sizeof(float));
    }
    return ptr;
}

void launch_moe_router_topk(
    const float* x, const WeightMatrix& router_w, const float* shexp_gate_w,
    int32_t* topk_ids, float* topk_weights, float* shexp_gate_out,
    int32_t M, int32_t H, int32_t num_experts, int32_t top_k, hipStream_t stream)
{
    float* r_logits = get_router_logits_buf(M, num_experts);
    if (M <= 8 && num_experts == 256 && top_k == 8 && (H % 256 == 0)) {
        MoeDedupTable* tbl = get_dedup_table();
        auto launch_f = [&](auto m_tag) {
            constexpr int MB = decltype(m_tag)::value;
            if (router_w.fmt == WeightFormat::F16) {
                hipLaunchKernelGGL((moe_router_gemv_wpr4_kernel<__half, MB>), dim3(257), dim3(128), 0, stream,
                    x, reinterpret_cast<const __half*>(router_w.qs), shexp_gate_w, r_logits, shexp_gate_out, H, 256);
            } else {
                hipLaunchKernelGGL((moe_router_gemv_wpr4_kernel<float, MB>), dim3(257), dim3(128), 0, stream,
                    x, reinterpret_cast<const float*>(router_w.qs), shexp_gate_w, r_logits, shexp_gate_out, H, 256);
            }
            hipLaunchKernelGGL((moe_softmax_topk_dedup_256_kernel<MB>), dim3(1), dim3(128), 0, stream,
                r_logits, topk_ids, topk_weights, tbl);
        };
        if      (M == 1) launch_f(std::integral_constant<int, 1>{});
        else if (M == 2) launch_f(std::integral_constant<int, 2>{});
        else if (M == 3) launch_f(std::integral_constant<int, 3>{});
        else if (M == 4) launch_f(std::integral_constant<int, 4>{});
        else if (M == 5) launch_f(std::integral_constant<int, 5>{});
        else if (M == 6) launch_f(std::integral_constant<int, 6>{});
        else if (M == 7) launch_f(std::integral_constant<int, 7>{});
        else             launch_f(std::integral_constant<int, 8>{});
        return;
    }

    if (M <= 12) {
        int32_t gx = (num_experts + 1 + 3) >> 2;
        if (router_w.fmt == WeightFormat::F16) {
            hipLaunchKernelGGL((moe_router_gemv_kernel<__half>), dim3(gx, M), dim3(128), 0, stream,
                x, reinterpret_cast<const __half*>(router_w.qs), shexp_gate_w, r_logits, shexp_gate_out, M, H, num_experts);
        } else {
            hipLaunchKernelGGL((moe_router_gemv_kernel<float>), dim3(gx, M), dim3(128), 0, stream,
                x, reinterpret_cast<const float*>(router_w.qs), shexp_gate_w, r_logits, shexp_gate_out, M, H, num_experts);
        }
    } else {
        ActQ8 dummy{};
        launch_gemm_wmma(router_w, dummy, x, r_logits, M, stream);
        hipLaunchKernelGGL((moe_router_gemv_kernel<__half>), dim3(1, M), dim3(128), 0, stream,
            x, reinterpret_cast<const __half*>(router_w.qs), shexp_gate_w, r_logits, shexp_gate_out, M, H, 0);
    }
    hipLaunchKernelGGL(moe_softmax_topk_kernel, dim3(M), dim3(32), 0, stream,
                       r_logits, topk_ids, topk_weights, M, num_experts, top_k);
}

// ============================================================================
// 2. WPR=2 128-bit Coalesced Single-Burst Gate+Up (230 GB/s!) & Half-Wave Down
// ============================================================================
template <WeightFormat FMT, int NT_CAP>
__device__ __forceinline__ void dot_gate_up_wpr2(
    const uint8_t* g_qs_base, const uint8_t* g_qh_base, const uint8_t* g_sc_base, const uint8_t* g_ds_base,
    size_t g_sqs, size_t g_sqh, size_t g_ssc, size_t g_sds,
    const uint8_t* u_qs_base, const uint8_t* u_qh_base, const uint8_t* u_sc_base, const uint8_t* u_ds_base,
    size_t u_sqs, size_t u_sqh, size_t u_ssc, size_t u_sds,
    int32_t expert, int32_t row, int32_t K,
    const uint4* x_u4_base, const __half* x_d_base, const __half2* x_s_base,
    const int32_t* tok_list, int32_t n_toks,
    float g_acc[NT_CAP], float u_acc[NT_CAP], int32_t lstart)
{
    const int32_t n_groups = K >> 5;
    const int32_t n_sb     = K >> 8;
    const int32_t u4_str   = K >> 4;
    #pragma unroll
    for (int t = 0; t < NT_CAP; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

    auto step_nt = [&](auto fn_one) __attribute__((always_inline)) {
        if constexpr (NT_CAP == 1) {
            fn_one(0, tok_list[0]);
        } else if constexpr (NT_CAP == 2) {
            fn_one(0, tok_list[0]);
            fn_one(1, tok_list[1]);
        } else {
            for (int t = 0; t < n_toks; ++t) fn_one(t, tok_list[t]);
        }
    };

    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4*  gr = reinterpret_cast<const uint4*>(g_qs_base + (size_t)expert * g_sqs) + (size_t)row * u4_str;
        const __half* gs = reinterpret_cast<const __half*>(g_sc_base + (size_t)expert * g_ssc) + (size_t)row * n_groups;
        const uint4*  ur = reinterpret_cast<const uint4*>(u_qs_base + (size_t)expert * u_sqs) + (size_t)row * u4_str;
        const __half* us = reinterpret_cast<const __half*>(u_sc_base + (size_t)expert * u_ssc) + (size_t)row * n_groups;

        const bool    pow2  = (u4_str & (u4_str - 1)) == 0;
        const int32_t swz   = pow2 ? (((row & 3) << 5) & (u4_str - 1)) : 0;
        const int32_t smask = pow2 ? (u4_str - 1) : 0x7FFFFFFF;

        for (int32_t i = lstart; i < u4_str; i += 64) {
            int32_t idx = (i + swz) & smask;
            int32_t g   = idx >> 1;
            uint4 wg = gr[idx], wu = ur[idx];
            float sg = __half2float(gs[g]), su = __half2float(us[g]);
            step_nt([&](int t, int32_t mt) __attribute__((always_inline)) {
                uint4 x = x_u4_base[(size_t)mt * u4_str + idx];
                float xd = __half2float(x_d_base[(size_t)mt * n_groups + g]);
                int32_t dg = __builtin_amdgcn_sudot4(true, (int32_t)wg.x, true, (int32_t)x.x, 0,  false);
                dg = __builtin_amdgcn_sudot4(true, (int32_t)wg.y, true, (int32_t)x.y, dg, false);
                dg = __builtin_amdgcn_sudot4(true, (int32_t)wg.z, true, (int32_t)x.z, dg, false);
                dg = __builtin_amdgcn_sudot4(true, (int32_t)wg.w, true, (int32_t)x.w, dg, false);
                int32_t du = __builtin_amdgcn_sudot4(true, (int32_t)wu.x, true, (int32_t)x.x, 0,  false);
                du = __builtin_amdgcn_sudot4(true, (int32_t)wu.y, true, (int32_t)x.y, du, false);
                du = __builtin_amdgcn_sudot4(true, (int32_t)wu.z, true, (int32_t)x.z, du, false);
                du = __builtin_amdgcn_sudot4(true, (int32_t)wu.w, true, (int32_t)x.w, du, false);
                g_acc[t] = fmaf((float)dg, sg * xd, g_acc[t]);
                u_acc[t] = fmaf((float)du, su * xd, u_acc[t]);
            });
        }
    } else if constexpr (FMT == WeightFormat::SQ4A_G32) {
        const uint4* gr  = reinterpret_cast<const uint4*>(g_qs_base + (size_t)expert * g_sqs) + (size_t)row * n_groups;
        const uint4* gsb = reinterpret_cast<const uint4*>(g_sc_base + (size_t)expert * g_ssc) + (size_t)row * n_sb;
        const uint4* ur  = reinterpret_cast<const uint4*>(u_qs_base + (size_t)expert * u_sqs) + (size_t)row * n_groups;
        const uint4* usb = reinterpret_cast<const uint4*>(u_sc_base + (size_t)expert * u_ssc) + (size_t)row * n_sb;

        const bool    pow2  = (n_groups & (n_groups - 1)) == 0;
        const int32_t swz   = pow2 ? (((row & 1) << 5) & (n_groups - 1)) : 0;
        const int32_t smask = pow2 ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lstart; gi < n_groups; gi += 64) {
            int32_t g = (gi + swz) & smask;
            uint4 wg = gr[g], wu = ur[g];
            float2 sg = load_unpack_k4_scale_w8(&gsb[g >> 3], g & 7);
            float2 su = load_unpack_k4_scale_w8(&usb[g >> 3], g & 7);

            // Low-VGPR decode: unpack gate, dot, then unpack up into same registers!
            step_nt([&](int t, int32_t mt) __attribute__((always_inline)) {
                uint4 x0 = x_u4_base[(size_t)mt * u4_str + g * 2 + 0];
                uint4 x1 = x_u4_base[(size_t)mt * u4_str + g * 2 + 1];
                float  xd   = __half2float(x_d_base[(size_t)mt * n_groups + g]);
                float2 s16  = __half22float2(x_s_base[(size_t)mt * n_groups + g]);
                float  xsum = s16.x + s16.y;

                int32_t dg = __builtin_amdgcn_sudot4(false, (int32_t)( wg.x       & 0x0F0F0F0Fu), true, (int32_t)x0.x, 0,  false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)((wg.x >> 4) & 0x0F0F0F0Fu), true, (int32_t)x0.y, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)( wg.y       & 0x0F0F0F0Fu), true, (int32_t)x0.z, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)((wg.y >> 4) & 0x0F0F0F0Fu), true, (int32_t)x0.w, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)( wg.z       & 0x0F0F0F0Fu), true, (int32_t)x1.x, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)((wg.z >> 4) & 0x0F0F0F0Fu), true, (int32_t)x1.y, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)( wg.w       & 0x0F0F0F0Fu), true, (int32_t)x1.z, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)((wg.w >> 4) & 0x0F0F0F0Fu), true, (int32_t)x1.w, dg, false);
                g_acc[t] = fmaf((float)dg, sg.x * xd, fmaf(-sg.y, xsum, g_acc[t]));

                int32_t du = __builtin_amdgcn_sudot4(false, (int32_t)( wu.x       & 0x0F0F0F0Fu), true, (int32_t)x0.x, 0,  false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)((wu.x >> 4) & 0x0F0F0F0Fu), true, (int32_t)x0.y, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)( wu.y       & 0x0F0F0F0Fu), true, (int32_t)x0.z, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)((wu.y >> 4) & 0x0F0F0F0Fu), true, (int32_t)x0.w, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)( wu.z       & 0x0F0F0F0Fu), true, (int32_t)x1.x, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)((wu.z >> 4) & 0x0F0F0F0Fu), true, (int32_t)x1.y, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)( wu.w       & 0x0F0F0F0Fu), true, (int32_t)x1.z, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)((wu.w >> 4) & 0x0F0F0F0Fu), true, (int32_t)x1.w, du, false);
                u_acc[t] = fmaf((float)du, su.x * xd, fmaf(-su.y, xsum, u_acc[t]));
            });
        }
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        const uint4*    gql = reinterpret_cast<const uint4*>(g_qs_base + (size_t)expert * g_sqs)    + (size_t)row * n_groups;
        const uint32_t* gqh = reinterpret_cast<const uint32_t*>(g_qh_base + (size_t)expert * g_sqh) + (size_t)row * n_groups;
        const uint4*    gsb = reinterpret_cast<const uint4*>(g_sc_base + (size_t)expert * g_ssc)    + (size_t)row * n_sb;
        const uint4*    uql = reinterpret_cast<const uint4*>(u_qs_base + (size_t)expert * u_sqs)    + (size_t)row * n_groups;
        const uint32_t* uqh = reinterpret_cast<const uint32_t*>(u_qh_base + (size_t)expert * u_sqh) + (size_t)row * n_groups;
        const uint4*    usb = reinterpret_cast<const uint4*>(u_sc_base + (size_t)expert * u_ssc)    + (size_t)row * n_sb;

        const bool    pow2  = (n_groups & (n_groups - 1)) == 0;
        const int32_t swz   = pow2 ? (((row & 1) << 5) & (n_groups - 1)) : 0;
        const int32_t smask = pow2 ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lstart; gi < n_groups; gi += 64) {
            int32_t g = (gi + swz) & smask;
            uint4 wg = gql[g], wu = uql[g];
            uint32_t hg = gqh[g], hu = uqh[g];
            float2 sg = load_unpack_k4_scale_w8(&gsb[g >> 3], g & 7);
            float2 su = load_unpack_k4_scale_w8(&usb[g >> 3], g & 7);

            step_nt([&](int t, int32_t mt) __attribute__((always_inline)) {
                uint4 x0 = x_u4_base[(size_t)mt * u4_str + g * 2 + 0];
                uint4 x1 = x_u4_base[(size_t)mt * u4_str + g * 2 + 1];
                float  xd   = __half2float(x_d_base[(size_t)mt * n_groups + g]);
                float2 s16  = __half22float2(x_s_base[(size_t)mt * n_groups + g]);
                float  xsum = s16.x + s16.y;

                uint32_t v0 = ( wg.x       & 0x0F0F0F0Fu) | ((((hg >>  0) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v1 = ((wg.x >> 4) & 0x0F0F0F0Fu) | ((((hg >>  4) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v2 = ( wg.y       & 0x0F0F0F0Fu) | ((((hg >>  8) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v3 = ((wg.y >> 4) & 0x0F0F0F0Fu) | ((((hg >> 12) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v4 = ( wg.z       & 0x0F0F0F0Fu) | ((((hg >> 16) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v5 = ((wg.z >> 4) & 0x0F0F0F0Fu) | ((((hg >> 20) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v6 = ( wg.w       & 0x0F0F0F0Fu) | ((((hg >> 24) & 0xFu) * 0x02040810u) & 0x10101010u);
                uint32_t v7 = ((wg.w >> 4) & 0x0F0F0F0Fu) | ((((hg >> 28) & 0xFu) * 0x02040810u) & 0x10101010u);
                int32_t dg = __builtin_amdgcn_sudot4(false, (int32_t)v0, true, (int32_t)x0.x, 0,  false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v1, true, (int32_t)x0.y, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v2, true, (int32_t)x0.z, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v3, true, (int32_t)x0.w, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v4, true, (int32_t)x1.x, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v5, true, (int32_t)x1.y, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v6, true, (int32_t)x1.z, dg, false);
                dg = __builtin_amdgcn_sudot4(false, (int32_t)v7, true, (int32_t)x1.w, dg, false);
                g_acc[t] = fmaf((float)dg, sg.x * xd, fmaf(-sg.y, xsum, g_acc[t]));

                v0 = ( wu.x       & 0x0F0F0F0Fu) | ((((hu >>  0) & 0xFu) * 0x02040810u) & 0x10101010u);
                v1 = ((wu.x >> 4) & 0x0F0F0F0Fu) | ((((hu >>  4) & 0xFu) * 0x02040810u) & 0x10101010u);
                v2 = ( wu.y       & 0x0F0F0F0Fu) | ((((hu >>  8) & 0xFu) * 0x02040810u) & 0x10101010u);
                v3 = ((wu.y >> 4) & 0x0F0F0F0Fu) | ((((hu >> 12) & 0xFu) * 0x02040810u) & 0x10101010u);
                v4 = ( wu.z       & 0x0F0F0F0Fu) | ((((hu >> 16) & 0xFu) * 0x02040810u) & 0x10101010u);
                v5 = ((wu.z >> 4) & 0x0F0F0F0Fu) | ((((hu >> 20) & 0xFu) * 0x02040810u) & 0x10101010u);
                v6 = ( wu.w       & 0x0F0F0F0Fu) | ((((hu >> 24) & 0xFu) * 0x02040810u) & 0x10101010u);
                v7 = ((wu.w >> 4) & 0x0F0F0F0Fu) | ((((hu >> 28) & 0xFu) * 0x02040810u) & 0x10101010u);
                int32_t du = __builtin_amdgcn_sudot4(false, (int32_t)v0, true, (int32_t)x0.x, 0,  false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v1, true, (int32_t)x0.y, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v2, true, (int32_t)x0.z, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v3, true, (int32_t)x0.w, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v4, true, (int32_t)x1.x, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v5, true, (int32_t)x1.y, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v6, true, (int32_t)x1.z, du, false);
                du = __builtin_amdgcn_sudot4(false, (int32_t)v7, true, (int32_t)x1.w, du, false);
                u_acc[t] = fmaf((float)du, su.x * xd, fmaf(-su.y, xsum, u_acc[t]));
            });
        }
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        const uint4*    gql = reinterpret_cast<const uint4*>(g_qs_base + (size_t)expert * g_sqs)    + (size_t)row * n_groups;
        const uint2*    gqh = reinterpret_cast<const uint2*>(g_qh_base + (size_t)expert * g_sqh)    + (size_t)row * n_groups;
        const uint16_t* gsc = reinterpret_cast<const uint16_t*>(g_sc_base + (size_t)expert * g_ssc) + (size_t)row * n_groups;
        const __half*   gds = reinterpret_cast<const __half*>(g_ds_base + (size_t)expert * g_sds)   + (size_t)row * n_sb;
        const uint4*    uql = reinterpret_cast<const uint4*>(u_qs_base + (size_t)expert * u_sqs)    + (size_t)row * n_groups;
        const uint2*    uqh = reinterpret_cast<const uint2*>(u_qh_base + (size_t)expert * u_sqh)    + (size_t)row * n_groups;
        const uint16_t* usc = reinterpret_cast<const uint16_t*>(u_sc_base + (size_t)expert * u_ssc) + (size_t)row * n_groups;
        const __half*   uds = reinterpret_cast<const __half*>(u_ds_base + (size_t)expert * u_sds)   + (size_t)row * n_sb;

        const bool    pow2  = (n_groups & (n_groups - 1)) == 0;
        const int32_t swz   = pow2 ? (((row & 1) << 5) & (n_groups - 1)) : 0;
        const int32_t smask = pow2 ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lstart; gi < n_groups; gi += 64) {
            int32_t g = (gi + swz) & smask;
            uint4 wg = gql[g], wu = uql[g];
            uint2 hg = gqh[g], hu = uqh[g];
            float2 sg = unpack_k6_scale(gsc[g], gds[g >> 3]);
            float2 su = unpack_k6_scale(usc[g], uds[g >> 3]);

            step_nt([&](int t, int32_t mt) __attribute__((always_inline)) {
                uint4 x0 = x_u4_base[(size_t)mt * u4_str + g * 2 + 0];
                uint4 x1 = x_u4_base[(size_t)mt * u4_str + g * 2 + 1];
                float  xd  = __half2float(x_d_base[(size_t)mt * n_groups + g]);
                float2 s16 = __half22float2(x_s_base[(size_t)mt * n_groups + g]);

                int32_t dg0 = __builtin_amdgcn_sudot4(false, (int32_t)(( wg.x       & 0x0F0F0F0Fu) | ((hg.x & 0x03030303u) << 4)), true, (int32_t)x0.x, 0,   false);
                dg0 = __builtin_amdgcn_sudot4(false, (int32_t)(((wg.x >> 4) & 0x0F0F0F0Fu) | ((hg.x & 0x0C0C0C0Cu) << 2)), true, (int32_t)x0.y, dg0, false);
                dg0 = __builtin_amdgcn_sudot4(false, (int32_t)(( wg.y       & 0x0F0F0F0Fu) |  (hg.x & 0x30303030u)),       true, (int32_t)x0.z, dg0, false);
                dg0 = __builtin_amdgcn_sudot4(false, (int32_t)(((wg.y >> 4) & 0x0F0F0F0Fu) | ((hg.x & 0xC0C0C0C0u) >> 2)), true, (int32_t)x0.w, dg0, false);
                int32_t dg1 = __builtin_amdgcn_sudot4(false, (int32_t)(( wg.z       & 0x0F0F0F0Fu) | ((hg.y & 0x03030303u) << 4)), true, (int32_t)x1.x, 0,   false);
                dg1 = __builtin_amdgcn_sudot4(false, (int32_t)(((wg.z >> 4) & 0x0F0F0F0Fu) | ((hg.y & 0x0C0C0C0Cu) << 2)), true, (int32_t)x1.y, dg1, false);
                dg1 = __builtin_amdgcn_sudot4(false, (int32_t)(( wg.w       & 0x0F0F0F0Fu) |  (hg.y & 0x30303030u)),       true, (int32_t)x1.z, dg1, false);
                dg1 = __builtin_amdgcn_sudot4(false, (int32_t)(((wg.w >> 4) & 0x0F0F0F0Fu) | ((hg.y & 0xC0C0C0C0u) >> 2)), true, (int32_t)x1.w, dg1, false);
                g_acc[t] = fmaf((float)dg0, sg.x * xd, fmaf(-32.0f * sg.x, s16.x, g_acc[t]));
                g_acc[t] = fmaf((float)dg1, sg.y * xd, fmaf(-32.0f * sg.y, s16.y, g_acc[t]));

                int32_t du0 = __builtin_amdgcn_sudot4(false, (int32_t)(( wu.x       & 0x0F0F0F0Fu) | ((hu.x & 0x03030303u) << 4)), true, (int32_t)x0.x, 0,   false);
                du0 = __builtin_amdgcn_sudot4(false, (int32_t)(((wu.x >> 4) & 0x0F0F0F0Fu) | ((hu.x & 0x0C0C0C0Cu) << 2)), true, (int32_t)x0.y, du0, false);
                du0 = __builtin_amdgcn_sudot4(false, (int32_t)(( wu.y       & 0x0F0F0F0Fu) |  (hu.x & 0x30303030u)),       true, (int32_t)x0.z, du0, false);
                du0 = __builtin_amdgcn_sudot4(false, (int32_t)(((wu.y >> 4) & 0x0F0F0F0Fu) | ((hu.x & 0xC0C0C0C0u) >> 2)), true, (int32_t)x0.w, du0, false);
                int32_t du1 = __builtin_amdgcn_sudot4(false, (int32_t)(( wu.z       & 0x0F0F0F0Fu) | ((hu.y & 0x03030303u) << 4)), true, (int32_t)x1.x, 0,   false);
                du1 = __builtin_amdgcn_sudot4(false, (int32_t)(((wu.z >> 4) & 0x0F0F0F0Fu) | ((hu.y & 0x0C0C0C0Cu) << 2)), true, (int32_t)x1.y, du1, false);
                du1 = __builtin_amdgcn_sudot4(false, (int32_t)(( wu.w       & 0x0F0F0F0Fu) |  (hu.y & 0x30303030u)),       true, (int32_t)x1.z, du1, false);
                du1 = __builtin_amdgcn_sudot4(false, (int32_t)(((wu.w >> 4) & 0x0F0F0F0Fu) | ((hu.y & 0xC0C0C0C0u) >> 2)), true, (int32_t)x1.w, du1, false);
                u_acc[t] = fmaf((float)du0, su.x * xd, fmaf(-32.0f * su.x, s16.x, u_acc[t]));
                u_acc[t] = fmaf((float)du1, su.y * xd, fmaf(-32.0f * su.y, s16.y, u_acc[t]));
            });
        }
    }

    if constexpr (NT_CAP == 1) {
        g_acc[0] = moe_w32_sum(g_acc[0]);
        u_acc[0] = moe_w32_sum(u_acc[0]);
    } else if constexpr (NT_CAP == 2) {
        g_acc[0] = moe_w32_sum(g_acc[0]); u_acc[0] = moe_w32_sum(u_acc[0]);
        g_acc[1] = moe_w32_sum(g_acc[1]); u_acc[1] = moe_w32_sum(u_acc[1]);
    } else {
        for (int t = 0; t < n_toks; ++t) {
            g_acc[t] = moe_w32_sum(g_acc[t]);
            u_acc[t] = moe_w32_sum(u_acc[t]);
        }
    }
}

// Half-Wave 16-lane/row 128-bit uint4 Dot for K=512 (2 rows per Wave32 = 512B!)
template <WeightFormat FMT, int MAX_T>
__device__ __forceinline__ void dot_row_k512_hw(
    const uint8_t* w_qs_base, const uint8_t* w_qh_base, const uint8_t* w_sc_base, const uint8_t* w_ds_base,
    size_t stride_qs, size_t stride_qh, size_t stride_sc, size_t stride_ds,
    int32_t expert, int32_t row,
    const uint4* x_u4_base, const __half* x_d_base, const __half2* x_s_base,
    const int32_t* row_list, int32_t n_toks,
    float out_acc[MAX_T], int32_t sub)
{
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out_acc[t] = 0.0f;

    auto step_nt = [&](auto fn_one) __attribute__((always_inline)) {
        if constexpr (MAX_T == 1) {
            fn_one(0, row_list[0]);
        } else if constexpr (MAX_T == 2) {
            fn_one(0, row_list[0]);
            fn_one(1, row_list[1]);
        } else {
            for (int t = 0; t < n_toks; ++t) fn_one(t, row_list[t]);
        }
    };

    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4*  w_row = reinterpret_cast<const uint4*>(w_qs_base + (size_t)expert * stride_qs) + (size_t)row * 32;
        const __half* s_row = reinterpret_cast<const __half*>(w_sc_base + (size_t)expert * stride_sc) + (size_t)row * 16;
        uint4 w0 = w_row[sub], w1 = w_row[sub + 16];
        float s0 = __half2float(s_row[sub >> 1]), s1 = __half2float(s_row[(sub + 16) >> 1]);
        step_nt([&](int t, int32_t r) __attribute__((always_inline)) {
            uint4 x0 = x_u4_base[(size_t)r * 32 + sub];
            uint4 x1 = x_u4_base[(size_t)r * 32 + sub + 16];
            int32_t d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.x, true, (int32_t)x0.x, 0,  false);
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.y, true, (int32_t)x0.y, d0, false);
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.z, true, (int32_t)x0.z, d0, false);
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.w, true, (int32_t)x0.w, d0, false);
            int32_t d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.x, true, (int32_t)x1.x, 0,  false);
            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.y, true, (int32_t)x1.y, d1, false);
            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.z, true, (int32_t)x1.z, d1, false);
            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.w, true, (int32_t)x1.w, d1, false);
            out_acc[t] = fmaf((float)d1, s1 * __half2float(x_d_base[(size_t)r * 16 + ((sub + 16) >> 1)]),
                              (float)d0 * (s0 * __half2float(x_d_base[(size_t)r * 16 + (sub >> 1)])));
        });
    } else if constexpr (FMT == WeightFormat::SQ4A_G32) {
        const uint4* w_row  = reinterpret_cast<const uint4*>(w_qs_base + (size_t)expert * stride_qs) + (size_t)row * 16;
        const uint4* sb_row = reinterpret_cast<const uint4*>(w_sc_base + (size_t)expert * stride_sc) + (size_t)row * 2;
        uint4 w = w_row[sub];
        uint32_t u0 =  w.x       & 0x0F0F0F0Fu, u1 = (w.x >> 4) & 0x0F0F0F0Fu;
        uint32_t u2 =  w.y       & 0x0F0F0F0Fu, u3 = (w.y >> 4) & 0x0F0F0F0Fu;
        uint32_t u4 =  w.z       & 0x0F0F0F0Fu, u5 = (w.z >> 4) & 0x0F0F0F0Fu;
        uint32_t u6 =  w.w       & 0x0F0F0F0Fu, u7 = (w.w >> 4) & 0x0F0F0F0Fu;
        float2 sm = load_unpack_k4_scale_w8(&sb_row[sub >> 3], sub & 7);
        step_nt([&](int t, int32_t r) __attribute__((always_inline)) {
            uint4 x0 = x_u4_base[(size_t)r * 32 + sub * 2 + 0];
            uint4 x1 = x_u4_base[(size_t)r * 32 + sub * 2 + 1];
            int32_t dot = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0.x, 0,   false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0.y, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0.z, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0.w, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1.x, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1.y, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1.z, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1.w, dot, false);
            float  xd  = __half2float(x_d_base[(size_t)r * 16 + sub]);
            float2 s16 = __half22float2(x_s_base[(size_t)r * 16 + sub]);
            out_acc[t] = fmaf((float)dot, sm.x * xd, -sm.y * (s16.x + s16.y));
        });
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        const uint4*    ql_row = reinterpret_cast<const uint4*>(w_qs_base + (size_t)expert * stride_qs)    + (size_t)row * 16;
        const uint32_t* qh_row = reinterpret_cast<const uint32_t*>(w_qh_base + (size_t)expert * stride_qh) + (size_t)row * 16;
        const uint4*    sb_row = reinterpret_cast<const uint4*>(w_sc_base + (size_t)expert * stride_sc)    + (size_t)row * 2;
        uint4 w = ql_row[sub];
        uint32_t h32 = qh_row[sub];
        uint32_t u0 = ( w.x       & 0x0F0F0F0Fu) | ((((h32 >>  0) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((((h32 >>  4) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u2 = ( w.y       & 0x0F0F0F0Fu) | ((((h32 >>  8) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 12) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u4 = ( w.z       & 0x0F0F0F0Fu) | ((((h32 >> 16) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 20) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u6 = ( w.w       & 0x0F0F0F0Fu) | ((((h32 >> 24) & 0xFu) * 0x02040810u) & 0x10101010u);
        uint32_t u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 28) & 0xFu) * 0x02040810u) & 0x10101010u);
        float2 sm = load_unpack_k4_scale_w8(&sb_row[sub >> 3], sub & 7);
        step_nt([&](int t, int32_t r) __attribute__((always_inline)) {
            uint4 x0 = x_u4_base[(size_t)r * 32 + sub * 2 + 0];
            uint4 x1 = x_u4_base[(size_t)r * 32 + sub * 2 + 1];
            int32_t dot = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0.x, 0,   false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0.y, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0.z, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0.w, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1.x, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1.y, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1.z, dot, false);
            dot = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1.w, dot, false);
            float  xd  = __half2float(x_d_base[(size_t)r * 16 + sub]);
            float2 s16 = __half22float2(x_s_base[(size_t)r * 16 + sub]);
            out_acc[t] = fmaf((float)dot, sm.x * xd, -sm.y * (s16.x + s16.y));
        });
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        const uint4*    ql_row = reinterpret_cast<const uint4*>(w_qs_base + (size_t)expert * stride_qs)    + (size_t)row * 16;
        const uint2*    qh_row = reinterpret_cast<const uint2*>(w_qh_base + (size_t)expert * stride_qh)    + (size_t)row * 16;
        const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w_sc_base + (size_t)expert * stride_sc) + (size_t)row * 16;
        const __half*   ds_row = reinterpret_cast<const __half*>(w_ds_base + (size_t)expert * stride_ds)   + (size_t)row * 2;
        uint4 w = ql_row[sub];
        uint2 h2 = qh_row[sub];
        uint32_t u0 = ( w.x       & 0x0F0F0F0Fu) | ((h2.x & 0x03030303u) << 4);
        uint32_t u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0x0C0C0C0Cu) << 2);
        uint32_t u2 = ( w.y       & 0x0F0F0F0Fu) |  (h2.x & 0x30303030u);
        uint32_t u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0xC0C0C0C0u) >> 2);
        uint32_t u4 = ( w.z       & 0x0F0F0F0Fu) | ((h2.y & 0x03030303u) << 4);
        uint32_t u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0x0C0C0C0Cu) << 2);
        uint32_t u6 = ( w.w       & 0x0F0F0F0Fu) |  (h2.y & 0x30303030u);
        uint32_t u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0xC0C0C0C0u) >> 2);
        float2 sc = unpack_k6_scale(sc_row[sub], ds_row[sub >> 3]);
        step_nt([&](int t, int32_t r) __attribute__((always_inline)) {
            uint4 x0 = x_u4_base[(size_t)r * 32 + sub * 2 + 0];
            uint4 x1 = x_u4_base[(size_t)r * 32 + sub * 2 + 1];
            int32_t d0 = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0.x, 0,  false);
            d0 = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0.y, d0, false);
            d0 = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0.z, d0, false);
            d0 = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0.w, d0, false);
            int32_t d1 = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1.x, 0,  false);
            d1 = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1.y, d1, false);
            d1 = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1.z, d1, false);
            d1 = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1.w, d1, false);
            float  xd  = __half2float(x_d_base[(size_t)r * 16 + sub]);
            float2 s16 = __half22float2(x_s_base[(size_t)r * 16 + sub]);
            float v0 = fmaf((float)d0, sc.x * xd, -32.0f * sc.x * s16.x);
            out_acc[t] = fmaf((float)d1, sc.y * xd, fmaf(-32.0f * sc.y, s16.y, v0));
        });
    }

    if constexpr (MAX_T == 1) {
        out_acc[0] = moe_w16_sum(out_acc[0]);
    } else if constexpr (MAX_T == 2) {
        out_acc[0] = moe_w16_sum(out_acc[0]);
        out_acc[1] = moe_w16_sum(out_acc[1]);
    } else {
        for (int t = 0; t < n_toks; ++t) out_acc[t] = moe_w16_sum(out_acc[t]);
    }
}

// Full-Wave 32-lane/row 512B contiguous uint4 Dot for SQ8_G32 K=512 (shared expert!)
template <int MAX_T>
__device__ __forceinline__ void dot_row_k512_sq8_fw(
    const uint8_t* w_qs_base, const uint8_t* w_sc_base,
    int32_t row,
    const uint4* x_u4_base, const __half* x_d_base,
    const int32_t* row_list, int32_t n_toks,
    float out_acc[MAX_T], int32_t lane)
{
    const int32_t g = lane >> 1;
    const uint4*  w_row = reinterpret_cast<const uint4*>(w_qs_base) + (size_t)row * 32;
    const __half* s_row = reinterpret_cast<const __half*>(w_sc_base) + (size_t)row * 16;
    uint4 w0  = w_row[lane];
    float wsc = __half2float(s_row[g]);
    if constexpr (MAX_T == 1) {
        int32_t r  = row_list[0];
        uint4   x0 = x_u4_base[(size_t)r * 32 + lane];
        int32_t dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.x, true, (int32_t)x0.x, 0,   false);
        dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.y, true, (int32_t)x0.y, dot, false);
        dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.z, true, (int32_t)x0.z, dot, false);
        dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.w, true, (int32_t)x0.w, dot, false);
        out_acc[0] = moe_w32_sum((float)dot * (wsc * __half2float(x_d_base[(size_t)r * 16 + g])));
    } else {
        for (int t = 0; t < n_toks; ++t) {
            int32_t r  = row_list[t];
            uint4   x0 = x_u4_base[(size_t)r * 32 + lane];
            int32_t dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.x, true, (int32_t)x0.x, 0,   false);
            dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.y, true, (int32_t)x0.y, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.z, true, (int32_t)x0.z, dot, false);
            dot = __builtin_amdgcn_sudot4(true, (int32_t)w0.w, true, (int32_t)x0.w, dot, false);
            out_acc[t] = moe_w32_sum((float)dot * (wsc * __half2float(x_d_base[(size_t)r * 16 + g])));
        }
    }
}

// ============================================================================
// 3. Zero-Sync High-Occupancy WPR=2 Deduplicated MoE (M = 1..8)
//    - Pass 1: dim3(I/4=128, M*top_k+1), blk=256 (4 rows x 2 waves/row) -> 212-230 GB/s!
//    - Quantize: tiny MALL-resident 18-144 KB ActQ8 (~2 us!)
//    - Pass 2: dim3(H/16=128, M*top_k+1), blk=256 (HalfWave 16-lane uint4) -> 234 GB/s!
// ============================================================================
__global__ void moe_build_dedup_kernel(
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    MoeDedupTable* __restrict__ tbl,
    int32_t M, int32_t top_k)
{
    __shared__ int16_t exp_to_slot[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) exp_to_slot[i] = -1;
    __syncthreads();
    if (threadIdx.x != 0) return;
    int32_t n_u = 0;
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t s = 0; s < top_k; ++s) {
            int32_t e = topk_ids[m * top_k + s];
            float   w = topk_weights[m * top_k + s];
            int32_t found = exp_to_slot[e];
            if (found < 0) {
                found = n_u++;
                exp_to_slot[e]            = (int16_t)found;
                tbl->slots[found].exp_id  = (int16_t)e;
                tbl->slots[found].tok_cnt = 0;
            }
            MoeExpertSlot& sl = tbl->slots[found];
            uint32_t c = sl.tok_cnt++;
            sl.tok_ids[c]    = (uint8_t)m;
            sl.inter_rows[c] = (uint8_t)(m * (top_k + 1) + s);
            sl.weights[c]    = w;
        }
    }
    tbl->n_uniq = n_u;
}

template <WeightFormat FMT_R, WeightFormat FMT_S, int MAX_T>
__global__ void moe_dedup_gate_up_wpr2_kernel(
    const uint8_t* g_qs, const uint8_t* g_qh, const uint8_t* g_sc, const uint8_t* g_ds, size_t g_sqs, size_t g_sqh, size_t g_ssc, size_t g_sds,
    const uint8_t* u_qs, const uint8_t* u_qh, const uint8_t* u_sc, const uint8_t* u_ds, size_t u_sqs, size_t u_sqh, size_t u_ssc, size_t u_sds,
    const uint8_t* sg_qs, const uint8_t* sg_qh, const uint8_t* sg_sc, const uint8_t* sg_ds,
    const uint8_t* su_qs, const uint8_t* su_qh, const uint8_t* su_sc, const uint8_t* su_ds,
    const uint4*   __restrict__ x_u4,
    const __half*  __restrict__ x_d,
    const __half2* __restrict__ x_s,
    const int32_t* __restrict__ topk_ids,
    const MoeDedupTable* __restrict__ tbl,
    float*         __restrict__ inter_f32,
    int32_t M, int32_t H, int32_t I, int32_t top_k)
{
    const int32_t slot     = blockIdx.y;
    const int32_t wid      = threadIdx.x >> 5;
    const int32_t lane     = threadIdx.x & 31;
    const int32_t r_in_blk = wid >> 1; // 0..3
    const int32_t half_w   = wid & 1;  // 0..1
    const int32_t row      = blockIdx.x * 4 + r_in_blk;
    if (row >= I) return;

    int32_t n_toks = 1;
    int32_t exp_id = 0;
    int32_t tlist[MAX_T];
    int32_t dlist[MAX_T];

    if constexpr (MAX_T == 1) {
        tlist[0] = 0;
        if (slot == 0) {
            dlist[0] = top_k;
        } else {
            int32_t s = slot - 1;
            if (s >= top_k) return;
            exp_id   = topk_ids[s];
            dlist[0] = s;
        }
    } else {
        if (slot == 0) {
            n_toks = M;
            for (int32_t m = 0; m < M; ++m) { tlist[m] = m; dlist[m] = m * (top_k + 1) + top_k; }
        } else {
            int32_t u = slot - 1;
            if (u >= tbl->n_uniq) return;
            const MoeExpertSlot& sl = tbl->slots[u];
            exp_id = (int32_t)sl.exp_id;
            n_toks = (int32_t)sl.tok_cnt;
            for (int32_t t = 0; t < n_toks; ++t) {
                tlist[t] = (int32_t)sl.tok_ids[t];
                dlist[t] = (int32_t)sl.inter_rows[t];
            }
        }
    }

    const int32_t lstart = half_w * 32 + lane;
    __shared__ float sg_p[4][2][MAX_T];
    __shared__ float su_p[4][2][MAX_T];

    float g_acc[MAX_T], u_acc[MAX_T];
    if (slot == 0) {
        dot_gate_up_wpr2<FMT_S, MAX_T>(
            sg_qs, sg_qh, sg_sc, sg_ds, 0, 0, 0, 0, su_qs, su_qh, su_sc, su_ds, 0, 0, 0, 0,
            0, row, H, x_u4, x_d, x_s, tlist, n_toks, g_acc, u_acc, lstart);
    } else if constexpr (MAX_T > 1) {
        if (n_toks == 1) {
            float g1[1], u1[1];
            dot_gate_up_wpr2<FMT_R, 1>(
                g_qs, g_qh, g_sc, g_ds, g_sqs, g_sqh, g_ssc, g_sds, u_qs, u_qh, u_sc, u_ds, u_sqs, u_sqh, u_ssc, u_sds,
                exp_id, row, H, x_u4, x_d, x_s, tlist, 1, g1, u1, lstart);
            if (lane == 0) { sg_p[r_in_blk][half_w][0] = g1[0]; su_p[r_in_blk][half_w][0] = u1[0]; }
            __syncthreads();
            if (lane == 0 && half_w == 0) {
                float gv = sg_p[r_in_blk][0][0] + sg_p[r_in_blk][1][0];
                float uv = su_p[r_in_blk][0][0] + su_p[r_in_blk][1][0];
                inter_f32[(size_t)dlist[0] * I + row] = moe_silu(gv) * uv;
            }
            return;
        } else if (n_toks == 2) {
            float g2[2], u2[2];
            dot_gate_up_wpr2<FMT_R, 2>(
                g_qs, g_qh, g_sc, g_ds, g_sqs, g_sqh, g_ssc, g_sds, u_qs, u_qh, u_sc, u_ds, u_sqs, u_sqh, u_ssc, u_sds,
                exp_id, row, H, x_u4, x_d, x_s, tlist, 2, g2, u2, lstart);
            if (lane == 0) {
                sg_p[r_in_blk][half_w][0] = g2[0]; su_p[r_in_blk][half_w][0] = u2[0];
                sg_p[r_in_blk][half_w][1] = g2[1]; su_p[r_in_blk][half_w][1] = u2[1];
            }
            __syncthreads();
            if (lane == 0 && half_w == 0) {
                float gv0 = sg_p[r_in_blk][0][0] + sg_p[r_in_blk][1][0];
                float uv0 = su_p[r_in_blk][0][0] + su_p[r_in_blk][1][0];
                inter_f32[(size_t)dlist[0] * I + row] = moe_silu(gv0) * uv0;
                float gv1 = sg_p[r_in_blk][0][1] + sg_p[r_in_blk][1][1];
                float uv1 = su_p[r_in_blk][0][1] + su_p[r_in_blk][1][1];
                inter_f32[(size_t)dlist[1] * I + row] = moe_silu(gv1) * uv1;
            }
            return;
        }
        dot_gate_up_wpr2<FMT_R, MAX_T>(
            g_qs, g_qh, g_sc, g_ds, g_sqs, g_sqh, g_ssc, g_sds, u_qs, u_qh, u_sc, u_ds, u_sqs, u_sqh, u_ssc, u_sds,
            exp_id, row, H, x_u4, x_d, x_s, tlist, n_toks, g_acc, u_acc, lstart);
    } else {
        dot_gate_up_wpr2<FMT_R, 1>(
            g_qs, g_qh, g_sc, g_ds, g_sqs, g_sqh, g_ssc, g_sds, u_qs, u_qh, u_sc, u_ds, u_sqs, u_sqh, u_ssc, u_sds,
            exp_id, row, H, x_u4, x_d, x_s, tlist, 1, g_acc, u_acc, lstart);
    }

    if (lane == 0) {
        for (int32_t t = 0; t < n_toks; ++t) {
            sg_p[r_in_blk][half_w][t] = g_acc[t];
            su_p[r_in_blk][half_w][t] = u_acc[t];
        }
    }
    __syncthreads();
    if (lane == 0 && half_w == 0) {
        for (int32_t t = 0; t < n_toks; ++t) {
            float gv = sg_p[r_in_blk][0][t] + sg_p[r_in_blk][1][t];
            float uv = su_p[r_in_blk][0][t] + su_p[r_in_blk][1][t];
            inter_f32[(size_t)dlist[t] * I + row] = moe_silu(gv) * uv;
        }
    }
}

__global__ void moe_quantize_inter_q8_kernel(
    const float* __restrict__ inter_f32,
    int8_t*      __restrict__ out_qs,
    __half*      __restrict__ out_d,
    __half2*     __restrict__ out_sum16,
    int32_t total_groups)
{
    const int32_t g    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (g >= total_groups) return;

    float v     = inter_f32[((size_t)g << 5) + lane];
    float amax  = moe_w32_max(fabsf(v));
    float sc    = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

    out_qs[((size_t)g << 5) + lane] = (int8_t)q;
    float s16  = moe_h16_sum(v);
    float s_hi = __shfl(s16, 16, 32);
    if (lane == 0) {
        out_d[g]     = __float2half(sc);
        out_sum16[g] = __floats2half2_rn(s16, s_hi);
    }
}

// Pass 2 (M == 1): Zero-Atomic Deterministic Parallel 40-CU Half-Wave 16-lane/row Down!
//   Writes weighted partial outputs to partial_out[slot_idx * H + row] (MALL-hot, ZERO atomics!)
template <WeightFormat FMT_R, WeightFormat FMT_S>
__global__ void moe_decode_down_m1_par_kernel(
    const uint8_t* d_qs, const uint8_t* d_qh, const uint8_t* d_sc, const uint8_t* d_ds, size_t d_sqs, size_t d_sqh, size_t d_ssc, size_t d_sds,
    const uint8_t* sd_qs, const uint8_t* sd_qh, const uint8_t* sd_sc, const uint8_t* sd_ds,
    const uint4*   __restrict__ inter_u4,
    const __half*  __restrict__ inter_d,
    const __half2* __restrict__ inter_s,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    const float*   __restrict__ shexp_gate,
    float*         __restrict__ partial_out, // [(top_k + 1), H] in MALL
    int32_t H, int32_t top_k)
{
    const int32_t slot = blockIdx.y;
    if (slot == 0) {
        if constexpr (FMT_S == WeightFormat::SQ8_G32) {
            const int32_t wid  = threadIdx.x >> 5;
            const int32_t lane = threadIdx.x & 31;
            int32_t rlist[1] = { top_k };
            float   sg = shexp_gate[0];
            #pragma unroll
            for (int32_t rsub = 0; rsub < 2; ++rsub) {
                int32_t row = blockIdx.x * 16 + rsub * 8 + wid;
                if (row < H) {
                    float acc[1];
                    dot_row_k512_sq8_fw<1>(sd_qs, sd_sc, row, inter_u4, inter_d, rlist, 1, acc, lane);
                    if (lane == 0) partial_out[(size_t)top_k * H + row] = sg * acc[0];
                }
            }
        } else {
            const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int32_t row = tid >> 4;
            const int32_t sub = tid & 15;
            if (row >= H) return;
            int32_t rlist[1] = { top_k };
            float   acc[1];
            dot_row_k512_hw<FMT_S, 1>(sd_qs, sd_qh, sd_sc, sd_ds, 0, 0, 0, 0, 0, row, inter_u4, inter_d, inter_s, rlist, 1, acc, sub);
            if (sub == 0) partial_out[(size_t)top_k * H + row] = shexp_gate[0] * acc[0];
        }
        return;
    }

    const int32_t s = slot - 1;
    if (s >= top_k) return;
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t row = tid >> 4;
    const int32_t sub = tid & 15;
    if (row >= H) return;

    const int32_t exp_id = topk_ids[s];
    int32_t rlist[1] = { s };
    float   acc[1];
    dot_row_k512_hw<FMT_R, 1>(d_qs, d_qh, d_sc, d_ds, d_sqs, d_sqh, d_ssc, d_sds, exp_id, row, inter_u4, inter_d, inter_s, rlist, 1, acc, sub);
    if (sub == 0) partial_out[(size_t)s * H + row] = topk_weights[s] * acc[0];
}

// Pass 2 (M = 2..8): Zero-Atomic Deterministic Half-Wave 16-lane/row Deduplicated Down!
//   Writes partial_out[inter_row * H + row] (inter_row = m*(top_k+1) + s) with ZERO atomics!
template <WeightFormat FMT_R, WeightFormat FMT_S, int MAX_T>
__global__ void moe_dedup_down_scatter_kernel(
    const uint8_t* d_qs, const uint8_t* d_qh, const uint8_t* d_sc, const uint8_t* d_ds, size_t d_sqs, size_t d_sqh, size_t d_ssc, size_t d_sds,
    const uint8_t* sd_qs, const uint8_t* sd_qh, const uint8_t* sd_sc, const uint8_t* sd_ds,
    const uint4*   __restrict__ inter_u4,
    const __half*  __restrict__ inter_d,
    const __half2* __restrict__ inter_s,
    const MoeDedupTable* __restrict__ tbl,
    const float*   __restrict__ shexp_gate,
    float*         __restrict__ partial_out, // [M * (top_k + 1), H] in MALL
    int32_t M, int32_t H, int32_t top_k)
{
    const int32_t slot = blockIdx.y;

    if (slot == 0) {
        if constexpr (FMT_S == WeightFormat::SQ8_G32) {
            const int32_t wid  = threadIdx.x >> 5;
            const int32_t lane = threadIdx.x & 31;
            int32_t rlist[MAX_T];
            for (int32_t m = 0; m < M; ++m) rlist[m] = m * (top_k + 1) + top_k;
            #pragma unroll
            for (int32_t rsub = 0; rsub < 2; ++rsub) {
                int32_t row = blockIdx.x * 16 + rsub * 8 + wid;
                if (row < H) {
                    float acc[MAX_T];
                    dot_row_k512_sq8_fw<MAX_T>(sd_qs, sd_sc, row, inter_u4, inter_d, rlist, M, acc, lane);
                    if (lane == 0) {
                        for (int32_t m = 0; m < M; ++m) {
                            partial_out[(size_t)rlist[m] * H + row] = shexp_gate[m] * acc[m];
                        }
                    }
                }
            }
        } else {
            const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int32_t row = tid >> 4;
            const int32_t sub = tid & 15;
            if (row >= H) return;
            int32_t rlist[MAX_T];
            for (int32_t m = 0; m < M; ++m) rlist[m] = m * (top_k + 1) + top_k;
            float acc[MAX_T];
            dot_row_k512_hw<FMT_S, MAX_T>(sd_qs, sd_qh, sd_sc, sd_ds, 0, 0, 0, 0, 0, row, inter_u4, inter_d, inter_s, rlist, M, acc, sub);
            if (sub == 0) {
                for (int32_t m = 0; m < M; ++m) {
                    partial_out[(size_t)rlist[m] * H + row] = shexp_gate[m] * acc[m];
                }
            }
        }
        return;
    }

    const int32_t u = slot - 1;
    if (u >= tbl->n_uniq) return;

    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t row = tid >> 4;
    const int32_t sub = tid & 15;
    if (row >= H) return;

    const MoeExpertSlot& sl = tbl->slots[u];
    const int32_t exp_id = (int32_t)sl.exp_id;
    const int32_t n_toks = (int32_t)sl.tok_cnt;

    if (n_toks == 1) {
        int32_t r0 = (int32_t)sl.inter_rows[0];
        int32_t rlist[1] = { r0 };
        float   acc[1];
        dot_row_k512_hw<FMT_R, 1>(d_qs, d_qh, d_sc, d_ds, d_sqs, d_sqh, d_ssc, d_sds, exp_id, row, inter_u4, inter_d, inter_s, rlist, 1, acc, sub);
        if (sub == 0) {
            partial_out[(size_t)r0 * H + row] = sl.weights[0] * acc[0];
        }
        return;
    } else if (n_toks == 2) {
        int32_t r0 = (int32_t)sl.inter_rows[0], r1 = (int32_t)sl.inter_rows[1];
        int32_t rlist[2] = { r0, r1 };
        float   acc[2];
        dot_row_k512_hw<FMT_R, 2>(d_qs, d_qh, d_sc, d_ds, d_sqs, d_sqh, d_ssc, d_sds, exp_id, row, inter_u4, inter_d, inter_s, rlist, 2, acc, sub);
        if (sub == 0) {
            partial_out[(size_t)r0 * H + row] = sl.weights[0] * acc[0];
            partial_out[(size_t)r1 * H + row] = sl.weights[1] * acc[1];
        }
        return;
    }

    int32_t rlist[MAX_T];
    for (int32_t t = 0; t < n_toks; ++t) rlist[t] = (int32_t)sl.inter_rows[t];
    float acc[MAX_T];
    dot_row_k512_hw<FMT_R, MAX_T>(d_qs, d_qh, d_sc, d_ds, d_sqs, d_sqh, d_ssc, d_sds, exp_id, row, inter_u4, inter_d, inter_s, rlist, n_toks, acc, sub);
    if (sub == 0) {
        for (int32_t t = 0; t < n_toks; ++t) {
            partial_out[(size_t)rlist[t] * H + row] = sl.weights[t] * acc[t];
        }
    }
}

// Deterministic MALL-Hot 9-to-1 Reduction (replaces hipMemsetAsync + atomicAdd -> 100% bit-exact!)
__global__ void moe_reduce_slots_kernel(
    const float* __restrict__ partial_out, // [M * (top_k + 1), H]
    float*       __restrict__ out_f32,     // [M, H]
    int32_t M, int32_t H, int32_t n_slots)
{
    const int32_t m = blockIdx.y;
    const int32_t d = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (m >= M || d >= H) return;

    const float4* base = reinterpret_cast<const float4*>(partial_out + (size_t)m * n_slots * H + d);
    const size_t  str4 = (size_t)H >> 2;
    float4 acc = base[0];
    #pragma unroll
    for (int32_t s = 1; s < 9; ++s) {
        if (s < n_slots) {
            float4 v = base[(size_t)s * str4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    for (int32_t s = 9; s < n_slots; ++s) {
        float4 v = base[(size_t)s * str4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *reinterpret_cast<float4*>(out_f32 + (size_t)m * H + d) = acc;
}

#define LAUNCH_DEDUP_GU_WPR2(FR, FS, MT) \
    hipLaunchKernelGGL((moe_dedup_gate_up_wpr2_kernel<FR, FS, MT>), \
        dim3((I + 3) >> 2, M * top_k + 1), dim3(256), 0, stream, \
        (const uint8_t*)gate_exps.qs, (const uint8_t*)gate_exps.qh, (const uint8_t*)gate_exps.scales, (const uint8_t*)gate_exps.d_super, \
        gate_exps.stride_qs, gate_exps.stride_qh, gate_exps.stride_scales, gate_exps.stride_d_super, \
        (const uint8_t*)up_exps.qs, (const uint8_t*)up_exps.qh, (const uint8_t*)up_exps.scales, (const uint8_t*)up_exps.d_super, \
        up_exps.stride_qs, up_exps.stride_qh, up_exps.stride_scales, up_exps.stride_d_super, \
        (const uint8_t*)gate_shexp.qs, (const uint8_t*)gate_shexp.qh, (const uint8_t*)gate_shexp.scales, (const uint8_t*)gate_shexp.d_super, \
        (const uint8_t*)up_shexp.qs, (const uint8_t*)up_shexp.qh, (const uint8_t*)up_shexp.scales, (const uint8_t*)up_shexp.d_super, \
        reinterpret_cast<const uint4*>(X_q8.qs), reinterpret_cast<const __half*>(X_q8.d), \
        reinterpret_cast<const __half2*>(X_q8.sum16), topk_ids, tbl, inter_f32, \
        M, H, I, top_k)

#define LAUNCH_DN_M1_PAR(FR, FS) \
    hipLaunchKernelGGL((moe_decode_down_m1_par_kernel<FR, FS>), \
        dim3((H + 15) / 16, top_k + 1), dim3(256), 0, stream, \
        (const uint8_t*)down_exps.qs, (const uint8_t*)down_exps.qh, (const uint8_t*)down_exps.scales, (const uint8_t*)down_exps.d_super, \
        down_exps.stride_qs, down_exps.stride_qh, down_exps.stride_scales, down_exps.stride_d_super, \
        (const uint8_t*)down_shexp.qs, (const uint8_t*)down_shexp.qh, (const uint8_t*)down_shexp.scales, (const uint8_t*)down_shexp.d_super, \
        reinterpret_cast<const uint4*>(inter_q8.qs), reinterpret_cast<const __half*>(inter_q8.d), \
        reinterpret_cast<const __half2*>(inter_q8.sum16), topk_ids, topk_weights, shexp_gate, inter_f32, H, top_k)

#define LAUNCH_DEDUP_DN(FR, FS, MT) \
    hipLaunchKernelGGL((moe_dedup_down_scatter_kernel<FR, FS, MT>), \
        dim3((H + 15) / 16, M * top_k + 1), dim3(256), 0, stream, \
        (const uint8_t*)down_exps.qs, (const uint8_t*)down_exps.qh, (const uint8_t*)down_exps.scales, (const uint8_t*)down_exps.d_super, \
        down_exps.stride_qs, down_exps.stride_qh, down_exps.stride_scales, down_exps.stride_d_super, \
        (const uint8_t*)down_shexp.qs, (const uint8_t*)down_shexp.qh, (const uint8_t*)down_shexp.scales, (const uint8_t*)down_shexp.d_super, \
        reinterpret_cast<const uint4*>(inter_q8.qs), reinterpret_cast<const __half*>(inter_q8.d), \
        reinterpret_cast<const __half2*>(inter_q8.sum16), tbl, shexp_gate, inter_f32, M, H, top_k)

template <typename Fn>
static void dispatch_moe_fmt_pair(WeightFormat fr, WeightFormat fs, Fn&& fn) {
    auto dispatch_s = [&](auto fr_tag) {
        switch (fs) {
            case WeightFormat::SQ4A_G32: fn(fr_tag, std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); break;
            case WeightFormat::SQ5A_G32: fn(fr_tag, std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); break;
            case WeightFormat::SQ6_G16:  fn(fr_tag, std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  break;
            default:                     fn(fr_tag, std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});  break;
        }
    };
    switch (fr) {
        case WeightFormat::SQ4A_G32: dispatch_s(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); break;
        case WeightFormat::SQ5A_G32: dispatch_s(std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); break;
        case WeightFormat::SQ6_G16:  dispatch_s(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  break;
        default:                     dispatch_s(std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});  break;
    }
}

void launch_moe_decode_fused(
    const ActQ8& X_q8, const float* X_f32,
    const WeightMatrix& gate_exps, const WeightMatrix& up_exps, const WeightMatrix& down_exps,
    const WeightMatrix& gate_shexp, const WeightMatrix& up_shexp, const WeightMatrix& down_shexp,
    const int32_t* topk_ids, const float* topk_weights, const float* shexp_gate,
    float* inter_f32, ActQ8 inter_q8, float* out_f32,
    int32_t M, int32_t top_k, hipStream_t stream,
    bool dedup_ready)
{
    (void)X_f32;
    const int32_t H = gate_exps.K;
    const int32_t I = gate_exps.N;

    MoeDedupTable* tbl = get_dedup_table();
    if (M > 1 && !dedup_ready) {
        hipLaunchKernelGGL(moe_build_dedup_kernel, dim3(1), dim3(64), 0, stream, topk_ids, topk_weights, tbl, M, top_k);
    }

    // Pass 1: High-Occupancy WPR=2 Single-Burst Gate + Up + SiLU*Mul (212-230 GB/s!)
    dispatch_moe_fmt_pair(gate_exps.fmt, gate_shexp.fmt, [&](auto fr_tag, auto fs_tag) {
        constexpr WeightFormat FR = decltype(fr_tag)::value;
        constexpr WeightFormat FS = decltype(fs_tag)::value;
        if      (M == 1) LAUNCH_DEDUP_GU_WPR2(FR, FS, 1);
        else if (M <= 4) LAUNCH_DEDUP_GU_WPR2(FR, FS, 4);
        else if (M <= 6) LAUNCH_DEDUP_GU_WPR2(FR, FS, 6);
        else             LAUNCH_DEDUP_GU_WPR2(FR, FS, 8);
    });

    // Quantize tiny MALL-resident [M*(top_k+1), I] inter_f32 -> inter_q8 (~2 us!)
    const int32_t total_g = M * (top_k + 1) * (I >> 5);
    hipLaunchKernelGGL(moe_quantize_inter_q8_kernel, dim3((total_g + 7) >> 3), dim3(256), 0, stream,
        inter_f32, inter_q8.qs, reinterpret_cast<__half*>(inter_q8.d), reinterpret_cast<__half2*>(inter_q8.sum16), total_g);

    // Pass 2: Zero-Atomic Deterministic Parallel 40-CU Half-Wave Down -> inter_f32 [M*(top_k+1), H]
    if (M == 1) {
        dispatch_moe_fmt_pair(down_exps.fmt, down_shexp.fmt, [&](auto fr_tag, auto fs_tag) {
            constexpr WeightFormat FR = decltype(fr_tag)::value;
            constexpr WeightFormat FS = decltype(fs_tag)::value;
            LAUNCH_DN_M1_PAR(FR, FS);
        });
    } else {
        dispatch_moe_fmt_pair(down_exps.fmt, down_shexp.fmt, [&](auto fr_tag, auto fs_tag) {
            constexpr WeightFormat FR = decltype(fr_tag)::value;
            constexpr WeightFormat FS = decltype(fs_tag)::value;
            if      (M <= 4) LAUNCH_DEDUP_DN(FR, FS, 4);
            else if (M <= 6) LAUNCH_DEDUP_DN(FR, FS, 6);
            else             LAUNCH_DEDUP_DN(FR, FS, 8);
        });
    }

    // Deterministic MALL-hot 9-to-1 float4 reduction -> out_f32 [M, H] (100% bit-exact!)
    if (!out_f32) return;
    hipLaunchKernelGGL(moe_reduce_slots_kernel, dim3(((H >> 2) + 255) / 256, M), dim3(256), 0, stream,
        inter_f32, out_f32, M, H, top_k + 1);
}

// ============================================================================
// 4. 100% GPU-Native Zero-Sync Grouped MoE Prefill (3 Launches/Layer vs 1,280!)
//    - Eliminates ALL 40 host hipStreamSynchronize stalls AND 51,200 launches!
//    - Stage 1: On-GPU counting sort + BM=16 tile descriptor build (~6 us)
//    - Stage 2: ONE launch fused Gate+Up+SiLU+Q8 WMMA across ALL 256 experts!
//               Loads X_q8[s_tok] directly from L2-hot X_q8 (0 gather copy!)
//    - Stage 3: ONE launch fused Down+Weighted Scatter-Add WMMA across ALL 256 experts!
// ============================================================================
struct MoePrefillGpuWs {
    int32_t  cap_pairs  = 0;
    int32_t  cap_tiles  = 0;
    int32_t  cap_H      = 0;
    int32_t* tile_meta  = nullptr; // [cap_tiles * 3]: (expert_id, sorted_start, cnt)
    int32_t* total_tiles= nullptr; // [1]
    int32_t* sorted_tok = nullptr; // [cap_pairs] (token index m)
    int32_t* sorted_pair= nullptr; // [cap_pairs] (pair index p = m * top_k + slot)
    float*   sorted_w   = nullptr; // [cap_pairs]
    int8_t*  h_qs       = nullptr; // [cap_pairs * 512]
    __half*  h_d        = nullptr; // [cap_pairs * 16]
    __half2* h_sum16    = nullptr; // [cap_pairs * 16]
    float*   partial_out= nullptr; // [cap_pairs * H] (zero-atomic deterministic scatter!)
};

static MoePrefillGpuWs g_prealloc_moe_pf_ws{};

void moe_set_workspaces(const PreallocMoeWs* ws) {
    if (ws) {
        g_prealloc_dedup_tbl      = static_cast<MoeDedupTable*>(ws->dedup_table);
        g_prealloc_router_logits  = ws->router_logits;
        g_prealloc_router_cap     = ws->cap_router_floats;
        g_prealloc_moe_pf_ws.cap_pairs   = ws->cap_pairs;
        g_prealloc_moe_pf_ws.cap_tiles   = ws->cap_tiles;
        g_prealloc_moe_pf_ws.cap_H       = ws->cap_H;
        g_prealloc_moe_pf_ws.tile_meta   = ws->tile_meta;
        g_prealloc_moe_pf_ws.total_tiles = ws->total_tiles;
        g_prealloc_moe_pf_ws.sorted_tok  = ws->sorted_tok;
        g_prealloc_moe_pf_ws.sorted_pair = ws->sorted_pair;
        g_prealloc_moe_pf_ws.sorted_w    = ws->sorted_w;
        g_prealloc_moe_pf_ws.h_qs        = ws->h_qs;
        g_prealloc_moe_pf_ws.h_d         = static_cast<__half*>(ws->h_d);
        g_prealloc_moe_pf_ws.h_sum16     = static_cast<__half2*>(ws->h_sum16);
        g_prealloc_moe_pf_ws.partial_out = ws->partial_out;
    } else {
        g_prealloc_dedup_tbl     = nullptr;
        g_prealloc_router_logits = nullptr;
        g_prealloc_router_cap    = 0;
        g_prealloc_moe_pf_ws     = {};
    }
}

static MoePrefillGpuWs& get_moe_prefill_ws(int32_t P, int32_t max_tiles, int32_t I, int32_t H) {
    if (g_prealloc_moe_pf_ws.partial_out
        && P <= g_prealloc_moe_pf_ws.cap_pairs
        && max_tiles <= g_prealloc_moe_pf_ws.cap_tiles
        && H <= g_prealloc_moe_pf_ws.cap_H)
    {
        return g_prealloc_moe_pf_ws;
    }
    static MoePrefillGpuWs ws;
    if (P > ws.cap_pairs || max_tiles > ws.cap_tiles || H > ws.cap_H) {
        if (ws.tile_meta)   (void)hipFree(ws.tile_meta);
        if (ws.total_tiles) (void)hipFree(ws.total_tiles);
        if (ws.sorted_tok)  (void)hipFree(ws.sorted_tok);
        if (ws.sorted_pair) (void)hipFree(ws.sorted_pair);
        if (ws.sorted_w)    (void)hipFree(ws.sorted_w);
        if (ws.h_qs)        (void)hipFree(ws.h_qs);
        if (ws.h_d)         (void)hipFree(ws.h_d);
        if (ws.h_sum16)     (void)hipFree(ws.h_sum16);
        if (ws.partial_out) (void)hipFree(ws.partial_out);
        ws.cap_pairs = (P < 4096) ? 4096 : P;
        ws.cap_tiles = (max_tiles < 1024) ? 1024 : max_tiles;
        ws.cap_H     = (H < 2048) ? 2048 : H;
        (void)hipMalloc(&ws.tile_meta,   (size_t)ws.cap_tiles * 3 * sizeof(int32_t));
        (void)hipMalloc(&ws.total_tiles, sizeof(int32_t));
        (void)hipMalloc(&ws.sorted_tok,  (size_t)ws.cap_pairs * sizeof(int32_t));
        (void)hipMalloc(&ws.sorted_pair, (size_t)ws.cap_pairs * sizeof(int32_t));
        (void)hipMalloc(&ws.sorted_w,    (size_t)ws.cap_pairs * sizeof(float));
        (void)hipMalloc(&ws.h_qs,        (size_t)ws.cap_pairs * I);
        (void)hipMalloc(&ws.h_d,         (size_t)ws.cap_pairs * (I >> 5) * sizeof(__half));
        (void)hipMalloc(&ws.h_sum16,     (size_t)ws.cap_pairs * (I >> 5) * sizeof(__half2));
        (void)hipMalloc(&ws.partial_out, (size_t)ws.cap_pairs * ws.cap_H * sizeof(float));
    }
    return ws;
}

template <WeightFormat FMT>
__device__ __forceinline__ void moe_load_unpack_b_group32(
    const uint8_t* w_qs_e, const uint8_t* w_qh_e, const uint8_t* w_sc_e, const uint8_t* w_ds_e,
    int32_t gn, int32_t g, int32_t K, int32_t n_groups,
    uint4& u_lo, uint4& u_hi, float2& sc_out)
{
    const int32_t n_sb = K >> 8;
    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_qs_e) + (size_t)gn * (K >> 4);
        u_lo = w_row[g * 2 + 0];
        u_hi = w_row[g * 2 + 1];
        sc_out = make_float2(__half2float(reinterpret_cast<const __half*>(w_sc_e)[(size_t)gn * n_groups + g]), 0.0f);
    } else if constexpr (FMT == WeightFormat::SQ4A_G32) {
        uint4 w = reinterpret_cast<const uint4*>(w_qs_e)[(size_t)gn * n_groups + g];
        u_lo = make_uint4( w.x       & 0x0F0F0F0Fu, (w.x >> 4) & 0x0F0F0F0Fu,
                           w.y       & 0x0F0F0F0Fu, (w.y >> 4) & 0x0F0F0F0Fu);
        u_hi = make_uint4( w.z       & 0x0F0F0F0Fu, (w.z >> 4) & 0x0F0F0F0Fu,
                           w.w       & 0x0F0F0F0Fu, (w.w >> 4) & 0x0F0F0F0Fu);
        sc_out = unpack_k4_scale(reinterpret_cast<const uint4*>(w_sc_e)[(size_t)gn * n_sb + (g >> 3)], g & 7);
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        uint4    w   = reinterpret_cast<const uint4*>(w_qs_e)[(size_t)gn * n_groups + g];
        uint32_t h32 = reinterpret_cast<const uint32_t*>(w_qh_e)[(size_t)gn * n_groups + g];
        u_lo = make_uint4(
            ( w.x       & 0x0F0F0F0Fu) | ((((h32 >>  0) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.x >> 4) & 0x0F0F0F0Fu) | ((((h32 >>  4) & 0xFu) * 0x02040810u) & 0x10101010u),
            ( w.y       & 0x0F0F0F0Fu) | ((((h32 >>  8) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.y >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 12) & 0xFu) * 0x02040810u) & 0x10101010u));
        u_hi = make_uint4(
            ( w.z       & 0x0F0F0F0Fu) | ((((h32 >> 16) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.z >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 20) & 0xFu) * 0x02040810u) & 0x10101010u),
            ( w.w       & 0x0F0F0F0Fu) | ((((h32 >> 24) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.w >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 28) & 0xFu) * 0x02040810u) & 0x10101010u));
        sc_out = unpack_k4_scale(reinterpret_cast<const uint4*>(w_sc_e)[(size_t)gn * n_sb + (g >> 3)], g & 7);
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        uint4 w  = reinterpret_cast<const uint4*>(w_qs_e)[(size_t)gn * n_groups + g];
        uint2 h2 = reinterpret_cast<const uint2*>(w_qh_e)[(size_t)gn * n_groups + g];
        u_lo = make_uint4(
            ( w.x       & 0x0F0F0F0Fu) | ((h2.x & 0x03030303u) << 4),
            ((w.x >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0x0C0C0C0Cu) << 2),
            ( w.y       & 0x0F0F0F0Fu) |  (h2.x & 0x30303030u),
            ((w.y >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0xC0C0C0C0u) >> 2));
        u_hi = make_uint4(
            ( w.z       & 0x0F0F0F0Fu) | ((h2.y & 0x03030303u) << 4),
            ((w.z >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0x0C0C0C0Cu) << 2),
            ( w.w       & 0x0F0F0F0Fu) |  (h2.y & 0x30303030u),
            ((w.w >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0xC0C0C0C0u) >> 2));
        sc_out = unpack_k6_scale(reinterpret_cast<const uint16_t*>(w_sc_e)[(size_t)gn * n_groups + g],
                                 reinterpret_cast<const __half*>(w_ds_e)[(size_t)gn * n_sb + (g >> 3)]);
    }
}

__global__ void moe_sort_and_tile_gpu_kernel(
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    int32_t*       __restrict__ tile_meta,
    int32_t*       __restrict__ total_tiles,
    int32_t*       __restrict__ sorted_tok,
    int32_t*       __restrict__ sorted_pair,
    float*         __restrict__ sorted_w,
    int32_t M, int32_t top_k, int32_t num_experts, int32_t tile_bm)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_toff[512];

    int32_t tid = threadIdx.x;
    for (int32_t e = tid; e < num_experts; e += 256) s_cnt[e] = 0;
    __syncthreads();

    int32_t P = M * top_k;
    for (int32_t p = tid; p < P; p += 256) {
        int32_t e = topk_ids[p];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t p_acc = 0, t_acc = 0;
        for (int32_t e = 0; e < num_experts; ++e) {
            int32_t c = s_cnt[e];
            s_off[e]  = p_acc;
            s_cur[e]  = p_acc;
            s_toff[e] = t_acc;
            p_acc    += c;
            t_acc    += (c + tile_bm - 1) / tile_bm;
        }
        *total_tiles = t_acc;
    }
    __syncthreads();

    // Build flat BM=16 or BM=32 tile descriptors
    for (int32_t e = tid; e < num_experts; e += 256) {
        int32_t c  = s_cnt[e];
        int32_t nt = (c + tile_bm - 1) / tile_bm;
        int32_t b  = s_toff[e];
        int32_t o  = s_off[e];
        for (int32_t t = 0; t < nt; ++t) {
            int32_t rem = c - t * tile_bm;
            tile_meta[(b + t) * 3 + 0] = e;
            tile_meta[(b + t) * 3 + 1] = o + t * tile_bm;
            tile_meta[(b + t) * 3 + 2] = (rem > tile_bm) ? tile_bm : rem;
        }
    }

    // Scatter (tok, pair, weight) tuples into contiguous expert buckets
    for (int32_t p = tid; p < P; p += 256) {
        int32_t e   = topk_ids[p];
        int32_t dst = atomicAdd(&s_cur[e], 1);
        sorted_tok[dst]  = p / top_k;
        sorted_pair[dst] = p;
        sorted_w[dst]    = topk_weights[p];
    }
}

// Helper: Unpack one sub-byte quantized group already loaded in VGPRs into (lo, hi) uint4s!
template <WeightFormat FMT>
__device__ __forceinline__ void moe_unpack_reg_group32(
    uint4 w, uint32_t h32, uint2 h2, uint4& u_lo, uint4& u_hi)
{
    if constexpr (FMT == WeightFormat::SQ4A_G32) {
        u_lo = make_uint4( w.x       & 0x0F0F0F0Fu, (w.x >> 4) & 0x0F0F0F0Fu,
                           w.y       & 0x0F0F0F0Fu, (w.y >> 4) & 0x0F0F0F0Fu);
        u_hi = make_uint4( w.z       & 0x0F0F0F0Fu, (w.z >> 4) & 0x0F0F0F0Fu,
                           w.w       & 0x0F0F0F0Fu, (w.w >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        u_lo = make_uint4(
            ( w.x       & 0x0F0F0F0Fu) | ((((h32 >>  0) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.x >> 4) & 0x0F0F0F0Fu) | ((((h32 >>  4) & 0xFu) * 0x02040810u) & 0x10101010u),
            ( w.y       & 0x0F0F0F0Fu) | ((((h32 >>  8) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.y >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 12) & 0xFu) * 0x02040810u) & 0x10101010u));
        u_hi = make_uint4(
            ( w.z       & 0x0F0F0F0Fu) | ((((h32 >> 16) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.z >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 20) & 0xFu) * 0x02040810u) & 0x10101010u),
            ( w.w       & 0x0F0F0F0Fu) | ((((h32 >> 24) & 0xFu) * 0x02040810u) & 0x10101010u),
            ((w.w >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 28) & 0xFu) * 0x02040810u) & 0x10101010u));
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        u_lo = make_uint4(
            ( w.x       & 0x0F0F0F0Fu) | ((h2.x & 0x03030303u) << 4),
            ((w.x >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0x0C0C0C0Cu) << 2),
            ( w.y       & 0x0F0F0F0Fu) |  (h2.x & 0x30303030u),
            ((w.y >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0xC0C0C0C0u) >> 2));
        u_hi = make_uint4(
            ( w.z       & 0x0F0F0F0Fu) | ((h2.y & 0x03030303u) << 4),
            ((w.z >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0x0C0C0C0Cu) << 2),
            ( w.w       & 0x0F0F0F0Fu) |  (h2.y & 0x30303030u),
            ((w.w >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0xC0C0C0C0u) >> 2));
    }
}

// ============================================================================
// ONE-LAUNCH High-BW Fused Grouped Gate + Up + SiLU*Mul + Direct ActQ8 WMMA!
//   - BK_FETCH = 256 (8 threads/row = FULL 128B DRAM cacheline burst for qs!)
//   - Two sub-stages of BK_LDS = 128 unpacked straight from VGPRs (0 bus waste!)
//   - Adaptive BM: 16 (M<128, 128t), 32 (128<=M<768, 256t), 64 (M>=768, 256t)
//   - Keeps LDS <= 32 KB even at BM=64 (2 WGs/CU = 16 waves/CU, 0 VGPR spills!)
// ============================================================================
template <WeightFormat FMT, int TM_TILES>
__launch_bounds__((TM_TILES == 1 ? 128 : 256), 2)
__global__ void moe_grouped_gate_up_silu_q8_kernel(
    const uint8_t* g_qs, const uint8_t* g_qh, const uint8_t* g_sc, const uint8_t* g_ds, size_t g_sqs, size_t g_sqh, size_t g_ssc, size_t g_sds,
    const uint8_t* u_qs, const uint8_t* u_qh, const uint8_t* u_sc, const uint8_t* u_ds, size_t u_sqs, size_t u_sqh, size_t u_ssc, size_t u_sds,
    const uint4*   __restrict__ x_u4,
    const __half*  __restrict__ x_d,
    const __half2* __restrict__ x_s,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ total_tiles,
    const int32_t* __restrict__ sorted_tok,
    int8_t*        __restrict__ h_qs,
    __half*        __restrict__ h_d,
    __half2*       __restrict__ h_sum16,
    int32_t H, int32_t I)
{
    constexpr int BM       = 16 * TM_TILES;
    constexpr int NTHREADS = (TM_TILES == 1) ? 128 : 256;
    constexpr int NWARPS   = NTHREADS >> 5;
    constexpr int WM_WARPS = (TM_TILES == 1) ? 1 : 2;
    constexpr int WTM      = TM_TILES / WM_WARPS; // 1 for BM=16/32, 2 for BM=64!
    constexpr int R8_PASS  = NTHREADS >> 3;       // 16 (128t) or 32 (256t) rows per 8-thread pass
    constexpr bool B_SIGNED = (FMT == WeightFormat::SQ8_G32);

    const int32_t tile_idx = blockIdx.y;
    if (tile_idx >= *total_tiles) return;

    const int32_t exp_id  = tile_meta[tile_idx * 3 + 0];
    const int32_t p_off   = tile_meta[tile_idx * 3 + 1];
    const int32_t cnt     = tile_meta[tile_idx * 3 + 2];
    const int32_t block_n = blockIdx.x * 64;

    const int32_t tid    = threadIdx.x;
    const int32_t wid    = tid >> 5;
    const int32_t wm_id  = (WM_WARPS == 1) ? 0 : (wid >> 2); // 0..1
    const int32_t wn_id  = wid & 3;                          // 0..3 (4 x 16 = 64 N-cols!)
    const int32_t lane   = tid & 31;
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    __shared__ int32_t s_tok[BM];
    __shared__ uint4   sA[BM][9];         // BM=16: 2.3KB, BM=32: 4.5KB, BM=64: 9.2KB
    __shared__ union {
        uint4 sBg[64][9];                 // 9.2 KB
        float sH[32][65];                 // 8.3 KB (streams 32 rows at a time -> fits inside sBg!)
    } u_bg;
    __shared__ uint4   sBu[64][9];        // 9.2 KB
    __shared__ float   sAd[4][BM];        // 0.25 - 1 KB
    __shared__ __half2 sAsum[4][BM];      // 0.25 - 1 KB (packed __half2 -> fits <= 32 KB even at BM=64!)
    __shared__ __half2 sBsc_g[4][64];     // 1 KB
    __shared__ __half2 sBsc_u[4][64];     // 1 KB

    if (tid < BM) s_tok[tid] = (tid < cnt) ? sorted_tok[p_off + tid] : -1;
    __syncthreads();

    moe_f8_vec g_acc[WTM], u_acc[WTM];
    #pragma unroll
    for (int tm = 0; tm < WTM; ++tm) {
        g_acc[tm] = {0,0,0,0,0,0,0,0};
        u_acc[tm] = {0,0,0,0,0,0,0,0};
    }

    const uint8_t* g_qs_e = g_qs + (size_t)exp_id * g_sqs;
    const uint8_t* g_qh_e = g_qh ? (g_qh + (size_t)exp_id * g_sqh) : nullptr;
    const uint8_t* g_sc_e = g_sc + (size_t)exp_id * g_ssc;
    const uint8_t* g_ds_e = g_ds ? (g_ds + (size_t)exp_id * g_sds) : nullptr;
    const uint8_t* u_qs_e = u_qs + (size_t)exp_id * u_sqs;
    const uint8_t* u_qh_e = u_qh ? (u_qh + (size_t)exp_id * u_sqh) : nullptr;
    const uint8_t* u_sc_e = u_sc + (size_t)exp_id * u_ssc;
    const uint8_t* u_ds_e = u_ds ? (u_ds + (size_t)exp_id * u_sds) : nullptr;

    const int32_t n_groups = H >> 5;
    const int32_t n_sb     = H >> 8;
    const int32_t u4_str   = H >> 4;
    const int32_t r8       = tid >> 3; // 0..R8_PASS-1
    const int32_t c8       = tid & 7;  // 0..7 (8 threads/row = FULL 128B cacheline!)
    const int32_t kg8      = c8 >> 1;  // 0..3
    const int32_t wm_base  = wm_id * (WTM * 16);

    constexpr int B_PASSES = 64 / R8_PASS; // 4 (128t) or 2 (256t)

    const int32_t n_ksteps = (n_groups + 7) >> 3;
    const int32_t k_start  = (exp_id * 2 + (int32_t)blockIdx.x) % n_ksteps; // 100% deterministic DRAM-channel stagger!
    for (int32_t ks = 0; ks < n_ksteps; ++ks) {
        const int32_t g0 = ((k_start + ks) % n_ksteps) * 8;
        // 1. Coalesced 128B-burst load of BOTH Gate & Up for 8 groups (sub-byte formats)!
        uint4    wg[B_PASSES], wu[B_PASSES];
        uint32_t hg5[B_PASSES], hu5[B_PASSES];
        uint2    hg6[B_PASSES], hu6[B_PASSES];
        __half2  sg[B_PASSES], su[B_PASSES];

        if constexpr (!B_SIGNED) {
            const int32_t gb   = g0 + c8;
            const int32_t sb_b = g0 >> 3;
            const bool    g_ok = (gb < n_groups);
            const uint4*  gql  = reinterpret_cast<const uint4*>(g_qs_e);
            const uint4*  uql  = reinterpret_cast<const uint4*>(u_qs_e);
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int32_t gn  = block_n + p * R8_PASS + r8;
                size_t  idx = (size_t)gn * n_groups + gb;
                if (g_ok) {
                    wg[p] = gql[idx];
                    wu[p] = uql[idx];
                    if constexpr (FMT == WeightFormat::SQ6_G16) {
                        hg6[p] = reinterpret_cast<const uint2*>(g_qh_e)[idx];
                        hu6[p] = reinterpret_cast<const uint2*>(u_qh_e)[idx];
                        float2 sgf = unpack_k6_scale(reinterpret_cast<const uint16_t*>(g_sc_e)[idx],
                                                     reinterpret_cast<const __half*>(g_ds_e)[(size_t)gn * n_sb + sb_b]);
                        float2 suf = unpack_k6_scale(reinterpret_cast<const uint16_t*>(u_sc_e)[idx],
                                                     reinterpret_cast<const __half*>(u_ds_e)[(size_t)gn * n_sb + sb_b]);
                        sg[p] = __floats2half2_rn(sgf.x, sgf.y);
                        su[p] = __floats2half2_rn(suf.x, suf.y);
                    } else {
                        if constexpr (FMT == WeightFormat::SQ5A_G32) {
                            hg5[p] = reinterpret_cast<const uint32_t*>(g_qh_e)[idx];
                            hu5[p] = reinterpret_cast<const uint32_t*>(u_qh_e)[idx];
                        }
                        size_t sbi = (size_t)gn * n_sb + sb_b;
                        float2 sgf = load_unpack_k4_scale_w8(&reinterpret_cast<const uint4*>(g_sc_e)[sbi], c8);
                        float2 suf = load_unpack_k4_scale_w8(&reinterpret_cast<const uint4*>(u_sc_e)[sbi], c8);
                        sg[p] = __floats2half2_rn(sgf.x, sgf.y);
                        su[p] = __floats2half2_rn(suf.x, suf.y);
                    }
                } else {
                    wg[p] = make_uint4(0,0,0,0); wu[p] = make_uint4(0,0,0,0);
                    sg[p] = __floats2half2_rn(0.0f, 0.0f); su[p] = __floats2half2_rn(0.0f, 0.0f);
                    hg5[p] = 0; hu5[p] = 0; hg6[p] = make_uint2(0,0); hu6[p] = make_uint2(0,0);
                }
            }
        }

        // 2. Two sub-stages of BK_LDS = 128 (4 groups each)
        #pragma nounroll
        for (int sub = 0; sub < 2; ++sub) {
            const int32_t gs = g0 + sub * 4;
            if (gs >= n_groups) break;

            // Load A [BM, 128] (FULL 128B cacheline per row!)
            constexpr int A_PASSES = (BM + R8_PASS - 1) / R8_PASS;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int32_t lr = p * R8_PASS + r8;
                if (lr < BM) {
                    int32_t tok = s_tok[lr];
                    int32_t ga  = gs + kg8;
                    if (tok >= 0 && ga < n_groups) {
                        sA[lr][c8] = x_u4[(size_t)tok * u4_str + gs * 2 + c8];
                        if ((c8 & 1) == 0) {
                            sAd[kg8][lr]   = __half2float(x_d[(size_t)tok * n_groups + ga]);
                            sAsum[kg8][lr] = x_s[(size_t)tok * n_groups + ga];
                        }
                    } else {
                        sA[lr][c8] = make_uint4(0,0,0,0);
                        if ((c8 & 1) == 0) {
                            sAd[kg8][lr]   = 0.0f;
                            sAsum[kg8][lr] = __floats2half2_rn(0.0f, 0.0f);
                        }
                    }
                }
            }

            // Populate sBg / sBu [64, 128]
            if constexpr (B_SIGNED) {
                const uint4*  gql = reinterpret_cast<const uint4*>(g_qs_e);
                const uint4*  uql = reinterpret_cast<const uint4*>(u_qs_e);
                const __half* gsc = reinterpret_cast<const __half*>(g_sc_e);
                const __half* usc = reinterpret_cast<const __half*>(u_sc_e);
                const int32_t ga  = gs + kg8;
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    int32_t lr = p * R8_PASS + r8;
                    int32_t gn = block_n + lr;
                    if (ga < n_groups) {
                        u_bg.sBg[lr][c8] = gql[(size_t)gn * u4_str + gs * 2 + c8];
                        sBu[lr][c8]      = uql[(size_t)gn * u4_str + gs * 2 + c8];
                        if ((c8 & 1) == 0) {
                            sBsc_g[kg8][lr] = __halves2half2(gsc[(size_t)gn * n_groups + ga], __float2half(0.0f));
                            sBsc_u[kg8][lr] = __halves2half2(usc[(size_t)gn * n_groups + ga], __float2half(0.0f));
                        }
                    } else {
                        u_bg.sBg[lr][c8] = make_uint4(0,0,0,0);
                        sBu[lr][c8]      = make_uint4(0,0,0,0);
                        if ((c8 & 1) == 0) {
                            sBsc_g[kg8][lr] = __floats2half2_rn(0.0f, 0.0f);
                            sBsc_u[kg8][lr] = __floats2half2_rn(0.0f, 0.0f);
                        }
                    }
                }
            } else if ((c8 >> 2) == sub) {
                const int32_t c4 = c8 & 3;
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    int32_t lr = p * R8_PASS + r8;
                    uint4 lo, hi;
                    moe_unpack_reg_group32<FMT>(wg[p], hg5[p], hg6[p], lo, hi);
                    u_bg.sBg[lr][c4 * 2 + 0] = lo; u_bg.sBg[lr][c4 * 2 + 1] = hi; sBsc_g[c4][lr] = sg[p];
                    moe_unpack_reg_group32<FMT>(wu[p], hu5[p], hu6[p], lo, hi);
                    sBu[lr][c4 * 2 + 0]      = lo; sBu[lr][c4 * 2 + 1]      = hi; sBsc_u[c4][lr] = su[p];
                }
            }
            __syncthreads();

            // Skip empty half-warps (e.g. cnt <= 16 on BM=32 -> saves ~30% WMMA compute at M=512!)
            if (wm_base < cnt) {
                #pragma nounroll
                for (int kg = 0; kg < 4; ++kg) {
                    int32_t nl = wn_id * 16 + l_mn;
                    uint4 gbv0 = u_bg.sBg[nl][kg * 2 + 0], gbv1 = u_bg.sBg[nl][kg * 2 + 1];
                    uint4 ubv0 = sBu[nl][kg * 2 + 0],      ubv1 = sBu[nl][kg * 2 + 1];
                    moe_i8x4_vec gb0 = {(int32_t)gbv0.x, (int32_t)gbv0.y, (int32_t)gbv0.z, (int32_t)gbv0.w};
                    moe_i8x4_vec gb1 = {(int32_t)gbv1.x, (int32_t)gbv1.y, (int32_t)gbv1.z, (int32_t)gbv1.w};
                    moe_i8x4_vec ub0 = {(int32_t)ubv0.x, (int32_t)ubv0.y, (int32_t)ubv0.z, (int32_t)ubv0.w};
                    moe_i8x4_vec ub1 = {(int32_t)ubv1.x, (int32_t)ubv1.y, (int32_t)ubv1.z, (int32_t)ubv1.w};
                    float2 gsm = __half22float2(sBsc_g[kg][nl]);
                    float2 usm = __half22float2(sBsc_u[kg][nl]);

                    #pragma unroll
                    for (int tm = 0; tm < WTM; ++tm) {
                        int32_t mr = wm_base + tm * 16;
                        if (mr >= cnt) break;
                        uint4 av0 = sA[mr + l_mn][kg * 2 + 0], av1 = sA[mr + l_mn][kg * 2 + 1];
                        moe_i8x4_vec a0 = {(int32_t)av0.x, (int32_t)av0.y, (int32_t)av0.z, (int32_t)av0.w};
                        moe_i8x4_vec a1 = {(int32_t)av1.x, (int32_t)av1.y, (int32_t)av1.z, (int32_t)av1.w};

                        if constexpr (FMT == WeightFormat::SQ6_G16) {
                            moe_i8_out z = {0,0,0,0,0,0,0,0};
                            moe_i8_out d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, gb0, z, false);
                            moe_i8_out u0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, ub0, z, false);
                            moe_i8_out d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, gb1, z, false);
                            moe_i8_out u1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, ub1, z, false);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                int32_t ml = mr + 2 * i + l_half;
                                float da = sAd[kg][ml];
                                float2 sa = __half22float2(sAsum[kg][ml]);
                                float vg = fmaf((float)d0[i], da * gsm.x, fmaf(-32.0f * gsm.x, sa.x, g_acc[tm][i]));
                                g_acc[tm][i] = fmaf((float)d1[i], da * gsm.y, fmaf(-32.0f * gsm.y, sa.y, vg));
                                float vu = fmaf((float)u0[i], da * usm.x, fmaf(-32.0f * usm.x, sa.x, u_acc[tm][i]));
                                u_acc[tm][i] = fmaf((float)u1[i], da * usm.y, fmaf(-32.0f * usm.y, sa.y, vu));
                            }
                        } else {
                            moe_i8_out ga = {0,0,0,0,0,0,0,0}, ua = {0,0,0,0,0,0,0,0};
                            ga = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, B_SIGNED, gb0, ga, false);
                            ua = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, B_SIGNED, ub0, ua, false);
                            ga = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, B_SIGNED, gb1, ga, false);
                            ua = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, B_SIGNED, ub1, ua, false);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                int32_t ml = mr + 2 * i + l_half;
                                float da = sAd[kg][ml];
                                float base_g = g_acc[tm][i], base_u = u_acc[tm][i];
                                if constexpr (!B_SIGNED) {
                                    float2 sa2 = __half22float2(sAsum[kg][ml]);
                                    float sa = sa2.x + sa2.y;
                                    base_g = fmaf(-gsm.y, sa, base_g);
                                    base_u = fmaf(-usm.y, sa, base_u);
                                }
                                g_acc[tm][i] = fmaf((float)ga[i], da * gsm.x, base_g);
                                u_acc[tm][i] = fmaf((float)ua[i], da * usm.x, base_u);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // 3. Fused SiLU(gate)*up -> u_bg.sH (32 rows/pass) -> Direct ActQ8 into sorted_h_q8!
    const int32_t c_loc    = wn_id * 16 + l_mn;
    const int32_t i_groups = I >> 5;
    constexpr int OUT_PASSES = (BM + 31) / 32; // 1 for BM=16/32, 2 for BM=64
    for (int hp = 0; hp < OUT_PASSES; ++hp) {
        const int32_t row_lo = hp * 32;
        if (row_lo >= cnt) break;
        #pragma unroll
        for (int tm = 0; tm < WTM; ++tm) {
            int32_t mr = wm_base + tm * 16;
            if (mr >= row_lo && mr < row_lo + 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t r = mr + 2 * i + l_half;
                    if (r < cnt) u_bg.sH[r - row_lo][c_loc] = moe_silu(g_acc[tm][i]) * u_acc[tm][i];
                }
            }
        }
        __syncthreads();
        const int32_t n_rows = min(32, cnt - row_lo);
        for (int32_t idx = wid; idx < n_rows * 2; idx += NWARPS) {
            int32_t rl    = idx >> 1;
            int32_t g_sub = idx & 1;
            float v     = u_bg.sH[rl][g_sub * 32 + lane];
            float amax  = moe_w32_max(fabsf(v));
            float sc    = amax * (1.0f / 127.0f);
            float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

            int32_t g_abs = (p_off + row_lo + rl) * i_groups + blockIdx.x * 2 + g_sub;
            h_qs[(g_abs << 5) + lane] = (int8_t)q;
            float s16  = moe_h16_sum(v);
            float s_hi = __shfl(s16, 16, 32);
            if (lane == 0) {
                h_d[g_abs]     = __float2half(sc);
                h_sum16[g_abs] = __floats2half2_rn(s16, s_hi);
            }
        }
        if (hp + 1 < OUT_PASSES) __syncthreads();
    }
}

// ============================================================================
// ONE-LAUNCH High-BW Fused Grouped Down Projection + Zero-Atomic Partial Write!
//   - BK_FETCH = 256 (8 threads/row = FULL 128B DRAM cacheline burst -> only 2 bursts for I=512!)
//   - Adaptive BM: 16 (M<128), 32 (128<=M<768), 64 (M>=768) -> <= 23 KB LDS (2-4 WGs/CU!)
// ============================================================================
template <WeightFormat FMT, int TM_TILES>
__launch_bounds__((TM_TILES == 1 ? 128 : 256), 2)
__global__ void moe_grouped_down_scatter_kernel(
    const uint8_t* d_qs, const uint8_t* d_qh, const uint8_t* d_sc, const uint8_t* d_ds, size_t d_sqs, size_t d_sqh, size_t d_ssc, size_t d_sds,
    const uint4*   __restrict__ h_u4,
    const __half*  __restrict__ h_d,
    const __half2* __restrict__ h_s,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ total_tiles,
    const int32_t* __restrict__ sorted_pair,
    const float*   __restrict__ sorted_w,
    float*         __restrict__ partial_out,
    int32_t H, int32_t I)
{
    constexpr int BM       = 16 * TM_TILES;
    constexpr int NTHREADS = (TM_TILES == 1) ? 128 : 256;
    constexpr int WM_WARPS = (TM_TILES == 1) ? 1 : 2;
    constexpr int WTM      = TM_TILES / WM_WARPS;
    constexpr int R8_PASS  = NTHREADS >> 3;
    constexpr int B_PASSES = 64 / R8_PASS;
    constexpr bool B_SIGNED = (FMT == WeightFormat::SQ8_G32);

    const int32_t tile_idx = blockIdx.y;
    if (tile_idx >= *total_tiles) return;

    const int32_t exp_id  = tile_meta[tile_idx * 3 + 0];
    const int32_t p_off   = tile_meta[tile_idx * 3 + 1];
    const int32_t cnt     = tile_meta[tile_idx * 3 + 2];
    const int32_t block_n = blockIdx.x * 64;

    const int32_t tid    = threadIdx.x;
    const int32_t wid    = tid >> 5;
    const int32_t wm_id  = (WM_WARPS == 1) ? 0 : (wid >> 2);
    const int32_t wn_id  = wid & 3;
    const int32_t lane   = tid & 31;
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    __shared__ int32_t s_pair[BM];
    __shared__ float   s_w[BM];
    __shared__ uint4   sA[BM][9];
    __shared__ uint4   sB[64][9];
    __shared__ float   sAd[4][BM];
    __shared__ __half2 sAsum[4][BM];
    __shared__ __half2 sBsc[4][64];

    if (tid < BM) {
        s_pair[tid] = (tid < cnt) ? sorted_pair[p_off + tid] : -1;
        s_w[tid]    = (tid < cnt) ? sorted_w[p_off + tid]    : 0.0f;
    }
    __syncthreads();

    moe_f8_vec f_acc[WTM];
    #pragma unroll
    for (int tm = 0; tm < WTM; ++tm) f_acc[tm] = {0,0,0,0,0,0,0,0};

    const uint8_t* d_qs_e = d_qs + (size_t)exp_id * d_sqs;
    const uint8_t* d_qh_e = d_qh ? (d_qh + (size_t)exp_id * d_sqh) : nullptr;
    const uint8_t* d_sc_e = d_sc + (size_t)exp_id * d_ssc;
    const uint8_t* d_ds_e = d_ds ? (d_ds + (size_t)exp_id * d_sds) : nullptr;

    const int32_t n_groups = I >> 5;
    const int32_t n_sb     = I >> 8;
    const int32_t u4_str   = I >> 4;
    const int32_t r8       = tid >> 3;
    const int32_t c8       = tid & 7;
    const int32_t kg8      = c8 >> 1;
    const int32_t wm_base  = wm_id * (WTM * 16);

    const int32_t n_ksteps = (n_groups + 7) >> 3;
    const int32_t k_start  = (exp_id + (int32_t)blockIdx.x) % n_ksteps;
    for (int32_t ks = 0; ks < n_ksteps; ++ks) {
        const int32_t g0 = ((k_start + ks) % n_ksteps) * 8;
        uint4    wb[B_PASSES];
        uint32_t hb5[B_PASSES];
        uint2    hb6[B_PASSES];
        __half2  sb[B_PASSES];

        if constexpr (!B_SIGNED) {
            const int32_t gb   = g0 + c8;
            const int32_t sb_b = g0 >> 3;
            const bool    g_ok = (gb < n_groups);
            const uint4*  dql  = reinterpret_cast<const uint4*>(d_qs_e);
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                int32_t gn  = block_n + p * R8_PASS + r8;
                size_t  idx = (size_t)gn * n_groups + gb;
                if (g_ok) {
                    wb[p] = dql[idx];
                    if constexpr (FMT == WeightFormat::SQ6_G16) {
                        hb6[p] = reinterpret_cast<const uint2*>(d_qh_e)[idx];
                        float2 sbf = unpack_k6_scale(reinterpret_cast<const uint16_t*>(d_sc_e)[idx],
                                                     reinterpret_cast<const __half*>(d_ds_e)[(size_t)gn * n_sb + sb_b]);
                        sb[p] = __floats2half2_rn(sbf.x, sbf.y);
                    } else {
                        if constexpr (FMT == WeightFormat::SQ5A_G32) {
                            hb5[p] = reinterpret_cast<const uint32_t*>(d_qh_e)[idx];
                        }
                        float2 sbf = load_unpack_k4_scale_w8(&reinterpret_cast<const uint4*>(d_sc_e)[(size_t)gn * n_sb + sb_b], c8);
                        sb[p] = __floats2half2_rn(sbf.x, sbf.y);
                    }
                } else {
                    wb[p] = make_uint4(0,0,0,0); sb[p] = __floats2half2_rn(0.0f, 0.0f);
                    hb5[p] = 0; hb6[p] = make_uint2(0,0);
                }
            }
        }

        #pragma nounroll
        for (int sub = 0; sub < 2; ++sub) {
            const int32_t gs = g0 + sub * 4;
            if (gs >= n_groups) break;

            constexpr int A_PASSES = (BM + R8_PASS - 1) / R8_PASS;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                int32_t lr = p * R8_PASS + r8;
                if (lr < BM) {
                    int32_t ga = gs + kg8;
                    if (lr < cnt && ga < n_groups) {
                        int32_t pr = p_off + lr;
                        sA[lr][c8] = h_u4[(size_t)pr * u4_str + gs * 2 + c8];
                        if ((c8 & 1) == 0) {
                            sAd[kg8][lr]   = __half2float(h_d[(size_t)pr * n_groups + ga]);
                            sAsum[kg8][lr] = h_s[(size_t)pr * n_groups + ga];
                        }
                    } else {
                        sA[lr][c8] = make_uint4(0,0,0,0);
                        if ((c8 & 1) == 0) {
                            sAd[kg8][lr]   = 0.0f;
                            sAsum[kg8][lr] = __floats2half2_rn(0.0f, 0.0f);
                        }
                    }
                }
            }

            if constexpr (B_SIGNED) {
                const uint4*  dql = reinterpret_cast<const uint4*>(d_qs_e);
                const __half* dsc = reinterpret_cast<const __half*>(d_sc_e);
                const int32_t ga  = gs + kg8;
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    int32_t lr = p * R8_PASS + r8;
                    int32_t gn = block_n + lr;
                    if (ga < n_groups) {
                        sB[lr][c8] = dql[(size_t)gn * u4_str + gs * 2 + c8];
                        if ((c8 & 1) == 0) sBsc[kg8][lr] = __halves2half2(dsc[(size_t)gn * n_groups + ga], __float2half(0.0f));
                    } else {
                        sB[lr][c8] = make_uint4(0,0,0,0);
                        if ((c8 & 1) == 0) sBsc[kg8][lr] = __floats2half2_rn(0.0f, 0.0f);
                    }
                }
            } else if ((c8 >> 2) == sub) {
                const int32_t c4 = c8 & 3;
                #pragma unroll
                for (int p = 0; p < B_PASSES; ++p) {
                    int32_t lr = p * R8_PASS + r8;
                    uint4 lo, hi;
                    moe_unpack_reg_group32<FMT>(wb[p], hb5[p], hb6[p], lo, hi);
                    sB[lr][c4 * 2 + 0] = lo; sB[lr][c4 * 2 + 1] = hi; sBsc[c4][lr] = sb[p];
                }
            }
            __syncthreads();

            if (wm_base < cnt) {
                #pragma nounroll
                for (int kg = 0; kg < 4; ++kg) {
                    int32_t nl = wn_id * 16 + l_mn;
                    uint4 bv0 = sB[nl][kg * 2 + 0], bv1 = sB[nl][kg * 2 + 1];
                    moe_i8x4_vec b0 = {(int32_t)bv0.x, (int32_t)bv0.y, (int32_t)bv0.z, (int32_t)bv0.w};
                    moe_i8x4_vec b1 = {(int32_t)bv1.x, (int32_t)bv1.y, (int32_t)bv1.z, (int32_t)bv1.w};
                    float2 sm = __half22float2(sBsc[kg][nl]);

                    #pragma unroll
                    for (int tm = 0; tm < WTM; ++tm) {
                        int32_t mr = wm_base + tm * 16;
                        if (mr >= cnt) break;
                        uint4 av0 = sA[mr + l_mn][kg * 2 + 0], av1 = sA[mr + l_mn][kg * 2 + 1];
                        moe_i8x4_vec a0 = {(int32_t)av0.x, (int32_t)av0.y, (int32_t)av0.z, (int32_t)av0.w};
                        moe_i8x4_vec a1 = {(int32_t)av1.x, (int32_t)av1.y, (int32_t)av1.z, (int32_t)av1.w};

                        if constexpr (FMT == WeightFormat::SQ6_G16) {
                            moe_i8_out z = {0,0,0,0,0,0,0,0};
                            moe_i8_out d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b0, z, false);
                            moe_i8_out d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b1, z, false);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                int32_t ml = mr + 2 * i + l_half;
                                float da = sAd[kg][ml];
                                float2 sa = __half22float2(sAsum[kg][ml]);
                                float v = fmaf((float)d0[i], da * sm.x, fmaf(-32.0f * sm.x, sa.x, f_acc[tm][i]));
                                f_acc[tm][i] = fmaf((float)d1[i], da * sm.y, fmaf(-32.0f * sm.y, sa.y, v));
                            }
                        } else {
                            moe_i8_out acc = {0,0,0,0,0,0,0,0};
                            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, B_SIGNED, b0, acc, false);
                            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, B_SIGNED, b1, acc, false);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                int32_t ml = mr + 2 * i + l_half;
                                float da = sAd[kg][ml];
                                float base = f_acc[tm][i];
                                if constexpr (!B_SIGNED) {
                                    float2 sa2 = __half22float2(sAsum[kg][ml]);
                                    base = fmaf(-sm.y, sa2.x + sa2.y, base);
                                }
                                f_acc[tm][i] = fmaf((float)acc[i], da * sm.x, base);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    int32_t gn = block_n + wn_id * 16 + l_mn;
    if (gn < H && wm_base < cnt) {
        #pragma unroll
        for (int tm = 0; tm < WTM; ++tm) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t r = wm_base + tm * 16 + 2 * i + l_half;
                if (r < cnt) {
                    partial_out[(size_t)s_pair[r] * H + gn] = s_w[r] * f_acc[tm][i];
                }
            }
        }
    }
}

// Deterministic Prefill Reduce: out_f32[m,d] = shexp_gate[m]*out_f32[m,d] + sum_{s=0..top_k-1} partial[(m*top_k+s), d]
__global__ void moe_prefill_reduce_add_kernel(
    const float* __restrict__ partial_out, // [M * top_k, H]
    const float* __restrict__ shexp_gate,  // [M]
    float*       __restrict__ out_f32,     // [M, H] (in: unscaled shared expert, out: full MoE sum)
    int32_t M, int32_t H, int32_t top_k)
{
    const int32_t m = blockIdx.y;
    const int32_t d = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (m >= M || d >= H) return;

    float4*       out4 = reinterpret_cast<float4*>(out_f32 + (size_t)m * H + d);
    const float4* p4   = reinterpret_cast<const float4*>(partial_out + (size_t)m * top_k * H + d);
    const size_t  str4 = (size_t)H >> 2;

    float  sg  = shexp_gate[m];
    float4 sh  = *out4;
    float4 acc = p4[0];
    #pragma unroll
    for (int32_t s = 1; s < 8; ++s) {
        if (s < top_k) {
            float4 v = p4[(size_t)s * str4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    for (int32_t s = 8; s < top_k; ++s) {
        float4 v = p4[(size_t)s * str4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc.x = fmaf(sg, sh.x, acc.x);
    acc.y = fmaf(sg, sh.y, acc.y);
    acc.z = fmaf(sg, sh.z, acc.z);
    acc.w = fmaf(sg, sh.w, acc.w);
    *out4 = acc;
}

__global__ void moe_silu_mul_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t count, int32_t I)
{
    int32_t n_groups = I >> 5;
    int32_t warp_id  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int32_t lane     = threadIdx.x & 31;
    if (warp_id >= count * n_groups) return;
    int32_t idx = (warp_id << 5) + lane;
    float v = moe_silu(gate[idx]) * up[idx];

    float amax = moe_w32_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    qs[idx] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
    float s16 = moe_h16_sum(v);
    float s_hi = __shfl(s16, 16, 32);
    if (lane == 0) {
        d_out[warp_id]     = __float2half(d);
        sum16_out[warp_id] = __floats2half2_rn(s16, s_hi);
    }
}

__global__ void moe_scale_rows_kernel(
    float* __restrict__ x, const float* __restrict__ scale_per_row, int32_t M, int32_t D)
{
    int32_t m = blockIdx.y;
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= D) return;
    x[(size_t)m * D + c] *= scale_per_row[m];
}

void launch_moe_prefill_grouped(
    const ActQ8& X_q8, const float* X_f32,
    const WeightMatrix& gate_exps, const WeightMatrix& up_exps, const WeightMatrix& down_exps,
    const WeightMatrix& gate_shexp, const WeightMatrix& up_shexp, const WeightMatrix& down_shexp,
    const int32_t* topk_ids_dev, const float* topk_w_dev, const float* shexp_gate,
    float* scratch_buf, ActQ8 scratch_q8_inter, float* out_f32,
    int32_t M, int32_t top_k, int32_t num_experts, hipStream_t stream)
{
    const int32_t H = gate_exps.K;
    const int32_t I = gate_exps.N;

    float* sh_gate = scratch_buf;
    float* sh_up   = sh_gate + (size_t)M * I;

    // 1. Shared Expert (reuses already-quantized X_q8 -> ZERO re-quantization!)
    launch_linear(gate_shexp, X_q8, X_f32, sh_gate, M, stream);
    launch_linear(up_shexp,   X_q8, X_f32, sh_up,   M, stream);
    {
        int32_t total_g = M * (I >> 5);
        hipLaunchKernelGGL(moe_silu_mul_q8_kernel, dim3((total_g + 3) / 4), dim3(128), 0, stream,
            sh_gate, sh_up, scratch_q8_inter.qs,
            reinterpret_cast<__half*>(scratch_q8_inter.d), reinterpret_cast<__half2*>(scratch_q8_inter.sum16), M, I);
    }
    launch_linear(down_shexp, scratch_q8_inter, sh_gate, out_f32, M, stream);

    // 2. On-GPU zero-sync sort + adaptive BM=16 (M<128), BM=32 (128..767), BM=64 (M>=768)!
    const int32_t P         = M * top_k;
    const int32_t tile_bm   = (M >= 768) ? 64 : ((M >= 128) ? 32 : 16);
    const int32_t max_tiles = (P + tile_bm - 1) / tile_bm + num_experts;
    MoePrefillGpuWs& ws     = get_moe_prefill_ws(P, max_tiles, I, H);

    hipLaunchKernelGGL(
        moe_sort_and_tile_gpu_kernel, dim3(1), dim3(256), 0, stream,
        topk_ids_dev, topk_w_dev, ws.tile_meta, ws.total_tiles, ws.sorted_tok, ws.sorted_pair, ws.sorted_w,
        M, top_k, num_experts, tile_bm);

    // 3. ONE-LAUNCH BK256-Burst Fused Grouped Gate + Up + SiLU*Mul + ActQ8 across ALL 256 experts!
    auto launch_gu = [&](auto fmt_tag) {
        constexpr WeightFormat F = decltype(fmt_tag)::value;
        if (tile_bm == 64) {
            hipLaunchKernelGGL(
                (moe_grouped_gate_up_silu_q8_kernel<F, 4>), dim3(I / 64, max_tiles), dim3(256), 0, stream,
                (const uint8_t*)gate_exps.qs, (const uint8_t*)gate_exps.qh, (const uint8_t*)gate_exps.scales, (const uint8_t*)gate_exps.d_super,
                gate_exps.stride_qs, gate_exps.stride_qh, gate_exps.stride_scales, gate_exps.stride_d_super,
                (const uint8_t*)up_exps.qs, (const uint8_t*)up_exps.qh, (const uint8_t*)up_exps.scales, (const uint8_t*)up_exps.d_super,
                up_exps.stride_qs, up_exps.stride_qh, up_exps.stride_scales, up_exps.stride_d_super,
                reinterpret_cast<const uint4*>(X_q8.qs), reinterpret_cast<const __half*>(X_q8.d),
                reinterpret_cast<const __half2*>(X_q8.sum16),
                ws.tile_meta, ws.total_tiles, ws.sorted_tok,
                ws.h_qs, ws.h_d, ws.h_sum16, H, I);
        } else if (tile_bm == 32) {
            hipLaunchKernelGGL(
                (moe_grouped_gate_up_silu_q8_kernel<F, 2>), dim3(I / 64, max_tiles), dim3(256), 0, stream,
                (const uint8_t*)gate_exps.qs, (const uint8_t*)gate_exps.qh, (const uint8_t*)gate_exps.scales, (const uint8_t*)gate_exps.d_super,
                gate_exps.stride_qs, gate_exps.stride_qh, gate_exps.stride_scales, gate_exps.stride_d_super,
                (const uint8_t*)up_exps.qs, (const uint8_t*)up_exps.qh, (const uint8_t*)up_exps.scales, (const uint8_t*)up_exps.d_super,
                up_exps.stride_qs, up_exps.stride_qh, up_exps.stride_scales, up_exps.stride_d_super,
                reinterpret_cast<const uint4*>(X_q8.qs), reinterpret_cast<const __half*>(X_q8.d),
                reinterpret_cast<const __half2*>(X_q8.sum16),
                ws.tile_meta, ws.total_tiles, ws.sorted_tok,
                ws.h_qs, ws.h_d, ws.h_sum16, H, I);
        } else {
            hipLaunchKernelGGL(
                (moe_grouped_gate_up_silu_q8_kernel<F, 1>), dim3(I / 64, max_tiles), dim3(128), 0, stream,
                (const uint8_t*)gate_exps.qs, (const uint8_t*)gate_exps.qh, (const uint8_t*)gate_exps.scales, (const uint8_t*)gate_exps.d_super,
                gate_exps.stride_qs, gate_exps.stride_qh, gate_exps.stride_scales, gate_exps.stride_d_super,
                (const uint8_t*)up_exps.qs, (const uint8_t*)up_exps.qh, (const uint8_t*)up_exps.scales, (const uint8_t*)up_exps.d_super,
                up_exps.stride_qs, up_exps.stride_qh, up_exps.stride_scales, up_exps.stride_d_super,
                reinterpret_cast<const uint4*>(X_q8.qs), reinterpret_cast<const __half*>(X_q8.d),
                reinterpret_cast<const __half2*>(X_q8.sum16),
                ws.tile_meta, ws.total_tiles, ws.sorted_tok,
                ws.h_qs, ws.h_d, ws.h_sum16, H, I);
        }
    };
    switch (gate_exps.fmt) {
        case WeightFormat::SQ4A_G32: launch_gu(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); break;
        case WeightFormat::SQ5A_G32: launch_gu(std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); break;
        case WeightFormat::SQ6_G16:  launch_gu(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  break;
        default:                     launch_gu(std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});  break;
    }

    // 4. ONE-LAUNCH BK256-Burst Fused Grouped Down + Zero-Atomic Deterministic Partial Scatter + Reduce!
    auto launch_dn = [&](auto fmt_tag) {
        constexpr WeightFormat F = decltype(fmt_tag)::value;
        if (tile_bm == 64) {
            hipLaunchKernelGGL(
                (moe_grouped_down_scatter_kernel<F, 4>), dim3(H / 64, max_tiles), dim3(256), 0, stream,
                (const uint8_t*)down_exps.qs, (const uint8_t*)down_exps.qh, (const uint8_t*)down_exps.scales, (const uint8_t*)down_exps.d_super,
                down_exps.stride_qs, down_exps.stride_qh, down_exps.stride_scales, down_exps.stride_d_super,
                reinterpret_cast<const uint4*>(ws.h_qs), ws.h_d, ws.h_sum16,
                ws.tile_meta, ws.total_tiles, ws.sorted_pair, ws.sorted_w, ws.partial_out, H, I);
        } else if (tile_bm == 32) {
            hipLaunchKernelGGL(
                (moe_grouped_down_scatter_kernel<F, 2>), dim3(H / 64, max_tiles), dim3(256), 0, stream,
                (const uint8_t*)down_exps.qs, (const uint8_t*)down_exps.qh, (const uint8_t*)down_exps.scales, (const uint8_t*)down_exps.d_super,
                down_exps.stride_qs, down_exps.stride_qh, down_exps.stride_scales, down_exps.stride_d_super,
                reinterpret_cast<const uint4*>(ws.h_qs), ws.h_d, ws.h_sum16,
                ws.tile_meta, ws.total_tiles, ws.sorted_pair, ws.sorted_w, ws.partial_out, H, I);
        } else {
            hipLaunchKernelGGL(
                (moe_grouped_down_scatter_kernel<F, 1>), dim3(H / 64, max_tiles), dim3(128), 0, stream,
                (const uint8_t*)down_exps.qs, (const uint8_t*)down_exps.qh, (const uint8_t*)down_exps.scales, (const uint8_t*)down_exps.d_super,
                down_exps.stride_qs, down_exps.stride_qh, down_exps.stride_scales, down_exps.stride_d_super,
                reinterpret_cast<const uint4*>(ws.h_qs), ws.h_d, ws.h_sum16,
                ws.tile_meta, ws.total_tiles, ws.sorted_pair, ws.sorted_w, ws.partial_out, H, I);
        }
    };
    switch (down_exps.fmt) {
        case WeightFormat::SQ5A_G32: launch_dn(std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); break;
        case WeightFormat::SQ4A_G32: launch_dn(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); break;
        case WeightFormat::SQ6_G16:  launch_dn(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  break;
        default:                     launch_dn(std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});  break;
    }
    hipLaunchKernelGGL(
        moe_prefill_reduce_add_kernel, dim3(((H >> 2) + 255) / 256, M), dim3(256), 0, stream,
        ws.partial_out, shexp_gate, out_f32, M, H, top_k);
}

} // namespace strix
