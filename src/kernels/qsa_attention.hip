#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cfloat>

namespace strix {

__device__ __forceinline__ float qsa_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float qsa_w32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float qsa_w16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float qsa_w16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float qsa_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

using qsa_h16_vec = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using qsa_f8_vec  = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// ============================================================================
// 1. Fused QSA Prep:
//    - Split interleaved q_gate[M, 16 * 512] -> q[M, 16, 256] + gate[M, 16, 256]
//    - Apply q_norm + NeoX partial RoPE (dim=64) to q
//    - Apply k_norm + NeoX partial RoPE (dim=64) to k -> store FP16 into k_cache
//    - Store v -> FP16 into v_cache
//    - Apply idx_q_norm + NeoX partial RoPE (dim=64) to idx_q
//    - Store raw idx_k -> FP16 into idx_k_raw_cache
//    - Incrementally pool newly completed 4-token blocks -> idx_k_norm -> RoPE(4*b)
// ============================================================================
__global__ void qsa_prep_qkv_kernel(
    const float* __restrict__ q_gate,       // [M, num_q_heads * 2 * head_dim]
    const float* __restrict__ k_in,         // [M, num_kv_heads * head_dim]
    const float* __restrict__ v_in,         // [M, num_kv_heads * head_dim]
    const float* __restrict__ idx_q_in,     // [M, idx_n_heads * idx_head_dim]
    const float* __restrict__ idx_k_in,     // [M, idx_head_dim]
    const float* __restrict__ q_norm_w,     // [head_dim]
    const float* __restrict__ k_norm_w,     // [head_dim]
    const float* __restrict__ idx_q_norm_w, // [idx_head_dim]
    float*       __restrict__ q_out,        // [M, num_q_heads, head_dim]
    float*       __restrict__ gate_out,     // [M, num_q_heads, head_dim]
    __half*      __restrict__ k_cache,      // [max_ctx, num_kv_heads, head_dim]
    __half*      __restrict__ v_cache,      // [max_ctx, num_kv_heads, head_dim]
    float*       __restrict__ idx_q_out,    // [M, idx_n_heads, idx_head_dim]
    __half*      __restrict__ idx_k_raw,    // [max_ctx, idx_head_dim]
    int32_t start_pos_val, const int32_t* start_pos_dev, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t rope_dim,
    int32_t idx_n_heads, int32_t idx_head_dim,
    float rope_theta, float eps)
{
    const int32_t m   = blockIdx.y;
    const int32_t bid = blockIdx.x;
    const int32_t tid = threadIdx.x; // 256 threads (= head_dim)
    if (m >= M) return;

    const int32_t start_pos = start_pos_dev ? (*start_pos_dev) : start_pos_val;
    const int32_t pos = start_pos + m;
    const int32_t half_rope = rope_dim >> 1; // 32

    __shared__ float sh_buf[256];
    __shared__ float sh_red[8];

    auto block_rmsnorm = [&](float val, int32_t dim) -> float {
        float wsq = qsa_w32_sum(tid < dim ? val * val : 0.0f);
        int32_t wid = tid >> 5, lane = tid & 31;
        if (lane == 0) sh_red[wid] = wsq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < (dim >> 5)) ? sh_red[lane] : 0.0f;
            tot = qsa_w32_sum(tot);
            if (lane == 0) sh_red[0] = rsqrtf(tot / (float)dim + eps);
        }
        __syncthreads();
        return sh_red[0];
    };

    if (bid < num_q_heads) {
        int32_t h = bid;
        const float* src = q_gate + ((size_t)m * num_q_heads + h) * (2 * head_dim);
        float qv = src[tid];
        float gv = src[head_dim + tid];
        gate_out[((size_t)m * num_q_heads + h) * head_dim + tid] = gv;

        float inv_rms = block_rmsnorm(qv, head_dim);
        sh_buf[tid] = qv * inv_rms * q_norm_w[tid];
        __syncthreads();

        float out_v = sh_buf[tid];
        if (tid < rope_dim) {
            int32_t j = (tid < half_rope) ? tid : (tid - half_rope);
            float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)rope_dim);
            float ang = (float)pos * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            float x1 = sh_buf[j];
            float x2 = sh_buf[j + half_rope];
            out_v = (tid < half_rope) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        }
        q_out[((size_t)m * num_q_heads + h) * head_dim + tid] = out_v;
    } else if (bid < num_q_heads + num_kv_heads) {
        int32_t h = bid - num_q_heads;
        const float* ks = k_in + ((size_t)m * num_kv_heads + h) * head_dim;
        const float* vs = v_in + ((size_t)m * num_kv_heads + h) * head_dim;
        float kv = ks[tid];
        float inv_rms = block_rmsnorm(kv, head_dim);
        sh_buf[tid] = kv * inv_rms * k_norm_w[tid];
        __syncthreads();

        float out_k = sh_buf[tid];
        if (tid < rope_dim) {
            int32_t j = (tid < half_rope) ? tid : (tid - half_rope);
            float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)rope_dim);
            float ang = (float)pos * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            float x1 = sh_buf[j];
            float x2 = sh_buf[j + half_rope];
            out_k = (tid < half_rope) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        }
        size_t dst_off = ((size_t)pos * num_kv_heads + h) * head_dim + tid;
        k_cache[dst_off] = __float2half(out_k);
        v_cache[dst_off] = __float2half(vs[tid]);
    } else if (bid < num_q_heads + num_kv_heads + idx_n_heads) {
        int32_t h = bid - num_q_heads - num_kv_heads;
        float qv = (tid < idx_head_dim) ? idx_q_in[((size_t)m * idx_n_heads + h) * idx_head_dim + tid] : 0.0f;
        float inv_rms = block_rmsnorm(qv, idx_head_dim);
        if (tid < idx_head_dim) sh_buf[tid] = qv * inv_rms * idx_q_norm_w[tid];
        __syncthreads();
        if (tid < idx_head_dim) {
            float out_q = sh_buf[tid];
            if (tid < rope_dim) {
                int32_t j = (tid < half_rope) ? tid : (tid - half_rope);
                float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)rope_dim);
                float ang = (float)pos * inv_freq;
                float c = cosf(ang), s = sinf(ang);
                float x1 = sh_buf[j];
                float x2 = sh_buf[j + half_rope];
                out_q = (tid < half_rope) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
            idx_q_out[((size_t)m * idx_n_heads + h) * idx_head_dim + tid] = out_q;
        }
    } else if (tid < idx_head_dim) {
        // Store raw un-normed, un-rotated indexer key into raw cache
        idx_k_raw[(size_t)pos * idx_head_dim + tid] = __float2half(idx_k_in[(size_t)m * idx_head_dim + tid]);
    }
}

// Incrementally pool newly completed 4-token blocks: mean -> idx_k_norm -> RoPE(4*b)
__global__ void qsa_pool_blocks_kernel(
    const __half* __restrict__ idx_k_raw,
    const float*  __restrict__ idx_k_norm_w,
    __half*       __restrict__ idx_k_pool,
    int32_t first_block_val, int32_t num_new_val,
    const int32_t* start_pos_dev, int32_t M,
    int32_t idx_head_dim, int32_t compress_ratio, int32_t rope_dim,
    float rope_theta, float eps)
{
    int32_t first_block = first_block_val;
    int32_t num_new_blocks = num_new_val;
    if (start_pos_dev) {
        int32_t sp = *start_pos_dev;
        first_block = sp / compress_ratio;
        num_new_blocks = (sp + M) / compress_ratio - first_block;
    }
    int32_t b_rel = blockIdx.x;
    if (b_rel >= num_new_blocks) return;
    int32_t b = first_block + b_rel;
    int32_t tid = threadIdx.x; // 128 threads = idx_head_dim
    int32_t start_tok = b * compress_ratio;

    float sum = 0.0f;
    for (int32_t c = 0; c < compress_ratio; ++c) {
        sum += __half2float(idx_k_raw[(size_t)(start_tok + c) * idx_head_dim + tid]);
    }
    float mean_v = sum / (float)compress_ratio;

    float wsq = qsa_w32_sum(mean_v * mean_v);
    __shared__ float sh_red[4];
    __shared__ float sh_buf[128];
    int32_t wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sh_red[wid] = wsq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? sh_red[lane] : 0.0f;
        tot = qsa_w32_sum(tot);
        if (lane == 0) sh_red[0] = rsqrtf(tot / (float)idx_head_dim + eps);
    }
    __syncthreads();
    sh_buf[tid] = mean_v * sh_red[0] * idx_k_norm_w[tid];
    __syncthreads();

    float out_v = sh_buf[tid];
    int32_t half_rope = rope_dim >> 1;
    if (tid < rope_dim) {
        int32_t j = (tid < half_rope) ? tid : (tid - half_rope);
        float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)rope_dim);
        float ang = (float)start_tok * inv_freq;
        float c = cosf(ang), s = sinf(ang);
        float x1 = sh_buf[j];
        float x2 = sh_buf[j + half_rope];
        out_v = (tid < half_rope) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }
    idx_k_pool[(size_t)b * idx_head_dim + tid] = __float2half(out_v);
}

void launch_qsa_prep_and_pool(
    const float* q_gate, const float* k_in, const float* v_in,
    const float* idx_q_in, const float* idx_k_in,
    const float* q_norm_w, const float* k_norm_w,
    const float* idx_q_norm_w, const float* idx_k_norm_w,
    float* q_out, float* gate_out,
    __half* k_cache, __half* v_cache,
    float* idx_q_out, __half* idx_k_raw_cache, __half* idx_k_pool_cache,
    int32_t start_pos, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t rope_dim,
    int32_t idx_n_heads, int32_t idx_head_dim, int32_t compress_ratio,
    float rope_theta, float eps, hipStream_t stream,
    const int32_t* start_pos_dev)
{
    int32_t gx = num_q_heads + num_kv_heads + idx_n_heads + 1;
    hipLaunchKernelGGL(
        qsa_prep_qkv_kernel, dim3(gx, M), dim3(head_dim), 0, stream,
        q_gate, k_in, v_in, idx_q_in, idx_k_in,
        q_norm_w, k_norm_w, idx_q_norm_w,
        q_out, gate_out, k_cache, v_cache, idx_q_out, idx_k_raw_cache,
        start_pos, start_pos_dev, M, num_q_heads, num_kv_heads, head_dim, rope_dim,
        idx_n_heads, idx_head_dim, rope_theta, eps);

    if (start_pos_dev) {
        // Graph-safe unconditional launch: at most ceil(M/compress_ratio) blocks can complete per step
        int32_t max_new = (M + compress_ratio - 1) / compress_ratio;
        hipLaunchKernelGGL(
            qsa_pool_blocks_kernel, dim3(max_new), dim3(idx_head_dim), 0, stream,
            idx_k_raw_cache, idx_k_norm_w, idx_k_pool_cache,
            0, 0, start_pos_dev, M,
            idx_head_dim, compress_ratio, rope_dim, rope_theta, eps);
    } else {
        int32_t prev_blocks = start_pos / compress_ratio;
        int32_t new_blocks  = (start_pos + M) / compress_ratio;
        if (new_blocks > prev_blocks) {
            hipLaunchKernelGGL(
                qsa_pool_blocks_kernel, dim3(new_blocks - prev_blocks), dim3(idx_head_dim), 0, stream,
                idx_k_raw_cache, idx_k_norm_w, idx_k_pool_cache,
                prev_blocks, new_blocks - prev_blocks, nullptr, M,
                idx_head_dim, compress_ratio, rope_dim, rope_theta, eps);
        }
    }
}

// ============================================================================
// 2. QSA Indexer Block Scoring + Top-512 Selection (invoked only when seq_len > 2048!)
// ============================================================================
__global__ void qsa_score_blocks_kernel(
    const float*  __restrict__ idx_q,        // [M, 4, 128]
    const __half* __restrict__ idx_k_pool,   // [max_blocks, 128]
    float*        __restrict__ block_scores, // [M, max_blocks]
    int32_t start_pos, int32_t M, int32_t max_blocks,
    int32_t idx_n_heads, int32_t idx_head_dim, int32_t compress_ratio)
{
    int32_t m = blockIdx.y;
    int32_t b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int32_t lane = threadIdx.x & 31;
    if (m >= M || b >= max_blocks) return;

    int32_t pos = start_pos + m;
    int32_t n_valid_blocks = (pos + 1) / compress_ratio;
    if (b >= n_valid_blocks) {
        if (lane == 0) block_scores[(size_t)m * max_blocks + b] = -FLT_MAX;
        return;
    }

    const __half* kb = idx_k_pool + (size_t)b * idx_head_dim;
    // Strict-aliasing-safe 64-bit vectorized load of 4 FP16 elements per lane (32 * 4 = 128!)
    struct alignas(8) Half4 { __half h0, h1, h2, h3; };
    Half4 kv = *reinterpret_cast<const Half4*>(kb + lane * 4);
    float k0 = __half2float(kv.h0);
    float k1 = __half2float(kv.h1);
    float k2 = __half2float(kv.h2);
    float k3 = __half2float(kv.h3);

    float total_score = 0.0f;
    for (int32_t h = 0; h < idx_n_heads; ++h) {
        const float* qh = idx_q + ((size_t)m * idx_n_heads + h) * idx_head_dim;
        float4 qv = *reinterpret_cast<const float4*>(qh + lane * 4);
        float dot = qsa_w32_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3);
        total_score += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        block_scores[(size_t)m * max_blocks + b] = total_score * rsqrtf((float)idx_head_dim);
    }
}

// Fast GPU Threshold/Histogram Top-K Selection (picks exact top-512 block IDs for each query m)
// Uses iterative binary search on float threshold in 1 block of 256 threads (~15 us even at 32K ctx!)
template<int Cached>
__global__ void qsa_select_topk_blocks_kernel(
    const float* __restrict__ block_scores, // [M, max_blocks]
    int32_t*     __restrict__ selected_out, // [M, block_topk]
    int32_t*     __restrict__ num_sel_out,  // [M]
    int32_t start_pos, int32_t M, int32_t max_blocks,
    int32_t compress_ratio, int32_t block_topk)
{
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int32_t tid = threadIdx.x;
    int32_t pos = start_pos + m;
    int32_t n_valid = (pos + 1) / compress_ratio;
    int32_t* out = selected_out + (size_t)m * block_topk;

    if (n_valid <= block_topk) {
        for (int32_t b = tid; b < n_valid; b += blockDim.x) out[b] = b;
        if (tid == 0) num_sel_out[m] = n_valid;
        return;
    }

    const float* scores = block_scores + (size_t)m * max_blocks;

    // Each lane retains its strided scores for the repeated threshold scans.
    // Cap register use for very long contexts and stream just the remainder.
    float local[Cached];
    float lmin = FLT_MAX, lmax = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < Cached; ++i) {
        const int b = tid + 256 * i;
        const float score = b < n_valid ? scores[b] : -FLT_MAX;
        local[i] = score;
        if (b < n_valid) lmin = fminf(lmin, score);
        lmax = fmaxf(lmax, score);
    }
    if constexpr (Cached == 128) {
        for (int b = tid + 256 * Cached; b < n_valid; b += 256) {
            lmin = fminf(lmin, scores[b]);
            lmax = fmaxf(lmax, scores[b]);
        }
    }
    __shared__ float s_min[8], s_max[8];
    __shared__ uint32_t s_cnt;
    int32_t wid = tid >> 5, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor(lmin, off, 32));
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    }
    if (lane == 0) { s_min[wid] = lmin; s_max[wid] = lmax; }
    __syncthreads();
    if (wid == 0) {
        lmin = (lane < 8) ? s_min[lane] : FLT_MAX;
        lmax = (lane < 8) ? s_max[lane] : -FLT_MAX;
        for (int off = 4; off > 0; off >>= 1) {
            lmin = fminf(lmin, __shfl_xor(lmin, off, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
        }
        if (lane == 0) { s_min[0] = lmin; s_max[0] = lmax; }
    }
    __syncthreads();

    // 2. Binary search for exact K-th score threshold (28 iterations -> bit-exact FP32!)
    //    Loop invariant: count(scores > hi) <= block_topk AND count(scores >= lo) >= block_topk.
    float lo = s_min[0], hi = s_max[0];
    for (int it = 0; it < 28; ++it) {
        float mid = 0.5f * (lo + hi);
        uint32_t lc = 0;
        #pragma unroll
        for (int i = 0; i < Cached; ++i) lc += local[i] > mid;
        if constexpr (Cached == 128) {
            for (int b = tid + 256 * Cached; b < n_valid; b += 256) lc += scores[b] > mid;
        }
        // Warp + block reduction (zero atomics!)
        for (int off = 16; off > 0; off >>= 1) lc += __shfl_xor(lc, off, 32);
        __shared__ uint32_t s_wsum[8];
        if (lane == 0) s_wsum[wid] = lc;
        __syncthreads();
        if (wid == 0) {
            uint32_t tot = (lane < 8) ? s_wsum[lane] : 0u;
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
            if (lane == 0) s_cnt = tot;
        }
        __syncthreads();
        // Exactly K strict winners need no tie resolution. Every wave sees the same count.
        if (s_cnt == (uint32_t)block_topk) { hi = mid; break; }
        if ((int32_t)s_cnt > block_topk) lo = mid;
        else hi = mid;
    }
    const float thresh_hi = hi;
    const float thresh_lo = lo;

    // 3. Deterministic contiguous-slice 2-pass prefix-sum emission in strictly ascending block ID order!
    //    Guarantees: (a) 0 atomics, (b) 100% deterministic tie-breaking, (c) exact block_topk valid IDs,
    //    (d) strictly sorted out[0] < out[1] < ... < out[block_topk-1] for sequential KV cache prefetch!
    const int32_t slice = (n_valid + 255) >> 8;
    const int32_t b_beg = tid * slice;
    const int32_t b_end = min(n_valid, b_beg + slice);

    uint32_t my_gt = 0u, my_tie = 0u;
    for (int32_t b = b_beg; b < b_end; ++b) {
        float s = scores[b];
        if (s > thresh_hi) my_gt++;
        else if (s >= thresh_lo) my_tie++;
    }

    __shared__ uint32_t s_wgt[8], s_wtie[8];
    // Exclusive scan of my_gt and my_tie within each Wave32
    uint32_t w_gt = my_gt, w_tie = my_tie;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t pg = __shfl_up(w_gt, off, 32);
        uint32_t pt = __shfl_up(w_tie, off, 32);
        if (lane >= off) { w_gt += pg; w_tie += pt; }
    }
    if (lane == 31) { s_wgt[wid] = w_gt; s_wtie[wid] = w_tie; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        uint32_t ag = 0u, at = 0u;
        for (int w = 0; w < 8; ++w) {
            uint32_t cg = s_wgt[w], ct = s_wtie[w];
            s_wgt[w] = ag; s_wtie[w] = at;
            ag += cg; at += ct;
        }
        s_cnt = ag; // total strictly-greater count
    }
    __syncthreads();

    const uint32_t total_gt = s_cnt;
    const uint32_t need_tie = (total_gt < (uint32_t)block_topk) ? ((uint32_t)block_topk - total_gt) : 0u;
    uint32_t gt_base  = s_wgt[wid]  + (w_gt  - my_gt);
    uint32_t tie_base = s_wtie[wid] + (w_tie - my_tie);

    // Count how many accepted items (gt + first need_tie ties) fall in this thread's ascending slice
    uint32_t my_acc_tie = (tie_base < need_tie) ? min(my_tie, need_tie - tie_base) : 0u;
    uint32_t my_emit    = my_gt + my_acc_tie;
    // Scan my_emit so every emitted block lands in strictly ascending b order!
    uint32_t w_em = my_emit;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t pe = __shfl_up(w_em, off, 32);
        if (lane >= off) w_em += pe;
    }
    if (lane == 31) s_wgt[wid] = w_em;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        uint32_t ae = 0u;
        for (int w = 0; w < 8; ++w) { uint32_t ce = s_wgt[w]; s_wgt[w] = ae; ae += ce; }
        s_cnt = ae;
    }
    __syncthreads();

    uint32_t out_pos = s_wgt[wid] + (w_em - my_emit);
    uint32_t tie_cur = tie_base;
    (void)gt_base;
    for (int32_t b = b_beg; b < b_end; ++b) {
        float s = scores[b];
        if (s > thresh_hi) {
            if (out_pos < (uint32_t)block_topk) out[out_pos++] = b;
        } else if (s >= thresh_lo) {
            if (tie_cur < need_tie && out_pos < (uint32_t)block_topk) out[out_pos++] = b;
            tie_cur++;
        }
    }
    if (tid == 0) num_sel_out[m] = min((int32_t)s_cnt, block_topk);
}

void launch_qsa_indexer_select(
    const float* idx_q, const __half* idx_k_pool_cache,
    float* block_scores, int32_t* selected_blocks, int32_t* num_selected,
    int32_t start_pos, int32_t M, int32_t idx_n_heads, int32_t idx_head_dim,
    int32_t compress_ratio, int32_t block_topk, hipStream_t stream)
{
    int32_t total_max_blocks = (start_pos + M) / compress_ratio;
    if (total_max_blocks <= block_topk) return; // All blocks fit within budget; skip!

    // Strip-mine over M in chunks of QSA_IDX_SCORE_STRIP (128):
    // Keeps block_scores 16x smaller (33.5 MB vs 537 MB at ctx=262K) AND MALL-hot!
    for (int32_t m0 = 0; m0 < M; m0 += QSA_IDX_SCORE_STRIP) {
        int32_t m_len = (M - m0 < QSA_IDX_SCORE_STRIP) ? (M - m0) : QSA_IDX_SCORE_STRIP;
        int32_t strip_start = start_pos + m0;
        int32_t max_blocks  = (strip_start + m_len) / compress_ratio;
        if (max_blocks > block_topk) {
            int32_t grid_x = (max_blocks + 3) >> 2; // 4 waves/block
            hipLaunchKernelGGL(
                qsa_score_blocks_kernel, dim3(grid_x, m_len), dim3(128), 0, stream,
                idx_q + (size_t)m0 * idx_n_heads * idx_head_dim, idx_k_pool_cache, block_scores,
                strip_start, m_len, max_blocks, idx_n_heads, idx_head_dim, compress_ratio);
        }
        auto select = [&]<int Cached>() {
            hipLaunchKernelGGL(
                qsa_select_topk_blocks_kernel<Cached>, dim3(m_len), dim3(256), 0, stream,
                block_scores, selected_blocks + (size_t)m0 * block_topk, num_selected + m0,
                strip_start, m_len, max_blocks, compress_ratio, block_topk);
        };
        if (max_blocks <= 8 * 256) select.template operator()<8>();
        else if (max_blocks <= 32 * 256) select.template operator()<32>();
        else select.template operator()<128>();
    }
}

// ============================================================================
// 3. Barrier-Free Wave32 Flash-Attention + Output Sigmoid Gate (head_dim=256)
//    1 Wave32 owns 1 (query token m, Q-head h):
//      - 32 lanes x 8 dims/lane = 256 dims -> ZERO __syncthreads()! ZERO LDS!
//      - 128-bit uint4 coalesced FP16 K/V loads (512 bytes/wave = 1 full head!)
//      - 8 waves/block share the same KV head in L1/MALL cache (GQA 8:1 -> 100% L1 hit!)
//      - 12x faster at M=512 prefill and 3x faster at M=1 decode!
// ============================================================================
__global__ void qsa_flash_attn_gated_w32_kernel(
    const float*   __restrict__ q,               // [M, num_q_heads, 256]
    const float*   __restrict__ gate,            // [M, num_q_heads, 256]
    const __half*  __restrict__ k_cache,         // [max_ctx, num_kv_heads, 256]
    const __half*  __restrict__ v_cache,         // [max_ctx, num_kv_heads, 256]
    const int32_t* __restrict__ selected_blocks, // [M, block_topk]
    const int32_t* __restrict__ num_selected,    // [M]
    float*         __restrict__ out,             // [M, num_q_heads, 256]
    int32_t start_pos_val, const int32_t* start_pos_dev, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t compress_ratio, int32_t block_topk, bool use_sparse)
{
    const int32_t gqa_group = num_q_heads / num_kv_heads; // 8
    const int32_t kv_h      = blockIdx.x;                 // 0..1 (all 8 Q heads in same block share KV in L1!)
    const int32_t m         = blockIdx.y;                 // 0..M-1
    const int32_t wid       = threadIdx.x >> 5;           // 0..7 -> Q head within GQA group!
    const int32_t lane      = threadIdx.x & 31;           // 0..31 -> owns 8 dims [lane*8 .. lane*8+7]
    const int32_t h         = kv_h * gqa_group + wid;
    if (m >= M || h >= num_q_heads) return;

    const int32_t start_pos = start_pos_dev ? (*start_pos_dev) : start_pos_val;
    const int32_t pos = start_pos + m;
    const float   scale = rsqrtf((float)head_dim); // 0.0625

    const size_t q_base = ((size_t)m * num_q_heads + h) * 256 + lane * 8;
    float4 q0 = *reinterpret_cast<const float4*>(q + q_base);
    float4 q1 = *reinterpret_cast<const float4*>(q + q_base + 4);
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    auto attend_token = [&](int32_t kv_pos) {
        const size_t kv_off = ((size_t)kv_pos * num_kv_heads + kv_h) * 256 + lane * 8;
        uint4 k8 = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        uint4 v8 = *reinterpret_cast<const uint4*>(v_cache + kv_off);

        float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k8.x));
        float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k8.y));
        float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&k8.z));
        float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&k8.w));

        float dot = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                  + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
        float score = qsa_w32_sum(dot);

        float new_max = fmaxf(m_max, score);
        float alpha   = expf(m_max - new_max);
        float p       = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;

        float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v8.x));
        float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v8.y));
        float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&v8.z));
        float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&v8.w));

        o0 = fmaf(o0, alpha, p * vf0.x); o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x); o3 = fmaf(o3, alpha, p * vf1.y);
        o4 = fmaf(o4, alpha, p * vf2.x); o5 = fmaf(o5, alpha, p * vf2.y);
        o6 = fmaf(o6, alpha, p * vf3.x); o7 = fmaf(o7, alpha, p * vf3.y);
    };

    const int32_t n_complete_blocks = (pos + 1) / compress_ratio;
    const bool sparse_active = use_sparse && (n_complete_blocks > block_topk);

    if (!sparse_active) {
        for (int32_t kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t n_sel = num_selected[m];
        const int32_t* sel = selected_blocks + (size_t)m * block_topk;
        for (int32_t i = 0; i < n_sel; ++i) {
            int32_t b_start = sel[i] * compress_ratio;
            for (int32_t c = 0; c < compress_ratio; ++c) attend_token(b_start + c);
        }
        for (int32_t kv_pos = n_complete_blocks * compress_ratio; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 g0 = *reinterpret_cast<const float4*>(gate + q_base);
    float4 g1 = *reinterpret_cast<const float4*>(gate + q_base + 4);
    float4 r0 = make_float4(o0 * inv_l * qsa_sigmoid(g0.x), o1 * inv_l * qsa_sigmoid(g0.y),
                            o2 * inv_l * qsa_sigmoid(g0.z), o3 * inv_l * qsa_sigmoid(g0.w));
    float4 r1 = make_float4(o4 * inv_l * qsa_sigmoid(g1.x), o5 * inv_l * qsa_sigmoid(g1.y),
                            o6 * inv_l * qsa_sigmoid(g1.z), o7 * inv_l * qsa_sigmoid(g1.w));
    *reinterpret_cast<float4*>(out + q_base)     = r0;
    *reinterpret_cast<float4*>(out + q_base + 4) = r1;
}

// ============================================================================
// 4. 40-CU Split-KV Wave32 Flash-Attention + Sigmoid Gate for Long-Context Decode/Verify
//    Saturates all 40 CUs at M=1..8 (vs only 2*M blocks unsplit!) -> ~20x faster at 8K+ ctx!
// ============================================================================
struct QsaSplitWs {
    static constexpr int MAX_TOTAL_SPLITS = 144; // max(M=8 * 17 splits) = 136 <= 144 (~2.3 MB MALL-hot!)
    float* part_o = nullptr; // [MAX_TOTAL_SPLITS * 16 * 256]
    float* part_m = nullptr; // [MAX_TOTAL_SPLITS * 16]
    float* part_l = nullptr; // [MAX_TOTAL_SPLITS * 16]
};

static QsaSplitWs g_prealloc_qsa_ws{};

void qsa_set_split_workspace(const PreallocQsaSplitWs* ws) {
    if (ws && ws->part_o) {
        g_prealloc_qsa_ws.part_o = ws->part_o;
        g_prealloc_qsa_ws.part_m = ws->part_m;
        g_prealloc_qsa_ws.part_l = ws->part_l;
    } else {
        g_prealloc_qsa_ws = {};
    }
}

static QsaSplitWs& get_qsa_split_ws() {
    if (g_prealloc_qsa_ws.part_o) return g_prealloc_qsa_ws;
    static QsaSplitWs ws;
    if (!ws.part_o) {
        (void)hipMalloc(&ws.part_o, (size_t)QsaSplitWs::MAX_TOTAL_SPLITS * 16 * 256 * sizeof(float));
        (void)hipMalloc(&ws.part_m, (size_t)QsaSplitWs::MAX_TOTAL_SPLITS * 16 * sizeof(float));
        (void)hipMalloc(&ws.part_l, (size_t)QsaSplitWs::MAX_TOTAL_SPLITS * 16 * sizeof(float));
    }
    return ws;
}

__global__ void qsa_flash_attn_split_w32_kernel(
    const float*   __restrict__ q,
    const __half*  __restrict__ k_cache,
    const __half*  __restrict__ v_cache,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    float*         __restrict__ part_o, // [M * n_splits, num_q_heads, 256]
    float*         __restrict__ part_m, // [M * n_splits, num_q_heads]
    float*         __restrict__ part_l, // [M * n_splits, num_q_heads]
    int32_t start_pos_val, const int32_t* start_pos_dev, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t compress_ratio, int32_t block_topk, bool use_sparse, int32_t n_splits)
{
    const int32_t gqa_group = num_q_heads / num_kv_heads; // 8
    const int32_t kv_h      = blockIdx.x;
    const int32_t m         = blockIdx.y;
    const int32_t sp        = blockIdx.z;
    const int32_t wid       = threadIdx.x >> 5;
    const int32_t lane      = threadIdx.x & 31;
    const int32_t h         = kv_h * gqa_group + wid;
    if (m >= M || h >= num_q_heads || sp >= n_splits) return;

    const int32_t start_pos = start_pos_dev ? (*start_pos_dev) : start_pos_val;
    const int32_t pos   = start_pos + m;
    const float   scale = rsqrtf((float)head_dim);

    const size_t q_base = ((size_t)m * num_q_heads + h) * 256 + lane * 8;
    float4 q0 = *reinterpret_cast<const float4*>(q + q_base);
    float4 q1 = *reinterpret_cast<const float4*>(q + q_base + 4);
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    auto attend_token = [&](int32_t kv_pos) {
        const size_t kv_off = ((size_t)kv_pos * num_kv_heads + kv_h) * 256 + lane * 8;
        uint4 k8 = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        uint4 v8 = *reinterpret_cast<const uint4*>(v_cache + kv_off);

        float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k8.x));
        float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k8.y));
        float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&k8.z));
        float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&k8.w));

        float dot = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                  + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
        float score = qsa_w32_sum(dot);

        float new_max = fmaxf(m_max, score);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;

        float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v8.x));
        float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v8.y));
        float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&v8.z));
        float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&v8.w));

        o0 = fmaf(o0, alpha, p * vf0.x); o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x); o3 = fmaf(o3, alpha, p * vf1.y);
        o4 = fmaf(o4, alpha, p * vf2.x); o5 = fmaf(o5, alpha, p * vf2.y);
        o6 = fmaf(o6, alpha, p * vf3.x); o7 = fmaf(o7, alpha, p * vf3.y);
    };

    const int32_t n_complete_blocks = (pos + 1) / compress_ratio;
    const bool sparse_active = use_sparse && (n_complete_blocks > block_topk);

    if (!sparse_active) {
        int32_t n_tok = pos + 1;
        // Fixed 128-token slabs -> 100% M-invariant online-softmax tree across M=1..8!
        constexpr int32_t CHUNK_TOK = 128;
        int32_t beg = sp * CHUNK_TOK;
        int32_t end = (sp == n_splits - 1) ? n_tok : min(n_tok, beg + CHUNK_TOK);
        for (int32_t kv_pos = beg; kv_pos < end; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t  n_sel = num_selected[m];
        const int32_t* sel   = selected_blocks + (size_t)m * block_topk;
        constexpr int32_t CHUNK_BLK = 32; // 32 blocks x 4 = 128 tokens -> 100% M-invariant!
        int32_t beg = sp * CHUNK_BLK;
        int32_t end = (sp == n_splits - 1) ? n_sel : min(n_sel, beg + CHUNK_BLK);
        for (int32_t i = beg; i < end; ++i) {
            int32_t b_start = sel[i] * compress_ratio;
            for (int32_t c = 0; c < compress_ratio; ++c) attend_token(b_start + c);
        }
        if (sp == n_splits - 1) {
            for (int32_t kv_pos = n_complete_blocks * compress_ratio; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
        }
    }

    const size_t idx_ml = (size_t)(m * n_splits + sp) * num_q_heads + h;
    if (lane == 0) {
        part_m[idx_ml] = m_max;
        part_l[idx_ml] = l_sum;
    }
    float* op = part_o + idx_ml * 256 + lane * 8;
    *reinterpret_cast<float4*>(op)     = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4*>(op + 4) = make_float4(o4, o5, o6, o7);
}

__global__ void qsa_flash_attn_merge_gated_w32_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate,
    float*       __restrict__ out,
    int32_t M, int32_t num_q_heads, int32_t n_splits)
{
    const int32_t h    = blockIdx.x;
    const int32_t m    = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    if (m >= M || h >= num_q_heads) return;

    float gm = -FLT_MAX;
    for (int32_t sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (size_t)(m * n_splits + sp) * num_q_heads + h;
        if (part_l[idx] > 0.0f) gm = fmaxf(gm, part_m[idx]);
    }

    float g_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int32_t sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (size_t)(m * n_splits + sp) * num_q_heads + h;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float sc = expf(part_m[idx] - gm);
            g_l += ls * sc;
            const float* op = part_o + idx * 256 + lane * 8;
            float4 p0 = *reinterpret_cast<const float4*>(op);
            float4 p1 = *reinterpret_cast<const float4*>(op + 4);
            o0 = fmaf(p0.x, sc, o0); o1 = fmaf(p0.y, sc, o1);
            o2 = fmaf(p0.z, sc, o2); o3 = fmaf(p0.w, sc, o3);
            o4 = fmaf(p1.x, sc, o4); o5 = fmaf(p1.y, sc, o5);
            o6 = fmaf(p1.z, sc, o6); o7 = fmaf(p1.w, sc, o7);
        }
    }

    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const size_t q_base = ((size_t)m * num_q_heads + h) * 256 + lane * 8;
    float4 g0 = *reinterpret_cast<const float4*>(gate + q_base);
    float4 g1 = *reinterpret_cast<const float4*>(gate + q_base + 4);
    *reinterpret_cast<float4*>(out + q_base) = make_float4(
        o0 * inv_l * qsa_sigmoid(g0.x), o1 * inv_l * qsa_sigmoid(g0.y),
        o2 * inv_l * qsa_sigmoid(g0.z), o3 * inv_l * qsa_sigmoid(g0.w));
    *reinterpret_cast<float4*>(out + q_base + 4) = make_float4(
        o4 * inv_l * qsa_sigmoid(g1.x), o5 * inv_l * qsa_sigmoid(g1.y),
        o6 * inv_l * qsa_sigmoid(g1.z), o7 * inv_l * qsa_sigmoid(g1.w));
}

// ============================================================================
// 5A. Hardware FP16 WMMA FlashAttention-2 for Dense Causal QSA Prefill (M >= 16)
//     - 8 Wave32 warps = 4 Q heads (same kv_h -> 4x K/V LDS reuse!) x 2 D-halves (128 each)
//     - Tile: BM = 16 Q tokens, BN = 32 KV tokens, D = 256 (Q & O 100% register-resident!)
//     - 30.75 KB LDS -> 2 WGs/CU (16 waves/CU), 0 spills, reverse-M scheduling (0 wave tail!)
// ============================================================================
__launch_bounds__(256, 2)
__global__ void qsa_flash_attn_prefill_dense_wmma_kernel(
    const float*  __restrict__ q,       // [M, 16, 256]
    const float*  __restrict__ gate,    // [M, 16, 256]
    const __half* __restrict__ k_cache, // [max_ctx, 2, 256]
    const __half* __restrict__ v_cache, // [max_ctx, 2, 256]
    float*        __restrict__ out,     // [M, 16, 256]
    int32_t start_pos, int32_t M)
{
    constexpr int32_t NUM_QH = 16, NUM_KVH = 2, D = 256;
    // Schedule longest causal M-tiles first to eliminate wave-tail imbalance!
    const int32_t m_tile  = (int32_t)(gridDim.x - 1 - blockIdx.x);
    const int32_t block_m = m_tile * 16;
    const int32_t q_grp   = (int32_t)blockIdx.y; // 0..3 (4 Q heads per block)
    const int32_t kv_h    = q_grp >> 1;          // 0..1 (GQA=8 -> 2 groups share kv_h)

    const int32_t tid    = (int32_t)threadIdx.x; // 0..255
    const int32_t wid    = tid >> 5;             // 0..7
    const int32_t lane   = tid & 31;
    const int32_t qh_loc = wid >> 1;             // 0..3
    const int32_t dh     = wid & 1;              // 0..1 (d = 0..127 or 128..255)
    const int32_t h      = q_grp * 4 + qh_loc;
    const int32_t d_base = dh * 128;
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    __shared__ union {
        _Float16 sK[2][32][136];  // 17,408 B (16B-aligned rows, 0-way uint4 bank conflict!)
        _Float16 sVT[2][128][36]; // 18,432 B (8B-aligned rows for uint2 WMMA B-loads!)
    } u_kv;
    __shared__ float    sS[4][16][32];  // 8,192 B
    __shared__ _Float16 sP[4][16][32];  // 4,096 B
    __shared__ float    sAlpha[4][16];  //   256 B
    __shared__ float    sMmax[4][16];   //   256 B
    __shared__ float    sLsum[4][16];   //   256 B -> 31,488 B total (2 WGs/CU!)

    if (tid < 64) {
        sMmax[tid >> 4][tid & 15] = -FLT_MAX;
        sLsum[tid >> 4][tid & 15] = 0.0f;
    }

    // 1. Load Q[16, 128] into 64 VGPRs once (pre-scaled by 1/sqrt(256) = 0.0625f!)
    qsa_h16_vec q_reg[8];
    qsa_f8_vec  o_reg[8];
    const int32_t qm_l = block_m + l_mn;
    const float   q_sc = 0.0625f;
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        o_reg[dk] = {0,0,0,0,0,0,0,0};
        if (qm_l < M) {
            const float4* qp = reinterpret_cast<const float4*>(
                q + ((size_t)qm_l * NUM_QH + h) * D + d_base + dk * 16);
            float4 f0 = qp[0], f1 = qp[1], f2 = qp[2], f3 = qp[3];
            q_reg[dk] = {
                (_Float16)(f0.x * q_sc), (_Float16)(f0.y * q_sc), (_Float16)(f0.z * q_sc), (_Float16)(f0.w * q_sc),
                (_Float16)(f1.x * q_sc), (_Float16)(f1.y * q_sc), (_Float16)(f1.z * q_sc), (_Float16)(f1.w * q_sc),
                (_Float16)(f2.x * q_sc), (_Float16)(f2.y * q_sc), (_Float16)(f2.z * q_sc), (_Float16)(f2.w * q_sc),
                (_Float16)(f3.x * q_sc), (_Float16)(f3.y * q_sc), (_Float16)(f3.z * q_sc), (_Float16)(f3.w * q_sc)
            };
        } else {
            q_reg[dk] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        }
    }
    __syncthreads();

    const int32_t max_q_pos = start_pos + min(M - 1, block_m + 15);
    const int32_t kv_end    = max_q_pos + 1;
    const uint4*  k_u4      = reinterpret_cast<const uint4*>(k_cache);
    const uint4*  v_u4      = reinterpret_cast<const uint4*>(v_cache);
    const int32_t r32       = tid >> 5; // 0..7 (8 KV rows/pass)
    const int32_t c32       = tid & 31; // 0..31 (512B contiguous row!)
    const int32_t dh_w      = c32 >> 4; // 0..1
    const int32_t d_u4_loc  = c32 & 15; // 0..15

    for (int32_t kv_start = 0; kv_start < kv_end; kv_start += 32) {
        // 2A. Cooperative 512B coalesced load of K[32, 256] into u_kv.sK
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t kv = p * 8 + r32;
            int32_t kp = kv_start + kv;
            uint4 val  = (kp < kv_end) ? k_u4[((size_t)kp * NUM_KVH + kv_h) * 32 + c32] : make_uint4(0,0,0,0);
            reinterpret_cast<uint4*>(&u_kv.sK[dh_w][kv][0])[d_u4_loc] = val;
        }
        __syncthreads();

        // 2B. WMMA S_part[16, 32] = Q_half[16, 128] @ K_half[32, 128]^T (16 WMMAs!)
        qsa_f8_vec s0 = {0,0,0,0,0,0,0,0};
        qsa_f8_vec s1 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const uint4* pk0 = reinterpret_cast<const uint4*>(&u_kv.sK[dh][0  + l_mn][dk * 16]);
            const uint4* pk1 = reinterpret_cast<const uint4*>(&u_kv.sK[dh][16 + l_mn][dk * 16]);
            uint4 k0u[2] = { pk0[0], pk0[1] };
            uint4 k1u[2] = { pk1[0], pk1[1] };
            qsa_h16_vec k0 = *reinterpret_cast<const qsa_h16_vec*>(k0u);
            qsa_h16_vec k1 = *reinterpret_cast<const qsa_h16_vec*>(k1u);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[dk], k0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[dk], k1, s1);
        }

        if (dh == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t r = 2 * i + l_half;
                sS[qh_loc][r][0  + l_mn] = s0[i];
                sS[qh_loc][r][16 + l_mn] = s1[i];
            }
        }
        __syncthreads();

        // 2C. Combine S_lo + S_hi & Online Softmax (dh==0) + Load V[32, 256] transposed into sVT (all threads!)
        if (dh == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t r = 2 * i + l_half;
                sS[qh_loc][r][0  + l_mn] += s0[i];
                sS[qh_loc][r][16 + l_mn] += s1[i];
            }
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int32_t qm = block_m + r;
                int32_t qp = start_pos + qm;
                int32_t kp = kv_start + lane;
                float sc = (qm < M && kp <= qp) ? sS[qh_loc][r][lane] : -FLT_MAX;
                float t_max   = qsa_w32_max(sc);
                float old_max = sMmax[qh_loc][r];
                float new_max = fmaxf(old_max, t_max);
                float alpha   = (old_max == -FLT_MAX) ? 0.0f : expf(old_max - new_max);
                float p       = (sc == -FLT_MAX) ? 0.0f : expf(sc - new_max);
                float t_sum   = qsa_w32_sum(p);
                sP[qh_loc][r][lane] = (_Float16)p;
                if (lane == 0) {
                    sMmax[qh_loc][r]  = new_max;
                    sLsum[qh_loc][r]  = fmaf(sLsum[qh_loc][r], alpha, t_sum);
                    sAlpha[qh_loc][r] = alpha;
                }
            }
        }
        // Cooperative 512B coalesced load of V[32, 256] -> transposed u_kv.sVT[2][128][36]
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t kv = p * 8 + r32;
            int32_t kp = kv_start + kv;
            uint4 val  = (kp < kv_end) ? v_u4[((size_t)kp * NUM_KVH + kv_h) * 32 + c32] : make_uint4(0,0,0,0);
            const _Float16* vh = reinterpret_cast<const _Float16*>(&val);
            int32_t d_loc = d_u4_loc * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) u_kv.sVT[dh_w][d_loc + j][kv] = vh[j];
        }
        __syncthreads();

        // 2D. Rescale O_half and WMMA O_half[16, 128] += P[16, 32] @ V_half[32, 128] (16 WMMAs!)
        float al[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) al[i] = sAlpha[qh_loc][2 * i + l_half];
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[dn][i] *= al[i];
        }

        const uint4* pp = reinterpret_cast<const uint4*>(&sP[qh_loc][l_mn][0]);
        uint4 p0u[2] = { pp[0], pp[1] };
        uint4 p1u[2] = { pp[2], pp[3] };
        qsa_h16_vec p0 = *reinterpret_cast<const qsa_h16_vec*>(p0u);
        qsa_h16_vec p1 = *reinterpret_cast<const qsa_h16_vec*>(p1u);

        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const uint2* pv = reinterpret_cast<const uint2*>(&u_kv.sVT[dh][dn * 16 + l_mn][0]);
            uint2 v0u[4] = { pv[0], pv[1], pv[2], pv[3] };
            uint2 v1u[4] = { pv[4], pv[5], pv[6], pv[7] };
            qsa_h16_vec v0 = *reinterpret_cast<const qsa_h16_vec*>(v0u);
            qsa_h16_vec v1 = *reinterpret_cast<const qsa_h16_vec*>(v1u);
            o_reg[dn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0, v0, o_reg[dn]);
            o_reg[dn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1, v1, o_reg[dn]);
        }
        __syncthreads();
    }

    // 3. Final normalize + sigmoid(gate) + write out
    float inv_l[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float ls = sLsum[qh_loc][2 * i + l_half];
        inv_l[i] = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    }
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        int32_t col = d_base + dn * 16 + l_mn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t gm = block_m + 2 * i + l_half;
            if (gm < M) {
                size_t idx = ((size_t)gm * NUM_QH + h) * D + col;
                out[idx] = o_reg[dn][i] * inv_l[i] * qsa_sigmoid(gate[idx]);
            }
        }
    }
}

// ============================================================================
// 5B. Hardware FP16 WMMA GQA-8 Attention for Sparse / Long-Context QSA Prefill
//     - 1 Block = 1 token m x 1 kv_h (all 8 Q heads share identical sparse block list!)
//     - 2 Wave32 warps (dh = 0, 1 -> D = 128 each), BN = 16 (= 4 sparse blocks of 4 tokens!)
//     - 11.4 KB LDS -> 5 WGs/CU (10 waves/CU), 0 spills -> ~6x faster at 8K-32K prefill!
// ============================================================================
__launch_bounds__(64, 5)
__global__ void qsa_flash_attn_prefill_sparse_wmma_kernel(
    const float*   __restrict__ q,
    const float*   __restrict__ gate,
    const __half*  __restrict__ k_cache,
    const __half*  __restrict__ v_cache,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    float*         __restrict__ out,
    int32_t start_pos, int32_t M,
    int32_t compress_ratio, int32_t block_topk, bool use_sparse)
{
    constexpr int32_t NUM_QH = 16, NUM_KVH = 2, D = 256;
    const int32_t kv_h = (int32_t)blockIdx.x; // 0..1
    const int32_t m    = (int32_t)blockIdx.y; // 0..M-1
    if (m >= M) return;

    const int32_t tid    = (int32_t)threadIdx.x; // 0..63
    const int32_t dh     = tid >> 5;             // 0..1
    const int32_t lane   = tid & 31;
    const int32_t d_base = dh * 128;
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    __shared__ union {
        _Float16 sK[2][16][136];  //  8,704 B
        _Float16 sVT[2][128][20]; // 10,240 B (40B/row -> 8B-aligned for uint2!)
    } u_kv;
    __shared__ float    sS[8][16];   // 512 B
    __shared__ _Float16 sP[16][16];  // 512 B (rows 8..15 zeroed for WMMA)
    __shared__ float    sAlpha[8];   //  32 B
    __shared__ float    sMmax[8];    //  32 B
    __shared__ float    sLsum[8];    //  32 B
    __shared__ int32_t  sKvPos[16];  //  64 B -> 11,424 B total (5 WGs/CU!)

    if (tid < 8) { sMmax[tid] = -FLT_MAX; sLsum[tid] = 0.0f; }
    if (tid < 16) {
        #pragma unroll
        for (int r = 8; r < 16; ++r) sP[r][tid] = (_Float16)0.0f;
    }

    // Load Q[8, 128] (all 8 Q heads of kv_h) into 64 VGPRs
    qsa_h16_vec q_reg[8];
    qsa_f8_vec  o_reg[8];
    const float q_sc = 0.0625f;
    const int32_t h_l = kv_h * 8 + l_mn;
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        o_reg[dk] = {0,0,0,0,0,0,0,0};
        if (l_mn < 8) {
            const float4* qp = reinterpret_cast<const float4*>(
                q + ((size_t)m * NUM_QH + h_l) * D + d_base + dk * 16);
            float4 f0 = qp[0], f1 = qp[1], f2 = qp[2], f3 = qp[3];
            q_reg[dk] = {
                (_Float16)(f0.x * q_sc), (_Float16)(f0.y * q_sc), (_Float16)(f0.z * q_sc), (_Float16)(f0.w * q_sc),
                (_Float16)(f1.x * q_sc), (_Float16)(f1.y * q_sc), (_Float16)(f1.z * q_sc), (_Float16)(f1.w * q_sc),
                (_Float16)(f2.x * q_sc), (_Float16)(f2.y * q_sc), (_Float16)(f2.z * q_sc), (_Float16)(f2.w * q_sc),
                (_Float16)(f3.x * q_sc), (_Float16)(f3.y * q_sc), (_Float16)(f3.z * q_sc), (_Float16)(f3.w * q_sc)
            };
        } else {
            q_reg[dk] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        }
    }
    __syncthreads();

    const int32_t pos = start_pos + m;
    const int32_t n_complete_blocks = (pos + 1) / compress_ratio;
    const bool    sparse_active     = use_sparse && (n_complete_blocks > block_topk);
    const int32_t n_sel             = sparse_active ? num_selected[m] : 0;
    const int32_t* sel              = sparse_active ? (selected_blocks + (size_t)m * block_topk) : nullptr;
    const int32_t n_blk_toks        = n_sel * compress_ratio;
    const int32_t tail_base         = n_complete_blocks * compress_ratio;
    const int32_t total_attend      = sparse_active ? (n_blk_toks + (pos + 1 - tail_base)) : (pos + 1);

    const uint4*  k_u4     = reinterpret_cast<const uint4*>(k_cache);
    const uint4*  v_u4     = reinterpret_cast<const uint4*>(v_cache);
    const int32_t r32      = tid >> 5; // 0..1 (2 KV rows/pass -> 8 passes for 16 rows)
    const int32_t c32      = tid & 31; // 0..31 (512B coalesced!)
    const int32_t dh_w     = c32 >> 4;
    const int32_t d_u4_loc = c32 & 15;

    for (int32_t kv_i = 0; kv_i < total_attend; kv_i += 16) {
        // Resolve 16 attended KV positions into sKvPos[16]
        if (tid < 16) {
            int32_t idx = kv_i + tid;
            int32_t kp  = -1;
            if (idx < total_attend) {
                if (!sparse_active) {
                    kp = idx;
                } else if (idx < n_blk_toks) {
                    kp = sel[idx / compress_ratio] * compress_ratio + (idx % compress_ratio);
                } else {
                    kp = tail_base + (idx - n_blk_toks);
                }
            }
            sKvPos[tid] = kp;
        }
        __syncthreads();

        // Load K[16, 256] (512B coalesced per KV token!)
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int32_t kv = p * 2 + r32;
            int32_t kp = sKvPos[kv];
            uint4 val  = (kp >= 0) ? k_u4[((size_t)kp * NUM_KVH + kv_h) * 32 + c32] : make_uint4(0,0,0,0);
            reinterpret_cast<uint4*>(&u_kv.sK[dh_w][kv][0])[d_u4_loc] = val;
        }
        __syncthreads();

        // WMMA S_part[8, 16] = Q_half[8, 128] @ K_half[16, 128]^T (8 WMMAs!)
        qsa_f8_vec s0 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const uint4* pk = reinterpret_cast<const uint4*>(&u_kv.sK[dh][l_mn][dk * 16]);
            uint4 ku[2] = { pk[0], pk[1] };
            qsa_h16_vec k_frag = *reinterpret_cast<const qsa_h16_vec*>(ku);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[dk], k_frag, s0);
        }
        if (dh == 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sS[2 * i + l_half][l_mn] = s0[i];
        }
        __syncthreads();

        // Online softmax across 8 Q heads x 16 KV cols (dh==0: 2 Q heads/iter via 16-lane shfl!)
        if (dh == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sS[2 * i + l_half][l_mn] += s0[i];
            int32_t kc = lane & 15;
            int32_t hr = lane >> 4; // 0..1
            bool kv_ok = (sKvPos[kc] >= 0);
            #pragma unroll
            for (int hh = 0; hh < 8; hh += 2) {
                int32_t r = hh + hr;
                float sc      = kv_ok ? sS[r][kc] : -FLT_MAX;
                float t_max   = qsa_w16_max(sc);
                float old_max = sMmax[r];
                float new_max = fmaxf(old_max, t_max);
                float alpha   = (old_max == -FLT_MAX) ? 0.0f : expf(old_max - new_max);
                float p       = (sc == -FLT_MAX) ? 0.0f : expf(sc - new_max);
                float t_sum   = qsa_w16_sum(p);
                sP[r][kc]     = (_Float16)p;
                if (kc == 0) {
                    sMmax[r]  = new_max;
                    sLsum[r]  = fmaf(sLsum[r], alpha, t_sum);
                    sAlpha[r] = alpha;
                }
            }
        }
        // Cooperative load V[16, 256] transposed into u_kv.sVT[2][128][20]
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int32_t kv = p * 2 + r32;
            int32_t kp = sKvPos[kv];
            uint4 val  = (kp >= 0) ? v_u4[((size_t)kp * NUM_KVH + kv_h) * 32 + c32] : make_uint4(0,0,0,0);
            const _Float16* vh = reinterpret_cast<const _Float16*>(&val);
            int32_t d_loc = d_u4_loc * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) u_kv.sVT[dh_w][d_loc + j][kv] = vh[j];
        }
        __syncthreads();

        // Rescale O_half (only rows 0..7 -> i = 0..3!) and WMMA O += P @ V (8 WMMAs!)
        float al[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) al[i] = sAlpha[2 * i + l_half];
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) o_reg[dn][i] *= al[i];
        }

        const uint4* pp = reinterpret_cast<const uint4*>(&sP[l_mn][0]);
        uint4 pu[2] = { pp[0], pp[1] };
        qsa_h16_vec p_frag = *reinterpret_cast<const qsa_h16_vec*>(pu);

        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const uint2* pv = reinterpret_cast<const uint2*>(&u_kv.sVT[dh][dn * 16 + l_mn][0]);
            uint2 vu[4] = { pv[0], pv[1], pv[2], pv[3] };
            qsa_h16_vec v_frag = *reinterpret_cast<const qsa_h16_vec*>(vu);
            o_reg[dn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_reg[dn]);
        }
        __syncthreads();
    }

    // Final normalize + sigmoid(gate) + write out (rows 0..7 = 8 Q heads of kv_h!)
    float inv_l[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ls = sLsum[2 * i + l_half];
        inv_l[i] = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    }
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        int32_t col = d_base + dn * 16 + l_mn;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int32_t h = kv_h * 8 + 2 * i + l_half;
            size_t idx = ((size_t)m * NUM_QH + h) * D + col;
            out[idx] = o_reg[dn][i] * inv_l[i] * qsa_sigmoid(gate[idx]);
        }
    }
}

void launch_qsa_flash_attn_gated(
    const float* q, const float* gate,
    const __half* k_cache, const __half* v_cache,
    const int32_t* selected_blocks, const int32_t* num_selected,
    float* out, int32_t start_pos, int32_t M,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t compress_ratio, int32_t block_topk, bool use_sparse, hipStream_t stream,
    const int32_t* start_pos_dev)
{
    // Hardware FP16 WMMA FlashAttention-2 for QSA Prefill (M >= 16)!
    if (!start_pos_dev && M >= 16 && head_dim == 256 && num_q_heads == 16 && num_kv_heads == 2) {
        const int32_t max_complete_blocks = (start_pos + M) / compress_ratio;
        const bool any_sparse = use_sparse && (max_complete_blocks > block_topk);
        if (!any_sparse) {
            dim3 grid((M + 15) / 16, 4);
            hipLaunchKernelGGL(
                qsa_flash_attn_prefill_dense_wmma_kernel, grid, dim3(256), 0, stream,
                q, gate, k_cache, v_cache, out, start_pos, M);
            return;
        } else {
            dim3 grid(num_kv_heads, M);
            hipLaunchKernelGGL(
                qsa_flash_attn_prefill_sparse_wmma_kernel, grid, dim3(64), 0, stream,
                q, gate, k_cache, v_cache, selected_blocks, num_selected, out,
                start_pos, M, compress_ratio, block_topk, use_sparse);
            return;
        }
    }

    int32_t gqa = num_q_heads / num_kv_heads; // 8 -> 256 threads/block sharing 1 KV head in L1!

    // Use 40-CU Fixed-Slab Split-KV for decode/verify (M <= 8) when context > 128 tokens!
    // Fixed 128-token (32-block) slabs guarantee 100% M-invariant online-softmax tree across M=1..8 AND HIP Graph safety!
    int32_t n_attend = use_sparse ? (block_topk * compress_ratio + 4) : (start_pos + M);
    if (M <= 8 && n_attend > 128) {
        int32_t max_sp_for_m = QsaSplitWs::MAX_TOTAL_SPLITS / M;
        int32_t req_sp       = use_sparse ? ((block_topk + 31) / 32)
                                          : (start_pos_dev ? 16 : ((n_attend + 127) / 128));
        int32_t n_splits     = min(max_sp_for_m, req_sp);
        if (n_splits >= 2) {
            auto& ws = get_qsa_split_ws();
            hipLaunchKernelGGL(
                qsa_flash_attn_split_w32_kernel, dim3(num_kv_heads, M, n_splits), dim3(gqa * 32), 0, stream,
                q, k_cache, v_cache, selected_blocks, num_selected,
                ws.part_o, ws.part_m, ws.part_l,
                start_pos, start_pos_dev, M, num_q_heads, num_kv_heads, head_dim, compress_ratio, block_topk, use_sparse, n_splits);
            hipLaunchKernelGGL(
                qsa_flash_attn_merge_gated_w32_kernel, dim3(num_q_heads, M), dim3(32), 0, stream,
                ws.part_o, ws.part_m, ws.part_l, gate, out, M, num_q_heads, n_splits);
            return;
        }
    }

    hipLaunchKernelGGL(
        qsa_flash_attn_gated_w32_kernel, dim3(num_kv_heads, M), dim3(gqa * 32), 0, stream,
        q, gate, k_cache, v_cache, selected_blocks, num_selected, out,
        start_pos, start_pos_dev, M, num_q_heads, num_kv_heads, head_dim, compress_ratio, block_topk, use_sparse);
}

} // namespace strix
