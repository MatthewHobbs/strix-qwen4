#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cfloat>

namespace strix {

// ============================================================================
// Wave32 reduction helpers (gfx1151 native Wave32)
// ============================================================================
__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float half16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// ============================================================================
// 1. Dynamic Activation Quantizer: float[M, K] -> ActQ8_G32
//    Each Wave32 processes one 32-element group (1 thread per element!).
//    Computes scale d = max(|x|)/127, int8 qs, AND 16-elem partial sums (s_lo, s_hi).
// ============================================================================
template <bool FWHT>
__global__ void quantize_act_q8_kernel(
    const float* __restrict__ x,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t M, int32_t K)
{
    int32_t n_groups = K >> 5;
    int32_t warp_id  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int32_t lane     = threadIdx.x & 31;
    int32_t total_g  = M * n_groups;
    if (warp_id >= total_g) return;

    int32_t base = warp_id << 5;
    float v = x[base + lane];
    if constexpr (FWHT) v = fwht32_wave(v, lane);
    float amax = wave32_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    int32_t q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    qs[base + lane] = (int8_t)q;

    // 16-element half-group sums (lanes 0..15 -> sum_lo, lanes 16..31 -> sum_hi)
    float s16 = half16_sum(v);
    float s_hi = __shfl(s16, 16, 32);
    if (lane == 0) {
        d_out[warp_id]     = __float2half(d);
        sum16_out[warp_id] = __floats2half2_rn(s16, s_hi);
    }
}

void launch_quantize_act_q8(
    const float* x, ActQ8 out, int32_t M, int32_t K, hipStream_t stream, bool fwht)
{
    int32_t total_g = M * (K >> 5);
    int32_t warps_per_blk = 4; // 128 threads/block
    int32_t grid = (total_g + warps_per_blk - 1) / warps_per_blk;
    if (fwht) {
        hipLaunchKernelGGL(
            (quantize_act_q8_kernel<true>), dim3(grid), dim3(warps_per_blk * 32), 0, stream,
            x, out.qs, reinterpret_cast<__half*>(out.d), reinterpret_cast<__half2*>(out.sum16), M, K);
    } else {
        hipLaunchKernelGGL(
            (quantize_act_q8_kernel<false>), dim3(grid), dim3(warps_per_blk * 32), 0, stream,
            x, out.qs, reinterpret_cast<__half*>(out.d), reinterpret_cast<__half2*>(out.sum16), M, K);
    }
}

// ============================================================================
// 2. Grouped / Full RMSNorm (+ optional fused ActQ8 quantization & FWHT_32!)
//    Each block handles 1 (token m, group grp) slice of length group_size.
//    256 threads (8 Wave32) per block -> 8 elements/thread at group_size=2048.
// ============================================================================
template <bool WRITE_Q8, bool FWHT = false>
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ out_f32,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t M, int32_t D, int32_t group_size, float eps)
{
    int32_t n_grp = D / group_size;
    int32_t bid   = blockIdx.x; // m * n_grp + grp
    int32_t m     = bid / n_grp;
    int32_t grp   = bid % n_grp;
    if (m >= M) return;

    const float* x_row = x + (size_t)m * D + (size_t)grp * group_size;
    const float* w_row = w + (size_t)grp * group_size; // w has shape [D] (or [group_size] if n_grp==1)
    float*       o_row = out_f32 ? (out_f32 + (size_t)m * D + (size_t)grp * group_size) : nullptr;

    float sq_sum = 0.0f;
    for (int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = x_row[i];
        sq_sum += v * v;
    }
    sq_sum = wave32_sum(sq_sum);

    __shared__ float s_wave[8];
    int32_t wid = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    if (lane == 0) s_wave[wid] = sq_sum;
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? s_wave[lane] : 0.0f;
        total_sq = wave32_sum(total_sq);
        if (lane == 0) s_wave[0] = rsqrtf(total_sq / (float)group_size + eps);
    }
    __syncthreads();
    float inv_rms = s_wave[0];

    if constexpr (!WRITE_Q8) {
        for (int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
            o_row[i] = x_row[i] * inv_rms * w_row[i];
        }
    } else {
        // Each Wave32 processes 32-element quantization groups in lockstep!
        int32_t n_qgrp = group_size >> 5;
        int32_t n_warps = blockDim.x >> 5;
        int32_t base_g = (m * (D >> 5)) + (grp * n_qgrp);
        for (int32_t g = wid; g < n_qgrp; g += n_warps) {
            int32_t idx = (g << 5) + lane;
            float v = x_row[idx] * inv_rms * w_row[idx];
            if (o_row) o_row[idx] = v;
            if constexpr (FWHT) v = fwht32_wave(v, lane);

            float amax = wave32_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q = max(-127, min(127, __float2int_rn(v * inv_d)));

            int32_t g_abs = base_g + g;
            qs[(g_abs << 5) + lane] = (int8_t)q;

            float s16 = half16_sum(v);
            float s_hi = __shfl(s16, 16, 32);
            if (lane == 0) {
                d_out[g_abs]     = __float2half(d);
                sum16_out[g_abs] = __floats2half2_rn(s16, s_hi);
            }
        }
    }
}

void launch_rmsnorm(
    const float* x, const float* w, float* out,
    int32_t M, int32_t D, int32_t group_size, float eps, hipStream_t stream)
{
    int32_t n_grp = D / group_size;
    int32_t block = (group_size >= 256) ? 256 : ((group_size >= 128) ? 128 : 64);
    hipLaunchKernelGGL(
        (rmsnorm_kernel<false, false>), dim3(M * n_grp), dim3(block), 0, stream,
        x, w, out, nullptr, nullptr, nullptr, M, D, group_size, eps);
}

void launch_rmsnorm_q8(
    const float* x, const float* w, float* out_f32, ActQ8 out_q8,
    int32_t M, int32_t D, int32_t group_size, float eps, hipStream_t stream, bool fwht)
{
    int32_t n_grp = D / group_size;
    int32_t block = (group_size >= 256) ? 256 : 128;
    if (fwht) {
        hipLaunchKernelGGL(
            (rmsnorm_kernel<true, true>), dim3(M * n_grp), dim3(block), 0, stream,
            x, w, out_f32, out_q8.qs,
            reinterpret_cast<__half*>(out_q8.d), reinterpret_cast<__half2*>(out_q8.sum16),
            M, D, group_size, eps);
    } else {
        hipLaunchKernelGGL(
            (rmsnorm_kernel<true, false>), dim3(M * n_grp), dim3(block), 0, stream,
            x, w, out_f32, out_q8.qs,
            reinterpret_cast<__half*>(out_q8.d), reinterpret_cast<__half2*>(out_q8.sum16),
            M, D, group_size, eps);
    }
}

// ============================================================================
// 3. Two-Stage GPU Argmax (+ Optional 1-Pass Exact Online-Softmax Top-1 Prob!)
//    Zero 1MB logit H2D/D2H copy, zero extra DRAM traffic for confidence prob!
// ============================================================================
constexpr int32_t ARGMAX_BLOCKS = 128;

template <bool COMPUTE_PROB>
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    float*       __restrict__ part_vals, // [M * 128] (if COMPUTE_PROB, part_l follows at +M*128)
    int32_t*     __restrict__ part_ids,
    int32_t M, int32_t V)
{
    int32_t m   = blockIdx.y;
    int32_t bid = blockIdx.x;
    const float* row = logits + (size_t)m * V;

    float   best_v = -FLT_MAX;
    float   l_sum  = 0.0f;
    int32_t best_i = 0;

    int32_t tid    = bid * blockDim.x + threadIdx.x;
    int32_t stride = gridDim.x * blockDim.x;
    for (int32_t i = tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) {
            if constexpr (COMPUTE_PROB) {
                l_sum = (best_v == -FLT_MAX) ? 1.0f : fmaf(l_sum, expf(best_v - v), 1.0f);
            }
            best_v = v;
            best_i = i;
        } else if constexpr (COMPUTE_PROB) {
            l_sum += expf(v - best_v);
        }
    }

    // Wave32 reduce
    for (int offset = 16; offset > 0; offset >>= 1) {
        float   ov = __shfl_xor(best_v, offset, 32);
        int32_t oi = __shfl_xor(best_i, offset, 32);
        if constexpr (COMPUTE_PROB) {
            float ol = __shfl_xor(l_sum, offset, 32);
            float nv = fmaxf(best_v, ov);
            float s0 = (best_v == -FLT_MAX) ? 0.0f : expf(best_v - nv);
            float s1 = (ov == -FLT_MAX)     ? 0.0f : expf(ov - nv);
            l_sum = fmaf(l_sum, s0, ol * s1);
        }
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float   sv[8];
    __shared__ float   sl[8];
    __shared__ int32_t si[8];
    int32_t wid = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[wid] = best_v;
        si[wid] = best_i;
        if constexpr (COMPUTE_PROB) sl[wid] = l_sum;
    }
    __syncthreads();

    if (wid == 0) {
        best_v = (lane < 8) ? sv[lane] : -FLT_MAX;
        best_i = (lane < 8) ? si[lane] : 0;
        if constexpr (COMPUTE_PROB) l_sum = (lane < 8) ? sl[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float   ov = __shfl_xor(best_v, offset, 32);
            int32_t oi = __shfl_xor(best_i, offset, 32);
            if constexpr (COMPUTE_PROB) {
                float ol = __shfl_xor(l_sum, offset, 32);
                float nv = fmaxf(best_v, ov);
                float s0 = (best_v == -FLT_MAX) ? 0.0f : expf(best_v - nv);
                float s1 = (ov == -FLT_MAX)     ? 0.0f : expf(ov - nv);
                l_sum = fmaf(l_sum, s0, ol * s1);
            }
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            part_vals[m * ARGMAX_BLOCKS + bid] = best_v;
            part_ids [m * ARGMAX_BLOCKS + bid] = best_i;
            if constexpr (COMPUTE_PROB) {
                part_vals[(M + m) * ARGMAX_BLOCKS + bid] = l_sum;
            }
        }
    }
}

template <bool COMPUTE_PROB>
__global__ void argmax_stage2_kernel(
    const float*   __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t*       __restrict__ out_ids,
    float*         __restrict__ out_probs,
    const int32_t* __restrict__ row_ids,
    int32_t M)
{
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int32_t lane = threadIdx.x;
    float   best_v = -FLT_MAX;
    float   l_sum  = 0.0f;
    int32_t best_i = 0;
    for (int32_t i = lane; i < ARGMAX_BLOCKS; i += 32) {
        float   v   = part_vals[m * ARGMAX_BLOCKS + i];
        int32_t idx = part_ids[m * ARGMAX_BLOCKS + i];
        if constexpr (COMPUTE_PROB) {
            float l  = part_vals[(M + m) * ARGMAX_BLOCKS + i];
            float nv = fmaxf(best_v, v);
            float s0 = (best_v == -FLT_MAX) ? 0.0f : expf(best_v - nv);
            float s1 = (v == -FLT_MAX)      ? 0.0f : expf(v - nv);
            l_sum = fmaf(l_sum, s0, l * s1);
        }
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float   ov = __shfl_xor(best_v, offset, 32);
        int32_t oi = __shfl_xor(best_i, offset, 32);
        if constexpr (COMPUTE_PROB) {
            float ol = __shfl_xor(l_sum, offset, 32);
            float nv = fmaxf(best_v, ov);
            float s0 = (best_v == -FLT_MAX) ? 0.0f : expf(best_v - nv);
            float s1 = (ov == -FLT_MAX)     ? 0.0f : expf(ov - nv);
            l_sum = fmaf(l_sum, s0, ol * s1);
        }
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
        out_ids[m] = row_ids ? row_ids[best_i] : best_i;
        if constexpr (COMPUTE_PROB) {
            out_probs[m] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        }
    }
}

void launch_argmax_batch(
    const float* logits, int32_t* out_ids, float* scratch_vals, int32_t* scratch_ids,
    int32_t M, int32_t V, hipStream_t stream, const int32_t* row_ids, float* out_probs)
{
    if (out_probs) {
        hipLaunchKernelGGL(
            argmax_stage1_kernel<true>, dim3(ARGMAX_BLOCKS, M), dim3(256), 0, stream,
            logits, scratch_vals, scratch_ids, M, V);
        hipLaunchKernelGGL(
            argmax_stage2_kernel<true>, dim3(M), dim3(32), 0, stream,
            scratch_vals, scratch_ids, out_ids, out_probs, row_ids, M);
    } else {
        hipLaunchKernelGGL(
            argmax_stage1_kernel<false>, dim3(ARGMAX_BLOCKS, M), dim3(256), 0, stream,
            logits, scratch_vals, scratch_ids, M, V);
        hipLaunchKernelGGL(
            argmax_stage2_kernel<false>, dim3(M), dim3(32), 0, stream,
            scratch_vals, scratch_ids, out_ids, nullptr, row_ids, M);
    }
}

// ============================================================================
// 4. Exact 2-Stage GPU Top-K Logit Extractor (1 <= K <= 64, 1 global pass!)
//    - 64 blocks x 256 threads = 16,384 threads -> <= 16 elems/thread for V<=262144
//    - Register-resident K-step pop loop: 100% exact, deterministic tie-breaking,
//      zero atomics, fused presence_penalty + repetition_penalty!
// ============================================================================
__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void block_reduce_max_tid(
    float val, int32_t id, int32_t tid,
    float* s_v, int32_t* s_i, int32_t* s_t,
    float& out_v, int32_t& out_i, int32_t& out_t)
{
    int32_t my_t = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor(val,  off, 32);
        int32_t oi = __shfl_xor(id,   off, 32);
        int32_t ot = __shfl_xor(my_t, off, 32);
        if (topk_better(ov, oi, val, id)) { val = ov; id = oi; my_t = ot; }
    }
    int32_t wid  = tid >> 5;
    int32_t lane = tid & 31;
    if (lane == 0) {
        s_v[wid] = val;
        s_i[wid] = id;
        s_t[wid] = my_t;
    }
    __syncthreads();
    if (wid == 0) {
        float   wv = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_i[lane] : INT32_MAX;
        int32_t wt = (lane < 8) ? s_t[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor(wv, off, 32);
            int32_t oi = __shfl_xor(wi, off, 32);
            int32_t ot = __shfl_xor(wt, off, 32);
            if (topk_better(ov, oi, wv, wi)) { wv = ov; wi = oi; wt = ot; }
        }
        if (lane == 0) {
            s_v[0] = wv;
            s_i[0] = wi;
            s_t[0] = wt;
        }
    }
    __syncthreads();
    out_v = s_v[0];
    out_i = s_i[0];
    out_t = s_t[0];
    __syncthreads();
}

// Keep local arrays inside each kernel. Passing them to an inlined helper
// caused a large regression on gfx1151. A fixed candidate count keeps each thread's scores and IDs in registers.
// The draft head typically needs only three slots, the target needs sixteen.
template<int MAX_LOC>
__global__ void topk_stage1_kernel(
    const float*   __restrict__ logits,
    float*         __restrict__ part_vals, // [M * TOPK_STAGE1_BLOCKS * K]
    int32_t*       __restrict__ part_ids,  // [M * TOPK_STAGE1_BLOCKS * K]
    const int32_t* __restrict__ row_ids,
    const uint8_t* __restrict__ seen_mask,
    const int32_t* __restrict__ batch_tokens,
    int32_t n_batch_prefix,
    float presence_penalty,
    float repetition_penalty,
    int32_t M, int32_t V, int32_t K)
{
    const int32_t m   = blockIdx.y;
    const int32_t bid = blockIdx.x;
    const int32_t tid = threadIdx.x; // 0..255
    if (m >= M) return;

    const float* row = logits + (size_t)m * V;
    const int32_t base_tid = bid * 256 + tid;
    const int32_t stride   = TOPK_STAGE1_BLOCKS * 256; // 16384
    const bool apply_pen   = (presence_penalty != 0.0f || repetition_penalty != 1.0f);
    const int32_t b_lim    = (batch_tokens && n_batch_prefix > 0) ? min(m + 1, n_batch_prefix) : 0;

    float   loc_v[MAX_LOC];
    int32_t loc_i[MAX_LOC];

    float   cur_v = -FLT_MAX;
    int32_t cur_i = INT32_MAX;
    int32_t cur_s = -1;

    #pragma unroll
    for (int cnt = 0; cnt < MAX_LOC; ++cnt) {
        int idx = base_tid + cnt * stride;
        loc_v[cnt] = -FLT_MAX;
        loc_i[cnt] = INT32_MAX;
        if (idx >= V) continue;
        int32_t real_id = row_ids ? row_ids[idx] : idx;
        float v = row[idx];
        if (apply_pen) {
            bool seen = (seen_mask && seen_mask[real_id] != 0);
            if (!seen) {
                for (int32_t b = 0; b < b_lim; ++b) {
                    if (batch_tokens[b] == real_id) { seen = true; break; }
                }
            }
            if (seen) {
                if (repetition_penalty != 1.0f) {
                    v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
                }
                if (presence_penalty != 0.0f) {
                    v -= presence_penalty;
                }
            }
        }
        loc_v[cnt] = v;
        loc_i[cnt] = real_id;
        if (topk_better(v, real_id, cur_v, cur_i)) {
            cur_v = v;
            cur_i = real_id;
            cur_s = cnt;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_t[8];

    const size_t out_base = (size_t)(m * TOPK_STAGE1_BLOCKS + bid) * K;
    for (int32_t r = 0; r < K; ++r) {
        float win_v; int32_t win_i, win_t;
        block_reduce_max_tid(cur_v, cur_i, tid, s_v, s_i, s_t, win_v, win_i, win_t);
        if (tid == 0) {
            part_vals[out_base + r] = win_v;
            part_ids [out_base + r] = win_i;
        }
        if (tid == win_t && cur_s >= 0) {
            const int old = cur_s;
            cur_v = -FLT_MAX;
            cur_i = INT32_MAX;
            cur_s = -1;
            #pragma unroll
            for (int32_t s = 0; s < MAX_LOC; ++s) {
                if (old == s) { loc_v[s] = -FLT_MAX; loc_i[s] = INT32_MAX; }
                if (topk_better(loc_v[s], loc_i[s], cur_v, cur_i)) {
                    cur_v = loc_v[s];
                    cur_i = loc_i[s];
                    cur_s = s;
                }
            }
        }
    }
}

template<int MAX_LOC>
__global__ void topk_stage2_kernel(
    const float*   __restrict__ part_vals, // [M * TOPK_STAGE1_BLOCKS * K]
    const int32_t* __restrict__ part_ids,
    float*         __restrict__ out_vals,  // [M * K]
    int32_t*       __restrict__ out_ids,   // [M * K]
    int32_t M, int32_t K)
{
    const int32_t m   = blockIdx.x;
    const int32_t tid = threadIdx.x; // 0..255
    if (m >= M) return;

    const int32_t total = TOPK_STAGE1_BLOCKS * K; // <= 4096 = 256 * 16
    const float*   pv = part_vals + (size_t)m * total;
    const int32_t* pi = part_ids  + (size_t)m * total;

    float   loc_v[MAX_LOC];
    int32_t loc_i[MAX_LOC];

    float   cur_v = -FLT_MAX;
    int32_t cur_i = INT32_MAX;
    int32_t cur_s = -1;

    #pragma unroll
    for (int cnt = 0; cnt < MAX_LOC; ++cnt) {
        int idx = tid + cnt * 256;
        loc_v[cnt] = -FLT_MAX;
        loc_i[cnt] = INT32_MAX;
        if (idx >= total) continue;
        float   v  = pv[idx];
        int32_t id = pi[idx];
        loc_v[cnt] = v;
        loc_i[cnt] = id;
        if (topk_better(v, id, cur_v, cur_i)) {
            cur_v = v;
            cur_i = id;
            cur_s = cnt;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_t[8];

    const size_t out_base = (size_t)m * K;
    for (int32_t r = 0; r < K; ++r) {
        float win_v; int32_t win_i, win_t;
        block_reduce_max_tid(cur_v, cur_i, tid, s_v, s_i, s_t, win_v, win_i, win_t);
        if (tid == 0) {
            out_vals[out_base + r] = win_v;
            out_ids [out_base + r] = win_i;
        }
        if (tid == win_t && cur_s >= 0) {
            const int old = cur_s;
            cur_v = -FLT_MAX;
            cur_i = INT32_MAX;
            cur_s = -1;
            #pragma unroll
            for (int32_t s = 0; s < MAX_LOC; ++s) {
                if (old == s) { loc_v[s] = -FLT_MAX; loc_i[s] = INT32_MAX; }
                if (topk_better(loc_v[s], loc_i[s], cur_v, cur_i)) {
                    cur_v = loc_v[s];
                    cur_i = loc_i[s];
                    cur_s = s;
                }
            }
        }
    }
}

void launch_topk_logits_batch(
    const float* logits,
    float* out_vals, int32_t* out_ids,
    float* scratch_vals, int32_t* scratch_ids,
    int32_t M, int32_t V, int32_t K,
    hipStream_t stream,
    const int32_t* row_ids,
    const uint8_t* seen_mask,
    const int32_t* batch_tokens,
    int32_t n_batch_prefix,
    float presence_penalty,
    float repetition_penalty)
{
    int32_t keff = (K < 1) ? 1 : (K > TOPK_MAX_K ? TOPK_MAX_K : K);
    auto stage1 = [&]<int Slots>() {
        hipLaunchKernelGGL(topk_stage1_kernel<Slots>, dim3(TOPK_STAGE1_BLOCKS, M), dim3(256), 0, stream,
            logits, scratch_vals, scratch_ids, row_ids, seen_mask, batch_tokens,
            n_batch_prefix, presence_penalty, repetition_penalty, M, V, keff);
    };
    if (V <= 3 * TOPK_STAGE1_BLOCKS * 256) stage1.template operator()<3>();
    else stage1.template operator()<16>();
    if (keff * TOPK_STAGE1_BLOCKS <= 5 * 256) {
        hipLaunchKernelGGL(topk_stage2_kernel<5>, dim3(M), dim3(256), 0, stream,
                           scratch_vals, scratch_ids, out_vals, out_ids, M, keff);
    } else {
        hipLaunchKernelGGL(topk_stage2_kernel<16>, dim3(M), dim3(256), 0, stream,
                           scratch_vals, scratch_ids, out_vals, out_ids, M, keff);
    }
}

} // namespace strix
