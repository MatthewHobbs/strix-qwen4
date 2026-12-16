#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>

namespace strix {

__device__ __forceinline__ float hc_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float hc_w32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float hc_h16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// 1. Broadcast initial token embedding [M, H] -> 4-stream [M, 4*H] (float4 128B)
// ============================================================================
__global__ void hc_init_kernel(
    const float* __restrict__ emb,
    float*       __restrict__ res_hc,
    int32_t M, int32_t H, int32_t hc_count)
{
    int32_t m  = blockIdx.y;
    int32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t H4 = H >> 2;
    if (m >= M || d4 >= H4) return;
    float4 v = reinterpret_cast<const float4*>(emb)[(size_t)m * H4 + d4];
    float4* dst = reinterpret_cast<float4*>(res_hc) + (size_t)m * (hc_count * H4);
    #pragma unroll
    for (int32_t c = 0; c < hc_count; ++c) {
        dst[c * H4 + d4] = v;
    }
}

void launch_hc_init(
    const float* emb, float* res_hc, int32_t M, int32_t H, int32_t hc_count, hipStream_t stream)
{
    int32_t H4 = H >> 2;
    hipLaunchKernelGGL(hc_init_kernel, dim3((H4 + 255) / 256, M), dim3(256), 0, stream,
                       emb, res_hc, M, H, hc_count);
}

// ============================================================================
// 2. Fused HC Split + Scale(1/hc) + SiLU + Inject(2*sigmoid) + ActQ8 Quantize
//    Input:  lo_inject[M, hc_lowrank + (has_inject ? hc_count : 0)]
//    Output: inject_scaled[M, hc_count] = 2 * sigmoid(raw / hc_count)
//            lo_q8 (ActQ8 of silu(lo / hc_count), dim = hc_lowrank = 256)
// ============================================================================
template <bool FWHT>
__global__ void hc_split_silu_q8_kernel(
    const float* __restrict__ lo_inject,
    float*       __restrict__ inject_scaled,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t M, int32_t hc_lowrank, int32_t hc_count, bool has_inject)
{
    int32_t m = blockIdx.x;
    if (m >= M) return;

    const int32_t in_stride = hc_lowrank + (has_inject ? hc_count : 0);
    const float* row = lo_inject + (size_t)m * in_stride;
    const float inv_hc = 1.0f / (float)hc_count;

    // 256 threads = 8 Wave32 = 8 groups of 32 for hc_lowrank=256!
    int32_t tid  = threadIdx.x;
    int32_t wid  = tid >> 5;
    int32_t lane = tid & 31;
    int32_t n_groups = hc_lowrank >> 5;
    int32_t n_warps  = blockDim.x >> 5;

    for (int32_t g = wid; g < n_groups; g += n_warps) {
        int32_t idx = (g << 5) + lane;
        float v = fast_silu(row[idx] * inv_hc);
        if constexpr (FWHT) v = fwht32_wave(v, lane);

        float amax  = hc_w32_max(fabsf(v));
        float d     = amax * (1.0f / 127.0f);
        float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

        int32_t g_abs = m * n_groups + g;
        qs[(g_abs << 5) + lane] = (int8_t)q;

        float s16  = hc_h16_sum(v);
        float s_hi = __shfl(s16, 16, 32);
        if (lane == 0) {
            d_out[g_abs]     = __float2half(d);
            sum16_out[g_abs] = __floats2half2_rn(s16, s_hi);
        }
    }

    if (has_inject && tid < hc_count) {
        float raw = row[hc_lowrank + tid] * inv_hc;
        inject_scaled[(size_t)m * hc_count + tid] = 2.0f * fast_sigmoid(raw);
    }
}

void launch_hc_split_silu_q8(
    const float* lo_inject, float* inject_scaled, ActQ8 lo_q8,
    int32_t M, int32_t hc_lowrank, int32_t hc_count, bool has_inject, hipStream_t stream, bool fwht)
{
    if (fwht) {
        hipLaunchKernelGGL(
            (hc_split_silu_q8_kernel<true>), dim3(M), dim3(256), 0, stream,
            lo_inject, inject_scaled,
            lo_q8.qs, reinterpret_cast<__half*>(lo_q8.d), reinterpret_cast<__half2*>(lo_q8.sum16),
            M, hc_lowrank, hc_count, has_inject);
    } else {
        hipLaunchKernelGGL(
            (hc_split_silu_q8_kernel<false>), dim3(M), dim3(256), 0, stream,
            lo_inject, inject_scaled,
            lo_q8.qs, reinterpret_cast<__half*>(lo_q8.d), reinterpret_cast<__half2*>(lo_q8.sum16),
            M, hc_lowrank, hc_count, has_inject);
    }
}

// ============================================================================
// 3. Fused HC Sigmoid Gate + 4-Stream Mean Collapse + ActQ8 Quantize!
//    mixed[m, d] = (1/hc) * sum_{c=0..hc-1} xn[m, c*H+d] * sigmoid(gate[m, c*H+d])
//    Simultaneously writes mixed_f32[M, H] AND mixed_q8 (ActQ8[M, H])!
// ============================================================================
template <bool FWHT>
__global__ void hc_gate_collapse_q8_kernel(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float*       __restrict__ mixed_f32,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t M, int32_t H, int32_t hc_count)
{
    int32_t n_groups = H >> 5;
    int32_t warp_id  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int32_t lane     = threadIdx.x & 31;
    int32_t total_g  = M * n_groups;
    if (warp_id >= total_g) return;

    int32_t m = warp_id / n_groups;
    int32_t g = warp_id % n_groups;
    int32_t d = (g << 5) + lane;

    const size_t base = (size_t)m * (hc_count * H);
    float sum = 0.0f;
    #pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
        if (c < hc_count) {
            size_t idx = base + (size_t)c * H + d;
            sum += xn[idx] * fast_sigmoid(gate[idx]);
        }
    }
    float v = sum * (1.0f / (float)hc_count);
    if (mixed_f32) mixed_f32[(size_t)m * H + d] = v;
    if constexpr (FWHT) v = fwht32_wave(v, lane);

    float amax  = hc_w32_max(fabsf(v));
    float sc    = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

    qs[(warp_id << 5) + lane] = (int8_t)q;
    float s16  = hc_h16_sum(v);
    float s_hi = __shfl(s16, 16, 32);
    if (lane == 0) {
        d_out[warp_id]     = __float2half(sc);
        sum16_out[warp_id] = __floats2half2_rn(s16, s_hi);
    }
}

void launch_hc_gate_collapse_q8(
    const float* xn, const float* gate, float* mixed_f32, ActQ8 mixed_q8,
    int32_t M, int32_t H, int32_t hc_count, hipStream_t stream, bool fwht)
{
    int32_t total_g = M * (H >> 5);
    int32_t warps_per_blk = 4;
    int32_t grid = (total_g + warps_per_blk - 1) / warps_per_blk;
    if (fwht) {
        hipLaunchKernelGGL(
            (hc_gate_collapse_q8_kernel<true>), dim3(grid), dim3(warps_per_blk * 32), 0, stream,
            xn, gate, mixed_f32,
            mixed_q8.qs, reinterpret_cast<__half*>(mixed_q8.d), reinterpret_cast<__half2*>(mixed_q8.sum16),
            M, H, hc_count);
    } else {
        hipLaunchKernelGGL(
            (hc_gate_collapse_q8_kernel<false>), dim3(grid), dim3(warps_per_blk * 32), 0, stream,
            xn, gate, mixed_f32,
            mixed_q8.qs, reinterpret_cast<__half*>(mixed_q8.d), reinterpret_cast<__half2*>(mixed_q8.sum16),
            M, H, hc_count);
    }
}

__device__ __forceinline__ float hc_w16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float hc_w8_sum(float v) {
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

bool launch_hc_down_split_silu_q8(
    const WeightMatrix& w_down, ActQ8 xn_q8, float* lo_inject_scratch,
    float* inject_scaled, ActQ8 lo_q8,
    int32_t M, int32_t hc_lowrank, int32_t hc_count, bool has_inject, hipStream_t stream)
{
    // Hardware-coherent 2-kernel dispatch: channel-swizzled WPR=4 GEMV + MALL-hot split/SiLU/Q8.
    // (Cross-CU atomic barriers on gfx1151 cannot invalidate L0/L1 caches of non-atomic waves!)
    (void)w_down; (void)xn_q8; (void)lo_inject_scratch; (void)inject_scaled; (void)lo_q8;
    (void)M; (void)hc_lowrank; (void)hc_count; (void)has_inject; (void)stream;
    return false;
}

// ============================================================================
// 3B. Ultra-Fused 128-bit HalfWave/QuarterWave HC_UP (K=256->8192) + Sigmoid*xn
//     + 4-Stream Collapse + Direct ActQ8 Quantize (ZERO 2nd kernel launch!)
//     - SQ8_G32:  16 lanes/row (2 rows/Wave32 = 512B coalesced uint4!)
//     - SQ4A/5A/6: 8 lanes/row (4 rows/Wave32 = 512B coalesced uint4!)
// ============================================================================
template <WeightFormat FMT, int M_BATCH, bool FWHT_OUT = false>
__global__ void hc_up_collapse_hw_q8_kernel(
    const void*    __restrict__ w_qs,
    const void*    __restrict__ w_qh,
    const void*    __restrict__ w_sc,
    const void*    __restrict__ w_ds,
    const uint4*   __restrict__ lo_qs_u4, // [M, 16]
    const __half*  __restrict__ lo_d,     // [M, 8]
    const __half2* __restrict__ lo_sum16, // [M, 8]
    const float*   __restrict__ xn,       // [M, 4*H]
    float*         __restrict__ mixed_f32,// [M, H]
    int8_t*        __restrict__ o_qs,
    __half*        __restrict__ o_d,
    __half2*       __restrict__ o_sum16,
    int32_t H)
{
    const int32_t g_out = blockIdx.x; // 0..(H/32 - 1) = 0..63 (32 dims/block!)
    const int32_t wid   = threadIdx.x >> 5;
    const int32_t lane  = threadIdx.x & 31;

    __shared__ float s_mix[M_BATCH][32];

    if constexpr (FMT == WeightFormat::SQ8_G32) {
        // 16 lanes/row -> 16 rows/iter x 2 iters = 32 dims/block!
        const int32_t sub  = lane & 15;
        const int32_t half = lane >> 4;
        const int32_t g    = sub >> 1;
        const uint4*  w4   = reinterpret_cast<const uint4*>(w_qs);
        const __half* ws   = reinterpret_cast<const __half*>(w_sc);

        // Preload L2-hot lo_q8 activations ONCE into registers (avoids 8x redundant loads!)
        uint4 lx[M_BATCH];
        float ld[M_BATCH];
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            lx[t] = lo_qs_u4[(size_t)t * 16 + sub];
            ld[t] = __half2float(lo_d[(size_t)t * 8 + g]);
        }

        #pragma unroll
        for (int32_t iter = 0; iter < 2; ++iter) {
            int32_t d_loc = iter * 16 + wid * 2 + half;
            int32_t d     = (g_out << 5) + d_loc;

            // Issue all 4 streams' 128-bit weight + scale loads in parallel (4x MLP hiding LPDDR5X latency!)
            uint4  wv[4];
            __half hv[4];
            #pragma unroll
            for (int32_t c = 0; c < 4; ++c) {
                int32_t row = c * H + d;
                wv[c] = w4[(size_t)row * 16 + sub];
                hv[c] = ws[(size_t)row * 8 + g];
            }

            float sum_c[M_BATCH];
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) sum_c[t] = 0.0f;

            #pragma unroll
            for (int32_t c = 0; c < 4; ++c) {
                uint4 w   = wv[c];
                float wsc = __half2float(hv[c]);

                #pragma unroll
                for (int t = 0; t < M_BATCH; ++t) {
                    int32_t da = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)lx[t].x, 0,  false);
                    da = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)lx[t].y, da, false);
                    da = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)lx[t].z, da, false);
                    da = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)lx[t].w, da, false);
                    float gate = hc_w16_sum((float)da * (wsc * ld[t]));
                    if (sub == 0) {
                        sum_c[t] = fmaf(xn[(size_t)t * (4 * H) + (size_t)c * H + d], fast_sigmoid(gate), sum_c[t]);
                    }
                }
            }
            if (sub == 0) {
                #pragma unroll
                for (int t = 0; t < M_BATCH; ++t) {
                    float v = sum_c[t] * 0.25f;
                    mixed_f32[(size_t)t * H + d] = v;
                    s_mix[t][d_loc] = v;
                }
            }
        }
    } else {
        // SQ4A / SQ5A / SQ6: K=256 = 8 groups -> 8 lanes/row (4 rows/Wave32 = 32 dims in ONE pass!)
        const int32_t sub   = lane & 7;  // g in 0..7!
        const int32_t r_loc = wid * 4 + (lane >> 3); // 0..31!
        const int32_t d     = (g_out << 5) + r_loc;

        float sum_c[M_BATCH];
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) sum_c[t] = 0.0f;

        #pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
            int32_t row = c * H + d;
            uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
            float2 sm;
            if constexpr (FMT == WeightFormat::SQ4A_G32) {
                uint4 w = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + sub];
                u0 =  w.x       & 0x0F0F0F0Fu; u1 = (w.x >> 4) & 0x0F0F0F0Fu;
                u2 =  w.y       & 0x0F0F0F0Fu; u3 = (w.y >> 4) & 0x0F0F0F0Fu;
                u4 =  w.z       & 0x0F0F0F0Fu; u5 = (w.z >> 4) & 0x0F0F0F0Fu;
                u6 =  w.w       & 0x0F0F0F0Fu; u7 = (w.w >> 4) & 0x0F0F0F0Fu;
                sm = load_unpack_k4_scale_w8(&reinterpret_cast<const uint4*>(w_sc)[row], sub);
            } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
                uint4    w   = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + sub];
                uint32_t h32 = reinterpret_cast<const uint32_t*>(w_qh)[(size_t)row * 8 + sub];
                u0 = ( w.x       & 0x0F0F0F0Fu) | ((((h32 >>  0) & 0xFu) * 0x02040810u) & 0x10101010u);
                u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((((h32 >>  4) & 0xFu) * 0x02040810u) & 0x10101010u);
                u2 = ( w.y       & 0x0F0F0F0Fu) | ((((h32 >>  8) & 0xFu) * 0x02040810u) & 0x10101010u);
                u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 12) & 0xFu) * 0x02040810u) & 0x10101010u);
                u4 = ( w.z       & 0x0F0F0F0Fu) | ((((h32 >> 16) & 0xFu) * 0x02040810u) & 0x10101010u);
                u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 20) & 0xFu) * 0x02040810u) & 0x10101010u);
                u6 = ( w.w       & 0x0F0F0F0Fu) | ((((h32 >> 24) & 0xFu) * 0x02040810u) & 0x10101010u);
                u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 28) & 0xFu) * 0x02040810u) & 0x10101010u);
                sm = load_unpack_k4_scale_w8(&reinterpret_cast<const uint4*>(w_sc)[row], sub);
            } else if constexpr (FMT == WeightFormat::SQ4H_G32) {
                uint4 w = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + sub];
                u0 = (uint32_t)decode_higgs4_x4(w.x);       u1 = (uint32_t)decode_higgs4_x4(w.x >> 4);
                u2 = (uint32_t)decode_higgs4_x4(w.y);       u3 = (uint32_t)decode_higgs4_x4(w.y >> 4);
                u4 = (uint32_t)decode_higgs4_x4(w.z);       u5 = (uint32_t)decode_higgs4_x4(w.z >> 4);
                u6 = (uint32_t)decode_higgs4_x4(w.w);       u7 = (uint32_t)decode_higgs4_x4(w.w >> 4);
                sm = make_float2(__half2float(reinterpret_cast<const __half*>(w_sc)[(size_t)row * 8 + sub]), 0.0f);
            } else {
                uint4 w  = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + sub];
                uint2 h2 = reinterpret_cast<const uint2*>(w_qh)[(size_t)row * 8 + sub];
                u0 = ( w.x       & 0x0F0F0F0Fu) | ((h2.x & 0x03030303u) << 4);
                u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0x0C0C0C0Cu) << 2);
                u2 = ( w.y       & 0x0F0F0F0Fu) |  (h2.x & 0x30303030u);
                u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0xC0C0C0C0u) >> 2);
                u4 = ( w.z       & 0x0F0F0F0Fu) | ((h2.y & 0x03030303u) << 4);
                u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0x0C0C0C0Cu) << 2);
                u6 = ( w.w       & 0x0F0F0F0Fu) |  (h2.y & 0x30303030u);
                u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0xC0C0C0C0u) >> 2);
                sm = unpack_k6_scale(reinterpret_cast<const uint16_t*>(w_sc)[(size_t)row * 8 + sub],
                                     reinterpret_cast<const __half*>(w_ds)[row]);
            }

            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                uint4 x0 = lo_qs_u4[(size_t)t * 16 + sub * 2 + 0];
                uint4 x1 = lo_qs_u4[(size_t)t * 16 + sub * 2 + 1];
                float  xd  = __half2float(lo_d[(size_t)t * 8 + sub]);
                float2 s16 = __half22float2(lo_sum16[(size_t)t * 8 + sub]);
                float p;
                if constexpr (FMT == WeightFormat::SQ4H_G32) {
                    int32_t d0 = __builtin_amdgcn_sudot4(true, (int32_t)u0, true, (int32_t)x0.x, 0,  false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u1, true, (int32_t)x0.y, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u2, true, (int32_t)x0.z, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u3, true, (int32_t)x0.w, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u4, true, (int32_t)x1.x, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u5, true, (int32_t)x1.y, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u6, true, (int32_t)x1.z, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)u7, true, (int32_t)x1.w, d0, false);
                    p = (float)d0 * (sm.x * xd);
                } else if constexpr (FMT == WeightFormat::SQ6_G16) {
                    int32_t d0 = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0.x, 0,  false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0.y, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0.z, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0.w, d0, false);
                    int32_t d1 = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1.x, 0,  false);
                    d1 = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1.y, d1, false);
                    d1 = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1.z, d1, false);
                    d1 = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1.w, d1, false);
                    float p0 = fmaf((float)d0, sm.x * xd, -32.0f * sm.x * s16.x);
                    p = fmaf((float)d1, sm.y * xd, fmaf(-32.0f * sm.y, s16.y, p0));
                } else {
                    int32_t d0 = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0.x, 0,  false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0.y, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0.z, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0.w, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1.x, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1.y, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1.z, d0, false);
                    d0 = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1.w, d0, false);
                    p = fmaf((float)d0, sm.x * xd, -sm.y * (s16.x + s16.y));
                }
                float gate = hc_w8_sum(p);
                if (sub == 0) sum_c[t] = fmaf(xn[(size_t)t * (4 * H) + (size_t)c * H + d], fast_sigmoid(gate), sum_c[t]);
            }
        }
        if (sub == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                float v = sum_c[t] * 0.25f;
                mixed_f32[(size_t)t * H + d] = v;
                s_mix[t][r_loc] = v;
            }
        }
    }

    __syncthreads();
    if (wid < M_BATCH) {
        float v     = s_mix[wid][lane];
        if constexpr (FWHT_OUT) v = fwht32_wave(v, lane);
        float amax  = hc_w32_max(fabsf(v));
        float sc    = amax * (1.0f / 127.0f);
        float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

        int32_t g_abs = wid * (H >> 5) + g_out;
        o_qs[(g_abs << 5) + lane] = (int8_t)q;
        float s16  = hc_h16_sum(v);
        float s_hi = __shfl(s16, 16, 32);
        if (lane == 0) {
            o_d[g_abs]     = __float2half(sc);
            o_sum16[g_abs] = __floats2half2_rn(s16, s_hi);
        }
    }
}

using hc_i8x4_vec = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using hc_i8_out   = __attribute__((__vector_size__(8 * sizeof(int32_t)))) int32_t;
using hc_f8_vec   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// ============================================================================
// 3C. Ultra-Fused Prefill WMMA HC_UP (K=256->4*H) + Sigmoid(gate)*xn
//     + 4-Stream Collapse + Direct ActQ8 Quantize (M > 8!)
//     - Tile: BM=64, BD=128 (2x4 warps -> 2x2 tiles/warp, 512B contiguous xn reads!)
//     - BK=128 (8 threads/row = FULL 128B cacheline loads!) + L2 block swizzle!
//     - 30.6 KB LDS for SQ8_G32 -> 2 WGs/CU (16 waves/CU), ZERO buf_gate_hc_ DRAM I/O!
// ============================================================================
template <WeightFormat FMT, bool FWHT_OUT = false>
__launch_bounds__(256, 2)
__global__ void hc_up_collapse_wmma_q8_kernel(
    const void*    __restrict__ w_qs,
    const void*    __restrict__ w_qh,
    const void*    __restrict__ w_sc,
    const void*    __restrict__ w_ds,
    const uint4*   __restrict__ lo_qs_u4, // [M, 16]
    const __half*  __restrict__ lo_d,     // [M, 8]
    const __half2* __restrict__ lo_sum16, // [M, 8]
    const float*   __restrict__ xn,       // [M, 4*H]
    float*         __restrict__ mixed_f32,// [M, H]
    int8_t*        __restrict__ o_qs,
    __half*        __restrict__ o_d,
    __half2*       __restrict__ o_sum16,
    int32_t M, int32_t H)
{
    constexpr int BM = 64, BD = 128;
    // L2/MALL block swizzle across D-slabs (4 D-blocks grouped across M)
    const int32_t m_tiles = (M + BM - 1) / BM;
    const int32_t d_tiles = H >> 7; // H / 128
    const int32_t lin     = blockIdx.y * m_tiles + blockIdx.x;
    constexpr int32_t grp_w = 4;
    const int32_t grp_sz  = m_tiles * grp_w;
    const int32_t grp_id  = lin / grp_sz;
    const int32_t first_d = grp_id * grp_w;
    const int32_t cur_w   = min(grp_w, d_tiles - first_d);
    const int32_t in_grp  = lin - grp_id * grp_sz;
    const int32_t block_m = (in_grp / cur_w) * BM;
    const int32_t block_d = (first_d + (in_grp % cur_w)) * BD;

    const int32_t tid    = threadIdx.x; // 0..255
    const int32_t wid    = tid >> 5;    // 0..7
    const int32_t lane   = tid & 31;
    const int32_t wm_id  = wid >> 2;    // 0..1 -> 32 M-rows (2x16)
    const int32_t wn_id  = wid & 3;     // 0..3 -> 32 D-cols (2x16)
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;
    constexpr bool B_SIGNED = (FMT == WeightFormat::SQ8_G32 || FMT == WeightFormat::SQ4H_G32);

    // Union reuses sA+sB (27.6 KB) as sOut[32][129] (16.5 KB) in epilogue!
    __shared__ union {
        struct {
            uint4 sA[BM][9]; // 9.2 KB
            uint4 sB[BD][9]; // 18.4 KB
        } ab;
        float sOut[32][BD + 1]; // 16.5 KB
    } u;
    __shared__ float   sAd[4][BM];                                 // 1.0 KB
    __shared__ __half2 sAsum[B_SIGNED ? 1 : 4][B_SIGNED ? 1 : BM]; // 0B (SQ8) or 1 KB
    __shared__ __half2 sBsc[4][BD];                                // 2.0 KB -> 30.6 KB total (2 WGs/CU!)

    hc_f8_vec sum_c[2][2];
    sum_c[0][0] = {0,0,0,0,0,0,0,0}; sum_c[0][1] = {0,0,0,0,0,0,0,0};
    sum_c[1][0] = {0,0,0,0,0,0,0,0}; sum_c[1][1] = {0,0,0,0,0,0,0,0};

    const int32_t r8 = tid >> 3, c8 = tid & 7, kg8 = c8 >> 1; // 32 rows x 8 threads/row (128B!)
    const int32_t r4 = tid >> 2, c4 = tid & 3;                // 64 rows x 4 threads/row (64B!)

    // Loop over BK=128 halves (g0=0, then g0=4) OUTSIDE stream loop?
    // No, sigmoid(gate) needs full K=256 per stream c -> load L2-hot lo_q8[64, 128] (8 KB) per half!
    const int32_t c_start = (block_m >> 6) & 3; // Stagger 8KB stream channel across M-tiles!
    #pragma nounroll
    for (int32_t cc = 0; cc < 4; ++cc) {
        const int32_t c = (c_start + cc) & 3;
        hc_f8_vec g_acc[2][2];
        g_acc[0][0] = {0,0,0,0,0,0,0,0}; g_acc[0][1] = {0,0,0,0,0,0,0,0};
        g_acc[1][0] = {0,0,0,0,0,0,0,0}; g_acc[1][1] = {0,0,0,0,0,0,0,0};

        #pragma nounroll
        for (int32_t g0 = 0; g0 < 8; g0 += 4) {
            // 1. Load A [64, 128] from L2-hot lo_q8 (128B coalesced!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t lr = p * 32 + r8;
                int32_t gm = block_m + lr;
                if (gm < M) {
                    u.ab.sA[lr][c8] = lo_qs_u4[(size_t)gm * 16 + g0 * 2 + c8];
                    if ((c8 & 1) == 0) {
                        sAd[kg8][lr] = __half2float(lo_d[(size_t)gm * 8 + g0 + kg8]);
                        if constexpr (!B_SIGNED) sAsum[kg8][lr] = lo_sum16[(size_t)gm * 8 + g0 + kg8];
                    }
                } else {
                    u.ab.sA[lr][c8] = make_uint4(0,0,0,0);
                    if ((c8 & 1) == 0) {
                        sAd[kg8][lr] = 0.0f;
                        if constexpr (!B_SIGNED) sAsum[kg8][lr] = __floats2half2_rn(0.0f, 0.0f);
                    }
                }
            }
            // 2. Load B [128, 128] for stream c
            if constexpr (FMT == WeightFormat::SQ8_G32) {
                const uint4*  w_u4 = reinterpret_cast<const uint4*>(w_qs);
                const __half* w_h  = reinterpret_cast<const __half*>(w_sc);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int32_t lr  = p * 32 + r8;
                    int32_t row = c * H + block_d + lr;
                    u.ab.sB[lr][c8] = w_u4[(size_t)row * 16 + g0 * 2 + c8];
                    if ((c8 & 1) == 0) sBsc[kg8][lr] = __halves2half2(w_h[(size_t)row * 8 + g0 + kg8], __float2half(0.0f));
                }
            } else {
                const int32_t g = g0 + c4;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int32_t lr  = p * 64 + r4;
                    int32_t row = c * H + block_d + lr;
                    uint4 u_lo, u_hi; __half2 sc_h;
                    if constexpr (FMT == WeightFormat::SQ4A_G32) {
                        uint4 w = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + g];
                        u_lo = make_uint4( w.x       & 0x0F0F0F0Fu, (w.x >> 4) & 0x0F0F0F0Fu,
                                           w.y       & 0x0F0F0F0Fu, (w.y >> 4) & 0x0F0F0F0Fu);
                        u_hi = make_uint4( w.z       & 0x0F0F0F0Fu, (w.z >> 4) & 0x0F0F0F0Fu,
                                           w.w       & 0x0F0F0F0Fu, (w.w >> 4) & 0x0F0F0F0Fu);
                        float2 smf = unpack_k4_scale(reinterpret_cast<const uint4*>(w_sc)[row], g);
                        sc_h = __floats2half2_rn(smf.x, smf.y);
                    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
                        uint4    w   = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + g];
                        uint32_t h32 = reinterpret_cast<const uint32_t*>(w_qh)[(size_t)row * 8 + g];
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
                        float2 smf = unpack_k4_scale(reinterpret_cast<const uint4*>(w_sc)[row], g);
                        sc_h = __floats2half2_rn(smf.x, smf.y);
                    } else if constexpr (FMT == WeightFormat::SQ4H_G32) {
                        uint4 w = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + g];
                        u_lo = make_uint4((uint32_t)decode_higgs4_x4(w.x), (uint32_t)decode_higgs4_x4(w.x >> 4),
                                          (uint32_t)decode_higgs4_x4(w.y), (uint32_t)decode_higgs4_x4(w.y >> 4));
                        u_hi = make_uint4((uint32_t)decode_higgs4_x4(w.z), (uint32_t)decode_higgs4_x4(w.z >> 4),
                                          (uint32_t)decode_higgs4_x4(w.w), (uint32_t)decode_higgs4_x4(w.w >> 4));
                        sc_h = __halves2half2(reinterpret_cast<const __half*>(w_sc)[(size_t)row * 8 + g], __float2half(0.0f));
                    } else {
                        uint4 w  = reinterpret_cast<const uint4*>(w_qs)[(size_t)row * 8 + g];
                        uint2 h2 = reinterpret_cast<const uint2*>(w_qh)[(size_t)row * 8 + g];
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
                        float2 smf = unpack_k6_scale(reinterpret_cast<const uint16_t*>(w_sc)[(size_t)row * 8 + g],
                                                     reinterpret_cast<const __half*>(w_ds)[row]);
                        sc_h = __floats2half2_rn(smf.x, smf.y);
                    }
                    u.ab.sB[lr][c4 * 2 + 0] = u_lo;
                    u.ab.sB[lr][c4 * 2 + 1] = u_hi;
                    sBsc[c4][lr]            = sc_h;
                }
            }
            __syncthreads();

            // 3. Paired 8-WMMA compute per group (2x2 tiles/warp -> 2x WMMA/LDS ratio!)
            #pragma nounroll
            for (int kg = 0; kg < 4; ++kg) {
                hc_i8x4_vec a0[2], a1[2], b0[2], b1[2];
                float  da0[8], da1[8];
                float2 sa0[8], sa1[8], bsm[2];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    uint4 v0 = u.ab.sA[wm_id * 32 + tm * 16 + l_mn][kg * 2 + 0];
                    uint4 v1 = u.ab.sA[wm_id * 32 + tm * 16 + l_mn][kg * 2 + 1];
                    a0[tm] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w};
                    a1[tm] = {(int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
                }
                #pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    int32_t nl = wn_id * 32 + tn * 16 + l_mn;
                    uint4 v0 = u.ab.sB[nl][kg * 2 + 0], v1 = u.ab.sB[nl][kg * 2 + 1];
                    b0[tn]  = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w};
                    b1[tn]  = {(int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
                    bsm[tn] = __half22float2(sBsc[kg][nl]);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t m0 = wm_id * 32 +  0 + 2 * i + l_half;
                    int32_t m1 = wm_id * 32 + 16 + 2 * i + l_half;
                    da0[i] = sAd[kg][m0]; da1[i] = sAd[kg][m1];
                    if constexpr (!B_SIGNED) {
                        sa0[i] = __half22float2(sAsum[kg][m0]);
                        sa1[i] = __half22float2(sAsum[kg][m1]);
                    }
                }

                if constexpr (FMT == WeightFormat::SQ6_G16) {
                    hc_i8_out z = {0,0,0,0,0,0,0,0};
                    hc_i8_out d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], false, b0[0], z, false);
                    hc_i8_out d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], false, b0[0], z, false);
                    hc_i8_out d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], false, b0[1], z, false);
                    hc_i8_out d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], false, b0[1], z, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        g_acc[0][0][i] = fmaf((float)d00[i], da0[i] * bsm[0].x, fmaf(-32.0f * bsm[0].x, sa0[i].x, g_acc[0][0][i]));
                        g_acc[1][0][i] = fmaf((float)d10[i], da1[i] * bsm[0].x, fmaf(-32.0f * bsm[0].x, sa1[i].x, g_acc[1][0][i]));
                        g_acc[0][1][i] = fmaf((float)d01[i], da0[i] * bsm[1].x, fmaf(-32.0f * bsm[1].x, sa0[i].x, g_acc[0][1][i]));
                        g_acc[1][1][i] = fmaf((float)d11[i], da1[i] * bsm[1].x, fmaf(-32.0f * bsm[1].x, sa1[i].x, g_acc[1][1][i]));
                    }
                    hc_i8_out e00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], false, b1[0], z, false);
                    hc_i8_out e10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], false, b1[0], z, false);
                    hc_i8_out e01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], false, b1[1], z, false);
                    hc_i8_out e11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], false, b1[1], z, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        g_acc[0][0][i] = fmaf((float)e00[i], da0[i] * bsm[0].y, fmaf(-32.0f * bsm[0].y, sa0[i].y, g_acc[0][0][i]));
                        g_acc[1][0][i] = fmaf((float)e10[i], da1[i] * bsm[0].y, fmaf(-32.0f * bsm[0].y, sa1[i].y, g_acc[1][0][i]));
                        g_acc[0][1][i] = fmaf((float)e01[i], da0[i] * bsm[1].y, fmaf(-32.0f * bsm[1].y, sa0[i].y, g_acc[0][1][i]));
                        g_acc[1][1][i] = fmaf((float)e11[i], da1[i] * bsm[1].y, fmaf(-32.0f * bsm[1].y, sa1[i].y, g_acc[1][1][i]));
                    }
                } else {
                    hc_i8_out i00 = {0,0,0,0,0,0,0,0}, i10 = {0,0,0,0,0,0,0,0};
                    hc_i8_out i01 = {0,0,0,0,0,0,0,0}, i11 = {0,0,0,0,0,0,0,0};
                    i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], B_SIGNED, b0[0], i00, false);
                    i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], B_SIGNED, b0[0], i10, false);
                    i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], B_SIGNED, b0[1], i01, false);
                    i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], B_SIGNED, b0[1], i11, false);
                    i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], B_SIGNED, b1[0], i00, false);
                    i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], B_SIGNED, b1[0], i10, false);
                    i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], B_SIGNED, b1[1], i01, false);
                    i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], B_SIGNED, b1[1], i11, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float b00v = g_acc[0][0][i], b10v = g_acc[1][0][i];
                        float b01v = g_acc[0][1][i], b11v = g_acc[1][1][i];
                        if constexpr (!B_SIGNED) {
                            float s0 = sa0[i].x + sa0[i].y, s1 = sa1[i].x + sa1[i].y;
                            b00v = fmaf(-bsm[0].y, s0, b00v); b10v = fmaf(-bsm[0].y, s1, b10v);
                            b01v = fmaf(-bsm[1].y, s0, b01v); b11v = fmaf(-bsm[1].y, s1, b11v);
                        }
                        g_acc[0][0][i] = fmaf((float)i00[i], da0[i] * bsm[0].x, b00v);
                        g_acc[1][0][i] = fmaf((float)i10[i], da1[i] * bsm[0].x, b10v);
                        g_acc[0][1][i] = fmaf((float)i01[i], da0[i] * bsm[1].x, b01v);
                        g_acc[1][1][i] = fmaf((float)i11[i], da1[i] * bsm[1].x, b11v);
                    }
                }
            }
            __syncthreads();
        }

        // Fuse sigmoid(gate) * xn[gm, c*H + gd] directly in registers (512B contiguous per row!)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                int32_t gd = block_d + wn_id * 32 + tn * 16 + l_mn;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t gm = block_m + wm_id * 32 + tm * 16 + 2 * i + l_half;
                    if (gm < M) {
                        float xv = xn[(size_t)gm * (4 * H) + (size_t)c * H + gd];
                        sum_c[tm][tn][i] = fmaf(xv, fast_sigmoid(g_acc[tm][tn][i]), sum_c[tm][tn][i]);
                    }
                }
            }
        }
    }

    // 4. Write mixed_f32 + Direct ActQ8 Quantize in 2 halves (32 M-rows x 128 D-cols per half!)
    const int32_t n_qgrp = H >> 5;
    const int32_t g_base = block_d >> 5;
    for (int half = 0; half < 2; ++half) {
        if (wm_id == half) {
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                #pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    int32_t d_loc = wn_id * 32 + tn * 16 + l_mn;
                    int32_t gd    = block_d + d_loc;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int32_t m_loc = tm * 16 + 2 * i + l_half;
                        int32_t gm    = block_m + half * 32 + m_loc;
                        float   v     = sum_c[tm][tn][i] * 0.25f;
                        u.sOut[m_loc][d_loc] = v;
                        if (gm < M) mixed_f32[(size_t)gm * H + gd] = v;
                    }
                }
            }
        }
        __syncthreads();
        for (int32_t idx = wid; idx < 32 * 4; idx += 8) {
            int32_t m_loc = idx >> 2;
            int32_t g_sub = idx & 3;
            int32_t gm    = block_m + half * 32 + m_loc;
            if (gm < M) {
                float v     = u.sOut[m_loc][g_sub * 32 + lane];
                if constexpr (FWHT_OUT) v = fwht32_wave(v, lane);
                float amax  = hc_w32_max(fabsf(v));
                float sc    = amax * (1.0f / 127.0f);
                float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

                int32_t g_abs = gm * n_qgrp + g_base + g_sub;
                o_qs[(g_abs << 5) + lane] = (int8_t)q;
                float s16  = hc_h16_sum(v);
                float s_hi = __shfl(s16, 16, 32);
                if (lane == 0) {
                    o_d[g_abs]     = __float2half(sc);
                    o_sum16[g_abs] = __floats2half2_rn(s16, s_hi);
                }
            }
        }
        if (half == 0) __syncthreads();
    }
}

bool launch_hc_up_collapse_q8(
    const WeightMatrix& w_up, ActQ8 lo_q8, const float* xn,
    float* mixed_f32, ActQ8 mixed_q8,
    int32_t M, int32_t H, int32_t hc_count, hipStream_t stream, bool fwht_out)
{
    if (hc_count != 4 || w_up.K != 256 || w_up.N != 4 * H || !mixed_f32) return false;
    const auto* lo_u4 = reinterpret_cast<const uint4*>(lo_q8.qs);
    const auto* lo_d  = reinterpret_cast<const __half*>(lo_q8.d);
    const auto* lo_s  = reinterpret_cast<const __half2*>(lo_q8.sum16);
    auto* o_d = reinterpret_cast<__half*>(mixed_q8.d);
    auto* o_s = reinterpret_cast<__half2*>(mixed_q8.sum16);

    if (M > 8) {
        if ((H & 127) != 0) return false;
        dim3 grid((M + 63) / 64, H >> 7);
        dim3 block(256);
        auto launch_wmma_f = [&](auto fmt_tag) {
            constexpr WeightFormat F = decltype(fmt_tag)::value;
            if (fwht_out) {
                hipLaunchKernelGGL((hc_up_collapse_wmma_q8_kernel<F, true>), grid, block, 0, stream,
                    w_up.qs, w_up.qh, w_up.scales, w_up.d_super, lo_u4, lo_d, lo_s, xn, mixed_f32, mixed_q8.qs, o_d, o_s, M, H);
            } else {
                hipLaunchKernelGGL((hc_up_collapse_wmma_q8_kernel<F, false>), grid, block, 0, stream,
                    w_up.qs, w_up.qh, w_up.scales, w_up.d_super, lo_u4, lo_d, lo_s, xn, mixed_f32, mixed_q8.qs, o_d, o_s, M, H);
            }
        };
        switch (w_up.fmt) {
            case WeightFormat::SQ8_G32:  launch_wmma_f(std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});  return true;
            case WeightFormat::SQ4A_G32: launch_wmma_f(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); return true;
            case WeightFormat::SQ5A_G32: launch_wmma_f(std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); return true;
            case WeightFormat::SQ6_G16:  launch_wmma_f(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  return true;
            case WeightFormat::SQ4H_G32: launch_wmma_f(std::integral_constant<WeightFormat, WeightFormat::SQ4H_G32>{}); return true;
            default: return false;
        }
    }

    dim3 grid(H >> 5); // 64 blocks x 32 dims = 2048 dims, DIRECT ActQ8 quantize (0 extra launches!)
    dim3 block(256);

    auto dispatch = [&](auto fmt_tag) {
        constexpr WeightFormat F = decltype(fmt_tag)::value;
        auto launch_m = [&](auto m_tag) {
            constexpr int MB = decltype(m_tag)::value;
            if (fwht_out) {
                hipLaunchKernelGGL((hc_up_collapse_hw_q8_kernel<F, MB, true>), grid, block, 0, stream,
                    w_up.qs, w_up.qh, w_up.scales, w_up.d_super, lo_u4, lo_d, lo_s, xn, mixed_f32,
                    mixed_q8.qs, o_d, o_s, H);
            } else {
                hipLaunchKernelGGL((hc_up_collapse_hw_q8_kernel<F, MB, false>), grid, block, 0, stream,
                    w_up.qs, w_up.qh, w_up.scales, w_up.d_super, lo_u4, lo_d, lo_s, xn, mixed_f32,
                    mixed_q8.qs, o_d, o_s, H);
            }
        };
        if      (M == 1) launch_m(std::integral_constant<int, 1>{});
        else if (M == 2) launch_m(std::integral_constant<int, 2>{});
        else if (M == 3) launch_m(std::integral_constant<int, 3>{});
        else if (M == 4) launch_m(std::integral_constant<int, 4>{});
        else if (M == 5) launch_m(std::integral_constant<int, 5>{});
        else if (M == 6) launch_m(std::integral_constant<int, 6>{});
        else if (M == 7) launch_m(std::integral_constant<int, 7>{});
        else             launch_m(std::integral_constant<int, 8>{});
    };

    switch (w_up.fmt) {
        case WeightFormat::SQ8_G32:  dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});  break;
        case WeightFormat::SQ4A_G32: dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); break;
        case WeightFormat::SQ5A_G32: dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); break;
        case WeightFormat::SQ6_G16:  dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  break;
        case WeightFormat::SQ4H_G32: dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ4H_G32>{}); break;
        default: return false;
    }
    return true;
}

// ============================================================================
// 4. Fused HC Combine + Next Grouped RMSNorm + ActQ8 Quantize (Register-Resident!)
//    Updates res_hc[m, c, d] += inject[m, c] * sublayer_out[m, d] AND immediately
//    computes grouped RMSNorm(res_hc, next_norm_w) -> xn_f32 + xn_q8 in ONE pass!
//    Eliminates 79 kernel launches & 79 full res_hc [M, 8192] global round-trips!
// ============================================================================
template <bool FWHT, bool MoE = false>
__global__ void hc_combine_rmsnorm_q8_kernel(
    float*       __restrict__ res_hc,
    const float* __restrict__ sublayer_out,
    const float* __restrict__ inject_scaled,
    const float* __restrict__ next_norm_w,
    float*       __restrict__ xn_f32,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t M, int32_t H, int32_t hc_count, float eps)
{
    const int32_t c    = blockIdx.x; // 0..3
    const int32_t m    = blockIdx.y; // 0..M-1
    if (m >= M || c >= hc_count) return;

    const int32_t wid  = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t n_qgrp = H >> 5; // 64 for H=2048

    const float  inj   = inject_scaled[(size_t)m * hc_count + c];
    const float* y_row = sublayer_out + (size_t)m * (MoE ? 9 : 1) * H;
    float*       r_row = res_hc       + (size_t)m * (hc_count * H) + (size_t)c * H;
    const float* w_row = next_norm_w  + (size_t)c * H;
    float*       x_row = xn_f32       + (size_t)m * (hc_count * H) + (size_t)c * H;

    // 256 threads = 8 waves, H=2048 -> 8 elements/thread held in registers r_reg[8]!
    float r_reg[8];
    float sq_sum = 0.0f;
    if (H == 2048) {
        #pragma unroll
        for (int32_t it = 0; it < 8; ++it) {
            int32_t g   = it * 8 + wid;
            int32_t idx = (g << 5) + lane;
            float y = y_row[idx];
            if constexpr (MoE) {
                #pragma unroll
                for (int slot = 1; slot < 9; ++slot) y += y_row[idx + slot * 2048];
            }
            float r = fmaf(inj, y, r_row[idx]);
            r_row[idx] = r;
            r_reg[it]  = r;
            sq_sum     = fmaf(r, r, sq_sum);
        }
    } else {
        for (int32_t idx = threadIdx.x; idx < H; idx += 256) {
            float r = fmaf(inj, y_row[idx], r_row[idx]);
            r_row[idx] = r;
            sq_sum     = fmaf(r, r, sq_sum);
        }
    }

    sq_sum = hc_w32_sum(sq_sum);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = sq_sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = hc_w32_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    const int32_t base_g = m * (hc_count * n_qgrp) + c * n_qgrp;
    if (H == 2048) {
        #pragma unroll
        for (int32_t it = 0; it < 8; ++it) {
            int32_t g   = it * 8 + wid;
            int32_t idx = (g << 5) + lane;
            float v = r_reg[it] * inv_rms * w_row[idx];
            x_row[idx] = v;
            if constexpr (FWHT) v = fwht32_wave(v, lane);

            float amax  = hc_w32_max(fabsf(v));
            float sc    = amax * (1.0f / 127.0f);
            float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

            int32_t g_abs = base_g + g;
            qs[(g_abs << 5) + lane] = (int8_t)q;
            float s16  = hc_h16_sum(v);
            float s_hi = __shfl(s16, 16, 32);
            if (lane == 0) {
                d_out[g_abs]     = __float2half(sc);
                sum16_out[g_abs] = __floats2half2_rn(s16, s_hi);
            }
        }
    } else {
        for (int32_t g = wid; g < n_qgrp; g += 8) {
            int32_t idx = (g << 5) + lane;
            float v = r_row[idx] * inv_rms * w_row[idx];
            x_row[idx] = v;
            if constexpr (FWHT) v = fwht32_wave(v, lane);

            float amax  = hc_w32_max(fabsf(v));
            float sc    = amax * (1.0f / 127.0f);
            float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

            int32_t g_abs = base_g + g;
            qs[(g_abs << 5) + lane] = (int8_t)q;
            float s16  = hc_h16_sum(v);
            float s_hi = __shfl(s16, 16, 32);
            if (lane == 0) {
                d_out[g_abs]     = __float2half(sc);
                sum16_out[g_abs] = __floats2half2_rn(s16, s_hi);
            }
        }
    }
}

void launch_moe_combine(float* res, const float* partial, const float* inject, const float* norm,
                        float* xn, ActQ8 q, int M, float eps, hipStream_t stream) {
    hipLaunchKernelGGL((hc_combine_rmsnorm_q8_kernel<false, true>), dim3(4, M), dim3(256), 0, stream,
        res, partial, inject, norm, xn, q.qs, reinterpret_cast<__half*>(q.d), reinterpret_cast<__half2*>(q.sum16),
        M, 2048, 4, eps);
}

void launch_hc_combine_rmsnorm_q8(
    float* res_hc, const float* sublayer_out, const float* inject_scaled,
    const float* next_norm_w, float* xn_f32, ActQ8 xn_q8,
    int32_t M, int32_t H, int32_t hc_count, float eps, hipStream_t stream, bool fwht)
{
    if (fwht) {
        hipLaunchKernelGGL(
            (hc_combine_rmsnorm_q8_kernel<true>), dim3(hc_count, M), dim3(256), 0, stream,
            res_hc, sublayer_out, inject_scaled, next_norm_w, xn_f32,
            xn_q8.qs, reinterpret_cast<__half*>(xn_q8.d), reinterpret_cast<__half2*>(xn_q8.sum16),
            M, H, hc_count, eps);
    } else {
        hipLaunchKernelGGL(
            (hc_combine_rmsnorm_q8_kernel<false>), dim3(hc_count, M), dim3(256), 0, stream,
            res_hc, sublayer_out, inject_scaled, next_norm_w, xn_f32,
            xn_q8.qs, reinterpret_cast<__half*>(xn_q8.d), reinterpret_cast<__half2*>(xn_q8.sum16),
            M, H, hc_count, eps);
    }
}

// ============================================================================
// 4B. Standalone HC Combine: res_hc[m, c, d] += inject_scaled[m, c] * sublayer_out[m, d]
// ============================================================================
__global__ void hc_combine_kernel(
    float*       __restrict__ res_hc,
    const float* __restrict__ sublayer_out,
    const float* __restrict__ inject_scaled,
    int32_t M, int32_t H, int32_t hc_count)
{
    int32_t m = blockIdx.y;
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;

    float y = sublayer_out[(size_t)m * H + d];
    float* dst = res_hc + (size_t)m * (hc_count * H);
    const float* inj = inject_scaled + (size_t)m * hc_count;
    #pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
        if (c < hc_count) {
            dst[(size_t)c * H + d] += inj[c] * y;
        }
    }
}

void launch_hc_combine(
    float* res_hc, const float* sublayer_out, const float* inject_scaled,
    int32_t M, int32_t H, int32_t hc_count, hipStream_t stream)
{
    hipLaunchKernelGGL(hc_combine_kernel, dim3((H + 255) / 256, M), dim3(256), 0, stream,
                       res_hc, sublayer_out, inject_scaled, M, H, hc_count);
}

// ============================================================================
// 5. Fused MTP Input Prep:
//    - e_norm = RMSNorm(tok_emb[m, 2048], enorm_w[2048])
//    - h_norm = RMSNorm(h_4stream[m, 8192], hnorm_w[8192]) (full 8192 RMSNorm!)
//    - For each stream c in 0..3: eh_cat[m*4 + c] = concat(e_norm[2048], h_norm[c*2048..])
//    - Simultaneously quantizes eh_cat [4*M, 4096] -> ActQ8!
// ============================================================================
__global__ void mtp_eh_prep_kernel(
    const float* __restrict__ tok_emb,
    const float* __restrict__ h_4stream,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    float*       __restrict__ eh_cat_f32,
    int8_t*      __restrict__ qs,
    __half*      __restrict__ d_out,
    __half2*     __restrict__ sum16_out,
    int32_t M, int32_t H, int32_t hc_count, float eps)
{
    int32_t m = blockIdx.x;
    if (m >= M) return;

    const int32_t hc_dim = hc_count * H; // 8192
    const float* e_row = tok_emb   + (size_t)m * H;
    const float* h_row = h_4stream + (size_t)m * hc_dim;

    // 256 threads compute BOTH RMS denominators in parallel!
    float sq_e = 0.0f, sq_h = 0.0f;
    for (int32_t i = threadIdx.x; i < H; i += blockDim.x) {
        float v = e_row[i];
        sq_e += v * v;
    }
    for (int32_t i = threadIdx.x; i < hc_dim; i += blockDim.x) {
        float v = h_row[i];
        sq_h += v * v;
    }
    sq_e = hc_w32_sum(sq_e);
    sq_h = hc_w32_sum(sq_h);

    __shared__ float s_e[8], s_h[8];
    int32_t wid  = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    if (lane == 0) { s_e[wid] = sq_e; s_h[wid] = sq_h; }
    __syncthreads();

    if (wid == 0) {
        float te = (lane < 8) ? s_e[lane] : 0.0f;
        float th = (lane < 8) ? s_h[lane] : 0.0f;
        te = hc_w32_sum(te);
        th = hc_w32_sum(th);
        if (lane == 0) {
            s_e[0] = rsqrtf(te / (float)H + eps);
            s_h[0] = rsqrtf(th / (float)hc_dim + eps);
        }
    }
    __syncthreads();
    float inv_rms_e = s_e[0];
    float inv_rms_h = s_h[0];

    // Emit 4 rows of length 2*H (= 4096 -> 128 groups of 32)
    const int32_t out_dim  = 2 * H;
    const int32_t n_groups = out_dim >> 5;
    const int32_t half_g   = H >> 5;
    const int32_t n_warps  = blockDim.x >> 5;

    for (int32_t c = 0; c < hc_count; ++c) {
        int32_t out_row = m * hc_count + c;
        for (int32_t g = wid; g < n_groups; g += n_warps) {
            int32_t col = (g << 5) + lane;
            float v;
            if (g < half_g) {
                v = e_row[col] * inv_rms_e * enorm_w[col];
            } else {
                int32_t idx = c * H + (col - H);
                v = h_row[idx] * inv_rms_h * hnorm_w[idx];
            }
            if (eh_cat_f32) eh_cat_f32[(size_t)out_row * out_dim + col] = v;

            float amax  = hc_w32_max(fabsf(v));
            float sc    = amax * (1.0f / 127.0f);
            float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));

            int32_t g_abs = out_row * n_groups + g;
            qs[(g_abs << 5) + lane] = (int8_t)q;
            float s16  = hc_h16_sum(v);
            float s_hi = __shfl(s16, 16, 32);
            if (lane == 0) {
                d_out[g_abs]     = __float2half(sc);
                sum16_out[g_abs] = __floats2half2_rn(s16, s_hi);
            }
        }
    }
}

void launch_mtp_eh_prep(
    const float* tok_emb, const float* h_4stream,
    const float* enorm_w, const float* hnorm_w,
    float* eh_cat_f32, ActQ8 eh_cat_q8,
    int32_t M, int32_t H, int32_t hc_count, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        mtp_eh_prep_kernel, dim3(M), dim3(256), 0, stream,
        tok_emb, h_4stream, enorm_w, hnorm_w, eh_cat_f32,
        eh_cat_q8.qs, reinterpret_cast<__half*>(eh_cat_q8.d), reinterpret_cast<__half2*>(eh_cat_q8.sum16),
        M, H, hc_count, eps);
}

} // namespace strix
