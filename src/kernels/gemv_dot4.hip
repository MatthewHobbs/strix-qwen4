#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <type_traits>

namespace strix {

__device__ __forceinline__ float w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float w16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

// ============================================================================
// Half-Wave (16 lanes/row, 2 rows/Wave32, 512B coalesced uint4) SQ8 K=256 GEMV
//   Eliminates 8B uint2 loads on hc_up / output_hc_up / mtp.hc_head_up (2.6x faster!)
// ============================================================================
template <int M_BATCH>
__global__ void gemv_sq8_k256_hw_kernel(
    const uint4*  __restrict__ w_qs,
    const __half* __restrict__ w_sc,
    const uint4*  __restrict__ x_qs_u4,
    const __half* __restrict__ x_d,
    float*        __restrict__ Y,
    int32_t N, int32_t m_offset, int32_t m_active,
    float scale_out, bool accumulate)
{
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t row = tid >> 4;
    if (row >= N) return;
    const int32_t sub = tid & 15; // 16 uint4s = 256 bytes = full row!
    const int32_t g   = sub >> 1; // 8 groups of 32

    uint4 w   = w_qs[(size_t)row * 16 + sub];
    float wsc = __half2float(w_sc[(size_t)row * 8 + g]);

    float acc[M_BATCH];
    #pragma unroll
    for (int t = 0; t < M_BATCH; t += 2) {
        int32_t mt0 = m_offset + t;
        uint4   xa  = x_qs_u4[(size_t)mt0 * 16 + sub];
        __half  hda = x_d[(size_t)mt0 * 8 + g];

        uint4  xb;
        __half hdb;
        if (t + 1 < M_BATCH) {
            int32_t mt1 = m_offset + t + 1;
            xb  = x_qs_u4[(size_t)mt1 * 16 + sub];
            hdb = x_d[(size_t)mt1 * 8 + g];
        }

        int32_t da = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)xa.x, 0,  false);
        da = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)xa.y, da, false);
        da = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)xa.z, da, false);
        da = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)xa.w, da, false);
        acc[t] = (float)da * (wsc * __half2float(hda));

        if (t + 1 < M_BATCH) {
            int32_t db = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)xb.x, 0,  false);
            db = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)xb.y, db, false);
            db = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)xb.z, db, false);
            db = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)xb.w, db, false);
            acc[t + 1] = (float)db * (wsc * __half2float(hdb));
        }
    }

    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = w16_sum(acc[t]);
    if (sub == 0) {
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            if (t < m_active) {
                float val = acc[t] * scale_out;
                size_t idx = (size_t)(m_offset + t) * N + row;
                if (accumulate) Y[idx] += val;
                else            Y[idx]  = val;
            }
        }
    }
}

// ============================================================================
// High-Throughput 128-bit Coalesced Wave32 v_dot4_i32_iu8 GEMV
// ============================================================================
//  - SQ8_G32: 2 lanes/group (idx = lane + ..., g = idx>>1) + power-of-2 channel
//    swizzle to eliminate 2KB/4KB/8KB LPDDR5X/MALL bank camping on gfx1151!
//  - SQ4A/SQ5A/SQ6: 1 lane/group + power-of-2 channel swizzle!
//  - WAVES_PER_ROW in {1, 2, 4}: split-K with zero atomics (235 GB/s peak!).
// ============================================================================
template <WeightFormat FMT, int M_BATCH, int WAVES_PER_ROW, bool Dictionary = false>
__global__ void gemv_dot4_g1_kernel(
    const void*     __restrict__ w_qs,
    const void*     __restrict__ w_qh,
    const void*     __restrict__ w_sc,
    const void*     __restrict__ w_ds,
    const uint4*    __restrict__ x_qs_u4,  // [M, K/16] (2 uint4 per group of 32!)
    const __half*   __restrict__ x_d,      // [M, K/32]
    const __half2*  __restrict__ x_sum16,  // [M, K/32]
    float*          __restrict__ Y,        // [M, N]
    int32_t N, int32_t K, int32_t m_offset, int32_t m_active,
    float scale_out, bool accumulate)
{
    const int32_t lane    = threadIdx.x & 31;
    const int32_t wid     = threadIdx.x >> 5;
    const int32_t n_waves = blockDim.x >> 5;

    int32_t row, lane_start, lane_step;
    if constexpr (WAVES_PER_ROW == 1) {
        row        = blockIdx.x * n_waves + wid;
        lane_start = lane;
        lane_step  = 32;
    } else {
        row        = blockIdx.x;
        lane_start = wid * 32 + lane;
        lane_step  = WAVES_PER_ROW * 32;
    }
    if (row >= N) return;

    const int32_t n_groups    = K >> 5;
    const int32_t n_sb        = K >> 8;
    const int32_t x_u4_stride = K >> 4; // 2 uint4 per 32-elem group

    float acc[M_BATCH];
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = 0.0f;

    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4*  w_row = reinterpret_cast<const uint4*>(w_qs) + (size_t)row * x_u4_stride;
        const __half* s_row = reinterpret_cast<const __half*>(w_sc) + (size_t)row * n_groups;

        auto get_scale = [&](int g) __attribute__((always_inline)) {
            if constexpr (!Dictionary) return __half2float(s_row[g]);
            const int idx = row * n_groups + g;
            const uint8_t* codes = static_cast<const uint8_t*>(w_qh);
            unsigned hi = codes[N * n_groups + idx / 4];
            unsigned id = codes[idx] | (((hi >> (2 * (idx & 3))) & 3u) << 8);
            return __half2float(static_cast<const __half*>(w_ds)[id]);
        };

        // Zero-branch power-of-2 channel swizzle (breaks 2KB/4KB/8KB DRAM/MALL bank camping!)
        const bool    pow2_u4 = (x_u4_stride & (x_u4_stride - 1)) == 0;
        const int32_t swz     = pow2_u4 ? (((row & 7) << 5) & (x_u4_stride - 1)) : 0;
        const int32_t smask   = pow2_u4 ? (x_u4_stride - 1) : 0x7FFFFFFF;

        auto body_sq8 = [&](int32_t i) __attribute__((always_inline)) {
            int32_t idx = (i + swz) & smask;
            uint4   w   = w_row[idx];
            int32_t g   = idx >> 1;
            float   wsc = get_scale(g);

            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                int32_t mt0 = m_offset + t;
                uint4   xa  = x_qs_u4[(size_t)mt0 * x_u4_stride + idx];
                __half  hda = x_d[(size_t)mt0 * n_groups + g];

                uint4  xb;
                __half hdb;
                if (t + 1 < M_BATCH) {
                    int32_t mt1 = m_offset + t + 1;
                    xb  = x_qs_u4[(size_t)mt1 * x_u4_stride + idx];
                    hdb = x_d[(size_t)mt1 * n_groups + g];
                }

                int32_t da = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)xa.x, 0,  false);
                da = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)xa.y, da, false);
                da = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)xa.z, da, false);
                da = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)xa.w, da, false);
                acc[t] = fmaf((float)da, wsc * __half2float(hda), acc[t]);

                if (t + 1 < M_BATCH) {
                    int32_t db = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)xb.x, 0,  false);
                    db = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)xb.y, db, false);
                    db = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)xb.z, db, false);
                    db = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)xb.w, db, false);
                    acc[t + 1] = fmaf((float)db, wsc * __half2float(hdb), acc[t + 1]);
                }
            }
        };

        // 2x unrolled weight prefetch keeps 2x 512B loads in flight per wave (235 GB/s!)
        if constexpr (M_BATCH <= 4) {
            int32_t i = lane_start;
            for (; i + lane_step < x_u4_stride; i += lane_step * 2) {
                int32_t i0   = (i + swz) & smask;
                int32_t i1   = (i + lane_step + swz) & smask;
                uint4   w0   = w_row[i0];
                uint4   w1   = w_row[i1];
                int32_t g0   = i0 >> 1;
                int32_t g1   = i1 >> 1;
                float   wsc0 = get_scale(g0);
                float   wsc1 = get_scale(g1);

                #pragma unroll
                for (int t = 0; t < M_BATCH; ++t) {
                    int32_t mt = m_offset + t;
                    uint4 x0 = x_qs_u4[(size_t)mt * x_u4_stride + i0];
                    uint4 x1 = x_qs_u4[(size_t)mt * x_u4_stride + i1];
                    __half hd0 = x_d[(size_t)mt * n_groups + g0];
                    __half hd1 = x_d[(size_t)mt * n_groups + g1];

                    int32_t d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.x, true, (int32_t)x0.x, 0,  false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.y, true, (int32_t)x0.y, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.z, true, (int32_t)x0.z, d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.w, true, (int32_t)x0.w, d0, false);
                    acc[t] = fmaf((float)d0, wsc0 * __half2float(hd0), acc[t]);

                    int32_t d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.x, true, (int32_t)x1.x, 0,  false);
                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.y, true, (int32_t)x1.y, d1, false);
                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.z, true, (int32_t)x1.z, d1, false);
                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.w, true, (int32_t)x1.w, d1, false);
                    acc[t] = fmaf((float)d1, wsc1 * __half2float(hd1), acc[t]);
                }
            }
            if (i < x_u4_stride) body_sq8(i);
        } else {
            for (int32_t i = lane_start; i < x_u4_stride; i += lane_step) {
                body_sq8(i);
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ4A_G32) {
        const uint4*   w_row  = reinterpret_cast<const uint4*>(w_qs) + (size_t)row * n_groups;
        const uint4*   sb_row = reinterpret_cast<const uint4*>(w_sc) + (size_t)row * n_sb;
        const bool     pow2_g = (n_groups & (n_groups - 1)) == 0;
        const int32_t  g_swz  = pow2_g ? (((row & 7) << 5) & (n_groups - 1)) : 0;
        const int32_t  g_mask = pow2_g ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lane_start; gi < n_groups; gi += lane_step) {
            int32_t g = (gi + g_swz) & g_mask;
            uint4 w = w_row[g];
            uint32_t u0 =  w.x       & 0x0F0F0F0Fu, u1 = (w.x >> 4) & 0x0F0F0F0Fu;
            uint32_t u2 =  w.y       & 0x0F0F0F0Fu, u3 = (w.y >> 4) & 0x0F0F0F0Fu;
            uint32_t u4 =  w.z       & 0x0F0F0F0Fu, u5 = (w.z >> 4) & 0x0F0F0F0Fu;
            uint32_t u6 =  w.w       & 0x0F0F0F0Fu, u7 = (w.w >> 4) & 0x0F0F0F0Fu;
            float2 sm = load_unpack_k4_scale_w8(&sb_row[g >> 3], g & 7);

            // Process 2 tokens in lockstep so both activation global loads overlap in flight!
            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                int32_t mt0 = m_offset + t;
                uint4 x0a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 0];
                uint4 x1a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 1];
                __half  hda = x_d[(size_t)mt0 * n_groups + g];
                __half2 hsa = x_sum16[(size_t)mt0 * n_groups + g];

                uint4 x0b, x1b;
                __half hdb;
                __half2 hsb;
                if (t + 1 < M_BATCH) {
                    int32_t mt1 = m_offset + t + 1;
                    x0b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 0];
                    x1b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 1];
                    hdb = x_d[(size_t)mt1 * n_groups + g];
                    hsb = x_sum16[(size_t)mt1 * n_groups + g];
                }

                int32_t da = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0a.x, 0,  false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0a.y, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0a.z, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0a.w, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1a.x, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1a.y, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1a.z, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1a.w, da, false);
                float2 s16a = __half22float2(hsa);
                acc[t] = fmaf((float)da, sm.x * __half2float(hda), fmaf(-sm.y, s16a.x + s16a.y, acc[t]));

                if (t + 1 < M_BATCH) {
                    int32_t db = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0b.x, 0,  false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0b.y, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0b.z, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0b.w, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1b.x, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1b.y, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1b.z, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1b.w, db, false);
                    float2 s16b = __half22float2(hsb);
                    acc[t + 1] = fmaf((float)db, sm.x * __half2float(hdb), fmaf(-sm.y, s16b.x + s16b.y, acc[t + 1]));
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        const uint4*    ql_row = reinterpret_cast<const uint4*>(w_qs)    + (size_t)row * n_groups;
        const uint32_t* qh_row = reinterpret_cast<const uint32_t*>(w_qh) + (size_t)row * n_groups;
        const uint4*    sb_row = reinterpret_cast<const uint4*>(w_sc)    + (size_t)row * n_sb;
        const bool      pow2_g = (n_groups & (n_groups - 1)) == 0;
        const int32_t   g_swz  = pow2_g ? (((row & 7) << 5) & (n_groups - 1)) : 0;
        const int32_t   g_mask = pow2_g ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lane_start; gi < n_groups; gi += lane_step) {
            int32_t g = (gi + g_swz) & g_mask;
            uint4    w   = ql_row[g];
            uint32_t h32 = qh_row[g];
            uint32_t u0 = ( w.x       & 0x0F0F0F0Fu) | ((((h32 >>  0) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((((h32 >>  4) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u2 = ( w.y       & 0x0F0F0F0Fu) | ((((h32 >>  8) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 12) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u4 = ( w.z       & 0x0F0F0F0Fu) | ((((h32 >> 16) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 20) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u6 = ( w.w       & 0x0F0F0F0Fu) | ((((h32 >> 24) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((((h32 >> 28) & 0xFu) * 0x02040810u) & 0x10101010u);
            float2 sm = load_unpack_k4_scale_w8(&sb_row[g >> 3], g & 7);

            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                int32_t mt0 = m_offset + t;
                uint4 x0a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 0];
                uint4 x1a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 1];
                __half  hda = x_d[(size_t)mt0 * n_groups + g];
                __half2 hsa = x_sum16[(size_t)mt0 * n_groups + g];

                uint4 x0b, x1b;
                __half hdb;
                __half2 hsb;
                if (t + 1 < M_BATCH) {
                    int32_t mt1 = m_offset + t + 1;
                    x0b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 0];
                    x1b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 1];
                    hdb = x_d[(size_t)mt1 * n_groups + g];
                    hsb = x_sum16[(size_t)mt1 * n_groups + g];
                }

                int32_t da = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0a.x, 0,  false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0a.y, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0a.z, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0a.w, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1a.x, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1a.y, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1a.z, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1a.w, da, false);
                float2 s16a = __half22float2(hsa);
                acc[t] = fmaf((float)da, sm.x * __half2float(hda), fmaf(-sm.y, s16a.x + s16a.y, acc[t]));

                if (t + 1 < M_BATCH) {
                    int32_t db = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0b.x, 0,  false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0b.y, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0b.z, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0b.w, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1b.x, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1b.y, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1b.z, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1b.w, db, false);
                    float2 s16b = __half22float2(hsb);
                    acc[t + 1] = fmaf((float)db, sm.x * __half2float(hdb), fmaf(-sm.y, s16b.x + s16b.y, acc[t + 1]));
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        const uint4*    ql_row = reinterpret_cast<const uint4*>(w_qs)    + (size_t)row * n_groups;
        const uint2*    qh_row = reinterpret_cast<const uint2*>(w_qh)    + (size_t)row * n_groups;
        const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w_sc) + (size_t)row * n_groups;
        const __half*   ds_row = reinterpret_cast<const __half*>(w_ds)   + (size_t)row * n_sb;
        const bool      pow2_g = (n_groups & (n_groups - 1)) == 0;
        const int32_t   g_swz  = pow2_g ? (((row & 7) << 5) & (n_groups - 1)) : 0;
        const int32_t   g_mask = pow2_g ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lane_start; gi < n_groups; gi += lane_step) {
            int32_t g = (gi + g_swz) & g_mask;
            uint4 w  = ql_row[g];
            uint2 h2 = qh_row[g];
            uint32_t u0 = ( w.x       & 0x0F0F0F0Fu) | ((h2.x & 0x03030303u) << 4);
            uint32_t u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0x0C0C0C0Cu) << 2);
            uint32_t u2 = ( w.y       & 0x0F0F0F0Fu) |  (h2.x & 0x30303030u);
            uint32_t u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0xC0C0C0C0u) >> 2);
            uint32_t u4 = ( w.z       & 0x0F0F0F0Fu) | ((h2.y & 0x03030303u) << 4);
            uint32_t u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0x0C0C0C0Cu) << 2);
            uint32_t u6 = ( w.w       & 0x0F0F0F0Fu) |  (h2.y & 0x30303030u);
            uint32_t u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0xC0C0C0C0u) >> 2);
            float2 sc = unpack_k6_scale(sc_row[g], ds_row[g >> 3]);

            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                int32_t mt0 = m_offset + t;
                uint4 x0a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 0];
                uint4 x1a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 1];
                __half  hda = x_d[(size_t)mt0 * n_groups + g];
                __half2 hsa = x_sum16[(size_t)mt0 * n_groups + g];

                uint4 x0b, x1b;
                __half hdb;
                __half2 hsb;
                if (t + 1 < M_BATCH) {
                    int32_t mt1 = m_offset + t + 1;
                    x0b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 0];
                    x1b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 1];
                    hdb = x_d[(size_t)mt1 * n_groups + g];
                    hsb = x_sum16[(size_t)mt1 * n_groups + g];
                }

                int32_t d0a = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0a.x, 0,   false);
                d0a = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0a.y, d0a, false);
                d0a = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0a.z, d0a, false);
                d0a = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0a.w, d0a, false);
                int32_t d1a = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1a.x, 0,   false);
                d1a = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1a.y, d1a, false);
                d1a = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1a.z, d1a, false);
                d1a = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1a.w, d1a, false);
                float  xda  = __half2float(hda);
                float2 s16a = __half22float2(hsa);
                acc[t] = fmaf((float)d0a, sc.x * xda, fmaf(-32.0f * sc.x, s16a.x, acc[t]));
                acc[t] = fmaf((float)d1a, sc.y * xda, fmaf(-32.0f * sc.y, s16a.y, acc[t]));

                if (t + 1 < M_BATCH) {
                    int32_t d0b = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0b.x, 0,   false);
                    d0b = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0b.y, d0b, false);
                    d0b = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0b.z, d0b, false);
                    d0b = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0b.w, d0b, false);
                    int32_t d1b = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1b.x, 0,   false);
                    d1b = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1b.y, d1b, false);
                    d1b = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1b.z, d1b, false);
                    d1b = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1b.w, d1b, false);
                    float  xdb  = __half2float(hdb);
                    float2 s16b = __half22float2(hsb);
                    acc[t + 1] = fmaf((float)d0b, sc.x * xdb, fmaf(-32.0f * sc.x, s16b.x, acc[t + 1]));
                    acc[t + 1] = fmaf((float)d1b, sc.y * xdb, fmaf(-32.0f * sc.y, s16b.y, acc[t + 1]));
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ4H_G32) {
        const uint4*  w_row  = reinterpret_cast<const uint4*>(w_qs)  + (size_t)row * n_groups;
        const __half* s_row  = reinterpret_cast<const __half*>(w_sc) + (size_t)row * n_groups;
        const bool    pow2_g = (n_groups & (n_groups - 1)) == 0;
        const int32_t g_swz  = pow2_g ? (((row & 7) << 5) & (n_groups - 1)) : 0;
        const int32_t g_mask = pow2_g ? (n_groups - 1) : 0x7FFFFFFF;

        for (int32_t gi = lane_start; gi < n_groups; gi += lane_step) {
            int32_t g = (gi + g_swz) & g_mask;
            uint4 w = w_row[g];
            int32_t u0 = decode_higgs4_x4(w.x),       u1 = decode_higgs4_x4(w.x >> 4);
            int32_t u2 = decode_higgs4_x4(w.y),       u3 = decode_higgs4_x4(w.y >> 4);
            int32_t u4 = decode_higgs4_x4(w.z),       u5 = decode_higgs4_x4(w.z >> 4);
            int32_t u6 = decode_higgs4_x4(w.w),       u7 = decode_higgs4_x4(w.w >> 4);
            float wsc = __half2float(s_row[g]);

            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                int32_t mt0 = m_offset + t;
                uint4 x0a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 0];
                uint4 x1a = x_qs_u4[(size_t)mt0 * x_u4_stride + g * 2 + 1];
                __half hda = x_d[(size_t)mt0 * n_groups + g];

                uint4 x0b, x1b; __half hdb;
                if (t + 1 < M_BATCH) {
                    int32_t mt1 = m_offset + t + 1;
                    x0b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 0];
                    x1b = x_qs_u4[(size_t)mt1 * x_u4_stride + g * 2 + 1];
                    hdb = x_d[(size_t)mt1 * n_groups + g];
                }

                int32_t da = __builtin_amdgcn_sudot4(true, u0, true, (int32_t)x0a.x, 0,  false);
                da = __builtin_amdgcn_sudot4(true, u1, true, (int32_t)x0a.y, da, false);
                da = __builtin_amdgcn_sudot4(true, u2, true, (int32_t)x0a.z, da, false);
                da = __builtin_amdgcn_sudot4(true, u3, true, (int32_t)x0a.w, da, false);
                da = __builtin_amdgcn_sudot4(true, u4, true, (int32_t)x1a.x, da, false);
                da = __builtin_amdgcn_sudot4(true, u5, true, (int32_t)x1a.y, da, false);
                da = __builtin_amdgcn_sudot4(true, u6, true, (int32_t)x1a.z, da, false);
                da = __builtin_amdgcn_sudot4(true, u7, true, (int32_t)x1a.w, da, false);
                acc[t] = fmaf((float)da, wsc * __half2float(hda), acc[t]);

                if (t + 1 < M_BATCH) {
                    int32_t db = __builtin_amdgcn_sudot4(true, u0, true, (int32_t)x0b.x, 0,  false);
                    db = __builtin_amdgcn_sudot4(true, u1, true, (int32_t)x0b.y, db, false);
                    db = __builtin_amdgcn_sudot4(true, u2, true, (int32_t)x0b.z, db, false);
                    db = __builtin_amdgcn_sudot4(true, u3, true, (int32_t)x0b.w, db, false);
                    db = __builtin_amdgcn_sudot4(true, u4, true, (int32_t)x1b.x, db, false);
                    db = __builtin_amdgcn_sudot4(true, u5, true, (int32_t)x1b.y, db, false);
                    db = __builtin_amdgcn_sudot4(true, u6, true, (int32_t)x1b.z, db, false);
                    db = __builtin_amdgcn_sudot4(true, u7, true, (int32_t)x1b.w, db, false);
                    acc[t + 1] = fmaf((float)db, wsc * __half2float(hdb), acc[t + 1]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = w32_sum(acc[t]);

    if constexpr (WAVES_PER_ROW == 1) {
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                if (t < m_active) {
                    float val = acc[t] * scale_out;
                    size_t idx = (size_t)(m_offset + t) * N + row;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    } else {
        __shared__ float s_part[WAVES_PER_ROW][M_BATCH];
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) s_part[wid][t] = acc[t];
        }
        __syncthreads();
        if (wid == 0 && lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                if (t < m_active) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WAVES_PER_ROW; ++w) sum += s_part[w][t];
                    float val = sum * scale_out;
                    size_t idx = (size_t)(m_offset + t) * N + row;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    }
}

// ============================================================================
// Short-K (K = 256 or K = 512 for sub-byte) Wave32 v_dot4 GEMV (4 lanes/group)
// ============================================================================
template <WeightFormat FMT, int M_BATCH>
__global__ void gemv_dot4_g4_kernel(
    const void*     __restrict__ w_qs,
    const void*     __restrict__ w_qh,
    const void*     __restrict__ w_sc,
    const void*     __restrict__ w_ds,
    const int32_t*  __restrict__ x_qs_i32,
    const __half*   __restrict__ x_d,
    const __half2*  __restrict__ x_sum16,
    float*          __restrict__ Y,
    int32_t N, int32_t K, int32_t m_offset, int32_t m_active,
    float scale_out, bool accumulate)
{
    const int32_t lane    = threadIdx.x & 31;
    const int32_t wid     = threadIdx.x >> 5;
    const int32_t n_waves = blockDim.x >> 5;
    const int32_t row     = blockIdx.x * n_waves + wid;
    if (row >= N) return;

    const int32_t n_groups = K >> 5;
    const int32_t n_sb     = K >> 8;
    const int32_t sub      = lane & 3;
    const int32_t g_init   = lane >> 2;
    const int32_t x_row_i32_stride = K >> 2;

    float acc[M_BATCH];
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = 0.0f;

    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const int32_t* w_row = reinterpret_cast<const int32_t*>(w_qs) + (size_t)row * (K >> 2);
        const __half*  s_row = reinterpret_cast<const __half*>(w_sc)  + (size_t)row * n_groups;
        for (int32_t g = g_init; g < n_groups; g += 8) {
            uint2 wv = *reinterpret_cast<const uint2*>(w_row + g * 8 + sub * 2);
            float wsc = __half2float(s_row[g]);
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                int32_t mt = (t < m_active) ? (m_offset + t) : m_offset;
                uint2 xv = *reinterpret_cast<const uint2*>(x_qs_i32 + (size_t)mt * x_row_i32_stride + g * 8 + sub * 2);
                int32_t dot = __builtin_amdgcn_sudot4(true, (int32_t)wv.x, true, (int32_t)xv.x, 0, false);
                dot = __builtin_amdgcn_sudot4(true, (int32_t)wv.y, true, (int32_t)xv.y, dot, false);
                acc[t] = fmaf((float)dot, wsc * __half2float(x_d[(size_t)mt * n_groups + g]), acc[t]);
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ4A_G32) {
        const uint32_t* w_row  = reinterpret_cast<const uint32_t*>(w_qs) + (size_t)row * (K >> 3);
        const uint4*    sb_row = reinterpret_cast<const uint4*>(w_sc)    + (size_t)row * n_sb;
        for (int32_t g = g_init; g < n_groups; g += 8) {
            uint32_t w = w_row[g * 4 + sub];
            uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
            float2 sm = unpack_k4_scale(sb_row[g >> 3], g & 7);
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                int32_t mt = (t < m_active) ? (m_offset + t) : m_offset;
                uint2 xv = *reinterpret_cast<const uint2*>(x_qs_i32 + (size_t)mt * x_row_i32_stride + g * 8 + sub * 2);
                int32_t dot = __builtin_amdgcn_sudot4(false, (int32_t)lo, true, (int32_t)xv.x, 0, false);
                dot = __builtin_amdgcn_sudot4(false, (int32_t)hi, true, (int32_t)xv.y, dot, false);
                acc[t] = fmaf((float)dot, sm.x * __half2float(x_d[(size_t)mt * n_groups + g]), acc[t]);
                if (sub == 0) {
                    float2 s16 = __half22float2(x_sum16[(size_t)mt * n_groups + g]);
                    acc[t] -= sm.y * (s16.x + s16.y);
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        const uint32_t* ql_row = reinterpret_cast<const uint32_t*>(w_qs) + (size_t)row * (K >> 3);
        const uint32_t* qh_row = reinterpret_cast<const uint32_t*>(w_qh) + (size_t)row * n_groups;
        const uint4*    sb_row = reinterpret_cast<const uint4*>(w_sc)    + (size_t)row * n_sb;
        const uint32_t  hshift = (uint32_t)(sub * 8);
        for (int32_t g = g_init; g < n_groups; g += 8) {
            uint32_t w = ql_row[g * 4 + sub], h32 = qh_row[g];
            uint32_t lo = (w & 0x0F0F0F0Fu) | ((((h32 >> hshift) & 0xFu) * 0x02040810u) & 0x10101010u);
            uint32_t hi = ((w >> 4) & 0x0F0F0F0Fu) | ((((h32 >> (hshift + 4)) & 0xFu) * 0x02040810u) & 0x10101010u);
            float2 sm = unpack_k4_scale(sb_row[g >> 3], g & 7);
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                int32_t mt = (t < m_active) ? (m_offset + t) : m_offset;
                uint2 xv = *reinterpret_cast<const uint2*>(x_qs_i32 + (size_t)mt * x_row_i32_stride + g * 8 + sub * 2);
                int32_t dot = __builtin_amdgcn_sudot4(false, (int32_t)lo, true, (int32_t)xv.x, 0, false);
                dot = __builtin_amdgcn_sudot4(false, (int32_t)hi, true, (int32_t)xv.y, dot, false);
                acc[t] = fmaf((float)dot, sm.x * __half2float(x_d[(size_t)mt * n_groups + g]), acc[t]);
                if (sub == 0) {
                    float2 s16 = __half22float2(x_sum16[(size_t)mt * n_groups + g]);
                    acc[t] -= sm.y * (s16.x + s16.y);
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        const uint32_t* ql_row = reinterpret_cast<const uint32_t*>(w_qs) + (size_t)row * (K >> 3);
        const uint32_t* qh_row = reinterpret_cast<const uint32_t*>(w_qh) + (size_t)row * (K >> 4);
        const int8_t*   sc_row = reinterpret_cast<const int8_t*>(w_sc)   + (size_t)row * (K >> 4);
        const __half*   ds_row = reinterpret_cast<const __half*>(w_ds)   + (size_t)row * n_sb;
        const int32_t half_g = sub >> 1, pair = sub & 1;
        for (int32_t g = g_init; g < n_groups; g += 8) {
            uint32_t w = ql_row[g * 4 + sub], hw = qh_row[g * 2 + half_g];
            uint32_t lo = (pair == 0) ? ((w & 0x0F0F0F0Fu) | ((hw & 0x03030303u) << 4))
                                      : ((w & 0x0F0F0F0Fu) |  (hw & 0x30303030u));
            uint32_t hi = (pair == 0) ? (((w >> 4) & 0x0F0F0F0Fu) | ((hw & 0x0C0C0C0Cu) << 2))
                                      : (((w >> 4) & 0x0F0F0F0Fu) | ((hw & 0xC0C0C0C0u) >> 2));
            float sc = __half2float(ds_row[g >> 3]) * (float)sc_row[g * 2 + half_g];
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                int32_t mt = (t < m_active) ? (m_offset + t) : m_offset;
                uint2 xv = *reinterpret_cast<const uint2*>(x_qs_i32 + (size_t)mt * x_row_i32_stride + g * 8 + sub * 2);
                int32_t dot = __builtin_amdgcn_sudot4(false, (int32_t)lo, true, (int32_t)xv.x, 0, false);
                dot = __builtin_amdgcn_sudot4(false, (int32_t)hi, true, (int32_t)xv.y, dot, false);
                acc[t] = fmaf((float)dot, sc * __half2float(x_d[(size_t)mt * n_groups + g]), acc[t]);
                if (pair == 0) {
                    float2 s16 = __half22float2(x_sum16[(size_t)mt * n_groups + g]);
                    acc[t] -= 32.0f * sc * ((half_g == 0) ? s16.x : s16.y);
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ4H_G32) {
        const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w_qs) + (size_t)row * (K >> 3);
        const __half*   s_row = reinterpret_cast<const __half*>(w_sc)   + (size_t)row * n_groups;
        for (int32_t g = g_init; g < n_groups; g += 8) {
            uint32_t w = w_row[g * 4 + sub];
            int32_t lo = decode_higgs4_x4(w), hi = decode_higgs4_x4(w >> 4);
            float wsc = __half2float(s_row[g]);
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                int32_t mt = (t < m_active) ? (m_offset + t) : m_offset;
                uint2 xv = *reinterpret_cast<const uint2*>(x_qs_i32 + (size_t)mt * x_row_i32_stride + g * 8 + sub * 2);
                int32_t dot = __builtin_amdgcn_sudot4(true, lo, true, (int32_t)xv.x, 0, false);
                dot = __builtin_amdgcn_sudot4(true, hi, true, (int32_t)xv.y, dot, false);
                acc[t] = fmaf((float)dot, wsc * __half2float(x_d[(size_t)mt * n_groups + g]), acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = w32_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            if (t < m_active) {
                float val = acc[t] * scale_out;
                size_t idx = (size_t)(m_offset + t) * N + row;
                if (accumulate) Y[idx] += val;
                else            Y[idx]  = val;
            }
        }
    }
}

// ============================================================================
// Vectorized F16 / F32 GEMV (128-bit uint4 = 8 F16 weights per lane + Split-K!)
// ============================================================================
template <typename WType, int M_BATCH, int WAVES_PER_ROW>
__global__ void gemv_fp_kernel(
    const WType* __restrict__ W,
    const float* __restrict__ X,
    float*       __restrict__ Y,
    int32_t N, int32_t K, int32_t m_offset, int32_t m_active,
    float scale_out, bool accumulate)
{
    int32_t wid  = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t row, k_init, k_step;
    if constexpr (WAVES_PER_ROW == 1) {
        row    = blockIdx.x * (blockDim.x >> 5) + wid;
        k_init = lane;
        k_step = 32;
    } else {
        row    = blockIdx.x;
        k_init = wid * 32 + lane;
        k_step = WAVES_PER_ROW * 32;
    }
    if (row >= N) return;

    const WType* w_row = W + (size_t)row * K;
    float acc[M_BATCH];
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = 0.0f;

    if constexpr (sizeof(WType) == 2) {
        for (int32_t k = k_init * 8; k < K; k += k_step * 8) {
            uint4 h8 = *reinterpret_cast<const uint4*>(w_row + k);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                int32_t mt0 = m_offset + t;
                float4 x0a = *reinterpret_cast<const float4*>(X + (size_t)mt0 * K + k);
                float4 x1a = *reinterpret_cast<const float4*>(X + (size_t)mt0 * K + k + 4);
                float4 x0b, x1b;
                if (t + 1 < M_BATCH) {
                    int32_t mt1 = m_offset + t + 1;
                    x0b = *reinterpret_cast<const float4*>(X + (size_t)mt1 * K + k);
                    x1b = *reinterpret_cast<const float4*>(X + (size_t)mt1 * K + k + 4);
                }
                float d0 = fmaf(f0.x, x0a.x, fmaf(f0.y, x0a.y, fmaf(f1.x, x0a.z, fmaf(f1.y, x0a.w,
                           fmaf(f2.x, x1a.x, fmaf(f2.y, x1a.y, fmaf(f3.x, x1a.z, f3.y * x1a.w)))))));
                acc[t] += d0;
                if (t + 1 < M_BATCH) {
                    float d1 = fmaf(f0.x, x0b.x, fmaf(f0.y, x0b.y, fmaf(f1.x, x0b.z, fmaf(f1.y, x0b.w,
                               fmaf(f2.x, x1b.x, fmaf(f2.y, x1b.y, fmaf(f3.x, x1b.z, f3.y * x1b.w)))))));
                    acc[t + 1] += d1;
                }
            }
        }
    } else {
        for (int32_t k = k_init * 4; k < K; k += k_step * 4) {
            float4 wv = *reinterpret_cast<const float4*>(w_row + k);
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                int32_t mt = m_offset + t;
                float4 xv = *reinterpret_cast<const float4*>(X + (size_t)mt * K + k);
                float d0 = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
                acc[t] += d0;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = w32_sum(acc[t]);
    if constexpr (WAVES_PER_ROW == 1) {
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                if (t < m_active) {
                    float val = acc[t] * scale_out;
                    size_t idx = (size_t)(m_offset + t) * N + row;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    } else {
        __shared__ float s_part[WAVES_PER_ROW][M_BATCH];
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) s_part[wid][t] = acc[t];
        }
        __syncthreads();
        if (wid == 0 && lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                if (t < m_active) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WAVES_PER_ROW; ++w) sum += s_part[w][t];
                    float val = sum * scale_out;
                    size_t idx = (size_t)(m_offset + t) * N + row;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    }
}

template <WeightFormat FMT>
static void dispatch_gemv_fmt(
    const void* w_qs, const void* w_qh, const void* w_sc, const void* w_ds,
    const ActQ8& X_q8, float* Y, int32_t N, int32_t K, int32_t M,
    float scale_out, bool accumulate, hipStream_t stream)
{
    const auto* x_u4  = reinterpret_cast<const uint4*>(X_q8.qs);
    const auto* x_i32 = reinterpret_cast<const int32_t*>(X_q8.qs);
    const auto* x_d   = reinterpret_cast<const __half*>(X_q8.d);
    const auto* x_s   = reinterpret_cast<const __half2*>(X_q8.sum16);

    const bool use_hw_k256 = (FMT == WeightFormat::SQ8_G32) && (K == 256);
    const bool use_g1      = (FMT == WeightFormat::SQ8_G32) ? (K >= 512) : (K >= 1024);
    const bool split_k4    = use_g1 && ((N <= 320 && K >= 4096) || (N <= 128 && K >= 2048));
    // WPR=2 (1 row/block, 2 waves = 1024B burst) + channel swizzle hits 218-235 GB/s on K>=2048!
    const bool split_k2    = use_g1 && !split_k4 && (
        (FMT == WeightFormat::SQ8_G32 && K >= 2048 && N <= 32768) ||
        (FMT != WeightFormat::SQ8_G32 && ((K >= 4096 && N <= 32768) || (N <= 512 && K >= 2048)))
    );

    // Single-pass M_BATCH up to 8 (eliminates 2x weight DRAM re-reads on DFlash2 B=7/8 draft & verify!)
    for (int32_t m_off = 0; m_off < M; m_off += 8) {
        int32_t m_act = (M - m_off >= 8) ? 8 : (M - m_off);
        auto launch_m = [&](auto m_tag) {
            constexpr int MB = decltype(m_tag)::value;
            if constexpr (FMT == WeightFormat::SQ8_G32) {
                // The SQ8 side table is present only for the GDN input projection.
                if constexpr (MB <= 4) {
                    if (split_k2 && w_qh && w_ds) {
                        hipLaunchKernelGGL(
                            (gemv_dot4_g1_kernel<FMT, MB, 2, true>),
                            dim3(N), dim3(64), 0, stream,
                            w_qs, w_qh, w_sc, w_ds, x_u4, x_d, x_s, Y, N, K, m_off, m_act, scale_out, accumulate);
                        return;
                    }
                }
                if (use_hw_k256) {
                    int32_t grid = (N + 15) >> 4; // 256 threads = 16 rows/block (16 lanes/row!)
                    hipLaunchKernelGGL(
                        (gemv_sq8_k256_hw_kernel<MB>),
                        dim3(grid), dim3(256), 0, stream,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_sc),
                        x_u4, x_d, Y, N, m_off, m_act, scale_out, accumulate);
                    return;
                }
            }
            if (use_g1) {
                if (split_k4) {
                    hipLaunchKernelGGL(
                        (gemv_dot4_g1_kernel<FMT, MB, 4>),
                        dim3(N), dim3(128), 0, stream,
                        w_qs, w_qh, w_sc, w_ds, x_u4, x_d, x_s, Y, N, K, m_off, m_act, scale_out, accumulate);
                } else if (split_k2) {
                    hipLaunchKernelGGL(
                        (gemv_dot4_g1_kernel<FMT, MB, 2>),
                        dim3(N), dim3(64), 0, stream,
                        w_qs, w_qh, w_sc, w_ds, x_u4, x_d, x_s, Y, N, K, m_off, m_act, scale_out, accumulate);
                } else {
                    int32_t grid = (N + 7) >> 3;
                    hipLaunchKernelGGL(
                        (gemv_dot4_g1_kernel<FMT, MB, 1>),
                        dim3(grid), dim3(256), 0, stream,
                        w_qs, w_qh, w_sc, w_ds, x_u4, x_d, x_s, Y, N, K, m_off, m_act, scale_out, accumulate);
                }
            } else {
                int32_t grid = (N + 7) >> 3;
                hipLaunchKernelGGL(
                    (gemv_dot4_g4_kernel<FMT, MB>),
                    dim3(grid), dim3(256), 0, stream,
                    w_qs, w_qh, w_sc, w_ds, x_i32, x_d, x_s, Y, N, K, m_off, m_act, scale_out, accumulate);
            }
        };
        if      (m_act == 1) launch_m(std::integral_constant<int, 1>{});
        else if (m_act == 2) launch_m(std::integral_constant<int, 2>{});
        else if (m_act == 3) launch_m(std::integral_constant<int, 3>{});
        else if (m_act == 4) launch_m(std::integral_constant<int, 4>{});
        else if (m_act == 5) launch_m(std::integral_constant<int, 5>{});
        else if (m_act == 6) launch_m(std::integral_constant<int, 6>{});
        else if (m_act == 7) launch_m(std::integral_constant<int, 7>{});
        else                 launch_m(std::integral_constant<int, 8>{});
    }
}

void launch_gemv_dot4(
    const WeightMatrix& W, const ActQ8& X_q8, const float* X_f32,
    float* Y, int32_t M, hipStream_t stream,
    int32_t expert_idx, float scale_out, bool accumulate)
{
    const uint8_t* qs = static_cast<const uint8_t*>(W.qs)     + (size_t)expert_idx * W.stride_qs;
    const uint8_t* qh = W.qh     ? (static_cast<const uint8_t*>(W.qh)     + (size_t)expert_idx * W.stride_qh)     : nullptr;
    const uint8_t* sc = W.scales ? (static_cast<const uint8_t*>(W.scales) + (size_t)expert_idx * W.stride_scales) : nullptr;
    const uint8_t* ds = W.d_super ? (static_cast<const uint8_t*>(W.d_super) + (size_t)expert_idx * W.stride_d_super) : nullptr;

    switch (W.fmt) {
        case WeightFormat::SQ8_G32:
            dispatch_gemv_fmt<WeightFormat::SQ8_G32>(qs, qh, sc, ds, X_q8, Y, W.N, W.K, M, scale_out, accumulate, stream);
            return;
        case WeightFormat::SQ4A_G32:
            dispatch_gemv_fmt<WeightFormat::SQ4A_G32>(qs, qh, sc, ds, X_q8, Y, W.N, W.K, M, scale_out, accumulate, stream);
            return;
        case WeightFormat::SQ5A_G32:
            dispatch_gemv_fmt<WeightFormat::SQ5A_G32>(qs, qh, sc, ds, X_q8, Y, W.N, W.K, M, scale_out, accumulate, stream);
            return;
        case WeightFormat::SQ6_G16:
            dispatch_gemv_fmt<WeightFormat::SQ6_G16>(qs, qh, sc, ds, X_q8, Y, W.N, W.K, M, scale_out, accumulate, stream);
            return;
        case WeightFormat::SQ4H_G32:
            dispatch_gemv_fmt<WeightFormat::SQ4H_G32>(qs, qh, sc, ds, X_q8, Y, W.N, W.K, M, scale_out, accumulate, stream);
            return;
        case WeightFormat::F16:
        case WeightFormat::F32: {
            const bool split_k4 = (W.N <= 256 && W.K >= 1024);
            const bool split_k2 = !split_k4 && (W.N <= 512 && W.K >= 1024);
            int32_t nw   = 4;
            int32_t grid = (W.N + nw - 1) / nw;
            for (int32_t m_off = 0; m_off < M; m_off += 8) {
                int32_t m_act = (M - m_off >= 8) ? 8 : (M - m_off);
                auto launch_fp = [&](auto m_tag) {
                    constexpr int MB = decltype(m_tag)::value;
                    if (W.fmt == WeightFormat::F16) {
                        const auto* wp = reinterpret_cast<const __half*>(qs);
                        if (split_k4) {
                            hipLaunchKernelGGL((gemv_fp_kernel<__half, MB, 4>), dim3(W.N), dim3(128), 0, stream, wp, X_f32, Y, W.N, W.K, m_off, m_act, scale_out, accumulate);
                        } else if (split_k2) {
                            hipLaunchKernelGGL((gemv_fp_kernel<__half, MB, 2>), dim3(W.N), dim3(64), 0, stream, wp, X_f32, Y, W.N, W.K, m_off, m_act, scale_out, accumulate);
                        } else {
                            hipLaunchKernelGGL((gemv_fp_kernel<__half, MB, 1>), dim3(grid), dim3(nw * 32), 0, stream, wp, X_f32, Y, W.N, W.K, m_off, m_act, scale_out, accumulate);
                        }
                    } else {
                        const auto* wp = reinterpret_cast<const float*>(qs);
                        if (split_k4) {
                            hipLaunchKernelGGL((gemv_fp_kernel<float, MB, 4>), dim3(W.N), dim3(128), 0, stream, wp, X_f32, Y, W.N, W.K, m_off, m_act, scale_out, accumulate);
                        } else if (split_k2) {
                            hipLaunchKernelGGL((gemv_fp_kernel<float, MB, 2>), dim3(W.N), dim3(64), 0, stream, wp, X_f32, Y, W.N, W.K, m_off, m_act, scale_out, accumulate);
                        } else {
                            hipLaunchKernelGGL((gemv_fp_kernel<float, MB, 1>), dim3(grid), dim3(nw * 32), 0, stream, wp, X_f32, Y, W.N, W.K, m_off, m_act, scale_out, accumulate);
                        }
                    }
                };
                if      (m_act == 1) launch_fp(std::integral_constant<int, 1>{});
                else if (m_act == 2) launch_fp(std::integral_constant<int, 2>{});
                else if (m_act == 3) launch_fp(std::integral_constant<int, 3>{});
                else if (m_act == 4) launch_fp(std::integral_constant<int, 4>{});
                else if (m_act == 5) launch_fp(std::integral_constant<int, 5>{});
                else if (m_act == 6) launch_fp(std::integral_constant<int, 6>{});
                else if (m_act == 7) launch_fp(std::integral_constant<int, 7>{});
                else                 launch_fp(std::integral_constant<int, 8>{});
            }
            return;
        }
        default:
            return;
    }
}

// ============================================================================
// Zero-Copy Indexed Subset GEMV for Lossless Hot+Context Draft Vocabulary
//   Reads only row = row_ids[out_idx] from W (out_idx in 0..V_sub-1)
// ============================================================================
template <WeightFormat FMT, int M_BATCH>
__global__ void gemv_dot4_indexed_kernel(
    const void*     __restrict__ w_qs,
    const void*     __restrict__ w_qh,
    const void*     __restrict__ w_sc,
    const void*     __restrict__ w_ds,
    const uint4*    __restrict__ x_qs_u4,
    const __half*   __restrict__ x_d,
    const __half2*  __restrict__ x_sum16,
    const int32_t*  __restrict__ row_ids,
    float*          __restrict__ Y,
    int32_t V_sub, int32_t K)
{
    const int32_t lane    = threadIdx.x & 31;
    const int32_t wid     = threadIdx.x >> 5;
    const int32_t n_waves = blockDim.x >> 5;
    const int32_t out_idx = blockIdx.x * n_waves + wid;
    if (out_idx >= V_sub) return;

    const int32_t row         = row_ids[out_idx];
    const int32_t n_groups    = K >> 5;
    const int32_t n_sb        = K >> 8;
    const int32_t x_u4_stride = K >> 4;

    float acc[M_BATCH];
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = 0.0f;

    if constexpr (FMT == WeightFormat::SQ4A_G32) {
        const uint4*   w_row  = reinterpret_cast<const uint4*>(w_qs) + (size_t)row * n_groups;
        const uint4*   sb_row = reinterpret_cast<const uint4*>(w_sc) + (size_t)row * n_sb;
        for (int32_t g = lane; g < n_groups; g += 32) {
            uint4 w = w_row[g];
            uint32_t u0 =  w.x       & 0x0F0F0F0Fu, u1 = (w.x >> 4) & 0x0F0F0F0Fu;
            uint32_t u2 =  w.y       & 0x0F0F0F0Fu, u3 = (w.y >> 4) & 0x0F0F0F0Fu;
            uint32_t u4 =  w.z       & 0x0F0F0F0Fu, u5 = (w.z >> 4) & 0x0F0F0F0Fu;
            uint32_t u6 =  w.w       & 0x0F0F0F0Fu, u7 = (w.w >> 4) & 0x0F0F0F0Fu;
            float2 sm = load_unpack_k4_scale_w8(&sb_row[g >> 3], g & 7);

            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                uint4 x0a = x_qs_u4[(size_t)t * x_u4_stride + g * 2 + 0];
                uint4 x1a = x_qs_u4[(size_t)t * x_u4_stride + g * 2 + 1];
                __half  hda = x_d[(size_t)t * n_groups + g];
                __half2 hsa = x_sum16[(size_t)t * n_groups + g];

                uint4 x0b, x1b; __half hdb; __half2 hsb;
                if (t + 1 < M_BATCH) {
                    x0b = x_qs_u4[(size_t)(t + 1) * x_u4_stride + g * 2 + 0];
                    x1b = x_qs_u4[(size_t)(t + 1) * x_u4_stride + g * 2 + 1];
                    hdb = x_d[(size_t)(t + 1) * n_groups + g];
                    hsb = x_sum16[(size_t)(t + 1) * n_groups + g];
                }

                int32_t da = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0a.x, 0,  false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0a.y, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0a.z, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0a.w, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1a.x, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1a.y, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1a.z, da, false);
                da = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1a.w, da, false);
                float2 s16a = __half22float2(hsa);
                acc[t] = fmaf((float)da, sm.x * __half2float(hda), fmaf(-sm.y, s16a.x + s16a.y, acc[t]));

                if (t + 1 < M_BATCH) {
                    int32_t db = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0b.x, 0,  false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0b.y, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0b.z, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0b.w, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1b.x, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1b.y, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1b.z, db, false);
                    db = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1b.w, db, false);
                    float2 s16b = __half22float2(hsb);
                    acc[t + 1] = fmaf((float)db, sm.x * __half2float(hdb), fmaf(-sm.y, s16b.x + s16b.y, acc[t + 1]));
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        const uint4*    ql_row = reinterpret_cast<const uint4*>(w_qs)    + (size_t)row * n_groups;
        const uint2*    qh_row = reinterpret_cast<const uint2*>(w_qh)    + (size_t)row * n_groups;
        const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(w_sc) + (size_t)row * n_groups;
        const __half*   ds_row = reinterpret_cast<const __half*>(w_ds)   + (size_t)row * n_sb;
        for (int32_t g = lane; g < n_groups; g += 32) {
            uint4 w  = ql_row[g];
            uint2 h2 = qh_row[g];
            uint32_t u0 = ( w.x       & 0x0F0F0F0Fu) | ((h2.x & 0x03030303u) << 4);
            uint32_t u1 = ((w.x >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0x0C0C0C0Cu) << 2);
            uint32_t u2 = ( w.y       & 0x0F0F0F0Fu) |  (h2.x & 0x30303030u);
            uint32_t u3 = ((w.y >> 4) & 0x0F0F0F0Fu) | ((h2.x & 0xC0C0C0C0u) >> 2);
            uint32_t u4 = ( w.z       & 0x0F0F0F0Fu) | ((h2.y & 0x03030303u) << 4);
            uint32_t u5 = ((w.z >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0x0C0C0C0Cu) << 2);
            uint32_t u6 = ( w.w       & 0x0F0F0F0Fu) |  (h2.y & 0x30303030u);
            uint32_t u7 = ((w.w >> 4) & 0x0F0F0F0Fu) | ((h2.y & 0xC0C0C0C0u) >> 2);
            float2 sc = unpack_k6_scale(sc_row[g], ds_row[g >> 3]);
            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                uint4 x0a = x_qs_u4[(size_t)t * x_u4_stride + g * 2 + 0];
                uint4 x1a = x_qs_u4[(size_t)t * x_u4_stride + g * 2 + 1];
                __half  hda = x_d[(size_t)t * n_groups + g];
                __half2 hsa = x_sum16[(size_t)t * n_groups + g];

                uint4 x0b, x1b; __half hdb; __half2 hsb;
                if (t + 1 < M_BATCH) {
                    x0b = x_qs_u4[(size_t)(t + 1) * x_u4_stride + g * 2 + 0];
                    x1b = x_qs_u4[(size_t)(t + 1) * x_u4_stride + g * 2 + 1];
                    hdb = x_d[(size_t)(t + 1) * n_groups + g];
                    hsb = x_sum16[(size_t)(t + 1) * n_groups + g];
                }

                int32_t d0a = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0a.x, 0,   false);
                d0a = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0a.y, d0a, false);
                d0a = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0a.z, d0a, false);
                d0a = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0a.w, d0a, false);
                int32_t d1a = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1a.x, 0,   false);
                d1a = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1a.y, d1a, false);
                d1a = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1a.z, d1a, false);
                d1a = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1a.w, d1a, false);
                float  xda  = __half2float(hda);
                float2 s16a = __half22float2(hsa);
                acc[t] = fmaf((float)d0a, sc.x * xda, fmaf(-32.0f * sc.x, s16a.x, acc[t]));
                acc[t] = fmaf((float)d1a, sc.y * xda, fmaf(-32.0f * sc.y, s16a.y, acc[t]));

                if (t + 1 < M_BATCH) {
                    int32_t d0b = __builtin_amdgcn_sudot4(false, (int32_t)u0, true, (int32_t)x0b.x, 0,   false);
                    d0b = __builtin_amdgcn_sudot4(false, (int32_t)u1, true, (int32_t)x0b.y, d0b, false);
                    d0b = __builtin_amdgcn_sudot4(false, (int32_t)u2, true, (int32_t)x0b.z, d0b, false);
                    d0b = __builtin_amdgcn_sudot4(false, (int32_t)u3, true, (int32_t)x0b.w, d0b, false);
                    int32_t d1b = __builtin_amdgcn_sudot4(false, (int32_t)u4, true, (int32_t)x1b.x, 0,   false);
                    d1b = __builtin_amdgcn_sudot4(false, (int32_t)u5, true, (int32_t)x1b.y, d1b, false);
                    d1b = __builtin_amdgcn_sudot4(false, (int32_t)u6, true, (int32_t)x1b.z, d1b, false);
                    d1b = __builtin_amdgcn_sudot4(false, (int32_t)u7, true, (int32_t)x1b.w, d1b, false);
                    float  xdb  = __half2float(hdb);
                    float2 s16b = __half22float2(hsb);
                    acc[t + 1] = fmaf((float)d0b, sc.x * xdb, fmaf(-32.0f * sc.x, s16b.x, acc[t + 1]));
                    acc[t + 1] = fmaf((float)d1b, sc.y * xdb, fmaf(-32.0f * sc.y, s16b.y, acc[t + 1]));
                }
            }
        }
    } else if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4*  w_row = reinterpret_cast<const uint4*>(w_qs) + (size_t)row * x_u4_stride;
        const __half* s_row = reinterpret_cast<const __half*>(w_sc) + (size_t)row * n_groups;
        for (int32_t idx = lane; idx < x_u4_stride; idx += 32) {
            uint4 w = w_row[idx];
            int32_t g = idx >> 1;
            float wsc = __half2float(s_row[g]);
            #pragma unroll
            for (int t = 0; t < M_BATCH; t += 2) {
                uint4 xa = x_qs_u4[(size_t)t * x_u4_stride + idx];
                __half hda = x_d[(size_t)t * n_groups + g];
                uint4 xb; __half hdb;
                if (t + 1 < M_BATCH) {
                    xb  = x_qs_u4[(size_t)(t + 1) * x_u4_stride + idx];
                    hdb = x_d[(size_t)(t + 1) * n_groups + g];
                }
                int32_t da = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)xa.x, 0,  false);
                da = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)xa.y, da, false);
                da = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)xa.z, da, false);
                da = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)xa.w, da, false);
                acc[t] = fmaf((float)da, wsc * __half2float(hda), acc[t]);
                if (t + 1 < M_BATCH) {
                    int32_t db = __builtin_amdgcn_sudot4(true, (int32_t)w.x, true, (int32_t)xb.x, 0,  false);
                    db = __builtin_amdgcn_sudot4(true, (int32_t)w.y, true, (int32_t)xb.y, db, false);
                    db = __builtin_amdgcn_sudot4(true, (int32_t)w.z, true, (int32_t)xb.z, db, false);
                    db = __builtin_amdgcn_sudot4(true, (int32_t)w.w, true, (int32_t)xb.w, db, false);
                    acc[t + 1] = fmaf((float)db, wsc * __half2float(hdb), acc[t + 1]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = w32_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) Y[(size_t)t * V_sub + out_idx] = acc[t];
    }
}

void launch_gemv_dot4_indexed(
    const WeightMatrix& W, const ActQ8& X_q8,
    const int32_t* row_ids, int32_t V_sub,
    float* Y, int32_t M, hipStream_t stream)
{
    const auto* x_u4 = reinterpret_cast<const uint4*>(X_q8.qs);
    const auto* x_d  = reinterpret_cast<const __half*>(X_q8.d);
    const auto* x_s  = reinterpret_cast<const __half2*>(X_q8.sum16);
    int32_t grid = (V_sub + 7) >> 3;

    auto dispatch = [&](auto fmt_tag) {
        constexpr WeightFormat F = decltype(fmt_tag)::value;
        auto launch_m = [&](auto m_tag) {
            constexpr int MB = decltype(m_tag)::value;
            hipLaunchKernelGGL((gemv_dot4_indexed_kernel<F, MB>), dim3(grid), dim3(256), 0, stream,
                               W.qs, W.qh, W.scales, W.d_super, x_u4, x_d, x_s, row_ids, Y, V_sub, W.K);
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

    if      (W.fmt == WeightFormat::SQ4A_G32) dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{});
    else if (W.fmt == WeightFormat::SQ6_G16)  dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});
    else                                      dispatch(std::integral_constant<WeightFormat, WeightFormat::SQ8_G32>{});
}

} // namespace strix
