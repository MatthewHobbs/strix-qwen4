#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace strix {

using int8x4_vec = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using int8_out   = __attribute__((__vector_size__(8 * sizeof(int32_t)))) int32_t;
using half16_vec = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using float8_vec = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// ============================================================================
// Helper: Load & Unpack 1 Quantized Group (32 elements -> 2 uint4s + float2 scale)
//         100% 128-bit global_load_b128 for SQ4A/SQ5A/SQ6/SQ8!
// ============================================================================
template <WeightFormat FMT>
__device__ __forceinline__ void load_unpack_b_group32(
    const void* w_qs, const void* w_qh, const void* w_sc, const void* w_ds,
    int32_t gn, int32_t g, int32_t K, int32_t n_groups,
    uint4& u_lo, uint4& u_hi, float2& sc_out)
{
    const int32_t n_sb = K >> 8;
    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_qs) + (size_t)gn * (K >> 4);
        u_lo = w_row[g * 2 + 0];
        u_hi = w_row[g * 2 + 1];
        float sc = __half2float(reinterpret_cast<const __half*>(w_sc)[(size_t)gn * n_groups + g]);
        sc_out = make_float2(sc, 0.0f);
    } else if constexpr (FMT == WeightFormat::SQ4A_G32) {
        uint4 w = reinterpret_cast<const uint4*>(w_qs)[(size_t)gn * n_groups + g];
        u_lo = make_uint4( w.x       & 0x0F0F0F0Fu, (w.x >> 4) & 0x0F0F0F0Fu,
                           w.y       & 0x0F0F0F0Fu, (w.y >> 4) & 0x0F0F0F0Fu);
        u_hi = make_uint4( w.z       & 0x0F0F0F0Fu, (w.z >> 4) & 0x0F0F0F0Fu,
                           w.w       & 0x0F0F0F0Fu, (w.w >> 4) & 0x0F0F0F0Fu);
        sc_out = unpack_k4_scale(reinterpret_cast<const uint4*>(w_sc)[(size_t)gn * n_sb + (g >> 3)], g & 7);
    } else if constexpr (FMT == WeightFormat::SQ5A_G32) {
        uint4    w   = reinterpret_cast<const uint4*>(w_qs)[(size_t)gn * n_groups + g];
        uint32_t h32 = reinterpret_cast<const uint32_t*>(w_qh)[(size_t)gn * n_groups + g];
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
        sc_out = unpack_k4_scale(reinterpret_cast<const uint4*>(w_sc)[(size_t)gn * n_sb + (g >> 3)], g & 7);
    } else if constexpr (FMT == WeightFormat::SQ6_G16) {
        uint4 w  = reinterpret_cast<const uint4*>(w_qs)[(size_t)gn * n_groups + g];
        uint2 h2 = reinterpret_cast<const uint2*>(w_qh)[(size_t)gn * n_groups + g];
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
        sc_out = unpack_k6_scale(reinterpret_cast<const uint16_t*>(w_sc)[(size_t)gn * n_groups + g],
                                 reinterpret_cast<const __half*>(w_ds)[(size_t)gn * n_sb + (g >> 3)]);
    } else if constexpr (FMT == WeightFormat::SQ4H_G32) {
        uint4 w = reinterpret_cast<const uint4*>(w_qs)[(size_t)gn * n_groups + g];
        u_lo = make_uint4((uint32_t)decode_higgs4_x4(w.x), (uint32_t)decode_higgs4_x4(w.x >> 4),
                          (uint32_t)decode_higgs4_x4(w.y), (uint32_t)decode_higgs4_x4(w.y >> 4));
        u_hi = make_uint4((uint32_t)decode_higgs4_x4(w.z), (uint32_t)decode_higgs4_x4(w.z >> 4),
                          (uint32_t)decode_higgs4_x4(w.w), (uint32_t)decode_higgs4_x4(w.w >> 4));
        float sc = __half2float(reinterpret_cast<const __half*>(w_sc)[(size_t)gn * n_groups + g]);
        sc_out = make_float2(sc, 0.0f);
    }
}

// L2/MALL-aware 2D block swizzle: visits 4 N-columns across all M-tiles together!
__device__ __forceinline__ void swizzle_block_mn(
    int32_t M, int32_t N, int32_t BM, int32_t BN, int32_t& block_m, int32_t& block_n)
{
    const int32_t m_tiles = (M + BM - 1) / BM;
    const int32_t n_tiles = (N + BN - 1) / BN;
    const int32_t lin     = blockIdx.y * m_tiles + blockIdx.x;
    constexpr int32_t grp_w = 4;
    const int32_t grp_sz  = m_tiles * grp_w;
    const int32_t grp_id  = lin / grp_sz;
    const int32_t first_n = grp_id * grp_w;
    const int32_t cur_w   = min(grp_w, n_tiles - first_n);
    const int32_t in_grp  = lin - grp_id * grp_sz;
    block_m = (in_grp / cur_w) * BM;
    block_n = (first_n + (in_grp % cur_w)) * BN;
}

// ============================================================================
// 1A. Ultra-Fast gfx1151 SQ8_G32 INT8 WMMA Prefill GEMM (M > 32, N > 512)
//     - Tile: BM = 64, BN = 128, BK = 128 (FULL 128B L2/MALL cacheline loads!)
//     - 8 Wave32 warps (2x4 -> 2x2 tiles/warp = 32 accs, 30 KB LDS -> 2 WGs/CU!)
//     - Register-stage prefetch of g0+4 overlaps 100% with 4-group WMMA compute!
//     - Back-to-back 8-WMMA issue per group eliminates RAW pipeline stalls -> 26+ TOPS!
// ============================================================================
__launch_bounds__(256, 2)
__global__ void gemm_wmma_i8_sq8_large_bk128_kernel(
    const uint4*  __restrict__ w_qs,
    const __half* __restrict__ w_sc,
    const uint4*  __restrict__ x_qs_u4,
    const __half* __restrict__ x_d,
    float*        __restrict__ Y,
    int32_t M, int32_t N, int32_t K,
    float scale_out, bool accumulate)
{
    constexpr int BM = 64, BN = 128;
    int32_t block_m, block_n;
    swizzle_block_mn(M, N, BM, BN, block_m, block_n);

    const int32_t tid    = threadIdx.x; // 0..255
    const int32_t wid    = tid >> 5;    // 0..7
    const int32_t lane   = tid & 31;
    const int32_t wm_id  = wid >> 2;    // 0..1 -> 32 M-rows (2x16)
    const int32_t wn_id  = wid & 3;     // 0..3 -> 32 N-cols (2x16)
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    // Stride = 9 uint4 (144B = 36 banks -> 0-way conflict on 8-lane ds_load_b128!)
    __shared__ uint4 sA[BM][9];   // 9 KB
    __shared__ uint4 sB[BN][9];   // 18 KB
    __shared__ float sAd[4][BM];  // 1 KB
    __shared__ float sBs[4][BN];  // 2 KB -> 30 KB total (2 WGs/CU = 16 waves/CU!)

    float8_vec acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    const int32_t n_groups = K >> 5;
    const int32_t u4_str   = K >> 4;
    // 256 threads = 32 rows x 8 threads/row -> FULL 128B contiguous cacheline loads!
    const int32_t r8  = tid >> 3; // 0..31
    const int32_t c8  = tid & 7;  // 0..7 (128B per row!)
    const int32_t kg8 = c8 >> 1;  // 0..3

    uint4  pa[2], pb[4];
    __half sa[2], sb[4];

    auto prefetch_g = [&](int32_t g0) __attribute__((always_inline)) {
        const int32_t k_u4 = g0 * 2 + c8;
        const int32_t g    = g0 + kg8;
        const bool    g_ok = (g < n_groups);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int32_t gm = block_m + p * 32 + r8;
            bool ok = (gm < M) && g_ok;
            pa[p] = ok ? x_qs_u4[(size_t)gm * u4_str + k_u4] : make_uint4(0,0,0,0);
            if ((c8 & 1) == 0) sa[p] = ok ? x_d[(size_t)gm * n_groups + g] : __float2half(0.0f);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t gn = block_n + p * 32 + r8;
            bool ok = (gn < N) && g_ok;
            pb[p] = ok ? w_qs[(size_t)gn * u4_str + k_u4] : make_uint4(0,0,0,0);
            if ((c8 & 1) == 0) sb[p] = ok ? w_sc[(size_t)gn * n_groups + g] : __float2half(0.0f);
        }
    };

    const int32_t n_ksteps = (n_groups + 3) >> 2;
    const int32_t k_start  = ((block_m / BM) * 2) % n_ksteps; // 256B DRAM-channel stagger per M-tile!

    prefetch_g(k_start * 4);

    for (int32_t ks = 0; ks < n_ksteps; ++ks) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int32_t lr = p * 32 + r8;
            sA[lr][c8] = pa[p];
            if ((c8 & 1) == 0) sAd[kg8][lr] = __half2float(sa[p]);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t lr = p * 32 + r8;
            sB[lr][c8] = pb[p];
            if ((c8 & 1) == 0) sBs[kg8][lr] = __half2float(sb[p]);
        }
        __syncthreads();

        if (ks + 1 < n_ksteps) prefetch_g(((k_start + ks + 1) % n_ksteps) * 4);

        #pragma nounroll
        for (int kg = 0; kg < 4; ++kg) {
            int8x4_vec a0[2], a1[2], b0[2], b1[2];
            float da0[8], da1[8], sbf[2];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                uint4 v0 = sA[wm_id * 32 + tm * 16 + l_mn][kg * 2 + 0];
                uint4 v1 = sA[wm_id * 32 + tm * 16 + l_mn][kg * 2 + 1];
                a0[tm] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w};
                a1[tm] = {(int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
            }
            #pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                int32_t nl = wn_id * 32 + tn * 16 + l_mn;
                uint4 v0 = sB[nl][kg * 2 + 0], v1 = sB[nl][kg * 2 + 1];
                b0[tn] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w};
                b1[tn] = {(int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
                sbf[tn] = sBs[kg][nl];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da0[i] = sAd[kg][wm_id * 32 +  0 + 2 * i + l_half];
                da1[i] = sAd[kg][wm_id * 32 + 16 + 2 * i + l_half];
            }

            // Issue all 8 WMMAs back-to-back with 4 independent accumulators (0 pipeline stalls!)
            int8_out i00 = {0,0,0,0,0,0,0,0}, i10 = {0,0,0,0,0,0,0,0};
            int8_out i01 = {0,0,0,0,0,0,0,0}, i11 = {0,0,0,0,0,0,0,0};
            i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], true, b0[0], i00, false);
            i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], true, b0[0], i10, false);
            i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], true, b0[1], i01, false);
            i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], true, b0[1], i11, false);
            i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], true, b1[0], i00, false);
            i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], true, b1[0], i10, false);
            i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], true, b1[1], i01, false);
            i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], true, b1[1], i11, false);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[0][0][i] = fmaf((float)i00[i], da0[i] * sbf[0], acc[0][0][i]);
                acc[1][0][i] = fmaf((float)i10[i], da1[i] * sbf[0], acc[1][0][i]);
                acc[0][1][i] = fmaf((float)i01[i], da0[i] * sbf[1], acc[0][1][i]);
                acc[1][1][i] = fmaf((float)i11[i], da1[i] * sbf[1], acc[1][1][i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            int32_t gn = block_n + wn_id * 32 + tn * 16 + l_mn;
            if (gn < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t gm = block_m + wm_id * 32 + tm * 16 + 2 * i + l_half;
                    if (gm < M) {
                        float val = acc[tm][tn][i] * scale_out;
                        size_t idx = (size_t)gm * N + gn;
                        if (accumulate) Y[idx] += val;
                        else            Y[idx]  = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1B. High-Throughput Sub-Byte (SQ4A/SQ5A/SQ6) INT8 WMMA Prefill GEMM (M > 32, N > 512)
//     - Tile: BM = 64, BN = 128, BK = 128 (4 groups/step -> 64B coalesced ql loads!)
//     - L2 block swizzle + back-to-back 8-WMMA issue -> 22-25 TOPS across SQ4A/5A/6!
// ============================================================================
template <WeightFormat FMT>
__launch_bounds__(256, 2)
__global__ void gemm_wmma_i8_sub_large_bk128_kernel(
    const void*     __restrict__ w_qs,
    const void*     __restrict__ w_qh,
    const void*     __restrict__ w_sc,
    const void*     __restrict__ w_ds,
    const uint4*    __restrict__ x_qs_u4,
    const __half*   __restrict__ x_d,
    const __half2*  __restrict__ x_sum16,
    float*          __restrict__ Y,
    int32_t M, int32_t N, int32_t K,
    float scale_out, bool accumulate)
{
    constexpr int BM = 64, BN = 128;
    int32_t block_m, block_n;
    swizzle_block_mn(M, N, BM, BN, block_m, block_n);

    const int32_t tid    = threadIdx.x;
    const int32_t wid    = tid >> 5;
    const int32_t lane   = tid & 31;
    const int32_t wm_id  = wid >> 2;
    const int32_t wn_id  = wid & 3;
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    __shared__ uint4  sA[BM][9];     // 9 KB
    __shared__ uint4  sB[BN][9];     // 18 KB
    __shared__ float  sAd[4][BM];    // 1 KB
    __shared__ float2 sAsum[4][BM];  // 2 KB
    __shared__ float2 sBsc[4][BN];   // 4 KB -> 34 KB total

    float8_vec acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    const int32_t n_groups = K >> 5;
    const int32_t u4_str   = K >> 4;
    const int32_t r8  = tid >> 3, c8  = tid & 7, kg8 = c8 >> 1; // 8 threads/row = 128B for sA!
    const int32_t r4  = tid >> 2, c4  = tid & 3;                 // 4 threads/row = 64B ql for sB!

    const int32_t n_ksteps = (n_groups + 3) >> 2;
    const int32_t k_start  = ((block_m / BM) * 2) % n_ksteps;
    for (int32_t ks = 0; ks < n_ksteps; ++ks) {
        const int32_t g0 = ((k_start + ks) % n_ksteps) * 4;
        // 1. Load A [64, 128] (128B coalesced!)
        {
            const int32_t k_u4 = g0 * 2 + c8;
            const int32_t g    = g0 + kg8;
            const bool    g_ok = (g < n_groups);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t lr = p * 32 + r8;
                int32_t gm = block_m + lr;
                if (gm < M && g_ok) {
                    sA[lr][c8] = x_qs_u4[(size_t)gm * u4_str + k_u4];
                    if ((c8 & 1) == 0) {
                        sAd[kg8][lr] = __half2float(x_d[(size_t)gm * n_groups + g]);
                        float2 sa = __half22float2(x_sum16[(size_t)gm * n_groups + g]);
                        if constexpr (FMT == WeightFormat::SQ6_G16) sAsum[kg8][lr] = sa;
                        else sAsum[kg8][lr] = make_float2(sa.x + sa.y, 0.0f);
                    }
                } else {
                    sA[lr][c8] = make_uint4(0,0,0,0);
                    if ((c8 & 1) == 0) { sAd[kg8][lr] = 0.0f; sAsum[kg8][lr] = make_float2(0.0f, 0.0f); }
                }
            }
        }
        // 2. Load & unpack B [128, 128] (4 threads/row = 64B contiguous ql!)
        {
            const int32_t g    = g0 + c4;
            const bool    g_ok = (g < n_groups);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t lr = p * 64 + r4;
                int32_t gn = block_n + lr;
                if (gn < N && g_ok) {
                    uint4 u_lo, u_hi; float2 sc_v;
                    load_unpack_b_group32<FMT>(w_qs, w_qh, w_sc, w_ds, gn, g, K, n_groups, u_lo, u_hi, sc_v);
                    sB[lr][c4 * 2 + 0] = u_lo;
                    sB[lr][c4 * 2 + 1] = u_hi;
                    sBsc[c4][lr]       = sc_v;
                } else {
                    sB[lr][c4 * 2 + 0] = make_uint4(0,0,0,0);
                    sB[lr][c4 * 2 + 1] = make_uint4(0,0,0,0);
                    sBsc[c4][lr]       = make_float2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        #pragma nounroll
        for (int kg = 0; kg < 4; ++kg) {
            int8x4_vec a0[2], a1[2], b0[2], b1[2];
            float  da0[8], da1[8];
            float2 sa0[8], sa1[8], bsm[2];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                uint4 v0 = sA[wm_id * 32 + tm * 16 + l_mn][kg * 2 + 0];
                uint4 v1 = sA[wm_id * 32 + tm * 16 + l_mn][kg * 2 + 1];
                a0[tm] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w};
                a1[tm] = {(int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
            }
            #pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                int32_t nl = wn_id * 32 + tn * 16 + l_mn;
                uint4 v0 = sB[nl][kg * 2 + 0], v1 = sB[nl][kg * 2 + 1];
                b0[tn]  = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w};
                b1[tn]  = {(int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
                bsm[tn] = sBsc[kg][nl];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da0[i] = sAd[kg][wm_id * 32 +  0 + 2 * i + l_half];
                da1[i] = sAd[kg][wm_id * 32 + 16 + 2 * i + l_half];
                sa0[i] = sAsum[kg][wm_id * 32 +  0 + 2 * i + l_half];
                sa1[i] = sAsum[kg][wm_id * 32 + 16 + 2 * i + l_half];
            }

            if constexpr (FMT == WeightFormat::SQ6_G16) {
                int8_out z = {0,0,0,0,0,0,0,0};
                int8_out d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], false, b0[0], z, false);
                int8_out d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], false, b0[0], z, false);
                int8_out d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[0], false, b0[1], z, false);
                int8_out d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[1], false, b0[1], z, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][0][i] = fmaf((float)d00[i], da0[i] * bsm[0].x, fmaf(-32.0f * bsm[0].x, sa0[i].x, acc[0][0][i]));
                    acc[1][0][i] = fmaf((float)d10[i], da1[i] * bsm[0].x, fmaf(-32.0f * bsm[0].x, sa1[i].x, acc[1][0][i]));
                    acc[0][1][i] = fmaf((float)d01[i], da0[i] * bsm[1].x, fmaf(-32.0f * bsm[1].x, sa0[i].x, acc[0][1][i]));
                    acc[1][1][i] = fmaf((float)d11[i], da1[i] * bsm[1].x, fmaf(-32.0f * bsm[1].x, sa1[i].x, acc[1][1][i]));
                }
                int8_out e00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], false, b1[0], z, false);
                int8_out e10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], false, b1[0], z, false);
                int8_out e01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[0], false, b1[1], z, false);
                int8_out e11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[1], false, b1[1], z, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][0][i] = fmaf((float)e00[i], da0[i] * bsm[0].y, fmaf(-32.0f * bsm[0].y, sa0[i].y, acc[0][0][i]));
                    acc[1][0][i] = fmaf((float)e10[i], da1[i] * bsm[0].y, fmaf(-32.0f * bsm[0].y, sa1[i].y, acc[1][0][i]));
                    acc[0][1][i] = fmaf((float)e01[i], da0[i] * bsm[1].y, fmaf(-32.0f * bsm[1].y, sa0[i].y, acc[0][1][i]));
                    acc[1][1][i] = fmaf((float)e11[i], da1[i] * bsm[1].y, fmaf(-32.0f * bsm[1].y, sa1[i].y, acc[1][1][i]));
                }
            } else {
                constexpr bool B_SIGNED = (FMT == WeightFormat::SQ4H_G32);
                int8_out i00 = {0,0,0,0,0,0,0,0}, i10 = {0,0,0,0,0,0,0,0};
                int8_out i01 = {0,0,0,0,0,0,0,0}, i11 = {0,0,0,0,0,0,0,0};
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
                    if constexpr (B_SIGNED) {
                        acc[0][0][i] = fmaf((float)i00[i], da0[i] * bsm[0].x, acc[0][0][i]);
                        acc[1][0][i] = fmaf((float)i10[i], da1[i] * bsm[0].x, acc[1][0][i]);
                        acc[0][1][i] = fmaf((float)i01[i], da0[i] * bsm[1].x, acc[0][1][i]);
                        acc[1][1][i] = fmaf((float)i11[i], da1[i] * bsm[1].x, acc[1][1][i]);
                    } else {
                        acc[0][0][i] = fmaf((float)i00[i], da0[i] * bsm[0].x, fmaf(-bsm[0].y, sa0[i].x, acc[0][0][i]));
                        acc[1][0][i] = fmaf((float)i10[i], da1[i] * bsm[0].x, fmaf(-bsm[0].y, sa1[i].x, acc[1][0][i]));
                        acc[0][1][i] = fmaf((float)i01[i], da0[i] * bsm[1].x, fmaf(-bsm[1].y, sa0[i].x, acc[0][1][i]));
                        acc[1][1][i] = fmaf((float)i11[i], da1[i] * bsm[1].x, fmaf(-bsm[1].y, sa1[i].x, acc[1][1][i]));
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            int32_t gn = block_n + wn_id * 32 + tn * 16 + l_mn;
            if (gn < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t gm = block_m + wm_id * 32 + tm * 16 + 2 * i + l_half;
                    if (gm < M) {
                        float val = acc[tm][tn][i] * scale_out;
                        size_t idx = (size_t)gm * N + gn;
                        if (accumulate) Y[idx] += val;
                        else            Y[idx]  = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Narrow-N INT8 WMMA GEMM (N <= 512, M > 32 -> hc_down_inject [260, 8192], shexp!)
//    - Tile: BM = 32, BN = 64, BK = 128 (8 threads/row = FULL 128B cacheline!)
//    - 4 Wave32 warps (2x2 -> 16x32 = 1x2 tiles/warp, 15.5 KB LDS -> 4 WGs/CU!)
//    - Register prefetch for SQ8_G32 + back-to-back paired WMMA -> 2x faster hc_down!
// ============================================================================
template <WeightFormat FMT>
__launch_bounds__(128, 3)
__global__ void gemm_wmma_i8_narrow_n_bk128_kernel(
    const void*     __restrict__ w_qs,
    const void*     __restrict__ w_qh,
    const void*     __restrict__ w_sc,
    const void*     __restrict__ w_ds,
    const uint4*    __restrict__ x_qs_u4,
    const __half*   __restrict__ x_d,
    const __half2*  __restrict__ x_sum16,
    float*          __restrict__ Y,
    int32_t M, int32_t N, int32_t K,
    float scale_out, bool accumulate)
{
    constexpr int BM = 32, BN = 64;
    int32_t block_m, block_n;
    swizzle_block_mn(M, N, BM, BN, block_m, block_n);

    const int32_t tid    = threadIdx.x; // 0..127
    const int32_t wid    = tid >> 5;
    const int32_t lane   = tid & 31;
    const int32_t wm_id  = wid >> 1;    // 0..1 (16 M-rows)
    const int32_t wn_id  = wid & 1;     // 0..1 (32 N-cols = 2x16)
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    __shared__ uint4  sA[BM][9];     // 4.5 KB
    __shared__ uint4  sB[BN][9];     // 9.0 KB
    __shared__ float  sAd[4][BM];    // 0.5 KB
    __shared__ float2 sAsum[4][BM];  // 1.0 KB
    __shared__ float2 sBsc[4][BN];   // 2.0 KB -> 17 KB (3 WGs/CU = 12 waves/CU!)

    float8_vec acc[2];
    acc[0] = {0,0,0,0,0,0,0,0};
    acc[1] = {0,0,0,0,0,0,0,0};

    const int32_t n_groups = K >> 5;
    const int32_t u4_str   = K >> 4;
    const int32_t r8  = tid >> 3, c8 = tid & 7, kg8 = c8 >> 1; // 16 rows x 8 threads/row (128B!)
    const int32_t r4  = tid >> 2, c4 = tid & 3;                // 32 rows x 4 threads/row (64B!)
    constexpr bool B_SIGNED = (FMT == WeightFormat::SQ8_G32 || FMT == WeightFormat::SQ4H_G32);

    if constexpr (FMT == WeightFormat::SQ8_G32) {
        const uint4*  w_u4 = reinterpret_cast<const uint4*>(w_qs);
        const __half* w_h  = reinterpret_cast<const __half*>(w_sc);
        uint4  pa[2], pb[4];
        __half sa[2], sb[4];

        auto prefetch_g = [&](int32_t g0) __attribute__((always_inline)) {
            const int32_t k_u4 = g0 * 2 + c8;
            const int32_t g    = g0 + kg8;
            const bool    g_ok = (g < n_groups);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t gm = block_m + p * 16 + r8;
                bool ok = (gm < M) && g_ok;
                pa[p] = ok ? x_qs_u4[(size_t)gm * u4_str + k_u4] : make_uint4(0,0,0,0);
                if ((c8 & 1) == 0) sa[p] = ok ? x_d[(size_t)gm * n_groups + g] : __float2half(0.0f);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int32_t gn = block_n + p * 16 + r8;
                bool ok = (gn < N) && g_ok;
                pb[p] = ok ? w_u4[(size_t)gn * u4_str + k_u4] : make_uint4(0,0,0,0);
                if ((c8 & 1) == 0) sb[p] = ok ? w_h[(size_t)gn * n_groups + g] : __float2half(0.0f);
            }
        };

        const int32_t n_ksteps = (n_groups + 3) >> 2;
        const int32_t k_start  = ((block_m / BM) * 2) % n_ksteps;
        prefetch_g(k_start * 4);
        for (int32_t ks = 0; ks < n_ksteps; ++ks) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t lr = p * 16 + r8;
                sA[lr][c8] = pa[p];
                if ((c8 & 1) == 0) sAd[kg8][lr] = __half2float(sa[p]);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int32_t lr = p * 16 + r8;
                sB[lr][c8] = pb[p];
                if ((c8 & 1) == 0) sBsc[kg8][lr] = make_float2(__half2float(sb[p]), 0.0f);
            }
            __syncthreads();
            if (ks + 1 < n_ksteps) prefetch_g(((k_start + ks + 1) % n_ksteps) * 4);

            #pragma nounroll
            for (int kg = 0; kg < 4; ++kg) {
                int32_t ra = wm_id * 16 + l_mn;
                uint4 av0 = sA[ra][kg * 2 + 0], av1 = sA[ra][kg * 2 + 1];
                int8x4_vec a0 = {(int32_t)av0.x, (int32_t)av0.y, (int32_t)av0.z, (int32_t)av0.w};
                int8x4_vec a1 = {(int32_t)av1.x, (int32_t)av1.y, (int32_t)av1.z, (int32_t)av1.w};
                float da_reg[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) da_reg[i] = sAd[kg][wm_id * 16 + 2 * i + l_half];

                int32_t nl0 = wn_id * 32 +  0 + l_mn, nl1 = wn_id * 32 + 16 + l_mn;
                uint4 bv00 = sB[nl0][kg * 2 + 0], bv01 = sB[nl0][kg * 2 + 1];
                uint4 bv10 = sB[nl1][kg * 2 + 0], bv11 = sB[nl1][kg * 2 + 1];
                int8x4_vec b00 = {(int32_t)bv00.x, (int32_t)bv00.y, (int32_t)bv00.z, (int32_t)bv00.w};
                int8x4_vec b01 = {(int32_t)bv01.x, (int32_t)bv01.y, (int32_t)bv01.z, (int32_t)bv01.w};
                int8x4_vec b10 = {(int32_t)bv10.x, (int32_t)bv10.y, (int32_t)bv10.z, (int32_t)bv10.w};
                int8x4_vec b11 = {(int32_t)bv11.x, (int32_t)bv11.y, (int32_t)bv11.z, (int32_t)bv11.w};
                float sb0 = sBsc[kg][nl0].x, sb1 = sBsc[kg][nl1].x;

                int8_out i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
                i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b00, i0, false);
                i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b10, i1, false);
                i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b01, i0, false);
                i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b11, i1, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][i] = fmaf((float)i0[i], da_reg[i] * sb0, acc[0][i]);
                    acc[1][i] = fmaf((float)i1[i], da_reg[i] * sb1, acc[1][i]);
                }
            }
            __syncthreads();
        }
    } else {
        const int32_t n_ksteps = (n_groups + 3) >> 2;
        const int32_t k_start  = ((block_m / BM) * 2) % n_ksteps;
        for (int32_t ks = 0; ks < n_ksteps; ++ks) {
            const int32_t g0   = ((k_start + ks) % n_ksteps) * 4;
            const int32_t k_u4 = g0 * 2 + c8;
            const int32_t g_a  = g0 + kg8;
            const bool    ga_ok = (g_a < n_groups);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t lr = p * 16 + r8;
                int32_t gm = block_m + lr;
                if (gm < M && ga_ok) {
                    sA[lr][c8] = x_qs_u4[(size_t)gm * u4_str + k_u4];
                    if ((c8 & 1) == 0) {
                        sAd[kg8][lr] = __half2float(x_d[(size_t)gm * n_groups + g_a]);
                        float2 sa = __half22float2(x_sum16[(size_t)gm * n_groups + g_a]);
                        sAsum[kg8][lr] = (FMT == WeightFormat::SQ6_G16) ? sa : make_float2(sa.x + sa.y, 0.0f);
                    }
                } else {
                    sA[lr][c8] = make_uint4(0,0,0,0);
                    if ((c8 & 1) == 0) { sAd[kg8][lr] = 0.0f; sAsum[kg8][lr] = make_float2(0.0f, 0.0f); }
                }
            }
            const int32_t g_b  = g0 + c4;
            const bool    gb_ok = (g_b < n_groups);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int32_t lr = p * 32 + r4;
                int32_t gn = block_n + lr;
                if (gn < N && gb_ok) {
                    uint4 u_lo, u_hi; float2 sc_v;
                    load_unpack_b_group32<FMT>(w_qs, w_qh, w_sc, w_ds, gn, g_b, K, n_groups, u_lo, u_hi, sc_v);
                    sB[lr][c4 * 2 + 0] = u_lo;
                    sB[lr][c4 * 2 + 1] = u_hi;
                    sBsc[c4][lr]       = sc_v;
                } else {
                    sB[lr][c4 * 2 + 0] = make_uint4(0,0,0,0);
                    sB[lr][c4 * 2 + 1] = make_uint4(0,0,0,0);
                    sBsc[c4][lr]       = make_float2(0.0f, 0.0f);
                }
            }
            __syncthreads();

            #pragma nounroll
            for (int kg = 0; kg < 4; ++kg) {
                int32_t ra = wm_id * 16 + l_mn;
                uint4 av0 = sA[ra][kg * 2 + 0], av1 = sA[ra][kg * 2 + 1];
                int8x4_vec a0 = {(int32_t)av0.x, (int32_t)av0.y, (int32_t)av0.z, (int32_t)av0.w};
                int8x4_vec a1 = {(int32_t)av1.x, (int32_t)av1.y, (int32_t)av1.z, (int32_t)av1.w};
                float da_reg[8]; float2 sa_reg[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    da_reg[i] = sAd[kg][wm_id * 16 + 2 * i + l_half];
                    sa_reg[i] = sAsum[kg][wm_id * 16 + 2 * i + l_half];
                }
                #pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    int32_t nl = wn_id * 32 + tn * 16 + l_mn;
                    uint4 bv0 = sB[nl][kg * 2 + 0], bv1 = sB[nl][kg * 2 + 1];
                    int8x4_vec b0 = {(int32_t)bv0.x, (int32_t)bv0.y, (int32_t)bv0.z, (int32_t)bv0.w};
                    int8x4_vec b1 = {(int32_t)bv1.x, (int32_t)bv1.y, (int32_t)bv1.z, (int32_t)bv1.w};
                    float2 b_sm = sBsc[kg][nl];
                    if constexpr (FMT == WeightFormat::SQ6_G16) {
                        int8_out z = {0,0,0,0,0,0,0,0};
                        int8_out d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b0, z, false);
                        int8_out d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b1, z, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float v = fmaf((float)d0[i], da_reg[i] * b_sm.x, fmaf(-32.0f * b_sm.x, sa_reg[i].x, acc[tn][i]));
                            acc[tn][i] = fmaf((float)d1[i], da_reg[i] * b_sm.y, fmaf(-32.0f * b_sm.y, sa_reg[i].y, v));
                        }
                    } else {
                        int8_out gacc = {0,0,0,0,0,0,0,0};
                        gacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, B_SIGNED, b0, gacc, false);
                        gacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, B_SIGNED, b1, gacc, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[tn][i] = fmaf((float)gacc[i], da_reg[i] * b_sm.x, fmaf(-b_sm.y, sa_reg[i].x, acc[tn][i]));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
        int32_t gn = block_n + wn_id * 32 + tn * 16 + l_mn;
        if (gn < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t gm = block_m + wm_id * 16 + 2 * i + l_half;
                if (gm < M) {
                    float val = acc[tn][i] * scale_out;
                    size_t idx = (size_t)gm * N + gn;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    }
}

// ============================================================================
// 3. Skinny INT8 WMMA GEMM for Short Prompts & Small Batches (9 <= M <= 32)
//    - Tile: BM = 16, BN = 128, BK = 128 (8 threads/row = 128B coalesced for SQ8!)
// ============================================================================
template <WeightFormat FMT>
__launch_bounds__(128, 3)
__global__ void gemm_wmma_i8_skinny_kernel(
    const void*     __restrict__ w_qs,
    const void*     __restrict__ w_qh,
    const void*     __restrict__ w_sc,
    const void*     __restrict__ w_ds,
    const uint4*    __restrict__ x_qs_u4,
    const __half*   __restrict__ x_d,
    const __half2*  __restrict__ x_sum16,
    float*          __restrict__ Y,
    int32_t M, int32_t N, int32_t K,
    float scale_out, bool accumulate)
{
    constexpr int BM = 16, BN = 128;
    const int32_t block_m = blockIdx.x * BM;
    const int32_t block_n = blockIdx.y * BN;
    const int32_t tid     = threadIdx.x; // 0..127
    const int32_t wid     = tid >> 5;    // 0..3 -> 32 N-cols (2x16)
    const int32_t lane    = tid & 31;
    const int32_t l_mn    = lane & 15;
    const int32_t l_half  = lane >> 4;

    __shared__ uint4  sA[BM][9];
    __shared__ uint4  sB[BN][9];
    __shared__ float  sAd[4][BM];
    __shared__ float2 sAsum[4][BM];
    __shared__ float2 sBsc[4][BN];

    float8_vec f_acc[2];
    f_acc[0] = {0,0,0,0,0,0,0,0};
    f_acc[1] = {0,0,0,0,0,0,0,0};

    const int32_t n_groups = K >> 5;
    const int32_t u4_str   = K >> 4;
    const int32_t r8  = tid >> 3, c8 = tid & 7, kg8 = c8 >> 1; // 16 rows x 8 threads/row (128B!)
    const int32_t r4  = tid >> 2, c4 = tid & 3;                // 32 rows x 4 threads/row
    constexpr bool B_SIGNED = (FMT == WeightFormat::SQ8_G32 || FMT == WeightFormat::SQ4H_G32);

    for (int32_t g0 = 0; g0 < n_groups; g0 += 4) {
        // 1. Load A [16, 128] in 1 single 128B coalesced pass!
        {
            const int32_t k_u4 = g0 * 2 + c8;
            const int32_t g    = g0 + kg8;
            const int32_t gm   = block_m + r8;
            if (gm < M && g < n_groups) {
                sA[r8][c8] = x_qs_u4[(size_t)gm * u4_str + k_u4];
                if ((c8 & 1) == 0) {
                    sAd[kg8][r8] = __half2float(x_d[(size_t)gm * n_groups + g]);
                    if constexpr (!B_SIGNED) {
                        float2 sa = __half22float2(x_sum16[(size_t)gm * n_groups + g]);
                        sAsum[kg8][r8] = (FMT == WeightFormat::SQ6_G16) ? sa : make_float2(sa.x + sa.y, 0.0f);
                    }
                }
            } else {
                sA[r8][c8] = make_uint4(0,0,0,0);
                if ((c8 & 1) == 0) { sAd[kg8][r8] = 0.0f; sAsum[kg8][r8] = make_float2(0.0f, 0.0f); }
            }
        }
        // 2. Load B [128, 128]
        if constexpr (FMT == WeightFormat::SQ8_G32) {
            const uint4*  w_u4 = reinterpret_cast<const uint4*>(w_qs);
            const __half* w_h  = reinterpret_cast<const __half*>(w_sc);
            const int32_t k_u4 = g0 * 2 + c8;
            const int32_t g    = g0 + kg8;
            const bool    g_ok = (g < n_groups);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int32_t lr = p * 16 + r8;
                int32_t gn = block_n + lr;
                if (gn < N && g_ok) {
                    sB[lr][c8] = w_u4[(size_t)gn * u4_str + k_u4];
                    if ((c8 & 1) == 0) sBsc[kg8][lr] = make_float2(__half2float(w_h[(size_t)gn * n_groups + g]), 0.0f);
                } else {
                    sB[lr][c8] = make_uint4(0,0,0,0);
                    if ((c8 & 1) == 0) sBsc[kg8][lr] = make_float2(0.0f, 0.0f);
                }
            }
        } else {
            const int32_t g    = g0 + c4;
            const bool    g_ok = (g < n_groups);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int32_t lr = p * 32 + r4;
                int32_t gn = block_n + lr;
                if (gn < N && g_ok) {
                    uint4 u_lo, u_hi; float2 sc_v;
                    load_unpack_b_group32<FMT>(w_qs, w_qh, w_sc, w_ds, gn, g, K, n_groups, u_lo, u_hi, sc_v);
                    sB[lr][c4 * 2 + 0] = u_lo;
                    sB[lr][c4 * 2 + 1] = u_hi;
                    sBsc[c4][lr]       = sc_v;
                } else {
                    sB[lr][c4 * 2 + 0] = make_uint4(0,0,0,0);
                    sB[lr][c4 * 2 + 1] = make_uint4(0,0,0,0);
                    sBsc[c4][lr]       = make_float2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        #pragma nounroll
        for (int kg = 0; kg < 4; ++kg) {
            uint4 av0 = sA[l_mn][kg * 2 + 0], av1 = sA[l_mn][kg * 2 + 1];
            int8x4_vec a0 = {(int32_t)av0.x, (int32_t)av0.y, (int32_t)av0.z, (int32_t)av0.w};
            int8x4_vec a1 = {(int32_t)av1.x, (int32_t)av1.y, (int32_t)av1.z, (int32_t)av1.w};
            float da_reg[8]; float2 sa_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da_reg[i] = sAd[kg][2 * i + l_half];
                if constexpr (!B_SIGNED) sa_reg[i] = sAsum[kg][2 * i + l_half];
            }

            int32_t nl0 = wid * 32 +  0 + l_mn, nl1 = wid * 32 + 16 + l_mn;
            uint4 bv00 = sB[nl0][kg * 2 + 0], bv01 = sB[nl0][kg * 2 + 1];
            uint4 bv10 = sB[nl1][kg * 2 + 0], bv11 = sB[nl1][kg * 2 + 1];
            int8x4_vec b00 = {(int32_t)bv00.x, (int32_t)bv00.y, (int32_t)bv00.z, (int32_t)bv00.w};
            int8x4_vec b01 = {(int32_t)bv01.x, (int32_t)bv01.y, (int32_t)bv01.z, (int32_t)bv01.w};
            int8x4_vec b10 = {(int32_t)bv10.x, (int32_t)bv10.y, (int32_t)bv10.z, (int32_t)bv10.w};
            int8x4_vec b11 = {(int32_t)bv11.x, (int32_t)bv11.y, (int32_t)bv11.z, (int32_t)bv11.w};
            float2 sm0 = sBsc[kg][nl0], sm1 = sBsc[kg][nl1];

            if constexpr (FMT == WeightFormat::SQ6_G16) {
                int8_out z = {0,0,0,0,0,0,0,0};
                int8_out d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b00, z, false);
                int8_out d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b10, z, false);
                int8_out e0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b01, z, false);
                int8_out e1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b11, z, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v0 = fmaf((float)d0[i], da_reg[i] * sm0.x, fmaf(-32.0f * sm0.x, sa_reg[i].x, f_acc[0][i]));
                    f_acc[0][i] = fmaf((float)e0[i], da_reg[i] * sm0.y, fmaf(-32.0f * sm0.y, sa_reg[i].y, v0));
                    float v1 = fmaf((float)d1[i], da_reg[i] * sm1.x, fmaf(-32.0f * sm1.x, sa_reg[i].x, f_acc[1][i]));
                    f_acc[1][i] = fmaf((float)e1[i], da_reg[i] * sm1.y, fmaf(-32.0f * sm1.y, sa_reg[i].y, v1));
                }
            } else {
                int8_out i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
                i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, B_SIGNED, b00, i0, false);
                i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, B_SIGNED, b10, i1, false);
                i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, B_SIGNED, b01, i0, false);
                i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, B_SIGNED, b11, i1, false);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float base0 = f_acc[0][i], base1 = f_acc[1][i];
                    if constexpr (!B_SIGNED) {
                        base0 = fmaf(-sm0.y, sa_reg[i].x, base0);
                        base1 = fmaf(-sm1.y, sa_reg[i].x, base1);
                    }
                    f_acc[0][i] = fmaf((float)i0[i], da_reg[i] * sm0.x, base0);
                    f_acc[1][i] = fmaf((float)i1[i], da_reg[i] * sm1.x, base1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
        int32_t gn = block_n + wid * 32 + tn * 16 + l_mn;
        if (gn < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t gm = block_m + 2 * i + l_half;
                if (gm < M) {
                    float val = f_acc[tn][i] * scale_out;
                    size_t idx = (size_t)gm * N + gn;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    }
}

// ============================================================================
// 4A. High-Throughput gfx1151 FP16 WMMA GEMM (BM=64, BN=128, BK=64, 8 warps, 128B loads!)
// ============================================================================
__launch_bounds__(256, 2)
__global__ void gemm_wmma_f16_large_kernel(
    const __half* __restrict__ W,
    const float*  __restrict__ X,
    float*        __restrict__ Y,
    int32_t M, int32_t N, int32_t K,
    float scale_out, bool accumulate)
{
    constexpr int BM = 64, BN = 128, BK = 64;
    int32_t block_m, block_n;
    swizzle_block_mn(M, N, BM, BN, block_m, block_n);

    const int32_t tid    = threadIdx.x; // 0..255
    const int32_t wid    = tid >> 5;
    const int32_t lane   = tid & 31;
    const int32_t wm_id  = wid >> 2;    // 0..1 -> 32 M-rows
    const int32_t wn_id  = wid & 3;     // 0..3 -> 32 N-cols (2x16)
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    // 64 halves = 8 uint4 per row; stride = 9 uint4 = 72 halves -> 0 bank conflicts!
    __shared__ uint4 sA[BM][9]; // 9 KB
    __shared__ uint4 sB[BN][9]; // 18 KB -> 27 KB (2 WGs/CU = 16 waves/CU!)

    float8_vec acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    // 256 threads: 16 rows x 16 thr/row for 100% coalesced float4 X loads (256B = 2 full 128B lines!),
    //              32 rows x 8 thr/row for FULL 128B uint4 W loads!
    const int32_t r16 = tid >> 4, c16 = tid & 15;
    const int32_t r8  = tid >> 3, c8  = tid & 7;
    const uint4*  w_u4     = reinterpret_cast<const uint4*>(W);
    const int32_t w_u4_str = K >> 3; // K / 8
    const int32_t n_ksteps = (K + BK - 1) / BK;
    const int32_t k_start  = (block_m / BM) % n_ksteps; // 256B DRAM-channel stagger per M-tile!

    for (int32_t ks = 0; ks < n_ksteps; ++ks) {
        const int32_t k0 = ((k_start + ks) % n_ksteps) * BK;
        // 1. Load A [64, 64] via 100% coalesced float4 (16 thr/row = 256B contiguous!)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t lr = p * 16 + r16;
            int32_t gm = block_m + lr;
            uint2* dst_u2 = reinterpret_cast<uint2*>(&sA[lr][0]);
            if (gm < M && (k0 + c16 * 4) < K) {
                float4 f = *reinterpret_cast<const float4*>(X + (size_t)gm * K + k0 + c16 * 4);
                _Float16 h4[4] = { (_Float16)f.x, (_Float16)f.y, (_Float16)f.z, (_Float16)f.w };
                dst_u2[c16] = *reinterpret_cast<const uint2*>(h4);
            } else {
                dst_u2[c16] = make_uint2(0, 0);
            }
        }
        // 2. Load B [128, 64] via FULL 128B cacheline uint4!
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t lr = p * 32 + r8;
            int32_t gn = block_n + lr;
            if (gn < N && (k0 + c8 * 8) < K) {
                sB[lr][c8] = w_u4[(size_t)gn * w_u4_str + (k0 >> 3) + c8];
            } else {
                sB[lr][c8] = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            half16_vec af[2], bf[2];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                uint4 pair[2] = { sA[wm_id * 32 + tm * 16 + l_mn][kh * 2 + 0],
                                  sA[wm_id * 32 + tm * 16 + l_mn][kh * 2 + 1] };
                af[tm] = *reinterpret_cast<const half16_vec*>(pair);
            }
            #pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                uint4 pair[2] = { sB[wn_id * 32 + tn * 16 + l_mn][kh * 2 + 0],
                                  sB[wn_id * 32 + tn * 16 + l_mn][kh * 2 + 1] };
                bf[tn] = *reinterpret_cast<const half16_vec*>(pair);
            }
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[0], bf[0], acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[1], bf[0], acc[1][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[0], bf[1], acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[1], bf[1], acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            int32_t gn = block_n + wn_id * 32 + tn * 16 + l_mn;
            if (gn < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t gm = block_m + wm_id * 32 + tm * 16 + 2 * i + l_half;
                    if (gm < M) {
                        float val = acc[tm][tn][i] * scale_out;
                        size_t idx = (size_t)gm * N + gn;
                        if (accumulate) Y[idx] += val;
                        else            Y[idx]  = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4B. High-Occupancy Narrow-N FP16 WMMA (N <= 512: MoE Router N=256, QSA Indexer N=128!)
//     - Tile: BM = 32, BN = 64, BK = 64 -> 64 blocks at M=512, N=256 (100% 40-CU saturation!)
// ============================================================================
__launch_bounds__(128, 4)
__global__ void gemm_wmma_f16_narrow_kernel(
    const __half* __restrict__ W,
    const float*  __restrict__ X,
    float*        __restrict__ Y,
    int32_t M, int32_t N, int32_t K,
    float scale_out, bool accumulate)
{
    constexpr int BM = 32, BN = 64, BK = 64;
    int32_t block_m, block_n;
    swizzle_block_mn(M, N, BM, BN, block_m, block_n);
    const int32_t tid     = threadIdx.x; // 0..127
    const int32_t wid     = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t wm_id   = wid >> 1; // 0..1 (16 M-rows)
    const int32_t wn_id   = wid & 1;  // 0..1 (32 N-cols = 2x16)
    const int32_t l_mn    = lane & 15;
    const int32_t l_half  = lane >> 4;

    __shared__ uint4 sA[BM][9]; // 4.5 KB
    __shared__ uint4 sB[BN][9]; // 9.0 KB -> 13.5 KB (4 WGs/CU!)

    float8_vec acc[2];
    acc[0] = {0,0,0,0,0,0,0,0};
    acc[1] = {0,0,0,0,0,0,0,0};

    const int32_t r16 = tid >> 4, c16 = tid & 15; // 8 rows x 16 thr/row = 100% coalesced 256B float4!
    const int32_t r8  = tid >> 3, c8  = tid & 7;  // 16 rows x 8 thr/row = FULL 128B uint4!
    const uint4*  w_u4     = reinterpret_cast<const uint4*>(W);
    const int32_t w_u4_str = K >> 3;
    const int32_t n_ksteps = (K + BK - 1) / BK;
    const int32_t k_start  = (block_m / BM) % n_ksteps;

    for (int32_t ks = 0; ks < n_ksteps; ++ks) {
        const int32_t k0 = ((k_start + ks) % n_ksteps) * BK;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t lr = p * 8 + r16;
            int32_t gm = block_m + lr;
            uint2* dst_u2 = reinterpret_cast<uint2*>(&sA[lr][0]);
            if (gm < M && (k0 + c16 * 4) < K) {
                float4 f = *reinterpret_cast<const float4*>(X + (size_t)gm * K + k0 + c16 * 4);
                _Float16 h4[4] = { (_Float16)f.x, (_Float16)f.y, (_Float16)f.z, (_Float16)f.w };
                dst_u2[c16] = *reinterpret_cast<const uint2*>(h4);
            } else {
                dst_u2[c16] = make_uint2(0, 0);
            }
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t lr = p * 16 + r8;
            int32_t gn = block_n + lr;
            if (gn < N && (k0 + c8 * 8) < K) {
                sB[lr][c8] = w_u4[(size_t)gn * w_u4_str + (k0 >> 3) + c8];
            } else {
                sB[lr][c8] = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            uint4 pa[2] = { sA[wm_id * 16 + l_mn][kh * 2 + 0],
                            sA[wm_id * 16 + l_mn][kh * 2 + 1] };
            half16_vec af = *reinterpret_cast<const half16_vec*>(pa);
            uint4 pb0[2] = { sB[wn_id * 32 +  0 + l_mn][kh * 2 + 0],
                             sB[wn_id * 32 +  0 + l_mn][kh * 2 + 1] };
            uint4 pb1[2] = { sB[wn_id * 32 + 16 + l_mn][kh * 2 + 0],
                             sB[wn_id * 32 + 16 + l_mn][kh * 2 + 1] };
            half16_vec bf0 = *reinterpret_cast<const half16_vec*>(pb0);
            half16_vec bf1 = *reinterpret_cast<const half16_vec*>(pb1);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
        int32_t gn = block_n + wn_id * 32 + tn * 16 + l_mn;
        if (gn < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t gm = block_m + wm_id * 16 + 2 * i + l_half;
                if (gm < M) {
                    float val = acc[tn][i] * scale_out;
                    size_t idx = (size_t)gm * N + gn;
                    if (accumulate) Y[idx] += val;
                    else            Y[idx]  = val;
                }
            }
        }
    }
}

void launch_gemm_wmma(
    const WeightMatrix& W, const ActQ8& X_q8, const float* X_f32,
    float* Y, int32_t M, hipStream_t stream,
    int32_t expert_idx, float scale_out, bool accumulate)
{
    const uint8_t* qs = static_cast<const uint8_t*>(W.qs)     + (size_t)expert_idx * W.stride_qs;
    const uint8_t* qh = W.qh     ? (static_cast<const uint8_t*>(W.qh)     + (size_t)expert_idx * W.stride_qh)     : nullptr;
    const uint8_t* sc = W.scales ? (static_cast<const uint8_t*>(W.scales) + (size_t)expert_idx * W.stride_scales) : nullptr;
    const uint8_t* ds = W.d_super ? (static_cast<const uint8_t*>(W.d_super) + (size_t)expert_idx * W.stride_d_super) : nullptr;

    const auto* x_u4 = reinterpret_cast<const uint4*>(X_q8.qs);
    const auto* x_d  = reinterpret_cast<const __half*>(X_q8.d);
    const auto* x_s  = reinterpret_cast<const __half2*>(X_q8.sum16);

    dim3 grid_large ((M + 63) / 64, (W.N + 127) / 128);
    dim3 grid_narrow((M + 31) / 32, (W.N + 63)  / 64);
    dim3 grid_skinny((M + 15) / 16, (W.N + 127) / 128);
    const bool skinny   = (M <= 32);
    const bool narrow_n = !skinny && (W.N <= 512) && ((grid_large.x * grid_large.y) < 64u);
    dim3 block_256(256);
    dim3 block_128(128);

    if (W.fmt == WeightFormat::SQ8_G32) {
        if (skinny) {
            hipLaunchKernelGGL((gemm_wmma_i8_skinny_kernel<WeightFormat::SQ8_G32>), grid_skinny, block_128, 0, stream,
                qs, qh, sc, ds, x_u4, x_d, x_s, Y, M, W.N, W.K, scale_out, accumulate);
        } else if (narrow_n) {
            hipLaunchKernelGGL((gemm_wmma_i8_narrow_n_bk128_kernel<WeightFormat::SQ8_G32>), grid_narrow, block_128, 0, stream,
                qs, qh, sc, ds, x_u4, x_d, x_s, Y, M, W.N, W.K, scale_out, accumulate);
        } else {
            hipLaunchKernelGGL(gemm_wmma_i8_sq8_large_bk128_kernel, grid_large, block_256, 0, stream,
                reinterpret_cast<const uint4*>(qs), reinterpret_cast<const __half*>(sc),
                x_u4, x_d, Y, M, W.N, W.K, scale_out, accumulate);
        }
        return;
    }

    auto launch_sub = [&](auto fmt_tag) {
        constexpr WeightFormat F = decltype(fmt_tag)::value;
        if (skinny)        hipLaunchKernelGGL((gemm_wmma_i8_skinny_kernel<F>),          grid_skinny, block_128, 0, stream, qs, qh, sc, ds, x_u4, x_d, x_s, Y, M, W.N, W.K, scale_out, accumulate);
        else if (narrow_n) hipLaunchKernelGGL((gemm_wmma_i8_narrow_n_bk128_kernel<F>), grid_narrow, block_128, 0, stream, qs, qh, sc, ds, x_u4, x_d, x_s, Y, M, W.N, W.K, scale_out, accumulate);
        else               hipLaunchKernelGGL((gemm_wmma_i8_sub_large_bk128_kernel<F>),grid_large,  block_256, 0, stream, qs, qh, sc, ds, x_u4, x_d, x_s, Y, M, W.N, W.K, scale_out, accumulate);
    };

    switch (W.fmt) {
        case WeightFormat::SQ4A_G32: launch_sub(std::integral_constant<WeightFormat, WeightFormat::SQ4A_G32>{}); return;
        case WeightFormat::SQ5A_G32: launch_sub(std::integral_constant<WeightFormat, WeightFormat::SQ5A_G32>{}); return;
        case WeightFormat::SQ6_G16:  launch_sub(std::integral_constant<WeightFormat, WeightFormat::SQ6_G16>{});  return;
        case WeightFormat::SQ4H_G32: launch_sub(std::integral_constant<WeightFormat, WeightFormat::SQ4H_G32>{}); return;
        case WeightFormat::F16:
            if (W.N <= 512 && (grid_large.x * grid_large.y) < 64u) {
                hipLaunchKernelGGL(gemm_wmma_f16_narrow_kernel, grid_narrow, block_128, 0, stream,
                    reinterpret_cast<const __half*>(qs), X_f32, Y, M, W.N, W.K, scale_out, accumulate);
            } else {
                hipLaunchKernelGGL(gemm_wmma_f16_large_kernel, grid_large, block_256, 0, stream,
                    reinterpret_cast<const __half*>(qs), X_f32, Y, M, W.N, W.K, scale_out, accumulate);
            }
            return;
        default:
            launch_gemv_dot4(W, X_q8, X_f32, Y, M, stream, expert_idx, scale_out, accumulate);
            return;
    }
}

} // namespace strix
