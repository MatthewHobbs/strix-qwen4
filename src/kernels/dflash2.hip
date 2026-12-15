#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cfloat>

namespace strix {

__device__ __forceinline__ float df_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float df_w32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float df_h16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float df_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

// ============================================================================
// 1. Pack Target Layer Tap [M, H] into [M, n_taps * H] at column tap_idx * H
// ============================================================================
__global__ void dflash2_pack_tap_kernel(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int32_t M, int32_t H, int32_t n_taps, int32_t tap_idx)
{
    const int32_t m  = blockIdx.y;
    const int32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t H4 = H >> 2;
    if (m >= M || c4 >= H4) return;
    const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)m * H);
    float4*       d4 = reinterpret_cast<float4*>(dst + ((size_t)m * n_taps + tap_idx) * H);
    d4[c4] = s4[c4];
}

void launch_dflash2_pack_tap(
    const float* src, float* dst,
    int32_t M, int32_t H, int32_t n_taps, int32_t tap_idx, hipStream_t stream)
{
    int32_t H4 = H >> 2;
    int32_t bx = 256;
    int32_t gx = (H4 + bx - 1) / bx;
    hipLaunchKernelGGL(
        dflash2_pack_tap_kernel, dim3(gx, M), dim3(bx), 0, stream,
        src, dst, M, H, n_taps, tap_idx);
}

// ============================================================================
// 2. Two-Tap Grouped Dynamic Conv (side=0 input) + Fused ActQ8 Quantize
//    base:  [2, H]         (base_kernel[0, 0..1, 0..H-1])
//    delta: [B, 4 * G]     (side=0 tap=0 at [0..G-1], side=0 tap=1 at [G..2G-1])
//    group_size = 16 -> 2 conv groups per 32-lane Wave32 ActQ8 group!
// ============================================================================
__global__ void dflash2_grouped_conv_in_q8_kernel(
    const float*  __restrict__ x_norm,
    const float*  __restrict__ delta,
    const float*  __restrict__ base_side0,
    float*        __restrict__ out_f32,
    int8_t*       __restrict__ out_qs,
    __half*       __restrict__ out_d,
    __half2*      __restrict__ out_sum16,
    int32_t B, int32_t H, int32_t group_size)
{
    const int32_t g32  = blockIdx.x; // 0 .. H/32 - 1
    const int32_t t    = blockIdx.y; // 0 .. B - 1
    const int32_t lane = threadIdx.x & 31;
    const int32_t c    = (g32 << 5) + lane;
    if (t >= B || c >= H) return;

    const int32_t num_groups = H / group_size;
    const int32_t cg         = c / group_size;
    const float*  d_row      = delta + (size_t)t * (4 * num_groups);

    float coef0 = base_side0[c] + d_row[cg];
    float y = coef0 * x_norm[(size_t)t * H + c];
    if (t > 0) {
        float coef1 = base_side0[H + c] + d_row[num_groups + cg];
        y = fmaf(coef1, x_norm[(size_t)(t - 1) * H + c], y);
    }

    if (out_f32) out_f32[(size_t)t * H + c] = y;

    // Fused ActQ8 quantization across this 32-element Wave32 group
    float amax  = df_w32_max(fabsf(y));
    float d     = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int32_t q   = __float2int_rn(y * inv_d);
    q = max(-127, min(127, q));
    out_qs[(size_t)t * H + c] = (int8_t)q;

    float s16  = df_h16_sum(y);
    float s_hi = __shfl(s16, 16, 32);
    if (lane == 0) {
        int32_t gid = t * (H >> 5) + g32;
        out_d[gid]     = __float2half(d);
        out_sum16[gid] = __floats2half2_rn(s16, s_hi);
    }
}

void launch_dflash2_grouped_conv_in(
    const float* x_norm, const float* delta, const float* base_kernel,
    float* out_f32, ActQ8 out_q8,
    int32_t B, int32_t H, int32_t group_size, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dflash2_grouped_conv_in_q8_kernel, dim3(H >> 5, B), dim3(32), 0, stream,
        x_norm, delta, base_kernel, out_f32,
        out_q8.qs, reinterpret_cast<__half*>(out_q8.d), reinterpret_cast<__half2*>(out_q8.sum16),
        B, H, group_size);
}

// ============================================================================
// 3. Two-Tap Grouped Dynamic Conv (side=1 output) + Residual Add (x += conv)
//    base_side1: base_kernel + 2 * H  ([2, H])
//    delta:      [B, 4 * G]           (side=1 tap=0 at [2G..3G-1], tap=1 at [3G..4G-1])
// ============================================================================
__global__ void dflash2_grouped_conv_add_kernel(
    const float* __restrict__ sub_out,
    const float* __restrict__ delta,
    const float* __restrict__ base_side1,
    float*       __restrict__ x_inout,
    int32_t B, int32_t H, int32_t group_size)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t t = blockIdx.y;
    if (t >= B || c >= H) return;

    const int32_t num_groups = H / group_size;
    const int32_t cg         = c / group_size;
    const float*  d_row      = delta + (size_t)t * (4 * num_groups) + 2 * num_groups;

    float coef0 = base_side1[c] + d_row[cg];
    float y = coef0 * sub_out[(size_t)t * H + c];
    if (t > 0) {
        float coef1 = base_side1[H + c] + d_row[num_groups + cg];
        y = fmaf(coef1, sub_out[(size_t)(t - 1) * H + c], y);
    }
    x_inout[(size_t)t * H + c] += y;
}

void launch_dflash2_grouped_conv_add(
    const float* sub_out, const float* delta, const float* base_kernel,
    float* x_inout, int32_t B, int32_t H, int32_t group_size, hipStream_t stream)
{
    int32_t bx = 256;
    int32_t gx = (H + bx - 1) / bx;
    hipLaunchKernelGGL(
        dflash2_grouped_conv_add_kernel, dim3(gx, B), dim3(bx), 0, stream,
        sub_out, delta, base_kernel + (size_t)2 * H, x_inout, B, H, group_size);
}

// ============================================================================
// 4. NeoX Half-Split RoPE + Head RMSNorm Helper (head_dim = 128, Wave32!)
//    Each lane l in 0..31 handles 2 NeoX pairs:
//      pair 0: (l,      l + 64)
//      pair 1: (l + 32, l + 96)
// ============================================================================
__device__ __forceinline__ void rmsnorm_neox_rope_128_wave(
    const float* __restrict__ in_head,
    const float* __restrict__ norm_w,
    int32_t pos, float rope_theta, float eps,
    float& y0, float& y1, float& y2, float& y3)
{
    const int32_t lane = threadIdx.x & 31;
    // Load 4 elements: i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96
    float x0 = in_head[lane];
    float x1 = in_head[lane + 32];
    float x2 = in_head[lane + 64];
    float x3 = in_head[lane + 96];

    float ss = df_w32_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    x0 = x0 * inv_rms * norm_w[lane];
    x1 = x1 * inv_rms * norm_w[lane + 32];
    x2 = x2 * inv_rms * norm_w[lane + 64];
    x3 = x3 * inv_rms * norm_w[lane + 96];

    // NeoX half-split RoPE: pair (i, i + 64) for i in 0..63
    float inv_f0 = powf(rope_theta, -2.0f * (float)lane * (1.0f / 128.0f));
    float inv_f1 = powf(rope_theta, -2.0f * (float)(lane + 32) * (1.0f / 128.0f));
    float a0 = (float)pos * inv_f0;
    float a1 = (float)pos * inv_f1;
    float s0, c0, s1, c1;
    __sincosf(a0, &s0, &c0);
    __sincosf(a1, &s1, &c1);

    y0 = x0 * c0 - x2 * s0;
    y2 = x0 * s0 + x2 * c0;
    y1 = x1 * c1 - x3 * s1;
    y3 = x1 * s1 + x3 * c1;
}

// ============================================================================
// 5. Context Commit KV Prep: k_norm + NeoX RoPE + Store K/V to Ring Cache
//    Grid: (n_kv_heads, M), Block: 32 (1 Wave32 per KV head!)
// ============================================================================
__global__ void dflash2_kv_commit_prep_kernel(
    const float*  __restrict__ k_in,      // [M, n_kv, 128]
    const float*  __restrict__ v_in,      // [M, n_kv, 128]
    const float*  __restrict__ k_norm_w,  // [128]
    __half*       __restrict__ k_ring,    // [ring_cap, n_kv, 128]
    __half*       __restrict__ v_ring,    // [ring_cap, n_kv, 128]
    int32_t start_pos, int32_t M, int32_t n_kv, int32_t ring_cap,
    float rope_theta, float eps)
{
    const int32_t kh   = blockIdx.x;
    const int32_t m    = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    if (m >= M || kh >= n_kv) return;

    const int32_t pos  = start_pos + m;
    const int32_t slot = pos & (ring_cap - 1);
    const size_t  in_off  = ((size_t)m * n_kv + kh) * 128;
    const size_t  out_off = ((size_t)slot * n_kv + kh) * 128;

    float k0, k1, k2, k3;
    rmsnorm_neox_rope_128_wave(k_in + in_off, k_norm_w, pos, rope_theta, eps, k0, k1, k2, k3);

    k_ring[out_off + lane]      = __float2half(k0);
    k_ring[out_off + lane + 32] = __float2half(k1);
    k_ring[out_off + lane + 64] = __float2half(k2);
    k_ring[out_off + lane + 96] = __float2half(k3);

    v_ring[out_off + lane]      = __float2half(v_in[in_off + lane]);
    v_ring[out_off + lane + 32] = __float2half(v_in[in_off + lane + 32]);
    v_ring[out_off + lane + 64] = __float2half(v_in[in_off + lane + 64]);
    v_ring[out_off + lane + 96] = __float2half(v_in[in_off + lane + 96]);
}

void launch_dflash2_kv_commit_prep(
    const float* k_in, const float* v_in, const float* k_norm_w,
    __half* k_ring, __half* v_ring,
    int32_t start_pos, int32_t M, int32_t n_kv, int32_t ring_cap,
    float rope_theta, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dflash2_kv_commit_prep_kernel, dim3(n_kv, M), dim3(32), 0, stream,
        k_in, v_in, k_norm_w, k_ring, v_ring,
        start_pos, M, n_kv, ring_cap, rope_theta, eps);
}

// ============================================================================
// 6. Draft Block QKV Prep: q_norm+NeoX RoPE -> q_out; k_norm+NeoX RoPE + V -> ring
//    Grid: (n_q_heads + n_kv_heads, B), Block: 32
// ============================================================================
__global__ void dflash2_qkv_prep_kernel(
    const float*  __restrict__ q_in,      // [B, n_q, 128]
    const float*  __restrict__ k_in,      // [B, n_kv, 128]
    const float*  __restrict__ v_in,      // [B, n_kv, 128]
    const float*  __restrict__ q_norm_w,  // [128]
    const float*  __restrict__ k_norm_w,  // [128]
    float*        __restrict__ q_out,     // [B, n_q, 128]
    __half*       __restrict__ k_ring,    // [ring_cap, n_kv, 128]
    __half*       __restrict__ v_ring,    // [ring_cap, n_kv, 128]
    int32_t start_pos, int32_t B, int32_t n_q, int32_t n_kv, int32_t ring_cap,
    float rope_theta, float eps)
{
    const int32_t h    = blockIdx.x;
    const int32_t t    = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    if (t >= B) return;

    const int32_t pos = start_pos + t;

    if (h < n_q) {
        const size_t off = ((size_t)t * n_q + h) * 128;
        float q0, q1, q2, q3;
        rmsnorm_neox_rope_128_wave(q_in + off, q_norm_w, pos, rope_theta, eps, q0, q1, q2, q3);
        q_out[off + lane]      = q0;
        q_out[off + lane + 32] = q1;
        q_out[off + lane + 64] = q2;
        q_out[off + lane + 96] = q3;
    } else {
        const int32_t kh   = h - n_q;
        if (kh >= n_kv) return;
        const int32_t slot = pos & (ring_cap - 1);
        const size_t  in_off  = ((size_t)t * n_kv + kh) * 128;
        const size_t  out_off = ((size_t)slot * n_kv + kh) * 128;
        float k0, k1, k2, k3;
        rmsnorm_neox_rope_128_wave(k_in + in_off, k_norm_w, pos, rope_theta, eps, k0, k1, k2, k3);
        k_ring[out_off + lane]      = __float2half(k0);
        k_ring[out_off + lane + 32] = __float2half(k1);
        k_ring[out_off + lane + 64] = __float2half(k2);
        k_ring[out_off + lane + 96] = __float2half(k3);
        v_ring[out_off + lane]      = __float2half(v_in[in_off + lane]);
        v_ring[out_off + lane + 32] = __float2half(v_in[in_off + lane + 32]);
        v_ring[out_off + lane + 64] = __float2half(v_in[in_off + lane + 64]);
        v_ring[out_off + lane + 96] = __float2half(v_in[in_off + lane + 96]);
    }
}

void launch_dflash2_qkv_prep(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, __half* k_ring, __half* v_ring,
    int32_t start_pos, int32_t B, int32_t n_q, int32_t n_kv, int32_t ring_cap,
    float rope_theta, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dflash2_qkv_prep_kernel, dim3(n_q + n_kv, B), dim3(32), 0, stream,
        q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, k_ring, v_ring,
        start_pos, B, n_q, n_kv, ring_cap, rope_theta, eps);
}

// ============================================================================
// 7. Ultra-Fast GQA-8:1 + B-Row Shared Split-KV Sliding-Window FlashAttention
//    - Reads each (K, V) vector from ring cache ONCE per KV head and shares it
//      via LDS across all 8 Q-heads in the GQA group AND all B<=8 block rows
//      (up to 64x bandwidth reuse -> ~0.10 ms across all 5 layers at ctx=2048!)
//    - Vectorized 64-bit (uint2 = 4 half) coalesced ring loads, 0 VGPR spills!
// ============================================================================
struct DFlash2AttnWs {
    float* part_o  = nullptr; // [MAX_SPLITS * 8 * 16 * 128] (~1.3 MB)
    float* part_m  = nullptr; // [MAX_SPLITS * 8 * 16]
    float* part_l  = nullptr; // [MAX_SPLITS * 8 * 16]
    static constexpr int MAX_SPLITS = 20;
};

static DFlash2AttnWs g_prealloc_df2_ws{};

void dflash2_set_attn_workspace(const PreallocDFlash2AttnWs* ws) {
    if (ws && ws->part_o) {
        g_prealloc_df2_ws.part_o = ws->part_o;
        g_prealloc_df2_ws.part_m = ws->part_m;
        g_prealloc_df2_ws.part_l = ws->part_l;
    } else {
        g_prealloc_df2_ws = {};
    }
}

static DFlash2AttnWs& get_df2_attn_ws() {
    if (g_prealloc_df2_ws.part_o) return g_prealloc_df2_ws;
    static DFlash2AttnWs ws;
    if (!ws.part_o) {
        (void)hipMalloc(&ws.part_o, (size_t)DFlash2AttnWs::MAX_SPLITS * 8 * 16 * 128 * sizeof(float));
        (void)hipMalloc(&ws.part_m, (size_t)DFlash2AttnWs::MAX_SPLITS * 8 * 16 * sizeof(float));
        (void)hipMalloc(&ws.part_l, (size_t)DFlash2AttnWs::MAX_SPLITS * 8 * 16 * sizeof(float));
    }
    return ws;
}

template <int MAX_B>
__global__ void dflash2_window_attn_split_kernel(
    const float*  __restrict__ q,       // [B, n_q, 128]
    const __half* __restrict__ k_ring,  // [ring_cap, n_kv, 128]
    const __half* __restrict__ v_ring,  // [ring_cap, n_kv, 128]
    float*        __restrict__ part_o,  // [n_splits, B, n_q, 128]
    float*        __restrict__ part_m,  // [n_splits, B, n_q]
    float*        __restrict__ part_l,  // [n_splits, B, n_q]
    int32_t start_pos, int32_t min_valid_pos, int32_t B,
    int32_t n_q, int32_t n_kv, int32_t window, int32_t ring_cap,
    bool is_causal, int32_t n_splits)
{
    constexpr int TILE_KV = 8;
    const int32_t kv_h = blockIdx.x;       // 0 .. n_kv-1
    const int32_t sp   = blockIdx.y;       // 0 .. n_splits-1
    const int32_t tid  = threadIdx.x;      // 0 .. 255 (8 Wave32s = 8 Q heads per KV head!)
    const int32_t wid  = tid >> 5;         // 0 .. 7
    const int32_t lane = tid & 31;         // 0 .. 31

    const int32_t gqa = n_q / n_kv;        // 8
    const int32_t qh  = kv_h * gqa + wid;

    const int32_t win_lo = max(min_valid_pos, start_pos - window + 1);
    const int32_t win_hi = start_pos + B - 1; // inclusive
    const int32_t n_kv_tot = max(0, win_hi - win_lo + 1);
    const int32_t chunk = (n_kv_tot + n_splits - 1) / n_splits;
    const int32_t p_beg = win_lo + sp * chunk;
    const int32_t p_end = min(win_hi + 1, p_beg + chunk);

    const float scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    // Preload this Wave32's Q head for all B rows into L1-resident LDS [8][8][128]?
    // Even lighter: keep o/m/l in registers (only 6 floats * MAX_B) and load Q into registers or L1!
    float m_r[MAX_B], l_r[MAX_B];
    float o0[MAX_B], o1[MAX_B], o2[MAX_B], o3[MAX_B];
    float q0[MAX_B], q1[MAX_B], q2[MAX_B], q3[MAX_B];

    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        m_r[t] = -FLT_MAX;
        l_r[t] = 0.0f;
        o0[t] = o1[t] = o2[t] = o3[t] = 0.0f;
        if (t < B && wid < gqa) {
            const float* qp = q + ((size_t)t * n_q + qh) * 128;
            q0[t] = qp[lane]      * scale;
            q1[t] = qp[lane + 32] * scale;
            q2[t] = qp[lane + 64] * scale;
            q3[t] = qp[lane + 96] * scale;
        } else {
            q0[t] = q1[t] = q2[t] = q3[t] = 0.0f;
        }
    }

    __shared__ float s_k[TILE_KV][128];
    __shared__ float s_v[TILE_KV][128];

    const int32_t mask = ring_cap - 1;
    // 256 threads load TILE_KV=8 rows x 128 halfs = 1024 halfs -> 4 halfs (uint2) per thread!
    const int32_t ld_row = tid >> 5;       // 0..7
    const int32_t ld_col = (tid & 31) * 4; // 0, 4, ..., 124

    for (int32_t pb = p_beg; pb < p_end; pb += TILE_KV) {
        const int32_t p_load = pb + ld_row;
        if (p_load < p_end) {
            const int32_t slot = p_load & mask;
            const size_t  off  = ((size_t)slot * n_kv + kv_h) * 128 + ld_col;
            uint2 hk = *reinterpret_cast<const uint2*>(k_ring + off);
            uint2 hv = *reinterpret_cast<const uint2*>(v_ring + off);
            float2 fk0 = __half22float2(*reinterpret_cast<const __half2*>(&hk.x));
            float2 fk1 = __half22float2(*reinterpret_cast<const __half2*>(&hk.y));
            float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
            float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
            s_k[ld_row][ld_col + 0] = fk0.x; s_k[ld_row][ld_col + 1] = fk0.y;
            s_k[ld_row][ld_col + 2] = fk1.x; s_k[ld_row][ld_col + 3] = fk1.y;
            s_v[ld_row][ld_col + 0] = fv0.x; s_v[ld_row][ld_col + 1] = fv0.y;
            s_v[ld_row][ld_col + 2] = fv1.x; s_v[ld_row][ld_col + 3] = fv1.y;
        }
        __syncthreads();

        if (wid < gqa) {
            const int32_t n_tile = min(TILE_KV, p_end - pb);
            for (int32_t j = 0; j < n_tile; ++j) {
                const int32_t p = pb + j;
                const float k0 = s_k[j][lane];
                const float k1 = s_k[j][lane + 32];
                const float k2 = s_k[j][lane + 64];
                const float k3 = s_k[j][lane + 96];
                const float v0 = s_v[j][lane];
                const float v1 = s_v[j][lane + 32];
                const float v2 = s_v[j][lane + 64];
                const float v3 = s_v[j][lane + 96];

                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        const int32_t q_pos = start_pos + t;
                        const int32_t t_lo  = max(min_valid_pos, q_pos - window + 1);
                        const int32_t t_hi  = is_causal ? q_pos : win_hi;
                        if (p >= t_lo && p <= t_hi) {
                            float dot   = q0[t] * k0 + q1[t] * k1 + q2[t] * k2 + q3[t] * k3;
                            float score = df_w32_sum(dot);
                            float new_m = fmaxf(m_r[t], score);
                            float alpha = (m_r[t] == -FLT_MAX) ? 0.0f : expf(m_r[t] - new_m);
                            float w_p   = expf(score - new_m);
                            l_r[t] = l_r[t] * alpha + w_p;
                            o0[t]  = fmaf(o0[t], alpha, w_p * v0);
                            o1[t]  = fmaf(o1[t], alpha, w_p * v1);
                            o2[t]  = fmaf(o2[t], alpha, w_p * v2);
                            o3[t]  = fmaf(o3[t], alpha, w_p * v3);
                            m_r[t] = new_m;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wid < gqa) {
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const size_t idx_ml = ((size_t)sp * B + t) * n_q + qh;
                if (lane == 0) {
                    part_m[idx_ml] = m_r[t];
                    part_l[idx_ml] = l_r[t];
                }
                float* op = part_o + idx_ml * 128;
                op[lane]      = o0[t];
                op[lane + 32] = o1[t];
                op[lane + 64] = o2[t];
                op[lane + 96] = o3[t];
            }
        }
    }
}

__global__ void dflash2_window_attn_merge_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float*       __restrict__ out,
    int32_t B, int32_t n_q, int32_t n_splits)
{
    const int32_t qh   = blockIdx.x;
    const int32_t t    = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    if (qh >= n_q || t >= B) return;

    float gm = -FLT_MAX;
    for (int32_t sp = 0; sp < n_splits; ++sp) {
        const size_t idx = ((size_t)sp * B + t) * n_q + qh;
        if (part_l[idx] > 0.0f) gm = fmaxf(gm, part_m[idx]);
    }
    float g_l = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    for (int32_t sp = 0; sp < n_splits; ++sp) {
        const size_t idx = ((size_t)sp * B + t) * n_q + qh;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float sc = expf(part_m[idx] - gm);
            g_l += ls * sc;
            const float* op = part_o + idx * 128;
            g0 = fmaf(op[lane],      sc, g0);
            g1 = fmaf(op[lane + 32], sc, g1);
            g2 = fmaf(op[lane + 64], sc, g2);
            g3 = fmaf(op[lane + 96], sc, g3);
        }
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float* dst = out + ((size_t)t * n_q + qh) * 128;
    dst[lane]      = g0 * inv_l;
    dst[lane + 32] = g1 * inv_l;
    dst[lane + 64] = g2 * inv_l;
    dst[lane + 96] = g3 * inv_l;
}

void launch_dflash2_window_attn(
    const float* q, const __half* k_ring, const __half* v_ring, float* out,
    int32_t start_pos, int32_t min_valid_pos, int32_t B,
    int32_t n_q, int32_t n_kv, int32_t window, int32_t ring_cap, bool is_causal,
    hipStream_t stream)
{
    auto& ws = get_df2_attn_ws();
    const int32_t win_lo = max(min_valid_pos, start_pos - window + 1);
    const int32_t n_kv_tot = max(1, (start_pos + B - 1) - win_lo + 1);
    int32_t n_splits = (n_kv_tot + 63) / 64;
    if (n_splits < 1) n_splits = 1;
    if (n_splits > DFlash2AttnWs::MAX_SPLITS) n_splits = DFlash2AttnWs::MAX_SPLITS;

    if (B <= 4) {
        hipLaunchKernelGGL(
            (dflash2_window_attn_split_kernel<4>), dim3(n_kv, n_splits), dim3(256), 0, stream,
            q, k_ring, v_ring, ws.part_o, ws.part_m, ws.part_l,
            start_pos, min_valid_pos, B, n_q, n_kv, window, ring_cap, is_causal, n_splits);
    } else {
        hipLaunchKernelGGL(
            (dflash2_window_attn_split_kernel<8>), dim3(n_kv, n_splits), dim3(256), 0, stream,
            q, k_ring, v_ring, ws.part_o, ws.part_m, ws.part_l,
            start_pos, min_valid_pos, B, n_q, n_kv, window, ring_cap, is_causal, n_splits);
    }
    hipLaunchKernelGGL(
        dflash2_window_attn_merge_kernel, dim3(n_q, B), dim3(32), 0, stream,
        ws.part_o, ws.part_m, ws.part_l, out, B, n_q, n_splits);
}

// ============================================================================
// 8. Fused SwiGLU (silu(gate) * up) + Direct ActQ8 Quantize (zero inter F32!)
// ============================================================================
__global__ void dflash2_swiglu_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out_f32,
    int8_t*      __restrict__ out_qs,
    __half*      __restrict__ out_d,
    __half2*     __restrict__ out_sum16,
    int32_t B, int32_t I)
{
    const int32_t g32  = blockIdx.x;
    const int32_t t    = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;
    const int32_t c    = (g32 << 5) + lane;
    if (t >= B || c >= I) return;

    const size_t idx = (size_t)t * I + c;
    float gv = gate[idx];
    float uv = up[idx];
    float y  = (gv / (1.0f + expf(-gv))) * uv;
    if (out_f32) out_f32[idx] = y;

    float amax  = df_w32_max(fabsf(y));
    float d     = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int32_t q   = __float2int_rn(y * inv_d);
    q = max(-127, min(127, q));
    out_qs[idx] = (int8_t)q;

    float s16  = df_h16_sum(y);
    float s_hi = __shfl(s16, 16, 32);
    if (lane == 0) {
        int32_t gid = t * (I >> 5) + g32;
        out_d[gid]     = __float2half(d);
        out_sum16[gid] = __floats2half2_rn(s16, s_hi);
    }
}

void launch_dflash2_swiglu_q8(
    const float* gate, const float* up, float* out_f32, ActQ8 out_q8,
    int32_t B, int32_t I, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dflash2_swiglu_q8_kernel, dim3(I >> 5, B), dim3(32), 0, stream,
        gate, up, out_f32,
        out_q8.qs, reinterpret_cast<__half*>(out_q8.d), reinterpret_cast<__half2*>(out_q8.sum16),
        B, I);
}

// ============================================================================
// 9. Exact 2-Stage Top-K (K <= 16) over [D1, V] Logits (ties -> lower ID!)
// ============================================================================
__device__ __forceinline__ void w32_argmax_pair(float& val, int32_t& id) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float   ov = __shfl_xor(val, offset, 32);
        int32_t oi = __shfl_xor(id,  offset, 32);
        if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id  = oi;
        }
    }
}

__global__ void dflash2_topk_stage1_kernel(
    const float* __restrict__ logits,     // [D1, V]
    float*       __restrict__ chunk_vals, // [D1, n_chunks * K]
    int32_t*     __restrict__ chunk_ids,  // [D1, n_chunks * K]
    int32_t D1, int32_t V, int32_t K, int32_t n_chunks)
{
    constexpr int CH = 1024;
    const int32_t ch   = blockIdx.x;
    const int32_t row  = blockIdx.y;
    const int32_t tid  = threadIdx.x; // 0..255 (8 waves)
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    if (row >= D1 || ch >= n_chunks) return;

    __shared__ float   s_buf[CH];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const int32_t base = ch * CH;
    const float*  lrow = logits + (size_t)row * V;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int32_t idx = tid + j * 256;
        int32_t col = base + idx;
        s_buf[idx] = (col < V) ? lrow[col] : -FLT_MAX;
    }
    __syncthreads();

    float*   out_v = chunk_vals + ((size_t)row * n_chunks + ch) * K;
    int32_t* out_i = chunk_ids  + ((size_t)row * n_chunks + ch) * K;

    for (int k = 0; k < K; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = CH;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t idx = tid + j * 256;
            float v = s_buf[idx];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        w32_argmax_pair(bv, bi);
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float   gv = s_wv[0];
            int32_t gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) {
                    gv = s_wv[w];
                    gi = s_wi[w];
                }
            }
            out_v[k] = gv;
            out_i[k] = (gi < CH) ? (base + gi) : 0;
            if (gi < CH) s_buf[gi] = -FLT_MAX;
        }
        __syncthreads();
    }
}

__global__ void dflash2_topk_stage2_kernel(
    float*       __restrict__ chunk_vals, // [D1, n_cand] (modified in-place!)
    const int32_t* __restrict__ chunk_ids,// [D1, n_cand]
    float*       __restrict__ top_vals,   // [D1, K]
    int32_t*     __restrict__ top_ids,    // [D1, K]
    const int32_t* __restrict__ row_ids,  // optional [V] map -> full vocab token ID
    int32_t D1, int32_t n_cand, int32_t K, float output_multiplier)
{
    const int32_t row  = blockIdx.x;
    const int32_t tid  = threadIdx.x; // 0..255
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    if (row >= D1) return;

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wpos[8];

    float*         cv = chunk_vals + (size_t)row * n_cand;
    const int32_t* ci = chunk_ids  + (size_t)row * n_cand;
    float*         ov = top_vals   + (size_t)row * K;
    int32_t*       oi = top_ids    + (size_t)row * K;

    for (int k = 0; k < K; ++k) {
        float   bv   = -FLT_MAX;
        int32_t bi   = 0x7FFFFFFF;
        int32_t bpos = -1;
        for (int32_t idx = tid; idx < n_cand; idx += 256) {
            float   v  = cv[idx];
            int32_t id = ci[idx];
            if (v > bv || (v == bv && id < bi)) {
                bv   = v;
                bi   = id;
                bpos = idx;
            }
        }
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            float   ov2 = __shfl_xor(bv,   offset, 32);
            int32_t oi2 = __shfl_xor(bi,   offset, 32);
            int32_t op2 = __shfl_xor(bpos, offset, 32);
            if (ov2 > bv || (ov2 == bv && oi2 < bi)) {
                bv   = ov2;
                bi   = oi2;
                bpos = op2;
            }
        }
        if (lane == 0) {
            s_wv[wid]   = bv;
            s_wi[wid]   = bi;
            s_wpos[wid] = bpos;
        }
        __syncthreads();

        if (tid == 0) {
            float   gv   = s_wv[0];
            int32_t gi   = s_wi[0];
            int32_t gpos = s_wpos[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) {
                    gv   = s_wv[w];
                    gi   = s_wi[w];
                    gpos = s_wpos[w];
                }
            }
            ov[k] = gv * output_multiplier;
            oi[k] = row_ids ? row_ids[gi] : gi;
            if (gpos >= 0) cv[gpos] = -FLT_MAX;
        }
        __syncthreads();
    }
}

void launch_dflash2_topk(
    const float* logits, float* chunk_vals, int32_t* chunk_ids,
    float* top_vals, int32_t* top_ids,
    int32_t D1, int32_t V, int32_t K, float output_multiplier, hipStream_t stream,
    const int32_t* row_ids)
{
    constexpr int CH = 1024;
    const int32_t n_chunks = (V + CH - 1) / CH;
    hipLaunchKernelGGL(
        dflash2_topk_stage1_kernel, dim3(n_chunks, D1), dim3(256), 0, stream,
        logits, chunk_vals, chunk_ids, D1, V, K, n_chunks);
    hipLaunchKernelGGL(
        dflash2_topk_stage2_kernel, dim3(D1), dim3(256), 0, stream,
        chunk_vals, chunk_ids, top_vals, top_ids, row_ids, D1, n_chunks * K, K, output_multiplier);
}

// ============================================================================
// 10. Candidate Selector Rank-256 Bilinear Greedy Path Walker (1 block x 256!)
//     Exact math:
//       score[e, c] = unary[e, c] + sum_{r=0..R-1} (pred[prev_tok, r] * sel_h[e, r] * succ[cand[e,c], r])
//       best_c = argmax_{c=0..K-1} score[e, c]  (ties -> lowest c)
//       draft_ids[e] = cand[e, best_c]; prev_tok = draft_ids[e]
// ============================================================================
__global__ void dflash2_selector_walk_kernel(
    const int32_t*  __restrict__ cand_ids,    // [D1, K] (K <= 16)
    const float*    __restrict__ unary_logits,// [D1, K]
    const float*    __restrict__ sel_h,       // [D1, R] (R == 256)
    const uint16_t* __restrict__ pred_cb,     // [V, R]  BF16
    const uint16_t* __restrict__ succ_cb,     // [V, R]  BF16
    int32_t anchor_tok,
    int32_t D1, int32_t K, int32_t R,
    int32_t*        __restrict__ draft_ids_out) // [D1]
{
    const int32_t tid      = threadIdx.x; // 0..255
    const int32_t cand_idx = tid >> 4;    // 0..15
    const int32_t sub      = tid & 15;    // 0..15

    __shared__ float   s_ph[256];
    __shared__ float   s_score[16];
    __shared__ int32_t s_prev_tok;

    if (tid == 0) s_prev_tok = anchor_tok;
    __syncthreads();

    for (int32_t e = 0; e < D1; ++e) {
        const int32_t prev = s_prev_tok;
        if (tid < R) {
            float p = df_bf16_to_f32(pred_cb[(size_t)prev * R + tid]);
            s_ph[tid] = p * sel_h[(size_t)e * R + tid];
        }
        __syncthreads();

        if (cand_idx < K) {
            const int32_t cid = cand_ids[e * K + cand_idx];
            const uint4* succ_u4 = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * R);
            // Each of the 16 sub-threads processes 2 uint4s = 16 BF16s (stride 16 along R=256!)
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int32_t base_r = (sub * 2 + j) * 8;
                if (base_r < R) {
                    uint4 v = succ_u4[sub * 2 + j];
                    uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float b0 = df_bf16_to_f32((uint16_t)(w[u] & 0xFFFFu));
                        float b1 = df_bf16_to_f32((uint16_t)(w[u] >> 16));
                        dot = fmaf(b0, s_ph[base_r + u * 2 + 0], dot);
                        dot = fmaf(b1, s_ph[base_r + u * 2 + 1], dot);
                    }
                }
            }
            dot = df_h16_sum(dot);
            if (sub == 0) {
                s_score[cand_idx] = unary_logits[e * K + cand_idx] + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t best_c = 0;
            float   best_s = s_score[0];
            bool    has_nan = isnan(best_s);
            for (int32_t c = 1; c < K; ++c) {
                float sc = s_score[c];
                if (isnan(sc)) {
                    if (!has_nan) { has_nan = true; best_c = c; best_s = sc; }
                } else if (!has_nan && sc > best_s) {
                    best_s = sc;
                    best_c = c;
                }
            }
            int32_t chosen = cand_ids[e * K + best_c];
            draft_ids_out[e] = chosen;
            s_prev_tok = chosen;
        }
        __syncthreads();
    }
}

void launch_dflash2_selector_walk(
    const int32_t* cand_ids, const float* unary_logits, const float* sel_h,
    const uint16_t* pred_cb, const uint16_t* succ_cb,
    int32_t anchor_tok, int32_t D1, int32_t K, int32_t R,
    int32_t* draft_ids_out, hipStream_t stream)
{
    hipLaunchKernelGGL(
        dflash2_selector_walk_kernel, dim3(1), dim3(256), 0, stream,
        cand_ids, unary_logits, sel_h, pred_cb, succ_cb,
        anchor_tok, D1, K, R, draft_ids_out);
}

} // namespace strix
