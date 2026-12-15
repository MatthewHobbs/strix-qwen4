#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>

namespace strix {

using gdn_half16_vec = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using gdn_float8_vec = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ float gdn_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float gdn_w32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ float gdn_h16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1A. Parallel-Time Causal Depthwise Conv1D (k=4) + SiLU + Z-copy
//     For M >= 16: parallelizes across BOTH channels (32 blocks) AND time chunks
//     of 16 tokens -> 1024 blocks at M=512 (10x faster than serial loop!).
// ============================================================================
__global__ void gdn_conv_silu_parallel_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in,
    float*       __restrict__ conv_state_out,
    float*       __restrict__ q_raw,
    float*       __restrict__ k_raw,
    float*       __restrict__ v_out,
    float*       __restrict__ z_out,
    int32_t M, int32_t key_dim, int32_t val_dim)
{
    const int32_t conv_dim = key_dim * 2 + val_dim; // 8192
    const int32_t qkvz_dim = conv_dim + val_dim;    // 12288
    const int32_t c        = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t t_start  = blockIdx.y * 16;
    const int32_t t_end    = min(M, t_start + 16);
    if (c >= conv_dim || t_start >= M) return;

    float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
    float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

    auto get_raw = [&](int32_t idx) -> float {
        if (idx < 0) return conv_state_in[(size_t)(3 + idx) * conv_dim + c]; // SoA [3, conv_dim] coalesced!
        return qkvz[(size_t)idx * qkvz_dim + c];
    };

    float h0 = get_raw(t_start - 3);
    float h1 = get_raw(t_start - 2);
    float h2 = get_raw(t_start - 1);

    for (int32_t t = t_start; t < t_end; ++t) {
        float x = qkvz[(size_t)t * qkvz_dim + c];
        float y = gdn_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);

        if (c < key_dim) {
            q_raw[(size_t)t * key_dim + c] = y;
        } else if (c < 2 * key_dim) {
            k_raw[(size_t)t * key_dim + (c - key_dim)] = y;
        } else {
            int32_t vc = c - 2 * key_dim;
            v_out[(size_t)t * val_dim + vc] = y;
            z_out[(size_t)t * val_dim + vc] = qkvz[(size_t)t * qkvz_dim + conv_dim + vc];
        }
        h0 = h1; h1 = h2; h2 = x;
    }

    if (conv_state_out && t_end == M) {
        conv_state_out[(size_t)0 * conv_dim + c] = h0;
        conv_state_out[(size_t)1 * conv_dim + c] = h1;
        conv_state_out[(size_t)2 * conv_dim + c] = h2;
    }
}

__global__ void gdn_copy_conv_tail_kernel(
    const float* __restrict__ qkvz,
    float*       __restrict__ conv_state_out,
    int32_t M, int32_t conv_dim, int32_t qkvz_dim)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    conv_state_out[(size_t)0 * conv_dim + c] = qkvz[(size_t)(M - 3) * qkvz_dim + c];
    conv_state_out[(size_t)1 * conv_dim + c] = qkvz[(size_t)(M - 2) * qkvz_dim + c];
    conv_state_out[(size_t)2 * conv_dim + c] = qkvz[(size_t)(M - 1) * qkvz_dim + c];
}

__global__ void gdn_conv_silu_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in,
    float*       __restrict__ conv_state_out,
    float*       __restrict__ q_raw,
    float*       __restrict__ k_raw,
    float*       __restrict__ v_out,
    float*       __restrict__ z_out,
    int32_t M, int32_t key_dim, int32_t val_dim)
{
    const int32_t conv_dim = key_dim * 2 + val_dim; // 8192
    const int32_t qkvz_dim = conv_dim + val_dim;    // 12288
    const int32_t c        = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
    float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

    float h0 = conv_state_in[(size_t)0 * conv_dim + c];
    float h1 = conv_state_in[(size_t)1 * conv_dim + c];
    float h2 = conv_state_in[(size_t)2 * conv_dim + c];

    for (int32_t t = 0; t < M; ++t) {
        float x = qkvz[(size_t)t * qkvz_dim + c];
        float y = gdn_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);

        if (c < key_dim) {
            q_raw[(size_t)t * key_dim + c] = y;
        } else if (c < 2 * key_dim) {
            k_raw[(size_t)t * key_dim + (c - key_dim)] = y;
        } else {
            int32_t vc = c - 2 * key_dim;
            v_out[(size_t)t * val_dim + vc] = y;
            z_out[(size_t)t * val_dim + vc] = qkvz[(size_t)t * qkvz_dim + conv_dim + vc];
        }
        h0 = h1; h1 = h2; h2 = x;
    }

    conv_state_out[(size_t)0 * conv_dim + c] = h0;
    conv_state_out[(size_t)1 * conv_dim + c] = h1;
    conv_state_out[(size_t)2 * conv_dim + c] = h2;
}

// ============================================================================
// 1B. Barrier-Free Wave32 Q/K L2-Norm + Beta/Decay Prep
//     1 Wave32 per 128-dim head (4 float4/lane, ZERO __syncthreads!)
// ============================================================================
__global__ void gdn_qk_l2norm_ba_w32_kernel(
    float*       __restrict__ q,
    float*       __restrict__ k,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float*       __restrict__ beta_out,
    float*       __restrict__ decay_out,
    int32_t M, int32_t n_k_heads, int32_t n_v_heads, float eps)
{
    int32_t m = blockIdx.y;
    int32_t h = blockIdx.x; // 0 .. n_k_heads
    int32_t lane = threadIdx.x; // 0..31
    if (m >= M) return;

    if (h < n_k_heads) {
        float4* qp = reinterpret_cast<float4*>(q + ((size_t)m * n_k_heads + h) * 128);
        float4* kp = reinterpret_cast<float4*>(k + ((size_t)m * n_k_heads + h) * 128);
        float4 qv = qp[lane];
        float4 kv = kp[lane];
        float qs = gdn_w32_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
        float ks = gdn_w32_sum(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w);
        float sq = rsqrtf(qs + eps) * rsqrtf(128.0f);
        float sk = rsqrtf(ks + eps);
        qp[lane] = make_float4(qv.x * sq, qv.y * sq, qv.z * sq, qv.w * sq);
        kp[lane] = make_float4(kv.x * sk, kv.y * sk, kv.z * sk, kv.w * sk);
    } else if (h == n_k_heads && lane < n_v_heads) {
        const float* ba_row = ba + (size_t)m * (2 * n_v_heads);
        float b = ba_row[lane];
        float a = ba_row[n_v_heads + lane];
        beta_out[(size_t)m * n_v_heads + lane]  = gdn_sigmoid(b);
        decay_out[(size_t)m * n_v_heads + lane] = expf(ssm_a[lane] * gdn_softplus(a + dt_bias[lane]));
    }
}

// ============================================================================
// 1C. Single-Kernel Fused GDN Conv1D + SiLU + Q/K L2-Norm + Beta/Decay (M <= 8)
//     64 blocks x 128 threads (1 head/block): eliminates q/k DRAM round-trip & 30 launches!
// ============================================================================
__global__ void gdn_pre_conv_norm_fused_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ ba,
    const float* __restrict__ conv_w,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ conv_state_in,
    float*       __restrict__ conv_state_out,
    float*       __restrict__ q_out,
    float*       __restrict__ k_out,
    float*       __restrict__ v_out,
    float*       __restrict__ z_out,
    float*       __restrict__ beta_out,
    float*       __restrict__ decay_out,
    int32_t M, int32_t n_k_heads, int32_t n_v_heads, float eps)
{
    const int32_t b        = blockIdx.x; // 0..15=Q, 16..31=K, 32..63=V+Z+ba
    const int32_t d        = threadIdx.x; // 0..127
    const int32_t wid      = d >> 5;
    const int32_t lane     = d & 31;
    const int32_t key_dim  = n_k_heads * 128;
    const int32_t val_dim  = n_v_heads * 128;
    const int32_t conv_dim = key_dim * 2 + val_dim;
    const int32_t qkvz_dim = conv_dim + val_dim;

    const int32_t c = b * 128 + d;
    float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
    float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
    float h0 = conv_state_in[(size_t)0 * conv_dim + c];
    float h1 = conv_state_in[(size_t)1 * conv_dim + c];
    float h2 = conv_state_in[(size_t)2 * conv_dim + c];

    __shared__ float sw[4];

    if (b < 2 * n_k_heads) {
        const bool    is_q   = (b < n_k_heads);
        const int32_t h      = is_q ? b : (b - n_k_heads);
        const float   q_mult = is_q ? rsqrtf(128.0f) : 1.0f;
        float*        dst    = is_q ? q_out : k_out;

        for (int32_t t = 0; t < M; ++t) {
            float x = qkvz[(size_t)t * qkvz_dim + c];
            float y = gdn_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
            h0 = h1; h1 = h2; h2 = x;

            float sq = gdn_w32_sum(y * y);
            if (lane == 0) sw[wid] = sq;
            __syncthreads();
            float tot = sw[0] + sw[1] + sw[2] + sw[3];
            float inv = rsqrtf(tot + eps) * q_mult;
            dst[((size_t)t * n_k_heads + h) * 128 + d] = y * inv;
            __syncthreads();
        }
    } else {
        const int32_t vh = b - 2 * n_k_heads;
        const int32_t vc = vh * 128 + d;
        const float   a_val  = (d == 0) ? ssm_a[vh]   : 0.0f;
        const float   dt_val = (d == 0) ? dt_bias[vh] : 0.0f;

        for (int32_t t = 0; t < M; ++t) {
            float x = qkvz[(size_t)t * qkvz_dim + c];
            float y = gdn_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
            h0 = h1; h1 = h2; h2 = x;

            v_out[(size_t)t * val_dim + vc] = y;
            z_out[(size_t)t * val_dim + vc] = qkvz[(size_t)t * qkvz_dim + conv_dim + vc];
            if (d == 0) {
                const float* ba_row = ba + (size_t)t * (2 * n_v_heads);
                beta_out [(size_t)t * n_v_heads + vh] = gdn_sigmoid(ba_row[vh]);
                decay_out[(size_t)t * n_v_heads + vh] = expf(a_val * gdn_softplus(ba_row[n_v_heads + vh] + dt_val));
            }
        }
    }

    conv_state_out[(size_t)0 * conv_dim + c] = h0;
    conv_state_out[(size_t)1 * conv_dim + c] = h1;
    conv_state_out[(size_t)2 * conv_dim + c] = h2;
}

void launch_gdn_pre_conv_norm(
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_a, const float* dt_bias,
    const float* conv_state_in, float* conv_state_out,
    float* q_out, float* k_out, float* v_out, float* z_out,
    float* beta_out, float* decay_out,
    int32_t M, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    float eps, hipStream_t stream)
{
    if (M <= 8 && head_dim == 128) {
        hipLaunchKernelGGL(
            gdn_pre_conv_norm_fused_kernel, dim3(2 * n_k_heads + n_v_heads), dim3(128), 0, stream,
            qkvz, ba, conv_w, ssm_a, dt_bias, conv_state_in, conv_state_out,
            q_out, k_out, v_out, z_out, beta_out, decay_out,
            M, n_k_heads, n_v_heads, eps);
        return;
    }

    int32_t key_dim  = n_k_heads * head_dim;
    int32_t val_dim  = n_v_heads * head_dim;
    int32_t conv_dim = key_dim * 2 + val_dim;

    if (M >= 16) {
        const bool alias = (conv_state_in == conv_state_out);
        hipLaunchKernelGGL(
            gdn_conv_silu_parallel_kernel, dim3((conv_dim + 255) / 256, (M + 15) / 16), dim3(256), 0, stream,
            qkvz, conv_w, conv_state_in, alias ? nullptr : conv_state_out, q_out, k_out, v_out, z_out,
            M, key_dim, val_dim);
        if (alias) {
            hipLaunchKernelGGL(
                gdn_copy_conv_tail_kernel, dim3((conv_dim + 255) / 256), dim3(256), 0, stream,
                qkvz, conv_state_out, M, conv_dim, conv_dim + val_dim);
        }
    } else {
        hipLaunchKernelGGL(
            gdn_conv_silu_kernel, dim3((conv_dim + 255) / 256), dim3(256), 0, stream,
            qkvz, conv_w, conv_state_in, conv_state_out, q_out, k_out, v_out, z_out,
            M, key_dim, val_dim);
    }

    hipLaunchKernelGGL(
        gdn_qk_l2norm_ba_w32_kernel, dim3(n_k_heads + 1, M), dim3(32), 0, stream,
        q_out, k_out, ba, ssm_a, dt_bias, beta_out, decay_out,
        M, n_k_heads, n_v_heads, eps);
}

// ============================================================================
// 2A. Barrier-Free 256-Block Wave32 Register-Resident Gated DeltaNet (M < 32)
//     Ideal for single-token decode (M=1) and MTP speculative verification (M=2..8)!
// ============================================================================
__launch_bounds__(32, 8)
__global__ void gdn_recurrence_w32_kernel(
    const float* __restrict__ q,         // [M, 16, 128]
    const float* __restrict__ k,         // [M, 16, 128]
    const float* __restrict__ v,         // [M, 32, 128]
    const float* __restrict__ beta,      // [M, 32]
    const float* __restrict__ decay,     // [M, 32]
    const float* __restrict__ state_in,  // [32, 8, 2, 64, 16]
    float*       __restrict__ state_out, // [32, 8, 2, 64, 16]
    float*       __restrict__ raw_out,   // [M, 32, 128]
    int32_t M, int32_t n_k_heads, int32_t n_v_heads)
{
    const int32_t vh      = blockIdx.x;
    const int32_t v_tile  = blockIdx.y;
    const int32_t kh      = vh % n_k_heads;
    const int32_t lane    = threadIdx.x;
    const int32_t v_local = lane & 15;
    const int32_t k_half  = lane >> 4;
    const int32_t v_col   = v_tile * 16 + v_local;
    const int32_t k_off   = k_half * 64;

    const size_t tile_base = (((size_t)vh * 8 + v_tile) * 2 + k_half) * (64 * 16);
    const float* s_in_ptr  = state_in  + tile_base + v_local;
    float*       s_out_ptr = state_out + tile_base + v_local;

    float s[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = s_in_ptr[i * 16];

    for (int32_t t = 0; t < M; ++t) {
        const size_t qk_off = ((size_t)t * n_k_heads + kh) * 128 + k_off;
        const float* q_ptr  = q + qk_off;
        const float* k_ptr  = k + qk_off;

        const float beta_t  = beta [(size_t)t * n_v_heads + vh];
        const float decay_t = decay[(size_t)t * n_v_heads + vh];
        const float v_t     = v[((size_t)t * n_v_heads + vh) * 128 + v_col];

        float kv_half = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            kv_half = fmaf(s[i], k_ptr[i], kv_half);
            if ((i & 7) == 7) asm volatile("" : "+v"(kv_half) :: "memory");
        }
        float kv_mem = (kv_half + __shfl_xor(kv_half, 16, 32)) * decay_t;
        float delta  = (v_t - kv_mem) * beta_t;

        float out_half = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            float s_new = fmaf(s[i], decay_t, k_ptr[i] * delta);
            s[i] = s_new;
            out_half = fmaf(s_new, q_ptr[i], out_half);
            if ((i & 7) == 7) asm volatile("" : "+v"(out_half) :: "memory");
        }
        float out_v = out_half + __shfl_xor(out_half, 16, 32);
        if (k_half == 0) {
            raw_out[((size_t)t * n_v_heads + vh) * 128 + v_col] = out_v;
        }
    }

    #pragma unroll
    for (int i = 0; i < 64; ++i) s_out_ptr[i * 16] = s[i];
}

// ============================================================================
// 2B. Exact Chunked WY Parallel FP16 WMMA Gated DeltaNet for Prefill (M >= 32)!
//     Transforms O(M) serial recurrence into C=32 parallel intra-chunk WY prep
//     + O(M/32) hardware v_wmma_f32_16x16x16_f16 inter-chunk state updates!
//     Bit-compatible with exact [32, 8, 2, 64, 16] state layout!
// ============================================================================
struct GdnWyScratch {
    static constexpr int MAX_CHUNKS = 64; // up to 2048 tokens per super-chunk
    _Float16* W       = nullptr; // [MAX_CHUNKS, 32, 32, 128]
    _Float16* U0      = nullptr; // [MAX_CHUNKS, 32, 32, 128]
    _Float16* Qs      = nullptr; // [MAX_CHUNKS, 32, 32, 128]
    _Float16* Kt      = nullptr; // [MAX_CHUNKS, 32, 32, 128]
    _Float16* Mcausal = nullptr; // [MAX_CHUNKS, 32, 32, 32]
    float*    cdecay  = nullptr; // [MAX_CHUNKS, 32]
};

static GdnWyScratch g_prealloc_wy_sc{};

void gdn_set_wy_workspace(const PreallocGdnWyWs* ws) {
    if (ws && ws->W) {
        g_prealloc_wy_sc.W       = reinterpret_cast<_Float16*>(ws->W);
        g_prealloc_wy_sc.U0      = reinterpret_cast<_Float16*>(ws->U0);
        g_prealloc_wy_sc.Qs      = reinterpret_cast<_Float16*>(ws->Qs);
        g_prealloc_wy_sc.Kt      = reinterpret_cast<_Float16*>(ws->Kt);
        g_prealloc_wy_sc.Mcausal = reinterpret_cast<_Float16*>(ws->Mcausal);
        g_prealloc_wy_sc.cdecay  = ws->cdecay;
    } else {
        g_prealloc_wy_sc = {};
    }
}

static GdnWyScratch& get_gdn_wy_scratch() {
    if (g_prealloc_wy_sc.W) return g_prealloc_wy_sc;
    static GdnWyScratch sc;
    if (!sc.W) {
        constexpr size_t mat_elems = (size_t)GdnWyScratch::MAX_CHUNKS * 32 * 32 * 128;
        constexpr size_t m_elems   = (size_t)GdnWyScratch::MAX_CHUNKS * 32 * 32 * 32;
        constexpr size_t d_elems   = (size_t)GdnWyScratch::MAX_CHUNKS * 32;
        (void)hipMalloc(&sc.W,       mat_elems * sizeof(_Float16));
        (void)hipMalloc(&sc.U0,      mat_elems * sizeof(_Float16));
        (void)hipMalloc(&sc.Qs,      mat_elems * sizeof(_Float16));
        (void)hipMalloc(&sc.Kt,      mat_elems * sizeof(_Float16));
        (void)hipMalloc(&sc.Mcausal, m_elems   * sizeof(_Float16));
        (void)hipMalloc(&sc.cdecay,  d_elems   * sizeof(float));
    }
    return sc;
}

// Stage 1: Fully parallel Hardware FP16 WMMA WY Prep across ALL (32 V-heads x n_chunks)!
// Computes strict lower-triangular A, exact inverse T = (I + A)^{-1},
// W = T (diag(beta*e^G) K), U0 = T (diag(beta) V), Qs = diag(e^G) Q,
// Kt = diag(e^{G_{L-1}-G}) K, and M_causal = tril(e^{G_t-G_j} Q K^T).
__launch_bounds__(128, 2)
__global__ void gdn_chunk_wy_prep_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ decay,
    _Float16*    __restrict__ wy_W,
    _Float16*    __restrict__ wy_U0,
    _Float16*    __restrict__ wy_Qs,
    _Float16*    __restrict__ wy_Kt,
    _Float16*    __restrict__ wy_Mcausal,
    float*       __restrict__ wy_cdecay,
    int32_t m_base, int32_t L_tot, int32_t n_k_heads, int32_t n_v_heads)
{
    const int32_t vh     = blockIdx.x; // 0..31
    const int32_t ck     = blockIdx.y; // 0..n_chunks-1
    const int32_t kh     = vh % n_k_heads;
    const int32_t tid    = threadIdx.x; // 0..127
    const int32_t wid    = tid >> 5;    // 0..3
    const int32_t lane   = tid & 31;    // 0..31
    const int32_t wm     = wid >> 1;    // 0..1
    const int32_t wn     = wid & 1;     // 0..1
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;

    const int32_t t0 = m_base + ck * 32;
    const int32_t L  = min(32, m_base + L_tot - t0);

    // Union keeps total LDS = 26.2 KB <= 32 KB (2 WGs/CU = 8 waves/CU!)
    __shared__ union {
        struct {
            _Float16 sK[32][136]; // 8.7 KB
            _Float16 sQ[32][136]; // 8.7 KB
        } kq;
        struct {
            _Float16 sT_h[32][40];  // 2.56 KB
            _Float16 sB_T[128][40]; // 10.24 KB
        } mat;
    } u;
    __shared__ float sA[32][33];
    __shared__ float sT[32][33];
    __shared__ float sG[32];
    __shared__ float sBeta[32];

    // 1. Inclusive log-decay prefix sum G[0..L-1] in Wave 0 (5 shuffle steps!)
    if (wid == 0) {
        float g_val = (lane < L) ? logf(fmaxf(decay[(size_t)(t0 + lane) * n_v_heads + vh], 1e-30f)) : 0.0f;
        float G_val = g_val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up(G_val, off, 32);
            if (lane >= off) G_val += up;
        }
        sG[lane]    = G_val;
        sBeta[lane] = (lane < L) ? beta[(size_t)(t0 + lane) * n_v_heads + vh] : 0.0f;
        if (lane == L - 1) wy_cdecay[(size_t)ck * n_v_heads + vh] = expf(G_val);
    }

    // 2. Coalesced load of K[0..L-1] and Q[0..L-1] into FP16 LDS (128 threads = 128 dims!)
    for (int32_t t = 0; t < 32; ++t) {
        if (t < L) {
            size_t qk_idx = ((size_t)(t0 + t) * n_k_heads + kh) * 128 + tid;
            u.kq.sK[t][tid] = (_Float16)k[qk_idx];
            u.kq.sQ[t][tid] = (_Float16)q[qk_idx];
        } else {
            u.kq.sK[t][tid] = (_Float16)0.0f;
            u.kq.sQ[t][tid] = (_Float16)0.0f;
        }
    }
    for (int32_t idx = tid; idx < 32 * 32; idx += 128) {
        int32_t r = idx >> 5, c = idx & 31;
        sA[r][c] = 0.0f;
        sT[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 3. Hardware FP16 WMMA for A = tril(K @ K^T) AND M_causal = tril(Q @ K^T)!
    //    4 warps = 2x2 grid of 16x16 tiles; warp (0, 1) is strictly upper-triangular -> skip WMMA!
    const size_t mc_base = ((size_t)ck * n_v_heads + vh) * (32 * 32);
    if (wm >= wn) {
        gdn_float8_vec kk_acc = {0,0,0,0,0,0,0,0};
        gdn_float8_vec qk_acc = {0,0,0,0,0,0,0,0};
        const _Float16* ak_row = &u.kq.sK[wm * 16 + l_mn][0];
        const _Float16* aq_row = &u.kq.sQ[wm * 16 + l_mn][0];
        const _Float16* bk_row = &u.kq.sK[wn * 16 + l_mn][0];
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            gdn_half16_vec ak = *reinterpret_cast<const gdn_half16_vec*>(ak_row + k0);
            gdn_half16_vec aq = *reinterpret_cast<const gdn_half16_vec*>(aq_row + k0);
            gdn_half16_vec bk = *reinterpret_cast<const gdn_half16_vec*>(bk_row + k0);
            kk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak, bk, kk_acc);
            qk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, qk_acc);
        }
        const int32_t col = wn * 16 + l_mn;
        const float   Gc  = sG[col];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t row = wm * 16 + 2 * i + l_half;
            if (row < L && col <= row) {
                float eg = expf(sG[row] - Gc);
                if (col < row) sA[row][col] = sBeta[row] * eg * kk_acc[i];
                wy_Mcausal[mc_base + row * 32 + col] = (_Float16)(eg * qk_acc[i]);
            } else {
                wy_Mcausal[mc_base + row * 32 + col] = (_Float16)0.0f;
            }
        }
    } else {
        const int32_t col = wn * 16 + l_mn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t row = wm * 16 + 2 * i + l_half;
            wy_Mcausal[mc_base + row * 32 + col] = (_Float16)0.0f;
        }
    }

    // Write wy_Qs and wy_Kt + stage scaled k_sc[32] in registers before u.kq is reused!
    const size_t mat_base = ((size_t)ck * n_v_heads + vh) * (32 * 128);
    const float  G_last   = sG[L - 1];
    _Float16 k_sc[32];
    for (int32_t t = 0; t < 32; ++t) {
        if (t < L) {
            float eg = expf(sG[t]);
            float kv = (float)u.kq.sK[t][tid];
            float qv = (float)u.kq.sQ[t][tid];
            k_sc[t] = (_Float16)(sBeta[t] * eg * kv);
            wy_Qs[mat_base + t * 128 + tid] = (_Float16)(eg * qv);
            wy_Kt[mat_base + t * 128 + tid] = (_Float16)(expf(G_last - sG[t]) * kv);
        } else {
            k_sc[t] = (_Float16)0.0f;
            wy_Qs[mat_base + t * 128 + tid] = (_Float16)0.0f;
            wy_Kt[mat_base + t * 128 + tid] = (_Float16)0.0f;
        }
    }
    __syncthreads();

    // 4. Exact Unit Lower-Triangular Inversion T = (I + A)^{-1} (31 lockstep Wave32 steps!)
    if (wid == 0) {
        for (int32_t row = 1; row < L; ++row) {
            if (lane < row) {
                float sum = 0.0f;
                for (int32_t j = lane; j < row; ++j) {
                    sum = fmaf(sA[row][j], sT[j][lane], sum);
                }
                sT[row][lane] = -sum;
            }
        }
    }
    // In parallel (non-overlapping LDS!), write transposed k_sc -> u.mat.sB_T[128][40]
    for (int32_t t = 0; t < 32; ++t) u.mat.sB_T[tid][t] = k_sc[t];
    __syncthreads();

    // Pack FP32 sT -> FP16 u.mat.sT_h[32][40]
    for (int32_t idx = tid; idx < 32 * 32; idx += 128) {
        int32_t r = idx >> 5, c = idx & 31;
        u.mat.sT_h[r][c] = (r < L && c <= r) ? (_Float16)sT[r][c] : (_Float16)0.0f;
    }
    __syncthreads();

    // 5. Hardware FP16 WMMA W = T @ K_sc (32x32 @ 32x128 -> 4 chunks of 32 cols x 2x2 warps = 8 WMMAs/warp!)
    {
        const _Float16* ta_row = &u.mat.sT_h[wm * 16 + l_mn][0];
        gdn_half16_vec ta0 = *reinterpret_cast<const gdn_half16_vec*>(ta_row + 0);
        gdn_half16_vec ta1 = *reinterpret_cast<const gdn_half16_vec*>(ta_row + 16);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t d_col = p * 32 + wn * 16 + l_mn;
            const _Float16* kb_row = &u.mat.sB_T[d_col][0];
            gdn_half16_vec kb0 = *reinterpret_cast<const gdn_half16_vec*>(kb_row + 0);
            gdn_half16_vec kb1 = *reinterpret_cast<const gdn_half16_vec*>(kb_row + 16);
            gdn_float8_vec acc = {0,0,0,0,0,0,0,0};
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ta0, kb0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ta1, kb1, acc);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t t_loc = wm * 16 + 2 * i + l_half;
                wy_W[mat_base + t_loc * 128 + d_col] = (_Float16)acc[i];
            }
        }
    }
    __syncthreads();

    // 6. Load V[0..L-1] (coalesced!) -> u.mat.sB_T[128][40] -> Hardware FP16 WMMA U0 = T @ V_sc!
    for (int32_t t = 0; t < 32; ++t) {
        if (t < L) {
            u.mat.sB_T[tid][t] = (_Float16)(sBeta[t] * v[((size_t)(t0 + t) * n_v_heads + vh) * 128 + tid]);
        } else {
            u.mat.sB_T[tid][t] = (_Float16)0.0f;
        }
    }
    __syncthreads();

    {
        const _Float16* ta_row = &u.mat.sT_h[wm * 16 + l_mn][0];
        gdn_half16_vec ta0 = *reinterpret_cast<const gdn_half16_vec*>(ta_row + 0);
        gdn_half16_vec ta1 = *reinterpret_cast<const gdn_half16_vec*>(ta_row + 16);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t d_col = p * 32 + wn * 16 + l_mn;
            const _Float16* vb_row = &u.mat.sB_T[d_col][0];
            gdn_half16_vec vb0 = *reinterpret_cast<const gdn_half16_vec*>(vb_row + 0);
            gdn_half16_vec vb1 = *reinterpret_cast<const gdn_half16_vec*>(vb_row + 16);
            gdn_float8_vec acc = {0,0,0,0,0,0,0,0};
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ta0, vb0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ta1, vb1, acc);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t t_loc = wm * 16 + 2 * i + l_half;
                wy_U0[mat_base + t_loc * 128 + d_col] = (_Float16)acc[i];
            }
        }
    }
}

// Stage 2: Inter-Chunk Register-Resident FP16 WMMA State Propagation!
//   - Grid: (32 V-heads, 4 v_tiles) = 128 blocks; each block owns S[128_k, 32_v]
//   - Block: 4 Wave32 warps (128 threads); S stays 100% in FP32 VGPRs (32 floats/lane!)
//   - Runs only M/32 chunks using hardware __builtin_amdgcn_wmma_f32_16x16x16_f16_w32!
__launch_bounds__(128, 2)
__global__ void gdn_chunk_wy_state_wmma_kernel(
    const _Float16* __restrict__ wy_W,
    const _Float16* __restrict__ wy_U0,
    const _Float16* __restrict__ wy_Qs,
    const _Float16* __restrict__ wy_Kt,
    const _Float16* __restrict__ wy_Mcausal,
    const float*    __restrict__ wy_cdecay,
    const float*    __restrict__ state_in,
    float*          __restrict__ state_out,
    float*          __restrict__ raw_out,
    int32_t m_base, int32_t L_tot, int32_t n_chunks, int32_t n_v_heads)
{
    const int32_t vh     = blockIdx.x; // 0..31
    const int32_t v_tile = blockIdx.y; // 0..3 (32 v-cols per block!)
    const int32_t tid    = threadIdx.x; // 0..127
    const int32_t wid    = tid >> 5;    // 0..3
    const int32_t lane   = tid & 31;
    const int32_t l_mn   = lane & 15;
    const int32_t l_half = lane >> 4;
    const int32_t wm     = wid >> 1;    // 0 or 1 (for 32x32 WMMA)
    const int32_t wn     = wid & 1;     // 0 or 1

    // S_reg[km][vn]: warp wid owns k = wid*32 + km*16 + 2*i + l_half, v_loc = vn*16 + l_mn
    gdn_float8_vec S_reg[2][2];
    #pragma unroll
    for (int km = 0; km < 2; ++km) {
        #pragma unroll
        for (int vn = 0; vn < 2; ++vn) {
            int32_t v_col = v_tile * 32 + vn * 16 + l_mn;
            int32_t v_t8  = v_col >> 4;
            int32_t v_l16 = v_col & 15;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t k_idx  = wid * 32 + km * 16 + 2 * i + l_half;
                int32_t k_half = k_idx >> 6;
                int32_t k_rem  = k_idx & 63;
                size_t idx = ((((size_t)vh * 8 + v_t8) * 2 + k_half) * 64 + k_rem) * 16 + v_l16;
                S_reg[km][vn][i] = state_in[idx];
            }
        }
    }

    // Bank-conflict-free LDS buffers (~23.5 KB total!)
    __shared__ _Float16 sS_T[32][136]; // [32_v, 128_k]
    __shared__ _Float16 sMat[5120];    // reused as [32][136] for W/Qs AND [128][40] for Kt_T!
    __shared__ _Float16 sU_T[32][40];  // [32_v, 32_t]
    __shared__ _Float16 sM[32][40];    // [32_t, 32_j]

    auto load_mat_32x128 = [&](const _Float16* src) {
        // 128 threads x 4 uint4 = 512 uint4 = 32 x 128 halves (128-bit coalesced!)
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src);
        int32_t r0 = tid >> 4; // 0..7
        int32_t c0 = tid & 15; // 0..15 (16 uint4 = 128 halves per row!)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int32_t row = p * 8 + r0;
            *reinterpret_cast<uint4*>(&sMat[row * 136 + c0 * 8]) = src_u4[row * 16 + c0];
        }
    };

    for (int32_t ck = 0; ck < n_chunks; ++ck) {
        const int32_t t0 = m_base + ck * 32;
        const int32_t L  = min(32, m_base + L_tot - t0);
        const size_t  mat_base = ((size_t)ck * n_v_heads + vh) * (32 * 128);
        const size_t  mc_base  = ((size_t)ck * n_v_heads + vh) * (32 * 32);

        // 1. Pack S_reg (FP32) -> sS_T[32_v][128_k] (FP16) + load W[32, 128]
        #pragma unroll
        for (int km = 0; km < 2; ++km) {
            #pragma unroll
            for (int vn = 0; vn < 2; ++vn) {
                int32_t v_loc = vn * 16 + l_mn;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t k_idx = wid * 32 + km * 16 + 2 * i + l_half;
                    sS_T[v_loc][k_idx] = (_Float16)S_reg[km][vn][i];
                }
            }
        }
        load_mat_32x128(wy_W + mat_base);
        __syncthreads();

        // 2. Compute U = U0 - W @ S (32x32 via 8 FP16 WMMA steps per warp!) -> store sU_T[v_loc][t]
        {
            gdn_float8_vec ws_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const _Float16* a_row = &sMat[(wm * 16 + l_mn) * 136];
            const _Float16* b_row = &sS_T[wn * 16 + l_mn][0];
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                gdn_half16_vec af = *reinterpret_cast<const gdn_half16_vec*>(a_row + k0);
                gdn_half16_vec bf = *reinterpret_cast<const gdn_half16_vec*>(b_row + k0);
                ws_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, ws_acc);
            }
            int32_t v_loc = wn * 16 + l_mn;
            int32_t v_col = v_tile * 32 + v_loc;
            const _Float16* u0_ptr = wy_U0 + mat_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t t_loc = wm * 16 + 2 * i + l_half;
                float u_val = (t_loc < L) ? ((float)u0_ptr[t_loc * 128 + v_col] - ws_acc[i]) : 0.0f;
                sU_T[v_loc][t_loc] = (_Float16)u_val;
            }
        }
        __syncthreads();

        // 3. Load Qs[32, 128] into sMat + M_causal[32, 32] into sM
        load_mat_32x128(wy_Qs + mat_base);
        for (int32_t idx = tid; idx < 32 * 32; idx += 128) {
            int32_t r = idx >> 5, c = idx & 31;
            sM[r][c] = wy_Mcausal[mc_base + idx];
        }
        __syncthreads();

        // 4. Compute Y = Qs @ S + M_causal @ U (32x32 via 10 FP16 WMMA steps!) -> write raw_out!
        {
            gdn_float8_vec y_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const _Float16* qa_row = &sMat[(wm * 16 + l_mn) * 136];
            const _Float16* sb_row = &sS_T[wn * 16 + l_mn][0];
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                gdn_half16_vec af = *reinterpret_cast<const gdn_half16_vec*>(qa_row + k0);
                gdn_half16_vec bf = *reinterpret_cast<const gdn_half16_vec*>(sb_row + k0);
                y_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, y_acc);
            }
            const _Float16* ma_row = &sM[wm * 16 + l_mn][0];
            const _Float16* ub_row = &sU_T[wn * 16 + l_mn][0];
            #pragma unroll
            for (int j0 = 0; j0 < 32; j0 += 16) {
                gdn_half16_vec af = *reinterpret_cast<const gdn_half16_vec*>(ma_row + j0);
                gdn_half16_vec bf = *reinterpret_cast<const gdn_half16_vec*>(ub_row + j0);
                y_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, y_acc);
            }
            int32_t v_col = v_tile * 32 + wn * 16 + l_mn;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t t_loc = wm * 16 + 2 * i + l_half;
                if (t_loc < L) {
                    raw_out[((size_t)(t0 + t_loc) * n_v_heads + vh) * 128 + v_col] = y_acc[i];
                }
            }
        }
        __syncthreads();

        // 5. Load Kt[32, 128] transposed into sMat as sKt_T[128][40]!
        const _Float16* kt_ptr = wy_Kt + mat_base;
        for (int32_t t = 0; t < 32; ++t) {
            sMat[tid * 40 + t] = kt_ptr[t * 128 + tid];
        }
        __syncthreads();

        // 6. Update S_reg = cdecay * S_reg + Kt^T @ U via 8 FP16 WMMA steps (ZERO global S spill!)
        const float cdec = wy_cdecay[(size_t)ck * n_v_heads + vh];
        #pragma unroll
        for (int km = 0; km < 2; ++km) {
            const _Float16* ka_row = &sMat[(wid * 32 + km * 16 + l_mn) * 40];
            gdn_half16_vec af0 = *reinterpret_cast<const gdn_half16_vec*>(ka_row + 0);
            gdn_half16_vec af1 = *reinterpret_cast<const gdn_half16_vec*>(ka_row + 16);
            #pragma unroll
            for (int vn = 0; vn < 2; ++vn) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) S_reg[km][vn][i] *= cdec;
                const _Float16* ub_row = &sU_T[vn * 16 + l_mn][0];
                gdn_half16_vec bf0 = *reinterpret_cast<const gdn_half16_vec*>(ub_row + 0);
                gdn_half16_vec bf1 = *reinterpret_cast<const gdn_half16_vec*>(ub_row + 16);
                S_reg[km][vn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, S_reg[km][vn]);
                S_reg[km][vn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, S_reg[km][vn]);
            }
        }
        __syncthreads();
    }

    // Store final FP32 S_reg back to exact [32, 8, 2, 64, 16] layout!
    #pragma unroll
    for (int km = 0; km < 2; ++km) {
        #pragma unroll
        for (int vn = 0; vn < 2; ++vn) {
            int32_t v_col = v_tile * 32 + vn * 16 + l_mn;
            int32_t v_t8  = v_col >> 4;
            int32_t v_l16 = v_col & 15;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int32_t k_idx  = wid * 32 + km * 16 + 2 * i + l_half;
                int32_t k_half = k_idx >> 6;
                int32_t k_rem  = k_idx & 63;
                size_t idx = ((((size_t)vh * 8 + v_t8) * 2 + k_half) * 64 + k_rem) * 16 + v_l16;
                state_out[idx] = S_reg[km][vn][i];
            }
        }
    }
}

// ============================================================================
// 2C. Fused Wave32 Sigmoid-Gated RMSNorm + Optional Direct ActQ8 Quantization!
//     1 Wave32 per 128-dim V-head -> 4 contiguous 32-element groups = exact ActQ8!
//     Eliminates 30 launch_quantize_act_q8 launches + 30 global [M, 4096] reloads!
// ============================================================================
__global__ void gdn_rms_norm_gated_q8_w32_kernel(
    float*       __restrict__ out_f32,
    const float* __restrict__ z,
    const float* __restrict__ ssm_norm_w,
    int8_t*      __restrict__ q8_qs,
    __half*      __restrict__ q8_d,
    __half2*     __restrict__ q8_sum16,
    int32_t M, int32_t n_v_heads, float eps)
{
    int32_t head_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int32_t lane     = threadIdx.x & 31;
    if (head_idx >= M * n_v_heads) return;

    float*       o_base = out_f32 + (size_t)head_idx * 128;
    const float* z_base = z       + (size_t)head_idx * 128;

    float ov[4], zv[4], wv[4];
    float sq_local = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int32_t d = (g << 5) + lane;
        ov[g] = o_base[d];
        zv[g] = z_base[d];
        wv[g] = ssm_norm_w[d];
        sq_local = fmaf(ov[g], ov[g], sq_local);
    }
    float sq = gdn_w32_sum(sq_local);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int32_t d = (g << 5) + lane;
        float v = ov[g] * inv_rms * wv[g] * gdn_sigmoid(zv[g]);
        o_base[d] = v;

        if (q8_qs) {
            float amax  = gdn_w32_max(fabsf(v));
            float sc    = amax * (1.0f / 127.0f);
            float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q   = max(-127, min(127, __float2int_rn(v * inv_d)));
            int32_t g_abs = head_idx * 4 + g;
            q8_qs[(g_abs << 5) + lane] = (int8_t)q;
            float s16  = gdn_h16_sum(v);
            float s_hi = __shfl(s16, 16, 32);
            if (lane == 0) {
                q8_d[g_abs]     = __float2half(sc);
                q8_sum16[g_abs] = __floats2half2_rn(s16, s_hi);
            }
        }
    }
}

void launch_gdn_recurrence_fused(
    const float* q, const float* k, const float* v, const float* z,
    const float* beta, const float* decay, const float* ssm_norm_w,
    const float* state_in, float* state_out, float* out_f32,
    int32_t M, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    float eps, hipStream_t stream,
    const ActQ8* out_q8)
{
    if (M < 32) {
        hipLaunchKernelGGL(
            gdn_recurrence_w32_kernel, dim3(n_v_heads, 8), dim3(32), 0, stream,
            q, k, v, beta, decay, state_in, state_out, out_f32, M, n_k_heads, n_v_heads);
    } else {
        // Chunked WY Parallel FP16 WMMA Gated DeltaNet (super-chunks of up to 512 tokens!)
        GdnWyScratch& sc = get_gdn_wy_scratch();
        constexpr int SUPER = GdnWyScratch::MAX_CHUNKS * 32; // 512
        const float* cur_in = state_in;
        for (int32_t m_base = 0; m_base < M; m_base += SUPER) {
            int32_t L_tot    = (M - m_base > SUPER) ? SUPER : (M - m_base);
            int32_t n_chunks = (L_tot + 31) / 32;

            hipLaunchKernelGGL(
                gdn_chunk_wy_prep_kernel, dim3(n_v_heads, n_chunks), dim3(128), 0, stream,
                q, k, v, beta, decay,
                sc.W, sc.U0, sc.Qs, sc.Kt, sc.Mcausal, sc.cdecay,
                m_base, L_tot, n_k_heads, n_v_heads);

            hipLaunchKernelGGL(
                gdn_chunk_wy_state_wmma_kernel, dim3(n_v_heads, 4), dim3(128), 0, stream,
                sc.W, sc.U0, sc.Qs, sc.Kt, sc.Mcausal, sc.cdecay,
                cur_in, state_out, out_f32,
                m_base, L_tot, n_chunks, n_v_heads);

            cur_in = state_out;
        }
    }

    int32_t total_heads = M * n_v_heads;
    hipLaunchKernelGGL(
        gdn_rms_norm_gated_q8_w32_kernel, dim3((total_heads + 3) / 4), dim3(128), 0, stream,
        out_f32, z, ssm_norm_w,
        out_q8 ? out_q8->qs : nullptr,
        out_q8 ? reinterpret_cast<__half*>(out_q8->d) : nullptr,
        out_q8 ? reinterpret_cast<__half2*>(out_q8->sum16) : nullptr,
        M, n_v_heads, eps);
}

// ============================================================================
// 3. Fast State-Only Replay Kernel (for MTP partial accept a < K+1!)
// ============================================================================
__launch_bounds__(32, 10)
__global__ void gdn_state_replay_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ decay,
    float*       __restrict__ state,
    int32_t n_accept, int32_t n_k_heads, int32_t n_v_heads)
{
    const int32_t vh      = blockIdx.x;
    const int32_t v_tile  = blockIdx.y;
    const int32_t kh      = vh % n_k_heads;
    const int32_t lane    = threadIdx.x;
    const int32_t v_local = lane & 15;
    const int32_t k_half  = lane >> 4;
    const int32_t v_col   = v_tile * 16 + v_local;
    const int32_t k_off4  = k_half * 16;

    const size_t tile_base = (((size_t)vh * 8 + v_tile) * 2 + k_half) * (64 * 16);
    float* s_ptr = state + tile_base + v_local;

    __shared__ float4 s_k4[32];

    float s[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = s_ptr[i * 16];

    for (int32_t t = 0; t < n_accept; ++t) {
        s_k4[lane] = reinterpret_cast<const float4*>(k + ((size_t)t * n_k_heads + kh) * 128)[lane];
        __syncthreads();
        const float beta_t  = beta [(size_t)t * n_v_heads + vh];
        const float decay_t = decay[(size_t)t * n_v_heads + vh];
        const float v_t     = v[((size_t)t * n_v_heads + vh) * 128 + v_col];

        float kv_half = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            float4 kv = s_k4[k_off4 + b];
            kv_half = fmaf(s[b * 4 + 0], kv.x, kv_half);
            kv_half = fmaf(s[b * 4 + 1], kv.y, kv_half);
            kv_half = fmaf(s[b * 4 + 2], kv.z, kv_half);
            kv_half = fmaf(s[b * 4 + 3], kv.w, kv_half);
            if ((b & 1) == 1) asm volatile("" : "+v"(kv_half) :: "memory");
        }
        float kv_mem = (kv_half + __shfl_xor(kv_half, 16, 32)) * decay_t;
        float delta  = (v_t - kv_mem) * beta_t;

        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            float4 kv = s_k4[k_off4 + b];
            s[b * 4 + 0] = fmaf(s[b * 4 + 0], decay_t, kv.x * delta);
            s[b * 4 + 1] = fmaf(s[b * 4 + 1], decay_t, kv.y * delta);
            s[b * 4 + 2] = fmaf(s[b * 4 + 2], decay_t, kv.z * delta);
            s[b * 4 + 3] = fmaf(s[b * 4 + 3], decay_t, kv.w * delta);
            if ((b & 1) == 1) asm volatile("" : "+v"(s[b * 4 + 3]) :: "memory");
        }
    }

    #pragma unroll
    for (int i = 0; i < 64; ++i) s_ptr[i * 16] = s[i];
}

void launch_gdn_state_replay(
    const float* k, const float* v, const float* beta, const float* decay,
    float* state_inout, int32_t n_accept, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    hipStream_t stream)
{
    if (n_accept <= 0) return;
    hipLaunchKernelGGL(
        gdn_state_replay_kernel, dim3(n_v_heads, 8), dim3(32), 0, stream,
        k, v, beta, decay, state_inout, n_accept, n_k_heads, n_v_heads);
}

// ============================================================================
// 4. Fast In-Place Coalesced SoA Conv1D History Rewind + Batched 30-Layer Commit!
//    - Eliminates 31 D2D hipMemcpyAsync calls AND collapses 60 kernel launches -> 2!
// ============================================================================
__launch_bounds__(32, 10)
__global__ void gdn_state_replay_batched_kernel(
    const GdnReplayLayerDesc* __restrict__ descs,
    int32_t n_accept, int32_t n_k_heads, int32_t n_v_heads)
{
    const GdnReplayLayerDesc d = descs[blockIdx.z];
    const int32_t vh      = blockIdx.x;
    const int32_t v_tile  = blockIdx.y;
    const int32_t kh      = vh % n_k_heads;
    const int32_t lane    = threadIdx.x;
    const int32_t v_local = lane & 15;
    const int32_t k_half  = lane >> 4;
    const int32_t v_col   = v_tile * 16 + v_local;
    const int32_t k_off4  = k_half * 16;

    const size_t tile_base = (((size_t)vh * 8 + v_tile) * 2 + k_half) * (64 * 16);
    float* s_ptr = d.gdn_state + tile_base + v_local;

    __shared__ float4 s_k4[32];

    float s[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = s_ptr[i * 16];

    for (int32_t t = 0; t < n_accept; ++t) {
        s_k4[lane] = reinterpret_cast<const float4*>(d.replay_k + ((size_t)t * n_k_heads + kh) * 128)[lane];
        __syncthreads();
        const float beta_t  = d.replay_beta [(size_t)t * n_v_heads + vh];
        const float decay_t = d.replay_decay[(size_t)t * n_v_heads + vh];
        const float v_t     = d.replay_v[((size_t)t * n_v_heads + vh) * 128 + v_col];

        float kv_half = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            float4 kv = s_k4[k_off4 + b];
            kv_half = fmaf(s[b * 4 + 0], kv.x, kv_half);
            kv_half = fmaf(s[b * 4 + 1], kv.y, kv_half);
            kv_half = fmaf(s[b * 4 + 2], kv.z, kv_half);
            kv_half = fmaf(s[b * 4 + 3], kv.w, kv_half);
            if ((b & 1) == 1) asm volatile("" : "+v"(kv_half) :: "memory");
        }
        float kv_mem = (kv_half + __shfl_xor(kv_half, 16, 32)) * decay_t;
        float delta  = (v_t - kv_mem) * beta_t;

        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            float4 kv = s_k4[k_off4 + b];
            s[b * 4 + 0] = fmaf(s[b * 4 + 0], decay_t, kv.x * delta);
            s[b * 4 + 1] = fmaf(s[b * 4 + 1], decay_t, kv.y * delta);
            s[b * 4 + 2] = fmaf(s[b * 4 + 2], decay_t, kv.z * delta);
            s[b * 4 + 3] = fmaf(s[b * 4 + 3], decay_t, kv.w * delta);
            if ((b & 1) == 1) asm volatile("" : "+v"(s[b * 4 + 3]) :: "memory");
        }
    }

    #pragma unroll
    for (int i = 0; i < 64; ++i) s_ptr[i * 16] = s[i];
}

void launch_gdn_state_replay_batched(
    const GdnReplayLayerDesc* descs_dev, int32_t n_layers,
    int32_t n_accept, int32_t n_k_heads, int32_t n_v_heads, int32_t head_dim,
    hipStream_t stream)
{
    (void)head_dim;
    if (n_accept <= 0 || n_layers <= 0) return;
    hipLaunchKernelGGL(
        gdn_state_replay_batched_kernel, dim3(n_v_heads, 8, n_layers), dim3(32), 0, stream,
        descs_dev, n_accept, n_k_heads, n_v_heads);
}

__global__ void conv_state_rewind_kernel(
    const float* __restrict__ batch_in,
    const float* prev_state, // SoA [hist_len, channels]; may alias new_state (in-place!)
    float*       new_state,  // SoA [hist_len, channels]
    int32_t n_accept, int32_t channels, int32_t qkvz_stride, int32_t hist_len)
{
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float tmp[16];
    for (int32_t s = 0; s < hist_len; ++s) {
        int32_t t = n_accept - hist_len + s;
        if (t < 0) tmp[s] = prev_state[(size_t)(hist_len + t) * channels + c];
        else       tmp[s] = batch_in[(size_t)t * qkvz_stride + c];
    }
    for (int32_t s = 0; s < hist_len; ++s) {
        new_state[(size_t)s * channels + c] = tmp[s];
    }
}

void launch_conv_state_rewind(
    const float* qkvz_batch, const float* prev_conv_state, float* new_conv_state,
    int32_t n_accept, int32_t channels, int32_t qkvz_stride, int32_t hist_len,
    hipStream_t stream)
{
    hipLaunchKernelGGL(
        conv_state_rewind_kernel, dim3((channels + 255) / 256), dim3(256), 0, stream,
        qkvz_batch, prev_conv_state, new_conv_state, n_accept, channels, qkvz_stride, hist_len);
}

__global__ void conv_state_rewind_batched_kernel(
    const GdnReplayLayerDesc* __restrict__ descs,
    int32_t n_accept, int32_t channels, int32_t qkvz_stride, int32_t hist_len)
{
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const GdnReplayLayerDesc d = descs[blockIdx.y];
    float* state = d.conv_state; // SoA [hist_len, channels], updated 100% in-place!
    float tmp[4];
    for (int32_t s = 0; s < hist_len; ++s) {
        int32_t t = n_accept - hist_len + s;
        if (t < 0) tmp[s] = state[(size_t)(hist_len + t) * channels + c];
        else       tmp[s] = d.replay_qkvz[(size_t)t * qkvz_stride + c];
    }
    for (int32_t s = 0; s < hist_len; ++s) {
        state[(size_t)s * channels + c] = tmp[s];
    }
}

void launch_conv_state_rewind_batched(
    const GdnReplayLayerDesc* descs_dev, int32_t n_layers,
    int32_t n_accept, int32_t channels, int32_t qkvz_stride, int32_t hist_len,
    hipStream_t stream)
{
    if (n_accept <= 0 || n_layers <= 0) return;
    hipLaunchKernelGGL(
        conv_state_rewind_batched_kernel, dim3((channels + 255) / 256, n_layers), dim3(256), 0, stream,
        descs_dev, n_accept, channels, qkvz_stride, hist_len);
}

} // namespace strix
