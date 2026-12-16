#include "core/iq4.h"
#include "kernels/kernels.h"
#include <hip/hip_runtime.h>
#include <cmath>

namespace strix {

template<bool Broadcast>
__global__ void expand_iq4_kernel(const uint8_t* packed, float* values, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint8_t* block = packed + (i / iq4_block_width) * iq4_block_bytes;
    const unsigned code = (block[2 + (i & 15)] >> ((i & 16) ? 4 : 0)) & 15;
    const float value = __half2float(*reinterpret_cast<const __half*>(block)) * iq4_value(code);
    if constexpr (Broadcast) {
        const int offset = (i / 2048) * 8192 + (i % 2048);
        #pragma unroll
        for (int c = 0; c < 4; ++c) values[offset + c * 2048] = value;
    } else {
        values[i] = value;
    }
}

void launch_expand_iq4(const uint8_t* packed, float* values, int value_count, hipStream_t stream) {
    hipLaunchKernelGGL(expand_iq4_kernel<false>, dim3((value_count + 255) / 256), dim3(256), 0, stream,
                       packed, values, value_count);
}
void launch_iq4_hc_init(const uint8_t* packed, float* streams, int rows, hipStream_t stream) {
    hipLaunchKernelGGL(expand_iq4_kernel<true>, dim3(rows * 8), dim3(256), 0, stream,
                       packed, streams, rows * 2048);
}

__device__ __forceinline__ float ple_w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float ple_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ple_silu(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// Step 1: Fused PLE Grouped RMSNorm(key, query) -> Signed-Sqrt Sigmoid Gate ->
//         Gated Value -> Grouped RMSNorm(conv_in) + Add Gated Value into res_hc!
//   Grid: (hc_count = 4, M), Block: 256 threads (each handles 8 dims of H=2048)
// ============================================================================
__global__ void ple_gate_norm_kernel(
    float*       __restrict__ res_hc,       // [M, hc * H] (in/out: adds gated_val!)
    const float* __restrict__ ple_key,      // [M, hc * H]
    const float* __restrict__ ple_val,      // [M, H]
    const float* __restrict__ norm_key_w,   // [hc * H]
    const float* __restrict__ norm_query_w, // [hc * H]
    const float* __restrict__ norm_conv_w,  // [hc * H]
    float*       __restrict__ conv_in_out,  // [M, hc * H]
    int32_t M, int32_t H, int32_t hc_count, float eps)
{
    int32_t c = blockIdx.x; // stream 0..3
    int32_t m = blockIdx.y; // token 0..M-1
    int32_t tid = threadIdx.x; // 0..255
    if (c >= hc_count || m >= M) return;

    const size_t base = (size_t)m * (hc_count * H) + (size_t)c * H;
    const size_t woff = (size_t)c * H;
    const float* val_row = ple_val + (size_t)m * H;

    // 1. Compute RMS denominators for key[c] and query[c] (= res_hc[c])
    float sq_k = 0.0f, sq_q = 0.0f;
    for (int32_t d = tid; d < H; d += blockDim.x) {
        float kv = ple_key[base + d];
        float qv = res_hc[base + d];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    sq_k = ple_w32_sum(sq_k);
    sq_q = ple_w32_sum(sq_q);

    __shared__ float sk[8], sq[8], sd[8];
    int32_t wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { sk[wid] = sq_k; sq[wid] = sq_q; }
    __syncthreads();
    if (wid == 0) {
        float tk = (lane < 8) ? sk[lane] : 0.0f;
        float tq = (lane < 8) ? sq[lane] : 0.0f;
        tk = ple_w32_sum(tk);
        tq = ple_w32_sum(tq);
        if (lane == 0) {
            sk[0] = rsqrtf(tk / (float)H + eps);
            sq[0] = rsqrtf(tq / (float)H + eps);
        }
    }
    __syncthreads();
    float inv_k = sk[0];
    float inv_q = sq[0];

    // 2. Per-stream dot product: s = dot(norm_k, norm_q) / sqrt(H)
    float dot = 0.0f;
    for (int32_t d = tid; d < H; d += blockDim.x) {
        float kn = ple_key[base + d] * inv_k * norm_key_w[woff + d];
        float qn = res_hc[base + d]  * inv_q * norm_query_w[woff + d];
        dot += kn * qn;
    }
    dot = ple_w32_sum(dot);
    if (lane == 0) sd[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float td = (lane < 8) ? sd[lane] : 0.0f;
        td = ple_w32_sum(td);
        if (lane == 0) {
            float s = td * rsqrtf((float)H);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float signed_sqrt = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
            sd[0] = ple_sigmoid(signed_sqrt);
        }
    }
    __syncthreads();
    float gate = sd[0];

    // 3. Compute gated_value = gate * value[d], RMSNorm(gated_value) -> conv_in,
    //    AND add gated_value into res_hc[base + d]!
    float sq_g = 0.0f;
    for (int32_t d = tid; d < H; d += blockDim.x) {
        float gv = gate * val_row[d];
        sq_g += gv * gv;
    }
    sq_g = ple_w32_sum(sq_g);
    if (lane == 0) sq[wid] = sq_g;
    __syncthreads();
    if (wid == 0) {
        float tg = (lane < 8) ? sq[lane] : 0.0f;
        tg = ple_w32_sum(tg);
        if (lane == 0) sq[0] = rsqrtf(tg / (float)H + eps);
    }
    __syncthreads();
    float inv_g = sq[0];

    for (int32_t d = tid; d < H; d += blockDim.x) {
        float gv = gate * val_row[d];
        res_hc[base + d] += gv;
        conv_in_out[base + d] = gv * inv_g * norm_conv_w[woff + d];
    }
}

// ============================================================================
// Step 2: Dilated Causal Depthwise Conv1D (k=4, dilation=3, hist=9) + SiLU + Add to res_hc!
//   conv_w: [hc_dim, 4] (channel ch has weights conv_w[ch * 4 + 0..3])
//   conv_state: [hc_dim, 9] (last 9 samples per channel)
//   out[ch, t] = silu( sum_{k=0..3} conv_w[ch, k] * x[ch, t - (3 - k) * 3] )
// ============================================================================
__global__ void ple_dilated_conv_add_kernel(
    float*       __restrict__ res_hc,         // [M, hc_dim] in/out
    const float* __restrict__ conv_in,        // [M, hc_dim]
    const float* __restrict__ conv_w,         // [hc_dim, 4]
    const float* __restrict__ conv_state_in,  // [hc_dim, 9]
    float*       __restrict__ conv_state_out, // [hc_dim, 9]
    int32_t M, int32_t hc_dim, int32_t kernel_size, int32_t dilation)
{
    int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;

    const int32_t hist = (kernel_size - 1) * dilation; // 9

    float w[4];
    if (kernel_size == 4) {
        float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t)ch * 4);
        w[0] = wv.x; w[1] = wv.y; w[2] = wv.z; w[3] = wv.w;
    } else {
        for (int32_t k = 0; k < kernel_size; ++k) w[k] = conv_w[ch * kernel_size + k];
    }

    // Load 9-element SoA [hist, hc_dim] rolling buffer with 100% coalesced 128B transactions!
    float h[12];
    for (int32_t s = 0; s < hist; ++s) h[s] = conv_state_in[(size_t)s * hc_dim + ch];

    for (int32_t t = 0; t < M; ++t) {
        float x = conv_in[(size_t)t * hc_dim + ch];
        float acc = x * w[kernel_size - 1];
        for (int32_t k = 0; k < kernel_size - 1; ++k) {
            acc += h[k * dilation] * w[k];
        }
        res_hc[(size_t)t * hc_dim + ch] += ple_silu(acc);

        // Shift history buffer by 1
        for (int32_t s = 0; s < hist - 1; ++s) h[s] = h[s + 1];
        h[hist - 1] = x;
    }

    for (int32_t s = 0; s < hist; ++s) conv_state_out[(size_t)s * hc_dim + ch] = h[s];
}

void launch_ple_gate_and_conv(
    float* res_hc, const float* ple_key_in, const float* ple_val_in,
    const float* norm_key_w, const float* norm_query_w, const float* norm_conv_w,
    const float* conv_w, const float* conv_state_in, float* conv_state_out,
    float* normed_hist_tmp,
    int32_t M, int32_t H, int32_t hc_count, int32_t kernel_size, int32_t dilation,
    float eps, hipStream_t stream)
{
    int32_t hc_dim = hc_count * H;
    hipLaunchKernelGGL(
        ple_gate_norm_kernel, dim3(hc_count, M), dim3(256), 0, stream,
        res_hc, ple_key_in, ple_val_in,
        norm_key_w, norm_query_w, norm_conv_w,
        normed_hist_tmp, M, H, hc_count, eps);

    hipLaunchKernelGGL(
        ple_dilated_conv_add_kernel, dim3((hc_dim + 255) / 256), dim3(256), 0, stream,
        res_hc, normed_hist_tmp, conv_w, conv_state_in, conv_state_out,
        M, hc_dim, kernel_size, dilation);
}

} // namespace strix
