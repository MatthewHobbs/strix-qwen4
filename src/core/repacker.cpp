#include "core/repacker.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <omp.h>

namespace strix {

// ============================================================================
// Portable IEEE-754 FP16 / BF16 <-> FP32 conversion
// ============================================================================
float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) return (uint16_t)(sign | 0x7E00u); // NaN
        return (uint16_t)(sign | 0x7C00u); // Inf
    }
    // Round to nearest even
    uint32_t round_bit = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
    if (round_bit == 0x0400u) { round_bit = 0; exp++; }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | round_bit);
}

float bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ============================================================================
// GGUF block structures (clean-room definitions matching GGUF v3 binary spec)
// ============================================================================
static constexpr int8_t kIQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

void dequant_gguf_row(GgmlType type, const uint8_t* row, float* dst, int32_t K) {
    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, row, (size_t)K * 4);
            return;
        case GgmlType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
            for (int32_t i = 0; i < K; ++i) dst[i] = fp16_to_fp32(p[i]);
            return;
        }
        case GgmlType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(row);
            for (int32_t i = 0; i < K; ++i) dst[i] = bf16_to_fp32(p[i]);
            return;
        }
        case GgmlType::Q8_0: {
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 34;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                float d = fp16_to_fp32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float)qs[i];
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 18;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 2;
                float* out = dst + b * 32;
                for (int i = 0; i < 16; ++i) {
                    out[i]      = d * (float)kIQ4NL_LUT[qs[i] & 0x0F];
                    out[i + 16] = d * (float)kIQ4NL_LUT[qs[i] >> 4];
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 136;
                uint16_t dh, scales_h;
                std::memcpy(&dh,       blk + 0, 2);
                std::memcpy(&scales_h, blk + 2, 2);
                float d = fp16_to_fp32(dh);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs       = blk + 8;
                float* out = dst + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
                           | (((scales_h >> (2 * ib)) & 0x03) << 4);
                    float dl = d * (float)(ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    float* o = out + ib * 32;
                    for (int l = 0; l < 16; ++l) {
                        o[l]      = dl * (float)kIQ4NL_LUT[q[l] & 0x0F];
                        o[l + 16] = dl * (float)kIQ4NL_LUT[q[l] >> 4];
                    }
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 144;
                uint16_t dh, dmh;
                std::memcpy(&dh,  blk,     2);
                std::memcpy(&dmh, blk + 2, 2);
                float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
                const uint8_t* sc_bytes = blk + 4;
                const uint8_t* qs = blk + 16;
                float* out = dst + b * 256;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * c,     sc_bytes, sc0, m0);
                    get_scale_min_k4(2 * c + 1, sc_bytes, sc1, m1);
                    float d0 = d * sc0, min0 = dmin * m0;
                    float d1 = d * sc1, min1 = dmin * m1;
                    const uint8_t* q = qs + c * 32;
                    for (int l = 0; l < 32; ++l) {
                        out[c * 64 + l]      = d0 * (float)(q[l] & 0x0F) - min0;
                        out[c * 64 + 32 + l] = d1 * (float)(q[l] >> 4)   - min1;
                    }
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 176;
                uint16_t dh, dmh;
                std::memcpy(&dh,  blk,     2);
                std::memcpy(&dmh, blk + 2, 2);
                float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
                const uint8_t* sc_bytes = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                float* out = dst + b * 256;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * c,     sc_bytes, sc0, m0);
                    get_scale_min_k4(2 * c + 1, sc_bytes, sc1, m1);
                    float d0 = d * sc0, min0 = dmin * m0;
                    float d1 = d * sc1, min1 = dmin * m1;
                    uint8_t u1 = (uint8_t)(1u << (2 * c));
                    uint8_t u2 = (uint8_t)(1u << (2 * c + 1));
                    const uint8_t* q = qs + c * 32;
                    for (int l = 0; l < 32; ++l) {
                        int v0 = (q[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                        int v1 = (q[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                        out[c * 64 + l]      = d0 * (float)v0 - min0;
                        out[c * 64 + 32 + l] = d1 * (float)v1 - min1;
                    }
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dh; std::memcpy(&dh, blk + 208, 2);
                float d = fp16_to_fp32(dh);
                float* out = dst + b * 256;
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* qlp = ql + h * 64;
                    const uint8_t* qhp = qh + h * 32;
                    const int8_t*  scp = sc + h * 8;
                    float* outp = out + h * 128;
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((qlp[l]      & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((qlp[l]      >> 4)   | (((qhp[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((qlp[l + 32] >> 4)   | (((qhp[l] >> 6) & 3) << 4)) - 32;
                        outp[l +  0] = d * scp[is + 0] * (float)q1;
                        outp[l + 32] = d * scp[is + 2] * (float)q2;
                        outp[l + 64] = d * scp[is + 4] * (float)q3;
                        outp[l + 96] = d * scp[is + 6] * (float)q4;
                    }
                }
            }
            return;
        }
        default:
            fprintf(stderr, "[repacker] Unsupported GgmlType %u in dequant_gguf_row\n", (uint32_t)type);
            std::abort();
    }
}

// ============================================================================
// Helper: Pack 32 unsigned 4-bit nibbles q[0..31] into 16 bytes (4 x uint32_t)
// formatted for direct gfx1151 v_dot4_i32_iu8 & v_wmma_i32_16x16x16_iu8:
//   word[w] bytes 0..3 low nibbles  = q[8*w + 0..3]
//   word[w] bytes 0..3 high nibbles = q[8*w + 4..7]
// ============================================================================
static inline void pack_nibbles_32(const uint8_t q[32], uint8_t out16[16]) {
    for (int w = 0; w < 4; ++w) {
        for (int b = 0; b < 4; ++b) {
            uint8_t lo = q[w * 8 + b]     & 0x0Fu;
            uint8_t hi = q[w * 8 + 4 + b] & 0x0Fu;
            out16[w * 4 + b] = (uint8_t)(lo | (hi << 4));
        }
    }
}

// Pack 32 high-bits (bit 4 of q[0..31]) into 1 uint32_t aligned to pack_nibbles_32:
//   bits [4*0..4*0+3] = high bits of q[0..3]
//   bits [4*1..4*1+3] = high bits of q[4..7]
//   ...
//   bits [4*7..4*7+3] = high bits of q[28..31]
static inline uint32_t pack_hbits_32(const uint8_t q[32]) {
    uint32_t mask = 0;
    for (int i = 0; i < 32; ++i) {
        if (q[i] & 0x10u) mask |= (1u << i);
    }
    return mask;
}

// Pack 16 high 2-bit pairs (bits 4..5 of u[0..15] where u = q + 32 in 0..63)
// into 1 uint32_t so each byte b in 0..3 holds:
//   bits 0..1: hi2(u[0 + b])
//   bits 2..3: hi2(u[4 + b])
//   bits 4..5: hi2(u[8 + b])
//   bits 6..7: hi2(u[12 + b])
static inline uint32_t pack_h2bits_16(const uint8_t u[16]) {
    uint32_t word = 0;
    for (int b = 0; b < 4; ++b) {
        uint8_t h0 = (u[0  + b] >> 4) & 0x3u;
        uint8_t h1 = (u[4  + b] >> 4) & 0x3u;
        uint8_t h2 = (u[8  + b] >> 4) & 0x3u;
        uint8_t h3 = (u[12 + b] >> 4) & 0x3u;
        uint8_t byte_val = (uint8_t)(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
        word |= ((uint32_t)byte_val << (8 * b));
    }
    return word;
}

// Quantize 32 FP32 values into affine 4-bit (SQ4A_G32: w ≈ sc * q - mn, q in 0..15)
static inline void quantize_sq4a_block32(const float x[32], uint8_t out_qs[16], uint32_t& out_sm_h2) {
    float vmin = x[0], vmax = x[0];
    for (int i = 1; i < 32; ++i) {
        if (x[i] < vmin) vmin = x[i];
        if (x[i] > vmax) vmax = x[i];
    }
    // Ensure 0 is representable nicely and range >= 0
    if (vmin > 0.0f) vmin = 0.0f;
    if (vmax < 0.0f) vmax = 0.0f;
    float range = vmax - vmin;
    float sc = range / 15.0f;
    float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    float mn = -vmin; // stored positive so w = sc * q - mn
    uint8_t q[32];
    for (int i = 0; i < 32; ++i) {
        int v = (int)std::lrintf((x[i] + mn) * inv_sc);
        if (v < 0) v = 0;
        if (v > 15) v = 15;
        q[i] = (uint8_t)v;
    }
    pack_nibbles_32(q, out_qs);
    uint16_t h_sc = fp32_to_fp16(sc);
    uint16_t h_mn = fp32_to_fp16(mn);
    out_sm_h2 = (uint32_t)h_sc | ((uint32_t)h_mn << 16);
}

// ============================================================================
// Main Parallel Repacker: GGUF -> gfx1151 Native WeightMatrix
// ============================================================================
WeightMatrix repack_tensor_to_gpu(
    const GgufTensorInfo& src,
    WeightPool& pool,
    bool force_sq4a,
    bool force_f16,
    bool force_f32)
{
    WeightMatrix wm;
    wm.K = (int32_t)src.dims[0];
    wm.N = (src.n_dims >= 2) ? (int32_t)src.dims[1] : 1;
    wm.E = (src.n_dims >= 3) ? (int32_t)src.dims[2] : 1;
    const int64_t total_rows = (int64_t)wm.E * wm.N;
    const size_t  src_row_bytes = ggml_type_row_bytes(src.type, (uint64_t)wm.K);

    // Determine target format
    WeightFormat dst_fmt = WeightFormat::F16;
    if (force_f32) {
        dst_fmt = WeightFormat::F32;
    } else if (force_f16) {
        dst_fmt = WeightFormat::F16;
    } else if (force_sq4a && (wm.K % 32 == 0)) {
        dst_fmt = WeightFormat::SQ4A_G32;
    } else {
        switch (src.type) {
            case GgmlType::Q8_0: dst_fmt = WeightFormat::SQ8_G32;  break;
            case GgmlType::Q4_K: dst_fmt = WeightFormat::SQ4A_G32; break;
            case GgmlType::Q5_K: dst_fmt = WeightFormat::SQ5A_G32; break;
            case GgmlType::Q6_K: dst_fmt = WeightFormat::SQ6_G16;  break;
            case GgmlType::F16:
            case GgmlType::BF16:
            case GgmlType::F32:  dst_fmt = WeightFormat::F16;      break;
            default:             dst_fmt = WeightFormat::SQ4A_G32; break;
        }
    }
    wm.fmt = dst_fmt;

    // 1. F32 target
    if (dst_fmt == WeightFormat::F32) {
        size_t bytes = (size_t)total_rows * wm.K * 4;
        std::vector<float> tmp((size_t)total_rows * wm.K);
        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            dequant_gguf_row(src.type, src.data + r * src_row_bytes, tmp.data() + r * wm.K, wm.K);
        }
        wm.qs = pool.alloc(bytes);
        gpu_memcpy_h2d(wm.qs, tmp.data(), bytes);
        wm.stride_qs = (size_t)wm.N * wm.K * 4;
        wm.total_bytes = bytes;
        return wm;
    }

    // 2. F16 target
    if (dst_fmt == WeightFormat::F16) {
        size_t bytes = (size_t)total_rows * wm.K * 2;
        std::vector<uint16_t> tmp((size_t)total_rows * wm.K);
        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            if (src.type == GgmlType::F16) {
                std::memcpy(tmp.data() + r * wm.K, src.data + r * src_row_bytes, (size_t)wm.K * 2);
            } else {
                std::vector<float> frow(wm.K);
                dequant_gguf_row(src.type, src.data + r * src_row_bytes, frow.data(), wm.K);
                uint16_t* dst_r = tmp.data() + r * wm.K;
                for (int32_t k = 0; k < wm.K; ++k) dst_r[k] = fp32_to_fp16(frow[k]);
            }
        }
        wm.qs = pool.alloc(bytes);
        gpu_memcpy_h2d(wm.qs, tmp.data(), bytes);
        wm.stride_qs = (size_t)wm.N * wm.K * 2;
        wm.total_bytes = bytes;
        return wm;
    }

    const int32_t n_groups32 = wm.K / 32;

    // 3. SQ8_G32 (100% lossless repack of Q8_0)
    if (dst_fmt == WeightFormat::SQ8_G32) {
        size_t qs_bytes = (size_t)total_rows * wm.K;
        size_t sc_bytes = (size_t)total_rows * n_groups32 * 2;
        std::vector<int8_t>   h_qs(qs_bytes);
        std::vector<uint16_t> h_sc((size_t)total_rows * n_groups32);

        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            const uint8_t* srow = src.data + r * src_row_bytes;
            int8_t*   dqs = h_qs.data() + r * wm.K;
            uint16_t* dsc = h_sc.data() + r * n_groups32;
            for (int32_t g = 0; g < n_groups32; ++g) {
                const uint8_t* blk = srow + g * 34;
                std::memcpy(&dsc[g], blk, 2);
                std::memcpy(dqs + g * 32, blk + 2, 32);
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sc_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs.data(), qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sc.data(), sc_bytes);
        wm.stride_qs     = (size_t)wm.N * wm.K;
        wm.stride_scales = (size_t)wm.N * n_groups32 * 2;
        wm.total_bytes   = qs_bytes + sc_bytes;
        return wm;
    }

    // 4. SQ4A_G32 (100% lossless repack of Q4_K, OR turbo/draft re-quant from any type)
    if (dst_fmt == WeightFormat::SQ4A_G32) {
        size_t qs_bytes = (size_t)total_rows * (wm.K / 2);
        size_t sm_bytes = (size_t)total_rows * n_groups32 * 4;
        std::vector<uint8_t>  h_qs(qs_bytes);
        std::vector<uint32_t> h_sm((size_t)total_rows * n_groups32);

        if (src.type == GgmlType::Q4_K && !force_sq4a) {
            const int32_t nb256 = wm.K / 256;
            #pragma omp parallel for schedule(static) if(total_rows >= 64)
            for (int64_t r = 0; r < total_rows; ++r) {
                const uint8_t* srow = src.data + r * src_row_bytes;
                uint8_t*  dqs = h_qs.data() + r * (wm.K / 2);
                uint32_t* dsm = h_sm.data() + r * n_groups32;
                for (int32_t b = 0; b < nb256; ++b) {
                    const uint8_t* blk = srow + b * 144;
                    uint16_t dh, dmh;
                    std::memcpy(&dh, blk, 2);
                    std::memcpy(&dmh, blk + 2, 2);
                    float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
                    const uint8_t* sc_bytes = blk + 4;
                    const uint8_t* qs = blk + 16;
                    for (int c = 0; c < 4; ++c) {
                        uint8_t sc0, m0, sc1, m1;
                        get_scale_min_k4(2 * c,     sc_bytes, sc0, m0);
                        get_scale_min_k4(2 * c + 1, sc_bytes, sc1, m1);
                        uint8_t q0[32], q1[32];
                        const uint8_t* q = qs + c * 32;
                        for (int l = 0; l < 32; ++l) {
                            q0[l] = q[l] & 0x0Fu;
                            q1[l] = q[l] >> 4;
                        }
                        int g0 = b * 8 + 2 * c;
                        int g1 = g0 + 1;
                        pack_nibbles_32(q0, dqs + g0 * 16);
                        pack_nibbles_32(q1, dqs + g1 * 16);
                        dsm[g0] = (uint32_t)fp32_to_fp16(d * sc0) | ((uint32_t)fp32_to_fp16(dmin * m0) << 16);
                        dsm[g1] = (uint32_t)fp32_to_fp16(d * sc1) | ((uint32_t)fp32_to_fp16(dmin * m1) << 16);
                    }
                }
            }
        } else {
            // Re-quantize from any source format to affine 4-bit (SQ4A_G32)
            #pragma omp parallel
            {
                std::vector<float> frow(wm.K);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < total_rows; ++r) {
                    dequant_gguf_row(src.type, src.data + r * src_row_bytes, frow.data(), wm.K);
                    uint8_t*  dqs = h_qs.data() + r * (wm.K / 2);
                    uint32_t* dsm = h_sm.data() + r * n_groups32;
                    for (int32_t g = 0; g < n_groups32; ++g) {
                        quantize_sq4a_block32(frow.data() + g * 32, dqs + g * 16, dsm[g]);
                    }
                }
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sm_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs.data(), qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sm.data(), sm_bytes);
        wm.stride_qs     = (size_t)wm.N * (wm.K / 2);
        wm.stride_scales = (size_t)wm.N * n_groups32 * 4;
        wm.total_bytes   = qs_bytes + sm_bytes;
        return wm;
    }

    // 5. SQ5A_G32 (100% lossless repack of Q5_K)
    if (dst_fmt == WeightFormat::SQ5A_G32) {
        size_t ql_bytes = (size_t)total_rows * (wm.K / 2);
        size_t qh_bytes = (size_t)total_rows * n_groups32 * 4;
        size_t sm_bytes = (size_t)total_rows * n_groups32 * 4;
        std::vector<uint8_t>  h_ql(ql_bytes);
        std::vector<uint32_t> h_qh((size_t)total_rows * n_groups32);
        std::vector<uint32_t> h_sm((size_t)total_rows * n_groups32);

        const int32_t nb256 = wm.K / 256;
        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            const uint8_t* srow = src.data + r * src_row_bytes;
            uint8_t*  dql = h_ql.data() + r * (wm.K / 2);
            uint32_t* dqh = h_qh.data() + r * n_groups32;
            uint32_t* dsm = h_sm.data() + r * n_groups32;
            for (int32_t b = 0; b < nb256; ++b) {
                const uint8_t* blk = srow + b * 176;
                uint16_t dh, dmh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dmh);
                const uint8_t* sc_bytes = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * c,     sc_bytes, sc0, m0);
                    get_scale_min_k4(2 * c + 1, sc_bytes, sc1, m1);
                    uint8_t u1 = (uint8_t)(1u << (2 * c));
                    uint8_t u2 = (uint8_t)(1u << (2 * c + 1));
                    uint8_t q0[32], q1[32];
                    const uint8_t* q = qs + c * 32;
                    for (int l = 0; l < 32; ++l) {
                        q0[l] = (uint8_t)((q[l] & 0x0Fu) | ((qh[l] & u1) ? 16u : 0u));
                        q1[l] = (uint8_t)((q[l] >> 4)    | ((qh[l] & u2) ? 16u : 0u));
                    }
                    int g0 = b * 8 + 2 * c;
                    int g1 = g0 + 1;
                    pack_nibbles_32(q0, dql + g0 * 16);
                    pack_nibbles_32(q1, dql + g1 * 16);
                    dqh[g0] = pack_hbits_32(q0);
                    dqh[g1] = pack_hbits_32(q1);
                    dsm[g0] = (uint32_t)fp32_to_fp16(d * sc0) | ((uint32_t)fp32_to_fp16(dmin * m0) << 16);
                    dsm[g1] = (uint32_t)fp32_to_fp16(d * sc1) | ((uint32_t)fp32_to_fp16(dmin * m1) << 16);
                }
            }
        }
        wm.qs     = pool.alloc(ql_bytes);
        wm.qh     = pool.alloc(qh_bytes);
        wm.scales = pool.alloc(sm_bytes);
        gpu_memcpy_h2d(wm.qs,     h_ql.data(), ql_bytes);
        gpu_memcpy_h2d(wm.qh,     h_qh.data(), qh_bytes);
        gpu_memcpy_h2d(wm.scales, h_sm.data(), sm_bytes);
        wm.stride_qs     = (size_t)wm.N * (wm.K / 2);
        wm.stride_qh     = (size_t)wm.N * n_groups32 * 4;
        wm.stride_scales = (size_t)wm.N * n_groups32 * 4;
        wm.total_bytes   = ql_bytes + qh_bytes + sm_bytes;
        return wm;
    }

    // 6. SQ6_G16 (100% lossless repack of Q6_K)
    if (dst_fmt == WeightFormat::SQ6_G16) {
        const int32_t n_groups16 = wm.K / 16;
        size_t ql_bytes = (size_t)total_rows * (wm.K / 2);
        size_t qh_bytes = (size_t)total_rows * n_groups16 * 4; // 1 uint32 per 16 elems
        size_t sc_bytes = (size_t)total_rows * n_groups16 * 2; // 1 fp16 scale per 16 elems
        std::vector<uint8_t>  h_ql(ql_bytes);
        std::vector<uint32_t> h_qh((size_t)total_rows * n_groups16);
        std::vector<uint16_t> h_sc((size_t)total_rows * n_groups16);

        const int32_t nb256 = wm.K / 256;
        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            const uint8_t* srow = src.data + r * src_row_bytes;
            uint8_t*  dql = h_ql.data() + r * (wm.K / 2);
            uint32_t* dqh = h_qh.data() + r * n_groups16;
            uint16_t* dsc = h_sc.data() + r * n_groups16;
            for (int32_t b = 0; b < nb256; ++b) {
                const uint8_t* blk = srow + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dh; std::memcpy(&dh, blk + 208, 2);
                float d = fp16_to_fp32(dh);

                // Extract all 256 unsigned 6-bit values u = (q + 32) in [0..63] and 16 scales
                uint8_t u256[256];
                float   s16[16];
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* qlp = ql + h * 64;
                    const uint8_t* qhp = qh + h * 32;
                    const int8_t*  scp = sc + h * 8;
                    for (int g = 0; g < 8; ++g) s16[h * 8 + g] = d * (float)scp[g];
                    for (int l = 0; l < 32; ++l) {
                        u256[h * 128 + l +  0] = (uint8_t)((qlp[l]      & 0x0Fu) | (((qhp[l] >> 0) & 3u) << 4));
                        u256[h * 128 + l + 32] = (uint8_t)((qlp[l + 32] & 0x0Fu) | (((qhp[l] >> 2) & 3u) << 4));
                        u256[h * 128 + l + 64] = (uint8_t)((qlp[l]      >> 4)    | (((qhp[l] >> 4) & 3u) << 4));
                        u256[h * 128 + l + 96] = (uint8_t)((qlp[l + 32] >> 4)    | (((qhp[l] >> 6) & 3u) << 4));
                    }
                }
                for (int g32 = 0; g32 < 8; ++g32) {
                    const uint8_t* u32 = u256 + g32 * 32;
                    pack_nibbles_32(u32, dql + (b * 8 + g32) * 16);
                    int g16_0 = (b * 8 + g32) * 2;
                    dqh[g16_0 + 0] = pack_h2bits_16(u32);
                    dqh[g16_0 + 1] = pack_h2bits_16(u32 + 16);
                    dsc[g16_0 + 0] = fp32_to_fp16(s16[g32 * 2 + 0]);
                    dsc[g16_0 + 1] = fp32_to_fp16(s16[g32 * 2 + 1]);
                }
            }
        }
        wm.qs     = pool.alloc(ql_bytes);
        wm.qh     = pool.alloc(qh_bytes);
        wm.scales = pool.alloc(sc_bytes);
        gpu_memcpy_h2d(wm.qs,     h_ql.data(), ql_bytes);
        gpu_memcpy_h2d(wm.qh,     h_qh.data(), qh_bytes);
        gpu_memcpy_h2d(wm.scales, h_sc.data(), sc_bytes);
        wm.stride_qs     = (size_t)wm.N * (wm.K / 2);
        wm.stride_qh     = (size_t)wm.N * n_groups16 * 4;
        wm.stride_scales = (size_t)wm.N * n_groups16 * 2;
        wm.total_bytes   = ql_bytes + qh_bytes + sc_bytes;
        return wm;
    }

    std::abort();
}

float* upload_f32_vector(const GgufTensorInfo& src, WeightPool& pool) {
    uint64_t ne = 1;
    for (uint32_t d = 0; d < src.n_dims; ++d) ne *= src.dims[d];
    std::vector<float> tmp(ne);
    uint64_t rows = ne / src.dims[0];
    size_t rbytes = ggml_type_row_bytes(src.type, src.dims[0]);
    for (uint64_t r = 0; r < rows; ++r) {
        dequant_gguf_row(src.type, src.data + r * rbytes, tmp.data() + r * src.dims[0], (int32_t)src.dims[0]);
    }
    float* d_ptr = static_cast<float*>(pool.alloc(ne * sizeof(float)));
    gpu_memcpy_h2d(d_ptr, tmp.data(), ne * sizeof(float));
    return d_ptr;
}

WeightMatrix repack_bf16_to_gpu(
    const uint16_t* src_bf16,
    int32_t N, int32_t K,
    WeightPool& pool,
    WeightFormat target_fmt)
{
    WeightMatrix wm;
    wm.E = 1;
    wm.N = N;
    wm.K = K;
    wm.fmt = target_fmt;

    if (target_fmt == WeightFormat::F32) {
        size_t ne = (size_t)N * K;
        std::vector<float> tmp(ne);
        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int32_t r = 0; r < N; ++r) {
            const uint16_t* sr = src_bf16 + (size_t)r * K;
            float* dr = tmp.data() + (size_t)r * K;
            for (int32_t k = 0; k < K; ++k) dr[k] = bf16_to_fp32(sr[k]);
        }
        size_t bytes = ne * sizeof(float);
        wm.qs = pool.alloc(bytes);
        gpu_memcpy_h2d(wm.qs, tmp.data(), bytes);
        wm.stride_qs = bytes;
        wm.total_bytes = bytes;
        return wm;
    }

    if (target_fmt == WeightFormat::F16) {
        size_t ne = (size_t)N * K;
        std::vector<uint16_t> tmp(ne);
        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int32_t r = 0; r < N; ++r) {
            const uint16_t* sr = src_bf16 + (size_t)r * K;
            uint16_t* dr = tmp.data() + (size_t)r * K;
            for (int32_t k = 0; k < K; ++k) dr[k] = fp32_to_fp16(bf16_to_fp32(sr[k]));
        }
        size_t bytes = ne * sizeof(uint16_t);
        wm.qs = pool.alloc(bytes);
        gpu_memcpy_h2d(wm.qs, tmp.data(), bytes);
        wm.stride_qs = bytes;
        wm.total_bytes = bytes;
        return wm;
    }

    if (target_fmt == WeightFormat::SQ8_G32) {
        const int32_t n_groups = K / 32;
        size_t qs_bytes = (size_t)N * K;
        size_t sc_bytes = (size_t)N * n_groups * sizeof(uint16_t);
        std::vector<int8_t>   h_qs(qs_bytes);
        std::vector<uint16_t> h_sc((size_t)N * n_groups);

        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int32_t r = 0; r < N; ++r) {
            const uint16_t* sr = src_bf16 + (size_t)r * K;
            int8_t*   dqs = h_qs.data() + (size_t)r * K;
            uint16_t* dsc = h_sc.data() + (size_t)r * n_groups;
            for (int32_t g = 0; g < n_groups; ++g) {
                float tmp[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = bf16_to_fp32(sr[g * 32 + i]);
                    tmp[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                float d = amax / 127.0f;
                float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                dsc[g] = fp32_to_fp16(d);
                for (int i = 0; i < 32; ++i) {
                    int q = (int)std::lrintf(tmp[i] * inv_d);
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                    dqs[g * 32 + i] = (int8_t)q;
                }
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sc_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs.data(), qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sc.data(), sc_bytes);
        wm.stride_qs     = qs_bytes;
        wm.stride_scales = sc_bytes;
        wm.total_bytes   = qs_bytes + sc_bytes;
        return wm;
    }

    if (target_fmt == WeightFormat::SQ4A_G32) {
        const int32_t n_groups = K / 32;
        size_t qs_bytes = (size_t)N * (K / 2);
        size_t sm_bytes = (size_t)N * n_groups * 4;
        std::vector<uint8_t>  h_qs(qs_bytes);
        std::vector<uint32_t> h_sm((size_t)N * n_groups);

        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int32_t r = 0; r < N; ++r) {
            const uint16_t* sr = src_bf16 + (size_t)r * K;
            uint8_t*  dqs = h_qs.data() + (size_t)r * (K / 2);
            uint32_t* dsm = h_sm.data() + (size_t)r * n_groups;
            for (int32_t g = 0; g < n_groups; ++g) {
                float tmp[32];
                for (int i = 0; i < 32; ++i) tmp[i] = bf16_to_fp32(sr[g * 32 + i]);
                quantize_sq4a_block32(tmp, dqs + g * 16, dsm[g]);
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sm_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs.data(), qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sm.data(), sm_bytes);
        wm.stride_qs     = qs_bytes;
        wm.stride_scales = sm_bytes;
        wm.total_bytes   = qs_bytes + sm_bytes;
        return wm;
    }

    fprintf(stderr, "[repacker] Unsupported target format %s for BF16 repack\n", weight_format_name(target_fmt));
    std::abort();
}

float* upload_bf16_as_f32(const uint16_t* src_bf16, size_t ne, WeightPool& pool) {
    std::vector<float> tmp(ne);
    for (size_t i = 0; i < ne; ++i) tmp[i] = bf16_to_fp32(src_bf16[i]);
    float* d_ptr = static_cast<float*>(pool.alloc(ne * sizeof(float)));
    gpu_memcpy_h2d(d_ptr, tmp.data(), ne * sizeof(float));
    return d_ptr;
}

void* upload_raw_to_gpu(const void* src, size_t nbytes, WeightPool& pool) {
    void* d_ptr = pool.alloc(nbytes);
    gpu_memcpy_h2d(d_ptr, src, nbytes);
    return d_ptr;
}

} // namespace strix
