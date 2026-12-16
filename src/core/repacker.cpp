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

// Pack 8 pairs of 6-bit (sc[0..7], mn[0..7]) + fp16 (d, dmin) into 16 bytes (4 x uint32_t)
// for zero-branch Wave32 unpack:
//   out4[0] = half2(d, dmin)
//   out4[1] = low 4 bits of sc[0..7] (8 nibbles)
//   out4[2] = low 4 bits of mn[0..7] (8 nibbles)
//   out4[3] = high 2 bits of sc[0..7] (bits 0..15) | high 2 bits of mn[0..7] (bits 16..31)
static inline void pack_k4_superblock_scales(
    uint16_t dh, uint16_t dmh, const uint8_t sc[8], const uint8_t mn[8], uint32_t out4[4])
{
    uint32_t sc_lo = 0, mn_lo = 0, hi2 = 0;
    for (int j = 0; j < 8; ++j) {
        sc_lo |= (uint32_t)(sc[j] & 0x0Fu) << (4 * j);
        mn_lo |= (uint32_t)(mn[j] & 0x0Fu) << (4 * j);
        hi2   |= (uint32_t)((sc[j] >> 4) & 0x03u) << (2 * j);
        hi2   |= (uint32_t)((mn[j] >> 4) & 0x03u) << (16 + 2 * j);
    }
    out4[0] = (uint32_t)dh | ((uint32_t)dmh << 16);
    out4[1] = sc_lo;
    out4[2] = mn_lo;
    out4[3] = hi2;
}

// Quantize a 256-element super-block (8 groups of 32) into compact affine 4-bit (4.50 bpw):
//   w ≈ (d * sc_q[j]) * q - (dmin * mn_q[j]),  q in 0..15, sc_q/mn_q in 0..63
static inline void quantize_sq4a_superblock256(const float x[256], uint8_t out_qs[128], uint32_t out_sb[4]) {
    float sc_f[8], mn_f[8];
    float max_sc = 0.0f, max_mn = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const float* xj = x + j * 32;
        float vmin = xj[0], vmax = xj[0];
        for (int i = 1; i < 32; ++i) {
            if (xj[i] < vmin) vmin = xj[i];
            if (xj[i] > vmax) vmax = xj[i];
        }
        if (vmin > 0.0f) vmin = 0.0f;
        if (vmax < 0.0f) vmax = 0.0f;
        sc_f[j] = (vmax - vmin) / 15.0f;
        mn_f[j] = -vmin;
        if (sc_f[j] > max_sc) max_sc = sc_f[j];
        if (mn_f[j] > max_mn) max_mn = mn_f[j];
    }
    uint16_t dh  = fp32_to_fp16(max_sc / 63.0f);
    uint16_t dmh = fp32_to_fp16(max_mn / 63.0f);
    float d    = fp16_to_fp32(dh);
    float dmin = fp16_to_fp32(dmh);
    float inv_d    = (d    > 1e-12f) ? (1.0f / d)    : 0.0f;
    float inv_dmin = (dmin > 1e-12f) ? (1.0f / dmin) : 0.0f;

    uint8_t sc_q[8], mn_q[8];
    for (int j = 0; j < 8; ++j) {
        int sq = (int)std::lrintf(sc_f[j] * inv_d);
        int mq = (int)std::lrintf(mn_f[j] * inv_dmin);
        if (sq < 0) sq = 0;
        if (sq > 63) sq = 63;
        if (mq < 0) mq = 0;
        if (mq > 63) mq = 63;
        sc_q[j] = (uint8_t)sq;
        mn_q[j] = (uint8_t)mq;

        float eff_sc = d * (float)sq;
        float eff_mn = dmin * (float)mq;
        float inv_sc = (eff_sc > 1e-12f) ? (1.0f / eff_sc) : 0.0f;
        const float* xj = x + j * 32;
        uint8_t q[32];
        for (int i = 0; i < 32; ++i) {
            int v = (int)std::lrintf((xj[i] + eff_mn) * inv_sc);
            if (v < 0) v = 0;
            if (v > 15) v = 15;
            q[i] = (uint8_t)v;
        }
        pack_nibbles_32(q, out_qs + j * 16);
    }
    pack_k4_superblock_scales(dh, dmh, sc_q, mn_q, out_sb);
}

// Exact 5-stage normalized Walsh-Hadamard transform (FWHT_32)
static inline void fwht32_cpu(float v[32]) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt32 = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) v[i] *= inv_sqrt32;
}

// HIGGS FWHT_32 + 16-level Lloyd-Max Gaussian optimal sign-magnitude quantization (4.50 bpw!)
//   Sign-magnitude 4-bit code: bit 3 = sign (1 if negative), bits 0..2 = mag idx in kHiggs4Mag.
static constexpr int8_t kHiggs4Mag[8]  = { 6, 18, 31, 44, 58, 75, 96, 127 };
static constexpr float  kHiggs4Mid[7]  = { 12.0f, 24.5f, 37.5f, 51.0f, 66.5f, 85.5f, 111.5f };

static inline void quantize_sq4h_block32(const float x_in[32], uint8_t out_qs[16], uint16_t& out_d_h) {
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = x_in[i];
    fwht32_cpu(v);

    // Initial scale from RMS (Gaussian std * 2.55 / 127 -> better init than amax/127)
    float sum_sq = 0.0f, amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        sum_sq += v[i] * v[i];
        float av = std::fabs(v[i]);
        if (av > amax) amax = av;
    }
    if (amax <= 1e-12f) {
        std::memset(out_qs, 0, 16);
        out_d_h = 0;
        return;
    }
    float rms = std::sqrt(sum_sq * (1.0f / 32.0f));
    float d   = rms * (2.55f / 127.0f);
    if (d < amax * (1.0f / 160.0f)) d = amax * (1.0f / 140.0f);

    uint8_t q[32];
    // 3 iterations of closed-form least-squares optimal Lloyd-Max scale refinement!
    for (int iter = 0; iter < 3; ++iter) {
        float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float av = std::fabs(v[i]) * inv_d;
            int m = 0;
            while (m < 7 && av > kHiggs4Mid[m]) m++;
            float c = (float)kHiggs4Mag[m];
            num += std::fabs(v[i]) * c;
            den += c * c;
            q[i] = (uint8_t)(((v[i] < 0.0f) ? 8 : 0) | m);
        }
        if (den > 1e-12f) d = num / den;
    }
    out_d_h = fp32_to_fp16(d);
    float d_q = fp16_to_fp32(out_d_h);
    float inv_dq = (d_q > 1e-12f) ? (1.0f / d_q) : 0.0f;
    for (int i = 0; i < 32; ++i) {
        float av = std::fabs(v[i]) * inv_dq;
        int m = 0;
        while (m < 7 && av > kHiggs4Mid[m]) m++;
        q[i] = (uint8_t)(((v[i] < 0.0f) ? 8 : 0) | m);
    }
    pack_nibbles_32(q, out_qs);
}

// For small batches use a 10-bit dictionary of exact FP16 scale bit patterns.
// Keep ordinary scales for WMMA and wider verification, whose throughput is
// limited by the extra lookup. Reuse the already uploaded payload's staging area.
static void pack_decode_scales(WeightMatrix& w, WeightPool& pool, const uint16_t* scales,
                               uint8_t* staging) {
    constexpr int capacity = 1024;
    const size_t n = (size_t)w.N * (w.K / 32);
    std::vector<uint16_t> index(65536, UINT16_MAX);
    uint8_t* high = staging + n;
    uint8_t* dictionary = high + n / 4;
    int count = 0;
    for (size_t i = 0; i < n; i += 4) {
        uint8_t upper = 0;
        for (int j = 0; j < 4; ++j) {
            uint16_t bits = scales[i + j];
            uint16_t& code = index[bits];
            if (code == UINT16_MAX) {
                if (count == capacity) return;
                code = count++;
                std::memcpy(dictionary + 2 * code, &bits, sizeof(bits));
            }
            staging[i + j] = static_cast<uint8_t>(code);
            upper |= (code >> 8) << (2 * j);
        }
        high[i / 4] = upper;
    }
    const size_t size = n + n / 4 + 2 * count;
    w.qh = upload_raw_to_gpu(staging, size, pool);
    w.d_super = static_cast<uint8_t*>(w.qh) + n + n / 4;
    w.total_bytes += size;
}

// ============================================================================
// Main Parallel Repacker: GGUF -> gfx1151 Native WeightMatrix
// ============================================================================
WeightMatrix repack_tensor_to_gpu(
    const GgufTensorInfo& src,
    WeightPool& pool,
    bool force_sq4a,
    bool force_f16,
    bool force_f32,
    bool force_higgs_w4)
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
    } else if (force_higgs_w4 && src.type == GgmlType::Q8_0 && (wm.K % 32 == 0)) {
        dst_fmt = WeightFormat::SQ4H_G32;
    } else if (force_sq4a && (wm.K % 256 == 0)) {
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

    auto align64 = [](size_t v) -> size_t { return (v + 63ULL) & ~63ULL; };

    // 1. F32 target
    if (dst_fmt == WeightFormat::F32) {
        size_t bytes = (size_t)total_rows * wm.K * 4;
        float* h_tmp = static_cast<float*>(acquire_repack_staging(bytes));
        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            dequant_gguf_row(src.type, src.data + r * src_row_bytes, h_tmp + r * wm.K, wm.K);
        }
        wm.qs = pool.alloc(bytes);
        gpu_memcpy_h2d(wm.qs, h_tmp, bytes);
        wm.stride_qs = (size_t)wm.N * wm.K * 4;
        wm.total_bytes = bytes;
        return wm;
    }

    // 2. F16 target
    if (dst_fmt == WeightFormat::F16) {
        size_t bytes = (size_t)total_rows * wm.K * 2;
        uint16_t* h_tmp = static_cast<uint16_t*>(acquire_repack_staging(bytes));
        if (src.type == GgmlType::F16) {
            #pragma omp parallel for schedule(static) if(total_rows >= 64)
            for (int64_t r = 0; r < total_rows; ++r) {
                std::memcpy(h_tmp + r * wm.K, src.data + r * src_row_bytes, (size_t)wm.K * 2);
            }
        } else {
            #pragma omp parallel if(total_rows >= 64)
            {
                std::vector<float> frow(wm.K);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < total_rows; ++r) {
                    dequant_gguf_row(src.type, src.data + r * src_row_bytes, frow.data(), wm.K);
                    uint16_t* dst_r = h_tmp + r * wm.K;
                    for (int32_t k = 0; k < wm.K; ++k) dst_r[k] = fp32_to_fp16(frow[k]);
                }
            }
        }
        wm.qs = pool.alloc(bytes);
        gpu_memcpy_h2d(wm.qs, h_tmp, bytes);
        wm.stride_qs = (size_t)wm.N * wm.K * 2;
        wm.total_bytes = bytes;
        return wm;
    }

    const int32_t n_groups32 = wm.K / 32;

    // 3. SQ8_G32 (100% lossless repack of Q8_0)
    if (dst_fmt == WeightFormat::SQ8_G32) {
        size_t qs_bytes = (size_t)total_rows * wm.K;
        size_t sc_bytes = (size_t)total_rows * n_groups32 * 2;
        size_t off_sc   = align64(qs_bytes);
        uint8_t*  stg   = static_cast<uint8_t*>(acquire_repack_staging(off_sc + sc_bytes));
        int8_t*   h_qs  = reinterpret_cast<int8_t*>(stg);
        uint16_t* h_sc  = reinterpret_cast<uint16_t*>(stg + off_sc);

        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            const uint8_t* srow = src.data + r * src_row_bytes;
            int8_t*   dqs = h_qs + r * wm.K;
            uint16_t* dsc = h_sc + r * n_groups32;
            for (int32_t g = 0; g < n_groups32; ++g) {
                const uint8_t* blk = srow + g * 34;
                std::memcpy(&dsc[g], blk, 2);
                std::memcpy(dqs + g * 32, blk + 2, 32);
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sc_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs, qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sc, sc_bytes);
        wm.stride_qs     = (size_t)wm.N * wm.K;
        wm.stride_scales = (size_t)wm.N * n_groups32 * 2;
        wm.total_bytes   = qs_bytes + sc_bytes;
        if (wm.E == 1 && wm.N == 12288 && wm.K == 2048) {
            pack_decode_scales(wm, pool, h_sc, stg);
        }
        return wm;
    }

    // 4. SQ4A_G32 (100% lossless compact super-block repack of Q4_K, OR turbo/draft re-quant)
    if (dst_fmt == WeightFormat::SQ4A_G32) {
        const int32_t nb256 = wm.K / 256;
        size_t qs_bytes = (size_t)total_rows * (wm.K / 2);
        size_t sb_bytes = (size_t)total_rows * nb256 * 16; // 16B compact super-block scales (4.50 bpw!)
        size_t off_sb   = align64(qs_bytes);
        uint8_t*  stg   = static_cast<uint8_t*>(acquire_repack_staging(off_sb + sb_bytes));
        uint8_t*  h_qs  = stg;
        uint32_t* h_sb  = reinterpret_cast<uint32_t*>(stg + off_sb);

        if (src.type == GgmlType::Q4_K && !force_sq4a) {
            #pragma omp parallel for schedule(static) if(total_rows >= 64)
            for (int64_t r = 0; r < total_rows; ++r) {
                const uint8_t* srow = src.data + r * src_row_bytes;
                uint8_t*  dqs = h_qs + r * (wm.K / 2);
                uint32_t* dsb = h_sb + r * (nb256 * 4);
                for (int32_t b = 0; b < nb256; ++b) {
                    const uint8_t* blk = srow + b * 144;
                    uint16_t dh, dmh;
                    std::memcpy(&dh, blk, 2);
                    std::memcpy(&dmh, blk + 2, 2);
                    const uint8_t* sc_bytes = blk + 4;
                    const uint8_t* qs = blk + 16;
                    uint8_t sc8[8], mn8[8];
                    for (int c = 0; c < 4; ++c) {
                        get_scale_min_k4(2 * c,     sc_bytes, sc8[2 * c],     mn8[2 * c]);
                        get_scale_min_k4(2 * c + 1, sc_bytes, sc8[2 * c + 1], mn8[2 * c + 1]);
                        uint8_t q0[32], q1[32];
                        const uint8_t* q = qs + c * 32;
                        for (int l = 0; l < 32; ++l) {
                            q0[l] = q[l] & 0x0Fu;
                            q1[l] = q[l] >> 4;
                        }
                        int g0 = b * 8 + 2 * c;
                        pack_nibbles_32(q0, dqs + g0 * 16);
                        pack_nibbles_32(q1, dqs + (g0 + 1) * 16);
                    }
                    pack_k4_superblock_scales(dh, dmh, sc8, mn8, dsb + b * 4);
                }
            }
        } else {
            // Re-quantize from any source format to compact 4.50 bpw affine 4-bit (SQ4A_G32)
            #pragma omp parallel
            {
                std::vector<float> frow(wm.K);
                #pragma omp for schedule(static)
                for (int64_t r = 0; r < total_rows; ++r) {
                    dequant_gguf_row(src.type, src.data + r * src_row_bytes, frow.data(), wm.K);
                    uint8_t*  dqs = h_qs + r * (wm.K / 2);
                    uint32_t* dsb = h_sb + r * (nb256 * 4);
                    for (int32_t b = 0; b < nb256; ++b) {
                        quantize_sq4a_superblock256(frow.data() + b * 256, dqs + b * 128, dsb + b * 4);
                    }
                }
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sb_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs, qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sb, sb_bytes);
        wm.stride_qs     = (size_t)wm.N * (wm.K / 2);
        wm.stride_scales = (size_t)wm.N * nb256 * 16;
        wm.total_bytes   = qs_bytes + sb_bytes;
        return wm;
    }

    // 5. SQ5A_G32 (100% lossless compact super-block repack of Q5_K -> 5.50 bpw!)
    if (dst_fmt == WeightFormat::SQ5A_G32) {
        const int32_t nb256 = wm.K / 256;
        size_t ql_bytes = (size_t)total_rows * (wm.K / 2);
        size_t qh_bytes = (size_t)total_rows * n_groups32 * 4;
        size_t sb_bytes = (size_t)total_rows * nb256 * 16;
        size_t off_qh   = align64(ql_bytes);
        size_t off_sb   = align64(off_qh + qh_bytes);
        uint8_t*  stg   = static_cast<uint8_t*>(acquire_repack_staging(off_sb + sb_bytes));
        uint8_t*  h_ql  = stg;
        uint32_t* h_qh  = reinterpret_cast<uint32_t*>(stg + off_qh);
        uint32_t* h_sb  = reinterpret_cast<uint32_t*>(stg + off_sb);

        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            const uint8_t* srow = src.data + r * src_row_bytes;
            uint8_t*  dql = h_ql + r * (wm.K / 2);
            uint32_t* dqh = h_qh + r * n_groups32;
            uint32_t* dsb = h_sb + r * (nb256 * 4);
            for (int32_t b = 0; b < nb256; ++b) {
                const uint8_t* blk = srow + b * 176;
                uint16_t dh, dmh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const uint8_t* sc_bytes = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                uint8_t sc8[8], mn8[8];
                for (int c = 0; c < 4; ++c) {
                    get_scale_min_k4(2 * c,     sc_bytes, sc8[2 * c],     mn8[2 * c]);
                    get_scale_min_k4(2 * c + 1, sc_bytes, sc8[2 * c + 1], mn8[2 * c + 1]);
                    uint8_t u1 = (uint8_t)(1u << (2 * c));
                    uint8_t u2 = (uint8_t)(1u << (2 * c + 1));
                    uint8_t q0[32], q1[32];
                    const uint8_t* q = qs + c * 32;
                    for (int l = 0; l < 32; ++l) {
                        q0[l] = (uint8_t)((q[l] & 0x0Fu) | ((qh[l] & u1) ? 16u : 0u));
                        q1[l] = (uint8_t)((q[l] >> 4)    | ((qh[l] & u2) ? 16u : 0u));
                    }
                    int g0 = b * 8 + 2 * c;
                    pack_nibbles_32(q0, dql + g0 * 16);
                    pack_nibbles_32(q1, dql + (g0 + 1) * 16);
                    dqh[g0]     = pack_hbits_32(q0);
                    dqh[g0 + 1] = pack_hbits_32(q1);
                }
                pack_k4_superblock_scales(dh, dmh, sc8, mn8, dsb + b * 4);
            }
        }
        wm.qs     = pool.alloc(ql_bytes);
        wm.qh     = pool.alloc(qh_bytes);
        wm.scales = pool.alloc(sb_bytes);
        gpu_memcpy_h2d(wm.qs,     h_ql, ql_bytes);
        gpu_memcpy_h2d(wm.qh,     h_qh, qh_bytes);
        gpu_memcpy_h2d(wm.scales, h_sb, sb_bytes);
        wm.stride_qs     = (size_t)wm.N * (wm.K / 2);
        wm.stride_qh     = (size_t)wm.N * n_groups32 * 4;
        wm.stride_scales = (size_t)wm.N * nb256 * 16;
        wm.total_bytes   = ql_bytes + qh_bytes + sb_bytes;
        return wm;
    }

    // 6. SQ6_G16 (100% lossless compact super-block repack of Q6_K -> 6.5625 bpw!)
    if (dst_fmt == WeightFormat::SQ6_G16) {
        const int32_t n_groups16 = wm.K / 16;
        const int32_t nb256      = wm.K / 256;
        size_t ql_bytes = (size_t)total_rows * (wm.K / 2);
        size_t qh_bytes = (size_t)total_rows * n_groups16 * 4; // 1 uint32 per 16 elems
        size_t sc_bytes = (size_t)total_rows * n_groups16;     // 1 int8 scale per 16 elems!
        size_t ds_bytes = (size_t)total_rows * nb256 * 2;      // 1 fp16 super-scale per 256 elems!
        size_t off_qh   = align64(ql_bytes);
        size_t off_sc   = align64(off_qh + qh_bytes);
        size_t off_ds   = align64(off_sc + sc_bytes);
        uint8_t*  stg   = static_cast<uint8_t*>(acquire_repack_staging(off_ds + ds_bytes));
        uint8_t*  h_ql  = stg;
        uint32_t* h_qh  = reinterpret_cast<uint32_t*>(stg + off_qh);
        int8_t*   h_sc  = reinterpret_cast<int8_t*>(stg + off_sc);
        uint16_t* h_ds  = reinterpret_cast<uint16_t*>(stg + off_ds);

        #pragma omp parallel for schedule(static) if(total_rows >= 64)
        for (int64_t r = 0; r < total_rows; ++r) {
            const uint8_t* srow = src.data + r * src_row_bytes;
            uint8_t*  dql = h_ql + r * (wm.K / 2);
            uint32_t* dqh = h_qh + r * n_groups16;
            int8_t*   dsc = h_sc + r * n_groups16;
            uint16_t* dds = h_ds + r * nb256;
            for (int32_t b = 0; b < nb256; ++b) {
                const uint8_t* blk = srow + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                std::memcpy(&dds[b], blk + 208, 2);
                std::memcpy(dsc + b * 16, sc, 16);

                uint8_t u256[256];
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* qlp = ql + h * 64;
                    const uint8_t* qhp = qh + h * 32;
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
                }
            }
        }
        wm.qs      = pool.alloc(ql_bytes);
        wm.qh      = pool.alloc(qh_bytes);
        wm.scales  = pool.alloc(sc_bytes);
        wm.d_super = pool.alloc(ds_bytes);
        gpu_memcpy_h2d(wm.qs,      h_ql, ql_bytes);
        gpu_memcpy_h2d(wm.qh,      h_qh, qh_bytes);
        gpu_memcpy_h2d(wm.scales,  h_sc, sc_bytes);
        gpu_memcpy_h2d(wm.d_super, h_ds, ds_bytes);
        wm.stride_qs      = (size_t)wm.N * (wm.K / 2);
        wm.stride_qh      = (size_t)wm.N * n_groups16 * 4;
        wm.stride_scales  = (size_t)wm.N * n_groups16;
        wm.stride_d_super = (size_t)wm.N * nb256 * 2;
        wm.total_bytes    = ql_bytes + qh_bytes + sc_bytes + ds_bytes;
        return wm;
    }

    // 7. SQ4H_G32 (HIGGS FWHT_32 Hadamard + Lloyd-Max 16-level 4-bit -> 4.50 bpw!)
    if (dst_fmt == WeightFormat::SQ4H_G32) {
        size_t qs_bytes = (size_t)total_rows * (wm.K / 2);
        size_t sc_bytes = (size_t)total_rows * n_groups32 * 2;
        size_t off_sc   = align64(qs_bytes);
        uint8_t*  stg   = static_cast<uint8_t*>(acquire_repack_staging(off_sc + sc_bytes));
        uint8_t*  h_qs  = stg;
        uint16_t* h_sc  = reinterpret_cast<uint16_t*>(stg + off_sc);

        #pragma omp parallel
        {
            std::vector<float> frow(wm.K);
            #pragma omp for schedule(static)
            for (int64_t r = 0; r < total_rows; ++r) {
                dequant_gguf_row(src.type, src.data + r * src_row_bytes, frow.data(), wm.K);
                uint8_t*  dqs = h_qs + r * (wm.K / 2);
                uint16_t* dsc = h_sc + r * n_groups32;
                for (int32_t g = 0; g < n_groups32; ++g) {
                    quantize_sq4h_block32(frow.data() + g * 32, dqs + g * 16, dsc[g]);
                }
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sc_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs, qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sc, sc_bytes);
        wm.stride_qs     = (size_t)wm.N * (wm.K / 2);
        wm.stride_scales = (size_t)wm.N * n_groups32 * 2;
        wm.total_bytes   = qs_bytes + sc_bytes;
        return wm;
    }

    std::abort();
}

float* upload_f32_vector(const GgufTensorInfo& src, WeightPool& pool) {
    uint64_t ne = 1;
    for (uint32_t d = 0; d < src.n_dims; ++d) ne *= src.dims[d];
    size_t bytes = (size_t)ne * sizeof(float);
    float* h_tmp = static_cast<float*>(acquire_repack_staging(bytes));
    uint64_t rows = ne / src.dims[0];
    size_t rbytes = ggml_type_row_bytes(src.type, src.dims[0]);
    for (uint64_t r = 0; r < rows; ++r) {
        dequant_gguf_row(src.type, src.data + r * rbytes, h_tmp + r * src.dims[0], (int32_t)src.dims[0]);
    }
    float* d_ptr = static_cast<float*>(pool.alloc(bytes));
    gpu_memcpy_h2d(d_ptr, h_tmp, bytes);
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
        const int32_t nb256 = K / 256;
        size_t qs_bytes = (size_t)N * (K / 2);
        size_t sb_bytes = (size_t)N * nb256 * 16;
        std::vector<uint8_t>  h_qs(qs_bytes);
        std::vector<uint32_t> h_sb((size_t)N * nb256 * 4);

        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int32_t r = 0; r < N; ++r) {
            const uint16_t* sr = src_bf16 + (size_t)r * K;
            uint8_t*  dqs = h_qs.data() + (size_t)r * (K / 2);
            uint32_t* dsb = h_sb.data() + (size_t)r * (nb256 * 4);
            for (int32_t b = 0; b < nb256; ++b) {
                float tmp[256];
                for (int i = 0; i < 256; ++i) tmp[i] = bf16_to_fp32(sr[b * 256 + i]);
                quantize_sq4a_superblock256(tmp, dqs + b * 128, dsb + b * 4);
            }
        }
        wm.qs     = pool.alloc(qs_bytes);
        wm.scales = pool.alloc(sb_bytes);
        gpu_memcpy_h2d(wm.qs,     h_qs.data(), qs_bytes);
        gpu_memcpy_h2d(wm.scales, h_sb.data(), sb_bytes);
        wm.stride_qs     = qs_bytes;
        wm.stride_scales = sb_bytes;
        wm.total_bytes   = qs_bytes + sb_bytes;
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
