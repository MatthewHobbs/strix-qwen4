#pragma once

#include "core/types.h"
#include "core/gguf_loader.h"
#include "core/memory.h"

namespace strix {

// IEEE-754 half <-> float conversions (portable host helpers)
float    fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float    bf16_to_fp32(uint16_t b);

// Dequantize one row of an IQ4_NL / Q8_0 / Q4_K / Q5_K / Q6_K / F16 / BF16 / F32 tensor into dst[K]
void dequant_gguf_row(GgmlType type, const uint8_t* row_data, float* dst, int32_t K);

// Repack a 2D [K, N] or 3D [K, N, E] GGUF weight tensor directly into GPU-native
// Wave32-coalesced SoA format (SQ8_G32, SQ4A_G32, SQ5A_G32, SQ6_G16, F16, F32).
// If force_sq4a is true, re-quantizes any higher-bit matrix to SQ4A_G32 (used for
// --draft-lm-w4 and optional --turbo-w4).
WeightMatrix repack_tensor_to_gpu(
    const GgufTensorInfo& src,
    WeightPool& pool,
    bool force_sq4a     = false,
    bool force_f16      = false,
    bool force_f32      = false,
    bool force_higgs_w4 = false);

// Upload a small 1D F32 vector (norms, ssm_a, dt_bias, conv1d weights) directly to GPU
float* upload_f32_vector(const GgufTensorInfo& src, WeightPool& pool);

// Repack a row-major [N, K] BF16 safetensors weight matrix directly into gfx1151 WeightMatrix
// (supports WeightFormat::SQ8_G32, WeightFormat::SQ4A_G32, WeightFormat::F16, WeightFormat::F32).
WeightMatrix repack_bf16_to_gpu(
    const uint16_t* src_bf16,
    int32_t N, int32_t K,
    WeightPool& pool,
    WeightFormat target_fmt = WeightFormat::SQ8_G32);

// Convert BF16 tensor (ne elements) to FP32 and upload to GPU WeightPool
float* upload_bf16_as_f32(const uint16_t* src_bf16, size_t ne, WeightPool& pool);

// Upload raw bytes (e.g. exact BF16 candidate selector codebooks) directly to GPU WeightPool
void* upload_raw_to_gpu(const void* src, size_t nbytes, WeightPool& pool);

} // namespace strix
