#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

using int8x4_vec = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using int8_out   = __attribute__((__vector_size__(8 * sizeof(int32_t)))) int32_t;
using half16     = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using float8     = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// On RDNA3/3.5 (gfx11xx) Wave32 16x16x16 WMMA:
// A is 16(M) x 16(K), B is 16(N) x 16(K) (i.e. C[m,n] = sum_k A[m,k] * B[n,k])
// Lane l in 0..31:
//   row_a = l % 16, holds all 16 K elements of A[row_a, 0..15] (duplicated in lanes 0..15 and 16..31)
//   col_b = l % 16, holds all 16 K elements of B[col_b, 0..15] (duplicated in lanes 0..15 and 16..31)
//   Output D (8 elements per lane):
//     lane l holds column n = l % 16, rows m = (l / 16) + 2 * i  for i = 0..7 !
__global__ void test_wmma_i8(const int8_t* A, const int8_t* B, int32_t* D) {
    int lane = threadIdx.x; // 0..31
    int m_or_n = lane & 15;
    int half_id = lane >> 4; // 0 or 1

    int8x4_vec a_frag, b_frag;
    const int32_t* a_row = reinterpret_cast<const int32_t*>(A + m_or_n * 16);
    const int32_t* b_row = reinterpret_cast<const int32_t*>(B + m_or_n * 16);
    for (int i = 0; i < 4; ++i) {
        a_frag[i] = a_row[i];
        b_frag[i] = b_row[i];
    }
    int8_out c = {0,0,0,0,0,0,0,0};
    // signed A (true), signed B (true), clamp (false)
    int8_out d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, c, false);

    // Check which layout D[m, n] is stored in:
    for (int i = 0; i < 8; ++i) {
        int m = i * 2 + half_id;
        int n = m_or_n;
        D[m * 16 + n] = d[i];
    }
}

__global__ void test_wmma_f16(const _Float16* A, const _Float16* B, float* D) {
    int lane = threadIdx.x;
    int m_or_n = lane & 15;
    int half_id = lane >> 4;
    half16 a_frag, b_frag;
    for (int k = 0; k < 16; ++k) {
        a_frag[k] = A[m_or_n * 16 + k];
        b_frag[k] = B[m_or_n * 16 + k];
    }
    float8 c = {0,0,0,0,0,0,0,0};
    float8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c);
    for (int i = 0; i < 8; ++i) {
        int m = i * 2 + half_id;
        int n = m_or_n;
        D[m * 16 + n] = d[i];
    }
}

int main() {
    int8_t hA[256], hB[256];
    int32_t hD[256], refD[256];
    _Float16 fA[256], fB[256];
    float fD[256], refFD[256];
    for (int i = 0; i < 16; ++i) {
        for (int k = 0; k < 16; ++k) {
            hA[i*16+k] = (int8_t)((i * 7 + k * 3) % 11 - 5);
            hB[i*16+k] = (int8_t)((i * 5 + k * 2) % 9 - 4);
            fA[i*16+k] = (_Float16)hA[i*16+k];
            fB[i*16+k] = (_Float16)hB[i*16+k];
        }
    }
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) {
            int32_t s = 0;
            for (int k = 0; k < 16; ++k) s += (int32_t)hA[m*16+k] * (int32_t)hB[n*16+k];
            refD[m*16+n] = s;
            refFD[m*16+n] = (float)s;
        }
    int8_t *dA, *dB; int32_t *dD;
    _Float16 *dfA, *dfB; float *dfD;
    hipMalloc(&dA, 256); hipMalloc(&dB, 256); hipMalloc(&dD, 256*4);
    hipMalloc(&dfA, 512); hipMalloc(&dfB, 512); hipMalloc(&dfD, 256*4);
    hipMemcpy(dA, hA, 256, hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, 256, hipMemcpyHostToDevice);
    hipMemcpy(dfA, fA, 512, hipMemcpyHostToDevice);
    hipMemcpy(dfB, fB, 512, hipMemcpyHostToDevice);

    hipLaunchKernelGGL(test_wmma_i8, dim3(1), dim3(32), 0, 0, dA, dB, dD);
    hipLaunchKernelGGL(test_wmma_f16, dim3(1), dim3(32), 0, 0, dfA, dfB, dfD);
    hipDeviceSynchronize();
    hipMemcpy(hD, dD, 256*4, hipMemcpyDeviceToHost);
    hipMemcpy(fD, dfD, 256*4, hipMemcpyDeviceToHost);

    int err_i8 = 0, err_i8_T = 0, err_f16 = 0, err_f16_T = 0;
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) {
            if (hD[m*16+n] != refD[m*16+n]) err_i8++;
            if (hD[n*16+m] != refD[m*16+n]) err_i8_T++;
            if (fabsf(fD[m*16+n] - refFD[m*16+n]) > 1e-3f) err_f16++;
            if (fabsf(fD[n*16+m] - refFD[m*16+n]) > 1e-3f) err_f16_T++;
        }
    printf("WMMA I8:  direct_errs=%d, transposed_errs=%d\n", err_i8, err_i8_T);
    printf("WMMA F16: direct_errs=%d, transposed_errs=%d\n", err_f16, err_f16_T);

    // Also test 40 GB hipMalloc capacity check
    void* p40 = nullptr;
    hipError_t e40 = hipMalloc(&p40, 40ULL << 30);
    printf("hipMalloc(40GB): %s\n", hipGetErrorString(e40));
    if (e40 == hipSuccess) hipFree(p40);
    return 0;
}
