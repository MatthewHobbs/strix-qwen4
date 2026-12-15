#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>

#define HIP_CHECK(call) do { \
    hipError_t _hip_err = (call); \
    if (_hip_err != hipSuccess) { \
        fprintf(stderr, "HIP error %s (%d) at %s:%d\n", hipGetErrorString(_hip_err), (int)_hip_err, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// Coalesced 128-bit streaming read kernel (measures peak DRAM & MALL read BW)
__global__ void bw_read_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_vec4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint4 v = src[i];
        acc0 ^= v.x; acc1 ^= v.y; acc2 ^= v.z; acc3 ^= v.w;
    }
    uint32_t tot = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (tot == 0xdeadbeefu) sink[blockIdx.x] = tot;
}

// Coalesced read+write copy kernel (measures R+W BW like Gated DeltaNet state update)
__global__ void bw_rw_kernel(uint4* __restrict__ buf, size_t n_vec4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint4 v = buf[i];
        v.x += 1u;
        buf[i] = v;
    }
}

// WMMA FP16 peak TFLOPS probe (gfx1151 Wave32)
using half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using int8x4_vec = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using int8_out = __attribute__((__vector_size__(8 * sizeof(int32_t)))) int32_t;

__global__ void wmma_f16_peak_kernel(float* __restrict__ out, int iters) {
    half16 a = {};
    half16 b = {};
    float8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for (int i = 0; i < 16; ++i) {
        a[i] = (_Float16)(0.01f * (threadIdx.x + 1));
        b[i] = (_Float16)(0.02f * (i + 1));
    }
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c3);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = c0[0] + c1[0] + c2[0] + c3[0];
    }
}

__global__ void wmma_i8_peak_kernel(int32_t* __restrict__ out, int iters) {
    int8x4_vec a = {0x01020304, 0x05060708, 0x01020304, 0x05060708};
    int8x4_vec b = {0x01010101, 0x02020202, 0x01010101, 0x02020202};
    int8_out c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c3, false);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = c0[0] + c1[0] + c2[0] + c3[0];
    }
}

__global__ void dot4_i8_peak_kernel(int32_t* __restrict__ out, int iters) {
    int32_t a = 0x01020304 ^ threadIdx.x;
    int32_t b = 0x02010201;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_sudot4(true, a, true, b, c0, false);
        c1 = __builtin_amdgcn_sudot4(true, a, true, b, c1, false);
        c2 = __builtin_amdgcn_sudot4(true, a, true, b, c2, false);
        c3 = __builtin_amdgcn_sudot4(true, a, true, b, c3, false);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = c0 + c1 + c2 + c3;
    }
}

double bench_read_bw(void* ptr, size_t bytes, uint32_t* d_sink, int repeats) {
    size_t n_vec4 = bytes / 16;
    int grid = 40 * 16; // 16 blocks per CU
    int block = 256;
    // Warmup
    for (int i = 0; i < 3; ++i)
        hipLaunchKernelGGL(bw_read_kernel, dim3(grid), dim3(block), 0, 0, (const uint4*)ptr, d_sink, n_vec4);
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    HIP_CHECK(hipEventRecord(s));
    for (int i = 0; i < repeats; ++i)
        hipLaunchKernelGGL(bw_read_kernel, dim3(grid), dim3(block), 0, 0, (const uint4*)ptr, d_sink, n_vec4);
    HIP_CHECK(hipEventRecord(e));
    HIP_CHECK(hipEventSynchronize(e));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    return ((double)bytes * repeats) / (ms * 1e6); // GB/s
}

double bench_rw_bw(void* ptr, size_t bytes, int repeats) {
    size_t n_vec4 = bytes / 16;
    int grid = 40 * 16;
    int block = 256;
    for (int i = 0; i < 2; ++i)
        hipLaunchKernelGGL(bw_rw_kernel, dim3(grid), dim3(block), 0, 0, (uint4*)ptr, n_vec4);
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    HIP_CHECK(hipEventRecord(s));
    for (int i = 0; i < repeats; ++i)
        hipLaunchKernelGGL(bw_rw_kernel, dim3(grid), dim3(block), 0, 0, (uint4*)ptr, n_vec4);
    HIP_CHECK(hipEventRecord(e));
    HIP_CHECK(hipEventSynchronize(e));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    return ((double)bytes * 2.0 * repeats) / (ms * 1e6); // GB/s (R+W)
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s (%s) | CUs: %d | Wave: %d | LDS/block: %zu KB | Clock: %d MHz | MemClock: %d MHz | Bus: %d-bit\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize,
           prop.sharedMemPerBlock / 1024, prop.clockRate / 1000, prop.memoryClockRate / 1000, prop.memoryBusWidth);
    printf("UnifiedAddressing: %d | ManagedMemory: %d | ConcurrentManaged: %d | Integrated: %d | PageableAccess: %d\n",
           prop.unifiedAddressing, prop.managedMemory, prop.concurrentManagedAccess, prop.integrated, prop.pageableMemoryAccess);

    uint32_t* d_sink;
    HIP_CHECK(hipMalloc(&d_sink, 4096));

    // 1. Compare allocator bandwidths at 256 MB (exceeds 32 MB MALL -> pure LPDDR5X) and 16 MB (fits inside 32 MB MALL!)
    const size_t sizes[] = { 16ULL<<20, 256ULL<<20 };
    const char* snames[] = { "16MB (MALL)", "256MB (DRAM)" };
    for (int si = 0; si < 2; ++si) {
        size_t sz = sizes[si];
        int reps = (si == 0) ? 200 : 30;
        printf("\n=== Working Set: %s ===\n", snames[si]);

        // A. hipMalloc
        void* p_dev = nullptr;
        if (hipMalloc(&p_dev, sz) == hipSuccess) {
            HIP_CHECK(hipMemset(p_dev, 1, sz));
            double r = bench_read_bw(p_dev, sz, d_sink, reps);
            double rw = bench_rw_bw(p_dev, sz, reps);
            printf("  hipMalloc            : Read = %6.1f GB/s | R+W = %6.1f GB/s\n", r, rw);
            HIP_CHECK(hipFree(p_dev));
        } else {
            printf("  hipMalloc            : FAILED\n");
        }

        // B. hipMallocManaged
        void* p_man = nullptr;
        if (hipMallocManaged(&p_man, sz) == hipSuccess) {
            memset(p_man, 1, sz);
            double r = bench_read_bw(p_man, sz, d_sink, reps);
            double rw = bench_rw_bw(p_man, sz, reps);
            printf("  hipMallocManaged     : Read = %6.1f GB/s | R+W = %6.1f GB/s\n", r, rw);
            HIP_CHECK(hipFree(p_man));
        }

        // C. hipHostMalloc (default / mapped)
        void* p_host = nullptr;
        if (hipHostMalloc(&p_host, sz, hipHostMallocMapped) == hipSuccess) {
            memset(p_host, 1, sz);
            void* d_host = nullptr;
            HIP_CHECK(hipHostGetDevicePointer(&d_host, p_host, 0));
            double r = bench_read_bw(d_host, sz, d_sink, reps);
            double rw = bench_rw_bw(d_host, sz, reps);
            printf("  hipHostMalloc(Mapped): Read = %6.1f GB/s | R+W = %6.1f GB/s\n", r, rw);
            HIP_CHECK(hipHostFree(p_host));
        }

        // D. hipHostMalloc (NonCoherent -> allows MALL caching on APU!)
        void* p_host_nc = nullptr;
        if (hipHostMalloc(&p_host_nc, sz, hipHostMallocNonCoherent) == hipSuccess) {
            memset(p_host_nc, 1, sz);
            void* d_host_nc = nullptr;
            HIP_CHECK(hipHostGetDevicePointer(&d_host_nc, p_host_nc, 0));
            double r = bench_read_bw(d_host_nc, sz, d_sink, reps);
            double rw = bench_rw_bw(d_host_nc, sz, reps);
            printf("  hipHostMalloc(NonCoh): Read = %6.1f GB/s | R+W = %6.1f GB/s\n", r, rw);
            HIP_CHECK(hipHostFree(p_host_nc));
        }

        // E. hipHostRegister on aligned_alloc (zero-copy mmap/malloc)
        void* p_reg = aligned_alloc(4096, sz);
        memset(p_reg, 1, sz);
        if (hipHostRegister(p_reg, sz, hipHostRegisterMapped) == hipSuccess) {
            void* d_reg = nullptr;
            HIP_CHECK(hipHostGetDevicePointer(&d_reg, p_reg, 0));
            double r = bench_read_bw(d_reg, sz, d_sink, reps);
            double rw = bench_rw_bw(d_reg, sz, reps);
            printf("  hipHostRegister      : Read = %6.1f GB/s | R+W = %6.1f GB/s\n", r, rw);
            HIP_CHECK(hipHostUnregister(p_reg));
        }
        free(p_reg);
    }

    // 2. Test large allocation (> 1GB VRAM carve-out): 4 GB hipMalloc vs hipHostMalloc(NonCoherent)
    printf("\n=== Large Allocation Test (4 GB > 1 GB VRAM carve-out) ===\n");
    size_t big_sz = 4ULL << 30;
    void* p_big = nullptr;
    hipError_t e_big = hipMalloc(&p_big, big_sz);
    if (e_big == hipSuccess) {
        HIP_CHECK(hipMemset(p_big, 1, 256ULL<<20));
        double r = bench_read_bw(p_big, 256ULL<<20, d_sink, 20);
        printf("  hipMalloc(4GB)       : OK! Read(256MB slice) = %6.1f GB/s\n", r);
        HIP_CHECK(hipFree(p_big));
    } else {
        printf("  hipMalloc(4GB)       : FAILED (%s)\n", hipGetErrorString(e_big));
    }

    // 3. Peak Compute Probes (WMMA F16, WMMA I8, SUDOT4 I8)
    printf("\n=== Peak Compute Probes (gfx1151, 40 CUs) ===\n");
    float* d_fout; int32_t* d_iout;
    HIP_CHECK(hipMalloc(&d_fout, 64));
    HIP_CHECK(hipMalloc(&d_iout, 64));
    int grid_c = 40 * 8; // 320 blocks
    int block_c = 256;   // 8 wave32 per block -> 2560 waves
    int iters = 2000;
    long long total_waves = (long long)grid_c * (block_c / 32);

    auto measure_compute = [&](const char* name, auto launch, double ops_per_wave_iter) {
        launch(); HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t s, e; HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
        HIP_CHECK(hipEventRecord(s));
        launch();
        HIP_CHECK(hipEventRecord(e)); HIP_CHECK(hipEventSynchronize(e));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, s, e));
        HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
        double tops = (total_waves * (double)iters * ops_per_wave_iter) / (ms * 1e9);
        printf("  %-22s: %6.2f TFLOP/s or TOPS (%.2f ms)\n", name, tops, ms);
    };

    // 4 WMMA per iter, each 16*16*16*2 = 8192 ops
    measure_compute("WMMA FP16->FP32", [&](){
        hipLaunchKernelGGL(wmma_f16_peak_kernel, dim3(grid_c), dim3(block_c), 0, 0, d_fout, iters);
    }, 4.0 * 16 * 16 * 16 * 2);

    measure_compute("WMMA INT8->INT32", [&](){
        hipLaunchKernelGGL(wmma_i8_peak_kernel, dim3(grid_c), dim3(block_c), 0, 0, d_iout, iters);
    }, 4.0 * 16 * 16 * 16 * 2);

    // 4 sudot4 per iter per lane * 32 lanes * 8 ops (4 mul + 4 add)
    measure_compute("SUDOT4 INT8->INT32", [&](){
        hipLaunchKernelGGL(dot4_i8_peak_kernel, dim3(grid_c), dim3(block_c), 0, 0, d_iout, iters);
    }, 4.0 * 32 * 8);

    HIP_CHECK(hipFree(d_sink));
    HIP_CHECK(hipFree(d_fout));
    HIP_CHECK(hipFree(d_iout));
    return 0;
}
