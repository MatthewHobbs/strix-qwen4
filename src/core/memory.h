#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>

#define HIP_CHECK(call) do { \
    hipError_t _hip_err = (call); \
    if (_hip_err != hipSuccess) { \
        fprintf(stderr, "[strix-qwen4] HIP error %s (%d) at %s:%d\n", \
                hipGetErrorString(_hip_err), (int)_hip_err, __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

namespace strix {

// ============================================================================
// Strix Halo Unified Memory Arena Allocator
// ============================================================================
// On gfx1151 (AMD Ryzen AI Max+ 395, Linux 7.3+ / ROCm 7.17+):
//  1. GPU-private pool (`hipMalloc`): transparently backed by the 112 GiB GTT
//     unified LPDDR5X pool, avoids Zen 5 L3 dirty-line snooping, and hits the
//     32 MB on-die MALL cache at ~955 GB/s. Used for all repacked weights,
//     activations, KV caches, and Gated DeltaNet states.
//  2. Host-pinned zero-copy pool (`hipHostMallocMapped`): shared coherently
//     between Zen 5 CPU and Radeon 8060S with zero PCIe copy. Used ONLY for
//     tiny CPU<->GPU handoffs (Engram gathered rows, token IDs, argmax output).
// ============================================================================
class GpuArena {
public:
    GpuArena() = default;
    ~GpuArena();

    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    // Allocate a contiguous GPU-private slab (256-byte aligned sub-allocations)
    void init(size_t capacity_bytes, const char* tag = "gpu_arena");
    void* alloc(size_t bytes, size_t alignment = 256);
    void reset(); // O(1) reset for scratch buffers
    void release();

    size_t used()     const { return offset_; }
    size_t capacity() const { return capacity_; }
    void*  base()     const { return base_; }
    void   set_offset(size_t off) { offset_ = off; }

private:
    void*       base_     = nullptr;
    size_t      capacity_ = 0;
    size_t      offset_   = 0;
    std::string tag_;
};

// Dynamic chunked GPU weight allocator (allocates in large slabs, e.g. 512 MB,
// so we never fragment or overestimate total weight footprint).
class WeightPool {
public:
    WeightPool() = default;
    ~WeightPool();

    WeightPool(const WeightPool&) = delete;
    WeightPool& operator=(const WeightPool&) = delete;

    void* alloc(size_t bytes, size_t alignment = 256);
    void  release();

    size_t total_allocated() const { return total_used_; }
    size_t total_reserved()  const { return total_reserved_; }

private:
    struct Slab {
        void*  ptr      = nullptr;
        size_t capacity = 0;
        size_t offset   = 0;
    };
    std::vector<Slab> slabs_;
    size_t total_used_     = 0;
    size_t total_reserved_ = 0;
};

// Zero-copy pinned host+device staging buffer (for Engram gather & token I/O)
struct ZeroCopyBuffer {
    void*  host_ptr = nullptr;
    void*  dev_ptr  = nullptr;
    size_t bytes    = 0;

    void alloc(size_t n_bytes);
    void free_buf();
    ~ZeroCopyBuffer() { free_buf(); }
};

void gpu_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes);
void gpu_memset_zero(void* dst_dev, size_t bytes);

// Reusable pinned host staging buffer for zero-churn weight repacking (freed right after load!)
void* acquire_repack_staging(size_t min_bytes);
void  release_repack_staging();

} // namespace strix
