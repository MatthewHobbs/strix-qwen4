#include "core/memory.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strix {

static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

GpuArena::~GpuArena() {
    release();
}

void GpuArena::init(size_t capacity_bytes, const char* tag) {
    release();
    tag_ = tag ? tag : "gpu_arena";
    capacity_ = align_up(capacity_bytes, 4096);
    HIP_CHECK(hipMalloc(&base_, capacity_));
    // GPU-side zero-init ensures pages are GPU-owned & MALL-hot (no CPU L3 dirty snooping!)
    HIP_CHECK(hipMemset(base_, 0, capacity_));
    HIP_CHECK(hipDeviceSynchronize());
    offset_ = 0;
}

void* GpuArena::alloc(size_t bytes, size_t alignment) {
    size_t aligned = align_up(offset_, alignment);
    if (aligned + bytes > capacity_) {
        fprintf(stderr, "[strix-qwen4] GpuArena '%s' OOM: need %zu + %zu > %zu\n",
                tag_.c_str(), aligned, bytes, capacity_);
        std::abort();
    }
    void* ptr = static_cast<uint8_t*>(base_) + aligned;
    offset_ = aligned + bytes;
    return ptr;
}

void GpuArena::reset() {
    offset_ = 0;
}

void GpuArena::release() {
    if (base_) {
        (void)hipFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
}

WeightPool::~WeightPool() {
    release();
}

void* WeightPool::alloc(size_t bytes, size_t alignment) {
    if (bytes == 0) return nullptr;
    // Try fitting into the last slab first
    if (!slabs_.empty()) {
        auto& s = slabs_.back();
        size_t off = align_up(s.offset, alignment);
        if (off + bytes <= s.capacity) {
            void* p = static_cast<uint8_t*>(s.ptr) + off;
            s.offset = off + bytes;
            total_used_ += bytes;
            return p;
        }
    }
    // Allocate a new large slab (512 MB default, or exact size if larger)
    constexpr size_t DEFAULT_SLAB = 512ULL << 20;
    size_t slab_cap = std::max(DEFAULT_SLAB, align_up(bytes + alignment, 1ULL << 20));
    Slab s;
    HIP_CHECK(hipMalloc(&s.ptr, slab_cap));
    s.capacity = slab_cap;
    s.offset = align_up(bytes, alignment);
    total_reserved_ += slab_cap;
    total_used_ += bytes;
    slabs_.push_back(s);
    return s.ptr;
}

void WeightPool::release() {
    for (auto& s : slabs_) {
        if (s.ptr) (void)hipFree(s.ptr);
    }
    slabs_.clear();
    total_used_ = 0;
    total_reserved_ = 0;
}

void ZeroCopyBuffer::alloc(size_t n_bytes) {
    free_buf();
    bytes = align_up(n_bytes, 4096);
    HIP_CHECK(hipHostMalloc(&host_ptr, bytes, hipHostMallocMapped));
    HIP_CHECK(hipHostGetDevicePointer(&dev_ptr, host_ptr, 0));
    std::memset(host_ptr, 0, bytes);
}

void ZeroCopyBuffer::free_buf() {
    if (host_ptr) {
        (void)hipHostFree(host_ptr);
        host_ptr = nullptr;
        dev_ptr = nullptr;
    }
    bytes = 0;
}

void gpu_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return;
    HIP_CHECK(hipMemcpy(dst_dev, src_host, bytes, hipMemcpyHostToDevice));
    // Pinned host->device hipMemcpy may return asynchronously on ROCm; sync before staging buffer reuse!
    HIP_CHECK(hipDeviceSynchronize());
}

void gpu_memset_zero(void* dst_dev, size_t bytes) {
    if (bytes == 0) return;
    HIP_CHECK(hipMemset(dst_dev, 0, bytes));
}

namespace {
void*  g_repack_staging_ptr = nullptr;
size_t g_repack_staging_cap = 0;
} // namespace

void* acquire_repack_staging(size_t min_bytes) {
    size_t need = align_up(min_bytes, 4096);
    if (need > g_repack_staging_cap) {
        if (g_repack_staging_ptr) {
            (void)hipHostFree(g_repack_staging_ptr);
            g_repack_staging_ptr = nullptr;
            g_repack_staging_cap = 0;
        }
        // Allocate pinned host memory directly (zero single-threaded memset, zero ROCm pageable bounce copy!)
        size_t alloc_sz = std::max(need, (size_t)(256ULL << 20));
        HIP_CHECK(hipHostMalloc(&g_repack_staging_ptr, alloc_sz, hipHostMallocDefault));
        g_repack_staging_cap = alloc_sz;
    }
    return g_repack_staging_ptr;
}

void release_repack_staging() {
    if (g_repack_staging_ptr) {
        (void)hipHostFree(g_repack_staging_ptr);
        g_repack_staging_ptr = nullptr;
        g_repack_staging_cap = 0;
    }
}

} // namespace strix
