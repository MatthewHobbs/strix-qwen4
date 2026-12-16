// GPU-only sparse selection benchmark. No model weights required.
#include "core/memory.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <random>
#include <vector>

using namespace strix;

template <typename T>
static T* upload_random(GpuArena& arena, std::mt19937& rng, size_t count) {
    std::vector<T> data(count);
    for (auto& v : data) {
        v = T(static_cast<float>(static_cast<int>(rng() % 2000) - 1000) / 1000);
    }
    const size_t bytes = count * sizeof(T);
    auto* device = static_cast<T*>(arena.alloc(bytes));
    HIP_CHECK(hipMemcpy(device, data.data(), bytes, hipMemcpyHostToDevice));
    return device;
}

int main() {
    constexpr int heads = 4, dim = 128, keep = 512, compression = 4;
    constexpr int max_rows = 128, max_blocks = 262144 / compression;
    hipStream_t stream;
    hipEvent_t begin, end;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipEventCreate(&begin));
    HIP_CHECK(hipEventCreate(&end));
    GpuArena arena;
    arena.init(64ULL << 20, "indexer");
    std::mt19937 rng(42);
    auto* q = upload_random<float>(arena, rng, max_rows * heads * dim);
    auto* k = upload_random<__half>(arena, rng, max_blocks * dim);
    auto* scores = static_cast<float*>(arena.alloc(max_rows * max_blocks * sizeof(float)));
    auto* ids = static_cast<int32_t*>(arena.alloc(max_rows * keep * sizeof(int32_t)));
    auto* counts = static_cast<int32_t*>(arena.alloc(max_rows * sizeof(int32_t)));
    std::vector<int32_t> host_ids(max_rows * keep);

    std::puts("start_pos,rows,median_us,selected_id_hash");
    for (int pos : {4096, 8192, 32768, 131072}) {
        for (int rows : {1, 7, max_rows}) {
            const int iterations = rows == max_rows ? 15 : 150;
            std::array<float, 5> times{};
            for (int round = -1; round < static_cast<int>(times.size()); ++round) {
                HIP_CHECK(hipEventRecord(begin, stream));
                for (int i = 0; i < iterations; ++i) {
                    launch_qsa_indexer_select(q, k, scores, ids, counts, pos, rows,
                                              heads, dim, compression, keep, stream);
                }
                HIP_CHECK(hipEventRecord(end, stream));
                HIP_CHECK(hipEventSynchronize(end));
                float ms;
                HIP_CHECK(hipEventElapsedTime(&ms, begin, end));
                if (round >= 0) times[round] = ms * 1000 / iterations;
            }
            HIP_CHECK(hipMemcpy(host_ids.data(), ids, rows * keep * sizeof(int32_t), hipMemcpyDeviceToHost));
            uint64_t hash = 0;
            for (int i = 0; i < rows * keep; ++i) hash = hash * 1000003 + host_ids[i];
            std::sort(times.begin(), times.end());
            std::printf("%d,%d,%.2f,%016" PRIx64 "\n", pos, rows, times[times.size() / 2], hash);
        }
    }
    HIP_CHECK(hipEventDestroy(end));
    HIP_CHECK(hipEventDestroy(begin));
    HIP_CHECK(hipStreamDestroy(stream));
}
