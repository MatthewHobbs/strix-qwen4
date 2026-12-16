cmake_minimum_required(VERSION 3.22)
project(strix_qwen4 LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# Target AMD Radeon 8060S (Strix Halo, RDNA 3.5) directly
set(CMAKE_HIP_ARCHITECTURES "gfx1151" CACHE STRING "HIP target architecture")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O3 -ffast-math -munsafe-fp-atomics -Wno-unused-result")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -mtune=native -fopenmp -Wall -Wextra -Wno-unused-parameter")

find_package(OpenMP REQUIRED)
find_package(hip REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/src /opt/rocm/include)
add_compile_definitions(__HIP_PLATFORM_AMD__)

add_library(strix_core STATIC
    src/core/memory.hip
    src/core/gguf_loader.cpp
    src/core/safetensors_loader.cpp
    src/core/repacker.cpp
    src/core/tokenizer.cpp
    src/kernels/quant_act.hip
    src/kernels/gemv_dot4.hip
    src/kernels/gemm_wmma.hip
    src/kernels/hyper_conn.hip
    src/kernels/gated_deltanet.hip
    src/kernels/qsa_attention.hip
    src/kernels/moe_fused.hip
    src/kernels/ple_engram.hip
    src/kernels/dflash2.hip
    src/model/prefix_cache.hip
    src/model/qwen4_engine.hip
)
set_target_properties(strix_core PROPERTIES HIP_ARCHITECTURES "gfx1151")
target_link_libraries(strix_core PUBLIC OpenMP::OpenMP_CXX hip::host)

# Main CLI inference, benchmark & OpenAI-compatible HTTP/SSE server binary
add_executable(strix-qwen4
    src/main.cpp
    src/server/http_server.cpp
)
target_link_libraries(strix-qwen4 PRIVATE strix_core)

# Micro-benchmarks & kernel verification suite
add_executable(test_kernels bench/test_kernels.hip)
set_target_properties(test_kernels PROPERTIES HIP_ARCHITECTURES "gfx1151")
target_link_libraries(test_kernels PRIVATE strix_core)

# Per-component GPU breakdown profiler
add_executable(profile_breakdown bench/profile_breakdown.cpp)
target_link_libraries(profile_breakdown PRIVATE strix_core)

# Model-backed regression checks (requires the local GGUF weights).
add_executable(test_inference bench/test_inference.cpp)
target_link_libraries(test_inference PRIVATE strix_core)

add_executable(bench_indexer bench/bench_indexer.cpp)
target_link_libraries(bench_indexer PRIVATE strix_core)
