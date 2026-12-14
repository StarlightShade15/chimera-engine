cmake_minimum_required(VERSION 3.20)
project(chimera_engine VERSION 0.1.0 LANGUAGES CXX)

option(CHIMERA_BUILD_TESTS "Build the deterministic CPU test suite" ON)
option(CHIMERA_BUILD_BENCHMARKS "Build CPU microbenchmarks" ON)
option(CHIMERA_BUILD_TOOLS "Build the training CLI" ON)

add_library(chimera_core
    src/core/thread_pool.cpp
    src/tensor/tensor.cpp
    src/tensor/dtype.cpp
    src/quantization/quantize.cpp
    src/backend/cpu.cpp
    src/autograd/tape.cpp
    src/training/optimizer.cpp
    src/model/config.cpp
    src/model/linear.cpp
    src/model/sequence_layers.cpp
    src/model/kv_cache.cpp
    src/model/engram.cpp
    src/model/chimera.cpp
    src/train/schedule.cpp
    src/inference/sampler.cpp
    src/train/train_ops.cpp
    src/train/trainable_model.cpp
    src/train/trainer.cpp
    src/checkpoint/checkpoint.cpp
    src/data/synthetic.cpp
    src/data/text.cpp
    src/data/bpe.cpp
    src/data/bytegram.cpp
    src/data/mmap.cpp
    src/data/dataset.cpp
)
target_include_directories(chimera_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(chimera_core PUBLIC cxx_std_20)
set_target_properties(chimera_core PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(chimera_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(chimera_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(CHIMERA_BUILD_TESTS)
    enable_testing()
    add_executable(chimera_tests tests/test_main.cpp)
    target_link_libraries(chimera_tests PRIVATE chimera_core)
    add_test(NAME chimera_tests COMMAND chimera_tests)
endif()

if(CHIMERA_BUILD_BENCHMARKS)
    add_executable(chimera_cpu_bench benchmarks/cpu_bench.cpp)
    target_link_libraries(chimera_cpu_bench PRIVATE chimera_core)
endif()

if(CHIMERA_BUILD_TOOLS)
    add_executable(chimera_train tools/chimera_train.cpp)
    target_link_libraries(chimera_train PRIVATE chimera_core)
    add_executable(chimera_generate tools/chimera_generate.cpp)
    target_link_libraries(chimera_generate PRIVATE chimera_core)
    add_executable(chimera_bpe tools/chimera_bpe.cpp)
    target_link_libraries(chimera_bpe PRIVATE chimera_core)
    add_executable(chimera_sft_build tools/chimera_sft_build.cpp)
    target_link_libraries(chimera_sft_build PRIVATE chimera_core)
endif()

# Native CUDA backend. Off by default so CPU-only machines never need a toolkit.
option(CHIMERA_ENABLE_CUDA "Build the CUDA backend" OFF)

if(CHIMERA_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Default fat binary. CUDA 13 dropped Maxwell/Pascal/Volta (sm_50-70), so the
    # pre-13 list cannot be passed to a 13.x nvcc. Override with
    # -DCMAKE_CUDA_ARCHITECTURES=<list> or =native either way.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CUDAToolkit_VERSION VERSION_LESS "13.0")
            set(CMAKE_CUDA_ARCHITECTURES "60;61;70;75;80;86;89;90")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;100;120")
        endif()
    endif()

    add_library(chimera_cuda STATIC
        src/backend/cuda/allocator.cu
        src/backend/cuda/blas.cu
        src/backend/cuda/elementwise.cu
        src/data/bpe_cuda.cu
        src/train/cuda_trainer.cu
    )
    target_include_directories(chimera_cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(chimera_cuda PUBLIC CUDA::cudart CUDA::cublas chimera_core)

    # Silence NVCC's deprecation notice for the Pascal targets under CUDA 12.x.
    target_compile_options(chimera_cuda PRIVATE -Wno-deprecated-gpu-targets)

    add_executable(chimera_gpu_probe tools/chimera_gpu_probe.cpp)
    target_link_libraries(chimera_gpu_probe PRIVATE chimera_cuda)

    add_executable(chimera_bpe_gpu tools/chimera_bpe_gpu.cpp)
    target_link_libraries(chimera_bpe_gpu PRIVATE chimera_cuda)

    add_executable(chimera_gpu_train tools/chimera_gpu_train.cpp)
    target_link_libraries(chimera_gpu_train PRIVATE chimera_cuda)
endif()
