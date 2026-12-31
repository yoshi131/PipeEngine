cmake_minimum_required(VERSION 3.24)
project(PipeEngineV2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 5060 Ti (Blackwell sm_120a) 専用ビルド
set(CMAKE_CUDA_ARCHITECTURES "120a")

if(MSVC)
    set(PIPE2_OPTIONS
        "$<$<COMPILE_LANGUAGE:CXX>:/O2;/EHsc;/W3;/utf-8;/openmp>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-Xcompiler=/O2,/EHsc,/utf-8>"
    )
endif()

find_package(CUDAToolkit REQUIRED)

add_library(pipe2_core SHARED
    src/kernels_basic.cu
    src/moe_lru.cu
    src/kernels_gemv.cu
    src/kernels_gdn.cu
    src/kernels_attn.cu
    src/kernels_batched.cu
    src/pipe2_dflash2.cu
    src/moe_fp4.cu
    src/pipe2_engine.cpp
)

target_compile_options(pipe2_core PRIVATE ${PIPE2_OPTIONS})
target_include_directories(pipe2_core PUBLIC src)
target_link_libraries(pipe2_core PRIVATE CUDA::cudart CUDA::cublas)
target_compile_definitions(pipe2_core PRIVATE PIPE2_BUILD_DLL)
set_target_properties(pipe2_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

add_executable(pipe2_bench
    src/main_bench.cpp
)
target_compile_options(pipe2_bench PRIVATE ${PIPE2_OPTIONS})
target_link_libraries(pipe2_bench PRIVATE pipe2_core)
set_target_properties(pipe2_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Pure CUDA target, also buildable without the model-specific projection code.
add_library(pipe2_attention OBJECT EXCLUDE_FROM_ALL src/muse/attention47.cu)
set_target_properties(pipe2_attention PROPERTIES CUDA_ARCHITECTURES 120
    MSVC_RUNTIME_LIBRARY MultiThreaded CUDA_RUNTIME_LIBRARY Static)
target_compile_options(pipe2_attention PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O2>")

option(PIPE2_BUILD_MUSE "Build the MUSE backend" OFF)
if(PIPE2_BUILD_MUSE)
    add_subdirectory(src/muse)
endif()
