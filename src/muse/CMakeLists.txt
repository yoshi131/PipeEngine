set(glimmer "${STRATA_ROOT}/engine/src/glimmer")
if(NOT EXISTS "${glimmer}/nc_kquant_kernels.cu")
    message(FATAL_ERROR "Set STRATA_ROOT to the root of the Strata 0.2.42 source tree")
endif()

add_library(muse_prefill OBJECT prefill36.cu)
add_library(pipe2_muse SHARED engine.cu fast.cu projection.cu tables.cpp
    $<TARGET_OBJECTS:muse_prefill>)
foreach(target IN ITEMS muse_prefill pipe2_muse)
    target_include_directories(${target} PRIVATE "${glimmer}" "${STRATA_ROOT}/engine/include" .)
    target_compile_definitions(${target} PRIVATE KV_BITS=16)
    set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreaded CUDA_RUNTIME_LIBRARY Static)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O2;-Xcompiler=/utf-8>")
endforeach()
set_target_properties(muse_prefill PROPERTIES CUDA_ARCHITECTURES 120a)
set_target_properties(pipe2_muse PROPERTIES CUDA_ARCHITECTURES 120
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
target_link_libraries(pipe2_muse PRIVATE CUDA::cublas CUDA::cublasLt)
