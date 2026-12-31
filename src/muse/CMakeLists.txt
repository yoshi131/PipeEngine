# Localized MSVC /showIncludes output can leave Ninja without C++ header dependencies.
set_property(SOURCE tables.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/nc_iq_tables.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/strata/quant/strata-quant-common.h")

add_library(muse_prefill OBJECT prefill36.cu)
add_library(pipe2_muse SHARED $<TARGET_OBJECTS:pipe2_attention> engine.cu fast.cu projection.cu tables.cpp
    $<TARGET_OBJECTS:muse_prefill>)
foreach(target IN ITEMS muse_prefill pipe2_muse)
    target_include_directories(${target} PRIVATE . vendor)
    target_compile_definitions(${target} PRIVATE KV_BITS=16)
    set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreaded CUDA_RUNTIME_LIBRARY Static)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O2;-Xcompiler=/utf-8>")
endforeach()
set_target_properties(muse_prefill PROPERTIES CUDA_ARCHITECTURES 120a)
set_target_properties(pipe2_muse PROPERTIES CUDA_ARCHITECTURES 120
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(PIPE2_ATTENTION_ROWS "1" CACHE STRING "Query rows per block")
if(NOT PIPE2_ATTENTION_ROWS MATCHES "^(1|4|8)$")
    message(FATAL_ERROR "PIPE2_ATTENTION_ROWS must be 1, 4 or 8")
endif()
target_compile_definitions(pipe2_muse PRIVATE PIPE2_ATTENTION_ROWS=${PIPE2_ATTENTION_ROWS})
target_link_libraries(pipe2_muse PRIVATE CUDA::cublas CUDA::cublasLt)
add_library(pipe2_muse164 SHARED fast/build_muse.cu)
set_target_properties(pipe2_muse164 PROPERTIES CUDA_ARCHITECTURES 120a MSVC_RUNTIME_LIBRARY MultiThreaded CUDA_RUNTIME_LIBRARY Static RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
target_compile_options(pipe2_muse164 PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=/O2,/utf-8>")
target_link_libraries(pipe2_muse164 PRIVATE CUDA::cublas CUDA::cublasLt)
