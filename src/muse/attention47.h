#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
bool attention47(const float*,const __half*,float*,const float*,int,int,int,cudaStream_t,int);
