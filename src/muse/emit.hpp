#pragma once
#include <cmath>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif
BOTH inline void emit_checked(float raw,int j,int last,int col,float* dst,int* bad){
 if(!isfinite(raw)){
#ifdef __CUDA_ARCH__
  atomicExch(bad,1);
#else
  *bad=1;
#endif
  return;
 }
 if(j==last)dst[col]=raw;
}
#undef BOTH
