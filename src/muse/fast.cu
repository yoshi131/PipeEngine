#include "glimmer_tc16.cuh"
bool mat22(int qt,const void* w,const void* x,float* y,int k,int n,int t,cudaStream_t stream,int bm) {
 if(t<4||t>64||k%512||n%16||n<4096)return false;
 return strata::glimmer::tc16::launch_tc16_wide(qt,w,x,y,k,n,t,stream,bm);
}

#include "load24.cuh"
