// Portions adapted from Strata 0.2.42, engine/src/glimmer/glimmer_tc16_wide.cuh
// Copyright (c) 2026 Niko1221 and the Strata contributors
// MIT License. See notices/Strata.txt for the full terms.
namespace strata::glimmer::tc16::wide {
template<int RM,int Bytes,int Segs,int Stride>
__device__ __forceinline__ void load24(uint8_t (&dst)[RM*16][Stride],uintptr_t base,uintptr_t,size_t,int first,int rows,int p,int r,int s){
 constexpr int pitch=(Bytes+15)&~15;
 static_assert(pitch<=Stride);
 if(s<pitch/16){
  #pragma unroll
  for(int m=0;m<RM;m++){
   int local=m*16+r;
   size_t idx=size_t(p)*rows+first+local;
   tc16_cp_async_16(&dst[local][16*s],reinterpret_cast<const void*>(base+idx*pitch+16*s),true);
  }
 }
 tc16_cp_async_commit();
}
#include "kernels24.inc"
}
namespace strata::glimmer::tc16 {
bool run24(int qt,const void* wp,const void* xp,float* y,int K,int N,int T,cudaStream_t s,int bm){
 if(K<=0||K%512||N<=0||N%32||T<4||T>64)return false;
 auto w=static_cast<const uint8_t*>(wp);
 auto x=static_cast<const Q81Block*>(xp);
 bool wide33=bm==-32; if(wide33)bm=16; bool raw=T>8&&T<=16&&(K>=19968||N>=19968);
 #define CALL24(fn,rm,nt,rawflag) pdl::launch(fn() rm,nt,false,rawflag>,dim3(N/(16*rm),(T+8*nt-1)/(8*nt)),dim3(256),0,s,w,x,y,K,N,T,1)
 #define RUN24(fn) do { \
 if(wide33){CALL24(fn,2,4,false);}else if(bm>=32){if(T<=8)CALL24(fn,2,1,false);else if(raw)CALL24(fn,2,2,true);else CALL24(fn,2,2,false);} \
 else if(T<=8)CALL24(fn,1,1,false);else if(T<=16)CALL24(fn,1,2,false);else if(T<=32)CALL24(fn,1,4,false);else CALL24(fn,1,8,false); \
 }while(0)
 #define A24() wide::k_tc16_iq3_pack24<18,
 #define B24() wide::k_tc16_iq3_pack24<21,
 #define C24() wide::k_tc16_iq2s_pack24<
#define LAUNCH_W_NT2_1P64_SK(fn) do { \
    if (bm == 64) { \
        if (T <= 8)       pdl::launch(fn<4, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<4, 2, false>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else if (bm == 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<2, 2, false>, dim3(gx, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 16) pdl::launch(fn<1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 32) pdl::launch(fn<1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)
#define LAUNCH_W_MAX32_1P64_SK(fn) do { \
    if (bm >= 32) { \
        if (T <= 8)       pdl::launch(fn<2, 1, false>, dim3(gx32, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<2, 2, false>, dim3(gx32, gy16), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } else { \
        if (T <= 8)       pdl::launch(fn<1, 1, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 16) pdl::launch(fn<1, 2, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else if (T <= 32) pdl::launch(fn<1, 4, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
        else              pdl::launch(fn<1, 8, false>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T, 1); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)
 const unsigned gx=N/16,gx32=N/32,gy16=(T+15)/16;
 if(qt==10)LAUNCH_W_MAX32_1P64_SK(wide::k_tc16_q2k_pack24);
 if(qt==11){
  const unsigned gx=N/bm;
  LAUNCH_W_NT2_1P64_SK(wide::k_tc16_q3k_pack24);
 }
 #define D27() wide::k_tc16_iq2xs_pack24<
 if(qt==17)RUN24(D27);else if(qt==18)RUN24(A24);else if(qt==21)RUN24(B24);else if(qt==22)RUN24(C24);else return false;
 return cudaGetLastError()==cudaSuccess;
}
}
bool mat24(int qt,const void* wp,const void* xp,float* y,int k,int n,int t,cudaStream_t s,int bm){
 return strata::glimmer::tc16::run24(qt,wp,xp,y,k,n,t,s,bm);
}
