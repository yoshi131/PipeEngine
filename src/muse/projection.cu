// Portions adapted from Strata 0.2.42, engine/src/glimmer/nc_kquant_kernels.cu
// Copyright (c) 2026 Niko1221 and the Strata contributors
// MIT License. See notices/Strata.txt for the full terms.
// Instantiate the real Q8_1 warp dot products for one complete verification tile.
// Compiled instead of quant.obj. The generic fallback remains available.
#include "nc_kquant_kernels.cu"
namespace opt {
using namespace strata::nemochonk;
using namespace strata::nemochonk::detail;
template<NcQuantType QT,int T>
__global__ void __launch_bounds__(128,2) wide(const uint8_t* weights,const Q81Block* x,float* y,int K,int N){
 __shared__ IqSmemLayout<QT> table;
 iq_stage_smem<QT>(table,threadIdx.x,128);
 pdl::wait();pdl::trigger();
 int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
 if(row>=N)return;
 const uint8_t* wr[1]={weights+size_t(row)*kq_row_bytes_ct<QT>(K)};
 float acc[1][T]={};
 q81_dot_dispatch<QT,T,1>(wr,K,x,T,lane,0,1,table,acc);
 #pragma unroll
 for(int j=0;j<T;j++){
  float a=kq_warp_sum(acc[0][j]);
  if(lane==0)y[size_t(j)*N+row]=a;
 }
}
template<int T>
bool launch(int type,const void* w,const void* x,float* y,int K,int N,cudaStream_t stream){
 if(K<=0||N<=0||K%256||!w||!x||!y)return false;
 NcQuantType qt;
 if(!nc_qtype_from_gguf(type,qt))return false;
 #define RUN(t) case NcQuantType::t: wide<NcQuantType::t,T><<<(N+3)/4,128,0,stream>>>((const uint8_t*)w,(const Q81Block*)x,y,K,N);return true
 switch(qt){
 RUN(Q8_0);RUN(Q2_K);RUN(Q3_K);RUN(Q4_K);RUN(IQ2_XXS);RUN(IQ2_XS);
 RUN(IQ3_XXS);RUN(IQ1_S);RUN(IQ3_S);RUN(IQ2_S);RUN(IQ4_XS);RUN(IQ1_M);RUN(Q2_0);
 default:return false;
 }
 #undef RUN
}
}
bool wide_gemv(int type,const void* w,const void* x,float* y,int K,int N,int T,cudaStream_t stream){
 switch(T){
 case 4:return opt::launch<4>(type,w,x,y,K,N,stream);
 case 8:return opt::launch<8>(type,w,x,y,K,N,stream);
 case 16:return opt::launch<16>(type,w,x,y,K,N,stream);
 default:return false;
 }
}

// Reuse the very same specialization as generic K/V, widening NC only.
// Keep the 8 partials, the 32-lane XOR tree and the ascending warp sum.
namespace opt {
template<int T>
void same_order(const void* w,const void* x,float* y,int k,int n){
 k_glimmer_gemv_q8_1_ksplit<NcQuantType::Q8_0,T,8,false><<<n,256>>>(
    static_cast<const uint8_t*>(w),static_cast<const Q81Block*>(x),y,T,n,k);
}
}
bool unified_kv(int type,const void* w,const void* x,float* y,int k,int n,int t){
 if(type!=8||k!=6656||n!=256||!w||!x||!y)return false;
 switch(t){
  case 4:opt::same_order<4>(w,x,y,k,n);return true;
  case 8:opt::same_order<8>(w,x,y,k,n);return true;
  case 16:opt::same_order<16>(w,x,y,k,n);return true;
  default:return false;
 }
}

#include "emit.hpp"
namespace opt {
template <NcQuantType QT, int NC, int R, int WPB = 4, bool SWIGLU_UP = false>
__global__ void __launch_bounds__(WPB * 32, 2)
checked_tile(const uint8_t* __restrict__ W,
                    const Q81Block* X,
                    float* Y,
                    int T, int N, int K,int last,int* bad) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, R>(wr, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < T) {
                        const int64_t idx = (int64_t)j * N + row;
                        if constexpr (SWIGLU_UP) {
                            const float g = pdl::ld_act(Y + idx);
                            Y[idx] = (g / (1.0f + expf(-g))) * acc[r][j];
                        } else {
                            emit_checked(acc[r][j],j,last,row,Y,bad);
                        }
                    }
                }
            }
        }
    }
}
template<NcQuantType QT,int T>
__global__ void __launch_bounds__(128,2) checked_wide(const uint8_t* weights,const Q81Block* x,float* y,int K,int N,int* bad){
 __shared__ IqSmemLayout<QT> table;
 iq_stage_smem<QT>(table,threadIdx.x,128);
 pdl::wait();pdl::trigger();
 int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
 if(row>=N)return;
 const uint8_t* wr[1]={weights+size_t(row)*kq_row_bytes_ct<QT>(K)};
 float acc[1][T]={};
 q81_dot_dispatch<QT,T,1>(wr,K,x,T,lane,0,1,table,acc);
 #pragma unroll
 for(int j=0;j<T;j++){
  float a=kq_warp_sum(acc[0][j]);
  if(lane==0)emit_checked(a,j,T-1,row,y,bad);
 }
}

}
bool checked_head(int type,const void* w,const void* x,float* y,int t,int* bad){
 using namespace opt;
 constexpr int K=6656,N=202048;
 NcQuantType q;
 if(!nc_qtype_from_gguf(type,q)||q!=NcQuantType::IQ4_XS||t<1||t>16||!w||!x||!y||!bad)return false;
 auto W=static_cast<const uint8_t*>(w);auto X=static_cast<const Q81Block*>(x);
 constexpr auto Q=NcQuantType::IQ4_XS;
 #define WIDE(n) case n:checked_wide<Q,n><<<N/4,128>>>(W,X,y,K,N,bad);break
 switch(t){
 WIDE(4);WIDE(8);WIDE(16);
 default:
  for(int i=0;i<t;i+=3){
   int count=t-i<3?t-i:3;
   auto a=X+i*(K/32);
   if(count==1)checked_tile<Q,1,2,8><<<N/16,256>>>(W,a,y,count,N,K,t-1-i,bad);
   else checked_tile<Q,3,1,8><<<N/8,256>>>(W,a,y,count,N,K,t-1-i,bad);
  }
 }
 #undef WIDE
 return cudaGetLastError()==cudaSuccess;
}

namespace opt {
template<NcQuantType QT,int T>
__global__ void __launch_bounds__(256,1) tile8(const uint8_t* weights,const Q81Block* x,float* y,int K,int N){
 __shared__ IqSmemLayout<QT> table;
 iq_stage_smem<QT>(table,threadIdx.x,256);
 pdl::wait();pdl::trigger();
 int lane=threadIdx.x%32,row=blockIdx.x*8+threadIdx.x/32;
 if(row>=N)return;
 const uint8_t* wr[1]={weights+size_t(row)*kq_row_bytes_ct<QT>(K)};
 float acc[1][T]={};
 q81_dot_dispatch<QT,T,1>(wr,K,x,T,lane,0,1,table,acc);
 #pragma unroll
 for(int j=0;j<T;j++){
  float a=kq_warp_sum(acc[0][j]);
  if(lane==0)y[size_t(j)*N+row]=a;
 }
}
}
bool tile_ff(int type,const void* w,const void* x,float* y,int K,int N){
 using namespace opt;
 NcQuantType q;
 if(!nc_qtype_from_gguf(type,q))return false;
 if(q!=NcQuantType::IQ2_S && q!=NcQuantType::IQ3_S && q!=NcQuantType::IQ3_XXS)return false;
 #define TILE(t) case NcQuantType::t: tile8<NcQuantType::t,16><<<N/8,256>>>((const uint8_t*)w,(const Q81Block*)x,y,K,N);return true
 switch(q){TILE(IQ2_S);TILE(IQ3_S);TILE(IQ3_XXS);default:return false;}
 #undef TILE
}
