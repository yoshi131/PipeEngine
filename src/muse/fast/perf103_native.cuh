#pragma once
#include <cuda_fp4.h>
#include <cuda_fp8.h>
// One tile stores sixteen rows of 64 consecutive values and four scales per row.
struct alignas(16) Block103 {uint4 v[32]; unsigned char s[64];};
static_assert(sizeof(Block103)==576);
template<int T> __global__ void __launch_bounds__(1024) convert103(const Byte* w,const Books* books,const float* x,Block103* out,int k,int* bad){
 int id=blockIdx.x, c=id%(k/64),row=id/(k/64)*16+threadIdx.x/64,j=threadIdx.x%64;
 float v;
 if constexpr(T==0)v=x[row*k+c*64+j];
 else{
  constexpr int S=T==IQ3_S?110:98;
  auto p=w+((row/16*(k/256)+c/4)*16+row%16)*S;
  v=weight<T>(p,64*(c%4)+j,*books)*128.f;
 }
 float m=fabsf(v);
 for(int h=8;h;h>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,h,16));
 if(!isfinite(v)||m>2688.f)atomicExch(bad,1);
 unsigned char a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 if(!(j%16))out[id].s[4*(row%16)+j/16]=a;
 unsigned bits=__nv_cvt_float_to_fp4(scale?v/scale:0.f,__NV_E2M1,cudaRoundNearest);
 for(int d=1;d<8;d*=2)bits|=__shfl_down_sync(~0u,bits,d,8)<<(4*d);
 if(!(j%8)){
  int lane=4*(row%8)+(j%32)/8;
  reinterpret_cast<unsigned*>(out[id].v)[4*lane+(row%16)/8+2*(j/32)]=bits;
 }
}
__device__ __forceinline__ void mac103(float* z,uint4 w,unsigned x,unsigned y,unsigned sw,unsigned sx){
 asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
 :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x),"r"(y),"r"(sw),"r"(sx));
}
__global__ void mul103(const Block103* w,const Block103* x,float* out,int n,int k){
 int t=threadIdx.x,warp=t/32,lane=t%32,r=lane/4,h=lane%4;
 __shared__ float sums[4][8][32];
 float z[8]={};
 w+=blockIdx.x*(k/64);
 #pragma unroll 4
 for(int c=warp;c<k/64;c+=4){
  uint4 a=w[c].v[lane],b=x[c].v[lane];
  unsigned sa=reinterpret_cast<const unsigned*>(w[c].s)[r+8*(h==1)];
  auto sb=reinterpret_cast<const unsigned*>(x[c].s);
  mac103(z,a,b.x,b.z,sa,sb[r]);
  mac103(z+4,a,b.y,b.w,sa,sb[r+8]);
 }
 #pragma unroll
 for(int i=0;i<8;i++)sums[warp][i][lane]=z[i];
 __syncthreads();
 for(int j=warp;j<8;j+=4){
  float v=0;
  for(int i=0;i<4;i++)v+=sums[i][j][lane];
  out[(8*(j/4)+2*h+(j&1))*n+16*blockIdx.x+r+8*((j/2)&1)]=v/128.f;
 }
}
// Independent scalar decoding of the packed matrices for sampled dot products.
__device__ float read103(const Block103& b,int row,int i){
 int lane=4*(row%8)+i%32/8;
 unsigned v=reinterpret_cast<const unsigned*>(b.v)[4*lane+row/8+2*(i/32)];
 int q=(v>>(4*(i%8)))&15;
 float vals[8]={0,.5f,1,1.5f,2,3,4,6};
 auto s=__nv_cvt_fp8_to_halfraw(b.s[row*4+i/16],__NV_E4M3);
 return (q>=8?-1:1)*vals[q%8]*__half2float(__ushort_as_half(s.x));
}
__global__ void audit103(const Block103* w,const Block103* x,const float* out,int n,int k,int* bad){
 int row=blockIdx.x%16,col=(blockIdx.x*7919)%n,t=threadIdx.x;
 __shared__ float sum[256];
 float v=0;
 for(int i=t;i<k;i+=256)v+=read103(w[(col/16)*(k/64)+i/64],col%16,i%64)*read103(x[i/64],row,i%64);
 sum[t]=v;
 for(int h=128;h;h/=2){__syncthreads();if(t<h)sum[t]+=sum[t+h];}
 if(!t&&!(fabsf(sum[0]/128.f-out[row*n+col])<.002f*(1+fabsf(sum[0]/128.f))))atomicExch(bad,1);
}
