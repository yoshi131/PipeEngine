#include <cstring>
#include <cstdio>
#include <algorithm>
#include "perf94_panel.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <memory>
#include <string>
#define API extern "C" __declspec(dllexport)
constexpr int H=6656,A=4096,K=256,F=19968,V=202048,L=52,CTX=65536;
#include "perf145_kv145.cuh"
struct Tensor {const Byte* p; size_t bytes; int type;};
static_assert(sizeof(Tensor)==24);
static std::string failure;
API const char* last_error(){return failure.c_str();}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool ok){if(!ok)throw std::runtime_error("invalid model, device or context");}

constexpr int BATCH=16;


// Layout for B in two adjacent m16n8k16 instructions. Each lane gets
// k=(2*h,2*h+1,2*h+8,2*h+9) for input rows r and r+8.
__device__ __forceinline__ unsigned pair93(float a,float b){
 return unsigned(__half_as_ushort(__float2half_rn(a))) | (unsigned(__half_as_ushort(__float2half_rn(b)))<<16);
}
__global__ void pack93(const float* src,uint4* dst,int k,int rows,int* bad){
 int i=blockIdx.x*256+threadIdx.x;
 if(i>=k*2)return;
 src+=blockIdx.y*16*k;
 rows-=blockIdx.y*16;
 dst+=blockIdx.y*2*k;
 int r=(i%32)/4,col=(i/32)*16+(i%4)*2;
 unsigned v[4]={};
 #pragma unroll
 for(int j=0;j<4;j++){
  int row=r+(j/2)*8;
  if(row<rows){
   float2 a=*reinterpret_cast<const float2*>(src+row*k+col+(j%2)*8);
   if(!(fabsf(a.x)<=65504.f && fabsf(a.y)<=65504.f))atomicExch(bad,1);
   v[j]=pair93(a.x,a.y);
  }
 }
 dst[i]=make_uint4(v[0],v[1],v[2],v[3]);
}
__global__ void pack107(const float* src,uint4* dst,int k,int rows,int* bad){
 int i=blockIdx.x*256+threadIdx.x;
 if(i>=k*2)return;
 src+=blockIdx.y*16*k;
 rows-=blockIdx.y*16;
 dst+=blockIdx.y*2*k;
 int r=(i%32)/4,col=(i/64)*32+(i%4)*8+((i/32)%2)*4;
 unsigned v[4]={};
 #pragma unroll
 for(int j=0;j<4;j++){
  int row=r+(j/2)*8;
  if(row<rows){
   float2 a=*reinterpret_cast<const float2*>(src+row*k+col+(j%2)*2);
   if(!(fabsf(a.x)<=65504.f && fabsf(a.y)<=65504.f))atomicExch(bad,1);
   v[j]=pair93(a.x,a.y);
  }
 }
 dst[i]=make_uint4(v[0],v[1],v[2],v[3]);
}
__device__ __forceinline__ void mma93(float* out,const unsigned* a,unsigned x,unsigned y){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3])
              :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(x),"r"(y));
}

#include "perf94_tile94.cuh"
#include "perf96_tile96.cuh"
using BF=__nv_bfloat16;
#include "build_tile99.cuh"
template<int T,int N,int S,int G>
__global__ void tile115(const Byte* __restrict__ w,const Books* __restrict__ b,
 const uint4* __restrict__ x,float* y,int k,int n,int rows){
 constexpr int W=4,Stride=256/N*S,Panel=16*Stride;
 static_assert(Stride<=272);
 union Storage {alignas(16) Byte buf[W][2][Panel];float sums[W][32][32];};
 __shared__ Storage tmp;
 int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,h=lane%4;
 x+=blockIdx.y*G*2*k;y+=blockIdx.y*G*16*n;
 int base=16*blockIdx.x+r,chunks=k/256;
 w+=size_t(blockIdx.x)*chunks*Panel;
 float acc[8*G]={};
 if(warp<chunks)fetch96<Stride>(tmp.buf[warp][0],w+warp*Panel,lane);
 for(int c=warp,slot=0;c<chunks;c+=W,slot^=1){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncwarp();
  if(c+W<chunks)fetch96<Stride>(tmp.buf[warp][slot^1],w+(c+W)*Panel,lane);
  #pragma unroll 1
  for(int slice=0;slice<16;slice++){

   unsigned a[4];
   #pragma unroll
   for(int row=0;row<2;row++){
    auto p=tmp.buf[warp][slot]+(r+8*row)*Stride+slice/(N/16)*S;
    #pragma unroll
    for(int q=0;q<2;q++){
     int i=(slice%(N/16))*16+2*h+8*q;
     float2 v=unpack94<T>(p,i,*b);
     a[2*q+row]=pair93(v.x,v.y);
    }
   }

   #pragma unroll
   for(int group=0;group<G;group++){
    uint4 in=x[group*2*k+(c*16+slice)*32+lane];
    mma93(acc+8*group,a,in.x,in.y);
    mma93(acc+8*group+4,a,in.z,in.w);
   }
  }
 }

 #pragma unroll
 for(int slab=0;slab<G/4;slab++){
  __syncthreads();
  #pragma unroll
  for(int j=0;j<32;j++)tmp.sums[warp][j][lane]=acc[slab*32+j];
  __syncthreads();
  #pragma unroll
  for(int j=warp;j<32;j+=4){
   float v=0;
   for(int i=0;i<4;i++)v+=tmp.sums[i][j][lane];
   int row=slab*64+8*(j/4)+2*h+(j&1);
   y[row*n+base+8*((j/2)&1)]=v;
  }
 }
}

#include "build_branch97.cuh"
#include "perf107_octet.cuh"
#include "perf111_pair.cuh"
template<int T,int S> __global__ void packed111(const Byte* __restrict__ w,const Books* __restrict__ b,
 const uint4* __restrict__ x,float* y,int k,int n,int rows){
 constexpr int W=4,Panel=16*S;
 __shared__ __align__(16) Byte buf[W][2][Panel];
 __shared__ float sums[W][8][32];
 int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,h=lane%4;
 int base=16*blockIdx.x+r,chunks=k/256;
 w+=size_t(blockIdx.x)*chunks*Panel;
 float acc[8]={};
 if(warp<chunks)fetch96<S>(buf[warp][0],w+warp*Panel,lane);
 for(int c=warp,slot=0;c<chunks;c+=W,slot^=1){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncwarp();
  if(c+W<chunks)fetch96<S>(buf[warp][slot^1],w+(c+W)*Panel,lane);
  #pragma unroll 2
  for(int g=0;g<8;g++){
   unsigned a[2][4];
   #pragma unroll
   for(int row=0;row<2;row++){
    auto p=buf[warp][slot]+(r+8*row)*S;
    float scale;unsigned sign,lo,hi;
    group111<T>(p,g,h,*b,scale,sign,lo,hi);

    unsigned d=word(p);
    #pragma unroll
    for(int j=0;j<4;j++){
     unsigned bits;
     if(j==0)bits=pair111<0>(lo,scale,d);
     if(j==1)bits=pair111<1>(lo,scale,d);
     if(j==2)bits=pair111<0>(hi,scale,d);
     if(j==3)bits=pair111<1>(hi,scale,d);
     unsigned signs=sign>>(2*j);
     a[j/2][2*(j%2)+row]=bits^((signs&1)<<15)^((signs&2)<<30);
    }
   }
   #pragma unroll
   for(int j=0;j<2;j++){
    uint4 in=x[(c*16+2*g+j)*32+lane];
    mma93(acc,a[j],in.x,in.y);mma93(acc+4,a[j],in.z,in.w);
   }
  }
 }
 #pragma unroll
 for(int i=0;i<8;i++)sums[warp][i][lane]=acc[i];
 __syncthreads();
 for(int j=warp;j<8;j+=W){
  int row=8*(j/4)+2*h+(j&1);
  if(row<rows){
   float v=0;
   for(int i=0;i<W;i++)v+=sums[i][j][lane];
   y[row*n+base+8*((j/2)&1)]=v;
  }
 }
}

#pragma once
template<bool Max> __device__ __forceinline__ float reduce107(float x){
 #pragma unroll
 for(int d=16;d;d>>=1){
  float y=__shfl_xor_sync(~0u,x,d);
  x=Max?fmaxf(x,y):x+y;
 }
 return x;
}
template<bool Max> __device__ __forceinline__ float block107(float x,float* scratch){
 int t=threadIdx.x;
 x=reduce107<Max>(x);
 if(!(t%32))scratch[t/32]=x;
 __syncthreads();
 float v=scratch[t%4];
 for(int d=2;d;d>>=1){
  float y=__shfl_xor_sync(~0u,v,d);
  v=Max?fmaxf(v,y):v+y;
 }
 __syncthreads();
 return v;
}
template<int Stride> __global__ void att107(const float* q,const float* keys,const float* vals,const float* gate,float* out,const int* pos,const Path95* tree=nullptr,bool local=true){
 int start=*pos,h=blockIdx.x,row=blockIdx.y,t=threadIdx.x,lane=t%32,warp=t/32;
 static_assert(Stride==1024);
 int n=start+BATCH,first=max(0,start+row+1-2048);
 int offset=(h/(A/Stride))*128;
 auto loc=[&](int i){return (i>=start?Draft140+i-start:i%Draft140)*Stride+offset;};
 __shared__ float prob[2047+BATCH],scratch[4],partial[4][128];
 auto query=reinterpret_cast<const float4*>(q+row*A+h*128);
 float4 z[4];
 #pragma unroll
 for(int j=0;j<4;j++)z[j]=query[(t%8)+8*j];
 float peak=-INFINITY;
 for(int i=first+t/8;i<n;i+=16){
  auto k=reinterpret_cast<const float4*>(keys+loc(i));
  float v=0;
  #pragma unroll
  for(int j=0;j<4;j++){
   float4 b=k[(t%8)+8*j],a=z[j];
   v+=b.x*a.x+b.y*a.y+b.z*a.z+b.w*a.w;
  }
  unsigned mask=255u<<(lane&24);
  for(int d=4;d;d>>=1)v+=__shfl_xor_sync(mask,v,d,8);
  if(t%8==0){
   float score=v*rsqrtf(128.f);
   prob[i-first]=score;
   peak=fmaxf(peak,score);
  }
 }
 float m=block107<true>(peak,scratch);
 float sum=0;
 for(int i=first+t;i<n;i+=128){float p=expf(prob[i-first]-m);prob[i-first]=p;sum+=p;}
 float inv=1.f/block107<false>(sum,scratch);
 float4 acc={};
 for(int i=first+warp;i<n;i+=4){
  float p=prob[i-first]*inv;
  float4 v=reinterpret_cast<const float4*>(vals+loc(i))[lane];
  acc.x+=v.x*p;acc.y+=v.y*p;acc.z+=v.z*p;acc.w+=v.w*p;
 }
 partial[warp][lane]=acc.x;partial[warp][lane+32]=acc.y;
 partial[warp][lane+64]=acc.z;partial[warp][lane+96]=acc.w;
 __syncthreads();
 int index=row*A+h*128+t;
 float v=0;
 for(int i=0;i<4;i++)v+=partial[i][(t%4)*32+t/4];
 out[index]=gate?v/(1+expf(-gate[index])):v;
}

#include "perf95_dense95.cuh"
constexpr int DK=1024;
__global__ void dense(const BF* w,const float* x,float* out,int k){
 int i=blockIdx.x,r=blockIdx.y,j=threadIdx.x;
 float z=0;
 for(int h=j;h<k;h+=256)z=fmaf(float(w[i*k+h]),x[r*k+h],z);
 for(int d=16;d;d/=2)z+=__shfl_down_sync(~0u,z,d);
 __shared__ float sums[8];
 if(j%32==0)sums[j/32]=z;
 __syncthreads();
 if(j==0){
  float sum=0;for(int h=0;h<8;h++)sum+=sums[h];
  out[r*gridDim.x+i]=sum;
 }
}
__global__ void mix(float* dst,const float* x,const float* delta,const float* base,int side){
 int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
 const float* d=delta+r*1664+832*side+i/16;
 const float* b=base+side*2*H+i;
 float z=x[r*H+i]*(b[0]+d[0]);
 if(r)z+=x[(r-1)*H+i]*(b[H]+d[416]);
 dst[r*H+i]=side?dst[r*H+i]+z:z;
}
__global__ void spin(float* data,int width,int pos){
 int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
 int j=i%64;
 float* x=data+r*width+128*(i/64)+j;
 float s,c;sincosf((pos+r)*powf(500000.f,-float(j)/64),&s,&c);
 float u=x[0],v=x[64];x[0]=u*c-v*s;x[64]=v*c+u*s;
}
__global__ void saveTap(float* taps,const float* x,int layer){
 int j=blockIdx.x*256+threadIdx.x;
 taps[(5*blockIdx.y+layer)*H+j]=x[blockIdx.y*H+j];
}

__global__ void rms(float* out,const float* in,const float* scale,int n,bool add){
 int t=threadIdx.x,base=blockIdx.x*n;
 __shared__ float sums[256];
 float a=0;
 for(int j=t;j<n;j+=256){float v=in[base+j];a+=v*v;}
 sums[t]=a;
 for(int h=128;h;h/=2){__syncthreads();if(t<h)sums[t]+=sums[t+h];}
 __syncthreads();
 float f=rsqrtf(sums[0]/n+(add?1e-8f:1e-5f));
 for(int j=t;j<n;j+=256){
  float v=in[base+j]*f*(scale?scale[j]:1.f);
  out[base+j]=add?out[base+j]+v:v;
 }
}
__global__ void rotate(float* q,float* k,const int* base,const Path95* tree){
 int pos=*base;
 q+=blockIdx.y*A;k+=blockIdx.y*K;pos+=tree?tree->depth[blockIdx.y]:blockIdx.y;
 int i=blockIdx.x*256+threadIdx.x;
 if(i>=(A+K)/2)return;
 float* x=i<A/2?q+2*i:k+(2*i-A);
 float s,c;sincosf(pos*powf(500000.f,-float(i%64)/64),&s,&c);
 float a=x[0],b=x[1];x[0]=a*c-b*s;x[1]=b*c+a*s;
}
__global__ void ff(float* a,const float* b){
 int j=blockIdx.x*256+threadIdx.x;
 a[j]=a[j]*b[j]/(1+expf(-a[j]));
}
__global__ void expand(float* x,const __nv_bfloat16* e){
 int j=blockIdx.x*256+threadIdx.x;x[j]=__bfloat162float(e[j]);
}
#include "perf103_native.cuh"
__device__ float read112(const Byte* w,int block,int row,int i,int kind,const Books& books){
 int offset=(block/4)*16+row;
 int j=64*(block%4)+i;
 switch(kind){
#define SRC(T,N,S) case T:return weight<T>(w+(offset*(256/N)+j/N)*S,j%N,books);
  FORMATS(SRC)
#undef SRC
 }
 return NAN;
}
#pragma once
// 1024 signed 3-bit values and sixteen E4M3 scales. No expanded weight matrix.
struct alignas(16) Tile108 {unsigned mag[64],sign[32];Byte scale[16];};
static_assert(sizeof(Tile108)==400);
__device__ float factor108(Byte x){return __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(x,__NV_E4M3).x));}
__device__ int index108(float v,float s){
 return (v>1.25f*s)+(v>3.f*s)+(v>5.f*s);
}
__device__ float level108(int j){return j==0?.5f:2.f*j;}
__global__ void encode112(const Byte* w,const Books* books,Tile108* out,int k,int* bad,int kind){
 __shared__ Byte q[1024];
 int block=blockIdx.x,row=threadIdx.x/32,t=threadIdx.x%32;
 float v[2],peak=0.f;
 for(int i=0;i<2;i++){
  v[i]=128.f*read112(w,block,row,t+32*i,kind,*books);
  if(!isfinite(v[i]))atomicExch(bad,1);
  peak=fmaxf(peak,fabsf(v[i]));
 }
 for(int d=16;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
 if(peak>2688.f)atomicExch(bad,1);
 int center=__nv_cvt_float_to_fp8(peak/6.f,__NV_SATFINITE,__NV_E4M3);
 int code=0;
 float best=INFINITY;
 // Minimize error over nearby representable block scales.
 for(int offset=-6;offset<=7;offset++){
  int candidate=peak==0?0:max(1,min(126,center+offset));
  float s=factor108(candidate),loss=0;
  for(int j=0;j<2;j++){
   float x=fabsf(v[j]),delta=x-s*level108(index108(x,s));
   loss+=delta*delta;
  }
  for(int d=16;d;d/=2)loss+=__shfl_xor_sync(~0u,loss,d);
  if(loss<best){best=loss;code=candidate;}
 }
 if(!t)out[block].scale[row]=code;
 for(int i=0;i<2;i++)q[row*64+t+32*i]=index108(fabsf(v[i]),factor108(code))|(v[i]<0?4:0);
 __syncthreads();
 if(row==0){
  unsigned m[2]={},signs=0;
  #pragma unroll
  for(int j=0;j<4;j++){
   int first=((t/4)+8*(j%2))*64+32*(j/2)+8*(t%4);
   #pragma unroll
   for(int n=0;n<8;n++){
    unsigned x=q[first+n];
    m[j/2]|=(x&3)<<(4*n+2*(j%2));
    signs|=(x>>2)<<(4*n+j);
   }
  }
  out[block].mag[t]=m[0];out[block].mag[t+32]=m[1];out[block].sign[t]=signs;
 }
}
__device__ __forceinline__ unsigned unpack108(unsigned m,unsigned sign){
 constexpr unsigned mask=0x11111111;
 unsigned a=m&mask,b=(m>>1)&mask;
 return ((sign&mask)<<3)|((a|b)<<2)|(b<<1)|(mask^(a^b));
}
template<int Terms> __global__ void product108(const Tile108* w,const Block103* x,float* out,int n,int k){
 int t=threadIdx.x,warp=t/32,lane=t%32,r=lane/4,h=lane%4;
 __shared__ float sums[4][8][32];
 float z[8]={};
 w+=blockIdx.x*(k/64);
 #pragma unroll 2
 for(int c=warp;c<k/64;c+=4){
  unsigned lo=w[c].mag[lane],hi=w[c].mag[lane+32],sg=w[c].sign[lane];
  uint4 a=make_uint4(unpack108(lo,sg),unpack108(lo>>2,sg>>1),unpack108(hi,sg>>2),unpack108(hi>>2,sg>>3));
  unsigned sa=w[c].scale[r+8*(h==1)]*0x01010101u;
  #pragma unroll
  for(int j=0;j<Terms;j++){
   auto p=x+c+j*(k/64);
   auto b=p->v[lane];auto sb=reinterpret_cast<const unsigned*>(p->s);
   mac103(z,a,b.x,b.z,sa,sb[r]);
   mac103(z+4,a,b.y,b.w,sa,sb[r+8]);
  }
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
__global__ void audit108(const Tile108* w,const Block103* x,const float* out,int n,int k,int terms,int* bad){
 int row=blockIdx.x%16,col=(blockIdx.x*7919)%n,t=threadIdx.x;
 __shared__ float sum[256];
 float v=0;
 for(int i=t;i<k;i+=256){
  auto p=w+(col/16)*(k/64)+i/64;
  int lane=4*(col%8)+(i%32)/8,j=(col%16)/8+2*((i%64)/32);
  int m=(p->mag[lane+32*(j/2)]>>(4*(i%8)+2*(j%2)))&3;
  int s=(p->sign[lane]>>(4*(i%8)+j))&1;
  float a=(s?-1.f:1.f)*level108(m)*factor108(p->scale[col%16]);
  for(int l=0;l<terms;l++)v+=a*read103(x[i/64+l*(k/64)],row,i%64);
 }
 sum[t]=v;
 for(int h=128;h;h/=2){__syncthreads();if(t<h)sum[t]+=sum[t+h];}
 if(!t&&!(fabsf(sum[0]/128.f-out[row*n+col])<.002f*(1+fabsf(sum[0]/128.f))))atomicExch(bad,1);
}

__global__ void __launch_bounds__(1024) residual108(const float* x,Block103* base,int k,int* bad){
 int id=blockIdx.x,row=threadIdx.x/64,j=threadIdx.x%64;
 auto out=base+k/64;
 float v=x[row*k+64*id+j]-read103(base[id],row,j);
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
__global__ void __launch_bounds__(1024) encodeDense112(const Byte* w,const Books* books,Block103* out,int k,int* bad,int kind){
 int id=blockIdx.x,row=threadIdx.x/64,j=threadIdx.x%64;
 float v=128.f*read112(w,id,row,j,kind,*books);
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
__global__ void dense112(const Block103* w,const Block103* x,float* out,int n,int k){
 int t=threadIdx.x,warp=t/32,lane=t%32,r=lane/4,h=lane%4;
 __shared__ float sums[4][8][32];
 float z[8]={};
 w+=blockIdx.x*(k/64);
 #pragma unroll 4
 for(int c=warp;c<k/64;c+=4){
  uint4 a=w[c].v[lane],b=x[c].v[lane];
  unsigned sa=reinterpret_cast<const unsigned*>(w[c].s)[r+8*(h==1)];
  for(int term=0;term<2;term++){
  auto rhs=x+term*(k/64);b=rhs[c].v[lane];
  auto sb=reinterpret_cast<const unsigned*>(rhs[c].s);
  mac103(z,a,b.x,b.z,sa,sb[r]);
  mac103(z+4,a,b.y,b.w,sa,sb[r+8]);
  }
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

#include "perf114_batch.cuh"
// One shared weight fragment feeds four 16-row groups in the same warp.
// Preserve the original four-way K split and FP32 summation order.
template<int G> __global__ void ff115(const Tile108* w,const Block103* x,float* out,int n,int k){
 int t=threadIdx.x,warp=t/32,lane=t%32,r=lane/4,h=lane%4;
 __shared__ float sums[4][32][32];
 float z[8*G]={};
 w+=blockIdx.x*(k/64);
 for(int c=warp;c<k/64;c+=4){
  unsigned lo=w[c].mag[lane],hi=w[c].mag[lane+32],sg=w[c].sign[lane];
  uint4 a=make_uint4(unpack108(lo,sg),unpack108(lo>>2,sg>>1),unpack108(hi,sg>>2),unpack108(hi>>2,sg>>3));
  unsigned sa=w[c].scale[r+8*(h==1)]*0x01010101u;
  #pragma unroll
  for(int group=0;group<G;group++){
   #pragma unroll
   for(int j=0;j<2;j++){
    auto p=x+c+(group*2+j)*(k/64);
    auto b=p->v[lane];auto sb=reinterpret_cast<const unsigned*>(p->s);
    mac103(z+8*group,a,b.x,b.z,sa,sb[r]);
    mac103(z+8*group+4,a,b.y,b.w,sa,sb[r+8]);
   }
  }
 }

 #pragma unroll
 for(int slab=0;slab<G/4;slab++){
  __syncthreads();
  #pragma unroll
  for(int j=0;j<32;j++)sums[warp][j][lane]=z[slab*32+j];
  __syncthreads();
  #pragma unroll
  for(int j=warp;j<32;j+=4){
   float v=0;
   for(int i=0;i<4;i++)v+=sums[i][j][lane];
   int row=slab*64+8*(j/4)+2*h+(j&1);
   out[row*n+16*blockIdx.x+r+8*((j/2)&1)]=v/128.f;
  }
 }
}

// Only used for prompt chunks, after the layer has scattered K and V.
// Compact 128-aligned part of the FP32 cache into K and transposed V.
constexpr int Split114=128,Max114=CTX/Split114;
static_assert(CTX%128==0);
__global__ void stage114(const float* k,const float* v,half* kp,half* vp,int base,int end,int* bad){
 int t=threadIdx.x,x=t%16,y=t/16;
 int c=16*blockIdx.x,p=base+16*blockIdx.y;
 __shared__ half tile[16][18];
 int id=(p+y)*K+c+x;
 float a=p+y<end?k[id]:0.f,b=p+y<end?v[id]:0.f;
 if(!(fabsf(a)<=65504.f&&fabsf(b)<=65504.f))atomicExch(bad,1);
 kp[id]=__float2half_rn(a);tile[y][x]=__float2half_rn(b);
 __syncthreads();
 vp[(c+y)*CTX+p+x]=tile[x][y];
}
struct alignas(16) Partial114 { float val[128],peak,sum,pad[2]; };
__device__ __forceinline__ unsigned readPair114(const half* x){
 return *reinterpret_cast<const unsigned*>(x);
}
// One warp evaluates 16 heads with a shared KV head, across 128 positions.
__global__ void score114(const float* q,const half* k,const half* v,Partial114* tmp,
                         int pos,int base,bool local){
 int lane=threadIdx.x,r=lane/4,h=lane%4,row=blockIdx.y,kv=blockIdx.z;
 int from=base+128*blockIdx.x,end=pos+row+1,first=local?max(0,end-2048):0;
 auto dest=tmp+((row*32+16*kv+r)*Max114+blockIdx.x);
 if(from>=end||from+128<=first){
  if(h==0)for(int i=0;i<2;i++){auto d=dest+8*i*Max114;d->peak=-INFINITY;d->sum=0;}
  return;
 }
 q+=row*A+(16*kv+r)*128;
 k+=from*K+kv*128;
 v+=kv*128*CTX+from;
 float scores[16][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=k+(8*i+r)*K+j+2*h;
   mma93(scores[i],a,readPair114(b),readPair114(b+8));
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);
  if(!h){dest[8*b*Max114].peak=mx;dest[8*b*Max114].sum=sum;}
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll 2
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=v+(i*8+r)*CTX+16*j+2*h;
   mma93(out,weights[j],readPair114(b),readPair114(b+8));
  }
  for(int t=0;t<4;t++)dest[8*(t/2)*Max114].val[8*i+2*h+t%2]=out[t];
 }
}
__global__ void merge114(const Partial114* tmp,const float* g,float* out,int parts){
 int i=blockIdx.x,j=threadIdx.x;
 tmp+=i*Max114;
 __shared__ float scale[Max114],scratch[4];
 float m=-INFINITY;
 for(int p=j;p<parts;p+=128)m=fmaxf(m,tmp[p].peak);
 float peak=block107<true>(m,scratch);
 float subtotal=0.f;
 for(int p=j;p<parts;p+=128){
  float a=tmp[p].sum>0.f?expf(tmp[p].peak-peak):0.f;
  scale[p]=a;subtotal+=tmp[p].sum*a;
 }
 float sum=block107<false>(subtotal,scratch);
 float v=0;
 for(int t=0;t<parts;t++)if(scale[t]>0)v+=scale[t]*tmp[t].val[j];
 int id=i*128+j;
 out[id]=(v/sum)/(1.f+expf(-g[id]));
}

template<int T> __global__ void __launch_bounds__(1024) pack115(const Byte* w,const Books* books,const float* x,Block103* out,int k,int* bad){
 x+=blockIdx.y*16*k;out+=blockIdx.y*2*(k/64);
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
__global__ void __launch_bounds__(1024) rem115(const float* x,Block103* base,int k,int* bad){
 x+=blockIdx.y*16*k;base+=blockIdx.y*2*(k/64);
 int id=blockIdx.x,row=threadIdx.x/64,j=threadIdx.x%64;
 auto out=base+k/64;
 float v=x[row*k+64*id+j]-read103(base[id],row,j);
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

#include "perf116_pipeline.cuh"
// For each 128x128 split, store both halves of each MMA B lane together.
// One warp transposes a 16 x 16 tile, writing uint2 vectors in lane order.
__global__ void layout116(const half* k,const half* v,half* kp,half* vp,int base,int end,int* bad,bool local){
 int t=threadIdx.x,a=blockIdx.x%8,b=blockIdx.y%8;
 int pos=base+16*blockIdx.y,ch=16*blockIdx.x;
 __shared__ half u[16][18],w[16][18];
 #pragma unroll
 for(int j=0;j<8;j++){
  int i=t+32*j,r=i/16,c=i%16;
  int idx=slot140(pos+r,local)*K+ch+c;
  u[r][c]=pos+r<end?k[idx]:__float2half(0.f);
  w[c][r]=pos+r<end?v[idx]:__float2half(0.f);
 }
 __syncwarp();
 int off=((pos/128)*2+ch/128)*4096;
 #pragma unroll
 for(int side=0;side<2;side++){
  int r=8*side+t/4,c=2*(t%4);
  uint2 key,val;
  #pragma unroll
  for(int j=0;j<2;j++){
   int i=c+j*8;
   unsigned x=__half_as_ushort(u[r][i])|(unsigned(__half_as_ushort(u[r][i+1]))<<16);
   unsigned y=__half_as_ushort(w[r][i])|(unsigned(__half_as_ushort(w[r][i+1]))<<16);
   if(!j){key.x=x;val.x=y;}else{key.y=x;val.y=y;}
  }
  reinterpret_cast<uint2*>(kp)[off+((a*16+2*b+side)*32+t)]=key;
  reinterpret_cast<uint2*>(vp)[off+(((2*a+side)*8+b)*32+t)]=val;
 }
}
__global__ void layout156(const half* k,const half* v,half* kp,half* vp,int base,int end,int* bad,bool local){
 int t=threadIdx.x,a=blockIdx.x%8,b=blockIdx.y%8;
 int pos=base+16*blockIdx.y,ch=16*blockIdx.x;
 __shared__ half u[16][18],w[16][18];
 int ri=t/2,ci=8*(t%2);
 int idx=slot140(pos+ri,local)*K+ch+ci;
 uint4 ku=*reinterpret_cast<const uint4*>(k+idx);
 uint4 vu=*reinterpret_cast<const uint4*>(v+idx);
 #pragma unroll
 for(int j=0;j<8;j++){
  u[ri][ci+j]=reinterpret_cast<const half*>(&ku)[j];
  w[ci+j][ri]=reinterpret_cast<const half*>(&vu)[j];
 }
 __syncwarp();
 int off=((pos/128)*2+ch/128)*4096;
 #pragma unroll
 for(int side=0;side<2;side++){
  int r=8*side+t/4,c=2*(t%4);
  uint2 key,val;
  #pragma unroll
  for(int j=0;j<2;j++){
   int i=c+j*8;
   unsigned x=__half_as_ushort(u[r][i])|(unsigned(__half_as_ushort(u[r][i+1]))<<16);
   unsigned y=__half_as_ushort(w[r][i])|(unsigned(__half_as_ushort(w[r][i+1]))<<16);
   if(!j){key.x=x;val.x=y;}else{key.y=x;val.y=y;}
  }
  reinterpret_cast<uint2*>(kp)[off+((a*16+2*b+side)*32+t)]=key;
  reinterpret_cast<uint2*>(vp)[off+(((2*a+side)*8+b)*32+t)]=val;
 }
}

__global__ void score116(const float* q,const half* k,const half* v,Partial114* tmp,
                         int pos,int base,bool local){
 int lane=threadIdx.x,r=lane/4,h=lane%4,row=blockIdx.y,kv=blockIdx.z;
 int from=base+128*blockIdx.x,end=pos+row+1,first=local?max(0,end-2048):0;
 auto dest=tmp+((row*32+16*kv+r)*Max114+blockIdx.x);
 if(from>=end||from+128<=first){
  if(h==0)for(int i=0;i<2;i++){auto d=dest+8*i*Max114;d->peak=-INFINITY;d->sum=0;}
  return;
 }
 q+=row*A+(16*kv+r)*128;
 int off=(from/128*2+kv)*4096+lane;
 auto keys116=reinterpret_cast<const uint2*>(k)+off;
 auto vals116=reinterpret_cast<const uint2*>(v)+off;
 float scores[16][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=keys116[(j/16*16+i)*32];
   mma93(scores[i],a,b.x,b.y);
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);
  if(!h){dest[8*b*Max114].peak=mx;dest[8*b*Max114].sum=sum;}
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll 2
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=vals116[(i*8+j)*32];
   mma93(out,weights[j],b.x,b.y);
  }
  for(int t=0;t<4;t++)dest[8*(t/2)*Max114].val[8*i+2*h+t%2]=out[t];
 }
}

// For each 128x128 split, store both halves of each MMA B lane together.
// One warp transposes a 16 x 16 tile, writing uint2 vectors in lane order.
__global__ void layout118(const half* k,const half* v,half* kp,half* vp,const int* position,bool local,int* bad){
 int end=*position+16,base=local?max(0,end-15-2048)/128*128:0;
 if(base+16*blockIdx.y>=end+15-(end+15)%16 && base+16*blockIdx.y>=((end+127)/128)*128)return;
 int t=threadIdx.x,a=blockIdx.x%8,b=blockIdx.y%8;
 int pos=base+16*blockIdx.y,ch=16*blockIdx.x;
 __shared__ half u[16][18],w[16][18];
 #pragma unroll
 for(int j=0;j<8;j++){
  int i=t+32*j,r=i/16,c=i%16;
  int idx=slot140(pos+r,local)*K+ch+c;
  u[r][c]=pos+r<end?k[idx]:__float2half(0.f);
  w[c][r]=pos+r<end?v[idx]:__float2half(0.f);
 }
 __syncwarp();
 int off=((pos/128)*2+ch/128)*4096;
 #pragma unroll
 for(int side=0;side<2;side++){
  int r=8*side+t/4,c=2*(t%4);
  uint2 key,val;
  #pragma unroll
  for(int j=0;j<2;j++){
   int i=c+j*8;
   unsigned x=__half_as_ushort(u[r][i])|(unsigned(__half_as_ushort(u[r][i+1]))<<16);
   unsigned y=__half_as_ushort(w[r][i])|(unsigned(__half_as_ushort(w[r][i+1]))<<16);
   if(!j){key.x=x;val.x=y;}else{key.y=x;val.y=y;}
  }
  reinterpret_cast<uint2*>(kp)[off+((a*16+2*b+side)*32+t)]=key;
  reinterpret_cast<uint2*>(vp)[off+(((2*a+side)*8+b)*32+t)]=val;
 }
}
__global__ void score118(const float* q,const half* k,const half* v,Partial114* tmp,
                         const int* position,const Path95* tree,bool local){
 int pos=*position,base=local?max(0,pos+1-2048)/128*128:0;
 int lane=threadIdx.x,r=lane/4,h=lane%4,row=blockIdx.y,kv=blockIdx.z;
 int from=base+128*blockIdx.x,end=pos+tree->depth[row]+1,first=local?max(0,end-2048):0;
 auto dest=tmp+((row*32+16*kv+r)*Max114+blockIdx.x);
 if(from>=pos+16)return;
 unsigned mask=0;
 for(int j=0;j<=tree->depth[row];j++)mask|=1u<<tree->ancestor[row][j];
 int lo=max(0,from-pos),hi=min(16,from+128-pos);
 if(from+128<=first || (from>=pos && !(mask & ((1u<<hi)-(1u<<lo))))){
  if(h==0)for(int i=0;i<2;i++){auto d=dest+8*i*Max114;d->peak=-INFINITY;d->sum=0;}
  return;
 }
 q+=row*A+(16*kv+r)*128;
 int off=(from/128*2+kv)*4096+lane;
 auto keys116=reinterpret_cast<const uint2*>(k)+off;
 auto vals116=reinterpret_cast<const uint2*>(v)+off;
 float scores[16][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=keys116[(j/16*16+i)*32];
   mma93(scores[i],a,b.x,b.y);
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=pos+16||(ix>=pos&&!(mask&(1u<<(ix-pos))))?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);
  if(!h){dest[8*b*Max114].peak=mx;dest[8*b*Max114].sum=sum;}
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll 2
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=vals116[(i*8+j)*32];
   mma93(out,weights[j],b.x,b.y);
  }
  for(int t=0;t<4;t++)dest[8*(t/2)*Max114].val[8*i+2*h+t%2]=out[t];
 }
}
__global__ void merge118(const Partial114* tmp,const float* g,float* out,const int* position,bool local){
 int pos=*position,base=local?max(0,pos+1-2048)/128*128:0;
 int parts=(pos+16-base+127)/128;
 int i=blockIdx.x,j=threadIdx.x;
 tmp+=i*Max114;
 __shared__ float scale[Max114],scratch[4];
 float m=-INFINITY;
 for(int p=j;p<parts;p+=128)m=fmaxf(m,tmp[p].peak);
 float peak=block107<true>(m,scratch);
 float subtotal=0.f;
 for(int p=j;p<parts;p+=128){
  float a=tmp[p].sum>0.f?expf(tmp[p].peak-peak):0.f;
  scale[p]=a;subtotal+=tmp[p].sum*a;
 }
 float sum=block107<false>(subtotal,scratch);
 float v=0;
 for(int t=0;t<parts;t++)if(scale[t]>0)v+=scale[t]*tmp[t].val[j];
 int id=i*128+j;
 out[id]=(v/sum)/(1.f+expf(-g[id]));
}

#include <cublas_v2.h>
__global__ void convert122(const float* src,half* dst,int* bad){
 int i=blockIdx.x*256+threadIdx.x;
 float x=src[i];
 if(!(fabsf(x)<=65504.f))atomicExch(bad,1);
 dst[i]=__float2half_rn(x);
}
template<int T,int N,int S>
__global__ void expand122(const Byte* w,const Books* lut,half2* dst,int k){
 int row=blockIdx.x,chunk=blockIdx.y,j=threadIdx.x*2;
 size_t group=(size_t(row/16)*(k/256)+chunk)*16+row%16;
 auto p=w+(group*(256/N)+j/N)*S;
 float2 v=unpack94<T>(p,j%N,*lut);
 dst[(row*k+chunk*256+j)/2]=__floats2half2_rn(v.x,v.y);
}

#include "perf123_pipeline.cuh"
#include <cublasLt.h>
// 16 lanes own 32 adjacent elements. Choose the smallest power of two
// that maps the peak into E4M3 range (448 = 1.75 * 2^8).
__device__ __forceinline__ void put126(float2 v,Byte* out,Byte* sf,int k,int* bad){
 int i=threadIdx.x, r=blockIdx.x, c=blockIdx.y;
 if(!isfinite(v.x)||!isfinite(v.y))atomicExch(bad,1);
 float m=fmaxf(fabsf(v.x),fabsf(v.y));
 #pragma unroll
 for(int h=8;h;h/=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,h,16));
 unsigned bits=__float_as_uint(m);
 int exp=m==0?127:max(1,int(bits>>23)-8+int((bits&0x7fffffu)>0x600000u));
 float inv=__uint_as_float(unsigned(254-exp)<<23);
 unsigned lo=__nv_cvt_float_to_fp8(v.x*inv,__NV_SATFINITE,__NV_E4M3);
 unsigned hi=__nv_cvt_float_to_fp8(v.y*inv,__NV_SATFINITE,__NV_E4M3);
 reinterpret_cast<unsigned short*>(out)[r*(k/2)+c*128+i]=lo|(hi<<8);
 if(!(i%16)){
  int g=c*8+i/16;
  sf[(r/128*(k/128)+g/4)*512+(r%32)*16+((r/32)%4)*4+g%4]=Byte(exp);
 }
}
template<int T,int N,int S>
__global__ void weight126(const Byte* w,const Books* lut,Byte* out,Byte* sf,int k,int* bad){
 int row=blockIdx.x,chunk=blockIdx.y,j=threadIdx.x*2;
 size_t group=(size_t(row/16)*(k/256)+chunk)*16+row%16;
 const Byte* p=w+(group*(256/N)+j/N)*S;
 put126(unpack94<T>(p,j%N,*lut),out,sf,k,bad);
}
__global__ void input126(const float* x,Byte* out,Byte* sf,int k,int* bad){
 int pair=blockIdx.x*(k/2)+blockIdx.y*128+threadIdx.x;
 put126(reinterpret_cast<const float2*>(x)[pair],out,sf,k,bad);
}
inline void check126(cublasStatus_t s){
 if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLASLt status "+std::to_string(int(s)));
}
struct Plan126{
 cublasLtMatmulDesc_t op=nullptr;
 cublasLtMatrixLayout_t a=nullptr,b=nullptr,y=nullptr;
 cublasLtMatmulPreference_t pref=nullptr;
 cublasLtMatmulHeuristicResult_t choice{};
 ~Plan126(){
  if(pref)cublasLtMatmulPreferenceDestroy(pref);
  if(y)cublasLtMatrixLayoutDestroy(y);
  if(b)cublasLtMatrixLayoutDestroy(b);
  if(a)cublasLtMatrixLayoutDestroy(a);
  if(op)cublasLtMatmulDescDestroy(op);
 }
 void init(cublasLtHandle_t lt,int n,int k,Byte* sw,Byte* sx,size_t bytes,int rows=1024){
  check126(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tr=CUBLAS_OP_T;
  check126(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));
  auto mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  check126(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
  check126(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
  check126(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
  check126(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sx,sizeof(sx)));
  check126(cublasLtMatrixLayoutCreate(&a,CUDA_R_8F_E4M3,k,n,k));
  check126(cublasLtMatrixLayoutCreate(&b,CUDA_R_8F_E4M3,k,rows,k));
  check126(cublasLtMatrixLayoutCreate(&y,CUDA_R_32F,n,rows,n));
  check126(cublasLtMatmulPreferenceCreate(&pref));
  check126(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
  int got=0;
  check126(cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,y,y,pref,1,&choice,&got));
  if(got!=1||choice.state!=CUBLAS_STATUS_SUCCESS||choice.workspaceSize>bytes)
   throw std::runtime_error("no MXFP8 TN FP32 algorithm");
 }
};
struct Lt126{
 static constexpr size_t bytes=32u<<20;
 Byte *w=nullptr,*sw=nullptr,*x=nullptr,*sx=nullptr,*scratch=nullptr;
 cublasLtHandle_t lt=nullptr;
 Plan126 plans[2],wide[2];
 ~Lt126(){if(lt)cublasLtDestroy(lt);}
 void setup(){
  check126(cublasLtCreate(&lt));
  plans[0].init(lt,A,H,sw,sx,bytes);
  plans[1].init(lt,H,A,sw,sx,bytes);
  wide[0].init(lt,A,H,sw,sx,bytes,4096);
  wide[1].init(lt,H,A,sw,sx,bytes,4096);
 }
 void run(float* dst,int k,int rows,cudaStream_t stream){
  auto& p=rows==4096?wide[k==A]:plans[k==A];
  float alpha=1.f,beta=0.f;
  check126(cublasLtMatmul(lt,p.op,&alpha,w,p.a,x,p.b,&beta,dst,p.y,dst,p.y,
    &p.choice.algo,scratch,bytes,stream));
 }
};

#include "perf127_ff127.cuh"
// Native E2M1 operands and 16-element E4M3 scale groups. The outer tile
// order and scale offsets follow NVIDIA's cuBLASLt block scaling spec.
#include <cublasLt.h>
__device__ __forceinline__ int sf125(int row,int col,int chunks){
 return (row/128*chunks+col)*128+(row%32)*4+(row/32)%4;
}
template<bool Weight>
__global__ void stage125(const Tile108* w,const Block103* x,unsigned* dst,unsigned* sf,int chunks){
 int id=blockIdx.x*8+threadIdx.x/32,t=threadIdx.x%32;
 int block=id/chunks,c=id%chunks;
 int row=block*16+t/4;
 unsigned a,b,d,e;
 if constexpr(Weight){
  const Tile108& p=w[id];
  unsigned m=p.mag[t],n=p.mag[t+32],s=p.sign[t];
  a=unpack108(m,s);b=unpack108(m>>2,s>>1);
  d=unpack108(n,s>>2);e=unpack108(n>>2,s>>3);
  if(t<16)sf[sf125(block*16+t,c,chunks)]=p.scale[t]*0x01010101u;
 }else{
  const Block103& p=x[(2*block+blockIdx.y)*chunks+c];
  const uint4 u=p.v[t];
  a=u.x;b=u.y;d=u.z;e=u.w;
  dst+=blockIdx.y*gridDim.x*8*128;
  sf+=blockIdx.y*gridDim.x*8*16;
  if(t<16)sf[sf125(block*16+t,c,chunks)]=reinterpret_cast<const unsigned*>(p.s)[t];
 }
 unsigned* q=dst+(row*chunks+c)*8+t%4;
 q[0]=a;q[4]=d;q[64*chunks]=b;q[64*chunks+4]=e;
}

inline void check125(cublasStatus_t s){
 if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLASLt status "+std::to_string(int(s)));
}
struct Plan125{
 cublasLtMatmulDesc_t op=nullptr;
 cublasLtMatrixLayout_t a=nullptr,b=nullptr,y=nullptr;
 cublasLtMatmulPreference_t pref=nullptr;
 cublasLtMatmulHeuristicResult_t choice{};
 ~Plan125(){
  if(pref)cublasLtMatmulPreferenceDestroy(pref);
  if(y)cublasLtMatrixLayoutDestroy(y);
  if(b)cublasLtMatrixLayoutDestroy(b);
  if(a)cublasLtMatrixLayoutDestroy(a);
  if(op)cublasLtMatmulDescDestroy(op);
 }
 void init(cublasLtHandle_t lt,int n,int k,unsigned* sw,unsigned* sx,size_t bytes,int rows){
  check125(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tr=CUBLAS_OP_T;
  check125(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));
  auto mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  check125(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
  check125(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
  check125(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
  check125(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sx,sizeof(sx)));
  check125(cublasLtMatrixLayoutCreate(&a,CUDA_R_4F_E2M1,k,n,k));
  check125(cublasLtMatrixLayoutCreate(&b,CUDA_R_4F_E2M1,k,rows,k));
  check125(cublasLtMatrixLayoutCreate(&y,n==2*F?CUDA_R_16F:CUDA_R_32F,n,rows,n));
  check125(cublasLtMatmulPreferenceCreate(&pref));
  check125(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
  int got=0;
  check125(cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,y,y,pref,1,&choice,&got));
  if(got!=1||choice.state!=CUBLAS_STATUS_SUCCESS||choice.workspaceSize>bytes)
   throw std::runtime_error("no NVFP4 TN FP32 algorithm");
 }
};
struct Lt125{
 static constexpr size_t bytes=32u<<20;
 unsigned *w=nullptr,*sw=nullptr,*x=nullptr,*sx=nullptr;
 Byte* scratch=nullptr;
 cublasLtHandle_t lt=nullptr;
 Plan125 plans[2][2];
 ~Lt125(){if(lt)cublasLtDestroy(lt);}
 void setup(){
  check125(cublasLtCreate(&lt));
  for(int d=0;d<2;d++)for(int i=0;i<2;i++){
   int k=d?F:H;
   plans[d][i].init(lt,d?H:2*F,k,sw,sx,bytes,i?4096:1024);
  }
 }
 void run(const Tile108* tiles,float* dst,int k,int n,int rows,cudaStream_t stream){
  require(k==F&&n==H);
  stage125<true><<<n/16*(k/64)/8,256,0,stream>>>(tiles,nullptr,w,sw,k/64);
  auto& p=plans[k==F][rows==4096];
  float alpha=1.f/128.f,beta=0.f;
  check125(cublasLtMatmul(lt,p.op,&alpha,w,p.a,x,p.b,&beta,dst,p.y,dst,p.y,
    &p.choice.algo,scratch,bytes,stream));
 }
};

#include "perf129_direct129.cuh"
__global__ void online130(const float* q,const half* k,const half* v,
 const float* g,float* y,int pos,bool local){
 int lane=threadIdx.x,r=lane/4,h=lane%4,row=blockIdx.x,kv=blockIdx.y;
 int end=pos+row+1,first=local?max(0,end-2048):0;
 int offset=row*A+(16*kv+r)*128;
 q+=offset;
 float acc[16][4]={},peak[2]={-INFINITY,-INFINITY},den[2]={};
 #pragma unroll 1
 for(int from=first/128*128;from<end;from+=128){
 float keep[2],gain[2];
 int off=(from/128*2+kv)*4096+lane;
 auto keys116=reinterpret_cast<const uint2*>(k)+off;
 auto vals116=reinterpret_cast<const uint2*>(v)+off;
 float scores[16][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=keys116[(j/16*16+i)*32];
   mma93(scores[i],a,b.x,b.y);
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);

  float top=fmaxf(peak[b],mx);
  keep[b]=expf(peak[b]-top);
  gain[b]=expf(mx-top);
  den[b]=den[b]*keep[b]+gain[b]*sum;
  peak[b]=top;
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=vals116[(i*8+j)*32];
   mma93(out,weights[j],b.x,b.y);
  }

  #pragma unroll
  for(int t=0;t<4;t++)
   acc[i][t]=keep[t/2]*acc[i][t]+gain[t/2]*out[t];
 }
 }
 #pragma unroll
 for(int i=0;i<16;i++)for(int t=0;t<4;t++){
  int id=offset+(t/2)*8*128+8*i+2*h+t%2;
  y[id]=(acc[i][t]/den[t/2])/(1.f+expf(-g[id]));
 }
}
__global__ void shared133(const float* q,const half* k,const half* v,
 const float* g,float* y,int pos,bool local){
 int lane=threadIdx.x%32,r=lane/4,h=lane%4,row=blockIdx.x*8+threadIdx.x/32,kv=blockIdx.y;
 int end=pos+row+1,first=local?max(0,end-2048):0;
 int offset=row*A+(16*kv+r)*128;
 q+=offset;
 float acc[16][4]={},peak[2]={-INFINITY,-INFINITY},den[2]={};
 extern __shared__ uint4 tile133[];
 int begin=pos+blockIdx.x*8;
 int lo=local?max(0,begin+1-2048):0;
 #pragma unroll 1
 for(int from=lo/128*128;from<begin+8;from+=128){
  int page=(from/128*2+kv)*2048;
  #pragma unroll
  for(int i=0;i<8;i++){
   int at=threadIdx.x+i*256;
   copy116(tile133+at,reinterpret_cast<const uint4*>(k)+page+at);
   copy116(tile133+2048+at,reinterpret_cast<const uint4*>(v)+page+at);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(from<end&&from+128>first){
 float keep[2],gain[2];
 auto keys116=reinterpret_cast<const uint2*>(tile133)+lane;
 auto vals116=reinterpret_cast<const uint2*>(tile133+2048)+lane;
 float scores[16][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=keys116[(j/16*16+i)*32];
   mma93(scores[i],a,b.x,b.y);
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);

  float top=fmaxf(peak[b],mx);
  keep[b]=expf(peak[b]-top);
  gain[b]=expf(mx-top);
  den[b]=den[b]*keep[b]+gain[b]*sum;
  peak[b]=top;
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=vals116[(i*8+j)*32];
   mma93(out,weights[j],b.x,b.y);
  }

  #pragma unroll
  for(int t=0;t<4;t++)
   acc[i][t]=keep[t/2]*acc[i][t]+gain[t/2]*out[t];
 }
  }
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<16;i++)for(int t=0;t<4;t++){
  int id=offset+(t/2)*8*128+8*i+2*h+t%2;
  y[id]=(acc[i][t]/den[t/2])/(1.f+expf(-g[id]));
 }
}
#include "perf134_ops134.cuh"
__global__ void norm142(float* x,const float* b,unsigned* dst,unsigned* sf,int* bad,bool native,const float* post,const float* pre){
 int t=threadIdx.x,base=blockIdx.x*H;
 __shared__ float sm[256];
 float v[H/256],sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  v[i]=b[base+t+256*i];sum+=v[i]*v[i];
 }
 float inv=reduce134(sum,sm,1.e-8f);
 sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  v[i]=x[base+j]+v[i]*inv*post[j];
  x[base+j]=v[i];sum+=v[i]*v[i];
 }
 inv=reduce134(sum,sm,1.e-5f);
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
 
  int row=blockIdx.x;
  float z=v[i]*inv*pre[j],m=fabsf(z);
  for(int d=8;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,16));
  if(!isfinite(z)||m>2688.f)atomicExch(bad,1);
  Byte q=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
  if(!q&&m>0)q=1;
  float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(q,__NV_E4M3).x));
  unsigned bits=__nv_cvt_float_to_fp4(scale?z/scale:0.f,__NV_E2M1,cudaRoundNearest);
  for(int d=1;d<8;d*=2)bits|=__shfl_down_sync(~0u,bits,d,8)<<(4*d);
  if(native){
   Block103& p=reinterpret_cast<Block103*>(dst)[row/16*2*(H/64)+j/64];
   if(!(j%16))p.s[4*(row%16)+j%64/16]=q;
   if(!(j%8))reinterpret_cast<unsigned*>(p.v)[4*(4*(row%8)+j%32/8)+(row%16)/8+2*(j%64/32)]=bits;
  }else{
   if(!(j%16))reinterpret_cast<Byte*>(sf)[sf125(row,j/64,H/64)*4+j%64/16]=q;
   if(!(j%8))dst[(base+j)/8]=bits;
  }
 }
}
__global__ void norm134(float* x,const float* b,float* a,const float* post,const float* pre){
 int t=threadIdx.x,base=blockIdx.x*H;
 __shared__ float sm[256];
 float v[H/256],sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  v[i]=b[base+t+256*i];sum+=v[i]*v[i];
 }
 float inv=reduce134(sum,sm,1.e-8f);
 sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  v[i]=x[base+j]+v[i]*inv*post[j];
  x[base+j]=v[i];sum+=v[i]*v[i];
 }
 inv=reduce134(sum,sm,1.e-5f);
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  a[base+j]=v[i]*inv*pre[j];
 }
}
__global__ void norm149(float* x,const float* b,half* out,unsigned* dst,unsigned* sf,int* bad,const float* post,const float* pre){
 int t=threadIdx.x,base=blockIdx.x*H;
 __shared__ float sm[256];
 float v[H/256],sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  v[i]=b[base+t+256*i];sum+=v[i]*v[i];
 }
 float inv=reduce134(sum,sm,1.e-8f);
 sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  v[i]=x[base+j]+v[i]*inv*post[j];
  x[base+j]=v[i];sum+=v[i]*v[i];
 }
 inv=reduce134(sum,sm,1.e-5f);
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  float z=v[i]*inv*pre[j];
  int row=blockIdx.x,col=j,k=H;
  int index=base+j;
  out[index]=__float2half_rn(z);
  {float v=z,m=fabsf(z);
 for(int d=8;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,16));
 if(!isfinite(v)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 if(!(col%16))reinterpret_cast<Byte*>(sf)[sf125(row,col/64,k/64)*4+col%64/16]=a;
 unsigned bits=__nv_cvt_float_to_fp4(scale?v/scale:0.f,__NV_E2M1,cudaRoundNearest);
 for(int d=1;d<8;d*=2)bits|=__shfl_down_sync(~0u,bits,d,8)<<(4*d);
 if(!(col%8))dst[index/8]=bits;
  }
 }
}
// Q and K normalization, optional rotation and persistent K/V store.
__global__ void kv134(float* q,const float* k,const float* v,half* kr,half* vr,
                     const float* qs,const float* ks,int pos,bool local,int* bad){
 int t=threadIdx.x,r=blockIdx.y,h=blockIdx.x;
 bool key=h>=32;
 int off=key?r*K+(h-32)*128:r*A+h*128;
 const float* src=(key?k:q)+off;
 const float* s=key?ks:qs;
 __shared__ float sm[128];
 float x=src[2*t],z=src[2*t+1];
 sm[2*t]=x*x;sm[2*t+1]=z*z;
 __syncthreads();
 __shared__ float temp[64];
 float inv=rsqrtf(tree134<64>(sm[t]+sm[t+64],temp)/128+1.e-5f);
 x=x*inv*s[2*t];z=z*inv*s[2*t+1];
 if(local){
  float sn,cs;sincosf((pos+r)*powf(500000.f,-float(t)/64),&sn,&cs);
  float prev=x;x=x*cs-z*sn;z=z*cs+prev*sn;
 }
 if(key){
  int d=slot140(pos+r,local)*K+(h-32)*128+2*t;
  kr[d]=half140(x,bad);kr[d+1]=half140(z,bad);
  vr[d]=half140(v[off+2*t],bad);vr[d+1]=half140(v[off+2*t+1],bad);
 }else{q[off+2*t]=x;q[off+2*t+1]=z;}
}
// For each 128x128 split, store both halves of each MMA B lane together.
// One warp transposes a 16 x 16 tile, writing uint2 vectors in lane order.
__global__ void layout134(const float* k,const float* v,half* kp,half* vp,int base,int end,int* bad){
 int t=threadIdx.x,a=blockIdx.x%8,b=blockIdx.y%4;
 int pos=base+16*blockIdx.y,ch=16*blockIdx.x;
 __shared__ half u[16][18],w[16][18];
 #pragma unroll
 for(int j=0;j<8;j++){
  int i=t+32*j,r=i/16,c=i%16;
  int idx=(pos+r)*K+ch+c;
  float p=pos+r<end?k[idx]:0.f,q=pos+r<end?v[idx]:0.f;
  if(!(fabsf(p)<=65504.f&&fabsf(q)<=65504.f))atomicExch(bad,1);
  u[r][c]=__float2half_rn(p);w[c][r]=__float2half_rn(q);
 }
 __syncwarp();
 int off=((pos/64)*2+ch/128)*2048;
 #pragma unroll
 for(int side=0;side<2;side++){
  int r=8*side+t/4,c=2*(t%4);
  uint2 key,val;
  #pragma unroll
  for(int j=0;j<2;j++){
   int i=c+j*8;
   unsigned x=__half_as_ushort(u[r][i])|(unsigned(__half_as_ushort(u[r][i+1]))<<16);
   unsigned y=__half_as_ushort(w[r][i])|(unsigned(__half_as_ushort(w[r][i+1]))<<16);
   if(!j){key.x=x;val.x=y;}else{key.y=x;val.y=y;}
  }
  // Consecutive 8x8 matrices for ldmatrix.x2.
  unsigned* qk=reinterpret_cast<unsigned*>(kp)+2*off+(a*8+2*b+side)*64+t;
  unsigned* qv=reinterpret_cast<unsigned*>(vp)+2*off+((2*a+side)*4+b)*64+t;
  qk[0]=key.x;qk[32]=key.y;qv[0]=val.x;qv[32]=val.y;
 }
}
__global__ void pack134(const float* q,const half* k,const half* v,
 const float* g,unsigned* dst,unsigned* sf,int* bad,int pos,bool local){
 int lane=threadIdx.x%32,r=lane/4,h=lane%4,row=blockIdx.x*8+threadIdx.x/32,kv=blockIdx.y;
 int end=pos+row+1,first=local?max(0,end-2048):0;
 int offset=row*A+(16*kv+r)*128;
 q+=offset;
 float acc[16][4]={},peak[2]={-INFINITY,-INFINITY},den[2]={};
 extern __shared__ uint4 tile133[];
 int begin=pos+blockIdx.x*8;
 int lo=local?max(0,begin+1-2048):0;
 #pragma unroll 1
 for(int from=lo/128*128;from<begin+8;from+=128){
  int page=(from/128*2+kv)*2048;
  #pragma unroll
  for(int i=0;i<8;i++){
   int at=threadIdx.x+i*256;
   copy116(tile133+at,reinterpret_cast<const uint4*>(k)+page+at);
   copy116(tile133+2048+at,reinterpret_cast<const uint4*>(v)+page+at);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(from<end&&from+128>first){
 float keep[2],gain[2];
 auto keys116=reinterpret_cast<const uint2*>(tile133)+lane;
 auto vals116=reinterpret_cast<const uint2*>(tile133+2048)+lane;
 float scores[16][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=keys116[(j/16*16+i)*32];
   mma93(scores[i],a,b.x,b.y);
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);

  float top=fmaxf(peak[b],mx);
  keep[b]=expf(peak[b]-top);
  gain[b]=expf(mx-top);
  den[b]=den[b]*keep[b]+gain[b]*sum;
  peak[b]=top;
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=vals116[(i*8+j)*32];
   mma93(out,weights[j],b.x,b.y);
  }

  #pragma unroll
  for(int t=0;t<4;t++)
   acc[i][t]=keep[t/2]*acc[i][t]+gain[t/2]*out[t];
 }
  }
  __syncthreads();
 }
 output134(acc,den,g,offset,h,dst,sf,bad);
}
__device__ __forceinline__ void output145(float (&acc)[16][4],float* den,const float* g,int offset,int h,
 unsigned* dst,unsigned* sf,int* bad){
 #pragma unroll
 for(int b=0;b<2;b++){
  float inv=1.f/den[b];
  #pragma unroll
  for(int i=0;i<8;i++){
   int id=offset+b*8*A+i*16+2*h;
   float v[4],m=0;
   bool valid=true;
   #pragma unroll
   for(int j=0;j<4;j++){
    float x=(acc[2*i+j/2][2*b+j%2]*inv)/(1.f+expf(-g[id+8*(j/2)+j%2]));
    v[j]=x;valid&=isfinite(x);m=fmaxf(m,fabsf(x));
   }
   for(int d=2;d;d/=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,4));
   if(!valid||m>2688.f)atomicExch(bad,1);
   Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
   if(!a&&m>0)a=1;
   float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
   if(!h)reinterpret_cast<Byte*>(sf)[sf125(id/A,(id%A)/64,A/64)*4+(id%64)/16]=a;
   #pragma unroll
   for(int j=0;j<2;j++){
    unsigned bits=0;
    #pragma unroll
    for(int u=0;u<2;u++)
     bits|=unsigned(__nv_cvt_float_to_fp4(scale?v[2*j+u]/scale:0.f,__NV_E2M1,cudaRoundNearest))<<(4*u);
    for(int d=1;d<4;d*=2)bits|=__shfl_down_sync(~0u,bits,d,4)<<(8*d);
    if(!h)dst[id/8+j]=bits;
   }
  }
 }
}

#include "perf145_attention145.cuh"
template<int N,bool Half,bool Group,bool Ahead>
__global__ void token156(const float* q,const half* k,const half* v,const float* gate,
 unsigned* dst,unsigned* sf,int* bad,int pos){
 constexpr int M=2*N,W=4*N,S=N*16;
 static_assert(N==32||N==64);
 int t=threadIdx.x,lane=t%32,r=lane/4,h=lane%4,head=Group?(blockIdx.y/16*16+blockIdx.x%16):blockIdx.y;
 int bx=Group?((blockIdx.y%16)*(gridDim.x/16)+blockIdx.x/16):blockIdx.x;
 int begin=(Group?int(gridDim.x)-1-bx:bx)*M,row=begin+16*(t/32)+r;
 int offset=row*A+head*128;
 unsigned query[8][4];
 #pragma unroll
 for(int j=0;j<8;j++){
  #pragma unroll
  for(int u=0;u<4;u++){
   auto a=q+offset+(u%2)*8*A+j*16+(u/2)*8+2*h;
   query[j][u]=pair93(a[0],a[1]);
  }
 }
 float acc[16][4]={},den[2]={},peak[2]={-INFINITY,-INFINITY};
 __shared__ uint4 buf[2*S];
 int lo=N==32?max(0,pos+begin+1-2048):0;
 #pragma unroll 1
 for(int from=lo/N*N;from<pos+begin+M;from+=N){
  int page=(from/128*2+head/16)*2048;
  if(!Ahead||from==lo/N*N){
  #pragma unroll
  for(int i=0;i<4;i++){
   int at=t+i*W;
   int ix=at/(2*N)*256+from%128*2+at%(2*N);
   copy116(buf+at,reinterpret_cast<const uint4*>(k)+page+ix);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  }
  #pragma unroll
  for(int i=0;i<4;i++){
   int at=t+i*W;
   int ix=at/N*128+from%128+at%N;
   copy116(buf+S+at,reinterpret_cast<const uint4*>(v)+page+ix);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  asm volatile("cp.async.wait_group 1;":::"memory");
  __syncthreads();
  Frag145<Half> scores[N/8]{};
  #pragma unroll
  for(int j=0;j<8;j++){
   #pragma unroll
   for(int i=0;i<N/8;i++)
    scores[i].step(query[j],reinterpret_cast<uint2*>(buf)[(j*(N/8)+i)*32+lane]);
  }
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(Ahead&&from+N<pos+begin+M){
   int page=((from+N)/128*2+head/16)*2048;
  #pragma unroll
  for(int i=0;i<4;i++){
   int at=t+i*W;
   int ix=at/(2*N)*256+(from+N)%128*2+at%(2*N);
   copy116(buf+at,reinterpret_cast<const uint4*>(k)+page+ix);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  }
  float weights[N/8][4],keep[2];
  #pragma unroll
  for(int b=0;b<2;b++){
   int end=pos+row+8*b+1,first=N==32?max(0,end-2048):0;
   float top=peak[b];
   #pragma unroll
   for(int i=0;i<N/8;i++)for(int u=0;u<2;u++){
    int ix=from+i*8+h*2+u;
    float a=ix<first||ix>=end?-INFINITY:scores[i].get(2*b+u)*rsqrtf(128.f);
    weights[i][2*b+u]=a;
    top=fmaxf(top,a);
   }
   for(int d=2;d;d/=2)top=fmaxf(top,__shfl_xor_sync(~0u,top,d,4));
   // Earlier tiles may be fully masked for the last rows of a local CTA.
   float sum=0;
   #pragma unroll
   for(int i=0;i<N/8;i++)for(int u=0;u<2;u++){
    float& a=weights[i][2*b+u];
    a=top==-INFINITY?0.f:expf(a-top);
    sum+=a;
   }
   for(int d=2;d;d/=2)sum+=__shfl_xor_sync(~0u,sum,d,4);
   keep[b]=peak[b]==-INFINITY?0.f:expf(peak[b]-top);
   den[b]=den[b]*keep[b]+sum;
   peak[b]=top;
  }
  unsigned prob[N/16][4];
  #pragma unroll
  for(int j=0;j<N/16;j++)for(int i=0;i<4;i++){
   float* p=weights[2*j+i/2]+2*(i%2);
   prob[j][i]=pair93(p[0],p[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   Frag145<Half> out{};
   #pragma unroll
   for(int j=0;j<N/16;j++)
    out.step(prob[j],reinterpret_cast<uint2*>(buf+S)[(i*(N/16)+j)*32+lane]);
   #pragma unroll
   for(int u=0;u<4;u++)acc[i][u]=acc[i][u]*keep[u/2]+out.get(u);
  }
  __syncthreads();
 }
 output145(acc,den,gate,offset,h,dst,sf,bad);
}

template<int N,bool Half>
__global__ void token152(const float* q,const half* k,const half* v,const float* gate,
 unsigned* dst,unsigned* sf,int* bad,int pos){
 constexpr int M=2*N,W=4*N,S=N*16;
 static_assert(N==32||N==64);
 int t=threadIdx.x,lane=t%32,r=lane/4,h=lane%4,head=blockIdx.y;
 int begin=blockIdx.x*M,row=begin+16*(t/32)+r;
 int offset=row*A+head*128;
 unsigned query[8][4];
 #pragma unroll
 for(int j=0;j<8;j++){
  #pragma unroll
  for(int u=0;u<4;u++){
   auto a=q+offset+(u%2)*8*A+j*16+(u/2)*8+2*h;
   query[j][u]=pair93(a[0],a[1]);
  }
 }
 float acc[16][4]={},den[2]={},peak[2]={-INFINITY,-INFINITY};
 __shared__ uint4 buf[2*S];
 int lo=N==32?max(0,pos+begin+1-2048):0;
 #pragma unroll 1
 for(int from=lo/N*N;from<pos+begin+M;from+=N){
  int page=(from/128*2+head/16)*2048;
  #pragma unroll
  for(int i=0;i<4;i++){
   int at=t+i*W;
   int ix=at/(2*N)*256+from%128*2+at%(2*N);
   copy116(buf+at,reinterpret_cast<const uint4*>(k)+page+ix);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  #pragma unroll
  for(int i=0;i<4;i++){
   int at=t+i*W;
   int ix=at/N*128+from%128+at%N;
   copy116(buf+S+at,reinterpret_cast<const uint4*>(v)+page+ix);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  asm volatile("cp.async.wait_group 1;":::"memory");
  __syncthreads();
  Frag145<Half> scores[N/8]{};
  #pragma unroll
  for(int j=0;j<8;j++){
   #pragma unroll
   for(int i=0;i<N/8;i++)
    scores[i].step(query[j],reinterpret_cast<uint2*>(buf)[(j*(N/8)+i)*32+lane]);
  }
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  float weights[N/8][4],keep[2];
  #pragma unroll
  for(int b=0;b<2;b++){
   int end=pos+row+8*b+1,first=N==32?max(0,end-2048):0;
   float top=peak[b];
   if(from+N<=pos+begin+1 && (N==64||from>=pos+begin+M-2048)){
   #pragma unroll
   for(int i=0;i<N/8;i++)for(int u=0;u<2;u++){

    float a=scores[i].get(2*b+u)*rsqrtf(128.f);
    weights[i][2*b+u]=a;
    top=fmaxf(top,a);
   }
   }else{
   #pragma unroll
   for(int i=0;i<N/8;i++)for(int u=0;u<2;u++){
    int ix=from+i*8+h*2+u;
    float a=ix<first||ix>=end?-INFINITY:scores[i].get(2*b+u)*rsqrtf(128.f);
    weights[i][2*b+u]=a;
    top=fmaxf(top,a);
   }
   }
   for(int d=2;d;d/=2)top=fmaxf(top,__shfl_xor_sync(~0u,top,d,4));
   // Earlier tiles may be fully masked for the last rows of a local CTA.
   float sum=0;
   #pragma unroll
   for(int i=0;i<N/8;i++)for(int u=0;u<2;u++){
    float& a=weights[i][2*b+u];
    a=top==-INFINITY?0.f:expf(a-top);
    sum+=a;
   }
   for(int d=2;d;d/=2)sum+=__shfl_xor_sync(~0u,sum,d,4);
   keep[b]=peak[b]==-INFINITY?0.f:expf(peak[b]-top);
   den[b]=den[b]*keep[b]+sum;
   peak[b]=top;
  }
  unsigned prob[N/16][4];
  #pragma unroll
  for(int j=0;j<N/16;j++)for(int i=0;i<4;i++){
   float* p=weights[2*j+i/2]+2*(i%2);
   prob[j][i]=pair93(p[0],p[1]);
  }
  #pragma unroll
  for(int i=0;i<16;i++){
   Frag145<Half> out{};
   #pragma unroll
   for(int j=0;j<N/16;j++)
    out.step(prob[j],reinterpret_cast<uint2*>(buf+S)[(i*(N/16)+j)*32+lane]);
   #pragma unroll
   for(int u=0;u<4;u++)acc[i][u]=acc[i][u]*keep[u/2]+out.get(u);
  }
  __syncthreads();
 }
 output145(acc,den,gate,offset,h,dst,sf,bad);
}

__global__ void att142(const float* q,const half* k,const half* v,
 const float* g,unsigned* dst,unsigned* sf,int* bad,int pos,bool local){
 int lane=threadIdx.x%32,r=lane/4,h=lane%4,row=blockIdx.x*8+threadIdx.x/32,kv=blockIdx.y;
 int end=pos+row+1,first=local?max(0,end-2048):0;
 int offset=row*A+(16*kv+r)*128;
 q+=offset;
 unsigned query[8][4];
 #pragma unroll
 for(int j=0;j<128;j+=16){

  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   query[j/16][t]=pair93(s[0],s[1]);
  }
 }

 float acc[16][4]={},peak[2]={-INFINITY,-INFINITY},den[2]={};
 extern __shared__ uint4 tile133[];
 int begin=pos+blockIdx.x*8;
 int lo=local?max(0,begin+1-2048):0;
 #pragma unroll 1
 for(int from=lo/128*128;from<begin+8;from+=128){
  int page=(from/128*2+kv)*2048;
  #pragma unroll
  for(int i=0;i<8;i++){
   int at=threadIdx.x+i*256;
   copy116(tile133+at,reinterpret_cast<const uint4*>(k)+page+at);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  #pragma unroll
  for(int i=0;i<8;i++){
   int at=threadIdx.x+i*256;
   copy116(tile133+2048+at,reinterpret_cast<const uint4*>(v)+page+at);
  }
  asm volatile("cp.async.commit_group;":::"memory");
  asm volatile("cp.async.wait_group 1;":::"memory");
  __syncthreads();
  {
 float keep[2],gain[2];
 auto keys116=reinterpret_cast<const uint2*>(tile133)+lane;
 auto vals116=reinterpret_cast<const uint2*>(tile133+2048)+lane;
 float scores[16][4]={};
 #pragma unroll
 for(int j=0;j<128;j+=16){
  auto& a=query[j/16];
  #pragma unroll
  for(int i=0;i<16;i++){
   auto b=keys116[(j/16*16+i)*32];
   mma93(scores[i],a,b.x,b.y);
  }
 }
 asm volatile("cp.async.wait_group 0;":::"memory");
 __syncthreads();
 if(from<end&&from+128>first){
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<16;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);

  float top=fmaxf(peak[b],mx);
  keep[b]=expf(peak[b]-top);
  gain[b]=expf(mx-top);
  den[b]=den[b]*keep[b]+gain[b]*sum;
  peak[b]=top;
 }
 unsigned weights[8][4];
 #pragma unroll
 for(int i=0;i<8;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<8;j++){
   auto b=vals116[(i*8+j)*32];
   mma93(out,weights[j],b.x,b.y);
  }

  #pragma unroll
  for(int t=0;t<4;t++)
   acc[i][t]=keep[t/2]*acc[i][t]+gain[t/2]*out[t];
 }
  }
  }
  __syncthreads();
 }
 output134(acc,den,g,offset,h,dst,sf,bad);
}
__global__ void pipe134(const float* q,const half* k,const half* v,
 const float* g,unsigned* dst,unsigned* sf,int* bad,int pos,bool local){
 int lane=threadIdx.x%32,r=lane/4,h=lane%4,row=blockIdx.x*8+threadIdx.x/32,kv=blockIdx.y;
 int end=pos+row+1,first=local?max(0,end-2048):0;
 int offset=row*A+(16*kv+r)*128;
 q+=offset;
 float acc[16][4]={},peak[2]={-INFINITY,-INFINITY},den[2]={};
 extern __shared__ uint4 tile133[];
 int begin=pos+blockIdx.x*8;
 int lo=local?max(0,begin+1-2048):0;
 int start=lo/64*64;
 fetch134(tile133,k,v,start,kv);
 #pragma unroll 1
 for(int from=start;from<begin+8;from+=64){
  int slot=(from-start)/64%2;
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(from+64<begin+8)fetch134(tile133+2048*(1-slot),k,v,from+64,kv);
  if(from<end&&from+64>first){
 float keep[2],gain[2];
 const uint4* keys=tile133+2048*slot;
 const uint4* vals=keys+1024;
 float scores[8][4]={};
 #pragma unroll 1
 for(int j=0;j<128;j+=16){
  unsigned a[4];
  #pragma unroll
  for(int t=0;t<4;t++){
   auto s=q+(t%2)*8*128+j+8*(t/2)+2*h;
   a[t]=pair93(s[0],s[1]);
  }
  #pragma unroll
  for(int i=0;i<8;i++){
   auto b=matrix134(keys+(j/16*8+i)*16);
   mma93(scores[i],a,b.x,b.y);
  }
 }
 #pragma unroll
 for(int b=0;b<2;b++){
  float mx=-INFINITY;
  #pragma unroll
  for(int i=0;i<8;i++)for(int u=0;u<2;u++){
   int ix=from+i*8+2*h+u;
   auto& a=scores[i][b*2+u];
   a=ix<first||ix>=end?-INFINITY:a*rsqrtf(128.f);
   mx=fmaxf(mx,a);
  }
  for(int d=2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,4));
  float sum=0;
  #pragma unroll
  for(int i=0;i<8;i++)for(int u=0;u<2;u++){
   auto& a=scores[i][b*2+u];a=expf(a-mx);sum+=a;
  }
  for(int d=2;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d,4);

  float top=fmaxf(peak[b],mx);
  keep[b]=expf(peak[b]-top);
  gain[b]=expf(mx-top);
  den[b]=den[b]*keep[b]+gain[b]*sum;
  peak[b]=top;
 }
 unsigned weights[4][4];
 #pragma unroll
 for(int i=0;i<4;i++)for(int j=0;j<4;j++){
  auto s=scores[2*i+j/2]+2*(j%2);
  weights[i][j]=pair93(s[0],s[1]);
 }
 #pragma unroll
 for(int i=0;i<16;i++){
  float out[4]={};
  #pragma unroll
  for(int j=0;j<4;j++){
   auto b=matrix134(vals+(i*4+j)*16);
   mma93(out,weights[j],b.x,b.y);
  }

  #pragma unroll
  for(int t=0;t<4;t++)
   acc[i][t]=keep[t/2]*acc[i][t]+gain[t/2]*out[t];
 }
  }
 }
 output134(acc,den,g,offset,h,dst,sf,bad);
}
__global__ void pairAct132(const half* src,unsigned* dst,unsigned* sf,int* bad){
 constexpr int k=F;
 const half* up=src+F;
 int row=blockIdx.y,col=blockIdx.x*256+threadIdx.x;
 int i=row*k+col;
 float z=__half2float(src[i+row*F]),w=__half2float(up[i+row*F]);
 if(!isfinite(z)||!isfinite(w))atomicExch(bad,1);
 float v=z*w/(1.f+expf(-z)),m=fabsf(v);
 for(int d=8;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,16));
 if(!isfinite(v)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 Block103& tile=reinterpret_cast<Block103*>(dst)[row/16*(F/64)+col/64];
 if(!(col%16)){
  if(gridDim.y==4096)tile.s[4*(row%16)+col%64/16]=a;
  else reinterpret_cast<Byte*>(sf)[sf125(row,col/64,k/64)*4+col%64/16]=a;
 }
 unsigned bits=__nv_cvt_float_to_fp4(scale?v/scale:0.f,__NV_E2M1,cudaRoundNearest);
 for(int d=1;d<8;d*=2)bits|=__shfl_down_sync(~0u,bits,d,8)<<(4*d);
 if(!(col%8)){
  if(gridDim.y==4096){
   int lane=4*(row%8)+(col%32)/8;
   reinterpret_cast<unsigned*>(tile.v)[4*lane+(row%16)/8+2*((col%64)/32)]=bits;
  }else dst[i/8]=bits;
 }
}
#include "perf152_pair.cuh"
#include "perf156_ops.cuh"
__global__ void pairAct149(const half* src,unsigned* dst,unsigned* sf,int* bad){
 constexpr int k=F;
 const half* up=src+F;
 int row=blockIdx.y,col=blockIdx.x*256+threadIdx.x;
 int i=row*k+col;
 float z=__half2float(src[i+row*F]),w=__half2float(up[i+row*F]);
 if(!isfinite(z)||!isfinite(w))atomicExch(bad,1);
 float v=z*w/(1.f+expf(-z)),m=fabsf(v);
 for(int d=8;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,16));
 if(!isfinite(v)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 Block103& tile=reinterpret_cast<Block103*>(dst)[row/16*(F/64)+col/64];
 if(!(col%16)){
  if(false)tile.s[4*(row%16)+col%64/16]=a;
  else reinterpret_cast<Byte*>(sf)[sf125(row,col/64,k/64)*4+col%64/16]=a;
 }
 unsigned bits=__nv_cvt_float_to_fp4(scale?v/scale:0.f,__NV_E2M1,cudaRoundNearest);
 for(int d=1;d<8;d*=2)bits|=__shfl_down_sync(~0u,bits,d,8)<<(4*d);
 if(!(col%8)){
  if(false){
   int lane=4*(row%8)+(col%32)/8;
   reinterpret_cast<unsigned*>(tile.v)[4*lane+(row%16)/8+2*((col%64)/32)]=bits;
  }else dst[i/8]=bits;
 }
}

#include "perf132_dual132.cuh"
// Each packed page has eight warps of OMMA fragments, followed by the scales.
// The Gate and Up fragments for a 16-channel output group are adjacent.
struct alignas(16) Page143 { uint4 frag[8][32]; Byte scale[8][16]; };
static_assert(sizeof(Page143)==4224 && F%192==0 && H%64==0);
static_assert(sizeof(Page143)*(F/64)*(H/64)<=4096ull*3*A*sizeof(float));
__global__ void expand143(const Tile108* gate,const Tile108* up,Page143* dst){
 int warp=threadIdx.x/32,t=threadIdx.x%32;
 int index=(blockIdx.x*4+warp/2)*(H/64)+blockIdx.y;
 auto& p=(warp%2?up:gate)[index];
 auto& d=dst[blockIdx.x*(H/64)+blockIdx.y];
 unsigned m=p.mag[t],u=p.mag[t+32],v=p.sign[t];
 d.frag[warp][t]=make_uint4(unpack108(m,v),unpack108(m>>2,v>>1),unpack108(u,v>>2),unpack108(u>>2,v>>3));
 if(t<16)d.scale[warp][t]=p.scale[t];
}
template<int G> struct Batch143 {Page143 p[G];Block103 x[8];};
template<int G>
__device__ __forceinline__ void load143(Batch143<G>* dst,const Page143* pages,const Block103* x,int c){
 int t=threadIdx.x;
 #pragma unroll
 for(int i=0;i<G;i++){
  auto from=reinterpret_cast<const uint4*>(pages+i*(H/64)+c);
  auto to=reinterpret_cast<uint4*>(dst->p+i);
  copy116(to+t,from+t);
  if(t<8)copy116(to+256+t,from+256+t);
 }
 #pragma unroll
 for(int i=0;i<2;i++){
  int j=t+256*i;
  if(j<288)copy116(reinterpret_cast<uint4*>(dst->x)+j,
    reinterpret_cast<const uint4*>(x+(j/36)*2*(H/64)+c)+j%36);
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
template<int G,bool Broadcast>
__global__ void dual143(const Page143* pages,const Block103* x,Block103* packed,int* bad){
 __shared__ Batch143<G> buf[3];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%4),row=4*(warp/4);
 constexpr int chunks=H/64;
 float sums[G][2][4][8]={};
 pages+=blockIdx.x*G*chunks;
 x+=blockIdx.y*16*chunks;
 load143(buf,pages,x,0);
 load143(buf+1,pages,x,1);
 #pragma unroll 1
 for(int c=0;c<chunks;c++){
  if(c+1<chunks)asm volatile("cp.async.wait_group 1;":::"memory");else asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+2<chunks)load143(buf+((c+2)%3),pages,x,c+2);
  auto& s=buf[c%3];
  #pragma unroll
  for(int z=0;z<G;z++){
   auto& page=s.p[z];
   #pragma unroll
   for(int j=0;j<2;j++){
    auto a=page.frag[col+j][lane];
    unsigned sw;
    if constexpr(Broadcast){
     unsigned q=lane<16?page.scale[col+j][lane]*0x01010101u:0;
     sw=__shfl_sync(~0u,q,r+8*(h==1));
    }else sw=page.scale[col+j][r+8*(h==1)]*0x01010101u;
    #pragma unroll
    for(int i=0;i<4;i++){
     auto& p=s.x[row+i];
     auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
     mac103(sums[z][j][i],a,b.x,b.z,sw,sb[r]);
     mac103(sums[z][j][i]+4,a,b.y,b.w,sw,sb[r+8]);
    }
   }
  }
 }
 #pragma unroll
 for(int group=0;group<G;group++){
  auto& acc=sums[group];
    #pragma unroll
  for(int i=0;i<4;i++){
   float gate[8],val[8];
   #pragma unroll
   for(int t=0;t<8;t++){
    gate[t]=__half2float(__float2half_rn(acc[0][i][t]/128.f));
    float u=__half2float(__float2half_rn(acc[1][i][t]/128.f));
    val[t]=gate[t]*u/(1.f+expf(-gate[t]));
    if(!isfinite(val[t])||fabsf(val[t])>2688.f)atomicExch(bad,1);
   }
   Block103& p=packed[(blockIdx.y*8+row+i)*(F/64)+blockIdx.x*G+group];
   #pragma unroll
   for(int t=0;t<4;t++){
    int j=4*(t/2)+t%2,y=8*(t/2)+2*h+t%2,z=col/2;
    float m=fmaxf(fabsf(val[j]),fabsf(val[j+2]));
    for(int d=16;d>=4;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d));
    Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
    if(!a&&m>0)a=1;
    float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
    if(!r)p.s[4*y+z]=a;
    #pragma unroll
    for(int b=0;b<2;b++){
     unsigned bits=__nv_cvt_float_to_fp4(scale?val[j+2*b]/scale:0.f,__NV_E2M1,cudaRoundNearest);
     for(int d=4;d<=16;d*=2)bits|=__shfl_down_sync(~0u,bits,d)<<d;
     if(!r)reinterpret_cast<unsigned*>(p.v)[4*(4*(y%8)+2*(z%2)+b)+y/8+2*(z/2)]=bits;
    }
   }
  }
 }
}

// One CTA handles 256 tokens and eight 16-channel tiles. In Dual mode
// adjacent tiles are Gate and Up for the same 16 channels.
struct alignas(16) Stage142 {Tile108 w[8]; Block103 x[16];};
template<bool Dual>
__device__ __forceinline__ void fetch142(Stage142* s,const Tile108* w,const Tile108* up,
                                        const Block103* x,int chunks,int c){
 int t=threadIdx.x;
 if(t<200){
  int j=t/25;
  const Tile108* p=Dual&&j%2?up:w;
  copy116(reinterpret_cast<uint4*>(s->w)+t,
          reinterpret_cast<const uint4*>(p+(Dual?j/2:j)*chunks+c)+t%25);
 }
 #pragma unroll
 for(int i=0;i<3;i++){
  int j=t+i*256;
  if(j<576)copy116(reinterpret_cast<uint4*>(s->x)+j,
    reinterpret_cast<const uint4*>(x+(j/36)*(Dual?2:1)*chunks+c)+j%36);
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
template<bool Dual>
__global__ void pipe142(const Tile108* w,const Tile108* up,const Block103* x,
                        Block103* packed,float* out,int* bad){
 __shared__ Stage142 buf[2];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%4),row=8*(warp/4);
 constexpr int chunks=(Dual?H:F)/64;
 float acc[2][8][8]={};
 w+=blockIdx.x*(Dual?4:8)*chunks;
 if constexpr(Dual)up+=blockIdx.x*4*chunks;
 x+=blockIdx.y*(Dual?32:8)*chunks;
 fetch142<Dual>(buf,w,up,x,chunks,0);
 #pragma unroll 1
 for(int c=0;c<chunks;c++){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+1<chunks)fetch142<Dual>(buf+((c+1)&1),w,up,x,chunks,c+1);
  auto& s=buf[c&1];
  uint4 a[2];unsigned sw[2];
  #pragma unroll
  for(int j=0;j<2;j++){
   auto& p=s.w[col+j];
   unsigned m=p.mag[lane],u=p.mag[lane+32],v=p.sign[lane];
   a[j]=make_uint4(unpack108(m,v),unpack108(m>>2,v>>1),unpack108(u,v>>2),unpack108(u>>2,v>>3));
   sw[j]=p.scale[r+8*(h==1)]*0x01010101u;
  }
  #pragma unroll
  for(int i=0;i<8;i++){
   auto& p=s.x[row+i];
   auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
   #pragma unroll
   for(int j=0;j<2;j++){
    mac103(acc[j][i],a[j],b.x,b.z,sw[j],sb[r]);
    mac103(acc[j][i]+4,a[j],b.y,b.w,sw[j],sb[r+8]);
   }
  }
 }
 static_assert(Dual);
 {
  #pragma unroll
  // Eight lanes spaced four apart share two groups of eight channels.
  for(int i=0;i<8;i++){
   float gate[8],val[8];
   #pragma unroll
   for(int t=0;t<8;t++){
    gate[t]=__half2float(__float2half_rn(acc[0][i][t]/128.f));
    float u=__half2float(__float2half_rn(acc[1][i][t]/128.f));
    val[t]=gate[t]*u/(1.f+expf(-gate[t]));
    if(!isfinite(val[t])||fabsf(val[t])>2688.f)atomicExch(bad,1);
   }
   Block103& p=packed[(blockIdx.y*16+row+i)*(F/64)+blockIdx.x];
   #pragma unroll
   for(int t=0;t<4;t++){
    int j=4*(t/2)+t%2,y=8*(t/2)+2*h+t%2,z=col/2;
    float m=fmaxf(fabsf(val[j]),fabsf(val[j+2]));
    for(int d=16;d>=4;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d));
    Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
    if(!a&&m>0)a=1;
    float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
    if(!r)p.s[4*y+z]=a;
    #pragma unroll
    for(int b=0;b<2;b++){
     unsigned bits=__nv_cvt_float_to_fp4(scale?val[j+2*b]/scale:0.f,__NV_E2M1,cudaRoundNearest);
     for(int d=4;d<=16;d*=2)bits|=__shfl_down_sync(~0u,bits,d)<<d;
     if(!r)reinterpret_cast<unsigned*>(p.v)[4*(4*(y%8)+2*(z%2)+b)+y/8+2*(z/2)]=bits;
    }
   }
  }
 }
}
template<bool Dual>
__global__ void down147(const Tile108* w,const Tile108* up,const Block103* x,
                        Block103* packed,float* out,int* bad){
 __shared__ Stage132 buf[3];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%4),row=4*(warp/4);
 constexpr int chunks=(Dual?H:F)/64;
 float acc[2][4][8]={};
 w+=blockIdx.x*(Dual?4:8)*chunks;
 if constexpr(Dual)up+=blockIdx.x*4*chunks;
 x+=blockIdx.y*(Dual?16:8)*chunks;
 fetch132<Dual>(buf,w,up,x,chunks,0);
 fetch132<Dual>(buf+1,w,up,x,chunks,1);
 #pragma unroll 1
 for(int c=0;c<chunks;c++){
  if(c+1<chunks)asm volatile("cp.async.wait_group 1;":::"memory");else asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+2<chunks)fetch132<Dual>(buf+((c+2)%3),w,up,x,chunks,c+2);
  auto& s=buf[c%3];
  uint4 a[2];unsigned sw[2];
  #pragma unroll
  for(int j=0;j<2;j++){
   auto& p=s.w[col+j];
   unsigned m=p.mag[lane],u=p.mag[lane+32],v=p.sign[lane];
   a[j]=make_uint4(unpack108(m,v),unpack108(m>>2,v>>1),unpack108(u,v>>2),unpack108(u>>2,v>>3));
   sw[j]=p.scale[r+8*(h==1)]*0x01010101u;
  }
  #pragma unroll
  for(int i=0;i<4;i++){
   auto& p=s.x[row+i];
   auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
   #pragma unroll
   for(int j=0;j<2;j++){
    mac103(acc[j][i],a[j],b.x,b.z,sw[j],sb[r]);
    mac103(acc[j][i]+4,a[j],b.y,b.w,sw[j],sb[r+8]);
   }
  }
 }

 static_assert(!Dual);
 __shared__ float perm[8][8][33];
 #pragma unroll
 for(int i=0;i<4;i++)for(int b=0;b<2;b++){
  #pragma unroll
  for(int j=0;j<2;j++)for(int t=0;t<4;t++)
   perm[warp][2*h+(t&1)][16*j+r+8*(t/2)]=acc[j][i][4*b+t]/128.f;
  __syncwarp();
  #pragma unroll
  for(int y=0;y<8;y++)
   out[(blockIdx.y*128+(row+i)*16+8*b+y)*H+blockIdx.x*128+16*col+lane]=perm[warp][y][lane];
  __syncwarp();
 }
}
template<bool Dual>
__global__ void store142(const Tile108* w,const Tile108* up,const Block103* x,
                        Block103* packed,float* out,int* bad){
 __shared__ Stage132 buf[2];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%4),row=4*(warp/4);
 constexpr int chunks=(Dual?H:F)/64;
 float acc[2][4][8]={};
 w+=blockIdx.x*(Dual?4:8)*chunks;
 if constexpr(Dual)up+=blockIdx.x*4*chunks;
 x+=blockIdx.y*(Dual?16:8)*chunks;
 fetch132<Dual>(buf,w,up,x,chunks,0);
 #pragma unroll 1
 for(int c=0;c<chunks;c++){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+1<chunks)fetch132<Dual>(buf+((c+1)&1),w,up,x,chunks,c+1);
  auto& s=buf[c&1];
  uint4 a[2];unsigned sw[2];
  #pragma unroll
  for(int j=0;j<2;j++){
   auto& p=s.w[col+j];
   unsigned m=p.mag[lane],u=p.mag[lane+32],v=p.sign[lane];
   a[j]=make_uint4(unpack108(m,v),unpack108(m>>2,v>>1),unpack108(u,v>>2),unpack108(u>>2,v>>3));
   sw[j]=p.scale[r+8*(h==1)]*0x01010101u;
  }
  #pragma unroll
  for(int i=0;i<4;i++){
   auto& p=s.x[row+i];
   auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
   #pragma unroll
   for(int j=0;j<2;j++){
    mac103(acc[j][i],a[j],b.x,b.z,sw[j],sb[r]);
    mac103(acc[j][i]+4,a[j],b.y,b.w,sw[j],sb[r+8]);
   }
  }
 }

 static_assert(!Dual);
 __shared__ float perm[8][8][33];
 #pragma unroll
 for(int i=0;i<4;i++)for(int b=0;b<2;b++){
  #pragma unroll
  for(int j=0;j<2;j++)for(int t=0;t<4;t++)
   perm[warp][2*h+(t&1)][16*j+r+8*(t/2)]=acc[j][i][4*b+t]/128.f;
  __syncwarp();
  #pragma unroll
  for(int y=0;y<8;y++)
   out[(blockIdx.y*128+(row+i)*16+8*b+y)*H+blockIdx.x*128+16*col+lane]=perm[warp][y][lane];
  __syncwarp();
 }
}
template<bool Dual>
__global__ void group152(const Tile108* w,const Tile108* up,const Block103* x,
                        Block103* packed,float* out,int* bad){
 static_assert(H==52*128);
 int first=blockIdx.x/256*8,local=blockIdx.x%256;
 int gx=first+(first==48?local%4:local%8);
 int gy=first==48?local/4:local/8;

 __shared__ Stage132 buf[2];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%4),row=4*(warp/4);
 constexpr int chunks=(Dual?H:F)/64;
 float acc[2][4][8]={};
 w+=gx*(Dual?4:8)*chunks;
 if constexpr(Dual)up+=gx*4*chunks;
 x+=gy*(Dual?16:8)*chunks;
 fetch132<Dual>(buf,w,up,x,chunks,0);
 #pragma unroll 1
 for(int c=0;c<chunks;c++){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+1<chunks)fetch132<Dual>(buf+((c+1)&1),w,up,x,chunks,c+1);
  auto& s=buf[c&1];
  uint4 a[2];unsigned sw[2];
  #pragma unroll
  for(int j=0;j<2;j++){
   auto& p=s.w[col+j];
   unsigned m=p.mag[lane],u=p.mag[lane+32],v=p.sign[lane];
   a[j]=make_uint4(unpack108(m,v),unpack108(m>>2,v>>1),unpack108(u,v>>2),unpack108(u>>2,v>>3));
   sw[j]=p.scale[r+8*(h==1)]*0x01010101u;
  }
  #pragma unroll
  for(int i=0;i<4;i++){
   auto& p=s.x[row+i];
   auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
   #pragma unroll
   for(int j=0;j<2;j++){
    mac103(acc[j][i],a[j],b.x,b.z,sw[j],sb[r]);
    mac103(acc[j][i]+4,a[j],b.y,b.w,sw[j],sb[r+8]);
   }
  }
 }

 static_assert(!Dual);
 __shared__ float perm[8][8][33];
 #pragma unroll
 for(int i=0;i<4;i++)for(int b=0;b<2;b++){
  #pragma unroll
  for(int j=0;j<2;j++)for(int t=0;t<4;t++)
   perm[warp][2*h+(t&1)][16*j+r+8*(t/2)]=acc[j][i][4*b+t]/128.f;
  __syncwarp();
  #pragma unroll
  for(int y=0;y<8;y++)
   out[(gy*128+(row+i)*16+8*b+y)*H+gx*128+16*col+lane]=perm[warp][y][lane];
  __syncwarp();
 }
}

// Keep the 256-lane reduction tree from rms. The second reduction consumes
// the updated residual before it leaves the CTA.
__device__ __forceinline__ float reduce133(float v,float* sm,float eps){
 int i=threadIdx.x;
 sm[i]=v;
 for(int d=128;d;d/=2){__syncthreads();if(i<d)sm[i]+=sm[i+d];}
 __syncthreads();
 float inv=rsqrtf(sm[0]/H+eps);
 __syncthreads();
 return inv;
}
__global__ void norm133(float* x,const float* b,float* a,const float* post,const float* pre){
 int t=threadIdx.x,base=blockIdx.x*H;
 __shared__ float sm[256];
 float v[H/256],sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  v[i]=b[base+t+256*i];sum+=v[i]*v[i];
 }
 float inv=reduce133(sum,sm,1.e-8f);
 sum=0;
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  v[i]=x[base+j]+v[i]*inv*post[j];
  x[base+j]=v[i];sum+=v[i]*v[i];
 }
 inv=reduce133(sum,sm,1.e-5f);
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+256*i;
  a[base+j]=v[i]*inv*pre[j];
 }
}
// Q and K normalization, optional rotation and persistent K/V store.
__global__ void kv133(float* q,const float* k,const float* v,half* kr,half* vr,
                     const float* qs,const float* ks,int pos,bool local,int* bad){
 int t=threadIdx.x,r=blockIdx.y,h=blockIdx.x;
 bool key=h>=32;
 int off=key?r*K+(h-32)*128:r*A+h*128;
 const float* src=(key?k:q)+off;
 const float* s=key?ks:qs;
 __shared__ float sm[128];
 float x=src[2*t],z=src[2*t+1];
 sm[2*t]=x*x;sm[2*t+1]=z*z;
 for(int d=64;d;d/=2){__syncthreads();if(t<d)sm[t]+=sm[t+d];}
 __syncthreads();
 float inv=rsqrtf(sm[0]/128+1.e-5f);
 x=x*inv*s[2*t];z=z*inv*s[2*t+1];
 if(local){
  float sn,cs;sincosf((pos+r)*powf(500000.f,-float(t)/64),&sn,&cs);
  float prev=x;x=x*cs-z*sn;z=z*cs+prev*sn;
 }
 if(key){
  int d=slot140(pos+r,local)*K+(h-32)*128+2*t;
  kr[d]=half140(x,bad);kr[d+1]=half140(z,bad);
  vr[d]=half140(v[off+2*t],bad);vr[d+1]=half140(v[off+2*t+1],bad);
 }else{q[off+2*t]=x;q[off+2*t+1]=z;}
}
// Each group of 8 lanes maps 16 source coefficients to 2 FP4 words.
template<int T,int N,int S>
__global__ void bytes145(const Byte* w,const Books* lut,unsigned* dst,unsigned* sf,int k,int* bad){
 int row=blockIdx.x,c=blockIdx.y,t=threadIdx.x,j=t*2;
 size_t group=(size_t(row/16)*(k/256)+c)*16+row%16;
 const Byte* p=w+(group*(256/N)+j/N)*S;
 float2 v=unpack94<T>(p,j%N,*lut);
 v.x*=128.f;v.y*=128.f;
 float m=fmaxf(fabsf(v.x),fabsf(v.y));
 for(int d=4;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,8));
 if(!isfinite(v.x)||!isfinite(v.y)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 if(!(t%8))reinterpret_cast<Byte*>(sf)[sf125(row,4*c+j/64,k/64)*4+j%64/16]=a;
 unsigned lo=__nv_cvt_float_to_fp4(scale?v.x/scale:0.f,__NV_E2M1,cudaRoundNearest);
 unsigned hi=__nv_cvt_float_to_fp4(scale?v.y/scale:0.f,__NV_E2M1,cudaRoundNearest);
 unsigned bits=lo|(hi<<4);

 reinterpret_cast<Byte*>(dst)[row*(k/2)+128*c+t]=Byte(bits);
}
template<int T,int N,int S>
__global__ void weights133(const Byte* w,const Books* lut,unsigned* dst,unsigned* sf,int k,int* bad){
 int row=blockIdx.x,c=blockIdx.y,t=threadIdx.x,j=t*2;
 size_t group=(size_t(row/16)*(k/256)+c)*16+row%16;
 const Byte* p=w+(group*(256/N)+j/N)*S;
 float2 v=unpack94<T>(p,j%N,*lut);
 v.x*=128.f;v.y*=128.f;
 float m=fmaxf(fabsf(v.x),fabsf(v.y));
 for(int d=4;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,8));
 if(!isfinite(v.x)||!isfinite(v.y)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 if(!(t%8))reinterpret_cast<Byte*>(sf)[sf125(row,4*c+j/64,k/64)*4+j%64/16]=a;
 unsigned lo=__nv_cvt_float_to_fp4(scale?v.x/scale:0.f,__NV_E2M1,cudaRoundNearest);
 unsigned hi=__nv_cvt_float_to_fp4(scale?v.y/scale:0.f,__NV_E2M1,cudaRoundNearest);
 unsigned bits=lo|(hi<<4);
 for(int d=1;d<4;d*=2)bits|=__shfl_down_sync(~0u,bits,d,4)<<(8*d);
 if(!(t%4))dst[row*(k/8)+32*c+t/4]=bits;
}
template<int T,int N,int S>
__global__ void weights153(const Byte* w,const Books* lut,unsigned* dst,unsigned* sf,int k,int* bad){
 int row=blockIdx.x,c=blockIdx.y,t=threadIdx.x,j=t*2;
 size_t group=(size_t(row/16)*(k/256)+c)*16+row%16;
 const Byte* p=w+(group*(256/N)+j/N)*S;
 float2 v=unpack94<T>(p,j%N,*lut);
 v.x*=128.f;v.y*=128.f;
 float m=fmaxf(fabsf(v.x),fabsf(v.y));
 for(int d=4;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,8));
 if(!isfinite(v.x)||!isfinite(v.y)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 if(!(t%8))reinterpret_cast<Byte*>(sf)[sf125(row,4*c+j/64,k/64)*4+j%64/16]=a;
 unsigned bits=__nv_cvt_float2_to_fp4x2(make_float2(scale?v.x/scale:0.f,scale?v.y/scale:0.f),__NV_E2M1,cudaRoundNearest);
 for(int d=1;d<4;d*=2)bits|=__shfl_down_sync(~0u,bits,d,4)<<(8*d);
 if(!(t%4))dst[row*(k/8)+32*c+t/4]=bits;
}

__global__ void reuse135(const Tile108* w,const Block103* x,float* out,int n,int k){
 int t=threadIdx.x,warp=t/32,lane=t%32,r=lane/4,h=lane%4;
 __shared__ float sums[2][4][8][32];
 float z[2][8]={};
 w+=blockIdx.x*2*(k/64);
 #pragma unroll 2
 for(int c=warp;c<k/64;c+=4){
  uint4 b[2];unsigned sb[2][2];
  #pragma unroll
  for(int j=0;j<2;j++){
   auto p=x+c+j*(k/64);
   b[j]=p->v[lane];
   auto s=reinterpret_cast<const unsigned*>(p->s);
   sb[j][0]=s[r];sb[j][1]=s[r+8];
  }
  #pragma unroll
  for(int i=0;i<2;i++){
   auto p=w+c+i*(k/64);
   unsigned lo=p->mag[lane],hi=p->mag[lane+32],sg=p->sign[lane];
   uint4 a=make_uint4(unpack108(lo,sg),unpack108(lo>>2,sg>>1),unpack108(hi,sg>>2),unpack108(hi>>2,sg>>3));
   unsigned sa=p->scale[r+8*(h==1)]*0x01010101u;
   #pragma unroll
   for(int j=0;j<2;j++){
    mac103(z[i],a,b[j].x,b[j].z,sa,sb[j][0]);
    mac103(z[i]+4,a,b[j].y,b[j].w,sa,sb[j][1]);
   }
  }
 }
 #pragma unroll
 for(int j=0;j<2;j++)for(int i=0;i<8;i++)sums[j][warp][i][lane]=z[j][i];
 __syncthreads();
 #pragma unroll
 for(int q=0;q<2;q++)for(int j=warp;j<8;j+=4){
  float v=0;
  for(int i=0;i<4;i++)v+=sums[q][i][j][lane];
  out[(8*(j/4)+2*h+(j&1))*n+32*blockIdx.x+16*q+r+8*((j/2)&1)]=v/128.f;
 }
}



__global__ void tap149(const float* x,half* out,int layer,int* bad){
 int j=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
 float v=x[r*H+j];
 if(!(fabsf(v)<=65504.f))atomicExch(bad,1);
 out[(r*5+layer)*H+j]=__float2half_rn(v);
}
struct Session {
 int mode149=3,experiment152=3,mask153=11,opt156=0,unique153=0;

 Plan125 split143[2]; int mask142=6,features145=3,ff147=0;
 unsigned *weights147=nullptr,*scales147=nullptr;
 Plan125 plan147; cudaStream_t aux147{};cudaEvent_t start147{},done147{}; Plan125 qg145; Plan126 kv145; int high141=0; int choice132=1,variant133=0,prompt133=0; bool tap133=true; Plan125 proj133[2];
 uint4* tap129=nullptr;
 int channels123=0,arm126=0; Lt126 lt126; FF127 ff127; Lt125 nv128; int arm127=0; bool prefill127=false;
 cublasHandle_t blas122=nullptr;
 half *matrix122=nullptr,*source122=nullptr;

 bool tracePrompt=false;
 int mode118=0;
 int mode116=0;
 int mode115=0,limit115=64;
 int fast114=0;
 half *kp114=nullptr,*vp114=nullptr;
 Partial114* sums114=nullptr;
int arm112=0,converted112=0;
 Block103* in112=nullptr;
 float* pad112=nullptr;
 void replace112(Tensor& t,int k,int n,bool dense){
  require(k%256==0&&n%16==0&&t.type>0&&t.type<=Q8_0);
  size_t idx=allocations.size()-1;
  require(allocations[idx]==t.p);
  int blocks=k*n/1024;
  Tensor dst{};
  if(dense){
   auto p=alloc<Block103>(blocks);
   encodeDense112<<<blocks,1024,0,stream>>>(t.p,books,p,k,bad,t.type);
   dst={reinterpret_cast<const Byte*>(p),blocks*sizeof(Block103),113};
  }else{
   auto p=alloc<Tile108>(blocks);
   encode112<<<blocks,512,0,stream>>>(t.p,books,p,k,bad,t.type);
   dst={reinterpret_cast<const Byte*>(p),blocks*sizeof(Tile108),112};
  }
  sync();
  check(cudaFree(allocations[idx]));
  allocations[idx]=allocations.back();allocations.pop_back();
  t=dst;converted112++;
 }
 void compute112(Tensor t,const float* src,float* dst,int k,int n,int rows,bool reuse){
  require(k<=F&&rows>0&&rows<=limit115);
  if(prefill127&&t.type==112&&(rows==1024||rows==4096)){
   if(!reuse)direct129<<<dim3(k/256,rows),256,0,stream>>>(src,nv128.x,nv128.sx,k,bad);
   nv128.run(reinterpret_cast<const Tile108*>(t.p),dst,k,n,rows,stream);
   return;
  }
  if(rows>128&&!channels123){
   require(rows%128==0&&t.type==112);
   for(int j=0;j<rows;j+=128)
    compute112(t,src+j*k,dst+j*n,k,n,128,reuse);
   return;
  }
  if(rows>=128&&t.type==112){
   if(!reuse){
    pack115<0><<<dim3(k/64,rows/16),1024,0,stream>>>(nullptr,nullptr,src,in112,k,bad);
    rem115<<<dim3(k/64,rows/16),1024,0,stream>>>(src,in112,k,bad);
   }
   auto w115=reinterpret_cast<const Tile108*>(t.p);
   if(channels123){
    require(rows%128==0&&n%256==0);
#define GRID123(C) case C: pipe123<C><<<dim3(n/C,rows/128),2*C,0,stream>>>(w115,in112,dst,n,k);break;
    switch(channels123){
     GRID123(64) GRID123(128) GRID123(256)
     default:throw std::runtime_error("FFN grid");
    }
#undef GRID123
   }else if(mode116&1){
    require(rows==128&&n%64==0);
    pipe116<<<n/64,128,0,stream>>>(w115,in112,dst,n,k);
   }else if(rows==256)ff115<16><<<n/16,128,0,stream>>>(w115,in112,dst,n,k);
   else ff115<8><<<n/16,128,0,stream>>>(w115,in112,dst,n,k);
   return;
  }
  if((fast114&1)&&rows==64&&t.type==112){
   if(!reuse){
    for(int j=0;j<4;j++){
     auto p=in112+2*j*(k/64);
     auto v=src+j*16*k;
     convert103<0><<<k/64,1024,0,stream>>>(nullptr,nullptr,v,p,k,bad);
     residual108<<<k/64,1024,0,stream>>>(v,p,k,bad);
    }
   }
   ff114<<<n/16,128,0,stream>>>(reinterpret_cast<const Tile108*>(t.p),in112,dst,n,k);
   return;
  }
  for(int i=0;i<rows;i+=16){
   auto input=src+i*k;
   if(rows-i<16){
    check(cudaMemsetAsync(pad112,0,16*k*sizeof(float),stream));
    check(cudaMemcpyAsync(pad112,input,(rows-i)*k*sizeof(float),cudaMemcpyDeviceToDevice,stream));
    input=pad112;
   }
   if(!reuse||rows>16){
    convert103<0><<<k/64,1024,0,stream>>>(nullptr,nullptr,input,in112,k,bad);
    residual108<<<k/64,1024,0,stream>>>(input,in112,k,bad);
   }
   if(rows==16&&t.type==112)
    reuse135<<<n/32,128,0,stream>>>(reinterpret_cast<const Tile108*>(t.p),in112,dst+i*n,n,k);
   else if(t.type==112)product108<2><<<n/16,128,0,stream>>>(reinterpret_cast<const Tile108*>(t.p),in112,dst+i*n,n,k);
   else dense112<<<n/16,128,0,stream>>>(reinterpret_cast<const Block103*>(t.p),in112,dst+i*n,n,k);
  }
 }

 int flags107=0;bool perm107=false;
 std::vector<void*> allocations;
 Books* books;
 Tensor w[730];
 float *x,*a,*b,*q,*g,*y,*f,*u,*scores,*draftTmp; half *keys,*vals;
 __nv_bfloat16* embed;
 int pos=0;
 ~Session(){if(stream)cudaStreamSynchronize(stream);if(aux147){cudaStreamSynchronize(aux147);cudaStreamDestroy(aux147);}
 if(start147)cudaEventDestroy(start147);
 if(done147)cudaEventDestroy(done147);
 if(blas122)cublasDestroy(blas122);if(graph)cudaGraphExecDestroy(graph);if(stream)cudaStreamDestroy(stream);for(void* p:allocations)cudaFree(p);}
 template<class T> T* alloc(size_t n,const void* host=nullptr){
  T* p=nullptr;check(cudaMalloc(&p,n*sizeof(T)));allocations.push_back(p);
  if(host)check(cudaMemcpy(p,host,n*sizeof(T),cudaMemcpyHostToDevice));
  return p;
 }
Byte* upload94(Tensor src,int k,int n){
  if(src.type==F32 || src.type==14)return alloc<Byte>(src.bytes,src.p);
  require(n>0 && n%16==0 && k>0 && k%256==0);
  int chunks=k/256,stride=0;
  switch(src.type){
#define WIDTH(T,N,S) case T:stride=256/N*S;break;
   FORMATS(WIDTH)
#undef WIDTH
   default:throw std::runtime_error("unknown packed type");
  }
  size_t unit=size_t(chunks)*16*stride;
  require(unit*(n/16)==src.bytes);
  Byte* dst=alloc<Byte>(src.bytes);
  // Use at most 16 MiB of host staging. No duplicate matrix on device.
  int batch=std::min(n/16,int((16u<<20)/unit));
  require(batch>0);
  std::vector<Byte> buf(unit*batch);
  for(int g=0;g<n/16;g+=batch){
   int m=std::min(batch,n/16-g);
   transpose94(buf.data(),src.p+unit*g,m,chunks,stride);
   check(cudaMemcpy(dst+unit*g,buf.data(),unit*m,cudaMemcpyHostToDevice));
  }
  return dst;
 }
 void init(const Tensor* src,const Books* lut){
  int count=0;check(cudaGetDeviceCount(&count));require(count==1);
  cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
  require(std::string(prop.name).find("5060 Ti")!=std::string::npos);
  allocations.reserve(900);
  position=alloc<int>(1);bad=alloc<int>(1);
  check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  check(cudaMemsetAsync(bad,0,4,stream));
  if(arm112){
   in112=alloc<Block103>(128/8*F/64);
   if(fast114&2){
    kp114=alloc<half>(K*CTX);vp114=alloc<half>(K*CTX);
    sums114=alloc<Partial114>(16*32*Max114);
    if(limit115>128){
     if(arm126){
      int elements=arm127?H*F:H*A;
      constexpr size_t packedH=4096/8*(H/64)*sizeof(Block103);
      constexpr size_t packedF=4096/16*(F/64)*sizeof(Block103);
      static_assert(packedH>=H*A && packedF>=4096*H && H*A+4096*H<=2*4096*H);
      lt126.w=alloc<Byte>(choice132==1?elements:packedH);
      lt126.sw=alloc<Byte>(choice132==1?elements/8:H*A/32);
      lt126.x=alloc<Byte>(packedF);
      lt126.sx=alloc<Byte>(choice132==1?4096*F/16:4096*H/32);
      lt126.scratch=alloc<Byte>(Lt126::bytes);
      lt126.setup();
      if(arm127==1||arm127==3){
       nv128.w=reinterpret_cast<unsigned*>(lt126.w);
       nv128.sw=reinterpret_cast<unsigned*>(lt126.sw);
       nv128.x=reinterpret_cast<unsigned*>(lt126.x);
       nv128.sx=reinterpret_cast<unsigned*>(lt126.sx);
       nv128.scratch=lt126.scratch;
       nv128.setup();


       static_assert(sizeof(Page143)*(F/64)*(H/64)<=size_t(H)*F*33/32);

       check(cudaStreamCreateWithFlags(&aux147,cudaStreamNonBlocking));
       check(cudaEventCreateWithFlags(&start147,cudaEventDisableTiming));
       check(cudaEventCreateWithFlags(&done147,cudaEventDisableTiming));
       qg145.init(nv128.lt,2*A,H,nv128.sw,nv128.sx,Lt125::bytes,4096);
       kv145.init(lt126.lt,2*K,H,lt126.sw,lt126.sx,Lt126::bytes,4096);
       for(int i=0;i<2;i++)
        split143[i].init(nv128.lt,2*F,H,nv128.sw,nv128.sx+i*2048*(H/64),Lt125::bytes,2048);
       check(cudaFuncSetAttribute(shared133,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
check(cudaFuncSetAttribute(att142,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
check(cudaFuncSetAttribute(pack134,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
check(cudaFuncSetAttribute(pipe134,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
       if(true)for(int i=0;i<2;i++)
        proj133[i].init(nv128.lt,i?H:A,i?A:H,nv128.sw,nv128.sx,Lt125::bytes,4096);
      }
      if(arm127>=2){ff127.table=alloc<uint2>(128);ff127.setup(lt126,stream);}
     }

     require(cublasCreate(&blas122)==CUBLAS_STATUS_SUCCESS);
     require(cublasSetStream(blas122,stream)==CUBLAS_STATUS_SUCCESS);
    }
   }
   pad112=alloc<float>(16*F);
  }
  books=alloc<Books>(1,lut);
  const int ins[]={H,H,H,H,128,128,H,A,H,H,H,H,F,H};
  const int outs[]={0,A,K,K,0,0,A,H,0,0,F,F,H,0};
  for(int i=0;i<730;i++){
   int k=i<728?ins[i%14]:H,n=i<728?outs[i%14]:(i==729?V:0);
   Tensor t=src[i];size_t size=0;
   switch(t.type){
    case F32:require(!n);size=k*4;break;
#define SIZE(T,N,S) case T:require(n && k%N==0);size=size_t(n)*(k/N)*S;break;
    FORMATS(SIZE)
#undef SIZE
   }
   require(t.p && size && size==t.bytes);
   w[i]={upload94(t,k,n),size,t.type};
   if(i<728&&n&&arm112&&arm112!=4){
    if(i%14>=10)replace112(w[i],k,n,false);
    else if(arm112==2||arm112==3||(arm112==6&&i%14==7)||(arm112==7&&i%14!=7))replace112(w[i],k,n,true);
   }
  }
  x=alloc<float>(limit115*H);a=alloc<float>(limit115*H);b=alloc<float>(128*H);

  require(limit115==4096 && channels123==128 && arm127==1);
  constexpr size_t fWords=4096*3*A,uWords=4096*F/2;
  static_assert(sizeof(half)*2==sizeof(float) && fWords>=uWords);
  static_assert(uWords>=128*F && uWords>=4096*H);
  static_assert(2*uWords>=H*A+4096*H && 2*fWords>=4096*H);
  static_assert(4096*F<=fWords+uWords && F%128==0 && H%128==0);
  static_assert(sizeof(Block103)*4096/16*(F/64)<=4096*F);
  static_assert(sizeof(Block103)*4096/8*(H/64)<=H*F);
  f=alloc<float>(fWords+(choice132==1?uWords:4096*H));u=f+fWords;
  static_assert(3*A<=F && H*A+4096*H<=2*4096*F);
  q=f;g=q+4096*A;y=g+4096*A;
  matrix122=reinterpret_cast<half*>(u);
  source122=matrix122+H*A;
keys=alloc<half>(Rows140*K);vals=alloc<half>(Rows140*K);
  scores=alloc<float>(BATCH*V);embed=reinterpret_cast<BF*>(f);
  taps=alloc<float>(128*5*H);tap129=alloc<uint4>(4096/16*2*5*H);delta=alloc<float>(BATCH*1664);
  gates=alloc<float>(BATCH*256);
  localK=alloc<float>(limit115*K);localV=alloc<float>(limit115*K);
  draftTmp=alloc<float>(2*4096*DK);
  dk=alloc<float>(5*DraftStride140*DK);dv=alloc<float>(5*DraftStride140*DK);
  inputs=alloc<uint4>(128/16*2*5*H);
  tree=alloc<Path95>(1);result=alloc<Result95>(1);
  ids=alloc<int>(16*16);roomDev=alloc<int>(1);times=alloc<Tick95>(clocks);
  scratch=alloc<Pick95>(16*16*Parts95);
  check(cudaStreamSynchronize(stream));
 }
 float *taps,*delta,*gates,*localK,*localV,*dk,*dv;
 int *position,*bad,pending=0,replays=0;
 uint4* inputs;
 const float* packedSource=nullptr;
 int packedRows=0,packedK=0;
 Tensor df[81]{};
 cudaStream_t stream=nullptr;
 cudaGraphExec_t graph=nullptr;
 void draftWeights(const Tensor* data){
  const int in[]={4*H,H,H,128,H,A,H,128,H,4*H,H,F,H,H,H};
  const int out[]={0,1664,DK,0,0,H,A,0,DK,0,1664,H,F,0,F};
  for(int i=0;i<81;i++){
   if(i==4||i==5){
    auto d=data[i];require(d.type==14&&d.p&&d.bytes==size_t(V)*256*2);
    df[i]={alloc<Byte>(d.bytes,d.p),d.bytes,14};continue;
   }
   int j=(i-6+15)%15;
   int k=i<4?(i==1?5*H:H):in[j],n=i<4?(i==1?H:i==3?256:0):out[j];
   int kind=n==0?F32:(n==1664||n==256?14:Q4_K);
   size_t bytes=n==0?4*k:kind==14?size_t(2)*k*n:size_t(k/256)*144*n;
   require(data[i].type==kind && data[i].bytes==bytes && data[i].p);
   df[i]={upload94(data[i],k,n),bytes,kind};
   if(arm112>=3&&i>=6&&(j==11||j==12||j==14))replace112(df[i],k,n,true);
  }
 }
 void pack145(Tensor t,int n,int k,int base){
  auto& lt=nv128;
  switch(t.type){
#define W145(T,N,S) case T: bytes145<T,N,S><<<dim3(n,k/256),128,0,stream>>>(t.p,books,lt.w+base*(k/8),lt.sw+base*(k/64),k,bad);break;
   FORMATS(W145)
#undef W145
   default:throw std::runtime_error("145 projection");
  }
 }
 void projections145(Tensor* t,int rows){
  bool joinQ=features145&4,joinK=features145&24,mx=features145&16;
  require(rows==4096&&t[2].type==Q8_0&&t[3].type==Q8_0);
  // q,g,y partition f. Combined QG uses u, before matrix122 and source122 alias it.
  if(joinQ){
   auto& lt=nv128;
   direct129<<<dim3(H/256,rows),256,0,stream>>>(a,lt.x,lt.sx,H,bad);
   pack145(t[1],A,H,0);pack145(t[6],A,H,A);
   float alpha=1.f/128.f,beta=0.f;
   auto& p=qg145;
   check125(cublasLtMatmul(lt.lt,p.op,&alpha,lt.w,p.a,lt.x,p.b,&beta,u,p.y,u,p.y,
      &p.choice.algo,lt.scratch,Lt125::bytes,stream));
   split145<A><<<4096*A/1024,256,0,stream>>>((float4*)u,(float4*)q,(float4*)g);
   if(!mx)convert122<<<rows*H/256,256,0,stream>>>(a,source122,bad);
   packedSource=a;packedRows=rows;packedK=H;
  }else{
   project(t[1],a,q,H,A,rows);
   project(t[6],a,g,H,A,rows,true);
  }
  if(!joinK){
   project(t[2],a,localK,H,K,rows,true);
   project(t[3],a,localV,H,K,rows,true);
   return;
  }
  float alpha=1.f,beta=0.f;
  if(mx){
   auto& lt=lt126;
   input126<<<dim3(rows,H/256),128,0,stream>>>(a,lt.x,lt.sx,H,bad);
   for(int i=0;i<2;i++)weight126<Q8_0,32,34><<<dim3(K,H/256),128,0,stream>>>(
     t[2+i].p,books,lt.w+i*K*H,lt.sw+i*K*(H/32),H,bad);
   auto& p=kv145;
   check126(cublasLtMatmul(lt.lt,p.op,&alpha,lt.w,p.a,lt.x,p.b,&beta,y,p.y,y,p.y,
     &p.choice.algo,lt.scratch,Lt126::bytes,stream));
  }else{
   for(int i=0;i<2;i++)expand122<Q8_0,32,34><<<dim3(K,H/256),128,0,stream>>>(
     t[2+i].p,books,(half2*)(matrix122+i*K*H),H);
   require(cublasGemmEx(blas122,CUBLAS_OP_T,CUBLAS_OP_N,2*K,rows,H,&alpha,
    matrix122,CUDA_R_16F,H,source122,CUDA_R_16F,H,&beta,y,CUDA_R_32F,2*K,
    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS);
  }
  split145<K><<<4096*K/1024,256,0,stream>>>((float4*)y,(float4*)localK,(float4*)localV);
 }
 void project(Tensor t,const float* src,float* dst,int k,int n,int rows,bool reuse=false){
  if(t.type==112||t.type==113){compute112(t,src,dst,k,n,rows,reuse);return;}
  if(t.type==14){
   require(!reuse&&rows==16&&n%16==0);
   packedSource=nullptr;
   pack93<<<(k*2+255)/256,256,0,stream>>>(src,inputs,k,rows,bad);
   dense95<<<n/16,256,0,stream>>>((const BF*)t.p,inputs,dst,k,n);return;
  }
  require(rows>=1 && rows<=limit115 && k>0 && k<=5*H && k%256==0 && n%16==0);
  if(rows>128 && ((k==H&&(n==A||n==K))||(k==A&&n==H))){
   require(blas122&&rows%128==0);
   if(!reuse){
    if(k==H)convert122<<<rows*k/256,256,0,stream>>>(src,source122,bad);
    packedSource=src;packedRows=rows;packedK=k;
   }else require(src==packedSource&&rows==packedRows&&k==packedK);
   if((rows==1024||rows==4096)&&n!=K&&(arm126&(k==A?2:1))){
    require((k==H&&n==A)||(k==A&&n==H));
    if(true&&rows==4096){
     auto& lt=nv128;
     if(!reuse&&!(k==A&&variant133&&fast114&2))direct129<<<dim3(k/256,rows),256,0,stream>>>(src,lt.x,lt.sx,k,bad);
     if(features145&4)pack145(t,n,k,0);else switch(t.type){
#define EXP133(T,N,S) case T: if(mask153&4) weights153<T,N,S><<<dim3(n,k/256),128,0,stream>>>(t.p,books,lt.w,lt.sw,k,bad);else weights133<T,N,S><<<dim3(n,k/256),128,0,stream>>>(t.p,books,lt.w,lt.sw,k,bad);if(mask153==16){weights153<T,N,S><<<dim3(n,k/256),128,0,stream>>>(t.p,books,lt.w+n*k/8,lt.sw+n*k/64,k,bad);verify152<<<n*k/32/256,256,0,stream>>>((uint4*)lt.w,(uint4*)(lt.w+n*k/8),bad);verify152<<<n*k/256/256,256,0,stream>>>((uint4*)lt.sw,(uint4*)(lt.sw+n*k/64),bad);}break;
      FORMATS(EXP133)
#undef EXP133
      default:throw std::runtime_error("NVFP4 projection");
     }
     auto& p=proj133[k==A];
     float alpha=1.f/128.f,beta=0.f;
     check125(cublasLtMatmul(lt.lt,p.op,&alpha,lt.w,p.a,lt.x,p.b,&beta,dst,p.y,dst,p.y,
       &p.choice.algo,lt.scratch,Lt125::bytes,stream));
     return;
    }
    if(!reuse)input126<<<dim3(rows,k/256),128,0,stream>>>(src,lt126.x,lt126.sx,k,bad);
    switch(t.type){
#define EXP126(T,N,S) case T: weight126<T,N,S><<<dim3(n,k/256),128,0,stream>>>(t.p,books,lt126.w,lt126.sw,k,bad);break;
     FORMATS(EXP126)
#undef EXP126
     default:throw std::runtime_error("MXFP8 projection");
    }
    lt126.run(dst,k,rows,stream);
    return;
   }
   switch(t.type){
#define EXP122(T,N,S) case T: expand122<T,N,S><<<dim3(n,k/256),128,0,stream>>>(t.p,books,(half2*)matrix122,k);break;
    FORMATS(EXP122)
#undef EXP122
    default:throw std::runtime_error("unsupported projection");
   }
   const float alpha=1,beta=0;
   require(cublasGemmEx(blas122,CUBLAS_OP_T,CUBLAS_OP_N,n,rows,k,&alpha,
    matrix122,CUDA_R_16F,k,source122,CUDA_R_16F,k,&beta,dst,CUDA_R_32F,n,
    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS);
   return;
  }
  bool oct=rows<=16 && (flags107==11 ? (t.type>=IQ2_S&&t.type<=IQ3_XXS) :
   ((k==F||n==F)&&(t.type==IQ3_S||t.type==IQ3_XXS)));
  if(reuse)require(src==packedSource && rows==packedRows && k==packedK);
  if(!reuse||perm107!=oct){
   perm107=oct;
   if(rows>128&&k==5*H){require(inputs==tap129&&src==taps&&n==H);}
   else if(oct)pack107<<<(k*2+255)/256,256,0,stream>>>(src,inputs,k,rows,bad);
   else pack93<<<dim3((k*2+255)/256,rows>64?rows/16:rows>16?4:1),256,0,stream>>>(src,inputs,k,rows,bad);
   packedSource=src;packedRows=rows;packedK=k;
  }else require(src==packedSource && rows==packedRows && k==packedK);
  if(oct&&flags107!=3){
#define FAST(T,S) case T:packed111<T,S><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows);return;
   switch(t.type){
    FAST(IQ2_S,82) FAST(IQ2_XS,74) FAST(IQ2_XXS,66) FAST(IQ3_S,110) FAST(IQ3_XXS,98)
   }
#undef FAST
   require(false);
  }
  if(oct){
   if(t.type==IQ3_S)octMma107<IQ3_S,110><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows);
   else if(t.type==IQ3_XXS)octMma107<IQ3_XXS,98><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows);
   else octMma107<IQ2_S,82><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows);
   return;
  }
  switch(t.type){
#define RUN(T,N,S) case T: if(rows==256&&mode115==3)tile115<T,N,S,16><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows); else if(rows>=128)tile115<T,N,S,8><<<dim3(n/16,rows/128),128,0,stream>>>(t.p,books,inputs,dst,k,n,rows); else if(rows>16)tile99<T,N,S><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows); else if(k==F||n==F) tile96<T,N,S><<<n/16,128,0,stream>>>(t.p,books,inputs,dst,k,n,rows); else tile94<T,N,S><<<n/16,256,0,stream>>>(t.p,books,inputs,dst,k,n,rows);break;
   FORMATS(RUN)
#undef RUN
   default:throw std::runtime_error("projection");
  }
 }
 static const float* scale(Tensor t){return (const float*)t.p;}
 void target(int rows,int outputs,const Path95* branch){
  float* b=rows>128?u:this->b;
  static_assert(4096*H*2+4096*4<4096*3*A*4 && H==26*256);
  if(unique153)gather156<<<rows*26,256,0,stream>>>(x,embed,(const int*)(embed+4096*H),unique153,bad);
  else expand<<<rows*H/256,256,0,stream>>>(x,embed);
  rms<<<rows,256,0,stream>>>(x,x,nullptr,H,false);
  for(int l=0;l<L;l++){
   if(branch||tracePrompt)stamp(3+2*l);
   auto t=w+14*l;
   half* kr=keys+base140(l)*K;half* vr=vals+base140(l)*K;
   if(!l||rows<1024)rms<<<rows,256,0,stream>>>(a,x,scale(t[0]),H,false);
   if(branch||tracePrompt)stamp(110+10*l+0);
   if(rows==4096&&(features145&28))projections145(t,rows);else{
   bool ready149=rows==4096&&l>0&&(mode149&2);
   auto original149=source122;
   if(ready149){source122=reinterpret_cast<half*>(a);packedSource=a;packedRows=rows;packedK=H;}
   project(t[1],a,q,H,A,rows,ready149); if(tracePrompt&&rows==4096&&l==1)stamp(633);
   project(t[2],a,localK,H,K,rows,true);
   project(t[3],a,localV,H,K,rows,true); if(tracePrompt&&rows==4096&&l==1)stamp(634);
   project(t[6],a,g,H,A,rows,true);
   source122=original149;
   }
   if(branch||tracePrompt)stamp(110+10*l+1);
   if(rows>=1024){
    {if(variant133&&rows==4096)kv134<<<dim3(34,rows),64,0,stream>>>(q,localK,localV,kr,vr,scale(t[4]),scale(t[5]),pos,l%4!=3,bad); else kv133<<<dim3(34,rows),64,0,stream>>>(q,localK,localV,kr,vr,scale(t[4]),scale(t[5]),pos,l%4!=3,bad);}
   }else{
   rms<<<rows*32,256,0,stream>>>(q,q,scale(t[4]),128,false);
   rms<<<rows*2,256,0,stream>>>(localK,localK,scale(t[5]),128,false);
   if(l%4!=3)rotate<<<dim3(9,rows),256,0,stream>>>(q,localK,position,branch);
   scatter140<<<rows,K,0,stream>>>(kr,vr,localK,localV,position,l%4!=3,bad);
   }
   if(branch||tracePrompt)stamp(110+10*l+2);
   if(!branch){
    bool local=l%4!=3;
    int lo129=local?std::max(0,pos+1-2048)/128*128:0;
    int hi129=pos+rows;
    if((opt156&2)&&rows==4096&&hi129%128==0)layout156<<<dim3(K/16,((hi129-lo129+127)/128)*8),32,0,stream>>>(kr,vr,kp114,vp114,lo129,hi129,bad,local); else layout116<<<dim3(K/16,((hi129-lo129+127)/128)*8),32,0,stream>>>(kr,vr,kp114,vp114,lo129,hi129,bad,local);
    if(tracePrompt&&rows==4096)stamp(637+l);
    if(rows>=1024){
     if(rows==4096&&(features145&1)){
      #define RUN145(N,M,T) do{if(N==64&&(opt156&1)){if(opt156&8)token156<N,T,1,1><<<dim3(rows/M,32),2*M,0,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos);else token156<N,T,1,0><<<dim3(rows/M,32),2*M,0,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos);}else if(opt156&8)token156<N,T,0,1><<<dim3(rows/M,32),2*M,0,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos);else token145<N,T><<<dim3(rows/M,32),2*M,0,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos);}while(0)
      if(local){
       if(features145&2){RUN145(32,64,true);}else{RUN145(32,64,false);}
      }else{
       if(features145&2){RUN145(64,128,true);}else{RUN145(64,128,false);}
      }
      #undef RUN145
     }else if(rows==4096&&(mask142&2))
      att142<<<dim3(rows/8,2),256,65536,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos,local);
     else if(rows==4096&&variant133==2)
      pipe134<<<dim3(rows/8,2),256,65536,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos,local);
     else if(rows==4096&&variant133==1)
      pack134<<<dim3(rows/8,2),256,65536,stream>>>(q,kp114,vp114,g,nv128.x,nv128.sx,bad,pos,local);
     else if(rows==4096)
      shared133<<<dim3(rows/8,2),256,65536,stream>>>(q,kp114,vp114,g,y,pos,local);
     else online130<<<dim3(rows,2),32,0,stream>>>(q,kp114,vp114,g,y,pos,local);
    }else for(int off=0;off<rows;off+=16){
     int count=std::min(16,rows-off),start=pos+off;
     int base=local?std::max(0,start+1-2048)/128*128:0;
     int end=start+count,parts=(end-base+127)/128;
     require(parts>0&&parts<=Max114&&end<=CTX);

     score116<<<dim3(parts,count,2),32,0,stream>>>(q+off*A,kp114,vp114,sums114,start,base,local);
     merge114<<<count*32,128,0,stream>>>(sums114,g+off*A,y+off*A,parts);
    }
   }else if(branch && (mode118 & (l%4!=3?1:2))){
    bool local=l%4!=3;
    int blocks=local?18:Max114;
    layout118<<<dim3(K/16,blocks*8),32,0,stream>>>(kr,vr,kp114,vp114,position,local,bad);
    score118<<<dim3(blocks,BATCH,2),32,0,stream>>>(q,kp114,vp114,sums114,position,branch,local);
    merge118<<<BATCH*32,128,0,stream>>>(sums114,g,y,position,local);
   }else throw std::runtime_error("unsupported attention path");
   if(branch||tracePrompt)stamp(110+10*l+3);
   project(t[7],y,b,A,H,rows);
   if(branch||tracePrompt)stamp(110+10*l+4);
   bool wide142=rows==4096&&(mask142==7||mask142==14||mask142==22||mask142==78||mask142==86), fused142=rows==4096&&(mask142&4);
   if(fused142&&!wide142&&(mask153&2))norm156<false><<<rows,128,0,stream>>>(x,b,nullptr,nv128.x,nv128.sx,bad,scale(t[8]),scale(t[9]));
   else if(fused142)norm142<<<rows,256,0,stream>>>(x,b,wide142?nv128.w:nv128.x,nv128.sx,bad,wide142,scale(t[8]),scale(t[9]));
   else if(rows>=1024){if(variant133&&rows==4096)norm134<<<rows,256,0,stream>>>(x,b,a,scale(t[8]),scale(t[9])); else norm133<<<rows,256,0,stream>>>(x,b,a,scale(t[8]),scale(t[9]));}
   else rms<<<rows,256,0,stream>>>(x,b,scale(t[8]),H,true);
   if(branch||tracePrompt)stamp(4+2*l);
   if(rows<1024)rms<<<rows,256,0,stream>>>(a,x,scale(t[9]),H,false);
   if(branch||tracePrompt)stamp(110+10*l+5);
   if(rows>128)require(prefill127&&(rows==1024||rows==4096)&&
     channels123==128&&t[10].type==112&&t[11].type==112&&t[12].type==112);
   if(rows>=1024){
    auto gate=reinterpret_cast<const Tile108*>(t[10].p);
    auto up=reinterpret_cast<const Tile108*>(t[11].p);
    auto down=reinterpret_cast<const Tile108*>(t[12].p);
    auto& lt=nv128;
    bool ahead=rows==4096&&(ff147&4);
    auto prep=[&](const Tensor* z,cudaStream_t st){
     auto g0=reinterpret_cast<const Tile108*>(z[10].p);
     auto u0=reinterpret_cast<const Tile108*>(z[11].p);
     if(wide142)expand143<<<dim3(F/64,H/64),256,0,st>>>(g0,u0,(Page143*)weights147);
     else{
      stage125<true><<<F/16*(H/64)/8,256,0,st>>>(g0,nullptr,weights147,scales147,H/64);
      stage125<true><<<F/16*(H/64)/8,256,0,st>>>(u0,nullptr,weights147+F*H/8,scales147+F*H/64,H/64);
     }
    };
    if(ahead){
     if(l==0)prep(t,stream);
     else check(cudaStreamWaitEvent(stream,done147,0));
    }
    if(choice132==1&&!wide142){
     if(!fused142)direct129<<<dim3(H/256,rows),256,0,stream>>>(a,lt.x,lt.sx,H,bad);
     if(!ahead){
     stage125<true><<<F/16*(H/64)/8,256,0,stream>>>(gate,nullptr,lt.w,lt.sw,H/64);
     stage125<true><<<F/16*(H/64)/8,256,0,stream>>>(up,nullptr,lt.w+F*H/8,lt.sw+F*H/64,H/64);
     }
     stamp(110+10*l+6);
     bool split=rows==4096&&mask142==38;
     for(int i=0;i<(split?2:1);i++){
      auto& p=ahead?plan147:split?split143[i]:lt.plans[0][rows==4096];
      float alpha=1.f/128.f,beta=0.f;
      auto out=reinterpret_cast<half*>(f)+i*2048*(2*F);
      auto launch156=[&](const cublasLtMatmulAlgo_t* algo){return cublasLtMatmul(lt.lt,p.op,&alpha,ahead?weights147:lt.w,p.a,lt.x+i*2048*(H/8),p.b,&beta,out,p.y,out,p.y,
        algo,lt.scratch,Lt125::bytes,stream);};
     if(opt156==16&&rows==4096&&l==0&&!ready156){
      cublasLtMatmulHeuristicResult_t hs[8]{};
      int got=0;check125(cublasLtMatmulAlgoGetHeuristic(lt.lt,p.op,p.a,p.b,p.y,p.y,p.pref,8,hs,&got));
      cudaEvent_t e0,e1;check(cudaEventCreate(&e0));check(cudaEventCreate(&e1));
      float best=1e9f;int win=-1;tuned156=p.choice.algo;
      for(int j=-1;j<got;j++){
       if(j>=0&&(hs[j].state!=CUBLAS_STATUS_SUCCESS||hs[j].workspaceSize>Lt125::bytes))continue;
       auto algo=j<0?&p.choice.algo:&hs[j].algo;
       if(launch156(algo)!=CUBLAS_STATUS_SUCCESS)continue;
       check(cudaEventRecord(e0,stream));
       for(int z=0;z<4;z++)check125(launch156(algo));
       check(cudaEventRecord(e1,stream));check(cudaEventSynchronize(e1));
       float ms;check(cudaEventElapsedTime(&ms,e0,e1));
       printf("GU156 candidate=%d ms=%.5f\n",j,ms/4);
       if(ms<best && j>=0 && std::memcmp(algo,&p.choice.algo,sizeof(*algo))!=0){best=ms;win=j;tuned156=*algo;}
      }
      check(cudaEventDestroy(e0));check(cudaEventDestroy(e1));
      ready156=true;changed156=win>=0;printf("GU156 returned=%d winner=%d\n",got,win);fflush(stdout);
     }
     check125(launch156((opt156&4)&&ready156&&rows==4096?&tuned156:&p.choice.algo));
     }
     stamp(110+10*l+7);
     if(rows==4096&&(experiment152&2))
      pair152<<<dim3(F/64,rows/16),128,0,stream>>>((const half*)f,(Block103*)lt.x,bad);
     else if(rows==4096&&(mode149&12))pairAct149<<<dim3(F/256,rows),256,0,stream>>>(reinterpret_cast<const half*>(f),lt.x,lt.sx,bad);
     else pairAct132<<<dim3(F/256,rows),256,0,stream>>>(reinterpret_cast<const half*>(f),lt.x,lt.sx,bad);
     if(rows==4096&&experiment152==8){
      static_assert(4096/16*(F/64)*sizeof(Block103)<=H*F);
      pair152<<<dim3(F/64,rows/16),128,0,stream>>>((const half*)f,(Block103*)lt.w,bad);
      verify152<<<4096/16*(F/64)*36/256,256,0,stream>>>((uint4*)lt.x,(uint4*)lt.w,bad);
     }
     stamp(110+10*l+8);
     if(ahead&&l+1<L){
      check(cudaEventRecord(start147,stream));
      check(cudaStreamWaitEvent(aux147,start147,0));
      prep(t+14,aux147);
      check(cudaEventRecord(done147,aux147));
     }
     if(rows==4096&&(mode149&8))lt.run(down,b,F,H,rows,stream);
     else if(fused142&&(ff147&1))down147<false><<<dim3(H/128,rows/128),256,0,stream>>>(down,nullptr,reinterpret_cast<Block103*>(lt.x),nullptr,b,bad);
     else if(fused142&&(experiment152&1))group152<false><<<(H/128)*(rows/128),256,0,stream>>>(down,nullptr,reinterpret_cast<Block103*>(lt.x),nullptr,b,bad);
     else if(fused142)store142<false><<<dim3(H/128,rows/128),256,0,stream>>>(down,nullptr,reinterpret_cast<Block103*>(lt.x),nullptr,b,bad);
     else if(rows==4096)pipe132<false><<<dim3(H/128,rows/128),256,0,stream>>>(
       down,nullptr,reinterpret_cast<Block103*>(lt.x),nullptr,b,bad);
     else lt.run(down,b,F,H,rows,stream);
    }else{
     auto in=reinterpret_cast<Block103*>(lt.w);
     auto mid=reinterpret_cast<Block103*>(lt.x);
     if(!fused142)pack115<0><<<dim3(H/64,rows/16),1024,0,stream>>>(nullptr,nullptr,a,in,H,bad);
     auto pages=ahead?(Page143*)weights147:(Page143*)f;
     if(!ahead&&mask142!=7)expand143<<<dim3(F/64,H/64),256,0,stream>>>(gate,up,pages);
     stamp(110+10*l+6);
     if(mask142==7)pipe132<true><<<dim3(F/64,rows/128),256,0,stream>>>(gate,up,in,mid,nullptr,bad);
     else if(mask142==78)dual143<1,true><<<dim3(F/64,rows/128),256,0,stream>>>(pages,in,mid,bad);
     else if(mask142==86)dual143<3,true><<<dim3(F/192,rows/128),256,0,stream>>>(pages,in,mid,bad);
     else if(mask142==14)dual143<2,false><<<dim3(F/128,rows/128),256,0,stream>>>(pages,in,mid,bad);
     else dual143<3,false><<<dim3(F/192,rows/128),256,0,stream>>>(pages,in,mid,bad);
     stamp(110+10*l+7);
     stamp(110+10*l+8);
     if(ahead&&l+1<L){
      check(cudaEventRecord(start147,stream));
      check(cudaStreamWaitEvent(aux147,start147,0));
      prep(t+14,aux147);
      check(cudaEventRecord(done147,aux147));
     }
     if(fused142&&(ff147&1))down147<false><<<dim3(H/128,rows/128),256,0,stream>>>(down,nullptr,mid,nullptr,b,bad);
     else if(fused142)store142<false><<<dim3(H/128,rows/128),256,0,stream>>>(down,nullptr,mid,nullptr,b,bad);
     else pipe132<false><<<dim3(H/128,rows/128),256,0,stream>>>(down,nullptr,mid,nullptr,b,bad);
    }
   }else{
   for(int j=0;j<rows;j+=channels123?rows:128){
    int m=channels123?rows:std::min(rows,128);
    project(t[10],a+j*H,f+j*F,H,F,m);if(branch||tracePrompt)stamp(110+10*l+6);
    project(t[11],a+j*H,u+j*F,H,F,m,true);
   }
   if(branch||tracePrompt)stamp(110+10*l+7);
   ff<<<rows*F/256,256,0,stream>>>(f,u);
   if(branch||tracePrompt)stamp(110+10*l+8);
   project(t[12],f,b,F,H,rows);
   }
   if(branch||tracePrompt)stamp(110+10*l+9);if(rows==4096&&l==1)stamp(636);
   if(rows>=1024&&l+1<L){if((mask153&2)&&rows==4096)norm156<true><<<rows,128,0,stream>>>(x,b,(half*)a,nv128.x,nv128.sx,bad,scale(t[13]),scale(t[14]));
   else if((mode149&2)&&rows==4096)
    norm149<<<rows,256,0,stream>>>(x,b,reinterpret_cast<half*>(a),nv128.x,nv128.sx,bad,scale(t[13]),scale(t[14]));
   else if(variant133&&rows==4096)norm134<<<rows,256,0,stream>>>(x,b,a,scale(t[13]),scale(t[14])); else norm133<<<rows,256,0,stream>>>(x,b,a,scale(t[13]),scale(t[14]));}
   else rms<<<rows,256,0,stream>>>(x,b,scale(t[13]),H,true);
   if(tap133&&l%12==1&&rows==4096&&(mode149&1))
    tap149<<<dim3(H/256,rows),256,0,stream>>>(x,(half*)tap129,l/12,bad);
   else if(tap133&&l%12==1&&rows>128)
    tapPack129<<<dim3(H*2/256,rows/16),256,0,stream>>>(x,tap129,l/12,bad);
   else if(tap133&&l%12==1)saveTap<<<dim3(H/256,rows),256,0,stream>>>(taps,x,l/12);
  }
  if(branch||tracePrompt)stamp(3+2*L);
  if(outputs){
   rms<<<outputs,256,0,stream>>>(a,x+(rows-outputs)*H,scale(w[728]),H,false);
   project(w[729],a,scores,H,V,outputs);
  }
 }
 void draft149(){
  static_assert(1024*5*H<=2*4096*3*A);
  require(choice132==1&&blas122&&df[1].type==Q4_K);
  auto buf=(half*)f;
  auto gemm=[&](const half* src,float* dst,int k,int n,int ld){
   const float alpha=1,beta=0;
   require(cublasGemmEx(blas122,CUBLAS_OP_T,CUBLAS_OP_N,n,4096,k,&alpha,
     buf,CUDA_R_16F,k,src,CUDA_R_16F,k,&beta,dst,CUDA_R_32F,ld,
     CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS);
  };
  for(int j=0;j<H;j+=1024){
   int n=std::min(H-j,1024);
   expand122<Q4_K,256,144><<<dim3(n,5*H/256),128,0,stream>>>(
     df[1].p+size_t(j)*(5*H/256)*144,books,(half2*)buf,5*H);
   gemm((half*)tap129,a+j,5*H,n,H);
  }
  stamp(630);
  rms<<<4096,256,0,stream>>>(a,a,scale(df[0]),H,false);
  convert122<<<4096*H/256,256,0,stream>>>(a,source122,bad);stamp(631);
  for(int i=0;i<5;i++){
   auto t=df+6+15*i;
   require(t[2].type==Q4_K&&t[8].type==Q4_K);
   for(int side=0;side<2;side++)
    expand122<Q4_K,256,144><<<dim3(DK,H/256),128,0,stream>>>(t[side?8:2].p,books,(half2*)(buf+side*DK*H),H);
   gemm(source122,draftTmp,H,2*DK,2*DK); if(tracePrompt&&i==0)stamp(632);
   float* key=q;float* value=g;
   for(int side=0;side<2;side++)
    check(cudaMemcpy2DAsync(side?value:key,DK*4,draftTmp+side*DK,2*DK*4,DK*4,4096,cudaMemcpyDeviceToDevice,stream));
   rms<<<4096*8,256,0,stream>>>(key,key,scale(t[3]),128,false);
   spin<<<dim3(2,4096),256,0,stream>>>(key,DK,pos);
   commitDraft140<<<4096,256,0,stream>>>(dk+i*DraftStride140*DK,dv+i*DraftStride140*DK,key,value,pos);
  }
  packedSource=nullptr;
 }

 void ingest(int n){
  if(n==4096&&(mode149&1)){draft149();return;}
  auto saved129=inputs;
  if(n>128)inputs=tap129;
  project(df[1],taps,a,5*H,H,n); if(tracePrompt&&n==4096)stamp(630);
  rms<<<n,256,0,stream>>>(a,a,scale(df[0]),H,false);if(n==4096)stamp(631);
  for(int i=0;i<5;i++){
   auto t=df+6+15*i;
   float* key=draftTmp;float* value=draftTmp+4096*DK;
   project(t[2],a,key,H,DK,n,i!=0);
   project(t[8],a,value,H,DK,n,true); if(tracePrompt&&i==0)stamp(632);
   rms<<<n*8,256,0,stream>>>(key,key,scale(t[3]),128,false);
   spin<<<dim3(2,n),256,0,stream>>>(key,DK,pos);
   commitDraft140<<<n,256,0,stream>>>(dk+i*DraftStride140*DK,dv+i*DraftStride140*DK,key,value,pos);
  }
  inputs=saved129;
 }
 void proposal(){
  expand<<<BATCH*H/256,256,0,stream>>>(x,embed);
  for(int i=0;i<5;i++){
   auto t=df+6+15*i;
   float* key=dk+i*DraftStride140*DK;float* value=dv+i*DraftStride140*DK;
   auto conv=[&](int index,int side){
    mix<<<dim3(H/256,BATCH),256,0,stream>>>(side?x:b,side?b:a,delta,scale(t[index]),side);
   };
   rms<<<BATCH,256,0,stream>>>(a,x,scale(t[4]),H,false);
   project(t[1],a,delta,H,1664,BATCH);conv(0,0);
   project(t[6],b,q,H,A,BATCH);
   project(t[2],b,key+Draft140*DK,H,DK,BATCH,true);
   project(t[8],b,value+Draft140*DK,H,DK,BATCH,true);
   rms<<<BATCH*32,256,0,stream>>>(q,q,scale(t[7]),128,false);
   rms<<<BATCH*8,256,0,stream>>>(key+Draft140*DK,key+Draft140*DK,scale(t[3]),128,false);
   spin<<<dim3(8,BATCH),256,0,stream>>>(q,A,pos);
   spin<<<dim3(2,BATCH),256,0,stream>>>(key+Draft140*DK,DK,pos);
   att107<DK><<<dim3(32,BATCH),128,0,stream>>>(q,key,value,nullptr,y,position);
   project(t[5],y,b,A,H,BATCH);conv(0,1);
   rms<<<BATCH,256,0,stream>>>(a,x,scale(t[13]),H,false);
   project(t[10],a,delta,H,1664,BATCH);conv(9,0);
   project(t[12],b,f,H,F,BATCH);project(t[14],b,u,H,F,BATCH,true);
   ff<<<BATCH*F/256,256,0,stream>>>(f,u);
   project(t[11],f,b,F,H,BATCH);conv(9,1);
  }
  rms<<<BATCH,256,0,stream>>>(a,x,scale(df[2]),H,false);
  project(w[729],a,scores,H,V,BATCH);
  project(df[3],a,gates,H,256,BATCH);
 }
 void sync(){
  int invalid=0;
  check(cudaGetLastError());
  check(cudaMemcpyAsync(&invalid,bad,4,cudaMemcpyDeviceToHost,stream));
  check(cudaStreamSynchronize(stream));
  if(invalid)throw std::runtime_error("nonfinite activation");
 }
Path95* tree=nullptr;
 Result95* result=nullptr;
 int *ids=nullptr,*roomDev=nullptr;
 Pick95* scratch=nullptr;
 Tick95* times=nullptr;
 int proposed=-1;
 static constexpr int clocks=689; cublasLtMatmulAlgo_t tuned156{}; bool ready156=false,changed156=false;
 void stamp(int slot){stamp95<<<1,1,0,stream>>>(times,slot);}
 template<int Count> void rank(const float* src,int rows){
  rank95<Count,false><<<dim3(Parts95,rows),256,0,stream>>>(src,scratch,ids,bad);
  rank95<Count,true><<<dim3(1,rows),256,0,stream>>>(src,scratch,ids,bad);
 }
 void run(const void* input,int rows,int* out,int mode,int anchor,int room,Tick95* timing){
  require(rows<=64||rows==128||rows==1024||rows==limit115);
  require(!pending&&input&&rows>=1&&rows<=limit115&&(rows<=64||rows==128||rows==1024||rows==limit115)&&pos<=CTX-rows&&mode>=0&&mode<=3);
  require((mode==0||out)&&(mode<2||rows==16));
  require(mode==3?proposed==pos:proposed==-1);
  check(cudaMemcpyAsync(embed,input,(unique153?unique153:rows)*H*2,cudaMemcpyHostToDevice,stream));
  check(cudaMemcpyAsync(position,&pos,4,cudaMemcpyHostToDevice,stream));
  if(mode==2){
   require(anchor>=0&&anchor<V);
   stamp(0);
   proposal();
   stamp(1);
   rank<16>(scores+V,15);
   grow95<<<1,512,0,stream>>>(tree,anchor,scores,gates,(const BF*)df[4].p,(const BF*)df[5].p,ids,bad);
   stamp(2);
   check(cudaMemcpyAsync(out,tree,32*sizeof(int),cudaMemcpyDeviceToHost,stream));
   proposed=pos;
  }else if(mode==3){
   require(room>0&&room<=16&&timing);
   check(cudaMemcpyAsync(roomDev,&room,sizeof(int),cudaMemcpyHostToDevice,stream));
   if(!graph){
    cudaGraph_t captured=nullptr;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    target(BATCH,BATCH,tree);
    stamp(4+2*L);
    rank<1>(scores,BATCH);
    decide95<<<1,1,0,stream>>>(tree,ids,roomDev,result);
    compact95<<<L+5*H/256,256,0,stream>>>(keys,vals,taps,result,position);
    stamp(5+2*L);
    check(cudaStreamEndCapture(stream,&captured));
    auto e=cudaGraphInstantiate(&graph,captured,0);
    cudaGraphDestroy(captured);check(e);
   }
   // Slot 2 measures end of selection; slot 3 starts the first layer.
   check(cudaGraphLaunch(graph,stream));++replays;
   check(cudaMemcpyAsync(out,result,sizeof(Result95),cudaMemcpyDeviceToHost,stream));
   check(cudaMemcpyAsync(timing,times,clocks*sizeof(Tick95),cudaMemcpyDeviceToHost,stream));
   proposed=-1;
  }else{
   if(tracePrompt){require(timing!=nullptr);stamp(0);stamp(1);stamp(2);}
   if(pos==0)prompt133=room;
   require(room==prompt133&&room<=CTX&&pos+rows<=room&&((mode==1)==(pos+rows==room)));
   tap133=pos+rows>room-Draft140;
   prefill127=true;
   target(rows,mode,nullptr);
   prefill127=false;
   if(mode){
    rank<1>(scores,1);
    check(cudaMemcpyAsync(out,ids,sizeof(int),cudaMemcpyDeviceToHost,stream));
   }
   if(tracePrompt)stamp(108);
   if(tap133)ingest(rows);
   tap133=true;
   if(tracePrompt){
    stamp(109);
    check(cudaMemcpyAsync(timing,times,clocks*sizeof(Tick95),cudaMemcpyDeviceToHost,stream));
   }
  }
  sync();
  if(mode==3){require(out[0]>=1&&out[0]<=room);pending=out[0];}
  if(mode<2)pos+=rows;
 }
 void commit(int count){
  require(count==pending && count>=1 && count<=BATCH);
  ingest(count);sync();pos+=count;pending=0;
 }
};
API Session* start112(const Tensor* w,const Books* lut,const Tensor* draft,int arm,int* stats)try{
 require(w&&lut&&draft);auto s=std::make_unique<Session>();require(arm==0&&stats);s->variant133=1;
 s->fast114=3;s->mode115=1;s->limit115=128;s->mode116=3;s->mode118=3;s->tracePrompt=false;s->limit115=4096;s->channels123=128;s->arm126=3;s->arm127=1;s->tracePrompt=true;s->arm112=5;s->flags107=7;
 s->init(w,lut);s->draftWeights(draft);
 size_t free,total;check(cudaMemGetInfo(&free,&total));
 stats[0]=s->converted112;stats[1]=int(free>>20);
 return s.release();
}catch(const std::exception& e){failure=e.what();return nullptr;}
API int run156(Session* s,const void* x,int n,int* out,int mode,int anchor,int room,Tick95* timing,const int* idx,int count)try{
 require(s&&count>=0&&count<=n);
 s->unique153=count;
 if(count){
  require((s->mask153&1)&&n==4096&&mode<2&&idx);
  check(cudaMemcpyAsync(s->embed+4096*H,idx,4096*sizeof(int),cudaMemcpyHostToDevice,s->stream));
 }
 s->run(x,n,out,mode,anchor,room,timing);return s->pos;
}catch(const std::exception& e){failure=e.what();return -1;}
API int commit95(Session* s,int n)try{
 require(s);s->commit(n);return s->pos;
}catch(const std::exception& e){failure=e.what();return -1;}
API int close95(Session* s){int count=s?s->replays:0;delete s;return count;}

API int set107(Session* s,int f){if(!s||s->pos||s->graph||f<0||f>2)return -1;s->flags107=3+4*f;return 0;}

API int logits127(Session* s,float* dst){
 return cudaMemcpy(dst,s->scores,V*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}

API int resume156(Session* s,int previous,int keep,int goal)try{
 require(s&&!s->pending&&s->proposed==-1&&!s->prefill127);
 s->sync();
 require(previous==s->pos && 0<=keep && keep<=previous && keep<goal && goal<=CTX);
 if(keep){
  s->high141=std::max(s->high141,previous);
  require(s->high141<=Draft140 || keep>=s->high141-Draft140+2047);
 }else s->high141=0;
 if(!keep && s->pos){
  for(auto p:{s->keys,s->vals})check(cudaMemsetAsync(p,0,sizeof(half)*Rows140*K,s->stream));
  for(auto p:{s->dk,s->dv})check(cudaMemsetAsync(p,0,sizeof(float)*5*DraftStride140*DK,s->stream));
  s->sync();
 }
 s->pos=keep;s->prompt133=goal;s->tap133=true;s->packedSource=nullptr;s->packedRows=s->packedK=0;
 size_t free,total;check(cudaMemGetInfo(&free,&total));
 return int(free>>20);
}catch(const std::exception& e){failure=e.what();return -1;}

API int changed156(Session* s){return s&&s->changed156;}
API int select156(Session* s,int mask){
 if(!s||s->pending||s->proposed!=-1||s->prefill127||!(mask>=0&&mask<=16))return -1;
 s->features145=3;s->ff147=0;s->mode149=3;s->experiment152=3;s->mask153=11;s->opt156=mask;s->mask142=6;return mask;
}
