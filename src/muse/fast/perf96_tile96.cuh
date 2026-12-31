#pragma once
template<int S> __device__ __forceinline__ void fetch96(Byte* dst,const Byte* src,int lane){
 #pragma unroll
 for(int t=0;t<S;t+=32){
  int j=t+lane;
  if(j<S){
   unsigned a=__cvta_generic_to_shared(dst+16*j);
   asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(a),"l"(src+16*j):"memory");
  }
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
template<int T,int N,int S>
__global__ void tile96(const Byte* __restrict__ w,const Books* __restrict__ b,
 const uint4* __restrict__ x,float* y,int k,int n,int rows){
 constexpr int W=4,Stride=256/N*S,Panel=16*Stride;
 static_assert(Stride<=272);
 __shared__ __align__(16) Byte buf[W][2][Panel];
 __shared__ float sums[W][8][32];
 int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,h=lane%4;
 int base=16*blockIdx.x+r,chunks=k/256;
 w+=size_t(blockIdx.x)*chunks*Panel;
 float acc[8]={};
 if(warp<chunks)fetch96<Stride>(buf[warp][0],w+warp*Panel,lane);
 for(int c=warp,slot=0;c<chunks;c+=W,slot^=1){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncwarp();
  if(c+W<chunks)fetch96<Stride>(buf[warp][slot^1],w+(c+W)*Panel,lane);
  #pragma unroll 4
  for(int slice=0;slice<16;slice++){
   uint4 in=x[(c*16+slice)*32+lane];
   unsigned a[4];
   #pragma unroll
   for(int row=0;row<2;row++){
    auto p=buf[warp][slot]+(r+8*row)*Stride+slice/(N/16)*S;
    #pragma unroll
    for(int q=0;q<2;q++){
     int i=(slice%(N/16))*16+2*h+8*q;
     float2 v=unpack94<T>(p,i,*b);
     a[2*q+row]=pair93(v.x,v.y);
    }
   }
   mma93(acc,a,in.x,in.y);
   mma93(acc+4,a,in.z,in.w);
  }
 }
 #pragma unroll
 for(int i=0;i<8;i++)sums[warp][i][lane]=acc[i];
 __syncthreads();
 #pragma unroll
 for(int j=warp;j<8;j+=W){
  int row=8*(j/4)+2*h+(j&1);
  if(row<rows){
   float v=0;
   #pragma unroll
   for(int i=0;i<W;i++)v+=sums[i][j][lane];
   y[row*n+base+8*((j/2)&1)]=v;
  }
 }
}
