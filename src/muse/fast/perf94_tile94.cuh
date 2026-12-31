#pragma once
// One vector per active thread. Each copy group is local to its thread.
template<int Stride>
__device__ __forceinline__ void fetch94(Byte* shared,const Byte* global){
 static_assert(Stride<=272);
 // Q8_0 uses 272 vectors. Its first 16 threads copy twice.
 for(int t=threadIdx.x;t<Stride;t+=256){
  unsigned address=__cvta_generic_to_shared(shared+16*t);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(address),"l"(global+16*t):"memory");
 }
 asm volatile("cp.async.commit_group;":::"memory");
}

template<int T,int N,int S>
__global__ void tile94(const Byte* __restrict__ w,const Books* __restrict__ b,
                       const uint4* __restrict__ x,float* y,int k,int n,int rows){
 constexpr int W=8,Stride=256/N*S,Panel=16*Stride;
 static_assert(256%N==0 && N%16==0);
 __shared__ __align__(16) Byte panels[2][Panel];
 __shared__ float sums[W][8][32];
 int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,h=lane%4;
 int base=16*blockIdx.x+r,chunks=k/256;
 w+=size_t(blockIdx.x)*chunks*Panel;
 float acc[8]={};
 fetch94<Stride>(panels[0],w);
 for(int c=0;c<chunks;c++){
  asm volatile("cp.async.wait_group 0;":::"memory");
  // Complete every copy and retire every reader before reusing the old panel.
  __syncthreads();
  if(c+1<chunks)fetch94<Stride>(panels[(c+1)&1],w+(c+1)*Panel);
  #pragma unroll
  for(int sub=0;sub<2;sub++){
   int slice=warp+8*sub;
   uint4 in=x[(c*16+slice)*32+lane];
   unsigned a[4];
   #pragma unroll
   for(int row=0;row<2;row++){
    auto p=panels[c&1]+(r+8*row)*Stride+slice/(N/16)*S;
    #pragma unroll
    for(int halfK=0;halfK<2;halfK++){
     int i=(slice%(N/16))*16+2*h+8*halfK;
     float2 v=unpack94<T>(p,i,*b);
     a[2*halfK+row]=pair93(v.x,v.y);
    }
   }
   mma93(acc,a,in.x,in.y);
   mma93(acc+4,a,in.z,in.w);
  }
 }
 #pragma unroll
 for(int i=0;i<8;i++)sums[warp][i][lane]=acc[i];
 __syncthreads();
 int row=8*(warp/4)+2*h+(warp&1);
 if(row<rows){
  float v=0;
  #pragma unroll
  for(int i=0;i<W;i++)v+=sums[i][warp][lane];
  y[row*n+base+8*((warp/2)&1)]=v;
 }
}
