#pragma once
#include "perf95_branch.h"
#include "perf97_queue.h"
constexpr int Parts95=(V+2047)/2048;
struct Pick95 {float score;int id;};
__device__ inline bool better95(Pick95 x,Pick95 y){
 return x.score>y.score||(x.score==y.score&&x.id<y.id);
}
__device__ inline Pick95 warp95(Pick95 a){
 for(int s=16;s;s>>=1){
  Pick95 b={__shfl_xor_sync(~0u,a.score,s),__shfl_xor_sync(~0u,a.id,s)};
  if(better95(b,a))a=b;
 }
 return a;
}
// Exact top 16 for draft and top 1 for target. Reduce partitions then their winners.
template<int Count,bool Final>
__global__ void rank95(const float* scores,Pick95* scratch,int* ids,int* bad){
 constexpr int width=Final?Parts95*Count:V;
 const Pick95 empty={__int_as_float(0xff800000u),V};
 int t=threadIdx.x,row=blockIdx.y;
 Pick95 v[8];
 #pragma unroll
 for(int j=0;j<8;j++){
  int i=2048*blockIdx.x+t+256*j;
  v[j]=empty;
  if(i<width){
   if constexpr(Final)v[j]=scratch[row*width+i];
   else{
    float f=scores[row*V+i];
    if(!isfinite(f))atomicExch(bad,1);
    else v[j]={f,i};
   }
  }
 }
 __shared__ Pick95 win[8];
 for(int n=0;n<Count;n++){
  Pick95 a=empty;
  #pragma unroll
  for(int j=0;j<8;j++)if(better95(v[j],a))a=v[j];
  a=warp95(a);
  if(t%32==0)win[t/32]=a;
  __syncthreads();
  if(t<32){
   Pick95 best=warp95(t<8?win[t]:empty);
   if(!t){
    win[0]=best;
    if constexpr(Final)ids[row*Count+n]=best.id;
    else scratch[(row*Parts95+blockIdx.x)*Count+n]=best;
   }
  }
  __syncthreads();
  int chosen=win[0].id;
  __syncthreads();
  #pragma unroll
  for(int j=0;j<8;j++)if(v[j].id==chosen)v[j]=empty;
 }
}
__global__ void grow95(Path95* tree,int anchor,const float* logits,const float* gate,
                       const BF* prev,const BF* succ,const int* pool,int* bad){
 int t=threadIdx.x,lane=t%32,choice=t/32;
 __shared__ Pick95 ranks[16];
 __shared__ Queue97 queue;
 if(!t)queue.init(*tree,anchor);
 __syncthreads();
 for(int i=1;i<16;i++){
  int parent=i-1,row=tree->depth[parent]+1;
  int id=pool[(row-1)*16+choice];
  if(id>=V){atomicExch(bad,1);id=0;}
  float sum=0;
  for(int j=lane;j<256;j+=32)
   sum+=float(prev[tree->ids[parent]*256+j])*gate[row*256+j]*float(succ[id*256+j]);
  for(int s=16;s;s/=2)sum+=__shfl_down_sync(~0u,sum,s);
  if(!lane){
   float z=logits[row*V+id]+sum;
   if(!isfinite(z))atomicExch(bad,1);
   ranks[choice]={z,id};
  }
  __syncthreads();
  if(!t){
   Pick95 first=ranks[0],second={-INFINITY,V};
   for(int j=1;j<16;j++){
    Pick95 v=ranks[j];
    if(better95(v,first)){second=first;first=v;}
    else if(better95(v,second))second=v;
   }
   if(second.id>=V){atomicExch(bad,1);second=first;}
   queue.add(*tree,i,first.id,second.id,first.score-second.score);

  }
  __syncthreads();
 }
}
__global__ void decide95(const Path95* tree,const int* best,const int* room,Result95* r){
 select95(*tree,best,*room,*r);
}
__global__ void compact95(half* keys,half* vals,float* taps,const Result95* res,const int* pos){
 int i=blockIdx.x,j=threadIdx.x;
 // Each thread owns one channel; increasing source indices prevent overwrite hazards.
 for(int r=0;r<res->count;r++){
  int from=res->path[r];
  if(r==from)continue;
  if(i<L){
   int dst=(base140(i)+slot140(*pos+r,i%4!=3))*K+j;
   int src=(base140(i)+slot140(*pos+from,i%4!=3))*K+j;
   keys[dst]=keys[src];vals[dst]=vals[src];
  }else{
   int c=(i-L)*256+j;
   taps[r*5*H+c]=taps[from*5*H+c];
  }
 }
}
using Tick95=unsigned long long;
__global__ void stamp95(Tick95* times,int slot){
 Tick95 t;
 asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));
 times[slot]=t;
}
