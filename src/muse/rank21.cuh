#pragma once
constexpr int Parts21=128;
// Each block owns a disjoint strided partition. A global top-16 entry
// cannot have local rank >16. The merge reads the 128 sorted heads.
template<bool merge> __global__ void rank21(const float* scores,int* parts,int* ids,int* bad){
 constexpr int threads=merge?Parts21:256;
 int row=blockIdx.y,lane=threadIdx.x;
 const float* src=scores+row*V;
 int* list=parts+(row*Parts21+(merge?lane:blockIdx.x))*16;
 __shared__ float vals[threads];__shared__ int keys[threads];
 float limit=INFINITY;int last=-1,cursor=0;
 for(int rank=0;rank<16;rank++){
  float best=-INFINITY;int win=V;
  if constexpr(merge){
   win=list[cursor];
   if(win<V)best=src[win];
  }else{
   for(int i=blockIdx.x*threads+lane;i<V;i+=threads*Parts21){
    float z=src[i];
    if(!isfinite(z)){atomicExch(bad,1);continue;}
    if(better(limit,last,z,i)&&better(z,i,best,win)){best=z;win=i;}
   }
  }
  vals[lane]=best;keys[lane]=win;__syncthreads();
  for(int t=threads/2;t;t>>=1){
   if(lane<t && better(vals[lane+t],keys[lane+t],vals[lane],keys[lane])){
    vals[lane]=vals[lane+t];keys[lane]=keys[lane+t];
   }
   __syncthreads();
  }
  limit=vals[0];last=keys[0];
  if constexpr(merge){
   if(last==win)++cursor;
   if(!lane)ids[row*16+rank]=last<V?last:0;
  }else if(!lane)list[rank]=last;
  __syncthreads();
 }
}
