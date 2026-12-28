#pragma once
#include "plan22.hpp"
#include <map>
#include <tuple>
using Shape22=std::tuple<int,int,int,int>;
struct Plan22 {
 std::map<Shape22,int> widths;
 int tested=0,different=0,changes=0;
};
static thread_local Plan22 calibrated22;
__global__ void fill22(float* p,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned u=(unsigned(i)+7u)*2654435761u;
 if(i<n)p[i]=float(int((u^(u>>13))&4095)-2048)/1024.f;
}
__global__ void compare22(const float* x,const float* y,int n,int* mismatch){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n && (!isfinite(x[i]) || __float_as_uint(x[i])!=__float_as_uint(y[i])))atomicExch(mismatch,1);
}
struct Events22 {
 cudaEvent_t start=nullptr,stop=nullptr;
 ~Events22(){if(stop)cudaEventDestroy(stop);if(start)cudaEventDestroy(start);}
};
static void probe22(Plan22& plan,Model* m,Weight w,int k,int n,int t,int* mismatch,Events22& ev){
 Shape22 key{w.type,k,n,t};
 if(plan.widths.count(key)||n<4096||k%512||w.type==30)return;
 int base=reference22(n,t);
 plan.widths[key]=base;
 int count=n*t;
 if(2*count>B*32*C || k>5*H || t>P18)throw std::runtime_error("probe scratch bounds");
 float* ref=m->work;float* tmp=ref+count;
 fill22<<<(k*t+255)/256,256>>>(tmp,k*t);
 glimmer_quantize_q8_1(tmp,m->quant,k,t,nullptr);
 auto run=[&](int bm,float* y){return mat22(w.type,w.data,m->quant,y,k,n,t,nullptr,bm);};
 if(!run(base,ref))return;
 auto measure=[&](int bm){
  float times[3];
  for(auto& v:times){
   check(cudaEventRecord(ev.start));
   for(int i=0;i<3;i++)if(!run(bm,tmp))throw std::runtime_error("timing failed");
   check(cudaEventRecord(ev.stop));check(cudaEventSynchronize(ev.stop));
   check(cudaEventElapsedTime(&v,ev.start,ev.stop));
  }
  std::sort(times,times+3);return times[1];
 };
 float best=measure(base);
 for(int bm:{16,32,64}){
  if(bm==base||!run(bm,tmp))continue;
  ++plan.tested;
  int diff=0;check(cudaMemset(mismatch,0,4));
  compare22<<<(count+255)/256,256>>>(ref,tmp,count,mismatch);
  check(cudaMemcpy(&diff,mismatch,4,cudaMemcpyDeviceToHost));
  if(diff){++plan.different;continue;}
  float ms=measure(bm);
  if(ms<best*.97f){best=ms;plan.widths[key]=bm;}
 }
 if(plan.widths[key]!=base)++plan.changes;
}
