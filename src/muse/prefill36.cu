#include "packed37.cuh"
#include <stdexcept>
namespace mx36=strata::glimmer::nvfp4lt;
static_assert(GLIMMER_NVFP4LT_HAS_TOOLKIT);
struct State36 {
 mx36::NvFp4PlanCache plans;
 cublasLtHandle_t lt=nullptr;
 uint8_t *arena=nullptr;
 static constexpr size_t panel=64ull<<20,ws=32ull<<20,act=2048ull*33280;
 ~State36(){plans.clear();if(lt)cublasLtDestroy(lt);if(arena)cudaFree(arena);}
};
void destroy36(State36* p){delete p;}
State36* create36(){
 auto p=new State36;
 if(cublasLtCreate(&p->lt)!=CUBLAS_STATUS_SUCCESS ||
 cudaMalloc(&p->arena,2*p->panel+p->ws+p->act+p->act/16+256)!=cudaSuccess){
  delete p;throw std::runtime_error("prefill workspace");
 }
 return p;
}
bool project36(State36* p,int pitch,int qt,const void* w,size_t bytes,const float* x,float* y,int k,int n,int t,cudaStream_t s,bool reuse,const float* aux){
 if(!p||t>2048||t<=64||k>33280||k%128||size_t(n)*mx36::detail::row_bytes_for_qtype(qt,k)!=bytes)return false;
 auto a=p->arena+2*p->panel+p->ws;
 auto scale=a+p->act;
 auto maxval=reinterpret_cast<uint32_t*>(scale+p->act/16);
 auto factor=reinterpret_cast<float*>(maxval+1);
 if(aux){
  if(reuse)return false;
  if(k==19968){
   if(!mx36::launch_swiglu_quant_nvfp4_lt(x,aux,t,k,a,scale,s,maxval,factor))return false;
  }else if(k==4096){
   if(!mx36::launch_attn_gate_quant_nvfp4_lt(x,aux,t,k,a,scale,s,maxval,factor))return false;
  }else return false;

 }else if(!reuse&&!mx36::quant_f32_to_nvfp4_lt(x,t,k,a,scale,s,maxval,factor))return false;
 return mx36::run_tiled_gemm(p->plans,p->lt,p->arena+2*p->panel,p->ws,qt,w,1.f,a,scale,y,t,n,k,p->arena,p->panel,s,factor,2*p->panel,pitch);
}
