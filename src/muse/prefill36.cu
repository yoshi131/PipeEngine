#include "packed37.cuh"
#include "glimmer_flash_attn_tc.cuh"
#include <stdexcept>
namespace mx36=strata::glimmer::nvfp4lt;
namespace fa36=strata::glimmer::fatc;
static_assert(GLIMMER_NVFP4LT_HAS_TOOLKIT);
struct State36 {
 mx36::NvFp4PlanCache plans;
 cublasLtHandle_t lt=nullptr;
 uint8_t *arena=nullptr;
 static constexpr size_t panel=64ull<<20,ws=32ull<<20,act=2048ull*33280;
 static constexpr size_t keys=65536ull*256*sizeof(__half);
 ~State36(){plans.clear();if(lt)cublasLtDestroy(lt);if(arena)cudaFree(arena);}
};
void destroy36(State36* p){delete p;}
State36* create36(){
 auto p=new State36;
 if(cublasLtCreate(&p->lt)!=CUBLAS_STATUS_SUCCESS ||
 cudaMalloc(&p->arena,2*p->panel+p->ws+p->act+p->act/16+p->keys+256)!=cudaSuccess){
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
__global__ void transpose36(const __half* src,__half* dst,int pitch,int count){
 __shared__ __half block[32][33];
 int i=threadIdx.x,j=threadIdx.y;
 int b=blockIdx.x*32,h=blockIdx.y*32;
 for(int d=j;d<32;d+=8)if(b+i<count)block[d][i]=src[(h+d)*pitch+b+i];
 __syncthreads();
 for(int d=j;d<32;d+=8)if(b+d<count)dst[(b+d)*256+h+i]=block[i][d];
}
__global__ void gate36(float* y,const float* g){
 int i=blockIdx.x*256+threadIdx.x;
 y[i]/=1.f+expf(-g[i]);
}
__global__ void position36(int* dst,int pos){*dst=pos;}
bool attention36(State36* p,const float* q,const __half* kv,float* y,const float* g,int pos,int t,int cap,cudaStream_t s,bool fused){
 auto k=reinterpret_cast<__half*>(p->arena);
 auto base=reinterpret_cast<int*>(p->arena+p->keys);
 int n=std::min(pos+t,cap);
 transpose36<<<dim3((n+31)/32,8),dim3(32,8),0,s>>>(kv,k,cap,n);
 position36<<<1,1,0,s>>>(base,pos);
 if(!fa36::launch_flash_prefill_gqa16_tc(fa36::kKvFp16,q,k,kv+cap*256,y,base,t,32,2,128,cap==4096?2048:0,cap,1.f/sqrtf(128.f),12,s))return false;
 if(!fused)gate36<<<t*16,256,0,s>>>(y,g);
 return cudaGetLastError()==cudaSuccess;
}
