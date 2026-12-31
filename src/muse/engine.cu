#include "policy.hpp"
#include "nc_kernels.cuh"
#include <vector>
#include <stdexcept>
#include <string>
#include <memory>
using namespace strata::glimmer;
using namespace strata::nemochonk;
constexpr int H=6656,F=19968,V=202048,A=4096,D=128,K=256,L=52,C=65536,W=4096;
constexpr int widths[][2]={{H,0},{H,A},{H,K},{H,K},{D,0},{D,0},{H,A},{A,H},{H,0},{H,0},{H,F},{H,F},{F,H},{H,0}};
struct Weight {const void* data; size_t bytes; int type;};
static_assert(sizeof(Weight)==24 && A+K==4352 && F==78*256);
#if KV_BITS == 16
using KV=__half;
#elif KV_BITS == 17
using KV=__nv_bfloat16;
#elif KV_BITS == 32
using KV=float;
#else
#error Specify KV_BITS
#endif
using BF=__nv_bfloat16;
#include "tree17.cuh"
struct Model {
 std::vector<void*> owned;
 Weight w[730];
 KV *kv[L]; float *work,*taps,*x,*a,*q,*k,*v,*g,*y,*b,*u,*f,*scores;
 void* quant;
 int pos=0,high=0; bool fresh=false;
 ~Model(){for(auto p:owned)cudaFree(p);}
 void* alloc(size_t bytes){
  void* p=nullptr;
  auto e=cudaMalloc(&p,bytes);
  if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
  owned.push_back(p);return p;
 }
 float* floats(size_t n){return static_cast<float*>(alloc(n*sizeof(float)));}
};
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static thread_local std::string error;
#define API extern "C" __declspec(dllexport)
API const char* muse_error(){return error.c_str();}

static Model* muse_create(const Weight* src,int n) try {
 if(!src||n!=730)throw std::runtime_error("expected 730 GPU tensors");
 auto m=std::make_unique<Model>();m->owned.reserve(820);
 for(int i=0;i<n;i++){
  int in=i<728?widths[i%14][0]:H,out=i<728?widths[i%14][1]:(i==728?0:V);
  auto t=src[i];
  size_t bytes=out?glimmer_qtype_row_bytes(t.type,in)*out:in*sizeof(float);
  if(!t.data||!bytes||bytes!=t.bytes||(!out&&t.type!=0))throw std::runtime_error("invalid weight "+std::to_string(i));
  auto p=m->alloc(bytes);check(cudaMemcpy(p,t.data,bytes,cudaMemcpyHostToDevice));m->w[i]={p,bytes,t.type};
 }
 for(int i=0;i<L;i++)m->kv[i]=static_cast<KV*>(m->alloc(sizeof(KV)*2*K*(i%4==3?C:W)));
 return m.release();
}catch(const std::exception& e){error=e.what();return nullptr;}

__device__ float reduce256(float t,bool peak){
 __shared__ float r[256];int j=threadIdx.x;
 r[j]=t;__syncthreads();
 for(int s=128;s;s>>=1){
  if(j<s)r[j]=peak?fmaxf(r[j],r[j+s]):r[j]+r[j+s];
  __syncthreads();
 }
 float ans=r[0];__syncthreads();return ans;
}
__global__ void norm(float* dst,const float* x,const float* w,int n,bool residual){
 int j=threadIdx.x,off=blockIdx.x*n;float ss=0;
 for(int i=j;i<n;i+=256)ss+=x[off+i]*x[off+i];
 float scale=rsqrtf(reduce256(ss,false)/n+(residual?1e-8f:1e-5f));
 for(int i=j;i<n;i+=256){
  float t=x[off+i]*scale*(w?w[i]:1.f);
  dst[off+i]=residual?dst[off+i]+t:t;
 }
}
template<bool trans> __global__ void storekv(float* q,float* k,const float* v,KV* kv,int p,int cap,const Tree17* tree=nullptr){
 if(tree)p=tree->base21;
 int row=blockIdx.y;q+=row*A;k+=row*K;v+=row*K;int logical=p+(tree?tree->level[row]:row);p+=row;
 int j=blockIdx.x*256+threadIdx.x;
 if(cap==W && j<(A+K)/2){
  float* r=j<A/2?q+2*j:k+(2*j-A);
  float s,c;sincosf(logical*powf(500000.f,-(j%64)/64.f),&s,&c);
  float x=r[0],y=r[1];r[0]=x*c-y*s;r[1]=x*s+y*c;
 }
 if(j<K)kv[(cap+p%cap)*K+j]=v[j];
 // The threads rotating a K pair also write that pair after rotation.
 if(j>=A/2 && j<(A+K)/2){
  int a=2*j-A;KV* dest=kv+(p%cap)*K+a;
  if constexpr(trans){kv[a*cap+p%cap]=k[a];kv[(a+1)*cap+p%cap]=k[a+1];}else{dest[0]=k[a];dest[1]=k[a+1];}
 }
}
__host__ __device__ inline bool safe_score(float& x,bool select){
 if(!isfinite(x))return false;
 if(select)x=20.f*tanhf(x*0.19611613513818404f/20.f);
 return true;
}
__global__ void softcap(float* x,int* bad,int skip){
 int i=256*blockIdx.x+threadIdx.x;
 if(i<V && !safe_score(x[blockIdx.y*V+i],blockIdx.y>=skip))atomicExch(bad,1);
}

#include <cstring>
bool mat22(int,const void*,const void*,float*,int,int,int,cudaStream_t,int);
bool tile_ff(int,const void*,const void*,float*,int,int);
bool wide_gemv(int,const void*,const void*,float*,int,int,int,cudaStream_t);
struct Packet { Decision value; int invalid; };
static_assert(sizeof(Packet)==76);
__global__ void anchor_id(int* dst,int id){*dst=id;}

#include <chrono>
constexpr int DK=1024,B=16,P18=64;
static_assert(B*32*C>=P18*V && B*32*C>=2*P18*F);
#include "plan18.hpp"

__global__ void embed(float* x,const BF* in,int n){
 int i=blockIdx.x*256+threadIdx.x;if(i<n)x[i]=float(in[i]);
}
__global__ void masks(float* dst,const BF* row){
 int i=blockIdx.x*256+threadIdx.x;
 dst[H+i]=float(row[i%H]);
}
__global__ void dense(const BF* w,const float* x,float* y,int n,int h){
 int r=blockIdx.y,j=blockIdx.x;float s=0;
 for(int i=threadIdx.x;i<n;i+=256)s+=float(w[j*n+i])*x[r*n+i];
 s=reduce256(s,false);if(!threadIdx.x)y[r*h+j]=s;
}
__global__ void conv(float* dst,const float* x,const float* delta,const float* base,int side){
 int c=blockIdx.x*256+threadIdx.x,r=blockIdx.y,i=r*H+c;
 auto d=delta+r*1664+side*832+c/16;auto b=base+side*2*H+c;
 float z=(b[0]+d[0])*x[i]+(r?(b[H]+d[416])*x[i-H]:0.f);
 if(side)dst[i]+=z;else dst[i]=z;
}
__global__ void draft_store(float* q,float* k,const float* v,KV* ring,int pos,bool trans40){
 int r=blockIdx.y,j=blockIdx.x*256+threadIdx.x,p=pos+r;
 int off=(p%W)*DK;
 if(j<DK)ring[W*DK+off+j]=v[r*DK+j];
 if(j>=A/2+DK/2||(!q&&j<A/2))return;
 bool query=j<A/2;
 int a=(j%64)+(query?j:j-A/2)/64*128;
 float* row=query?q+r*A:k+r*DK;
 float s,c;sincosf(p*powf(500000.f,-(j%64)/64.f),&s,&c);
 float u=row[a],w=row[a+64],l=u*c-w*s,h=u*s+w*c;
 if(query){row[a]=l;row[a+64]=h;}
 else if(trans40){ring[a*W+p%W]=l;ring[(a+64)*W+p%W]=h;}else{ring[off+a]=l;ring[off+a+64]=h;}
}
// Target rows read only their causal prefix. Draft rows can see the entire proposed block.
template<bool draft,bool trans=false>
__global__ void attend(float* y,const float* q,const float* gate,const KV* kv,int pos,int cap,float* workspace,const Tree17* tree=nullptr){
 if(tree)pos=tree->base21;
 int h=blockIdx.x,r=blockIdx.y,j=threadIdx.x,off=r*A+h*D;
 int p=pos+(tree?tree->level[r]:r),first=cap==W?max(0,p-2047):0;
 int n=(draft?pos+int(gridDim.y):p+1)-first;
 constexpr int stride=draft?DK:K;
 int kh=h/(draft?4:16)*D;
 float* s=workspace+(r*32+h)*C;
 float peak=-INFINITY;
 for(int i=j;i<n;i+=256){
  int slot=(tree&&first+i>=pos?pos+tree->path[r][first+i-pos]:first+i)%cap;auto key=kv+slot*stride+kh;
  float dot=0;
  for(int d=0;d<D;d++)dot+=q[off+d]*float(trans?kv[(kh+d)*cap+slot]:key[d]);
  s[i]=dot*rsqrtf(128.f);peak=fmaxf(peak,s[i]);
 }
 peak=reduce256(peak,true);float sum=0;
 for(int i=j;i<n;i+=256){s[i]=expf(s[i]-peak);sum+=s[i];}
 sum=reduce256(sum,false);
 if(j<D){
  float z=0;
  for(int i=0;i<n;i++)z+=s[i]*float(kv[(cap+(tree&&first+i>=pos?pos+tree->path[r][first+i-pos]:first+i)%cap)*stride+kh+j]);
  z/=sum;if(!draft)z/=1.f+expf(-gate[off+j]);y[off+j]=z;
 }
}
__global__ void ff(float* f,const float* u){
 int i=blockIdx.x*256+threadIdx.x;f[i]=u[i]*f[i]/(1.f+expf(-f[i]));
}
__device__ bool better(float a,int i,float b,int j){return a>b||(a==b&&i<j);}
#include "rank21.cuh"
#include "dense29.cuh"
__global__ void top(const float* scores,int* ids,int count,int* bad,int vocab=V){
 int j=threadIdx.x,r=blockIdx.x;
 __shared__ float val[256];__shared__ int ix[256];
 float limit=INFINITY;int last=-1;
 for(int rank=0;rank<count;rank++){
  float best=-INFINITY;int win=V;
  for(int i=j;i<vocab;i+=256){
   float z=scores[r*vocab+i];
   if(!isfinite(z)){atomicExch(bad,1);continue;}
   if(better(limit,last,z,i)&&better(z,i,best,win)){best=z;win=i;}
  }
  val[j]=best;ix[j]=win;__syncthreads();
  for(int t=128;t;t>>=1){
   if(j<t&&better(val[j+t],ix[j+t],val[j],ix[j])){val[j]=val[j+t];ix[j]=ix[j+t];}
   __syncthreads();
  }
  limit=val[0];last=ix[0];if(!j)ids[r*count+rank]=last==V?0:last;__syncthreads();
 }
}
__global__ void chain(const int* ids,const float* scores,const float* gate,const BF* pred,const BF* succ,int* candidates,int n,int* bad){
 __shared__ float dot[256];
 int j=threadIdx.x;
 for(int r=0;r<n;r++){
  int prev=candidates[r];
  for(int h=0;h<16;h++){
   int id=ids[r*16+h];float v=float(pred[prev*256+j])*gate[r*256+j]*float(succ[id*256+j]);
   float s=reduce256(v,false);
   if(!j)dot[h]=s+scores[r*V+id];
  }
  __syncthreads();
  if(!j){
   int win=V;float best=-INFINITY;
   for(int h=0;h<16;h++){
    int id=ids[r*16+h];if(!isfinite(dot[h]))atomicExch(bad,1);
    if(better(dot[h],id,best,win)){best=dot[h];win=id;}
   }
   candidates[r+1]=win==V?0:win;
  }
  __syncthreads();
 }
}
__global__ void commit(const int* candidates,const int* best,int depth,Decision* r){
 *r=decide(candidates+1,best,depth);
}
#include "probe.cuh"
static void barrier(){check(cudaStreamSynchronize(nullptr));}
#include "meter.hpp"
bool checked_head(int,const void*,const void*,float*,int,int*);
#include "calibrate22.cuh"
#include "layout24.cuh"
template<bool draft,bool trans=false>
__device__ __forceinline__ void fallback30(float* y,const float* q,const float* gate,const KV* kv,int pos,int cap,float* workspace,const Tree17* tree=nullptr){
 if(tree)pos=tree->base21;
 int h=blockIdx.x,r=blockIdx.y,j=threadIdx.x,off=r*A+h*D;
 int p=pos+(tree?tree->level[r]:r),first=cap==W?max(0,p-2047):0;
 int n=(draft?pos+int(gridDim.y):p+1)-first;
 constexpr int stride=draft?DK:K;
 int kh=h/(draft?4:16)*D;
 float* s=workspace+(r*32+h)*C;
 float peak=-INFINITY;
 for(int i=j;i<n;i+=256){
  int slot=(tree&&first+i>=pos?pos+tree->path[r][first+i-pos]:first+i)%cap;auto key=kv+slot*stride+kh;
  float dot=0;
  for(int d=0;d<D;d++)dot+=q[off+d]*float(trans?kv[(kh+d)*cap+slot]:key[d]);
  s[i]=dot*rsqrtf(128.f);peak=fmaxf(peak,s[i]);
 }
 peak=reduce256(peak,true);float sum=0;
 for(int i=j;i<n;i+=256){s[i]=expf(s[i]-peak);sum+=s[i];}
 sum=reduce256(sum,false);
 if(j<D){
  float z=0;
  for(int i=0;i<n;i++)z+=s[i]*float(kv[(cap+(tree&&first+i>=pos?pos+tree->path[r][first+i-pos]:first+i)%cap)*stride+kh+j]);
  z/=sum;if(!draft)z/=1.f+expf(-gate[off+j]);y[off+j]=z;
 }
}
#include "attention30.cuh"
#include "chunk40.cuh"
#include "draft46.cuh"
struct State36;
State36* create36();
void destroy36(State36*);
bool project36(State36*,int,int,const void*,size_t,const float*,float*,int,int,int,cudaStream_t,bool,const float*);
#include "attention47.h"
constexpr int Max36=2048;
static_assert(Max36+2048<=W && W%Max36==0);
#include "merge80.cuh"
static_assert(B==16 && C==65536 && W==4096 && 2*Max36*F >= B*2*(C/64)*2080);
struct Engine {
 int batch36=0,arm37=0; bool fused41=false; int route45=0; bool draft40=false,target40=false; bool shared38=false;
 std::unique_ptr<State36,void(*)(State36*)> pre36{nullptr,destroy36};
 bool large36(int n) const {return batch36 && n>2048;}

 int mode30=0,wide33=0;
 int arm29=0;
#include "pack24.inc"
#include "cache27.inc"
#include "cache35.inc"
 int arm22=0;
 Plan22 plan22;
 int width22(int type,int k,int n,int t){
  if(arm22){
   auto it=plan22.widths.find({type,k,n,t});
   if(it!=plan22.widths.end())return it->second;
  }
  return reference22(n,t);
 }
 void setup22(int arm){
  if(arm==1){
   Plan22 fresh;Events22 ev;
   check(cudaEventCreate(&ev.start));check(cudaEventCreate(&ev.stop));
   for(int t:{8,16,64}){
    for(int l=0;l<L;l++)for(int r:{1,6,7,10,11,12})
     probe22(fresh,m,m->w[l*14+r],widths[r][0],widths[r][1],t,bad,ev);
    if(t<=16)probe22(fresh,m,m->w[729],H,V,t,bad,ev);
    if(t==16){
     auto w=df+6;
     for(int r:{6,5,10,11,12,14}){
      if(r==10)continue;
      int k=r==5?A:r==11?F:H;
      int n=r==5||r==11?H:r==6?A:F;
      probe22(fresh,m,w[r],k,n,t,bad,ev);
     }
    }
   }
   check(cudaStreamSynchronize(nullptr));check(cudaMemset(bad,0,4));
   calibrated22=fresh;
  }
  if(arm){
   if(calibrated22.tested==0)throw std::runtime_error("empty calibration");
   plan22=calibrated22;
  }
  arm22=arm;
 }

 int path21=0,rankCalls21=0,graphs21=0,replays21=0;
 int* parts21=nullptr;
 cudaStream_t stream21=nullptr;
 cudaGraphExec_t exec21[10]={};
 int hits21[10]={},extra21[10]={};

 int mode25=0,wide25=0,accepted25=0;int gain19=-1; int mode18=0,blocks18=0,draft18=0,extra18=0,wide18=0; int arm=0,lastfork=0,lastused=0;
 Tree17 *tree=nullptr,*active17=nullptr;
 int* map17=nullptr;
 Weight short17{};
 void vocab17(const int* h,int n){
  if(!arm)return;
  if(!tree){
   tree=(Tree17*)m->alloc(sizeof(Tree17));
   check(cudaMemset(tree,0,sizeof(Tree17)));
   check(cudaMemcpy(tree->rings,m->kv,sizeof(m->kv),cudaMemcpyHostToDevice));
  }
  if(arm!=2)return;
  const auto full=m->w[729];
  const int bytes=H/256*136;
  if(full.type!=23||full.bytes!=size_t(V)*bytes)throw std::runtime_error("IQ4_XS required");
  if(!map17){
   map17=(int*)m->alloc(Short17*4);
   short17=Weight{m->alloc(size_t(Short17)*bytes),size_t(Short17)*bytes,23};
  }
  // Rank prefix plus control IDs and the current prompt, never reference answers.
  std::vector<unsigned char> set(V,0);int total=0;
  for(int j=200000;j<V;j++){set[j]=1;++total;}
  for(int j=0;j<n&&total<Short17;j++){
   int id=h[j];if(id<0||id>=V)throw std::runtime_error("id");
   if(!set[id]){set[id]=1;total++;}
  }
  std::vector<int> list;list.reserve(Short17);
  for(int j=0;j<V;j++){
   if(!set[j]&&total<Short17){set[j]=1;++total;}
   if(set[j])list.push_back(j);
  }
  if(list.size()!=Short17)throw std::runtime_error("vocab");
  check(cudaMemcpy(map17,list.data(),4*Short17,cudaMemcpyHostToDevice));
  gather17<<<Short17,256>>>((const uint4*)full.data,(uint4*)short17.data,map17,bytes/16);
  check(cudaGetLastError());
 }
 Meter meter;
 bool fused=false;
 bool last_only=false, timing=false;
 double phases[4]={}; // complete tiles, partial tiles, head, ingest
 int counts[4]={};
 using Timer=std::chrono::steady_clock;
 Timer::time_point mark;
 void phase(int i){
  if(!timing || started)return;
  check(cudaStreamSynchronize(nullptr));
  auto now=Timer::now();
  if(i>=0){phases[i]+=std::chrono::duration<double,std::milli>(now-mark).count();++counts[i];}
  mark=now;
 }
 std::unique_ptr<Model> owner;
 Model* m;
 Weight df[81];
 const uint16_t* host;
 KV* dk[5];BF *emb,*maskrow;
 float *delta,*gates,*context,*pending;
 int *ids,*best,*candidates,*bad;
 Decision* decision;
 Packet* packet;
 uint16_t* stage=nullptr;
 bool specialized=true;
 int variant=0,tc_calls=0;bool target14=false;
 int experiment=0,hits8=0; 
 bool uniform_kv=false;
 Sink sink=nullptr;
 int channel=0;
 int* scratch=nullptr;
 float* scales=nullptr;
 void kv_mul(Weight w,float* y,int n){
  if(uniform_kv&&specialized&&unified_kv(w.type,w.data,m->quant,y,H,K,n)){
   if(diagnostic)++hits;
   return;
  }
  mul(w,m->a,y,H,K,n,true);
 }
 void probe_row(Probe& p,Weight* w,int l,int j,int n,int phase){
  int pos=m->pos+j,cap=l%4==3?C:W;
  auto cp=[](auto& dst,const void* src){check(cudaMemcpy(dst,src,sizeof(dst),cudaMemcpyDeviceToHost));};
  if(phase==0){
   if(w[2].type!=8||w[3].type!=8)throw std::runtime_error("probe requires Q8_0 K/V");
   p.layer=l;p.pos=pos;p.start=m->pos;p.rows=n;p.channel=channel<0?(pos==3?133:pos==5?94:pos==706?234:0):channel;
   p.split=specialized&&!uniform_kv&&(n==4||n==8||n==16)?1:8;
   auto q=static_cast<const unsigned char*>(m->quant)+j*208*36;
   cp(p.input,m->a+j*H);cp(p.q81,q);cp(p.key,m->k+j*K);cp(p.value,m->v+j*K);
   for(int side=0;side<2;side++){
    auto v=static_cast<const unsigned char*>(w[2+side].data)+size_t(p.channel)*208*34;
    observe_terms<<<1,256>>>(v,q,scratch,scales);check(cudaGetLastError());
    cp(p.dots[side],scratch);cp(p.scales[side],scales);
   }
  }else if(phase==1)cp(p.normal,m->k+j*K);
  else{
   cp(p.rotated,m->k+j*K);
   for(int side=0;side<2;side++)cp(p.stored[side],m->kv[l]+(side*cap+pos%cap)*K);
   if(sink(&p,sizeof(p))!=1)throw std::runtime_error("trace sink failed");
  }
 }
 int prefill_mode=-1, hits=0;
 bool diagnostic=false;
 float* trace=nullptr; // synchronous host buffer: hidden, raw, capped

 ~Engine(){for(auto g:exec21)if(g)cudaGraphExecDestroy(g);if(stage){cudaStreamSynchronize(nullptr);cudaFreeHost(stage);}}
 Policy policy;
 int deferred=0,mask;
 bool failed=false,started=false,plain=false;
 static const float* vec(Weight w){return static_cast<const float*>(w.data);}
 static const BF* bf(Weight w){return static_cast<const BF*>(w.data);}
 void init(const Weight* target,const Weight* draft,const uint16_t* tokens,int maskid,bool baseline){
  owner.reset(muse_create(target,730));m=owner.get();
  if(!m)throw std::runtime_error(error);
  m->owned.reserve(960);
  host=tokens;mask=maskid;plain=baseline;
  // Actual Muse draft GGUF order, verified by the Python loader.
  const int sz[]={4*H,144*(5*H/256)*H,4*H,2*H*256,2*V*256,2*V*256,
    16*H,2*H*1664,144*(H/256)*DK,4*D,4*H,144*(A/256)*H,144*(H/256)*A,4*D,144*(H/256)*DK,
    16*H,2*H*1664,144*(F/256)*H,144*(H/256)*F,4*H,144*(H/256)*F};
  const int types[]={0,12,0,30,30,30,0,30,12,0,0,12,12,0,12,0,30,12,12,0,12};
  for(int i=0;i<81;i++){
   auto t=draft[i];int j=i<6?i:6+(i-6)%15;
   if(!t.data||t.bytes!=size_t(sz[j])||t.type!=types[j])throw std::runtime_error("draft tensor "+std::to_string(i));
   auto p=m->alloc(t.bytes);check(cudaMemcpy(p,t.data,t.bytes,cudaMemcpyHostToDevice));df[i]={p,t.bytes,t.type};
  }
  for(auto &p:dk)p=static_cast<KV*>(m->alloc(2*W*DK*sizeof(KV)));
  auto arr=[&](int n){return m->floats(Max36*n);};
  m->x=arr(H);m->a=arr(H);m->q=arr(A);m->k=arr(DK);m->v=arr(DK);m->y=arr(A);m->g=arr(A);
  static_assert(32*C>=V && 32*C>=2*F);
  m->work=m->floats(std::max(B*32*C,2*Max36*F));m->scores=m->work;m->u=m->work;m->f=m->work+Max36*F;
  m->b=arr(H);m->taps=arr(5*H);
  m->quant=m->alloc(P18*5*H/32*36);
  maskrow=static_cast<BF*>(m->alloc(H*2));
  check(cudaMemcpy(maskrow,host+size_t(mask)*H,H*2,cudaMemcpyHostToDevice));
  emb=static_cast<BF*>(m->alloc(Max36*H*2));delta=m->floats(B*1664);gates=m->floats(B*256);context=m->a;
  pending=m->floats(32*5*H);
  ids=(int*)m->alloc(B*16*4);best=(int*)m->alloc(B*4);candidates=(int*)m->alloc((B+1)*4);
  packet=(Packet*)m->alloc(sizeof(Packet));
  decision=&packet->value;bad=&packet->invalid;
  check(cudaMallocHost((void**)&stage,B*H*2));
 }
 void mul(Weight t,const float* x,float* y,int in,int out,int n,bool reuse=false){
  if(n>P18){
   int pitch37=0;
   if(started||!pre36||n>batch36)throw std::runtime_error("input dispatch");
   if(t.type>=1000){
    t.type-=1000;
    if(!target14||!scratch24||!bytes24(t.type))throw std::runtime_error("input layout");
    if(arm37)pitch37=(bytes24(t.type)+15)&~15;
    else layout24<true><<<(t.bytes+1023)/1024,256,0,stream21>>>(static_cast<const unsigned*>(t.data),scratch24,in/512,out,bytes24(t.type)/4);
    if(!pitch37)t.data=scratch24;
   }
   int padded=route45 && reused==W && (route45==2 || m->pos>W) ? n : (n+127)/128*128;
   if(n<padded && !(shared38&&reuse))check(cudaMemsetAsync(const_cast<float*>(x)+size_t(n)*in,0,size_t(padded-n)*in*sizeof(float),stream21));
   if(!project36(pre36.get(),pitch37,t.type,t.data,t.bytes,x,y,in,out,padded,stream21,shared38&&reuse,fused41?(x==m->f?m->u:x==m->y?m->g:nullptr):nullptr))
    throw std::runtime_error("NVFP4 projection "+std::to_string(t.type));
   return;
  }
  if(arm29&&!target14&&t.type==30&&in==H&&out==1664&&n==16){
   if(arm29==1)exact29<<<1664,256,0,stream21>>>(bf(t),x,y);
   else{
    auto temp=static_cast<BF*>(m->quant);
    bf29<<<H*16/256,256,0,stream21>>>(x,temp);
    tensor29<<<1664/16,32,0,stream21>>>(bf(t),temp,y);
   }
   return;
  }
  if(t.type==30){dense<<<dim3(out,n),256,0,stream21>>>(bf(t),x,y,in,out);return;}
  if(!reuse)glimmer_quantize_q8_1(x,m->quant,in,n,stream21);
  if(t.type>=1000){
   t.type-=1000;
   if(!scratch24||!target14||!bytes24(t.type))throw std::runtime_error("layout24 dispatch");
   if(n>=4){
    if(!mat24(t.type,t.data,m->quant,y,in,out,n,stream21,(!started && n>16 && wide33 && (wide33==2 || n>32)) ? -32 : width22(t.type,in,out,n)))throw std::runtime_error("mat24");
    ++tc_calls;if(n==P18)++wide18;
    if(!((in==H&&out==F)||(in==F&&out==H)))++extra18;
    return;
   }
   layout24<true><<<(t.bytes+1023)/1024,256,0,stream21>>>(static_cast<const unsigned*>(t.data),scratch24,in/512,out,bytes24(t.type)/4);
   t.data=scratch24;
  }
  if(variant==2 && route18(mode18,target14,in,out,n) && mat22(t.type,t.data,m->quant,y,in,out,n,stream21,width22(t.type,in,out,n))){++tc_calls;
   if(n==P18)++wide18;
   if(!target14)++draft18;
   else if(!((in==H&&out==F)||(in==F&&out==H)))++extra18;
   return;}
  if(n>B){
   // Preserve 16-row reduction for narrow K/V and unsupported TC types.
   if(n>P18 || (n!=P18 && arm22!=2))throw std::runtime_error("unexpected projection tile");
   for(int r=0;r<n;r+=B){
    int rows=part22(n-r);
    auto q=static_cast<const unsigned char*>(static_cast<const void*>(m->quant))+size_t(r)*(in/32)*36;
    if(!(specialized && wide_gemv(t.type,t.data,q,y+r*out,in,out,rows,stream21)) &&
       !glimmer_gemv_q8_1(t.type,t.data,q,y+r*out,in,out,rows,stream21))
      throw std::runtime_error("projection tile failed");
   }
   return;
  }
  if(experiment==1 && !started && specialized && n==16 &&
     ((in==H && out==F)||(in==F && out==H))){
   if(tile_ff(t.type,t.data,m->quant,y,in,out)){++hits8;return;}
  }
  if(specialized && wide_gemv(t.type,t.data,m->quant,y,in,out,n,stream21)){
   if(diagnostic)++hits;
   return;
  }
  if(!glimmer_gemv_q8_1(t.type,t.data,m->quant,y,in,out,n,stream21))throw std::runtime_error("projection failed");
 }
 std::vector<uint16_t> prefill=std::vector<uint16_t>(Max36*H);
 void gather(const int* h,int n){
  auto buf=started?stage:prefill.data();
  for(int i=0;i<n;i++){
   if(h[i]<0||h[i]>=V)throw std::runtime_error("token out of range");
   std::memcpy(buf+i*H,host+size_t(h[i])*H,H*2);
  }
  if(started)check(cudaMemcpyAsync(emb,buf,size_t(n)*H*2,cudaMemcpyHostToDevice));
  else check(cudaMemcpy(emb,buf,size_t(n)*H*2,cudaMemcpyHostToDevice));
  embed<<<n*H/256,256>>>(m->x,emb,n*H);
 }
 void ingest(float* taps,int pos,int n){
  mul(df[1],taps,context,5*H,H,n);
  norm<<<n,256>>>(context,context,vec(df[0]),H,false);
  for(int i=0;i<5;i++){
   auto w=df+6+i*15;
   mul(w[2],context,m->k,H,DK,n);mul(w[8],context,m->v,H,DK,n,true);
   norm<<<n*8,256>>>(m->k,m->k,vec(w[3]),D,false);
   draft_store<<<dim3(10,n),256>>>(nullptr,m->k,m->v,dk[i],pos,draft40);
  }
  check(cudaGetLastError());
 }
 void flush(){
  for(int j=0;j<deferred;j+=B)ingest(pending+j*5*H,m->pos-deferred+j,std::min(B,deferred-j));
  deferred=0;
 }
 void propose(int* h,int depth){
  anchor_id<<<1,1>>>(candidates,h[0]);
  gather(h,1);masks<<<(B-1)*H/256,256>>>(m->x,maskrow);
  // Draft is noncausal, so maintain its trained 16-row shape even for shallow verification.
  for(int i=0;i<5;i++){
   auto w=df+6+i*15;
   norm<<<B,256>>>(m->a,m->x,vec(w[4]),H,false);
   mul(w[1],m->a,delta,H,1664,B);
   conv<<<dim3(H/256,B),256>>>(m->b,m->a,delta,vec(w[0]),0);
   mul(w[6],m->b,m->q,H,A,B);mul(w[2],m->b,m->k,H,DK,B,true);mul(w[8],m->b,m->v,H,DK,B,true);
   norm<<<B*32,256>>>(m->q,m->q,vec(w[7]),D,false);
   norm<<<B*8,256>>>(m->k,m->k,vec(w[3]),D,false);
   draft_store<<<dim3(10,B),256>>>(m->q,m->k,m->v,dk[i],m->pos,draft40);
   if(draft40 && m->pos>=2048){
    int start=(m->pos-2047)&~63;
    int parts=(m->pos+B-start+63)/64;
    draftParts46<<<dim3(parts,4,8),32>>>(m->work,m->q,dk[i],m->pos);
    draftMerge46<<<dim3(32,B),128>>>(m->y,m->work,parts);
   }else if(draft40)attend<true,true><<<dim3(32,B),256>>>(m->y,m->q,nullptr,dk[i],m->pos,W,m->work);else attend<true><<<dim3(32,B),256>>>(m->y,m->q,nullptr,dk[i],m->pos,W,m->work);
   mul(w[5],m->y,m->b,A,H,B);
   conv<<<dim3(H/256,B),256>>>(m->x,m->b,delta,vec(w[0]),1);
   norm<<<B,256>>>(m->a,m->x,vec(w[13]),H,false);
   mul(w[10],m->a,delta,H,1664,B);
   conv<<<dim3(H/256,B),256>>>(m->b,m->a,delta,vec(w[9]),0);
   mul(w[12],m->b,m->f,H,F,B);mul(w[14],m->b,m->u,H,F,B,true);
   ff<<<B*F/256,256>>>(m->f,m->u);
   mul(w[11],m->f,m->b,F,H,B);
   conv<<<dim3(H/256,B),256>>>(m->x,m->b,delta,vec(w[9]),1);
  }
  int tile=(specialized && (depth==3||depth==7||depth==15))?depth+1:depth;
  int skip=tile-depth;
  norm<<<tile,256>>>(m->a,m->x+(1-skip)*H,vec(df[2]),H,false);
  int vocab=arm==2?Short17:V;
  mul(arm==2?short17:m->w[729],m->a,m->scores,H,vocab,tile);
  if(path21){
   auto scores=m->scores+skip*vocab;
   rank21<false><<<dim3(Parts21,depth),256>>>(scores,parts21,ids,bad);
   rank21<true><<<dim3(1,depth),Parts21>>>(scores,parts21,ids,bad);
   ++rankCalls21;
  }else top<<<depth,256>>>(m->scores+skip*vocab,ids,16,bad,vocab);
  mul(df[3],m->a+skip*H,gates,H,256,depth);
  if(arm&&mode25)grow25<<<1,512>>>(tree,candidates,ids,m->scores+skip*vocab,gates,bf(df[4]),bf(df[5]),map17,vocab,depth,bad,m->pos,mode25);
  else if(arm)grow17<<<1,512>>>(tree,candidates,ids,m->scores+skip*vocab,gates,bf(df[4]),bf(df[5]),map17,vocab,depth,bad,m->pos);
  else chain<<<1,256>>>(ids,m->scores+skip*V,gates,bf(df[4]),bf(df[5]),candidates,depth,bad);
  check(cudaGetLastError());check(cudaMemcpy(h,candidates,4*(depth+1+(mode18>=5 && depth==15)),cudaMemcpyDeviceToHost));
 }
 void verify(const int* h,int n,bool with_head){target14=true;
  gather(h,n);
  // The host gather and embedding copy run on the default stream before replay.
  if(path21==2 && active17 && started && with_head && (n==8||n==16)
     && !diagnostic&&!trace&&!sink&&!timing&&!meter.active&&!uniform_kv&&specialized){
   int idx=(n==16)+2*bucket80();
   if(!exec21[idx]){
    cudaStream_t capture=nullptr;cudaGraph_t graph=nullptr;
    check(cudaStreamCreateWithFlags(&capture,cudaStreamNonBlocking));
    auto begin=cudaStreamBeginCapture(capture,cudaStreamCaptureModeThreadLocal);
    if(begin!=cudaSuccess){cudaStreamDestroy(capture);check(begin);}
    int old=tc_calls,prev=extra18;
    stream21=capture;
    try{body21(n,true);}
    catch(...){
     stream21=nullptr;cudaStreamEndCapture(capture,&graph);
     if(graph)cudaGraphDestroy(graph);cudaStreamDestroy(capture);throw;
    }
    stream21=nullptr;
    auto end=cudaStreamEndCapture(capture,&graph);
    cudaStreamDestroy(capture);check(end);
    auto status=cudaGraphInstantiate(&exec21[idx],graph,0);
    cudaGraphDestroy(graph);check(status);
    hits21[idx]=tc_calls-old;extra21[idx]=extra18-prev;++graphs21;
   }else{tc_calls+=hits21[idx];extra18+=extra21[idx];}
   check(cudaGraphLaunch(exec21[idx],nullptr));++replays21;
  }else body21(n,with_head);
  target14=false;
 }
 int bucket80()const{
  if(!target40||!active17||m->pos<2048)return 0;
  int end=m->pos+B;
  return end<=8192?1:end<=16384?2:end<=32768?3:4;
 }
 void body21(int n,bool with_head){
  norm<<<n,256,0,stream21>>>(m->x,m->x,nullptr,H,false);
  meter.end(0);
  for(int l=0;l<L;l++){
   auto w=m->w+l*14;
   norm<<<n,256,0,stream21>>>(m->a,m->x,vec(w[0]),H,false);
   mul(w[1],m->a,m->q,H,A,n);meter.end(1,l);kv_mul(w[2],m->k,n);kv_mul(w[3],m->v,n);meter.end(2,l);
   std::unique_ptr<Probe[]> probes;
   if(sink&&watch_layer(l)){
    for(int j=0;j<n;j++)if(watch_pos(m->pos+j)){
     if(!probes)probes.reset(new Probe[n]);
     probe_row(probes[j],w,l,j,n,0);
    }
   }
   norm<<<n*32,256,0,stream21>>>(m->q,m->q,vec(w[4]),D,false);
   norm<<<n*2,256,0,stream21>>>(m->k,m->k,vec(w[5]),D,false);
   if(probes)for(int j=0;j<n;j++)if(watch_pos(m->pos+j))probe_row(probes[j],w,l,j,n,1);
   int cap=l%4==3?C:W;
   if(variant)storekv<true><<<dim3(9,n),256,0,stream21>>>(m->q,m->k,m->v,m->kv[l],m->pos,cap,active17);else for(int j=0;j<n;j++)storekv<false><<<9,256,0,stream21>>>(m->q+j*A,m->k+j*K,m->v+j*K,m->kv[l],m->pos+j,cap);
   if(probes)for(int j=0;j<n;j++)if(watch_pos(m->pos+j))probe_row(probes[j],w,l,j,n,2);
   mul(w[6],m->a,m->g,H,A,n,true);meter.end(3,l);
   if(n>P18){
    if(active17||!attention47(m->q,m->kv[l],m->y,fused41?nullptr:m->g,m->pos,n,cap,stream21,PIPE2_ATTENTION_ROWS))
     throw std::runtime_error("prefill attention");
   }else if(variant){
    for(int row=0;row<n;row+=B)
    if(mode30!=0){
     if(bucket80()){
      int parts=cap==W?33:(128<<(bucket80()-1));
      if(n>B || m->pos>C-B)throw std::runtime_error("long attention bounds");
      chunk40<<<dim3(parts,n,2),32,0,stream21>>>(m->work,m->q,m->kv[l],cap,active17);
      if(parts>128)merge80<<<dim3(32,n),256,0,stream21>>>(m->y,m->g,m->work,parts,active17,bad);
      else merge40<<<dim3(32,n),128,0,stream21>>>(m->y,m->g,m->work,parts,cap,active17);
     }else if(mode30==2 && m->pos+row>1024-B){
     attention35<<<dim3(32,std::min(B,n-row)),256,0,stream21>>>(m->y+row*A,m->q+row*A,m->g+row*A,m->kv[l],m->pos+row,cap,m->work,active17);
     }else{
     attention30<<<dim3(32,std::min(B,n-row)),256,0,stream21>>>(m->y+row*A,m->q+row*A,m->g+row*A,m->kv[l],m->pos+row,cap,m->work,active17);
     }
    }else{
     attend<false,true><<<dim3(32,std::min(B,n-row)),256,0,stream21>>>(m->y+row*A,m->q+row*A,m->g+row*A,m->kv[l],m->pos+row,cap,m->work,active17);
    }
   }else attend<false><<<dim3(32,n),256,0,stream21>>>(m->y,m->q,m->g,m->kv[l],m->pos,cap,m->work);meter.end(4,l);
   mul(w[7],m->y,m->b,A,H,n);
   norm<<<n,256,0,stream21>>>(m->x,m->b,vec(w[8]),H,true);
   norm<<<n,256,0,stream21>>>(m->a,m->x,vec(w[9]),H,false);meter.end(5,l);
   mul(w[10],m->a,m->f,H,F,n);mul(w[11],m->a,m->u,H,F,n,true);meter.end(6,l);
   if(!fused41||n<=P18)ff<<<n*F/256,256,0,stream21>>>(m->f,m->u);meter.end(7,l);
   mul(w[12],m->f,m->b,F,H,n);
   norm<<<n,256,0,stream21>>>(m->x,m->b,vec(w[13]),H,true);meter.end(8,l);
   if(!plain&&!policy.disabled&&l>=1&&(l-1)%12==0&&(l-1)/12<5)
    check(cudaMemcpy2DAsync(m->taps+(l-1)/12*H,5*H*4,m->x,H*4,H*4,n,cudaMemcpyDeviceToDevice,stream21));meter.end(9,l);
   check(cudaGetLastError());
  }
  if(!started && !diagnostic)phase(n==B?0:1);
  if(with_head && arm22==2 && !started && n>B){
   // Use only the final sub-tile for logits. Keep the same head width as the reference.
   int off=head22(n),rows=n-off;
   norm<<<rows,256>>>(m->a,m->x+off*H,vec(m->w[728]),H,false);
   mul(m->w[729],m->a,m->scores,H,V,rows);
   softcap<<<dim3((V+255)/256,rows),256>>>(m->scores,bad,0);
   top<<<1,256>>>(m->scores+(rows-1)*V,best,1,bad);
   check(cudaGetLastError());
  }else if(with_head){
   const int skip=(!started && last_only && !diagnostic && !trace)?n-1:0;
   const int selected=n-skip;
   norm<<<n,256,0,stream21>>>(m->a,m->x,vec(m->w[728]),H,false);
   if(trace)check(cudaMemcpy(trace,m->a,H*sizeof(float),cudaMemcpyDeviceToHost));
   meter.end(10);
   bool use=fused&&!started&&last_only&&specialized&&!diagnostic&&!trace;
   if(use){
    glimmer_quantize_q8_1(m->a,m->quant,H,n,nullptr);
    check(cudaMemsetAsync(m->scores+skip*V,0,V*sizeof(float)));
    if(!checked_head(m->w[729].type,m->w[729].data,m->quant,m->scores+skip*V,n,bad))throw std::runtime_error("checked head");
   }else mul(m->w[729],m->a,m->scores,H,V,n);
   meter.end(11);
   if(trace)check(cudaMemcpy(trace+H,m->scores,V*sizeof(float),cudaMemcpyDeviceToHost));
   if(use)softcap<<<dim3((V+255)/256,1),256,0,stream21>>>(m->scores+skip*V,bad,0);
   else softcap<<<dim3((V+255)/256,n),256,0,stream21>>>(m->scores,bad,skip);
   meter.end(12);
   if(arm29&&started&&selected<=B){
    best29<false><<<dim3(256,selected),256,0,stream21>>>(m->scores+skip*V,parts21,best+skip,bad);
    best29<true><<<dim3(1,selected),256,0,stream21>>>(m->scores+skip*V,parts21,best+skip,bad);
   }else top<<<selected,256,0,stream21>>>(m->scores+skip*V,best+skip,1,bad);meter.end(13);
   if(trace)check(cudaMemcpy(trace+H+V,m->scores,V*sizeof(float),cudaMemcpyDeviceToHost));
   check(cudaGetLastError());
  }
  target14=false;
 }
 void sync(){
  int b=0;check(cudaGetLastError());check(cudaMemcpy(&b,bad,4,cudaMemcpyDeviceToHost));
  if(b)throw std::runtime_error("nonfinite logits");
 }
 int anchor=-1;
 std::vector<int> previous;
 int first_token=-1,reused=0;
 double draft_ms=0,verify_ms=0,update_ms=0;
 // Reuse only prompt KV from identical complete prefill tiles. Decoded KV
 // may have a different reduction order or a missing draft projection.
 void reseed(const int* h,int n){
  if(!started||plain||diagnostic||timing||meter.target!=-1||n<1||n>=C)
   throw std::runtime_error("invalid session");
  if(restore35(h,n))return;
  int same=0;
  // A speculative burst can write 16 rows ahead in the local rings.
  if(m->pos<=W-B && !large36(n) && !large36(int(previous.size())))
   while(same<n&&same<int(previous.size())&&h[same]==previous[same])++same;
  bool exact=same==n&&n==int(previous.size());
  if(!exact&&restore27(h,n))return;
  reused=exact?n:(arm22==2?prefix22(same,n):reuse18(mode18,same,n,int(previous.size())));
  deferred=0;policy=Policy{};m->pos=reused;
  if(exact){anchor=first_token;return;}
  started=false;anchor=-1;
  seed(h+reused,n-reused);
 }
 void seed(const int* h,int n){
  if(started||n<=0||n>=C)throw std::runtime_error("invalid prompt");
  check(cudaMemset(bad,0,4));
  if(meter.target>=(n+B-1)/B||(meter.target!=-1&&timing)||((meter.target!=-1||fused)&&(diagnostic||trace)))throw std::runtime_error("profile conflict");
  const bool decode_mode=specialized;
  if(prefill_mode>=0)specialized=prefill_mode!=0;
  if(fused&&(!last_only||!specialized))throw std::runtime_error("fused mode");
  for(int j=0;j<n;){
   int count=arm22==2?tile22(n-j):tile18(mode18,n-j,diagnostic||trace||sink||timing||uniform_kv);
   const bool restored45=reused==W && route45!=0;
   const bool pad38=arm37==2 && reused==0;
   if(large36(m->pos+n-j) && n-j>=((pad38||restored45)?65:128)){
    if(!pre36)pre36.reset(create36());
    int left=n-j;
    bool exact45=restored45 && (route45==1 || left<128);
    count=std::min(batch36,(pad38||exact45)?left:left/128*128);
    if(m->pos<W)count=std::min(count,W-m->pos);
   }
   if(count==P18)++blocks18;
   meter.target=meter.data.empty() && n==701 && j==0?0:-1;meter.begin(j/B,count);
   phase(-1);
   verify(h+j,count,j+count==n);
   if(j+count==n)phase(2);
   if(!plain){ingest(m->taps,m->pos,count);phase(3);}
   if(!plain)meter.end(14);
   m->pos+=count;
   j+=count;
   if(save35 && m->pos==W && j<n)capture35(h+(j-W));
   if(j==n)check(cudaMemcpy(&anchor,best+(arm22==2 && count>B?0:count-1),4,cudaMemcpyDeviceToHost));
  }
  sync();meter.end(15);meter.active=false;specialized=decode_mode;started=true;
 }
 Decision next(int room,int& depth,double& ms){
  if(!started||room<=0||m->pos>=C||terminal(anchor))throw std::runtime_error("round outside request");
  room=std::min(room,C-m->pos);
  depth=plain||C-m->pos<B?0:policy.choose(room);
  if(arm)depth=room<4||C-m->pos<B?0:room<8?3:room<16?7:policy.depth;
  lastfork=lastused=wide25=accepted25=0;
  int h[B+1]={anchor};Decision result{};
  using Clock=std::chrono::steady_clock;
  auto start=Clock::now();
  check(cudaMemset(bad,0,4));
  gain19=-1;
  if(depth){
   if(mode18>=5 && room>=16)depth=15;
   flush();propose(h,depth);
   if(mode18>=5 && depth==15){
    gain19=h[B];
    if(gain19<0||gain19>8000)throw std::runtime_error("invalid tree mass");
    if(mode18==6 && gain19<(mode27==2?300:220))depth=7;
   }
  }
  auto proposed=Clock::now();
  active17=depth?tree:nullptr;
  verify(h,depth+1,true);
  active17=nullptr;
  if(arm&&depth)accept17<<<1,1>>>(tree,candidates,best,depth,decision);
  else commit<<<1,1>>>(candidates,best,depth,decision);
  if(!depth&&!plain&&!policy.disabled&&room>1&&C-m->pos>=B){
   if(deferred==32)flush();
   check(cudaMemcpyAsync(pending+deferred*5*H,m->taps,5*H*4,cudaMemcpyDeviceToDevice));
   ++deferred;
  }
  Packet received{};
  check(cudaGetLastError());
  check(cudaMemcpy(&received,packet,sizeof(Packet),cudaMemcpyDeviceToHost));
  if(received.invalid)throw std::runtime_error("nonfinite logits");
  auto verified=Clock::now();
  result=received.value;
  // Unaccepted suffix slots remain outside the visible position range.
  // Keep the final emitted token as the next unconsumed anchor.
  int count=result.emitted;
  if(depth){
   if(arm){
    compact17<<<L+5*H/256,256>>>(tree,m->taps,m->pos,count);
    int metrics[4];check(cudaMemcpy(metrics,&tree->forks,16,cudaMemcpyDeviceToHost));
    lastfork=metrics[0];lastused=metrics[1];wide25=metrics[2];accepted25=metrics[3];
   }
   ingest(m->taps,m->pos,count);check(cudaStreamSynchronize(nullptr));
  }
  m->pos+=count;anchor=result.ids[count-1];
  auto done=Clock::now();
  using Ms=std::chrono::duration<double,std::milli>;
  draft_ms=depth?Ms(proposed-start).count():0;
  verify_ms=Ms(verified-(depth?proposed:start)).count();
  update_ms=Ms(done-verified).count();
  ms=Ms(done-start).count();
  if(arm){if(depth)policy.depth=result.accepted>=5?15:7;}else if(!plain)policy.observe(depth,result.accepted,count,ms);
  return result;
 }
};
API Engine* m5_create(const Weight* target,const Weight* draft,const uint16_t* tokens,int mask,int plain) try{
 if(!target||!draft||!tokens||mask<0||mask>=V)throw std::runtime_error("invalid descriptors");
 auto p=std::make_unique<Engine>();p->init(target,draft,tokens,mask,plain!=0);return p.release();
}catch(const std::exception& e){error=e.what();return nullptr;}
API void m5_free(Engine* p){delete p;}
API int m5_seed(Engine* p,const int* ids,int n) try{
 if(!p||p->failed||!ids)return -1;
 p->failed=true;
 p->blocks18=p->draft18=p->extra18=p->wide18=0;
 p->vocab17(ids,n);
 if(p->started)p->reseed(ids,n);else p->seed(ids,n);
 p->previous.assign(ids,ids+n);p->first_token=p->anchor;p->save27();
 p->failed=false;return p->anchor;
}catch(const std::exception& e){error=e.what();return -1;}
API int session_cached(Engine* p){return p&&p->started&&!p->failed?p->reused:-1;}
API int tree17_next(Engine* p,int room,Decision* r,int* stats,double* timing) try{
 if(!p||p->failed||p->diagnostic||!r||!stats||!timing)return -1;
 p->failed=true;*r=p->next(room,stats[0],timing[0]);
 stats[1]=p->policy.depth;stats[2]=p->policy.cooldown;stats[3]=p->policy.disabled;stats[4]=p->m->pos;stats[5]=p->lastfork;stats[6]=p->lastused;
 timing[2]=p->draft_ms;timing[3]=p->verify_ms;timing[4]=p->update_ms;
 timing[1]=p->policy.ordinary;p->failed=false;return 0;
}catch(const std::exception& e){error=e.what();return -1;}


// Select an A/B implementation only before seeding a new handle.
API int m5_wide(Engine* e,int enabled){
 if(!e||e->started||e->failed||e->diagnostic)return -1;
 e->specialized=enabled!=0;return 0;
}

// Independent prefill flag. Unset keeps the original m5_wide behavior.
API int m5_prefill(Engine* e,int on){
 if(!e||e->started||e->failed||e->diagnostic||unsigned(on)>1)return -1;
 e->prefill_mode=on;return 0;
}
// Dedicated plain target handle. Never insert forced rows into a live draft cache.
API int diag_init(Engine* e,int pre,int decode){
 if(!e||!e->plain||unsigned(decode)>1||m5_prefill(e,pre))return -1;
 e->specialized=decode!=0;e->diagnostic=true;return 0;
}
API int diag_hits(Engine* e){
 return e&&e->diagnostic&&e->started&&!e->failed?e->hits:-1;
}
// ids[0] is the explicit anchor. Return the actual target choices before forcing.
// trace is only valid on single-row diagnostics; no speculative suffix is recorded.
API int diag_step(Engine* e,int pos,const int* ids,int n,int keep,int* winners,float* trace,int len) try{
 if(diag_hits(e)<0||!ids||!winners||n<1||n>B||keep<1||keep>n||
    pos!=e->m->pos||pos<1||pos>W-n||(trace?(n!=1||len!=H+2*V):len!=0))return -1;
 e->failed=true;e->hits=0;e->trace=trace;
 check(cudaMemset(e->bad,0,sizeof(int)));
 e->verify(ids,n,true);e->sync();
 check(cudaMemcpy(winners,e->best,n*sizeof(int),cudaMemcpyDeviceToHost));
 e->trace=nullptr;e->m->pos+=keep;e->anchor=winners[keep-1];e->failed=false;
 return e->hits;
}catch(const std::exception& ex){if(e)e->trace=nullptr;error=ex.what();return -1;}
// layer contiguous output [K,V][committed position][channel], FP16 only.
API int diag_kv(Engine* e,int pos,int layer,void* out,int bytes) try{
 static_assert(sizeof(KV)==2 && KV_BITS==16);
 if(diag_hits(e)<0||!out||layer<0||layer>=L||pos!=e->m->pos||pos<1||pos>W||
    bytes!=int(2*pos*K*sizeof(KV)))return -1;
 int cap=layer%4==3?C:W;
 for(int side=0;side<2;side++)
  check(cudaMemcpy(static_cast<char*>(out)+side*bytes/2,e->m->kv[layer]+side*cap*K,bytes/2,cudaMemcpyDeviceToHost));
 return 0;
}catch(const std::exception& ex){e->failed=true;error=ex.what();return -1;}

// Select before seed. Null callback leaves recording off, including in the speed path.
API int probe_config(Engine* e,int uniform,int channel,Sink sink) try{
 if(!e||e->started||e->failed||unsigned(uniform)>1||channel< -1||channel>=K||e->sink)return -1;
 if(sink){
  e->scratch=static_cast<int*>(e->m->alloc(416*sizeof(int)));
  e->scales=e->m->floats(208);
 }
 e->uniform_kv=uniform!=0;e->channel=channel;e->sink=sink;return 0;
}catch(const std::exception& ex){e->failed=true;error=ex.what();return -1;}

API int seed6_config(Engine* e,int last,int timing){
 if(!e||e->started||e->failed||e->diagnostic||e->trace||(last&~1)||(timing&~1))return -1;
 e->last_only=last;e->timing=timing;return 0;
}
API int seed6_read(Engine* e,double* ms,int* count,int len){
 if(!e||!e->started||e->failed||!e->timing||!ms||!count||len!=4)return -1;
 for(int i=0;i<4;++i){ms[i]=e->phases[i];count[i]=e->counts[i];}return 0;
}

API int proto_setup(Engine* e,int target,int fused){
 if(!e||e->started||e->failed||target< -2||target>=4096||(fused&~1))return -1;
 e->meter.target=target;e->fused=fused;return 0;
}
API int proto_spans(Engine* e,Span* out,int count){
 if(!e||!e->started||e->failed||e->meter.target==-1)return -1;
 auto& v=e->meter.data;
 if(!out&&count==0)return int(v.size());
 if(!out||count!=int(v.size()))return -1;
 memcpy(out,v.data(),v.size()*sizeof(Span));return count;
}

API int ff8_setup(Engine* p,int mode){
 if(!p||p->started||p->failed||mode<0||mode>1)return -1;
 p->experiment=mode;return 0;
}
API int ff8_count(Engine* p){return p&&!p->failed?p->hits8:-1;}

API int select14(Engine* p,int v){if(!p||p->started||p->failed||v<0||v>6)return -1;p->variant=2;p->mode18=v;p->arm=v>=3?1:v;return 0;}
API int profile14(Engine* p,double* out){
 if(!p||p->failed||!out)return -1;
 for(auto& a:p->meter.data)if(a.op>=0&&a.op<16)out[a.op]+=a.ms;
 return p->tc_calls;
}


// Keep the original seven-int ABI intact.
API int tree19_next(Engine* p,int room,Decision* r,int* stats,double* timing){
 int rc=tree17_next(p,room,r,stats,timing);
 if(!rc)stats[7]=p->gain19;
 return rc;
}
API int tree25_next(Engine* p,int room,Decision* r,int* stats,double* timing){
 int rc=tree19_next(p,room,r,stats,timing);
 if(!rc){stats[8]=p->wide25;stats[9]=p->accepted25;}
 return rc;
}
API int route_counts18(Engine* p,int* out){
 if(!p||!p->started||p->failed||!out)return -1;
 out[0]=p->blocks18;out[1]=p->draft18;out[2]=p->extra18;out[3]=p->wide18;
 return p->mode18;
}
 
API int enable21(Engine* p,int path) try{
 if(!p||p->failed||p->started||p->mode18!=6||p->plain||p->parts21||path<0||path>2)return -1;
 if(path)p->parts21=(int*)p->m->alloc(B*Parts21*16*sizeof(int));
 p->path21=path;return 0;
}catch(const std::exception& e){error=e.what();return -1;}
API int counts21(Engine* p,int* a){
 if(!p||!a||p->failed)return -1;
 a[0]=p->rankCalls21;a[1]=p->graphs21;a[2]=p->replays21;return p->path21;
}

API int enable22(Engine* p,int arm,int* out) try{
 if(!p||!out||p->failed||p->started||p->path21!=2||p->arm22||arm<0||arm>2)return -1;
 p->failed=true;p->setup22(calibrated22.tested?2:1);p->arm22=2;p->pack24(3);p->mode25=2;p->mode27=1;p->arm29=2;p->mode30=arm?arm:1; p->wide33=2;p->save35=true;p->mode30=2;p->batch36=2048;p->arm37=2;p->shared38=true;p->draft40=true;p->target40=true;p->fused41=true;p->route45=arm;
 out[0]=int(p->plan22.widths.size());out[1]=p->plan22.tested;
 out[2]=p->plan22.different;out[3]=p->plan22.changes;
 p->failed=false;
 return 0;
}catch(const std::exception& e){error=e.what();return -1;}
