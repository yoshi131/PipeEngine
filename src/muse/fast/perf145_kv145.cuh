// Absolute token positions are preserved until addressing resident KV.
// 49 pages cover an unaligned 4096-row write and the preceding 2047 rows.
constexpr int Local140=49*128, Draft140=4096, DraftStride140=Draft140+16;
constexpr int Rows140=13*(3*Local140+CTX);
static_assert(L==52 && K==256 && CTX%128==0 && CTX<=65536);
__host__ __device__ constexpr int base140(int l){
 return (l/4)*(3*Local140+CTX)+(l%4)*Local140;
}
__host__ __device__ constexpr int slot140(int pos,bool local){
 return local?pos%Local140:pos;
}
__device__ __forceinline__ half half140(float v,int* bad){
 if(!(fabsf(v)<=65504.f))atomicExch(bad,1);
 return __float2half_rn(v);
}
__global__ void scatter140(half* kr,half* vr,const float* k,const float* v,
                           const int* pos,bool local,int* bad){
 int r=blockIdx.x,t=threadIdx.x,d=slot140(*pos+r,local)*K+t;
 kr[d]=half140(k[r*K+t],bad);vr[d]=half140(v[r*K+t],bad);
}
// Draft projections use contiguous scratch. Only committed KV enters the ring.
__global__ void commitDraft140(float* k,float* v,const float* ks,const float* vs,int pos){
 int r=blockIdx.x,t=threadIdx.x;
 int dst=((pos+r)%Draft140)*1024+t;
 #pragma unroll
 for(int j=0;j<1024;j+=256){
  k[dst+j]=ks[r*1024+t+j];v[dst+j]=vs[r*1024+t+j];
 }
}
