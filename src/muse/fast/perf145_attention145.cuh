// Query rows are tokens of a single head. Layout116 already stores K and
// transposed V in the order consumed by the MMA B operand.
template<bool Half> struct Frag145 {
 float v[4]{};
 __device__ __forceinline__ void step(const unsigned* a,uint2 b){mma93(v,a,b.x,b.y);}
 __device__ __forceinline__ float get(int i)const{return v[i];}
};
template<> struct Frag145<true>{
 unsigned v[2]{};
 __device__ __forceinline__ void step(const unsigned* a,uint2 b){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
   "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
   :"+r"(v[0]),"+r"(v[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b.x),"r"(b.y));
 }
 __device__ __forceinline__ float get(int i)const{
  return __half2float(__ushort_as_half((unsigned short)(v[i/2]>>(16*(i%2)))));
 }
};
template<int N,bool Half>
__global__ void token145(const float* q,const half* k,const half* v,const float* gate,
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
template<int N> __global__ void split145(const float4* src,float4* a,float4* b){
 int i=blockIdx.x*256+threadIdx.x;
 int p=(i/(N/4))*(N/2)+i%(N/4);
 a[i]=src[p];b[i]=src[p+N/4];
}
