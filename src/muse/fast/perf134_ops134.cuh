// Same lane tree as 133. One CTA exchange, final 32-way sum via registers.
template<int N>
__device__ __forceinline__ float tree134(float v,float* sm){
 int t=threadIdx.x,l=t%32;
 sm[t]=v;
 __syncthreads();
 // Each warp independently completes the same tree.
 float a=sm[l];
 if constexpr(N==256){
  a+=sm[l+128];
  a+=sm[l+64]+sm[l+192];
  a+=(sm[l+32]+sm[l+160])+(sm[l+96]+sm[l+224]);
 }else a+=sm[l+32];
 for(int d=16;d;d/=2)a+=__shfl_down_sync(~0u,a,d);
 return __shfl_sync(~0u,a,0);
}
__device__ __forceinline__ float reduce134(float v,float* sm,float eps){
 float a=tree134<256>(v,sm);
 __syncthreads();
 return rsqrtf(a/H+eps);
}
__device__ __forceinline__ uint2 matrix134(const uint4* p){
 unsigned ptr=__cvta_generic_to_shared(p+(threadIdx.x%16));
 uint2 b;
 asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
   :"=r"(b.x),"=r"(b.y):"r"(ptr):"memory");
 return b;
}
__device__ __forceinline__ void fetch134(uint4* buf,const half* k,const half* v,int from,int kv){
 int page=(from/64*2+kv)*1024;
 #pragma unroll
 for(int i=0;i<4;i++){
  int at=threadIdx.x+i*256;
  copy116(buf+at,reinterpret_cast<const uint4*>(k)+page+at);
  copy116(buf+1024+at,reinterpret_cast<const uint4*>(v)+page+at);
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
// Four lanes own two pairs each for one 16-value scale.
__device__ __forceinline__ void output134(float (&acc)[16][4],float* den,const float* g,int offset,int h,
 unsigned* dst,unsigned* sf,int* bad){
 #pragma unroll
 for(int b=0;b<2;b++){
  float inv=1.f/den[b];
  #pragma unroll
  for(int i=0;i<8;i++){
   int id=offset+b*1024+i*16+2*h;
   float v[4],m=0;
   bool valid=true;
   #pragma unroll
   for(int j=0;j<4;j++){
    float x=(acc[2*i+j/2][2*b+j%2]*inv)/(1.f+expf(-g[id+8*(j/2)+j%2]));
    v[j]=x;valid&=isfinite(x);m=fmaxf(m,fabsf(x));
   }
   for(int d=2;d;d/=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,4));
   if(!valid||m>2688.f)atomicExch(bad,1);
   Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
   if(!a&&m>0)a=1;
   float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
   if(!h)reinterpret_cast<Byte*>(sf)[sf125(id/A,(id%A)/64,A/64)*4+(id%64)/16]=a;
   #pragma unroll
   for(int j=0;j<2;j++){
    unsigned bits=0;
    #pragma unroll
    for(int u=0;u<2;u++)
     bits|=unsigned(__nv_cvt_float_to_fp4(scale?v[2*j+u]/scale:0.f,__NV_E2M1,cudaRoundNearest))<<(4*u);
    for(int d=1;d<4;d*=2)bits|=__shfl_down_sync(~0u,bits,d,4)<<(8*d);
    if(!h)dst[id/8+j]=bits;
   }
  }
 }
}
