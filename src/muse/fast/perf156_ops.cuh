__global__ void gather156(float* x,const __nv_bfloat16* table,const int* map,int n,int* bad){
 int row=blockIdx.x/26, j=blockIdx.x%26*256+threadIdx.x;
 int id=map[row];
 if(unsigned(id)>=unsigned(n)){atomicExch(bad,1);return;}
 x[row*H+j]=__bfloat162float(table[id*H+j]);
}
__device__ __forceinline__ float reduce156(float2 sums,float* sm,float eps){
 int lane=threadIdx.x%32;
 sm[2*threadIdx.x]=sums.x;
 sm[2*threadIdx.x+1]=sums.y;
 __syncthreads();
 float a=sm[lane]+sm[lane+128];
 a+=sm[lane+64]+sm[lane+192];
 a+=(sm[lane+32]+sm[lane+160])+(sm[lane+96]+sm[lane+224]);
 for(int d=16;d;d/=2)a+=__shfl_down_sync(~0u,a,d);
 a=__shfl_sync(~0u,a,0);
 __syncthreads();
 return rsqrtf(a/H+eps);
}
template<bool makeHalf>
__global__ void norm156(float* x,const float* b,half* out,unsigned* dst,unsigned* sf,int* bad,const float* post,const float* pre){
 int t=threadIdx.x,row=blockIdx.x,base=row*H;
 __shared__ float sm[256];
 float2 v[H/256],sum={0,0};
 #pragma unroll
 for(int i=0;i<H/256;i++){
  v[i]=reinterpret_cast<const float2*>(b+base)[t+128*i];
  sum.x+=v[i].x*v[i].x;sum.y+=v[i].y*v[i].y;
 }
 float inv=reduce156(sum,sm,1.e-8f);
 sum=make_float2(0,0);
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=t+128*i;
  float2 old=reinterpret_cast<float2*>(x+base)[j],p=reinterpret_cast<const float2*>(post)[j];
  v[i].x=old.x+v[i].x*inv*p.x;
  v[i].y=old.y+v[i].y*inv*p.y;
  reinterpret_cast<float2*>(x+base)[j]=v[i];
  sum.x+=v[i].x*v[i].x;sum.y+=v[i].y*v[i].y;
 }
 inv=reduce156(sum,sm,1.e-5f);
 #pragma unroll
 for(int i=0;i<H/256;i++){
  int j=2*t+256*i;
  float2 p=*reinterpret_cast<const float2*>(pre+j);
  float a=v[i].x*inv*p.x,bv=v[i].y*inv*p.y;
  if constexpr(makeHalf)*reinterpret_cast<half2*>(out+base+j)=__floats2half2_rn(a,bv);
  float m=fmaxf(fabsf(a),fabsf(bv));
  for(int d=4;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,8));
  if(!isfinite(a)||!isfinite(bv)||m>2688.f)atomicExch(bad,1);
  Byte q=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
  if(!q&&m>0)q=1;
  float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(q,__NV_E4M3).x));
  if(!(j%16))reinterpret_cast<Byte*>(sf)[sf125(row,j/64,H/64)*4+j%64/16]=q;
  unsigned bits=__nv_cvt_float2_to_fp4x2(make_float2(scale?a/scale:0.f,scale?bv/scale:0.f),__NV_E2M1,cudaRoundNearest);
  for(int d=1;d<4;d*=2)bits|=__shfl_down_sync(~0u,bits,d,4)<<(8*d);
  if(!(j%8))dst[(base+j)/8]=bits;
 }
}
