// One CTA handles 128 tokens and eight 16-channel tiles. In Dual mode
// adjacent tiles are Gate and Up for the same 16 channels.
struct alignas(16) Stage132 {Tile108 w[8]; Block103 x[8];};
template<bool Dual>
__device__ __forceinline__ void fetch132(Stage132* s,const Tile108* w,const Tile108* up,
                                        const Block103* x,int chunks,int c){
 int t=threadIdx.x;
 if(t<200){
  int j=t/25;
  const Tile108* p=Dual&&j%2?up:w;
  copy116(reinterpret_cast<uint4*>(s->w)+t,
          reinterpret_cast<const uint4*>(p+(Dual?j/2:j)*chunks+c)+t%25);
 }
 #pragma unroll
 for(int i=0;i<2;i++){
  int j=t+i*256;
  if(j<288)copy116(reinterpret_cast<uint4*>(s->x)+j,
    reinterpret_cast<const uint4*>(x+(j/36)*(Dual?2:1)*chunks+c)+j%36);
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
template<bool Dual>
__global__ void pipe132(const Tile108* w,const Tile108* up,const Block103* x,
                        Block103* packed,float* out,int* bad){
 __shared__ Stage132 buf[2];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%4),row=4*(warp/4);
 constexpr int chunks=(Dual?H:F)/64;
 float acc[2][4][8]={};
 w+=blockIdx.x*(Dual?4:8)*chunks;
 if constexpr(Dual)up+=blockIdx.x*4*chunks;
 x+=blockIdx.y*(Dual?16:8)*chunks;
 fetch132<Dual>(buf,w,up,x,chunks,0);
 #pragma unroll 1
 for(int c=0;c<chunks;c++){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+1<chunks)fetch132<Dual>(buf+((c+1)&1),w,up,x,chunks,c+1);
  auto& s=buf[c&1];
  uint4 a[2];unsigned sw[2];
  #pragma unroll
  for(int j=0;j<2;j++){
   auto& p=s.w[col+j];
   unsigned m=p.mag[lane],u=p.mag[lane+32],v=p.sign[lane];
   a[j]=make_uint4(unpack108(m,v),unpack108(m>>2,v>>1),unpack108(u,v>>2),unpack108(u>>2,v>>3));
   sw[j]=p.scale[r+8*(h==1)]*0x01010101u;
  }
  #pragma unroll
  for(int i=0;i<4;i++){
   auto& p=s.x[row+i];
   auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
   #pragma unroll
   for(int j=0;j<2;j++){
    mac103(acc[j][i],a[j],b.x,b.z,sw[j],sb[r]);
    mac103(acc[j][i]+4,a[j],b.y,b.w,sw[j],sb[r+8]);
   }
  }
 }
 if constexpr(!Dual){
  #pragma unroll
  for(int j=0;j<2;j++)for(int i=0;i<4;i++)for(int t=0;t<8;t++){
   int y=blockIdx.y*128+(row+i)*16+8*(t/4)+2*h+(t&1);
   int z=blockIdx.x*128+(col+j)*16+r+8*((t/2)&1);
   out[y*H+z]=acc[j][i][t]/128.f;
  }
 }else{
  // Eight lanes spaced four apart share two groups of eight channels.
  #pragma unroll
  for(int i=0;i<4;i++){
   float gate[8],val[8];
   #pragma unroll
   for(int t=0;t<8;t++){
    gate[t]=__half2float(__float2half_rn(acc[0][i][t]/128.f));
    float u=__half2float(__float2half_rn(acc[1][i][t]/128.f));
    val[t]=gate[t]*u/(1.f+expf(-gate[t]));
    if(!isfinite(val[t])||fabsf(val[t])>2688.f)atomicExch(bad,1);
   }
   Block103& p=packed[(blockIdx.y*8+row+i)*(F/64)+blockIdx.x];
   #pragma unroll
   for(int t=0;t<4;t++){
    int j=4*(t/2)+t%2,y=8*(t/2)+2*h+t%2,z=col/2;
    float m=fmaxf(fabsf(val[j]),fabsf(val[j+2]));
    for(int d=16;d>=4;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d));
    Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
    if(!a&&m>0)a=1;
    float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
    if(!r)p.s[4*y+z]=a;
    #pragma unroll
    for(int b=0;b<2;b++){
     unsigned bits=__nv_cvt_float_to_fp4(scale?val[j+2*b]/scale:0.f,__NV_E2M1,cudaRoundNearest);
     for(int d=4;d<=16;d*=2)bits|=__shfl_down_sync(~0u,bits,d)<<d;
     if(!r)reinterpret_cast<unsigned*>(p.v)[4*(4*(y%8)+2*(z%2)+b)+y/8+2*(z/2)]=bits;
    }
   }
  }
 }
}
