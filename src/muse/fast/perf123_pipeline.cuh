template<int C> struct alignas(16) Stage123 {Tile108 w[C/16]; Block103 x[16];};
static_assert(sizeof(Stage123<64>)==10816);
template<int C> __device__ __forceinline__ void fetch123(Stage123<C>* s,const Tile108* w,const Block103* x,int chunks,int c){
 int t=threadIdx.x;
 if(t<C/16*25)copy116(reinterpret_cast<uint4*>(s->w)+t,
                    reinterpret_cast<const uint4*>(w+(t/25)*chunks+c)+t%25);
 #pragma unroll
 for(int i=0;i<(576+C*2-1)/(C*2);i++){
  int j=t+C*2*i;
  if(j<576)copy116(reinterpret_cast<uint4*>(s->x)+j,
                     reinterpret_cast<const uint4*>(x+(j/36)*chunks+c)+j%36);
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
template<int C> __global__ void pipe123(const Tile108* w,const Block103* x,float* out,int n,int k){
 __shared__ Stage123<C> buf[2];
 int lane=threadIdx.x%32,warp=threadIdx.x/32,r=lane/4,h=lane%4;
 int col=2*(warp%(C/32)),row=4*(warp/(C/32)),chunks=k/64;
 float acc[2][4][8]={};
 w+=blockIdx.x*(C/16)*chunks;
 x+=blockIdx.y*16*chunks;out+=blockIdx.y*128*n;
 fetch123(buf,w,x,chunks,0);
 for(int c=0;c<chunks;c++){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(c+1<chunks)fetch123(buf+((c+1)&1),w,x,chunks,c+1);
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
   #pragma unroll
   for(int term=0;term<2;term++){
    auto& p=s.x[(row+i)*2+term];
    auto b=p.v[lane];auto sb=reinterpret_cast<const unsigned*>(p.s);
    #pragma unroll
    for(int j=0;j<2;j++){
     mac103(acc[j][i],a[j],b.x,b.z,sw[j],sb[r]);
     mac103(acc[j][i]+4,a[j],b.y,b.w,sw[j],sb[r+8]);
    }
   }
  }
 }
 #pragma unroll
 for(int j=0;j<2;j++)for(int i=0;i<4;i++)for(int t=0;t<8;t++){
  int y=(row+i)*16+8*(t/4)+2*h+(t&1);
  int z=blockIdx.x*C+(col+j)*16+r+8*((t/2)&1);
  out[y*n+z]=acc[j][i][t]/128.f;
 }
}
