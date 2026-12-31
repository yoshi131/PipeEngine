// One shared weight fragment feeds four 16-row groups in the same warp.
// Preserve the original four-way K split and FP32 summation order.
__global__ void ff114(const Tile108* w,const Block103* x,float* out,int n,int k){
 int t=threadIdx.x,warp=t/32,lane=t%32,r=lane/4,h=lane%4;
 __shared__ float sums[4][32][32];
 float z[32]={};
 w+=blockIdx.x*(k/64);
 for(int c=warp;c<k/64;c+=4){
  unsigned lo=w[c].mag[lane],hi=w[c].mag[lane+32],sg=w[c].sign[lane];
  uint4 a=make_uint4(unpack108(lo,sg),unpack108(lo>>2,sg>>1),unpack108(hi,sg>>2),unpack108(hi>>2,sg>>3));
  unsigned sa=w[c].scale[r+8*(h==1)]*0x01010101u;
  #pragma unroll
  for(int group=0;group<4;group++){
   #pragma unroll
   for(int j=0;j<2;j++){
    auto p=x+c+(group*2+j)*(k/64);
    auto b=p->v[lane];auto sb=reinterpret_cast<const unsigned*>(p->s);
    mac103(z+8*group,a,b.x,b.z,sa,sb[r]);
    mac103(z+8*group+4,a,b.y,b.w,sa,sb[r+8]);
   }
  }
 }
 #pragma unroll
 for(int i=0;i<32;i++)sums[warp][i][lane]=z[i];
 __syncthreads();
 #pragma unroll
 for(int j=warp;j<32;j+=4){
  float v=0;
  for(int i=0;i<4;i++)v+=sums[i][j][lane];
  out[(8*(j/4)+2*h+(j&1))*n+16*blockIdx.x+r+8*((j/2)&1)]=v/128.f;
 }
}
