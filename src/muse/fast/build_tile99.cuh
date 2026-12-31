template<int T,int N,int S>
__global__ void tile99(const Byte* __restrict__ w,const Books* __restrict__ b,
 const uint4* __restrict__ x,float* y,int k,int n,int rows){
 constexpr int W=4,Stride=256/N*S,Panel=16*Stride;
 static_assert(Stride<=272);
 union Storage {alignas(16) Byte buf[W][2][Panel];float sums[W][32][32];};
 __shared__ Storage tmp;
 int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,h=lane%4;
 int base=16*blockIdx.x+r,chunks=k/256;
 w+=size_t(blockIdx.x)*chunks*Panel;
 float acc[32]={};
 if(warp<chunks)fetch96<Stride>(tmp.buf[warp][0],w+warp*Panel,lane);
 for(int c=warp,slot=0;c<chunks;c+=W,slot^=1){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncwarp();
  if(c+W<chunks)fetch96<Stride>(tmp.buf[warp][slot^1],w+(c+W)*Panel,lane);
  #pragma unroll 4
  for(int slice=0;slice<16;slice++){

   unsigned a[4];
   #pragma unroll
   for(int row=0;row<2;row++){
    auto p=tmp.buf[warp][slot]+(r+8*row)*Stride+slice/(N/16)*S;
    #pragma unroll
    for(int q=0;q<2;q++){
     int i=(slice%(N/16))*16+2*h+8*q;
     float2 v=unpack94<T>(p,i,*b);
     a[2*q+row]=pair93(v.x,v.y);
    }
   }

   #pragma unroll
   for(int group=0;group<4;group++){
    uint4 in=x[group*2*k+(c*16+slice)*32+lane];
    mma93(acc+8*group,a,in.x,in.y);
    mma93(acc+8*group+4,a,in.z,in.w);
   }
  }
 }
 __syncthreads();
 #pragma unroll
 for(int i=0;i<32;i++)tmp.sums[warp][i][lane]=acc[i];
 __syncthreads();
 #pragma unroll
 for(int j=warp;j<32;j+=W){
  int row=8*(j/4)+2*h+(j&1);
  if(row<rows){
   float v=0;
   #pragma unroll
   for(int i=0;i<W;i++)v+=tmp.sums[i][j][lane];
   y[row*n+base+8*((j/2)&1)]=v;
  }
 }
}
