#pragma once
// A lane reconstructs one signed group of eight from two packed 4-byte reads.
template<int T> BOTH void octet107(const Byte* p,int g,int h,const Books& b,float& scale,unsigned& sign,unsigned& lo,unsigned& hi){
 int j=4*g+h;
 float d=halfval(word(p));
 if constexpr(T==IQ2_S){
  int code=p[2+j]+256*((p[66+g]>>(2*h))&3);
  sign=p[34+j];
  scale=d*(.125f+.25f*nib(p+74,j/2));
  memcpy(&lo,b.two+8*code,4);
  memcpy(&hi,b.two+8*code+4,4);
 }else if constexpr(T==IQ3_S){
  unsigned top=p[66+g]>>(2*h);
  int c0=p[2+2*j]+256*(top&1),c1=p[3+2*j]+256*((top>>1)&1);
  sign=p[74+j];
  scale=d*(1+2*nib(p+106,g));
  memcpy(&lo,b.three+4*c0,4);
  memcpy(&hi,b.three+4*c1,4);
 }else{
  auto a=p+66+4*g;
  unsigned meta=word(a)|(word(a+2)<<16);
  sign=parity(meta>>(7*h));
  scale=d*(.5f+(meta>>28))*.5f;
  memcpy(&lo,b.small+4*p[2+2*j],4);
  memcpy(&hi,b.small+4*p[3+2*j],4);
 }
}
template<int T,int S> __global__ void octMma107(const Byte* __restrict__ w,const Books* __restrict__ b,
 const uint4* __restrict__ x,float* y,int k,int n,int rows){
 constexpr int W=4,Panel=16*S;
 __shared__ __align__(16) Byte buf[W][2][Panel];
 __shared__ float sums[W][8][32];
 int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,h=lane%4;
 int base=16*blockIdx.x+r,chunks=k/256;
 w+=size_t(blockIdx.x)*chunks*Panel;
 float acc[8]={};
 if(warp<chunks)fetch96<S>(buf[warp][0],w+warp*Panel,lane);
 for(int c=warp,slot=0;c<chunks;c+=W,slot^=1){
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncwarp();
  if(c+W<chunks)fetch96<S>(buf[warp][slot^1],w+(c+W)*Panel,lane);
  #pragma unroll 2
  for(int g=0;g<8;g++){
   unsigned a[2][4];
   #pragma unroll
   for(int row=0;row<2;row++){
    auto p=buf[warp][slot]+(r+8*row)*S;
    float scale;unsigned sign,lo,hi;
    octet107<T>(p,g,h,*b,scale,sign,lo,hi);
    #pragma unroll
    for(int j=0;j<4;j++){
     unsigned v=(j<2?lo:hi)>>(16*(j%2));
     unsigned signs=sign>>(2*j);
     unsigned bits=pair93(scale*int(v&255),scale*int((v>>8)&255));
     a[j/2][2*(j%2)+row]=bits^((signs&1)<<15)^((signs&2)<<30);
    }
   }
   #pragma unroll
   for(int j=0;j<2;j++){
    uint4 in=x[(c*16+2*g+j)*32+lane];
    mma93(acc,a[j],in.x,in.y);mma93(acc+4,a[j],in.z,in.w);
   }
  }
 }
 #pragma unroll
 for(int i=0;i<8;i++)sums[warp][i][lane]=acc[i];
 __syncthreads();
 for(int j=warp;j<8;j+=W){
  int row=8*(j/4)+2*h+(j&1);
  if(row<rows){
   float v=0;
   for(int i=0;i<W;i++)v+=sums[i][j][lane];
   y[row*n+base+8*((j/2)&1)]=v;
  }
 }
}
