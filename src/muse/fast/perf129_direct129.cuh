// One warp reads 32 adjacent floats. cuBLASLt uses four scale bytes per
// 64-column block, swizzled within each group of 128 rows.
__global__ void direct129(const float* src,unsigned* dst,unsigned* sf,int k,int* bad){
 int row=blockIdx.y,col=blockIdx.x*256+threadIdx.x;
 int i=row*k+col;
 float v=src[i],m=fabsf(v);
 for(int d=8;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d,16));
 if(!isfinite(v)||m>2688.f)atomicExch(bad,1);
 Byte a=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!a&&m>0)a=1;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(a,__NV_E4M3).x));
 if(!(col%16))reinterpret_cast<Byte*>(sf)[sf125(row,col/64,k/64)*4+col%64/16]=a;
 unsigned bits=__nv_cvt_float_to_fp4(scale?v/scale:0.f,__NV_E2M1,cudaRoundNearest);
 for(int d=1;d<8;d*=2)bits|=__shfl_down_sync(~0u,bits,d,8)<<(4*d);
 if(!(col%8))dst[i/8]=bits;
}
// Store the exact pack93 tensor for the first draft projection as each
// tap becomes available. No intervening FP32 copy of the five layers.
__global__ void tapPack129(const float* src,uint4* dst,int layer,int* bad){
 int i=blockIdx.x*256+threadIdx.x;
 int r=(i%32)/4,col=(i/32)*16+(i%4)*2;
 src+=blockIdx.y*16*H;
 unsigned v[4];
 #pragma unroll
 for(int j=0;j<4;j++){
  int row=r+(j/2)*8;
  float2 a=*reinterpret_cast<const float2*>(src+row*H+col+(j%2)*8);
  if(!(fabsf(a.x)<=65504.f&&fabsf(a.y)<=65504.f))atomicExch(bad,1);
  v[j]=pair93(a.x,a.y);
 }
 dst[(blockIdx.y*5+layer)*2*H+i]=make_uint4(v[0],v[1],v[2],v[3]);
}
