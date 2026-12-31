__global__ void pair152(const half* src,Block103* dst,int* bad){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 int row=warp*2+lane/8%2+lane/16*8, col=8*(lane%8);
 int i=(blockIdx.y*16+row)*2*F+blockIdx.x*64+col;
 auto& tile=dst[blockIdx.y*(F/64)+blockIdx.x];
 uint4 a=*reinterpret_cast<const uint4*>(src+i);
 uint4 b=*reinterpret_cast<const uint4*>(src+i+F);
 float values[8],m=0;
 bool ok=true;
 #pragma unroll
 for(int j=0;j<8;j++){
  float z=__half2float(reinterpret_cast<const half*>(&a)[j]);
  float w=__half2float(reinterpret_cast<const half*>(&b)[j]);
  float v=z*w/(1.f+expf(-z));
  ok&=isfinite(z)&&isfinite(w)&&isfinite(v);
  values[j]=v;m=fmaxf(m,fabsf(v));
 }
 m=fmaxf(m,__shfl_xor_sync(~0u,m,1));
 if(!ok||m>2688.f)atomicExch(bad,1);
 Byte q=__nv_cvt_float_to_fp8(m/6.f,__NV_SATFINITE,__NV_E4M3);
 if(!q&&m>0)q=1;
 if(!(lane&1))tile.s[row*4+col/16]=q;
 float scale=__half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(q,__NV_E4M3).x));
 unsigned packed=0;
 #pragma unroll
 for(int j=0;j<4;j++){
  float2 v=make_float2(scale?values[2*j]/scale:0.f,scale?values[2*j+1]/scale:0.f);
  packed|=unsigned(__nv_cvt_float2_to_fp4x2(v,__NV_E2M1,cudaRoundNearest))<<(8*j);
 }
 int from=16*(lane%2)+8*(lane/16)+4*((lane/2)%2)+(lane/4)%4;
 reinterpret_cast<unsigned*>(tile.v)[32*warp+lane]=__shfl_sync(~0u,packed,from);
}
__global__ void verify152(const uint4* a,const uint4* b,int* bad){
 int i=blockIdx.x*256+threadIdx.x;
 uint4 u=a[i],v=b[i];
 if(u.x!=v.x||u.y!=v.y||u.z!=v.z||u.w!=v.w)atomicExch(bad,1);
}
