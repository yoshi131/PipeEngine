// Expand four magnitudes plus sign to E4M3. Every Tile108 scale covers
// two 32-element groups. Both use the same exact power-of-two multiplier.
__global__ void table127(uint2* table){
 int i=threadIdx.x;
 float s=factor108(Byte(i));
 unsigned bits=__float_as_uint(6.f*s);
 int e=i==0?127:int(bits>>23)-8+int((bits&0x7fffffu)>0x600000u);
 float inv=__uint_as_float(unsigned(254-e)<<23);
 unsigned levels=0;
 #pragma unroll
 for(int j=0;j<4;j++)
  levels|=unsigned(__nv_cvt_float_to_fp8(level108(j)*s*inv,__NV_SATFINITE,__NV_E4M3))<<(8*j);
 table[i]=make_uint2(levels,e*257u);
}
__device__ __forceinline__ uint2 expand127(unsigned m,unsigned s,unsigned lut){
 unsigned sel=(m&0x33333333u)|((s&0x11111111u)<<2);
 unsigned neg=lut|0x80808080u;
 return make_uint2(__byte_perm(lut,neg,sel),__byte_perm(lut,neg,sel>>16));
}
__global__ void weights127(const Tile108* w,const uint2* table,Byte* dst,Byte* sf,int chunks){
 int id=blockIdx.x*8+threadIdx.x/32,t=threadIdx.x%32;
 int block=id/chunks,c=id%chunks,r=t/4,row=block*16+r;
 const Tile108& p=w[id];
 unsigned m=p.mag[t],n=p.mag[t+32],sign=p.sign[t];
 uint2 lo=table[p.scale[r]],hi=table[p.scale[r+8]];
 uint2* q=reinterpret_cast<uint2*>(dst)+(row*chunks+c)*8+t%4;
 q[0]=expand127(m,sign,lo.x);
 q[4]=expand127(n,sign>>2,lo.x);
 q[64*chunks]=expand127(m>>2,sign>>1,hi.x);
 q[64*chunks+4]=expand127(n>>2,sign>>3,hi.x);
 if(t%4==0){
  int pair=(row/128*(chunks/2)+c/2)*256+(row%32)*8+((row/32)%4)*2+c%2;
  reinterpret_cast<unsigned short*>(sf)[pair]=lo.y;
  reinterpret_cast<unsigned short*>(sf)[pair+64]=hi.y;
 }
}
__global__ void input127(const float* x,Byte* out,Byte* sf,int k,int rows,int* bad){
 int pair=blockIdx.x*(k/2)+blockIdx.y*128+threadIdx.x;
 float2 v=blockIdx.x<rows?reinterpret_cast<const float2*>(x)[pair]:make_float2(0.f,0.f);
 put126(v,out,sf,k,bad);
}
struct FF127{
 uint2* table=nullptr;
 Plan126 plans[2][2];
 void setup(Lt126& lt,cudaStream_t stream){
  table127<<<1,128,0,stream>>>(table);
  for(int d=0;d<2;d++)for(int large=0;large<2;large++)
   plans[d][large].init(lt.lt,d?H:F,d?F:H,lt.sw,lt.sx,Lt126::bytes,large?1024:128);
 }
 void run(Lt126& lt,const Tile108* tiles,const float* src,float* dst,int k,int n,int rows,bool reuse,int* bad,cudaStream_t stream){
  require((k==H&&n==F)||(k==F&&n==H));
  require((rows>0&&rows<=128)||rows==1024);
  int batch=rows==1024?1024:128;
  if(!reuse)input127<<<dim3(batch,k/256),128,0,stream>>>(src,lt.x,lt.sx,k,rows,bad);
  weights127<<<n/16*(k/64)/8,256,0,stream>>>(tiles,table,lt.w,lt.sw,k/64);
  auto& p=plans[k==F][batch==1024];
  float alpha=1.f/128.f,beta=0.f;
  check126(cublasLtMatmul(lt.lt,p.op,&alpha,lt.w,p.a,lt.x,p.b,&beta,dst,p.y,dst,p.y,
     &p.choice.algo,lt.scratch,Lt126::bytes,stream));
 }
};
