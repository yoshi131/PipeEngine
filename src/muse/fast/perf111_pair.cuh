#pragma once
template<int T> BOTH void group111(const Byte* p,int g,int h,const Books& b,float& scale,unsigned& sign,unsigned& lo,unsigned& hi){
 int j=4*g+h;
 if constexpr(T==IQ2_XS){
  unsigned a=word(p+2+2*j);
  sign=parity(a>>9);scale=.125f+.25f*nib(p+66,j/2);
  memcpy(&lo,b.xs+8*(a&511),4);memcpy(&hi,b.xs+8*(a&511)+4,4);
 }else if constexpr(T==IQ2_XXS){
  auto a=p+6+8*g;
  unsigned meta=unsigned(word(a))|(unsigned(word(a+2))<<16);
  sign=parity(meta>>(7*h));scale=.125f+.25f*(meta>>28);
  auto q=b.xxs+8*p[2+8*g+h];memcpy(&lo,q,4);memcpy(&hi,q+4,4);
 }else if constexpr(T==IQ2_S){
  int code=p[2+j]+256*((p[66+g]>>(2*h))&3);
  sign=p[34+j];scale=.125f+.25f*nib(p+74,j/2);
  memcpy(&lo,b.two+8*code,4);memcpy(&hi,b.two+8*code+4,4);
 }else if constexpr(T==IQ3_S){
  int top=p[66+g]>>(2*h);
  int c0=p[2+2*j]+256*(top&1),c1=p[3+2*j]+256*((top>>1)&1);
  sign=p[74+j];scale=1+2*nib(p+106,g);
  memcpy(&lo,b.three+4*c0,4);memcpy(&hi,b.three+4*c1,4);
 }else{
  auto a=p+66+4*g;
  unsigned meta=unsigned(word(a))|(unsigned(word(a+2))<<16);
  sign=parity(meta>>(7*h));scale=.25f+.5f*(meta>>28);
  memcpy(&lo,b.small+4*p[2+2*j],4);memcpy(&hi,b.small+4*p[3+2*j],4);
 }
}
// Embed bytes as 1024+v in binary16. A fused subtraction removes the bias
// before rounding. Keep the stored block multiplier separate until the end.
template<int J> BOTH unsigned pair111(unsigned v,float scale,unsigned d){
 unsigned bits;
#ifdef __CUDA_ARCH__
 bits=__byte_perm(v,0x64646464,(J&1)?0x4342:0x4140);
#else
 v>>=16*(J&1);
 bits=0x64006400u|(v&255)|((v&0xff00)<<8);
#endif
 __half2 a=__halves2half2(__ushort_as_half(bits),__ushort_as_half(bits>>16));
#ifdef __CUDA_ARCH__
 __half2 z=__hfma2(a,__float2half2_rn(scale),__float2half2_rn(-1024.f*scale));
#else
 __half2 z=__floats2half2_rn((__half2float(a.x)-1024.f)*scale,(__half2float(a.y)-1024.f)*scale);
#endif
 __half2 r=__hmul2(z,__half2half2(__ushort_as_half(d)));
 return unsigned(__half_as_ushort(r.x))|(unsigned(__half_as_ushort(r.y))<<16);
}
