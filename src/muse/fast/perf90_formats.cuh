#pragma once
#include <cuda_fp16.h>
using Byte=unsigned char;
struct Books {
 signed char one[2048*8],two[1024*8],xs[512*8],xxs[256*8],three[512*4],small[256*4],nl[16];
};
enum Kind {F32,IQ1_M,IQ1_S,IQ2_S,IQ2_XS,IQ2_XXS,IQ3_S,IQ3_XXS,IQ4_XS,Q2_0,Q2_K,Q3_K,Q4_K,Q8_0};
#define BOTH __host__ __device__ inline
BOTH unsigned word(const Byte* p){return p[0]+256u*p[1];}
BOTH float halfval(unsigned bits){return __half2float(__ushort_as_half(bits));}
BOTH int nib(const Byte* p,int i){return (p[i/2]>>(4*(i&1)))&15;}
BOTH int sign8(int mask,int i){return 1-2*((mask>>(i&7))&1);}
BOTH int parity(unsigned v){
 v&=127;
 unsigned a=v^(v>>4);a^=a>>2;a^=a>>1;
 return v+128*(a&1);
}
// p points at one GGUF quantization block. i indexes a scalar inside it.
template<int T> BOTH float weight(const Byte* p,int i,const Books& b){
 int g=i/32,h=i/16,j=i/8,r=i%8;
 if constexpr(T==Q8_0)return halfval(word(p))*int((signed char)p[2+i]);
 if constexpr(T==Q2_0)return halfval(word(p))*int(((p[2+i/4]>>(2*(i%4)))&3)-1);
 if constexpr(T==Q2_K || T==Q3_K){
  int idx=i/128*32+i%32;
  int shift=2*(g%4);
  if constexpr(T==Q2_K){
   int q=(p[16+idx]>>shift)&3;
   return halfval(word(p+80))*(p[h]&15)*q-halfval(word(p+82))*(p[h]>>4);
  }
  int sc=((p[96+h%8]>>(4*(h/8)))&15)+16*((p[104+h%4]>>(2*(h/4)))&3)-32;
  int q=((p[32+idx]>>shift)&3)-4*(1-((p[i%32]>>g)&1));
  return halfval(word(p+108))*sc*q;
 }
 if constexpr(T==Q4_K){
  auto a=p+4;
  int sc=g<4?a[g]&63:(a[g+4]&15)+16*(a[g-4]>>6);
  int mn=g<4?a[g+4]&63:(a[g+4]>>4)+16*(a[g]>>6);
  int q=(p[16+32*(g/2)+i%32]>>(4*(g%2)))&15;
  return halfval(word(p))*sc*q-halfval(word(p+2))*mn;
 }
 if constexpr(T==IQ1_M){
  unsigned d=0;
  for(int t=0;t<4;t++)d|=unsigned(p[49+2*t]>>4)<<(4*t);
  int sc=(word(p+48+2*(h/4))>>(3*(h%4)))&7;
  int hi=nib(p+32,j);
  return halfval(d)*(2*sc+1)*(b.one[8*(p[j]+256*(hi&7))+r]+(hi&8?-.125f:.125f));
 }
 float d=halfval(word(p));
 if constexpr(T==IQ1_S){
  unsigned a=word(p+34+2*g);
  int code=p[2+j]+256*((a>>(3*(j%4)))&7);
  return d*(1+2*((a>>12)&7))*(b.one[8*code+r]+(a&32768?-.125f:.125f));
 }
 if constexpr(T==IQ2_S){
  int code=p[2+j]+256*((p[66+g]>>(2*(j%4)))&3);
  return d*(.125f+.25f*nib(p+74,h))*b.two[8*code+r]*sign8(p[34+j],i);
 }
 if constexpr(T==IQ2_XS){
  unsigned a=word(p+2+2*j);
  return d*(.125f+.25f*nib(p+66,h))*b.xs[8*(a&511)+r]*sign8(parity(a>>9),i);
 }
 if constexpr(T==IQ2_XXS || T==IQ3_XXS){
  auto q=p+(T==IQ2_XXS?6+8*g:66+4*g);
  unsigned a=word(q)|(word(q+2)<<16);
  int sign=sign8(parity(a>>(7*(j%4))),i);
  int v=T==IQ2_XXS?b.xxs[8*p[2+8*g+j%4]+r]:b.small[4*p[2+i/4]+i%4];
  return d*(.5f+(a>>28))*(T==IQ2_XXS?.25f:.5f)*sign*v;
 }
 if constexpr(T==IQ3_S){
  int code=p[2+i/4]+256*((p[66+g]>>((i/4)%8))&1);
  return d*(1+2*nib(p+106,g))*b.three[code*4+i%4]*sign8(p[74+j],i);
 }
 int sc=nib(p+4,g)+16*((word(p+2)>>(2*g))&3)-32;
 int code=(p[8+g*16+i%16]>>(4*(h%2)))&15;
 return d*sc*b.nl[code];
}
#define FORMATS(X) X(IQ1_M,256,56) X(IQ1_S,256,50) X(IQ2_S,256,82) X(IQ2_XS,256,74) X(IQ2_XXS,256,66) X(IQ3_S,256,110) X(IQ3_XXS,256,98) X(IQ4_XS,256,136) X(Q2_0,64,18) X(Q2_K,256,84) X(Q3_K,256,110) X(Q4_K,256,144) X(Q8_0,32,34)
