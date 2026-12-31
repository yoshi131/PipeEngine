#pragma once
#include "perf90_formats.cuh"
struct Element {int value;float scale,bias;};
template<int T> BOTH Element splitWeight(const Byte* p,int i,const Books& b){
 int g=i/32,h=i/16,j=i/8,r=i%8;
 if constexpr(T==Q8_0)return {int((signed char)p[2+i]),halfval(word(p)),0};
 if constexpr(T==Q2_0)return {int(((p[2+i/4]>>(2*(i%4)))&3)-1),halfval(word(p)),0};
 if constexpr(T==Q2_K || T==Q3_K){
  int idx=i/128*32+i%32;
  int shift=2*(g%4);
  if constexpr(T==Q2_K){
   int q=(p[16+idx]>>shift)&3;
   return {q,halfval(word(p+80))*(p[h]&15),-halfval(word(p+82))*(p[h]>>4)};
  }
  int sc=((p[96+h%8]>>(4*(h/8)))&15)+16*((p[104+h%4]>>(2*(h/4)))&3)-32;
  int q=((p[32+idx]>>shift)&3)-4*(1-((p[i%32]>>g)&1));
  return {q,halfval(word(p+108))*sc,0};
 }
 if constexpr(T==Q4_K){
  auto a=p+4;
  int sc=g<4?a[g]&63:(a[g+4]&15)+16*(a[g-4]>>6);
  int mn=g<4?a[g+4]&63:(a[g+4]>>4)+16*(a[g]>>6);
  int q=(p[16+32*(g/2)+i%32]>>(4*(g%2)))&15;
  return {q,halfval(word(p))*sc,-halfval(word(p+2))*mn};
 }
 if constexpr(T==IQ1_M){
  unsigned d=0;
  for(int t=0;t<4;t++)d|=unsigned(p[49+2*t]>>4)<<(4*t);
  int sc=(word(p+48+2*(h/4))>>(3*(h%4)))&7;
  int hi=nib(p+32,j);
  return {8*b.one[8*(p[j]+256*(hi&7))+r]+(hi&8?-1:1),halfval(d)*(2*sc+1)*.125f,0};
 }
 float d=halfval(word(p));
 if constexpr(T==IQ1_S){
  unsigned a=word(p+34+2*g);
  int code=p[2+j]+256*((a>>(3*(j%4)))&7);
  return {8*b.one[8*code+r]+(a&32768?-1:1),d*(1+2*((a>>12)&7))*.125f,0};
 }
 if constexpr(T==IQ2_S){
  int code=p[2+j]+256*((p[66+g]>>(2*(j%4)))&3);
  return {b.two[8*code+r]*sign8(p[34+j],i),d*(.125f+.25f*nib(p+74,h)),0};
 }
 if constexpr(T==IQ2_XS){
  unsigned a=word(p+2+2*j);
  return {b.xs[8*(a&511)+r]*sign8(parity(a>>9),i),d*(.125f+.25f*nib(p+66,h)),0};
 }
 if constexpr(T==IQ2_XXS || T==IQ3_XXS){
  auto q=p+(T==IQ2_XXS?6+8*g:66+4*g);
  unsigned a=word(q)|(word(q+2)<<16);
  int sign=sign8(parity(a>>(7*(j%4))),i);
  int v=T==IQ2_XXS?b.xxs[8*p[2+8*g+j%4]+r]:b.small[4*p[2+i/4]+i%4];
  return {sign*v,d*(.5f+(a>>28))*(T==IQ2_XXS?.25f:.5f),0};
 }
 if constexpr(T==IQ3_S){
  int code=p[2+i/4]+256*((p[66+g]>>((i/4)%8))&1);
  return {b.three[code*4+i%4]*sign8(p[74+j],i),d*(1+2*nib(p+106,g)),0};
 }
 int sc=nib(p+4,g)+16*((word(p+2)>>(2*g))&3)-32;
 int code=(p[8+g*16+i%16]>>(4*(h%2)))&15;
 return {b.nl[code],d*sc,0};
}
