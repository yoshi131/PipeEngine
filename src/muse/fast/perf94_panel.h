#pragma once
#include <cstring>
#include "perf92_integer.cuh"

// count is the number of consecutive groups of 16 output rows.
inline void transpose94(Byte* dst,const Byte* src,int count,int chunks,int stride){
 for(int group=0;group<count;group++){
  for(int col=0;col<chunks;col++){
   for(int row=0;row<16;row++){
    auto in=(size_t(group*16+row)*chunks+col)*stride;
    auto out=((size_t(group)*chunks+col)*16+row)*stride;
    std::memcpy(dst+out,src+in,stride);
   }
  }
 }
}

// Two adjacent coefficients in a half2 always share a multiplier and offset.
template<int T> BOTH float2 unpack94(const Byte* p,int i,const Books& b){
 Element e=splitWeight<T>(p,i,b);
 int other=splitWeight<T>(p,i+1,b).value;
 float2 v={e.value*e.scale,other*e.scale};
 if constexpr(T==Q2_K || T==Q4_K){v.x+=e.bias;v.y+=e.bias;}
 return v;
}
