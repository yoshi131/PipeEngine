#pragma once
// Wire format: native little-endian Windows, integers and floats are 32 bits.
struct Probe {
 int layer,pos,start,rows,channel,split;
 float input[6656];
 unsigned char q81[208*36];
 float key[256],value[256],normal[256],rotated[256];
 unsigned short stored[2][256];
 int dots[2][416];
 float scales[2][208];
};
static_assert(sizeof(Probe)==44248,"probe layout");
using Sink=int(*)(const Probe*,int);
bool unified_kv(int,const void*,const void*,float*,int,int,int);
// Read only the selected output channel. No model weight buffers leave the device.
__global__ void observe_terms(const unsigned char* w,const unsigned char* q,int* dots,float* scales){
 int b=threadIdx.x;if(b>=208)return;
 auto a=q+36*b;auto v=w+34*b;
 scales[b]=__half2float(*reinterpret_cast<const __half*>(a))*__half2float(*reinterpret_cast<const __half*>(v));
 for(int side=0;side<2;++side){
  int dot=0;
  for(int j=16*side;j<16*(side+1);++j)
   dot+=int(reinterpret_cast<const signed char*>(a+4)[j])*int(reinterpret_cast<const signed char*>(v+2)[j]);
  dots[2*b+side]=dot;
 }
}
inline bool watch_layer(int l){return l==0||l==43||l==46||l==48;}
inline bool watch_pos(int p){return p==3||p==5||p==706||p==741;}

