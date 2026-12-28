#include <mma.h>
// Four draft rows x four heads share one KV head. Draft sees all B masks,
// but the lower bound of the sliding window depends on the query row.
__global__ void draftParts46(float* tmp,const float* q,const KV* kv,int pos){
 using namespace nvcuda;
 int j=threadIdx.x,g=blockIdx.z,rb=blockIdx.y*4,tile=blockIdx.x;
 int start=(pos-2047)&~63,base=start+64*tile,end=pos+B;
 if(base>=end)return;
 int col=g*128;
 __shared__ __align__(32) __half query[16][128],weights[16][72],lastK[16][16];
 __shared__ __align__(32) float scores[16][68];
 for(int i=j;i<2048;i+=32){
  int h=i>>7;
  query[h][i&127]=__float2half(q[(rb+h/4)*A+(4*g+h%4)*128+(i&127)]);
 }
 __syncwarp();
 wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;
 wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> b;
 wmma::fragment<wmma::accumulator,16,16,16,float> c;
 for(int t=0;t<64;t+=16){
  wmma::fill_fragment(c,0.f);
  for(int k=0;k<128;k+=16){
   wmma::load_matrix_sync(a,&query[0][k],128);
   if(base+t+16<=end)wmma::load_matrix_sync(b,kv+(col+k)*W+(base+t)%W,W);
   else{
    for(int x=j;x<256;x+=32){
     int r=base+t+x%16;
     lastK[x/16][x%16]=r<end?kv[(col+k+x/16)*W+r%W]:__float2half(0.f);
    }
    __syncwarp();
    wmma::load_matrix_sync(b,&lastK[0][0],16);
   }
   wmma::mma_sync(c,a,b,c);
  }
  wmma::store_matrix_sync(&scores[0][t],c,68,wmma::mem_row_major);
 }
 __syncwarp();
 auto dst=tmp+((blockIdx.y*8+g)*gridDim.x+tile)*2080;
 int h=j/2,lane=j%2,lo=pos+rb+h/4-2047-base,hi=end-base;
 float peak=-INFINITY;
 for(int i=lane;i<64;i+=2)if(i>=lo && i<hi)peak=fmaxf(peak,scores[h][i]);
 peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1))*rsqrtf(128.f);
 float sum=0;
 for(int i=lane;i<64;i+=2){
  float v=i>=lo&&i<hi?expf(scores[h][i]*rsqrtf(128.f)-peak):0.f;
  weights[h][i]=__float2half(v);sum+=v;
 }
 sum+=__shfl_xor_sync(0xffffffff,sum,1);
 if(!lane){dst[2048+h]=peak;dst[2064+h]=sum;}
 __syncwarp();
 // Use only initialized V rows for the partially covered final tile.
 auto tail=&query[0][0];
 for(int t=0;t<128;t+=16){
  wmma::fill_fragment(c,0.f);
  for(int k=0;k<64;k+=16){
   wmma::load_matrix_sync(a,&weights[0][k],72);
   if(base+k+16<=end)wmma::load_matrix_sync(b,kv+(W+(base+k)%W)*DK+col+t,DK);
   else{
    for(int x=j;x<256;x+=32){
     int r=base+k+x/16;
     tail[x]=r<end?kv[(W+r%W)*DK+col+t+x%16]:__float2half(0.f);
    }
    __syncwarp();
    wmma::load_matrix_sync(b,tail,16);
   }
   wmma::mma_sync(c,a,b,c);
  }
  wmma::store_matrix_sync(dst+t,c,128,wmma::mem_row_major);
 }
}
__global__ void draftMerge46(float* y,const float* tmp,int parts){
 int r=blockIdx.y,h=blockIdx.x,j=threadIdx.x,sub=(r%4)*4+h%4;
 const float* src=tmp+((r/4*8+h/4)*parts)*2080;
 __shared__ float scale[34];
 if(j<parts)scale[j]=src[j*2080+2048+sub];
 __syncthreads();
 float mx=-INFINITY;
 for(int i=0;i<parts;i++)mx=fmaxf(mx,scale[i]);
 __syncthreads();
 if(j<parts)scale[j]=expf(scale[j]-mx);
 __syncthreads();
 float num=0,den=0;
 for(int i=0;i<parts;i++){
  num+=scale[i]*src[i*2080+sub*128+j];
  den+=scale[i]*src[i*2080+2064+sub];
 }
 y[r*A+h*128+j]=num/den;
}
