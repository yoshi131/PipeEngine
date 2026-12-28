#include <mma.h>
__global__ void exact29(const BF* w,const float* x,float* y){
 int c=blockIdx.x,j=threadIdx.x;
 float sums[16]={};
 #pragma unroll 2
 for(int k=j;k<H;k+=256){
  float a=float(w[c*H+k]);
  #pragma unroll
  for(int r=0;r<16;r++)sums[r]+=a*x[r*H+k];
 }
 __shared__ float tmp[16][256];
 #pragma unroll
 for(int r=0;r<16;r++)tmp[r][j]=sums[r];
 __syncthreads();
 for(int stride=128;stride;stride/=2){
  for(int i=j;i<stride*16;i+=256){
   int r=i/stride,k=i%stride;
   tmp[r][k]+=tmp[r][k+stride];
  }
  __syncthreads();
 }
 if(j<16)y[j*1664+c]=tmp[j][0];
}
__global__ void bf29(const float* x,BF* dst){
 int i=blockIdx.x*256+threadIdx.x;
 dst[i]=__float2bfloat16(x[i]);
}
__global__ void tensor29(const BF* w,const BF* x,float* y){
 using namespace nvcuda;
 int col=blockIdx.x*16;
 wmma::fragment<wmma::matrix_a,16,16,16,BF,wmma::row_major> a;
 wmma::fragment<wmma::matrix_b,16,16,16,BF,wmma::col_major> b;
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;
 wmma::fill_fragment(acc,0.f);
 #pragma unroll 4
 for(int k=0;k<H;k+=16){
  wmma::load_matrix_sync(a,x+k,H);
  wmma::load_matrix_sync(b,w+col*H+k,H);
  wmma::mma_sync(acc,a,b,acc);
 }
 wmma::store_matrix_sync(y+col,acc,1664,wmma::mem_row_major);
}
// Target argmax using the same total order after the existing soft cap.
template<bool merge> __global__ void best29(const float* scores,int* part,int* out,int* bad){
 int r=blockIdx.y,j=threadIdx.x;
 __shared__ int ix[256];__shared__ float val[256];
 int win=V;float high=-INFINITY;
 for(int i=blockIdx.x*256+j;i<(merge?256:V);i+=65536){
  int id=merge?part[r*256+i]:i;
  if(id>=V)continue;
  float z=scores[r*V+id];
  if(!isfinite(z)){atomicExch(bad,1);continue;}
  if(better(z,id,high,win)){high=z;win=id;}
 }
 ix[j]=win;val[j]=high;__syncthreads();
 for(int t=128;t;t/=2){
  if(j<t&&better(val[j+t],ix[j+t],val[j],ix[j])){ix[j]=ix[j+t];val[j]=val[j+t];}
  __syncthreads();
 }
 if(!j){
  if constexpr(merge)out[r]=ix[0]==V?0:ix[0];
  else part[r*256+blockIdx.x]=ix[0];
 }
}
