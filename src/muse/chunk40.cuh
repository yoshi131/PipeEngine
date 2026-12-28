#include <mma.h>
// One warp processes 16 query heads sharing a KV head. The graph bucket
// bounds the grid. The tree supplies the actual position on every replay.
__global__ void chunk40(float* out,const float* q,const KV* kv,int cap,const Tree17* tr){
 using namespace nvcuda;
 int row=blockIdx.y,group=blockIdx.z,part=blockIdx.x,j=threadIdx.x;
 int pos=tr->base21,p=pos+tr->level[row],first=cap==W?max(0,p-2047):0;
 int begin=(first&~63)+part*64,len=min(64,p+1-begin),left=max(0,first-begin);
 if(len<=0)return;
 __shared__ __align__(32) __half input[16][128],tile[128][16];
 __shared__ __align__(32) float scores[16][68];
 __shared__ __align__(32) __half prob[16][72];
 __shared__ int slots[64];
 int kh=group*D;
 for(int i=j;i<64;i+=32){
  int a=begin+i;
  slots[i]=i<len?(a<pos?a:pos+tr->path[row][a-pos])%cap:0;
 }
 __syncwarp();
 for(int i=j;i<2048;i+=32)input[i/128][i%128]=__float2half(q[row*A+group*2048+i]);
 
 __syncwarp();
 wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;
 wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> b;
 wmma::fragment<wmma::accumulator,16,16,16,float> c;
 for(int t=0;t<64;t+=16){
  bool branch=begin+t+16>pos;
  if(branch){
   for(int i=j;i<2048;i+=32)tile[i/16][i%16]=kv[(kh+i/16)*cap+slots[t+i%16]];
   __syncwarp();
  }
  wmma::fill_fragment(c,0.f);
  for(int k=0;k<128;k+=16){
   wmma::load_matrix_sync(a,&input[0][k],128);
   if(branch)wmma::load_matrix_sync(b,&tile[k][0],16);
   else wmma::load_matrix_sync(b,kv+(kh+k)*cap+(begin+t)%cap,cap);
   wmma::mma_sync(c,a,b,c);
  }
  wmma::store_matrix_sync(&scores[0][t],c,68,wmma::mem_row_major);
 }
 __syncwarp();
 float* dst=out+((row*2+group)*gridDim.x+part)*2080;
 int h=j/2,lane=j%2;
 float mx=-INFINITY;
 for(int i=lane;i<len;i+=2)if(i>=left)mx=fmaxf(mx,scores[h][i]);
 mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1))*rsqrtf(128.f);
 float den=0;
 for(int i=lane;i<64;i+=2){
  float e=i>=left&&i<len?expf(scores[h][i]*rsqrtf(128.f)-mx):0.f;
  prob[h][i]=__float2half(e);den+=e;
 }
 den+=__shfl_xor_sync(0xffffffff,den,1);
 if(!lane){dst[2048+h]=mx;dst[2064+h]=den;}
 auto v=&tile[0][0];
 
 __syncwarp();
 for(int t=0;t<128;t+=16){
  wmma::fill_fragment(c,0.f);
  for(int k=0;k<64;k+=16){
   wmma::load_matrix_sync(a,&prob[0][k],72);
   if(begin+k+16<=pos){
    wmma::load_matrix_sync(b,kv+(cap+(begin+k)%cap)*K+kh+t,K);
   }else{
    for(int i=j;i<256;i+=32)v[i]=kv[(cap+slots[k+i/16])*K+kh+t+i%16];
    __syncwarp();
    wmma::load_matrix_sync(b,v,16);
   }
   wmma::mma_sync(c,a,b,c);
  }
  wmma::store_matrix_sync(dst+t,c,128,wmma::mem_row_major);
 }
}
__global__ void merge40(float* y,const float* gate,const float* out,int parts,int cap,const Tree17* tr){
 int r=blockIdx.y,h=blockIdx.x,j=threadIdx.x;
 int n=tr->base21+tr->level[r]+1;
 int count=(n+63)/64-(cap==W?max(0,n-2048)/64:0);
 auto src=out+((r*2+h/16)*parts)*2080;
 __shared__ float scale[128];
 if(j<count)scale[j]=src[j*2080+2048+h%16];
 __syncthreads();
 float mx=-INFINITY;
 for(int i=0;i<count;i++)mx=fmaxf(mx,scale[i]);
 __syncthreads();
 if(j<count)scale[j]=expf(scale[j]-mx);
 __syncthreads();
 float num=0,sum=0;
 for(int i=0;i<count;i++){
  num+=scale[i]*src[i*2080+(h%16)*128+j];
  sum+=scale[i]*src[i*2080+2064+h%16];
 }
 int o=r*A+h*D+j;
 y[o]=(num/sum)/(1.f+expf(-gate[o]));
}
