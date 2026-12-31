// Long global attention only. One CTA per query head and tree row.
// Recompute live partitions on every graph replay; the stride stays fixed.
__global__ void merge80(float* y,const float* gate,const float* out,int parts,
                        const Tree17* tr,int* bad80){
 const int r=blockIdx.y,h=blockIdx.x,j=threadIdx.x,w=j/32,lane=j%32;
 const int n=tr->base21+tr->level[r]+1, count=(n+63)/64;
 if(n<=0 || count>parts || parts>1024){
  if(!j)atomicExch(bad80,1);
  return;
 }
 const float* src=out+(r*2+h/16)*parts*2080;
 const int head=h%16;
 __shared__ float scales[1024],partial[8],sums[8][128];
 float peak=-INFINITY;
 for(int i=j;i<count;i+=256){
  float a=src[i*2080+2048+head];
  scales[i]=a;
  peak=fmaxf(peak,a);
 }
 for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
 if(!lane)partial[w]=peak;
 __syncthreads();
 peak=partial[lane&7];
 for(int d=4;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
 __syncthreads();
 float den=0.f;
 for(int i=j;i<count;i+=256){
  float f=expf(scales[i]-peak);
  scales[i]=f;
  den+=f*src[i*2080+2064+head];
 }
 for(int d=16;d;d>>=1)den+=__shfl_xor_sync(0xffffffff,den,d);
 if(!lane)partial[w]=den;
 __syncthreads();
 den=partial[lane&7];
 for(int d=4;d;d>>=1)den+=__shfl_xor_sync(0xffffffff,den,d);
 float4 acc=make_float4(0,0,0,0);
 for(int i=w;i<count;i+=8){
  float f=scales[i];
  float4 v=reinterpret_cast<const float4*>(src+i*2080+head*128)[lane];
  acc.x+=v.x*f;acc.y+=v.y*f;acc.z+=v.z*f;acc.w+=v.w*f;
 }
 sums[w][4*lane]=acc.x;sums[w][4*lane+1]=acc.y;
 sums[w][4*lane+2]=acc.z;sums[w][4*lane+3]=acc.w;
 __syncthreads();
 if(j<128){
  float num=0.f;
  #pragma unroll
  for(int t=0;t<8;t++)num+=sums[t][j];
  int o=r*A+h*D+j;
  float value=(num/den)/(1.f+expf(-gate[o]));
  if(!(den>0.f)||!isfinite(value))atomicExch(bad80,1);
  y[o]=value;
 }
}
