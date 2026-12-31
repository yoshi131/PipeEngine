// Batched BF16 draft projections, use the same packed input as the target.
__global__ void dense95(const BF* w,const uint4* x,float* y,int k,int n){
 int t=threadIdx.x,lane=t%32,warp=t/32,r=lane/4,h=lane%4;
 int base=16*blockIdx.x+r;
 float acc[8]={};
 for(int slice=warp;slice<k/16;slice+=8){
  uint4 in=x[slice*32+lane];
  unsigned a[4];
  #pragma unroll
  for(int j=0;j<4;j++){
   auto p=w+(base+(j%2)*8)*k+slice*16+2*h+(j/2)*8;
   a[j]=pair93(float(p[0]),float(p[1]));
  }
  mma93(acc,a,in.x,in.y);
  mma93(acc+4,a,in.z,in.w);
 }
 __shared__ float part[8][8][32];
 #pragma unroll
 for(int i=0;i<8;i++)part[warp][i][lane]=acc[i];
 __syncthreads();
 float sum=0;
 #pragma unroll
 for(int i=0;i<8;i++)sum+=part[i][warp][lane];
 y[((warp/4)*8+2*h+warp%2)*n+base+8*((warp/2)%2)]=sum;
}
