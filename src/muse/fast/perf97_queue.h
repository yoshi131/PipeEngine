#pragma once
struct Queue97 {
 float cost[16],alt[30];
 int id[30];
 __host__ __device__ void init(Path95& t,int anchor){
  t.ids[0]=anchor;t.depth[0]=0;t.parent[0]=-1;t.ancestor[0][0]=0;
  cost[0]=0;
 }
 __host__ __device__ void add(Path95& t,int i,int best,int second,float gap){
  int p=i-1;
  // Binary softmax with a per-edge penalty for uncertainty outside the top two.
  gap=fminf(gap,60.f);
  float score=cost[p]+log1pf(expf(-gap))+0.08f;
  alt[2*p]=score;id[2*p]=best;
  alt[2*p+1]=score+gap;id[2*p+1]=second;
  int chosen=2*p;
  for(int j=0;j<2*i;j++)if(alt[j]<alt[chosen])chosen=j;
  score=alt[chosen];alt[chosen]=1.e30f;
  int token=id[chosen];p=chosen/2;
  cost[i]=score;t.ids[i]=token;t.parent[i]=p;
  int d=t.depth[i]=t.depth[p]+1;
  for(int j=0;j<d;j++)t.ancestor[i][j]=t.ancestor[p][j];
  t.ancestor[i][d]=i;
 }
};
