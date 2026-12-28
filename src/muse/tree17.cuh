#pragma once
// Store each path in increasing node order. The anchor is row 0.
struct Tree17 {
 int parent[16],level[16],path[16][16],keep[16],secondary[16];
 int forks,used,wide25,accepted25,base21,rank25[16];
 KV* rings[L];
};
constexpr int Short17=65536;
__global__ void gather17(const uint4* w,uint4* out,const int* map,int cols){
 int row=blockIdx.x;
 for(int k=threadIdx.x;k<cols;k+=blockDim.x)out[row*cols+k]=w[map[row]*cols+k];
}
__global__ void grow17(Tree17* tree,int* tokens,const int* ids,const float* scores,
 const float* gate,const BF* pred,const BF* succ,const int* map,int vocab,int n,int* bad,int pos){
 int j=threadIdx.x,lane=j%32,k=j/32;
 __shared__ float score[16],mass[16],front[32];
 __shared__ int option[32];
 if(!j){
  tree->base21=pos;tree->parent[0]=-1;tree->level[0]=0;tree->path[0][0]=0;
  tree->forks=0;tree->used=0;tree->secondary[0]=0;mass[0]=1.f;
 }
 __syncthreads();
 for(int row=0;row<n;row++){
  int r=tree->level[row],prev=tokens[row],loc=ids[r*16+k],id=map?map[loc]:loc;
  float v=0;
  for(int i=lane;i<256;i+=32)v+=float(pred[prev*256+i])*gate[r*256+i]*float(succ[id*256+i]);
  for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
  if(!lane){
   float z=scores[r*vocab+loc]+v;
   if(!isfinite(z)){atomicExch(bad,1);z=0;}
   score[k]=z;
  }
  __syncthreads();
  if(!j){
   int first=-1,second=-1;float peak=-INFINITY;
   for(int a=0;a<16;a++){
    peak=fmaxf(peak,score[a]);
    if(first<0||score[a]>score[first]){second=first;first=a;}
    else if(second<0||score[a]>score[second])second=a;
   }
   float norm=0;for(int a=0;a<16;a++)norm+=expf(score[a]-peak);
   for(int h=0;h<2;h++){
    int a=h?second:first,ix=ids[r*16+a];
    option[2*row+h]=map?map[ix]:ix;
    front[2*row+h]=mass[row]*expf(score[a]-peak)/norm;
   }
   int win=0;for(int h=1;h<2*row+2;h++)if(front[h]>front[win])win=h;
   int next=row+1,p=win/2,d=tree->level[p]+1;
   tokens[next]=option[win];tree->parent[next]=p;tree->level[next]=d;
   tree->rank25[next]=win%2;tree->secondary[next]=win%2;tree->forks+=win%2;
   for(int i=0;i<d;i++)tree->path[next][i]=tree->path[p][i];
   tree->path[next][d]=next;
   mass[next]=terminal(tokens[next])?0.f:front[win];front[win]=-1.f;
  }
  __syncthreads();
 }
 // Prefix closure: every retained child has an earlier retained parent.
 // The anchor always emits once. A terminal proposal adds no further step.
 if(!j && n==15){
  float base=1.f,extra=0.f;
  for(int i=1;i<=7;i++)base+=mass[i];
  for(int i=8;i<=15;i++)extra+=mass[i];
  tokens[16]=int(1000.f*extra/base+0.5f);
 }
}
__global__ void grow25(Tree17* tree,int* tokens,const int* ids,const float* scores,
 const float* gate,const BF* pred,const BF* succ,const int* map,int vocab,int n,int* bad,int pos,int mode25){
 int j=threadIdx.x,lane=j%32,k=j/32;
 __shared__ float score[16],mass[16],front[256],priority[256];
 __shared__ int option[256];
 if(!j){
  tree->base21=pos;tree->parent[0]=-1;tree->level[0]=0;tree->path[0][0]=0;
  tree->forks=0;tree->used=0;tree->secondary[0]=0;mass[0]=1.f;
 }
 __syncthreads();
 for(int row=0;row<n;row++){
  int r=tree->level[row],prev=tokens[row],loc=ids[r*16+k],id=map?map[loc]:loc;
  float v=0;
  for(int i=lane;i<256;i+=32)v+=float(pred[prev*256+i])*gate[r*256+i]*float(succ[id*256+i]);
  for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
  if(!lane){
   float z=scores[r*vocab+loc]+v;
   if(!isfinite(z)){atomicExch(bad,1);z=0;}
   score[k]=z;
  }
  __syncthreads();
  // Each lane ranks one of the sixteen conditional alternatives.
  if(j<16){
   float peak=score[0];
   int rank=0;
   #pragma unroll
   for(int a=0;a<16;a++){
    peak=fmaxf(peak,score[a]);
    rank+=score[a]>score[j]||(score[a]==score[j]&&a<j);
   }
   float norm=0;
   #pragma unroll
   for(int a=0;a<16;a++)norm+=expf(score[a]-peak);
   int i=row*16+rank,ix=ids[r*16+j];
   option[i]=map?map[ix]:ix;
   front[i]=mass[row]*expf(score[j]-peak)/norm;
   // A discount affects scheduling only. Keep unmodified mass for gain19.
   priority[i]=front[i]*(mode25==2?exp2f(-0.25f*r):1.f);
  }
  __syncthreads();
  if(j<32){
   int win=-1;float high=-1.f;
   for(int i=j;i<(row+1)*16;i+=32){
    if(priority[i]>high){high=priority[i];win=i;}
   }
   for(int s=16;s;s/=2){
    float other=__shfl_down_sync(0xffffffff,high,s);
    int idx=__shfl_down_sync(0xffffffff,win,s);
    if(other>high||(other==high&&idx<win)){high=other;win=idx;}
   }
   if(!j){
    int next=row+1,p=win/16,d=tree->level[p]+1;
    tokens[next]=option[win];tree->parent[next]=p;tree->level[next]=d;
    tree->rank25[next]=win%16;tree->secondary[next]=(win%16)!=0;
    for(int i=0;i<d;i++)tree->path[next][i]=tree->path[p][i];
    tree->path[next][d]=next;
    mass[next]=terminal(tokens[next])?0.f:front[win];
    priority[win]=-1.f;
   }
  }
  __syncthreads();
 }
 // Prefix closure: every retained child has an earlier retained parent.
 // The anchor always emits once. A terminal proposal adds no further step.
 if(!j && n==15){
  float base=1.f,extra=0.f;
  for(int i=1;i<=7;i++)base+=mass[i];
  for(int i=8;i<=15;i++)extra+=mass[i];
  tokens[16]=int(1000.f*extra/base+0.5f);
 }
}
__global__ void accept17(Tree17* t,const int* tokens,const int* best,int n,Decision* out){
 Decision a{};int r=0;
 t->forks=t->wide25=t->accepted25=0;
 for(int j=1;j<=n;j++)t->wide25+=t->rank25[j]>=2;
 for(int j=1;j<=n;j++)t->forks+=t->secondary[j];
 for(int i=0;i<=n;i++){
  t->keep[i]=r;int v=best[r];a.ids[a.emitted++]=v;
  if(terminal(v))break;
  int child=-1;
  for(int j=r+1;j<=n;j++)if(t->parent[j]==r&&tokens[j]==v){child=j;break;}
  if(child<0)break;
  r=child;a.accepted++;t->used+=t->secondary[r];t->accepted25+=t->rank25[r]>=2;
 }
 *out=a;
}
// Read and write each channel by the same thread, forward: keep[i]>=i.
__global__ void compact17(Tree17* t,float* taps,int pos,int count){
 int l=blockIdx.x,j=threadIdx.x;
 if(l<L){
  KV* kv=t->rings[l];int cap=l%4==3?C:W;
  for(int i=1;i<count;i++){
   int r=t->keep[i];if(i==r)continue;
   int dst=(pos+i)%cap,src=(pos+r)%cap;
   kv[j*cap+dst]=kv[j*cap+src];kv[(cap+dst)*K+j]=kv[(cap+src)*K+j];
  }
 }else{
  int off=(l-L)*256+j;
  if(off<5*H)for(int i=1;i<count;i++)taps[i*5*H+off]=taps[t->keep[i]*5*H+off];
 }
}
