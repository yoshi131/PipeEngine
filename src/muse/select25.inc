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
