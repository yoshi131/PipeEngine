#pragma once
struct Path95 {
 int ids[16],parent[16],depth[16],ancestor[16][16];
};
struct Result95 {
 int count,token[16],path[16];
};
// Edges always point to lower-numbered rows. Row zero holds the last output.
__host__ __device__ inline void layout95(Path95& t){
 for(int i=0;i<16;i++){
  int p=i==0?-1:i<12?i-1:i<15?i-12:12;
  t.parent[i]=p;
  t.depth[i]=p<0?0:t.depth[p]+1;
  int node=i;
  for(int j=t.depth[i];j>=0;j--){
   t.ancestor[i][j]=node;
   node=t.parent[node];
  }
 }
}
__host__ __device__ inline void select95(const Path95& t,const int* best,int room,Result95& r){
 r.count=0;
 for(int i=0;i>=0 && r.count<room && r.count<16;){
  int id=best[i];
  r.path[r.count]=i;r.token[r.count++]=id;
  if(id==200001||id==200008)break;
  int next=-1;
  for(int j=i+1;j<16;j++)if(t.parent[j]==i && t.ids[j]==id){next=j;break;}
  i=next;
 }
}
