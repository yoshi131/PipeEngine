__global__ void attention30(float* y,const float* q,const float* gate,const KV* kv,int pos,int cap,float* workspace,const Tree17* tree){
 if(tree)pos=tree->base21;
 if(pos>1024-B){fallback30<false,true>(y,q,gate,kv,pos,cap,workspace,tree);return;}
 int h=blockIdx.x,r=blockIdx.y,j=threadIdx.x,off=r*A+h*D;
 int p=pos+(tree?tree->level[r]:r),first=cap==W?max(0,p-2047):0;
 const int n=p+1-first;
 int kh=h/16*D;
 __shared__ float local[1024];
 __shared__ float query[D];
 if(j<D)query[j]=q[off+j];
 __syncthreads();
 float peak=-INFINITY;
 for(int i=j;i<n;i+=256){
  int slot=tree&&i>=pos?pos+tree->path[r][i-pos]:i;
  float dot=0;
  #pragma unroll 16
  for(int d=0;d<D;d++)dot+=query[d]*float(kv[(kh+d)*cap+slot]);
  local[i]=dot*rsqrtf(128.f);peak=fmaxf(peak,local[i]);
 }
 peak=reduce256(peak,true);float sum=0;
 for(int i=j;i<n;i+=256){local[i]=expf(local[i]-peak);sum+=local[i];}
 sum=reduce256(sum,false);
 if(j<D){
  float z=0;
  auto value=kv+cap*K+kh+j;
  int prefix=tree?pos:n;
  #pragma unroll 8
  for(int i=0;i<prefix;i++)z+=local[i]*float(value[i*K]);
  if(tree)for(int i=pos;i<n;i++)z+=local[i]*float(value[(pos+tree->path[r][i-pos])*K]);
  z/=sum;z/=1.f+expf(-gate[off+j]);y[off+j]=z;
 }
}

__global__ void attention35(float* y,const float* q,const float* gate,const KV* kv,int pos,int cap,float* workspace,const Tree17* tree){
 if(tree)pos=tree->base21;
 if(cap!=W && pos>6144-B){fallback30<false,true>(y,q,gate,kv,pos,cap,workspace,tree);return;}
 int h=blockIdx.x,r=blockIdx.y,j=threadIdx.x,off=r*A+h*D;
 int p=pos+(tree?tree->level[r]:r),first=cap==W?max(0,p-2047):0;
 const int n=p+1-first;
 int kh=h/16*D;
 __shared__ float local[6144];
 __shared__ float query[D];
 if(j<D)query[j]=q[off+j];
 __syncthreads();
 float peak=-INFINITY;
 for(int i=j;i<n;i+=256){
  int a=first+i; int slot=(tree&&a>=pos?pos+tree->path[r][a-pos]:a)%cap;
  float dot=0;
  #pragma unroll 16
  for(int d=0;d<D;d++)dot+=query[d]*float(kv[(kh+d)*cap+slot]);
  local[i]=dot*rsqrtf(128.f);peak=fmaxf(peak,local[i]);
 }
 peak=reduce256(peak,true);float sum=0;
 for(int i=j;i<n;i+=256){local[i]=expf(local[i]-peak);sum+=local[i];}
 sum=reduce256(sum,false);
 if(j<D){
  float z=0;
  auto value=kv+cap*K+kh+j;
  int prefix=tree?pos-first:n;
  #pragma unroll 8
  for(int i=0;i<prefix;i++)z+=local[i]*float(value[((first+i)%cap)*K]);
  if(tree)for(int i=prefix;i<n;i++)z+=local[i]*float(value[((pos+tree->path[r][i-prefix])%cap)*K]);
  z/=sum;z/=1.f+expf(-gate[off+j]);y[off+j]=z;
 }
}
