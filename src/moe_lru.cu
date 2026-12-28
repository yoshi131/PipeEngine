#include <cstdlib>
#include "moe_lru_plan.cuh"

namespace pipe2 {
__global__ void plan_lru(LruState* s,int* ids,int n) { plan_ids(s,ids,n); }
__global__ void fill_lru(const LruState* s, LruWeights w) {
    constexpr int gu=409600/16;
    for(int m=0;m<s->count;++m) {
        int src=s->src[m], dst=s->dst[m];
        for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<2*gu+w.down;j+=gridDim.x*blockDim.x) {
            int k=j<gu?0:j<2*gu?1:2;
            int stride=k==2?w.down:gu;
            w.dev[k][dst*stride+j-k*gu]=w.host[k][src*stride+j-k*gu];
        }
    }
}
void launch_lru(LruState* s,LruWeights w,int* ids,int n,cudaStream_t st) {
    plan_lru<<<1,256,0,st>>>(s,ids,n);
    fill_lru<<<96,256,0,st>>>(s,w);
}

// Whole warps copy contiguous stripes. Preserve only actual overflow slots.
template<int first,int last,bool restore=false>
__global__ void move_stripes(const LruState* s,LruWeights w) {
    constexpr int gu=409600/16;
    for(int m=0;m<s->count;m++) {
        int src=s->src[m],dst=s->dst[m];
        if(restore && dst<s->capacity) continue;
        for(int k=first;k<last;k++) {
            int stride=k==2?w.down:gu;
            for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<stride;j+=gridDim.x*blockDim.x) {
                auto* d=w.dev[k]+dst*stride+j;
                if(dst>=s->capacity) {
                    auto* tmp=w.backup[k]+(dst-s->capacity)*stride+j;
                    if(restore) *d=*tmp;
                    else *tmp=*d;
                }
                if(!restore) *d=w.host[k][src*stride+j];
            }
        }
    }
}
// Step and Verify select at most 64 distinct IDs. The smallest cache
// holds 176, so no destination needs overflow preservation.
template<int First,int Last>
__global__ void copy_small_kernel(const LruState* s,LruWeights w) {
    const int count=s->count;
    if(!count) return;
    for(int m=0;m<count;++m) {
        const int src=s->src[m],dst=s->dst[m];
        #pragma unroll
        for(int k=First;k<Last;++k) {
            const int stride=k==2?w.down:409600/16;
            const uint4* in=w.host[k]+src*stride;
            uint4* out=w.dev[k]+dst*stride;
            // Q3 and Q4 contain 100 and 136 stripes, both multiples of four.
            for(int j=blockIdx.x*1024+threadIdx.x;j<stride;j+=gridDim.x*1024) {
                const uint4 a=in[j],b=in[j+256],c=in[j+512],d=in[j+768];
                out[j]=a; out[j+256]=b; out[j+512]=c; out[j+768]=d;
            }
        }
    }
}
void copy_step_lru(const LruState* s,LruWeights w,cudaStream_t st) {
    copy_small_kernel<0,3><<<16,256,0,st>>>(s,w);
}
void fast_lru(LruState* s,LruWeights w,int* ids,int n,bool planned,cudaStream_t st,
              cudaStream_t aux,cudaEvent_t start,cudaEvent_t done) {
    if(!planned) plan_lru<<<1,256,0,st>>>(s,ids,n);
    if(aux) {
        move_stripes<0,2><<<64,256,0,st>>>(s,w);
        if(cudaEventRecord(start,st)!=cudaSuccess || cudaStreamWaitEvent(aux,start,0)!=cudaSuccess) std::abort();
        move_stripes<2,3><<<32,256,0,aux>>>(s,w);
        if(cudaEventRecord(done,aux)!=cudaSuccess) std::abort();
    } else move_stripes<0,3><<<64,256,0,st>>>(s,w);
}
// Fork after the routing plan. The consumer joins once per projection.
void prefetch_lru(LruState* s,LruWeights w,cudaStream_t st,cudaStream_t aux,
                  cudaEvent_t start,cudaEvent_t gu,cudaEvent_t done,int gu_blocks,int small_blocks,int down_blocks) {
    if(cudaEventRecord(start,st)!=cudaSuccess || cudaStreamWaitEvent(aux,start,0)!=cudaSuccess) std::abort();
    if(small_blocks) copy_small_kernel<0,2><<<small_blocks,256,0,aux>>>(s,w);
    else move_stripes<0,2><<<gu_blocks,256,0,aux>>>(s,w);
    if(cudaEventRecord(gu,aux)!=cudaSuccess) std::abort();
    if(down_blocks) copy_small_kernel<2,3><<<down_blocks,256,0,aux>>>(s,w);
    else move_stripes<2,3><<<32,256,0,aux>>>(s,w);
    if(cudaEventRecord(done,aux)!=cudaSuccess) std::abort();
}
void restore_lru(LruState* s,LruWeights w,cudaStream_t st) {
    move_stripes<0,3,true><<<128,256,0,st>>>(s,w);
}
}
