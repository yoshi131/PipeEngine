#pragma once
#include "moe_lru.h"
namespace pipe2 {
// One CTA, <=64 selections. Keep logical IDs in registers until remapping.
// All lanes read the old order before publishing any change to it.
__device__ __forceinline__ void plan_small(LruState* s,int* ids,int n,const volatile int* input) {
    __shared__ int used[256],map[256],victims[64],sums[8];
    const int i=threadIdx.x, lane=i&31, warp=i>>5, keep=s->capacity;
    const int logical=i<n?input[i]:0;
    const int old=i<keep?s->order[i]:0;
    used[i]=0;
    map[i]=s->slot[i];
    __syncthreads();
    if(i<n) atomicExch(used+logical,1);
    __syncthreads();
    const bool idle=i<keep && !used[old], miss=used[i] && map[i]<0;
    const unsigned a=__ballot_sync(0xffffffff,idle), b=__ballot_sync(0xffffffff,miss);
    if(!lane) sums[warp]=__popc(a)+(__popc(b)<<16);
    __syncthreads();
    const unsigned lower=(1u<<lane)-1;
    int rank=__popc(a&lower)+(__popc(b&lower)<<16), total=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        if(j<warp) rank+=sums[j];
        total+=sums[j];
    }
    const int freeCount=total&65535, pos=rank&65535, misses=total>>16;
    if(!i) s->count=misses;
    // Stable partition is required even on hits. At most 64 distinct IDs,
    // so all misses fit in untouched slots (minimum capacity 176).
    if(i<keep) {
        if(idle && pos<misses) {
            victims[pos]=old;
            s->slot[old]=-1;
        } else s->order[(idle?pos:freeCount+i-pos)-misses]=old;
    }
    if(misses) {
        __syncthreads();
        if(miss) {
            const int m=rank>>16, dst=map[victims[m]];
            s->slot[i]=dst;
            s->order[keep-misses+m]=i;
            s->src[m]=i;
            s->dst[m]=dst;
            map[i]=dst;
        }
        __syncthreads();
    }
    if(i<n) ids[i]=map[logical];
}
// Each batch touches a set. Keep hits, evict oldest untouched slots first.
// Extra misses live in the shared tail for this layer only.
__device__ __forceinline__ void plan_ids(LruState* s, int* ids, int n) {
    __shared__ int sums[8];
    __shared__ int used[256], map[256], victims[256];
    const int Keep=s->capacity;
    int i=threadIdx.x;
    used[i]=0;
    map[i]=s->slot[i];
    __syncthreads();
    for(int j=i;j<n;j+=256) atomicExch(used+ids[j],1);
    __syncthreads();
    int old=i<Keep?s->order[i]:0;
    bool idle=i<Keep && !used[old];
    bool miss=used[i] && map[i]<0;
    // Two independent 16-bit prefix counts packed into one word.
    int lane=i&31, warp=i>>5;
    int item=int(idle)+(int(miss)<<16), scan=item;
    for(int d=1;d<32;d*=2) {
        int v=__shfl_up_sync(0xffffffff,scan,d);
        if(lane>=d) scan+=v;
    }
    if(lane==31) sums[warp]=scan;
    __syncthreads();
    int rank=scan-item,total=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        if(j<warp) rank+=sums[j];
        total+=sums[j];
    }
    int freeCount=total&65535, misses=total>>16;
    int drop=min(freeCount,misses), pos=rank&65535;
    if(idle && pos<drop) victims[pos]=old;
    __syncthreads();
    if(i==0) s->count=misses;
    if(i<Keep) {
        if(idle && pos<drop) s->slot[old]=-1;
        else s->order[(idle?pos:freeCount+i-pos)-drop]=old;
    }
    if(miss) {
        int m=rank>>16;
        int dst=Keep+m-drop;
        if(m<drop) {
            dst=map[victims[m]];
            s->slot[i]=dst;
            s->order[Keep-drop+m]=i;
        }
        s->src[m]=i;
        s->dst[m]=dst;
        map[i]=dst;
    }
    __syncthreads();
    for(int j=i;j<n;j+=256) ids[j]=map[ids[j]];
}
}
