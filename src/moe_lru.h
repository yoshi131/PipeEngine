#pragma once
#include <cuda_runtime.h>
namespace pipe2 {
constexpr int kKeep = 216;
constexpr int kFastKeep = 221;
struct LruState {
    unsigned arrivals;
    int logical[64];
    int capacity, order[256], slot[256];
    int count, src[80], dst[80];
};
struct LruWeights {
    uint4 *dev[3], *host[3];
    int down;
    uint4* backup[3];
};
void copy_step_lru(const LruState*,LruWeights,cudaStream_t);
void packed_step_router(const float*,int*,float*,LruState*,LruWeights,bool,cudaStream_t,bool);
void fused_step_router(const float*,int*,float*,LruState*,cudaStream_t);
void fused_verify_router(const float*,int*,float*,int,LruState*,cudaStream_t,bool);
void fast_lru(LruState*,LruWeights,int*,int,bool,cudaStream_t,cudaStream_t,cudaEvent_t,cudaEvent_t);
void prefetch_lru(LruState*,LruWeights,cudaStream_t,cudaStream_t,cudaEvent_t,cudaEvent_t,cudaEvent_t,int,int,int);
void restore_lru(LruState*,LruWeights,cudaStream_t);
void launch_lru(LruState*, LruWeights, int*, int, cudaStream_t);
}
