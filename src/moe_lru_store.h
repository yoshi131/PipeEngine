#pragma once
#include "moe_lru.h"
namespace pipe2 {
// Separate arenas for Gate, Up and Down. A large batch can temporarily
// borrow the beginning of the following layer on the same stream.
// Repack proceeds in ascending layer order before those bytes are live.
struct LruStore {
    struct Tensor {
        unsigned char* base=nullptr;
        size_t bytes=0, prefix=0;
        void* host=nullptr;
    } t[40][3];
    unsigned char* arena[3]{};
    unsigned char* scratch[3]{};
    LruState* states=nullptr;
    LruWeights weights[40]{};
    // The last four layers and KV share one allocation. Layers 35 and
    // 39 are resident, so neither arena needs trailing overflow padding.
    unsigned char* pool=nullptr;
    size_t pool_bytes=0;
    bool adaptive=false, broken=false;
    int normal[40]{};
    // During MoE only, the main FP16 expansion buffer and unused union
    // tail hold spill copies. Experts stay resident across prompt boundaries.
    int reused_slots=0;
    bool share_ple_taps=false;
    size_t spill[3]{};
    bool bind_spill(void* fp,size_t fpBytes,void* tail,size_t tailBytes) {
        if(!fp || !tail || spill[0]+spill[1]>fpBytes || spill[2]>tailBytes) return false;
        scratch[0]=static_cast<unsigned char*>(fp);
        scratch[1]=scratch[0]+spill[0];
        scratch[2]=static_cast<unsigned char*>(tail);
        for(auto& w:weights) for(int k=0;k<3;++k)
            w.backup[k]=reinterpret_cast<uint4*>(scratch[k]);
        fprintf(stderr,"[LRU] reused=%zu bytes slots=%d L6=%d L8=%d\n",
                spill[0]+spill[1]+spill[2],reused_slots,capacity[6],capacity[8]);
        return true;
    }
    int initial_rows=8192;
    int extra_slots(int rows) const {
        return initial_rows==4096 ? reused_slots+(rows==4096?242:130) : (rows==8192?166:80);
    }
    int kv_rows=0;
    unsigned char* arrange(int rows) {
        size_t used=0;
        for(int l=36;l<40;++l) capacity[l]=rows==initial_rows?256:normal[l];
        for(int k=0;k<3;++k) for(int l=36;l<40;++l) {
            auto& x=t[l][k];
            x.prefix=x.bytes/256*capacity[l];
            if(used+x.bytes>pool_bytes) return nullptr;
            x.base=pool+used;
            weights[l].dev[k]=reinterpret_cast<uint4*>(x.base);
            used+=x.prefix;
        }
        if(used+size_t(rows)*5440>pool_bytes) return nullptr;
        kv_rows=rows;
        return pool+used;
    }
    bool lite=false, joined=false;
    bool fast=false, early=false;
    int group_blocks=0;
    cudaEvent_t gu=nullptr;
    int capacity[40]{};
    bool resident(int l) const { return capacity[l]==256; }
    cudaStream_t copy=nullptr;
    cudaEvent_t start=nullptr, done=nullptr;
    ~LruStore() {
        if(copy) cudaStreamDestroy(copy);
        if(start) cudaEventDestroy(start);
        if(gu) cudaEventDestroy(gu);
        if(done) cudaEventDestroy(done);
        if(pool) cudaFree(pool);
        if(states) cudaFree(states);
        for(auto& layer:t) for(auto& x:layer) if(x.host) cudaFreeHost(x.host);
        for(auto a:arena) if(a) cudaFree(a);
    }
    bool init(const char* policy) {
        // Calibrated on the first 20 mixed requests of the h128 routing trace.
        // Both policies budget 11250.75 MiB including the two spill buffers.
        static constexpr int profile[40]={
            256,256,256,256,256,256,202,176,198,234,
            176,234,226,236,256,176,176,216,256,176,
            176,176,238,256,176,176,256,176,176,236,
            176,176,176,178,182,256,228,224,230,256
        };
        bool layered=fast && policy && !strcmp(policy,"layer");
        bool uniform=fast && policy && !strcmp(policy,"uniform");
        for(int l=0;l<40;++l) {
            capacity[l]=layered?profile[l]:uniform?217:fast?kFastKeep:kKeep;
            if(capacity[l]<176 || capacity[l]>256) return false;
        }
        const char* dyn=getenv("PIPE2_KV_MOE");
        const bool compact=layered && dyn && !strcmp(dyn,"4k");
        adaptive=compact || (layered && dyn && !strcmp(dyn,"1"));
        if(adaptive) {
            for(int l=0;l<40;++l) normal[l]=capacity[l];
            // Recover 80 slots from redundant trailing padding.
            for(int l:{9,13,22,29,36,37,38}) capacity[l]=256;
            if(compact) {
                initial_rows=4096;
                // 112 tail slots cost at most 147 MiB of the 148.75 MiB KV delta.
                normal[36]=220; normal[37]=214; normal[38]=222;
                capacity[6]=190; capacity[33]=176; capacity[34]=180;
                for(int l:{11,12,17}) capacity[l]=256;
                const char* share=getenv("PIPE2_PREFILL_REUSE");
                if(share && !strcmp(share,"layer8")) {
                    capacity[8]=256; capacity[6]+=28; reused_slots=86;
                } else if(share && (!strcmp(share,"keep16") || !strcmp(share,"keep13"))) {
                    // Same slot count per quantization group as layer8. Keep the KV tail unchanged.
                    static constexpr int keep16[36]={
                        256,256,256,256,256,256,203,181,256,256,198,256,
                        234,256,256,176,176,223,256,176,176,178,256,256,
                        177,176,256,176,233,236,176,176,176,178,181,256,
                    };
                    static constexpr int keep13[36]={
                        256,256,256,256,256,256,203,203,256,239,233,237,
                        234,256,256,177,176,222,256,176,176,232,238,256,
                        177,176,256,176,176,236,176,176,176,178,181,256,
                    };
                    const int* plan=!strcmp(share,"keep16") ? keep16 : keep13;
                    for(int l=0;l<36;++l) capacity[l]=plan[l];
                    reused_slots=86;
                } else if(share && (!strcmp(share,"py16") || !strcmp(share,"py13") || !strcmp(share,"py17"))) {
                    // h128 mixed trace, Python-weighted. 24 additional Q4-down slots vs keep16.
                    static constexpr int py16[36]={
                        256,256,256,256,256,256,176,176,256,238,187,256,
                        256,256,256,183,176,222,256,176,176,176,238,256,
                        176,176,256,176,176,235,238,176,176,177,256,256,
                    };
                    static constexpr int py13[36]={
                        256,256,256,256,256,256,179,176,221,238,186,256,
                        234,256,256,241,177,222,256,176,176,176,240,256,
                        176,176,256,176,176,235,239,177,176,183,242,256,
                    };
                    static constexpr int py17[36]={
                        256,256,256,256,256,256,176,176,256,256,176,256,
                        256,256,256,176,176,222,256,176,176,176,238,256,
                        176,176,256,176,176,235,238,176,176,177,256,256,
                    };
                    const int* plan=!strcmp(share,"py16") ? py16 : !strcmp(share,"py13") ? py13 : py17;
                    for(int l=0;l<36;++l) capacity[l]=plan[l];
                    reused_slots=110;
                    share_ple_taps=true;
                } else if(share && !strcmp(share,"slim13")) {
                    // Same arena size as keep16, 13 resident layers before the KV tail.
                    static constexpr int slim13[36]={
                        256,256,256,244,256,256,176,176,256,238,186,256,
                        234,256,256,206,177,222,256,176,176,176,238,256,
                        176,176,256,176,176,235,239,177,176,177,241,256,
                    };
                    for(int l=0;l<36;++l) capacity[l]=slim13[l];
                    reused_slots=86;
                    share_ple_taps=true;
                } else if(share && !strcmp(share,"layer6")) {
                    capacity[6]=256; capacity[8]+=16; reused_slots=82;
                }
            }
        }
        const char* hit=getenv("PIPE2_LRU_HIT");
        joined=fast && hit && !strcmp(hit,"join");
        lite=joined || (fast && hit && !strcmp(hit,"lite"));
        if(lite) fprintf(stderr,"[LRU] small=1 joined=%d\n",int(joined));
        const char* mode=getenv("PIPE2_LRU_EARLY");
        early=fast && mode && !strcmp(mode,"1");
        if(fast && !joined && mode) {
            if(!strcmp(mode,"group32")) group_blocks=32;
            if(!strcmp(mode,"group64")) group_blocks=64;
        }
        if(group_blocks) fprintf(stderr,"[LRU] overlap grouping, GU blocks=%d\n",group_blocks);
        if((early || group_blocks) && cudaEventCreateWithFlags(&gu,cudaEventDisableTiming)!=cudaSuccess) return false;
        if(fast) {
            if(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking)!=cudaSuccess ||
               cudaEventCreateWithFlags(&start,cudaEventDisableTiming)!=cudaSuccess ||
               cudaEventCreateWithFlags(&done,cudaEventDisableTiming)!=cudaSuccess) return false;
        }
        LruState initial[40]{};
        for(int l=0;l<40;l++) {
            auto& s=initial[l];
            s.capacity=capacity[l];
            for(int i=0;i<256;i++) {
                if(i<s.capacity) s.order[i]=i;
                s.slot[i]=i<s.capacity?i:-1;
            }
        }
        return cudaMalloc(&states,sizeof(initial))==cudaSuccess &&
            cudaMemcpy(states,initial,sizeof(initial),cudaMemcpyHostToDevice)==cudaSuccess;
    }
    bool allocate(int l,int k,size_t bytes) {
        auto& x=t[l][k];
        if(x.host) return false;
        x.bytes=bytes;
        x.prefix=bytes/256*capacity[l];
        return cudaHostAlloc(&x.host,bytes,cudaHostAllocMapped)==cudaSuccess &&
            cudaHostGetDevicePointer(&weights[l].host[k],x.host,0)==cudaSuccess;
    }
    bool layout() {
        if(adaptive) {
            if(!resident(35)||!resident(39)) return false;
            pool_bytes=32768ull*5440;
            for(int l=36;l<40;l++) for(auto& x:t[l]) pool_bytes+=x.bytes/256*normal[l];
            if(cudaMalloc(&pool,pool_bytes)!=cudaSuccess || !arrange(initial_rows)) return false;
        }
        for(int k=0;k<3;k++) {
            size_t total=0, extra=0;
            for(auto& layer:t) {
                auto& x=layer[k];
                if(!adaptive || &layer-&t[0]<36) total+=x.prefix;
                if(extra<x.bytes-x.prefix) extra=x.bytes-x.prefix;
            }
            const size_t pad=adaptive?0:extra;
            spill[k]=extra;
            if(cudaMalloc(&arena[k],total+pad+(reused_slots?0:extra))!=cudaSuccess) return false;
            if(!reused_slots) scratch[k]=arena[k]+total+pad;
            auto* ptr=arena[k];
            for(int l=0;l<40;l++) {
                auto& x=t[l][k];
                if(adaptive && l>=36) {
                    weights[l].backup[k]=reinterpret_cast<uint4*>(scratch[k]);
                    if(k==2) weights[l].down=int(x.bytes/256/16);
                    continue;
                }
                x.base=ptr;
                weights[l].backup[k]=reinterpret_cast<uint4*>(scratch[k]);
                weights[l].dev[k]=reinterpret_cast<uint4*>(ptr);
                if(k==2) weights[l].down=int(x.bytes/256/16);
                ptr+=x.prefix;
            }
        }
        fprintf(stderr,"[LRU] contiguous arena v1\n");
        return true;
    }
    cudaError_t preserve(int l,bool save,cudaStream_t st) {
        if(resident(l)) return cudaSuccess;
        if(fast) {
            if(!save) restore_lru(states+l,weights[l],st);
            return cudaSuccess;
        }
        if(l==39) return cudaSuccess;
        for(int k=0;k<3;k++) {
            auto& x=t[l][k];
            auto* p=x.base+x.prefix;
            auto rc=cudaMemcpyAsync(save?scratch[k]:p,save?p:scratch[k],
                                    x.bytes-x.prefix,cudaMemcpyDeviceToDevice,st);
            if(rc!=cudaSuccess) return rc;
        }
        return cudaSuccess;
    }
    bool transfer(int l,bool upload,cudaStream_t st) {
        for(auto& x:t[l]) {
            if(!x.base) return false;
            void* dev=reinterpret_cast<void*>(x.base);
            if(cudaMemcpyAsync(upload?dev:x.host,upload?x.host:dev,x.bytes,
                upload?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,st)!=cudaSuccess) return false;
        }
        return true;
    }
};
}
