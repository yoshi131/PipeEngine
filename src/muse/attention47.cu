// SPDX-License-Identifier: Apache-2.0
// PipeEngine GQA prefill. One warp owns 16 query heads for one row.
// K is dimension-major, V is token-major. Neither cache is repacked.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "attention47.h"

namespace pipe47 {
using U = unsigned;
__device__ __forceinline__ U bits(__half2 p) {
    return __half_as_ushort(p.x) | (U(__half_as_ushort(p.y))<<16);
}
__device__ __forceinline__ U pair(float x, float y) {
    return bits(__floats2half2_rn(x,y));
}
__device__ __forceinline__ U pack(__half x, __half y) {
    return bits(__halves2half2(x,y));
}
__device__ __forceinline__ void product(float* d, const U* a, U b0, U b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template<bool Peak> __device__ __forceinline__ float quad(float x) {
    #pragma unroll
    for (int k=1; k<=2; k*=2) {
        float z=__shfl_xor_sync(0xffffffff,x,k);
        x=Peak?fmaxf(x,z):x+z;
    }
    return x;
}

__device__ __forceinline__ void transfer(__half* dst,const __half* src,int bytes) {
    unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(sm), "l"(src), "r"(bytes) : "memory");
}

// One CTA reuses each K/V panel across adjacent queries. The first valid
// position can advance by one per row when the local window slides.
// Keep the panel origin separate from each warp's logical softmax tiles.
template<int Rows>
__global__ void prefill(const float* __restrict__ q, const __half* __restrict__ kv,
                        float* __restrict__ y, const float* gate, int base, int cap, int count) {
    constexpr int Tile=16;
    constexpr int Span=Rows==1?1:32;
    __shared__ __align__(16) __half sk[Rows==1?1:128][Span+8];
    __shared__ __align__(16) __half sv[Span][136];
    int i0=blockIdx.x*Rows, raw=i0+threadIdx.x/32;
    int row=min(raw,count-1), group=blockIdx.y, h=(threadIdx.x%32)/4, j=2*(threadIdx.x%4);
    int last=base+min(i0+Rows,count);
    int first=cap==4096?max(0,base+i0+1-2048):0;
    int limit=cap==4096?min(last,2048):last;
    int end=base+row+1, begin=cap==4096?max(0,end-2048):0;
    int off=row*4096+group*2048+h*128+j;
    auto keys=kv+group*128*cap;
    auto values=kv+cap*256+group*128;
    U query[8][4];
    float acc[16][4]={};
    float peak[2]={-INFINITY,-INFINITY}, sum[2]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        #pragma unroll
        for(int r=0;r<4;r++){
            int i=off+k*16+(r&1)*1024+(r/2)*8;
            query[k][r]=pair(q[i],q[i+1]);
        }
    }
    for(int step=0;step<limit;step+=Tile){
        int t=begin+step;
        int start=(first+step)&~7;
        int shift=t-start;
        if constexpr(Rows>1){
            if(step)__syncthreads();
            // At most 7 leading alignment lanes, 7 shifted queries and
            // 16 keys. Never index beyond the 32-column shared panel.
            #pragma unroll
            for(int i=threadIdx.x;i<512;i+=Rows*32){
                int d=i/4,a=8*(i%4);
                int token=start+a;
                transfer(&sk[d][a],keys+d*cap+(token&(cap-1)),
                         2*min(8,max(0,last-token)));
                int b=i/16,f=(i%16)*8;
                transfer(&sv[b][f],values+((start+b)&(cap-1))*256+f,
                         start+b<last?16:0);
            }
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        float p[Tile/8][4]={};
        #pragma unroll
        for(int n=0;n<Tile/8;n++){
            int token=min(t+8*n+h,end-1)&(cap-1);
            #pragma unroll
            for(int k=0;k<8;k++){
                if constexpr(Rows==1){
                    auto b=keys+(k*16+j)*cap+token;
                    product(p[n],query[k],pack(b[0],b[cap]),pack(b[8*cap],b[9*cap]));
                }else{
                    int col=shift+8*n+h, d=k*16+j;
                    product(p[n],query[k],pack(sk[d][col],sk[d+1][col]),
                            pack(sk[d+8][col],sk[d+9][col]));
                }
            }
        }
        #pragma unroll
        for(int r=0;r<2;r++){
            float hi=peak[r];
            #pragma unroll
            for(int n=0;n<Tile/8;n++){
                #pragma unroll
                for(int i=0;i<2;i++){
                    float& x=p[n][r*2+i];
                    x=t+8*n+j+i<end?x*0.08838834764831845f:-INFINITY;
                    hi=fmaxf(hi,x);
                }
            }
            hi=quad<true>(hi);
            float keep=expf(peak[r]-hi);
            peak[r]=hi;
            float mass=0;
            #pragma unroll
            for(int n=0;n<Tile/8;n++){
                #pragma unroll
                for(int i=0;i<2;i++){
                    float& x=p[n][r*2+i];
                    x=expf(x-hi);
                    mass+=x;
                }
            }
            sum[r]=sum[r]*keep+quad<false>(mass);
            #pragma unroll
            for(int n=0;n<16;n++){
                acc[n][2*r]*=keep;
                acc[n][2*r+1]*=keep;
            }
        }
        #pragma unroll
        for(int k=0;k<Tile/16;k++){
            U prob[4];
            int token[4];
            #pragma unroll
            for(int a=0;a<4;a++){
                auto v=p[2*k+a/2]+2*(a&1);
                prob[a]=pair(v[0],v[1]);
                token[a]=(min(t+16*k+j+(a/2)*8+(a&1),end-1)&(cap-1))*256;
            }
            #pragma unroll
            for(int n=0;n<16;n++){
                if constexpr(Rows==1){
                    auto v=values+8*n+h;
                    product(acc[n],prob,pack(v[token[0]],v[token[1]]),pack(v[token[2]],v[token[3]]));
                }else{
                    int v=shift+j,d=8*n+h;
                    product(acc[n],prob,pack(sv[v][d],sv[v+1][d]),
                            pack(sv[v+8][d],sv[v+9][d]));
                }
            }
        }
    }
    if(raw>=count)return;
    #pragma unroll
    for(int n=0;n<16;n++){
        #pragma unroll
        for(int r=0;r<4;r++){
            int i=off+8*n+(r/2)*1024+(r&1);
            float x=acc[n][r]/sum[r/2];
            y[i]=gate?x/(1.f+expf(-gate[i])):x;
        }
    }
}
}

bool attention47(const float* q, const __half* kv, float* y, const float* gate,
                 int pos,int count,int cap,cudaStream_t stream,int rows){
    if(!q||!kv||!y||pos<0||count<1||count>2048||pos>65536-count||
       (cap!=4096&&cap!=65536))return false;
    if(rows==1)pipe47::prefill<1><<<dim3(count,2),32,0,stream>>>(q,kv,y,gate,pos,cap,count);
    else if(rows==4)pipe47::prefill<4><<<dim3((count+3)/4,2),128,0,stream>>>(q,kv,y,gate,pos,cap,count);
    else if(rows==8)pipe47::prefill<8><<<dim3((count+7)/8,2),256,0,stream>>>(q,kv,y,gate,pos,cap,count);
    else return false;
    return cudaGetLastError()==cudaSuccess;
}
