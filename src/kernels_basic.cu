#include "moe_lru_plan.cuh"
#include "pipe2_kernels.cuh"
#include <cmath>

namespace pipe2 {

// 5060 Ti: pinned host buffers remain immutable until step() synchronizes.
// 16 CTAs read the two 2048-element rows once; an extra CTA handles metadata.
__global__ void step_input_kernel(float* res, float* ple, int32_t* pos, SampleParams* config, int32_t* recent,
                      const float* emb_src, const float* ple_src, const int32_t* pos_src,
                      const SampleParams* config_src, const int32_t* recent_src) {
    const int lane = threadIdx.x;
    if (blockIdx.x == 16) {
        if (lane == 0) { *pos = *pos_src; *config = *config_src; }
        if (lane < 64) recent[lane] = recent_src[lane];
        return;
    }
    const int i = blockIdx.x * 256 + lane;
    if (i < 2048) {
        const float value = emb_src[i];
        #pragma unroll
        for (int c = 0; c < 4; ++c) res[c * 2048 + i] = value;
    } else {
        ple[i - 2048] = ple_src[i - 2048];
    }
}
void launch_step_input(float* res, float* ple, int32_t* pos, SampleParams* config, int32_t* recent,
                      const float* emb_src, const float* ple_src, const int32_t* pos_src,
                      const SampleParams* config_src, const int32_t* recent_src, cudaStream_t stream) {
    step_input_kernel<<<17, 256, 0, stream>>>(res, ple, pos, config, recent,
        emb_src, ple_src, pos_src, config_src, recent_src);
}



// --- 1. Nefon 式 WHT-128 ワープバタフライ (共有メモリ 0B・__syncthreads() 0回！) ---
// 1 Warp (32 threads) × 4 要素/thread = 128 要素をレジスタ内バタフライ + 5段 __shfl_xor_sync で完結！
__device__ __forceinline__ void wht128_warp_inplace(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stage 0 (stride 1, レジスタ内)
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    // Stage 1 (stride 2, レジスタ内)
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    // Stage 2..6 (stride 4, 8, 16, 32, 64 -> lane XOR 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float s = (lane & mask) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xffffffff, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffff, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffff, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffff, v3, mask);
        v0 = o0 + s * v0;
        v1 = o1 + s * v1;
        v2 = o2 + s * v2;
        v3 = o3 + s * v3;
    }
    constexpr float inv_sqrt_128 = 0.08838834764831845f; // 1 / sqrt(128)
    v0 *= inv_sqrt_128;
    v1 *= inv_sqrt_128;
    v2 *= inv_sqrt_128;
    v3 *= inv_sqrt_128;
}

// 1 Block = 8 Warps = 8 チャンク (1024 要素) を SMEM ゼロ・同期ゼロで一括変換！
__global__ void fwht_128_warp_kernel(const float* __restrict__ x, float* __restrict__ y, int total_chunks) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= total_chunks) return;
    int lane = threadIdx.x & 31;
    size_t idx4 = ((size_t)warp_global << 5) + lane; // (warp_global * 128 + lane * 4) / 4
    float4 xv = reinterpret_cast<const float4*>(x)[idx4];
    wht128_warp_inplace(xv.x, xv.y, xv.z, xv.w, lane);
    reinterpret_cast<float4*>(y)[idx4] = xv;
}

void launch_fwht_256(const float* x, float* y, int M, int K, cudaStream_t stream) {
    int chunks = M * (K >> 7); // K / 128
    int blocks = (chunks + 7) >> 3; // 8 warps/block
    fwht_128_warp_kernel<<<blocks, 256, 0, stream>>>(x, y, chunks);
}

// FP16 出力版 WHT-128 ワープバタフライ (uint2 = 4 halfs 一括ストア!)
__global__ void fwht_128_warp_h16_kernel(const float* __restrict__ x, __half* __restrict__ y, int total_chunks) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= total_chunks) return;
    int lane = threadIdx.x & 31;
    size_t idx4 = ((size_t)warp_global << 5) + lane;
    float4 xv = reinterpret_cast<const float4*>(x)[idx4];
    wht128_warp_inplace(xv.x, xv.y, xv.z, xv.w, lane);
    __half2 h01 = __floats2half2_rn(xv.x, xv.y);
    __half2 h23 = __floats2half2_rn(xv.z, xv.w);
    uint2 out2;
    out2.x = *reinterpret_cast<uint32_t*>(&h01);
    out2.y = *reinterpret_cast<uint32_t*>(&h23);
    reinterpret_cast<uint2*>(y)[idx4] = out2;
}

void launch_fwht_128_h16(const float* x, __half* y, int M, int K, cudaStream_t stream) {
    int chunks = M * (K >> 7);
    int blocks = (chunks + 7) >> 3;
    fwht_128_warp_h16_kernel<<<blocks, 256, 0, stream>>>(x, y, chunks);
}

// 融合 WHT-128 ワープバタフライ (FP32 / FP16 出力): mode 0=SiLU(x), 1=SiLU(x)*b, 2=x*sigmoid(b)
template<int MODE, bool OUT_H16>
__global__ void fused_act_fwht_128_warp_kernel(const float* __restrict__ a, const float* __restrict__ b, void* __restrict__ y, int total_chunks) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= total_chunks) return;
    int lane = threadIdx.x & 31;
    size_t idx4 = ((size_t)warp_global << 5) + lane;
    float4 av = reinterpret_cast<const float4*>(a)[idx4];
    float4 bv = (MODE != 0) ? reinterpret_cast<const float4*>(b)[idx4] : make_float4(0, 0, 0, 0);

    auto apply = [](float va, float vb) -> float {
        if constexpr (MODE == 0)      return va / (1.0f + expf(-va));
        else if constexpr (MODE == 1) return (va / (1.0f + expf(-va))) * vb;
        else                          return va / (1.0f + expf(-vb));
    };
    float v0 = apply(av.x, bv.x);
    float v1 = apply(av.y, bv.y);
    float v2 = apply(av.z, bv.z);
    float v3 = apply(av.w, bv.w);
    wht128_warp_inplace(v0, v1, v2, v3, lane);
    if constexpr (OUT_H16) {
        __half2 h01 = __floats2half2_rn(v0, v1);
        __half2 h23 = __floats2half2_rn(v2, v3);
        uint2 out2;
        out2.x = *reinterpret_cast<uint32_t*>(&h01);
        out2.y = *reinterpret_cast<uint32_t*>(&h23);
        reinterpret_cast<uint2*>(y)[idx4] = out2;
    } else {
        reinterpret_cast<float4*>(y)[idx4] = make_float4(v0, v1, v2, v3);
    }
}

void launch_silu_fwht_256(const float* x, float* y, int n, cudaStream_t stream) {
    int chunks = n >> 7;
    fused_act_fwht_128_warp_kernel<0, false><<<(chunks + 7) >> 3, 256, 0, stream>>>(x, nullptr, y, chunks);
}
void launch_silu_mul_fwht_256(const float* gate, const float* up, float* y, int n, cudaStream_t stream) {
    int chunks = n >> 7;
    fused_act_fwht_128_warp_kernel<1, false><<<(chunks + 7) >> 3, 256, 0, stream>>>(gate, up, y, chunks);
}
__global__ void silu_mul_fwht_128_h16_in_kernel(const __half* __restrict__ gate, const __half* __restrict__ up, __half* __restrict__ y, int n_chunks) {
    int chunk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (chunk >= n_chunks) return;
    int lane = threadIdx.x & 31;
    int idx4 = (chunk << 5) + lane;
    uint2 gu = reinterpret_cast<const uint2*>(gate)[idx4];
    uint2 uu = reinterpret_cast<const uint2*>(up)[idx4];
    float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
    float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
    float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&uu.x));
    float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&uu.y));
    float v0 = (g01.x / (1.0f + expf(-g01.x))) * u01.x;
    float v1 = (g01.y / (1.0f + expf(-g01.y))) * u01.y;
    float v2 = (g23.x / (1.0f + expf(-g23.x))) * u23.x;
    float v3 = (g23.y / (1.0f + expf(-g23.y))) * u23.y;
    wht128_warp_inplace(v0, v1, v2, v3, lane);
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 out2;
    out2.x = *reinterpret_cast<uint32_t*>(&h01);
    out2.y = *reinterpret_cast<uint32_t*>(&h23);
    reinterpret_cast<uint2*>(y)[idx4] = out2;
}

void launch_silu_mul_fwht_128_h16(const float* gate, const float* up, __half* y, int n, cudaStream_t stream) {
    int chunks = n >> 7;
    fused_act_fwht_128_warp_kernel<1, true><<<(chunks + 7) >> 3, 256, 0, stream>>>(gate, up, y, chunks);
}
void launch_silu_mul_fwht_128_h16_in(const __half* gate, const __half* up, __half* y, int n, cudaStream_t stream) {
    int chunks = n >> 7;
    silu_mul_fwht_128_h16_in_kernel<<<(chunks + 7) >> 3, 256, 0, stream>>>(gate, up, y, chunks);
}
void launch_mul_sigmoid_fwht_256(const float* x, const float* gate, float* y, int n, cudaStream_t stream) {
    int chunks = n >> 7;
    fused_act_fwht_128_warp_kernel<2, false><<<(chunks + 7) >> 3, 256, 0, stream>>>(x, gate, y, chunks);
}
void launch_mul_sigmoid_fwht_128_h16(const float* x, const float* gate, __half* y, int n, cudaStream_t stream) {
    int chunks = n >> 7;
    fused_act_fwht_128_warp_kernel<2, true><<<(chunks + 7) >> 3, 256, 0, stream>>>(x, gate, y, chunks);
}

// --- 2. Grouped RMSNorm (1 Block = 1 hc stream, 256 threads) ---
__global__ void grouped_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ out, int n_embd, float eps) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const float* xc = x + c * n_embd;
    const float* wc = w + c * n_embd;
    float* oc = out + c * n_embd;

    float sum_sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = xc[i];
        sum_sq += v * v;
    }
    // Warp reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += warp_sums[i];
        inv_rms = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();

    float s = inv_rms;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        oc[i] = xc[i] * s * wc[i];
    }
}

void launch_grouped_rms_norm(const float* x, const float* w, float* out, int hc, int n_embd, float eps, cudaStream_t stream) {
    grouped_rms_norm_kernel<<<hc, 256, 0, stream>>>(x, w, out, n_embd, eps);
}

// --- 3. HC Pre-Mix & Post-Combine ---
__global__ void hc_pre_mix_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                  float* __restrict__ mixed, int hc, int n_embd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int idx = c * n_embd + i;
        float g = 1.0f / (1.0f + expf(-gate[idx]));
        acc += xn[idx] * g;
    }
    mixed[i] = acc / (float)hc;
}

void launch_hc_pre_mix(const float* xn, const float* gate, float* mixed, int hc, int n_embd, cudaStream_t stream) {
    hc_pre_mix_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(xn, gate, mixed, hc, n_embd);
}

__global__ void hc_post_combine_kernel(float* __restrict__ res, const float* __restrict__ block_out,
                                       const float* __restrict__ inject, int hc, int n_embd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float b = block_out[i];
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f / (1.0f + expf(-inject[c]));
        res[c * n_embd + i] += b * w;
    }
}

void launch_hc_post_combine(float* res, const float* block_out, const float* inject, int hc, int n_embd, cudaStream_t stream) {
    hc_post_combine_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(res, block_out, inject, hc, n_embd);
}

// --- 4. SiLU & Shared Expert Add & Mul-Sigmoid ---
__global__ void silu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    y[i] = v / (1.0f + expf(-v));
}

void launch_silu(const float* x, float* y, int n, cudaStream_t stream) {
    silu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, y, n);
}

__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

void launch_silu_mul(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    silu_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
}

// 1-Block GPU Argmax (256 threads で 248,320 要素を高速スキャン)
__global__ void argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int n) {
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = si[0];
}

void launch_argmax(const float* logits, int32_t* out_idx, int n, cudaStream_t stream) {
    argmax_kernel<<<1, 256, 0, stream>>>(logits, out_idx, n);
}

__global__ void shexp_gate_add_kernel(float* __restrict__ out, const float* __restrict__ shexp,
                                      const float* __restrict__ gate_scalar, int n_embd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float g = 1.0f / (1.0f + expf(-gate_scalar[0]));
    out[i] += shexp[i] * g;
}

void launch_shexp_gate_add(float* out, const float* shexp, const float* gate_scalar, int n_embd, cudaStream_t stream) {
    shexp_gate_add_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(out, shexp, gate_scalar, n_embd);
}

__global__ void mul_sigmoid_kernel(float* __restrict__ out, const float* __restrict__ gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

void launch_mul_sigmoid(float* out, const float* gate, int n, cudaStream_t stream) {
    mul_sigmoid_kernel<<<(n + 255) / 256, 256, 0, stream>>>(out, gate, n);
}

// --- 5. Router Softmax + Top-8 (1 Block, 256 threads = 256 experts) ---
template<bool Packed=false>
__device__ __forceinline__ void route_one(const float* __restrict__ logits, int32_t* __restrict__ top_ids,
                                    float* __restrict__ top_w, int n_expert) {
    __shared__ float probs[256];
    int tid = threadIdx.x;
    float val = (tid < n_expert) ? logits[tid] : -1e30f;

    // Max reduce
    float mx = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    __shared__ float wmax[8];
    if ((tid & 31) == 0) wmax[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = wmax[0];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, wmax[i]);
        wmax[0] = m;
    }
    __syncthreads();
    float ex = (tid < n_expert) ? expf(val - wmax[0]) : 0.0f;

    // Sum reduce
    float sm = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid >> 5] = sm;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += wsum[i];
        wsum[0] = 1.0f / s;
    }
    __syncthreads();
    // Top-8 をブロック全体で並列抽出 (旧版はスレッド 0 が 256 要素を 8 回走査していた)。
    // 同値は小さい番号を優先し、旧版と同じ選び方・同じ和の順序にする。
    float pv = (tid < n_expert) ? ex * wsum[0] : -1.0f;
    if constexpr(Packed) {
        // Exactly 256 probabilities. Preserve zero-valued candidates and
        // ascending expert IDs on ties. Keep step's reciprocal-multiply order.
        probs[tid]=pv;
        __syncthreads();
        if(tid<32) {
            unsigned v[8];
            #pragma unroll
            for(int j=0;j<8;j++) v[j]=__float_as_uint(probs[tid+32*j])+1u;
            float sum=0.f, chosen_p=0.f;
            int chosen_id=0;
            #pragma unroll
            for(int k=0;k<8;k++) {
                unsigned best=0;
                #pragma unroll
                for(int j=0;j<8;j++) best=max(best,v[j]);
                best=__reduce_max_sync(0xffffffffu,best);
                int local=256;
                #pragma unroll
                for(int j=7;j>=0;j--) if(v[j]==best) local=tid+32*j;
                int pick=__reduce_min_sync(0xffffffffu,local);
                float p=__uint_as_float(best-1u);
                sum+=p;
                if(tid==k) { chosen_p=p; chosen_id=pick; }
                #pragma unroll
                for(int j=0;j<8;j++) if(tid+32*j==pick) v[j]=0;
            }
            if(tid<8) {
                top_ids[tid]=chosen_id;
                top_w[tid]=chosen_p*(1.0f/fmaxf(sum,1e-8f));
            }
        }
        return;
    }
    __shared__ float s_bv[8];
    __shared__ int   s_bi[8];
    __shared__ float s_sel_v[8];
    __shared__ int   s_sel_i[8];
    for (int k = 0; k < 8; ++k) {
        float bv = pv; int bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int   oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { s_bv[tid >> 5] = bv; s_bi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = s_bv[0]; int i = s_bi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_bv[w] > v || (s_bv[w] == v && s_bi[w] < i)) { v = s_bv[w]; i = s_bi[w]; }
            }
            s_sel_v[k] = v; s_sel_i[k] = i;
        }
        __syncthreads();
        if (tid == s_sel_i[k]) pv = -2.0f;
    }
    if (tid == 0) {
        float sum8 = 0.0f;
        for (int k = 0; k < 8; ++k) sum8 += s_sel_v[k];
        float inv = 1.0f / fmaxf(sum8, 1e-8f);
        for (int k = 0; k < 8; ++k) { top_ids[k] = s_sel_i[k]; top_w[k] = s_sel_v[k] * inv; }
    }
}
__global__ void router_topk8_kernel(const float* __restrict__ logits, int32_t* __restrict__ top_ids,
                                    float* __restrict__ top_w, int n_expert) {
    route_one(logits,top_ids,top_w,n_expert);
}
__global__ void step_cache_kernel(const float* logits,int* ids,float* w,LruState* s) {
    route_one(logits,ids,w,256);
    __syncthreads();
    plan_ids(s,ids,8);
}
template<bool InlineFill,bool Lite=false>
__global__ void packed_step_kernel(const float* logits,int* ids,float* w,LruState* state,LruWeights weights) {
    route_one<true>(logits,ids,w,256);
    if(!state) return;
    __syncthreads();
    if constexpr(Lite) plan_small(state,ids,8,ids);
    else plan_ids(state,ids,8);
    if constexpr(InlineFill) {
        // The planner publishes count and all miss records before its last
        // CTA barrier. One step has <=8 misses and never borrows overflow.
        for(int m=0;m<state->count;m++) {
            int src=state->src[m],dst=state->dst[m];
            #pragma unroll
            for(int k=0;k<3;k++) {
                const int n=k==2?weights.down:409600/16;
                auto* from=weights.host[k]+src*n;
                auto* to=weights.dev[k]+dst*n;
                // Q3 and Q4 have 100 and 136 stripes of 256 uint4 each.
                for(int j=threadIdx.x;j<n;j+=1024) {
                    uint4 v0=from[j],v1=from[j+256],v2=from[j+512],v3=from[j+768];
                    to[j]=v0;to[j+256]=v1;to[j+512]=v2;to[j+768]=v3;
                }
            }
        }
    }
}
void packed_step_router(const float* logits,int* ids,float* w,LruState* s,LruWeights weights,bool fill,cudaStream_t st,bool lite) {
    if(lite && s && !fill) packed_step_kernel<false,true><<<1,256,0,st>>>(logits,ids,w,s,weights);
    else if(fill && s) packed_step_kernel<true><<<1,256,0,st>>>(logits,ids,w,s,weights);
    else packed_step_kernel<false><<<1,256,0,st>>>(logits,ids,w,s,weights);
}
void fused_step_router(const float* logits,int* ids,float* w,LruState* s,cudaStream_t st) {
    step_cache_kernel<<<1,256,0,st>>>(logits,ids,w,s);
}

void launch_router_topk8(const float* logits, int32_t* top_ids, float* top_w, int n_expert, cudaStream_t stream) {
    router_topk8_kernel<<<1, 256, 0, stream>>>(logits, top_ids, top_w, n_expert);
}

// --- 6. Q/K RMSNorm + Gate 分離 + NeoX/IMRoPE (1D テキスト位置では標準 half-split RoPE と一致) ---
__global__ void qk_norm_rope_kernel(
    float* __restrict__ q_full, float* __restrict__ k, float* __restrict__ gate_out,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    const int32_t* __restrict__ d_pos, float rope_base, float eps) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (head_dim=256)
    int pos = d_pos[0];
    bool is_q = (h < n_head);
    int kh = h - n_head;

    float val = 0.0f;
    if (is_q) {
        // q_full は [n_head, 2, head_dim] の交互配置 ([q | gate])
        val = q_full[h * (2 * head_dim) + tid];
        gate_out[h * head_dim + tid] = q_full[h * (2 * head_dim) + head_dim + tid];
    } else if (kh < n_head_kv) {
        val = k[kh * head_dim + tid];
    } else {
        return;
    }

    // RMSNorm over head_dim=256
    float sq = val * val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += wsum[i];
        inv_rms = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    const float* nw = is_q ? q_norm_w : k_norm_w;
    __shared__ float svec[256];
    svec[tid] = val * inv_rms * nw[tid];
    __syncthreads();

    // RoPE (最初の rope_dim=64 次元, half-split: pair (i, i + rope_dim/2))
    int half = rope_dim >> 1;
    float out_v = svec[tid];
    if (tid < rope_dim) {
        int pair_i = (tid < half) ? tid : (tid - half);
        float theta = (float)pos / powf(rope_base, (float)(2 * pair_i) / (float)rope_dim);
        float c = cosf(theta);
        float s = sinf(theta);
        float x0 = svec[pair_i];
        float x1 = svec[pair_i + half];
        out_v = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        // q_full の先頭 [n_head, head_dim] に詰めて書き戻す（後続の GQA が連続読込できるよう）
        // ※安全のため q_full の別領域ではなく gate_out と被らないよう、呼び出し側で q_out を使う設計にしてもよいが、
        //   ここでは h*2*head_dim の前半に書き戻す（stride=512）
        q_full[h * (2 * head_dim) + tid] = out_v;
    } else {
        k[kh * head_dim + tid] = out_v;
    }
}

void launch_qk_norm_rope(
    float* q_full, float* k, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_base, float eps, cudaStream_t stream) {
    qk_norm_rope_kernel<<<n_head + n_head_kv, 256, 0, stream>>>(
        q_full, k, gate_out, q_norm_w, k_norm_w,
        n_head, n_head_kv, head_dim, rope_dim, d_pos, rope_base, eps);
}

// PLE の要素計算 (1 トークン版と一括版で同じ命令になるよう丸め指定で固定)
static __device__ __forceinline__ float ple_xcur(float v, float gv, float inv_g, float ncw) {
    return __fmul_rn(__fmul_rn(__fmul_rn(v, gv), inv_g), ncw);
}
static __device__ __forceinline__ float ple_conv_res(float res, float g, const __nv_bfloat16* cw, float h9, float h6, float h3, float xc) {
    float y = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(__bfloat162float(cw[0]), h9), __fmul_rn(__bfloat162float(cw[1]), h6)),
                                  __fmul_rn(__bfloat162float(cw[2]), h3)), __fmul_rn(__bfloat162float(cw[3]), xc));
    float conv_out = __fdiv_rn(y, __fadd_rn(1.0f, expf(-y)));
    return __fadd_rn(res, __fadd_rn(g, conv_out));
}

// --- 7. PLE 融合カーネル (Layer 1 のみ、4 blocks = 4 hc streams, 256 threads) ---
__global__ void ple_fused_step_kernel(
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_q_w,
    const float* __restrict__ norm_conv_w,
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
    float* __restrict__ ple_conv_state,       // [8192, 9] (hist=9, oldest..newest)
    float* __restrict__ res_hc,               // [4, 2048]
    float eps) {
    constexpr int D = 2048;
    int c = blockIdx.x; // 0..3
    int tid = threadIdx.x; // 0..255
    const float* kc = key + c * D;
    const float* rc = res_hc + c * D;
    const float* nkw = norm_key_w + c * D;
    const float* nqw = norm_q_w + c * D;
    const float* ncw = norm_conv_w + c * D;

    // 1. key と query の RMSNorm 用二乗和
    float sq_k = 0.0f, sq_q = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float kv = kc[i];
        float qv = rc[i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_k += __shfl_down_sync(0xffffffff, sq_k, off);
        sq_q += __shfl_down_sync(0xffffffff, sq_q, off);
    }
    __shared__ float sk[8], sq[8], inv_k, inv_q;
    if ((tid & 31) == 0) { sk[tid >> 5] = sq_k; sq[tid >> 5] = sq_q; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { tk += sk[i]; tq += sq[i]; }
        inv_k = rsqrtf(tk / (float)D + eps);
        inv_q = rsqrtf(tq / (float)D + eps);
    }
    __syncthreads();

    // 2. dot(norm(key), norm(query))
    float dot = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float kn = kc[i] * inv_k * nkw[i];
        float qn = rc[i] * inv_q * nqw[i];
        dot += kn * qn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    if ((tid & 31) == 0) sk[tid >> 5] = dot;
    __syncthreads();
    __shared__ float gate_val;
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sk[i];
        s *= rsqrtf((float)D);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float signed_mag = (s >= 0.0f) ? mag : -mag;
        gate_val = 1.0f / (1.0f + expf(-signed_mag));
    }
    __syncthreads();

    // 3. gated = value * gate_val, grouped RMSNorm(gated, norm_conv_w)
    float sq_g = 0.0f;
    float gv = gate_val;
    for (int i = tid; i < D; i += 256) {
        float g = value[i] * gv;
        sq_g += g * g;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_g += __shfl_down_sync(0xffffffff, sq_g, off);
    if ((tid & 31) == 0) sk[tid >> 5] = sq_g;
    __syncthreads();
    __shared__ float inv_g;
    if (tid == 0) {
        float tg = 0.0f;
        for (int i = 0; i < 8; ++i) tg += sk[i];
        inv_g = rsqrtf(tg / (float)D + eps);
    }
    __syncthreads();

    // 4. Dilated depthwise causal conv (kern=4, dil=3, hist=9) + SiLU + Residual add
    // taps at t-9 (state[0]), t-6 (state[3]), t-3 (state[6]), t (cur_norm)
    for (int i = tid; i < D; i += 256) {
        int ch = c * D + i;
        float g = __fmul_rn(value[i], gv);
        float x_cur = ple_xcur(value[i], gv, inv_g, ncw[i]);
        float* st = ple_conv_state + ch * 9;
        const __nv_bfloat16* cw = conv_w + ch * 4;
        res_hc[ch] = ple_conv_res(res_hc[ch], g, cw, st[0], st[3], st[6], x_cur);
        // Shift state left by 1
        #pragma unroll
        for (int s = 0; s < 8; ++s) st[s] = st[s + 1];
        st[8] = x_cur;
    }
}

void launch_ple_fused_step(
    const float* key, const float* value,
    const float* norm_key_w, const float* norm_q_w, const float* norm_conv_w,
    const __nv_bfloat16* conv_w, float* ple_conv_state, float* res_hc,
    float eps, cudaStream_t stream) {
    ple_fused_step_kernel<<<4, 256, 0, stream>>>(
        key, value, norm_key_w, norm_q_w, norm_conv_w, conv_w, ple_conv_state, res_hc, eps);
}


// --- 7b. PLE 一括版 (prefill 用)。A: 各トークンの gate と x_cur を並行計算 (key を x_cur で上書き)。
//          B: conv は過去の x_cur だけに依存するので (m, ch) ごとに並行。C: conv 状態を更新。1 トークン版と同じ計算順でビット一致。
__global__ void ple_batched_a_kernel(float* __restrict__ key, const float* __restrict__ value,
    const float* __restrict__ norm_key_w, const float* __restrict__ norm_q_w, const float* __restrict__ norm_conv_w,
    const float* __restrict__ res_hc, float* __restrict__ gv_out, float eps) {
    constexpr int D = 2048;
    int c = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    float* kc = key + (size_t)m * 8192 + c * D;
    const float* rc = res_hc + (size_t)m * 8192 + c * D;
    const float* vv = value + (size_t)m * D;
    const float* nkw = norm_key_w + c * D;
    const float* nqw = norm_q_w + c * D;
    const float* ncw = norm_conv_w + c * D;
    float sq_k = 0.0f, sq_q = 0.0f;
    for (int i = tid; i < D; i += 256) { float kv = kc[i]; float qv = rc[i]; sq_k += kv * kv; sq_q += qv * qv; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq_k += __shfl_down_sync(0xffffffff, sq_k, off); sq_q += __shfl_down_sync(0xffffffff, sq_q, off); }
    __shared__ float sk[8], sq[8], inv_k, inv_q, gate_val, inv_g;
    if ((tid & 31) == 0) { sk[tid >> 5] = sq_k; sq[tid >> 5] = sq_q; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { tk += sk[i]; tq += sq[i]; }
        inv_k = rsqrtf(tk / (float)D + eps); inv_q = rsqrtf(tq / (float)D + eps);
    }
    __syncthreads();
    float dot = 0.0f;
    for (int i = tid; i < D; i += 256) { float kn = kc[i] * inv_k * nkw[i]; float qn = rc[i] * inv_q * nqw[i]; dot += kn * qn; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    __syncthreads();
    if ((tid & 31) == 0) sk[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float s2 = 0.0f;
        for (int i = 0; i < 8; ++i) s2 += sk[i];
        s2 *= rsqrtf((float)D);
        float mag = sqrtf(fmaxf(fabsf(s2), 1e-6f));
        float signed_mag = (s2 >= 0.0f) ? mag : -mag;
        gate_val = 1.0f / (1.0f + expf(-signed_mag));
    }
    __syncthreads();
    float gv = gate_val, sq_g = 0.0f;
    for (int i = tid; i < D; i += 256) { float g = vv[i] * gv; sq_g += g * g; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_g += __shfl_down_sync(0xffffffff, sq_g, off);
    __syncthreads();
    if ((tid & 31) == 0) sk[tid >> 5] = sq_g;
    __syncthreads();
    if (tid == 0) { float tg = 0.0f; for (int i = 0; i < 8; ++i) tg += sk[i]; inv_g = rsqrtf(tg / (float)D + eps); gv_out[m * 4 + c] = gv; }
    __syncthreads();
    for (int i = tid; i < D; i += 256) kc[i] = ple_xcur(vv[i], gv, inv_g, ncw[i]);
}

__global__ void ple_batched_b_kernel(const float* __restrict__ xc, const float* __restrict__ value, const float* __restrict__ gvs,
    const __nv_bfloat16* __restrict__ conv_w, const float* __restrict__ st0, float* __restrict__ res_hc, int M) {
    int ch = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
    if (ch >= 8192) return;
    int c = ch >> 11, i = ch & 2047;
    const float* st = st0 + ch * 9;
    auto hist = [&](int tau) -> float { return tau >= 0 ? xc[(size_t)tau * 8192 + ch] : st[tau + 9]; };
    const __nv_bfloat16* cw = conv_w + ch * 4;
    float g = __fmul_rn(value[(size_t)m * 2048 + i], gvs[m * 4 + c]);
    float* r = res_hc + (size_t)m * 8192 + ch;
    *r = ple_conv_res(*r, g, cw, hist(m - 9), hist(m - 6), hist(m - 3), xc[(size_t)m * 8192 + ch]);
}

__global__ void ple_batched_c_kernel(const float* __restrict__ xc, float* __restrict__ st0, int M) {
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float* st = st0 + ch * 9;
    float nw[9];
    #pragma unroll
    for (int s = 0; s < 9; ++s) { int tau = M - 9 + s; nw[s] = tau >= 0 ? xc[(size_t)tau * 8192 + ch] : st[tau + 9]; }
    #pragma unroll
    for (int s = 0; s < 9; ++s) st[s] = nw[s];
}

bool launch_ple_batched(float* key, const float* value,
    const float* norm_key_w, const float* norm_q_w, const float* norm_conv_w,
    const __nv_bfloat16* conv_w, float* ple_conv_state, float* res_hc, int M, float eps, cudaStream_t stream) {
    static float* gvs = nullptr; static int cap = 0;
    if (M > cap) {
        if (gvs) cudaFree(gvs);
        cap = M < 16384 ? 16384 : M;
        if (cudaMalloc(&gvs, (size_t)cap * 4 * sizeof(float)) != cudaSuccess) { gvs = nullptr; cap = 0; return false; }
    }
    ple_batched_a_kernel<<<dim3(4, M), 256, 0, stream>>>(key, value, norm_key_w, norm_q_w, norm_conv_w, res_hc, gvs, eps);
    ple_batched_b_kernel<<<dim3(32, M), 256, 0, stream>>>(key, value, gvs, conv_w, ple_conv_state, res_hc, M);
    ple_batched_c_kernel<<<32, 256, 0, stream>>>(key, ple_conv_state, M);
    return true;
}

} // namespace pipe2
