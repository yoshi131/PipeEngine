#include "moe_lru_plan.cuh"
#include <string>
#include <vector>
#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <cuda_fp4.h>
#include <cmath>
#include "pipe2_kernels.cuh"
#include "qsa_union.h"
#include "attn_bal.h"
#include "qsa_decode.h"
#include "qsa_engine.h"
#include <cublas_v2.h>
#include <mma.h>
#include <cmath>
#include <cstdlib>

using namespace nvcuda;

namespace pipe2 {

void set_quant_luts_gemv(bool q3_is_lm, bool q4_is_lm);

static __device__ float    g_q3_b_f[8];
static __device__ uint32_t g_q3_b_h[8];
static __device__ uint32_t g_q3_b_h2[64];
static __device__ float    g_q4_t_f[16];
static __device__ uint32_t g_q4_t_h[16];
static __device__ uint32_t g_q4_lin_h[16];
static __device__ uint32_t g_q4_t_h2[256];
static __device__ uint32_t g_q4_lin_h2[256];

static __device__ __forceinline__ __half2 q3_pair_to_h2(uint32_t q0, uint32_t q1) {
    uint32_t u = __ldg(&g_q3_b_h2[q0 | (q1 << 3)]);
    return *reinterpret_cast<const __half2*>(&u);
}

static __device__ __forceinline__ __half2 q3_pair_to_h2_shfl(uint32_t q0, uint32_t q1, uint32_t lut3_h) {
    uint32_t lo = __shfl_sync(0xffffffff, lut3_h, q0);
    uint32_t hi = __shfl_sync(0xffffffff, lut3_h, q1);
    uint32_t u = lo | (hi << 16);
    return *reinterpret_cast<const __half2*>(&u);
}

static __device__ __forceinline__ __half2 q4_byte_to_h2_shfl(uint32_t byte, uint32_t lut4_h) {
    uint32_t lo = __shfl_sync(0xffffffff, lut4_h, byte & 0x0Fu);
    uint32_t hi = __shfl_sync(0xffffffff, lut4_h, byte >> 4);
    uint32_t u = lo | (hi << 16);
    return *reinterpret_cast<const __half2*>(&u);
}

template<bool FORCE_LIN>
static __device__ __forceinline__ __half2 q4_byte_to_h2(uint32_t byte) {
    uint32_t u = FORCE_LIN ? __ldg(&g_q4_lin_h2[byte]) : __ldg(&g_q4_t_h2[byte]);
    return *reinterpret_cast<const __half2*>(&u);
}

void set_quant_luts(bool q3_is_lm, bool q4_is_lm) {
    static const float kQ3Lin[8] = {-4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    static const float kQ3LM[8]  = {
        -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
    };
    static const float kQ4Lin[16] = {
        -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
         0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f
    };
    static const float kQ4LM[16] = {
        -2.732596f, -2.069017f, -1.618049f, -1.256171f,
        -0.942336f, -0.656756f, -0.388049f, -0.128397f,
         0.128397f,  0.388049f,  0.656756f,  0.942336f,
         1.256171f,  1.618049f,  2.069017f,  2.732596f
    };
    const float* q3 = q3_is_lm ? kQ3LM : kQ3Lin;
    const float* q4 = q4_is_lm ? kQ4LM : kQ4Lin;

    uint32_t h_q3_h[8], h_q4_h[16], h_q4_lin_h[16];
    for (int i = 0; i < 8; ++i) {
        __half h = __float2half_rn(q3[i]);
        uint16_t u16; memcpy(&u16, &h, 2);
        h_q3_h[i] = (uint32_t)u16;
    }
    for (int i = 0; i < 16; ++i) {
        __half h = __float2half_rn(q4[i]);
        uint16_t u16; memcpy(&u16, &h, 2);
        h_q4_h[i] = (uint32_t)u16;
        __half hl = __float2half_rn(kQ4Lin[i]);
        uint16_t u16l; memcpy(&u16l, &hl, 2);
        h_q4_lin_h[i] = (uint32_t)u16l;
    }
    uint32_t h_q3_h2[64];
    for (int hi = 0; hi < 8; ++hi) {
        for (int lo = 0; lo < 8; ++lo) {
            __half2 p = __floats2half2_rn(q3[lo], q3[hi]);
            uint32_t u;
            memcpy(&u, &p, 4);
            h_q3_h2[lo | (hi << 3)] = u;
        }
    }
    uint32_t h_q4_t[256], h_q4_lin[256];
    for (int b = 0; b < 256; ++b) {
        int lo = b & 0x0F, hi = (b >> 4) & 0x0F;
        __half2 pt = __floats2half2_rn(q4[lo], q4[hi]);
        __half2 pl = __floats2half2_rn(kQ4Lin[lo], kQ4Lin[hi]);
        memcpy(&h_q4_t[b],   &pt, 4);
        memcpy(&h_q4_lin[b], &pl, 4);
    }
    cudaMemcpyToSymbol(g_q3_b_f,    q3,       sizeof(kQ3Lin));
    cudaMemcpyToSymbol(g_q3_b_h,    h_q3_h,   sizeof(h_q3_h));
    cudaMemcpyToSymbol(g_q3_b_h2,   h_q3_h2,  sizeof(h_q3_h2));
    cudaMemcpyToSymbol(g_q4_t_f,    q4,       sizeof(kQ4Lin));
    cudaMemcpyToSymbol(g_q4_t_h,    h_q4_h,     sizeof(h_q4_h));
    cudaMemcpyToSymbol(g_q4_lin_h,  h_q4_lin_h, sizeof(h_q4_lin_h));
    cudaMemcpyToSymbol(g_q4_t_h2,   h_q4_t,     sizeof(h_q4_t));
    cudaMemcpyToSymbol(g_q4_lin_h2, h_q4_lin, sizeof(h_q4_lin));
    set_quant_luts_gemv(q3_is_lm, q4_is_lm);
}

// ============================================================================
// PipeEngine v2 Batched Kernels (M = 1..16: Batched Prefill & DFlash2 Verify)
// 重み 1 回ロードで最大 16 トークン同時処理！
// ============================================================================

static constexpr int MAX_M = 16;

// --- 1. Q4H_G64 超高帯域 Batched GEMM (SMEM ゼロ・__syncthreads() ゼロ・L1/L2 ブロードキャスト) ---
// X[M, K] は高々 40〜160 KB (32MB L2 & 128KB L1 に完全常駐) なので、
// SMEM もバリアも一切使わず 8 Warps が完全独立に重み W をストリーミング読込してレイテンシを完全隠蔽！
template<int BM>
__global__ void gemm_q4h64_batched_kernel(
    const BlockQ4H64* __restrict__ W,
    const float* __restrict__ X, // [M, K]
    float* __restrict__ Y,       // [M, N]
    int M, int N, int K, float scale_out) {
    int tid     = threadIdx.x; // 0..255 (8 Warps)
    int warp_id = tid >> 5;    // 0..7
    int lane    = tid & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    int grp = lane >> 3; // 0..3
    int sub = lane & 7;  // 0..7 (8 elems = 4 bytes)

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    int n_blocks = K >> 6;
    const BlockQ4H64* row_ptr = W + (size_t)row * n_blocks;
    const float4* X4 = reinterpret_cast<const float4*>(X);
    int k4_stride = K >> 2;

    for (int b = grp; b < n_blocks; b += 4) {
        const BlockQ4H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);

        float w0 = __ldg(&g_q4_t_f[(q4      ) & 0x0F]) * d;
        float w1 = __ldg(&g_q4_t_f[(q4 >>  4) & 0x0F]) * d;
        float w2 = __ldg(&g_q4_t_f[(q4 >>  8) & 0x0F]) * d;
        float w3 = __ldg(&g_q4_t_f[(q4 >> 12) & 0x0F]) * d;
        float w4 = __ldg(&g_q4_t_f[(q4 >> 16) & 0x0F]) * d;
        float w5 = __ldg(&g_q4_t_f[(q4 >> 20) & 0x0F]) * d;
        float w6 = __ldg(&g_q4_t_f[(q4 >> 24) & 0x0F]) * d;
        float w7 = __ldg(&g_q4_t_f[(q4 >> 28) & 0x0F]) * d;

        int k4 = (b << 4) + (sub << 1); // ((b*64 + sub*8) / 4)
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const float4* xm = X4 + (size_t)m * k4_stride + k4;
                float4 xv0 = __ldg(xm);
                float4 xv1 = __ldg(xm + 1);
                acc[m] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w
                        + w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) Y[(size_t)m * N + row] = v * scale_out;
        }
    }
}

// Wide-K 版 (N <= 512, K >= 2048): 1 Block (256 threads = 8 Warps) = 1 出力行を K 軸 8 分割！
// cudaMemset も atomicAdd もゼロ！最後に SMEM で 8 Warps を 1 回だけ集約！
template<int BM>
__global__ void gemm_q4h64_batched_wide_k_kernel(
    const BlockQ4H64* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, float scale_out) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid     = threadIdx.x; // 0..255
    int warp_id = tid >> 5;    // 0..7
    int lane    = tid & 31;
    int grp     = lane >> 3;   // 0..3
    int sub     = lane & 7;    // 0..7

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    int n_blocks = K >> 6;
    const BlockQ4H64* row_ptr = W + (size_t)row * n_blocks;
    const float4* X4 = reinterpret_cast<const float4*>(X);
    int k4_stride = K >> 2;

    // 8 Warps × 4 groups = 32 blocks (2048 要素) を 1 イテレーションで並列処理！
    for (int b = warp_id * 4 + grp; b < n_blocks; b += 32) {
        const BlockQ4H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);

        float w0 = __ldg(&g_q4_t_f[(q4      ) & 0x0F]) * d;
        float w1 = __ldg(&g_q4_t_f[(q4 >>  4) & 0x0F]) * d;
        float w2 = __ldg(&g_q4_t_f[(q4 >>  8) & 0x0F]) * d;
        float w3 = __ldg(&g_q4_t_f[(q4 >> 12) & 0x0F]) * d;
        float w4 = __ldg(&g_q4_t_f[(q4 >> 16) & 0x0F]) * d;
        float w5 = __ldg(&g_q4_t_f[(q4 >> 20) & 0x0F]) * d;
        float w6 = __ldg(&g_q4_t_f[(q4 >> 24) & 0x0F]) * d;
        float w7 = __ldg(&g_q4_t_f[(q4 >> 28) & 0x0F]) * d;

        int k4 = (b << 4) + (sub << 1);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const float4* xm = X4 + (size_t)m * k4_stride + k4;
                float4 xv0 = __ldg(xm);
                float4 xv1 = __ldg(xm + 1);
                acc[m] += w0 * xv0.x + w1 * xv0.y + w2 * xv0.z + w3 * xv0.w
                        + w4 * xv1.x + w5 * xv1.y + w6 * xv1.z + w7 * xv1.w;
            }
        }
    }

    __shared__ float smem[BM][8];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[m][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[tid][w];
        Y[(size_t)tid * N + row] = tot * scale_out;
    }
}

void launch_gemm_q4h64_batched(const void* W, const float* X, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    const BlockQ4H64* wptr = reinterpret_cast<const BlockQ4H64*>(W);
    if (N <= 512 && K >= 2048) {
        if (M <= 4)      gemm_q4h64_batched_wide_k_kernel<4><<<N, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
        else if (M == 5) gemm_q4h64_batched_wide_k_kernel<5><<<N, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
        else if (M <= 8) gemm_q4h64_batched_wide_k_kernel<8><<<N, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
        else             gemm_q4h64_batched_wide_k_kernel<16><<<N, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
        return;
    }
    int blocks = (N + 7) / 8;
    if (M <= 4)      gemm_q4h64_batched_kernel<4><<<blocks, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
    else if (M == 5) gemm_q4h64_batched_kernel<5><<<blocks, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
    else if (M <= 8) gemm_q4h64_batched_kernel<8><<<blocks, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
    else             gemm_q4h64_batched_kernel<16><<<blocks, 256, 0, stream>>>(wptr, X, Y, M, N, K, scale);
}

// --- 1b. Q4H_G64 FP16 (half2 / uint4) 超高帯域 Batched GEMM ---
// 1 回の uint4 (128-bit) ロードで 8 halfs を一括取得し、__hfma2 で 2倍速積和 (L1 命令数・FMA 命令数を両方半減！)
template<int BM, bool EXACT, bool FORCE_LIN = false>
__global__ void gemm_q4h64_batched_h16_kernel(
    const BlockQ4H64* __restrict__ W,
    const __half* __restrict__ X_h16, // [M, K]
    float* __restrict__ Y,            // [M, N]
    int M, int N, int K, float scale_out) {
    int tid     = threadIdx.x; // 0..255 (8 Warps)
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = blockIdx.x * 8 + warp_id;
    int m_base  = blockIdx.y * BM;
    if (row >= N || m_base >= M) return;

    int grp = lane >> 3; // 0..3
    int sub = lane & 7;  // 0..7

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    int n_blocks = K >> 6;
    const BlockQ4H64* row_ptr = W + (size_t)row * n_blocks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16); // 1 uint4 = 8 halfs!
    int k8_stride = K >> 3;
    uint32_t lut4_h = FORCE_LIN ? __ldg(&g_q4_lin_h[lane & 15]) : __ldg(&g_q4_t_h[lane & 15]);

    #pragma unroll 2
    for (int b = grp; b < n_blocks; b += 4) {
        const BlockQ4H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);

        __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
        __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
        __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
        __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);

        int k8 = (b << 3) + sub; // (b*64 + sub*8) / 8
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) {
                uint4 raw = __ldg(X8 + (size_t)gm * k8_stride + k8);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                __half2 s = __hmul2(h01, x2[0]);
                s = __hfma2(h23, x2[1], s);
                s = __hfma2(h45, x2[2], s);
                s = __hfma2(h67, x2[3], s);
                acc[m] += d * (__half2float(s.x) + __half2float(s.y));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (EXACT || gm < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) Y[(size_t)gm * N + row] = v * scale_out;
        }
    }
}

// MoE Down の部分和 [M*8, n_embd]。atomicAdd の代わりに (トークン, スロット) ごとに書き、
// moe_dn_part_reduce_kernel が 8 スロットを決まった順序で合計する (実行ごとに結果が変わらないように)。
// 2026-12-14: 静的な __device__ 配列 (128 MiB) はやめ、呼び出し側が渡す MoePart (別確保か union の中) を使う (moe_dnpart.h)
extern bool g_moe_deferred;
static float* moe_part_begin(const MoePart& mp, int M, int n_embd, bool h16, cudaStream_t stream) {
    moe_part_require(mp, M, n_embd, h16);
    if (mp.poison) {   // 診断: 前の呼び出しの値が残っていても使えないように。遅延合算が残っている間は壊さない
        if (g_moe_deferred) throw std::runtime_error("[Pipe2] 遅延合算の前に部分和を壊そうとした");
        const cudaError_t e = cudaMemsetAsync(mp.ptr, 0xFF, mp.cap, stream);
        if (e != cudaSuccess) { fprintf(stderr, "[Pipe2] 部分和の NaN 埋めに失敗: %s\n", cudaGetErrorString(e)); fflush(stderr); throw std::runtime_error("[Pipe2] NaN fill of MoE part failed"); }
    }
    return mp.ptr;
}

// out[m, i] = sum_{j=0..7} part[m*8+j, i] (j の順に足すので毎回同じ結果になる)
__global__ void moe_dn_part_reduce_kernel(const float* __restrict__ part, float* __restrict__ out, int n_embd) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float* p = part + (size_t)m * 8 * n_embd + i;
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) s += p[(size_t)j * n_embd];
    out[(size_t)m * n_embd + i] = s;
}

// 部分和を FP16 で持つ版 (PIPE2_DN_H16=1): 書き込み/読み込みの量が半分になる。1 スレッド 2 要素。
__global__ void moe_dn_part_reduce_h16_kernel(const __half2* __restrict__ part, float2* __restrict__ out, int n2) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const __half2* p = part + (size_t)m * 8 * n2 + i;
    float sx = 0.0f, sy = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float2 v = __half22float2(p[(size_t)j * n2]); sx += v.x; sy += v.y; }
    out[(size_t)m * n2 + i] = make_float2(sx, sy);
}

// 合算と共有 expert の加算をまとめた版 (PIPE2_MOE_FUSE_SH=1): out = (8 スロットの和) + sv * sigmoid(gate)。
// 足す順と式は「合算 → shexp_gate_add」と同じなので結果は同じ。out の書き出しと読み直し 1 回ずつを省く
template<bool SH_H16>
__global__ void moe_dn_reduce_h16_shexp_kernel(const __half2* __restrict__ part, float2* __restrict__ out, const void* __restrict__ shexp, const float* __restrict__ gate_scalars, int n2) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const __half2* p = part + (size_t)m * 8 * n2 + i;
    float sx = 0.0f, sy = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float2 v = __half22float2(p[(size_t)j * n2]); sx += v.x; sy += v.y; }
    // ここで一度 float に確定させる (元の版は out に書いてから読み直していた)
    sx = __fadd_rn(sx, 0.0f); sy = __fadd_rn(sy, 0.0f);
    float g = 1.0f / (1.0f + expf(-gate_scalars[m]));
    const size_t e = (size_t)m * (2 * n2) + 2 * i;
    float s0 = SH_H16 ? __half2float(__ldg(reinterpret_cast<const __half*>(shexp) + e))     : __ldg(reinterpret_cast<const float*>(shexp) + e);
    float s1 = SH_H16 ? __half2float(__ldg(reinterpret_cast<const __half*>(shexp) + e + 1)) : __ldg(reinterpret_cast<const float*>(shexp) + e + 1);
    sx += s0 * g; sy += s1 * g;
    out[(size_t)m * n2 + i] = make_float2(sx, sy);
}
bool g_moe_defer_reduce = false;   // エンジンが立てる: Q4 down (FP16 部分和) の層で合算を後回しにする
bool g_moe_deferred = false;       // 後回しにしたら立つ
bool moe_fuse_sh_on() { static const bool on = std::getenv("PIPE2_MOE_FUSE_SH") && atoi(std::getenv("PIPE2_MOE_FUSE_SH")) != 0; return on; }
void launch_moe_reduce_shexp(float* out, const void* shexp, const float* gate_scalars, int M, int n_embd, cudaStream_t stream, bool shexp_h16, const MoePart& mp) {
    int n2 = n_embd / 2;
    moe_part_require(mp, M, n_embd, true);
    const __half2* part = reinterpret_cast<const __half2*>(mp.ptr);
    if (shexp_h16) moe_dn_reduce_h16_shexp_kernel<true><<<dim3((n2 + 255) / 256, M), 256, 0, stream>>>(part, reinterpret_cast<float2*>(out), shexp, gate_scalars, n2);
    else           moe_dn_reduce_h16_shexp_kernel<false><<<dim3((n2 + 255) / 256, M), 256, 0, stream>>>(part, reinterpret_cast<float2*>(out), shexp, gate_scalars, n2);
}

bool moe_dn_h16_on() {
    static const bool on = std::getenv("PIPE2_DN_H16") && atoi(std::getenv("PIPE2_DN_H16")) != 0;
    return on;
}

template<typename OT>
static bool launch_q3_dn_rt(const void* W, const __half* inter, const int32_t* scr, OT* out, int n_embd, int n_ff, int max_ch, cudaStream_t st);

// Verify keeps eight FP32 slots. Preserve their order and add the shared
// expert last, without the intermediate global write and read of block_out.
__global__ void verify_dn_add_kernel(const float* __restrict__ part, float* __restrict__ out,
                                     const float* __restrict__ shared_out, const float* gates, int D) {
    const int m=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=D) return;
    const float* p=part+(size_t)m*8*D+i;
    float s=0.0f;
    #pragma unroll
    for(int j=0;j<8;++j) s+=p[j*D];
    const float g=1.0f/(1.0f+expf(-gates[m]));
    out[m*D+i]=s+shared_out[m*D+i]*g;
}

void launch_verify_dn_add(const MoePart& mp, float* out, const float* shared_out,
                          const float* gates, int M, int D, cudaStream_t stream) {
    moe_part_require(mp,M,D,false);
    verify_dn_add_kernel<<<dim3((D+255)/256,M),256,0,stream>>>(mp.ptr,out,shared_out,gates,D);
}

static void launch_moe_dn_part_reduce(const float* part, float* out, int M, int n_embd, cudaStream_t stream) {
    moe_dn_part_reduce_kernel<<<dim3((n_embd + 255) / 256, M), 256, 0, stream>>>(part, out, n_embd);
}
static void launch_moe_dn_part_reduce_h16(const float* part, float* out, int M, int n_embd, cudaStream_t stream) {
    int n2 = n_embd / 2;
    moe_dn_part_reduce_h16_kernel<<<dim3((n2 + 255) / 256, M), 256, 0, stream>>>(
        reinterpret_cast<const __half2*>(part), reinterpret_cast<float2*>(out), n2);
}

__device__ __forceinline__ void wht128_warp_b(float& v0, float& v1, float& v2, float& v3, int lane);
__device__ __forceinline__ uint2 pack_f4_to_h4(float a, float b, float c, float d);

// FUSE_SILU (M=1 専用): 全ブロックが Y を書き終えたら、最後に終わったブロックが Y[0..255] に
// SiLU + WHT-128 をかけて FP16 で fuse_out へ書く (hc_lo_silu_fwht_batched と同じ計算)。
// fuse_cnt は完了ブロック数のカウンタで、最後のブロックが 0 に戻す (CUDA Graph の再生でもそのまま使える)。
__device__ unsigned int g_hc_down_done_cnt;

template<int BM, bool EXACT, bool FORCE_LIN = false, bool FUSE_SILU = false>
__global__ void gemm_q4h64_batched_h16_wide_k_kernel(
    const BlockQ4H64* __restrict__ W,
    const __half* __restrict__ X_h16,
    float* __restrict__ Y,
    int M, int N, int K, float scale_out,
    __half* __restrict__ fuse_out = nullptr) {
    int row = blockIdx.x;
    int m_base = blockIdx.y * BM;
    if (row >= N || m_base >= M) return;
    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int grp     = lane >> 3;
    int sub     = lane & 7;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    int n_blocks = K >> 6;
    const BlockQ4H64* row_ptr = W + (size_t)row * n_blocks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int k8_stride = K >> 3;
    uint32_t lut4_h = FORCE_LIN ? __ldg(&g_q4_lin_h[lane & 15]) : __ldg(&g_q4_t_h[lane & 15]);

    #pragma unroll 2
    for (int b = warp_id * 4 + grp; b < n_blocks; b += 32) {
        const BlockQ4H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);

        __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
        __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
        __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
        __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);

        int k8 = (b << 3) + sub;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) {
                uint4 raw = __ldg(X8 + (size_t)gm * k8_stride + k8);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                __half2 s = __hmul2(h01, x2[0]);
                s = __hfma2(h23, x2[1], s);
                s = __hfma2(h45, x2[2], s);
                s = __hfma2(h67, x2[3], s);
                acc[m] += d * (__half2float(s.x) + __half2float(s.y));
            }
        }
    }

    __shared__ float smem[BM][8];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (EXACT || gm < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[m][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < BM && (m_base + tid) < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[tid][w];
        Y[(size_t)(m_base + tid) * N + row] = tot * scale_out;
    }

    if constexpr (FUSE_SILU) {
        __shared__ bool s_is_last;
        if (tid == 0) {
            __threadfence(); // Y の書き込みを他ブロックから見えるようにしてから数える
            unsigned prev = atomicAdd(&g_hc_down_done_cnt, 1u);
            s_is_last = (prev == gridDim.x - 1);
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            if (tid < 64) {
                int w = tid >> 5, ln = tid & 31;
                float4 av = __ldcg(reinterpret_cast<const float4*>(Y + w * 128) + ln);
                float v0 = av.x / (1.0f + expf(-av.x));
                float v1 = av.y / (1.0f + expf(-av.y));
                float v2 = av.z / (1.0f + expf(-av.z));
                float v3 = av.w / (1.0f + expf(-av.w));
                wht128_warp_b(v0, v1, v2, v3, ln);
                reinterpret_cast<uint2*>(fuse_out + w * 128)[ln] = pack_f4_to_h4(v0, v1, v2, v3);
            }
            if (tid == 0) g_hc_down_done_cnt = 0u;
        }
    }
}

// M=1 の HC down (N=256/260, K=8192) + SiLU + WHT-128 を 1 カーネルで (lo_h16 は [256] FP16)
void launch_hc_down_silu_fwht_m1(const void* W, const __half* X_h16, float* Y, __half* lo_h16, int N, int K, float scale, cudaStream_t stream) {
    gemm_q4h64_batched_h16_wide_k_kernel<1, true, false, true><<<dim3(N, 1), 256, 0, stream>>>(
        reinterpret_cast<const BlockQ4H64*>(W), X_h16, Y, 1, N, K, scale, lo_h16);
}

// M=6,7: avoid masked 8-row work. Opt-in per process for benchmark isolation.
static bool exact67_on() {
    static const bool enabled = [] {
        const char* v = std::getenv("PIPE2_EXACT67");
        return v && v[0]=='1' && !v[1];
    }();
    return enabled;
}
template<bool FORCE_LIN>
static void launch_gemm_q4h64_batched_h16_impl(const BlockQ4H64* wptr, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    if (N <= 512 && K >= 2048) {
        if (M == 1)      gemm_q4h64_batched_h16_wide_k_kernel<1, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 2) gemm_q4h64_batched_h16_wide_k_kernel<2, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 3) gemm_q4h64_batched_h16_wide_k_kernel<3, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 4) gemm_q4h64_batched_h16_wide_k_kernel<4, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 5) gemm_q4h64_batched_h16_wide_k_kernel<5, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 6 && exact67_on()) gemm_q4h64_batched_h16_wide_k_kernel<6, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 7 && exact67_on()) gemm_q4h64_batched_h16_wide_k_kernel<7, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M == 8) gemm_q4h64_batched_h16_wide_k_kernel<8, true, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if (M < 8)  gemm_q4h64_batched_h16_wide_k_kernel<8, false, FORCE_LIN><<<dim3(N, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if ((M & 31) == 0) gemm_q4h64_batched_h16_wide_k_kernel<32, true, FORCE_LIN><<<dim3(N, M >> 5), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else if ((M & 15) == 0) gemm_q4h64_batched_h16_wide_k_kernel<16, true, FORCE_LIN><<<dim3(N, M >> 4), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        else             gemm_q4h64_batched_h16_wide_k_kernel<16, false, FORCE_LIN><<<dim3(N, (M + 15) >> 4), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
        return;
    }
    int blocks = (N + 7) / 8;
    if (M == 1)      gemm_q4h64_batched_h16_kernel<1, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 2) gemm_q4h64_batched_h16_kernel<2, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 3) gemm_q4h64_batched_h16_kernel<3, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 4) gemm_q4h64_batched_h16_kernel<4, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 5) gemm_q4h64_batched_h16_kernel<5, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 6 && exact67_on()) gemm_q4h64_batched_h16_kernel<6, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 7 && exact67_on()) gemm_q4h64_batched_h16_kernel<7, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 8) gemm_q4h64_batched_h16_kernel<8, true, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M < 8)  gemm_q4h64_batched_h16_kernel<8, false, FORCE_LIN><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if ((M & 31) == 0) gemm_q4h64_batched_h16_kernel<32, true, FORCE_LIN><<<dim3(blocks, M >> 5), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if ((M & 15) == 0) gemm_q4h64_batched_h16_kernel<16, true, FORCE_LIN><<<dim3(blocks, M >> 4), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else             gemm_q4h64_batched_h16_kernel<16, false, FORCE_LIN><<<dim3(blocks, (M + 15) >> 4), 256, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
}

void launch_gemm_q4h64_batched_h16(const void* W, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream, bool force_lin_q4) {
    const BlockQ4H64* wptr = reinterpret_cast<const BlockQ4H64*>(W);
    if (force_lin_q4) launch_gemm_q4h64_batched_h16_impl<true>(wptr, X_h16, Y, M, N, K, scale, stream);
    else              launch_gemm_q4h64_batched_h16_impl<false>(wptr, X_h16, Y, M, N, K, scale, stream);
}

// --- 2. BF16 / F32 Batched GEMM (1 Block = 1 出力行・8-Warp Wide-K で全 36 SM 飽和！) ---
template<int BM, bool EXACT>
__global__ void gemm_bf16_batched_wide_k_kernel(const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    int row = blockIdx.x;
    int m_base = blockIdx.y * BM;
    if (row >= N || m_base >= M) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(W + (size_t)row * K);
    const float2* X2 = reinterpret_cast<const float2*>(X);
    int k2_stride = K >> 1;
    for (int k2 = tid; k2 < k2_stride; k2 += 256) {
        float2 wv = __bfloat1622float2(__ldg(wp + k2));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) {
                float2 xv = __ldg(X2 + (size_t)gm * k2_stride + k2);
                acc[m] += wv.x * xv.x + wv.y * xv.y;
            }
        }
    }
    __shared__ float smem[BM][8];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (EXACT || gm < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[m][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < BM && (m_base + tid) < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[tid][w];
        Y[(size_t)(m_base + tid) * N + row] = tot;
    }
}

// 試作 (2026-12-13、PIPE2_GDN_BA8=1、既定オフ、M>=64 の prefill だけ): 1 ブロックで RN 行 × BM トークン。
// 各 (m, n) の部分和は元の kernel と同じスレッド・同じ順 (k2 = tid, tid+256, ...)、warp 内 shfl_down、warp 0..7 の順で合算 → ビット一致を狙う。
// X の読み直しが N 倍 → N/RN 倍に減る。
template<int BM, int RN>
__global__ void gemm_bf16_batched_rows_kernel(const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    int n0 = blockIdx.x * RN, m_base = blockIdx.y * BM;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    float acc[BM][RN];
    #pragma unroll
    for (int m = 0; m < BM; ++m)
        #pragma unroll
        for (int r = 0; r < RN; ++r) acc[m][r] = 0.0f;
    const float2* X2 = reinterpret_cast<const float2*>(X);
    int k2_stride = K >> 1;
    for (int k2 = tid; k2 < k2_stride; k2 += 256) {
        float2 wv[RN];
        #pragma unroll
        for (int r = 0; r < RN; ++r) wv[r] = (n0 + r < N) ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(W + (size_t)(n0 + r) * K) + k2)) : make_float2(0.f, 0.f);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (gm < M) {
                float2 xv = __ldg(X2 + (size_t)gm * k2_stride + k2);
                #pragma unroll
                for (int r = 0; r < RN; ++r) acc[m][r] += wv[r].x * xv.x + wv[r].y * xv.y;
            }
        }
    }
    __shared__ float smem[BM][RN][8];
    #pragma unroll
    for (int m = 0; m < BM; ++m)
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            float v = acc[m][r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[m][r][warp_id] = v;
        }
    __syncthreads();
    for (int i = tid; i < BM * RN; i += 256) {
        int m = i / RN, r = i % RN, gm = m_base + m, n = n0 + r;
        if (gm < M && n < N) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem[m][r][w];
            Y[(size_t)gm * N + n] = tot;
        }
    }
}

void launch_gemm_bf16_batched(const __nv_bfloat16* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    static const bool ba8 = [] { const char* e = std::getenv("PIPE2_GDN_BA8"); return e && atoi(e) == 1; }();
    if (ba8 && M >= 64) { gemm_bf16_batched_rows_kernel<4, 8><<<dim3((N + 7) / 8, (M + 3) / 4), 256, 0, stream>>>(W, X, Y, M, N, K); return; }
    if (M == 4)      gemm_bf16_batched_wide_k_kernel<4, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M < 4)  gemm_bf16_batched_wide_k_kernel<4, false><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 5) gemm_bf16_batched_wide_k_kernel<5, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 6 && exact67_on()) gemm_bf16_batched_wide_k_kernel<6, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 7 && exact67_on()) gemm_bf16_batched_wide_k_kernel<7, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 8) gemm_bf16_batched_wide_k_kernel<8, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M < 8)  gemm_bf16_batched_wide_k_kernel<8, false><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if ((M & 15) == 0) gemm_bf16_batched_wide_k_kernel<16, true><<<dim3(N, M >> 4), 256, 0, stream>>>(W, X, Y, M, N, K);
    else             gemm_bf16_batched_wide_k_kernel<16, false><<<dim3(N, (M + 15) >> 4), 256, 0, stream>>>(W, X, Y, M, N, K);
}

template<int BM, bool EXACT>
__device__ __forceinline__ void gemm_f32_wide_row(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K, int row) {
    int m_base = blockIdx.y * BM;
    if (row >= N || m_base >= M) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* X4 = reinterpret_cast<const float4*>(X);
    int k4_stride = K >> 2;
    for (int k4 = tid; k4 < k4_stride; k4 += 256) {
        float4 wv = __ldg(wp + k4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) {
                float4 xv = __ldg(X4 + (size_t)gm * k4_stride + k4);
                acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    __shared__ float smem[BM][8];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (EXACT || gm < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[m][warp_id] = v;
        }
    }
    __syncthreads();
    if (tid < BM && (m_base + tid) < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[tid][w];
        Y[(size_t)(m_base + tid) * N + row] = tot;
    }
}

template<int BM, bool EXACT>
__global__ void gemm_f32_batched_wide_k_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    gemm_f32_wide_row<BM,EXACT>(W,X,Y,M,N,K,blockIdx.x);
}

// Verify uses the same normalized FP32 input for both projections. Keep
// separate output strides and the original 256-thread reduction order.
template<int BM, bool EXACT>
__global__ void verify_router_gate_kernel(const float* router, const float* gate, const float* x,
                                          float* logits, float* scalar, int M) {
    const bool shared_gate=blockIdx.x==256;
    gemm_f32_wide_row<BM,EXACT>(shared_gate ? gate : router,x,shared_gate ? scalar : logits,
                               M,shared_gate ? 1 : 256,2048,shared_gate ? 0 : blockIdx.x);
}

void launch_verify_router_gate(const float* router, const float* gate, const float* x,
                               float* logits, float* scalar, int M, cudaStream_t stream) {
    if(M<4) verify_router_gate_kernel<4,false><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
    else if(M==4) verify_router_gate_kernel<4,true><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
    else if(M==5) verify_router_gate_kernel<5,true><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
    else if(M==6 && exact67_on()) verify_router_gate_kernel<6,true><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
    else if(M==7 && exact67_on()) verify_router_gate_kernel<7,true><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
    else if(M==8) verify_router_gate_kernel<8,true><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
    else verify_router_gate_kernel<8,false><<<257,256,0,stream>>>(router,gate,x,logits,scalar,M);
}

void launch_gemm_f32_batched(const float* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    if (M == 4)      gemm_f32_batched_wide_k_kernel<4, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M < 4)  gemm_f32_batched_wide_k_kernel<4, false><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 5) gemm_f32_batched_wide_k_kernel<5, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 6 && exact67_on()) gemm_f32_batched_wide_k_kernel<6, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 7 && exact67_on()) gemm_f32_batched_wide_k_kernel<7, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M == 8) gemm_f32_batched_wide_k_kernel<8, true><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if (M < 8)  gemm_f32_batched_wide_k_kernel<8, false><<<dim3(N, 1), 256, 0, stream>>>(W, X, Y, M, N, K);
    else if ((M & 15) == 0) gemm_f32_batched_wide_k_kernel<16, true><<<dim3(N, M >> 4), 256, 0, stream>>>(W, X, Y, M, N, K);
    else             gemm_f32_batched_wide_k_kernel<16, false><<<dim3(N, (M + 15) >> 4), 256, 0, stream>>>(W, X, Y, M, N, K);
}

// --- 3. Grouped RMSNorm / HC Pre-Mix / HC Post-Combine Batched ---
__global__ void grouped_rms_norm_batched_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int M, int hc, int n_embd, float eps) {
    int m = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const float* xc = x + ((size_t)m * hc + c) * n_embd;
    const float* wc = w + (size_t)c * n_embd;
    float* oc = out + ((size_t)m * hc + c) * n_embd;

    float sum_sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) { float v = xc[i]; sum_sq += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float ws[8], inv_rms;
    if ((tid & 31) == 0) ws[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += ws[i];
        inv_rms = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float s = inv_rms;
    for (int i = tid; i < n_embd; i += blockDim.x) oc[i] = xc[i] * s * wc[i];
}

__device__ __forceinline__ void wht128_warp_b(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float s = (lane & mask) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xffffffff, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffff, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffff, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffff, v3, mask);
        v0 = o0 + s * v0; v1 = o1 + s * v1; v2 = o2 + s * v2; v3 = o3 + s * v3;
    }
    constexpr float inv = 0.08838834764831845f;
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
}

__device__ __forceinline__ uint2 pack_f4_to_h4(float a, float b, float c, float d) {
    __half2 h01 = __floats2half2_rn(a, b);
    __half2 h23 = __floats2half2_rn(c, d);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&h01);
    u.y = *reinterpret_cast<uint32_t*>(&h23);
    return u;
}

// 融合 Grouped RMSNorm + WHT-128 (FP16 出力: レジスタ保持で x 再読込ゼロ + 81 カーネル起動削減!)
// n_embd = 2048 固定 (16 chunks of 128 = 8 warps × 2 chunks)
__global__ void grouped_rms_norm_wht128_batched_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, __half* __restrict__ out_h16,
    int M, int hc, int n_embd, float eps) {
    int m = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5; // 0..7
    int lane    = tid & 31;

    const float4* xc = reinterpret_cast<const float4*>(x + ((size_t)m * hc + c) * n_embd);
    const float4* wc = reinterpret_cast<const float4*>(w + (size_t)c * n_embd);
    float4* oc  = reinterpret_cast<float4*>(out + ((size_t)m * hc + c) * n_embd);
    uint2* och  = reinterpret_cast<uint2*>(out_h16 + ((size_t)m * hc + c) * n_embd);

    int idx0 = (warp_id << 5) + lane;
    int idx1 = ((warp_id + 8) << 5) + lane;
    float4 x0 = xc[idx0];
    float4 x1 = xc[idx1];

    float sum_sq = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w
                 + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float ws[8], inv_rms;
    if (lane == 0) ws[warp_id] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += ws[i];
        inv_rms = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float s = inv_rms;

    float4 w0 = wc[idx0];
    float4 y0 = make_float4(x0.x * s * w0.x, x0.y * s * w0.y, x0.z * s * w0.z, x0.w * s * w0.w);
    oc[idx0] = y0;
    wht128_warp_b(y0.x, y0.y, y0.z, y0.w, lane);
    och[idx0] = pack_f4_to_h4(y0.x, y0.y, y0.z, y0.w);

    float4 w1 = wc[idx1];
    float4 y1 = make_float4(x1.x * s * w1.x, x1.y * s * w1.y, x1.z * s * w1.z, x1.w * s * w1.w);
    oc[idx1] = y1;
    wht128_warp_b(y1.x, y1.y, y1.z, y1.w, lane);
    och[idx1] = pack_f4_to_h4(y1.x, y1.y, y1.z, y1.w);
}

void launch_grouped_rms_norm_wht128_batched(const float* x, const float* w, float* out, __half* out_h16, int M, int hc, int n_embd, float eps, cudaStream_t stream) {
    dim3 grid(hc, M);
    grouped_rms_norm_wht128_batched_kernel<<<grid, 256, 0, stream>>>(x, w, out, out_h16, M, hc, n_embd, eps);
}

// Prefill 専用: Grouped RMSNorm + WHT-128 (xn も FP16 出力して VRAM 帯域を半減!)
__global__ void grouped_rms_norm_wht128_h16_batched_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    __half* __restrict__ out_xn_h16, __half* __restrict__ out_wht_h16,
    int M, int hc, int n_embd, float eps) {
    int m = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    const float4* xc = reinterpret_cast<const float4*>(x + ((size_t)m * hc + c) * n_embd);
    const float4* wc = reinterpret_cast<const float4*>(w + (size_t)c * n_embd);
    uint2* oxn = reinterpret_cast<uint2*>(out_xn_h16 + ((size_t)m * hc + c) * n_embd);
    uint2* ow  = reinterpret_cast<uint2*>(out_wht_h16 + ((size_t)m * hc + c) * n_embd);

    int idx0 = (warp_id << 5) + lane;
    int idx1 = ((warp_id + 8) << 5) + lane;
    float4 x0 = xc[idx0];
    float4 x1 = xc[idx1];

    float sum_sq = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w
                 + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float ws[8], inv_rms;
    if (lane == 0) ws[warp_id] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += ws[i];
        inv_rms = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float s = inv_rms;

    float4 w0 = wc[idx0];
    float4 y0 = make_float4(x0.x * s * w0.x, x0.y * s * w0.y, x0.z * s * w0.z, x0.w * s * w0.w);
    oxn[idx0] = pack_f4_to_h4(y0.x, y0.y, y0.z, y0.w);
    if (out_wht_h16) { wht128_warp_b(y0.x, y0.y, y0.z, y0.w, lane);
    ow[idx0] = pack_f4_to_h4(y0.x, y0.y, y0.z, y0.w); }

    float4 w1 = wc[idx1];
    float4 y1 = make_float4(x1.x * s * w1.x, x1.y * s * w1.y, x1.z * s * w1.z, x1.w * s * w1.w);
    oxn[idx1] = pack_f4_to_h4(y1.x, y1.y, y1.z, y1.w);
    if (out_wht_h16) { wht128_warp_b(y1.x, y1.y, y1.z, y1.w, lane);
    ow[idx1] = pack_f4_to_h4(y1.x, y1.y, y1.z, y1.w); }
}

void launch_grouped_rms_norm_wht128_h16_batched(const float* x, const float* w, __half* out_h16_xn, __half* out_h16_wht, int M, int hc, int n_embd, float eps, cudaStream_t stream) {
    dim3 grid(hc, M);
    grouped_rms_norm_wht128_h16_batched_kernel<<<grid, 256, 0, stream>>>(x, w, out_h16_xn, out_h16_wht, M, hc, n_embd, eps);
}

// 超融合: HC Post-Combine + 次ブロック Grouped RMSNorm + WHT-128 (d_b_res_hc の 33.5MB 再読込を完全消去! BLK_H16 で block_out も FP16 対応!)
template<bool BLK_H16, bool LO_H16, bool NOXN = false>
__global__ void hc_post_combine_rms_norm_wht128_h16_batched_kernel(
    float* __restrict__ res, const void* __restrict__ block_out,
    const void* __restrict__ lo_inj, const float* __restrict__ norm_w,
    __half* __restrict__ out_xn_h16, __half* __restrict__ out_wht_h16,
    int M, int hc, int n_embd, int lo_inj_stride, float eps) {
    int m = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    float inj_v = LO_H16 ? __half2float(__ldg(reinterpret_cast<const __half*>(lo_inj) + (size_t)m * lo_inj_stride + 256 + c))
                         : __ldg(reinterpret_cast<const float*>(lo_inj) + (size_t)m * lo_inj_stride + 256 + c);
    float w_inj = 2.0f / (1.0f + expf(-inj_v));

    float4* rc       = reinterpret_cast<float4*>(res + ((size_t)m * hc + c) * n_embd);
    const float4* wc = reinterpret_cast<const float4*>(norm_w + (size_t)c * n_embd);
    uint2* oxn       = reinterpret_cast<uint2*>(out_xn_h16 + ((size_t)m * hc + c) * n_embd);
    uint2* ow        = reinterpret_cast<uint2*>(out_wht_h16 + ((size_t)m * hc + c) * n_embd);

    int idx0 = (warp_id << 5) + lane;
    int idx1 = ((warp_id + 8) << 5) + lane;

    auto load_b4 = [&](int idx) -> float4 {
        if constexpr (BLK_H16) {
            const uint2* bh = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(block_out) + (size_t)m * n_embd);
            uint2 u = __ldg(bh + idx);
            float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            return make_float4(a.x, a.y, b.x, b.y);
        } else {
            const float4* bc = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(block_out) + (size_t)m * n_embd);
            return __ldg(bc + idx);
        }
    };

    float4 r0 = rc[idx0], b0 = load_b4(idx0);
    float4 x0 = make_float4(r0.x + b0.x * w_inj, r0.y + b0.y * w_inj, r0.z + b0.z * w_inj, r0.w + b0.w * w_inj);
    rc[idx0] = x0;

    float4 r1 = rc[idx1], b1 = load_b4(idx1);
    float4 x1 = make_float4(r1.x + b1.x * w_inj, r1.y + b1.y * w_inj, r1.z + b1.z * w_inj, r1.w + b1.w * w_inj);
    rc[idx1] = x1;

    float sum_sq = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w
                 + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float ws[8], inv_rms;
    if (lane == 0) ws[warp_id] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += ws[i];
        inv_rms = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float s = inv_rms;

    float4 w0 = wc[idx0];
    float4 y0 = make_float4(x0.x * s * w0.x, x0.y * s * w0.y, x0.z * s * w0.z, x0.w * s * w0.w);
    if (!NOXN) oxn[idx0] = pack_f4_to_h4(y0.x, y0.y, y0.z, y0.w);
    if (out_wht_h16) { wht128_warp_b(y0.x, y0.y, y0.z, y0.w, lane);
    ow[idx0] = pack_f4_to_h4(y0.x, y0.y, y0.z, y0.w); }

    float4 w1 = wc[idx1];
    float4 y1 = make_float4(x1.x * s * w1.x, x1.y * s * w1.y, x1.z * s * w1.z, x1.w * s * w1.w);
    if (!NOXN) oxn[idx1] = pack_f4_to_h4(y1.x, y1.y, y1.z, y1.w);
    if (out_wht_h16) { wht128_warp_b(y1.x, y1.y, y1.z, y1.w, lane);
    ow[idx1] = pack_f4_to_h4(y1.x, y1.y, y1.z, y1.w); }
}

// PIPE2_HC_NOXN: xn (FP16) を書かず、Pre-Mix 側で WHT(xn_wht) から xn を戻す (WHT-128 は正規直交で自分自身が逆)
bool hc_noxn_on() { static const bool v = std::getenv("PIPE2_HC_NOXN") != nullptr; return v; }

void launch_hc_post_combine_rms_norm_wht128_h16_batched(
    float* res, const void* block_out, bool block_out_h16, const void* lo_inj, bool lo_inj_h16, const float* norm_w,
    __half* out_h16_xn, __half* out_h16_wht, int M, int hc, int n_embd, int lo_inj_stride, float eps, cudaStream_t stream) {
    dim3 grid(hc, M);
    if (hc_noxn_on() && lo_inj_h16) {
        if (block_out_h16) hc_post_combine_rms_norm_wht128_h16_batched_kernel<true, true, true><<<grid, 256, 0, stream>>>(
            res, block_out, lo_inj, norm_w, out_h16_xn, out_h16_wht, M, hc, n_embd, lo_inj_stride, eps);
        else hc_post_combine_rms_norm_wht128_h16_batched_kernel<false, true, true><<<grid, 256, 0, stream>>>(
            res, block_out, lo_inj, norm_w, out_h16_xn, out_h16_wht, M, hc, n_embd, lo_inj_stride, eps);
        return;
    }
    if (block_out_h16 && lo_inj_h16) {
        hc_post_combine_rms_norm_wht128_h16_batched_kernel<true, true><<<grid, 256, 0, stream>>>(
            res, block_out, lo_inj, norm_w, out_h16_xn, out_h16_wht, M, hc, n_embd, lo_inj_stride, eps);
    } else if (block_out_h16) {
        hc_post_combine_rms_norm_wht128_h16_batched_kernel<true, false><<<grid, 256, 0, stream>>>(
            res, block_out, lo_inj, norm_w, out_h16_xn, out_h16_wht, M, hc, n_embd, lo_inj_stride, eps);
    } else if (lo_inj_h16) {
        hc_post_combine_rms_norm_wht128_h16_batched_kernel<false, true><<<grid, 256, 0, stream>>>(
            res, block_out, lo_inj, norm_w, out_h16_xn, out_h16_wht, M, hc, n_embd, lo_inj_stride, eps);
    } else {
        hc_post_combine_rms_norm_wht128_h16_batched_kernel<false, false><<<grid, 256, 0, stream>>>(
            res, block_out, lo_inj, norm_w, out_h16_xn, out_h16_wht, M, hc, n_embd, lo_inj_stride, eps);
    }
}

// 融合 [Shared Expert ゲート加算] + HC Post-Combine + 次の Grouped RMSNorm + WHT-128 (xn は FP32 出力)。
// M=1 / 小 M の経路用。別々の 2〜3 カーネル (shexp_gate_add / hc_post_combine / grouped_rms_norm_wht128_batched)
// と同じ式・同じ順序で計算するので結果は変わらない。block_out は書き戻さない (以後使われないため)。
template<bool SHEXP>
__global__ void hc_post_combine_rms_norm_wht128_f32_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ sh_out, const float* __restrict__ sh_scalar,
    const float* __restrict__ lo_inj, const float* __restrict__ norm_w,
    float* __restrict__ out_xn, __half* __restrict__ out_wht_h16,
    int hc, int n_embd, int lo_inj_stride, float eps) {
    int m = blockIdx.y;
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    float inj_v = __ldg(lo_inj + (size_t)m * lo_inj_stride + 256 + c);
    float w_inj = 2.0f / (1.0f + expf(-inj_v));
    float g_sh = 0.0f;
    if constexpr (SHEXP) g_sh = 1.0f / (1.0f + expf(-__ldg(sh_scalar + m)));

    float4* rc       = reinterpret_cast<float4*>(res + ((size_t)m * hc + c) * n_embd);
    const float4* bc = reinterpret_cast<const float4*>(block_out + (size_t)m * n_embd);
    const float4* sc = SHEXP ? reinterpret_cast<const float4*>(sh_out + (size_t)m * n_embd) : nullptr;
    const float4* wc = reinterpret_cast<const float4*>(norm_w + (size_t)c * n_embd);
    float4* oc       = reinterpret_cast<float4*>(out_xn + ((size_t)m * hc + c) * n_embd);
    uint2* och       = reinterpret_cast<uint2*>(out_wht_h16 + ((size_t)m * hc + c) * n_embd);

    int idx0 = (warp_id << 5) + lane;
    int idx1 = ((warp_id + 8) << 5) + lane;

    auto load_b4 = [&](int idx) -> float4 {
        float4 b = __ldg(bc + idx);
        if constexpr (SHEXP) {
            float4 s = __ldg(sc + idx);
            b.x += s.x * g_sh; b.y += s.y * g_sh; b.z += s.z * g_sh; b.w += s.w * g_sh;
        }
        return b;
    };

    float4 r0 = rc[idx0], b0 = load_b4(idx0);
    r0.x += b0.x * w_inj; r0.y += b0.y * w_inj; r0.z += b0.z * w_inj; r0.w += b0.w * w_inj;
    rc[idx0] = r0;
    float4 r1 = rc[idx1], b1 = load_b4(idx1);
    r1.x += b1.x * w_inj; r1.y += b1.y * w_inj; r1.z += b1.z * w_inj; r1.w += b1.w * w_inj;
    rc[idx1] = r1;

    float sum_sq = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
                 + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    __shared__ float ws[8], inv_rms;
    if (lane == 0) ws[warp_id] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += ws[i];
        inv_rms = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float s = inv_rms;

    float4 w0 = wc[idx0];
    float4 y0 = make_float4(r0.x * s * w0.x, r0.y * s * w0.y, r0.z * s * w0.z, r0.w * s * w0.w);
    oc[idx0] = y0;
    wht128_warp_b(y0.x, y0.y, y0.z, y0.w, lane);
    och[idx0] = pack_f4_to_h4(y0.x, y0.y, y0.z, y0.w);

    float4 w1 = wc[idx1];
    float4 y1 = make_float4(r1.x * s * w1.x, r1.y * s * w1.y, r1.z * s * w1.z, r1.w * s * w1.w);
    oc[idx1] = y1;
    wht128_warp_b(y1.x, y1.y, y1.z, y1.w, lane);
    och[idx1] = pack_f4_to_h4(y1.x, y1.y, y1.z, y1.w);
}

void launch_hc_post_combine_rms_norm_wht128_f32(
    float* res, const float* block_out, const float* sh_out, const float* sh_scalar,
    const float* lo_inj, const float* norm_w, float* out_xn, __half* out_wht_h16,
    int M, int hc, int n_embd, int lo_inj_stride, float eps, cudaStream_t stream) {
    dim3 grid(hc, M);
    if (sh_out)
        hc_post_combine_rms_norm_wht128_f32_kernel<true><<<grid, 256, 0, stream>>>(
            res, block_out, sh_out, sh_scalar, lo_inj, norm_w, out_xn, out_wht_h16, hc, n_embd, lo_inj_stride, eps);
    else
        hc_post_combine_rms_norm_wht128_f32_kernel<false><<<grid, 256, 0, stream>>>(
            res, block_out, nullptr, nullptr, lo_inj, norm_w, out_xn, out_wht_h16, hc, n_embd, lo_inj_stride, eps);
}

// 融合 HC Pre-Mix + WHT-128 (FP16 出力: 81 カーネル起動 & グローバル再読込削減!)
__global__ void hc_pre_mix_wht128_batched_kernel(
    const float* __restrict__ xn, const float* __restrict__ gate,
    float* __restrict__ mixed, __half* __restrict__ mixed_h16,
    int M, int hc, int n_embd) {
    int m = blockIdx.y;
    int warp_id = threadIdx.x >> 5; // 0..7
    int lane    = threadIdx.x & 31;
    int chunk   = blockIdx.x * 8 + warp_id; // 0..15 (16 chunks of 128 = 2048)
    int idx4    = (chunk << 5) + lane;
    if ((idx4 << 2) >= n_embd) return;

    int stride4 = n_embd >> 2;
    size_t base4 = (size_t)m * hc * stride4 + idx4;
    const float4* xn4 = reinterpret_cast<const float4*>(xn);
    const float4* gt4 = reinterpret_cast<const float4*>(gate);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        size_t off = base4 + (size_t)c * stride4;
        float4 xv = xn4[off];
        float4 gv = gt4[off];
        a0 += xv.x / (1.0f + expf(-gv.x));
        a1 += xv.y / (1.0f + expf(-gv.y));
        a2 += xv.z / (1.0f + expf(-gv.z));
        a3 += xv.w / (1.0f + expf(-gv.w));
    }
    constexpr float inv_hc = 0.25f;
    a0 *= inv_hc; a1 *= inv_hc; a2 *= inv_hc; a3 *= inv_hc;
    size_t out_off = (size_t)m * stride4 + idx4;
    reinterpret_cast<float4*>(mixed)[out_off] = make_float4(a0, a1, a2, a3);
    wht128_warp_b(a0, a1, a2, a3, lane);
    reinterpret_cast<uint2*>(mixed_h16)[out_off] = pack_f4_to_h4(a0, a1, a2, a3);
}

void launch_hc_pre_mix_wht128_batched(const float* xn, const float* gate, float* mixed, __half* mixed_h16, int M, int hc, int n_embd, cudaStream_t stream) {
    int n_chunks = n_embd >> 7; // 16
    dim3 grid((n_chunks + 7) >> 3, M);
    hc_pre_mix_wht128_batched_kernel<<<grid, 256, 0, stream>>>(xn, gate, mixed, mixed_h16, M, hc, n_embd);
}

// Prefill 専用: FP16 xn & FP16 gate 入力の融合 HC Pre-Mix + WHT-128 (VRAM 読込 67MB -> 33.5MB 半減!)
template<bool FROM_WHT>
__global__ void hc_pre_mix_wht128_h16_batched_kernel(
    const __half* __restrict__ xn_h16, const __half* __restrict__ gate_h16,
    float* __restrict__ mixed, __half* __restrict__ mixed_h16,
    int M, int hc, int n_embd) {
    int m = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int chunk   = blockIdx.x * 8 + warp_id;
    int idx4    = (chunk << 5) + lane;
    if ((idx4 << 2) >= n_embd) return;

    int stride4 = n_embd >> 2;
    size_t base4 = (size_t)m * hc * stride4 + idx4;
    const uint2* xn4 = reinterpret_cast<const uint2*>(xn_h16);
    const uint2* gt4 = reinterpret_cast<const uint2*>(gate_h16);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        size_t off = base4 + (size_t)c * stride4;
        uint2 xu = xn4[off];
        uint2 gu = gt4[off];
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xu.x));
        float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xu.y));
        if (FROM_WHT) wht128_warp_b(x01.x, x01.y, x23.x, x23.y, lane);
        float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
        float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
        a0 += x01.x / (1.0f + expf(-g01.x));
        a1 += x01.y / (1.0f + expf(-g01.y));
        a2 += x23.x / (1.0f + expf(-g23.x));
        a3 += x23.y / (1.0f + expf(-g23.y));
    }
    constexpr float inv_hc = 0.25f;
    a0 *= inv_hc; a1 *= inv_hc; a2 *= inv_hc; a3 *= inv_hc;
    size_t out_off = (size_t)m * stride4 + idx4;
    reinterpret_cast<float4*>(mixed)[out_off] = make_float4(a0, a1, a2, a3);
    wht128_warp_b(a0, a1, a2, a3, lane);
    reinterpret_cast<uint2*>(mixed_h16)[out_off] = pack_f4_to_h4(a0, a1, a2, a3);
}

void launch_hc_pre_mix_wht128_h16_batched(const __half* xn_h16, const __half* gate_h16, float* mixed, __half* mixed_h16, int M, int hc, int n_embd, cudaStream_t stream) {
    int n_chunks = n_embd >> 7;
    dim3 grid((n_chunks + 7) >> 3, M);
    hc_pre_mix_wht128_h16_batched_kernel<false><<<grid, 256, 0, stream>>>(xn_h16, gate_h16, mixed, mixed_h16, M, hc, n_embd);
}
void launch_hc_pre_mix_wht128_h16_from_wht(const __half* xn_wht_h16, const __half* gate_h16, float* mixed, __half* mixed_h16, int M, int hc, int n_embd, cudaStream_t stream) {
    int n_chunks = n_embd >> 7;
    dim3 grid((n_chunks + 7) >> 3, M);
    hc_pre_mix_wht128_h16_batched_kernel<true><<<grid, 256, 0, stream>>>(xn_wht_h16, gate_h16, mixed, mixed_h16, M, hc, n_embd);
}

// 超融合 HC Up (N=8192, K=256) + Pre-Mix (d_b_gate_hc への 81 回×160KB 読み書きを完全消去！)
template<int BM, bool EXACT>
__global__ void hc_up_pre_mix_batched_h16_kernel(
    const BlockQ4H64* __restrict__ W_up, // [4 * 2048, 256] (4 blocks/row)
    const __half* __restrict__ lo_h16,   // [M, 256]
    const float* __restrict__ xn,        // [M, 4, 2048]
    float* __restrict__ mixed,           // [M, 2048]
    int M, int n_embd) {
    int warp_id = threadIdx.x >> 5; // 0..7
    int lane    = threadIdx.x & 31;
    int i       = blockIdx.x * 8 + warp_id; // 0..2047
    int m_base  = blockIdx.y * BM;
    if (i >= n_embd || m_base >= M) return;

    int grp = lane >> 3; // 0..3 (K=256 -> 4 blocks, 1 回だけ!)
    int sub = lane & 7;  // 0..7
    int k8  = (grp << 3) + sub; // 0..31

    // lo_h16[m_base..m_base+BM-1] をレジスタに 1 回だけロード (c=0..3 で 4 回使い回し！)
    uint4 x_reg[BM];
    const uint4* X8 = reinterpret_cast<const uint4*>(lo_h16);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (EXACT || gm < M) x_reg[m] = __ldg(X8 + (size_t)gm * 32 + k8);
    }

    float mix_acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mix_acc[m] = 0.0f;
    uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * n_embd + i;
        const BlockQ4H64* blk = W_up + (size_t)row * 4 + grp;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);

        __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
        __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
        __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
        __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) {
                const __half2* x2 = reinterpret_cast<const __half2*>(&x_reg[m]);
                __half2 s = __hmul2(h01, x2[0]);
                s = __hfma2(h23, x2[1], s);
                s = __hfma2(h45, x2[2], s);
                s = __hfma2(h67, x2[3], s);
                float g = d * (__half2float(s.x) + __half2float(s.y));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) g += __shfl_down_sync(0xffffffff, g, off);
                if (lane == 0) {
                    float xv = xn[((size_t)gm * 4 + c) * n_embd + i];
                    mix_acc[m] += xv / (1.0f + expf(-g));
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) mixed[(size_t)gm * n_embd + i] = mix_acc[m] * 0.25f;
        }
    }
}

void launch_hc_up_pre_mix_batched_h16(const void* W_up, const __half* lo_h16, const float* xn, float* mixed, __half* mixed_h16, int M, int n_embd, cudaStream_t stream) {
    const BlockQ4H64* wptr = reinterpret_cast<const BlockQ4H64*>(W_up);
    int blocks = (n_embd + 7) / 8;
    if (M == 1)      hc_up_pre_mix_batched_h16_kernel<1, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M == 2) hc_up_pre_mix_batched_h16_kernel<2, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M == 3) hc_up_pre_mix_batched_h16_kernel<3, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M == 4) hc_up_pre_mix_batched_h16_kernel<4, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M < 4)  hc_up_pre_mix_batched_h16_kernel<4, false><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M == 5) hc_up_pre_mix_batched_h16_kernel<5, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M == 6 && exact67_on()) hc_up_pre_mix_batched_h16_kernel<6, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if (M == 7 && exact67_on()) hc_up_pre_mix_batched_h16_kernel<7, true><<<dim3(blocks, 1), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else if ((M & 7) == 0) hc_up_pre_mix_batched_h16_kernel<8, true><<<dim3(blocks, M >> 3), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    else             hc_up_pre_mix_batched_h16_kernel<8, false><<<dim3(blocks, (M + 7) >> 3), 256, 0, stream>>>(wptr, lo_h16, xn, mixed, M, n_embd);
    launch_fwht_128_h16(mixed, mixed_h16, M, n_embd, stream);
}

// ---- M=1 HC 1 回分の融合カーネル: down (N=260/256, K=8192) → SiLU+WHT → up+pre-mix (2048) → WHT-128 (FP16) ----
// 常駐数ぶんのブロックが down の行を分担 → 待ち合わせ → 各ブロックが lo の SiLU+WHT を共有メモリで計算 → up の行を分担
// → 最後に終わったブロックが mixed に WHT をかけて mixed_h16 へ。各段の計算は既存カーネル (BM=1) と同じ順序でビット一致。
__device__ unsigned int g_hc_fuse_arrive;
__device__ unsigned int g_hc_fuse_done;

__global__ void __launch_bounds__(256, 4) hc_m1_fused_kernel(
    const BlockQ4H64* __restrict__ W_dn, const __half* __restrict__ X_h16, float* __restrict__ Y, int N, int K, float scale_out,
    const BlockQ4H64* __restrict__ W_up, const float* __restrict__ xn, float* __restrict__ mixed, __half* __restrict__ mixed_h16, int n_embd) {
    const int G = gridDim.x;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, grp = lane >> 3, sub = lane & 7;
    __shared__ float smem[8];
    __shared__ __align__(16) __half s_lo[256];

    // ---- A: down (gemm_q4h64_batched_h16_wide_k_kernel<1,true> と同じ) ----
    {
        int n_blocks = K >> 6;
        const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
        uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);
        for (int row = blockIdx.x; row < N; row += G) {
            const BlockQ4H64* row_ptr = W_dn + (size_t)row * n_blocks;
            float acc = 0.0f;
            #pragma unroll 2
            for (int b = warp_id * 4 + grp; b < n_blocks; b += 32) {
                const BlockQ4H64* blk = row_ptr + b;
                float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
                const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
                uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
                __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
                __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
                __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
                __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);
                uint4 raw = __ldg(X8 + (b << 3) + sub);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                __half2 sv = __hmul2(h01, x2[0]);
                sv = __hfma2(h23, x2[1], sv);
                sv = __hfma2(h45, x2[2], sv);
                sv = __hfma2(h67, x2[3], sv);
                acc += d * (__half2float(sv.x) + __half2float(sv.y));
            }
            float v = acc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[warp_id] = v;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += smem[w];
                Y[row] = tot * scale_out;
            }
            __syncthreads();
        }
    }
    // ---- 待ち合わせ ----
    if (tid == 0) {
        __threadfence();
        atomicAdd(&g_hc_fuse_arrive, 1u);
        while (atomicAdd(&g_hc_fuse_arrive, 0u) < (unsigned)G) { __nanosleep(32); }
        __threadfence();
    }
    __syncthreads();
    // ---- B: lo = WHT(SiLU(Y[0..255])) を各ブロックの共有メモリへ (FUSE_SILU と同じ) ----
    if (tid < 64) {
        int w = tid >> 5, ln = tid & 31;
        float4 av = __ldcg(reinterpret_cast<const float4*>(Y + w * 128) + ln);
        float v0 = av.x / (1.0f + expf(-av.x));
        float v1 = av.y / (1.0f + expf(-av.y));
        float v2 = av.z / (1.0f + expf(-av.z));
        float v3 = av.w / (1.0f + expf(-av.w));
        wht128_warp_b(v0, v1, v2, v3, ln);
        reinterpret_cast<uint2*>(s_lo + w * 128)[ln] = pack_f4_to_h4(v0, v1, v2, v3);
    }
    __syncthreads();
    // ---- C: up + pre-mix (hc_up_pre_mix_batched_h16_kernel<1,true> と同じ) ----
    {
        int k8 = (grp << 3) + sub;
        uint4 x_reg = reinterpret_cast<const uint4*>(s_lo)[k8];
        uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);
        for (int it = blockIdx.x; it < (n_embd >> 3); it += G) {
            int i = it * 8 + warp_id;
            float mix_acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int row = c * n_embd + i;
                const BlockQ4H64* blk = W_up + (size_t)row * 4 + grp;
                float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
                const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
                uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
                __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
                __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
                __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
                __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);
                const __half2* x2 = reinterpret_cast<const __half2*>(&x_reg);
                __half2 sv = __hmul2(h01, x2[0]);
                sv = __hfma2(h23, x2[1], sv);
                sv = __hfma2(h45, x2[2], sv);
                sv = __hfma2(h67, x2[3], sv);
                float g = d * (__half2float(sv.x) + __half2float(sv.y));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) g += __shfl_down_sync(0xffffffff, g, off);
                if (lane == 0) {
                    float xv = xn[(size_t)c * n_embd + i];
                    mix_acc += xv / (1.0f + expf(-g));
                }
            }
            if (lane == 0) mixed[i] = mix_acc * 0.25f;
        }
    }
    // ---- D: 最後に終わったブロックが mixed に WHT-128 → FP16 (fwht_128_warp_h16_kernel と同じ) ----
    __shared__ bool s_last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        unsigned prev = atomicAdd(&g_hc_fuse_done, 1u);
        s_last = (prev == (unsigned)G - 1);
    }
    __syncthreads();
    if (s_last) {
        __threadfence();
        for (int ch = warp_id; ch < (n_embd >> 7); ch += 8) {
            int idx4 = (ch << 5) + lane;
            float4 xv = __ldcg(reinterpret_cast<const float4*>(mixed) + idx4);
            wht128_warp_b(xv.x, xv.y, xv.z, xv.w, lane);
            reinterpret_cast<uint2*>(mixed_h16)[idx4] = pack_f4_to_h4(xv.x, xv.y, xv.z, xv.w);
        }
        if (tid == 0) { g_hc_fuse_arrive = 0; g_hc_fuse_done = 0; }
    }
}

static int hc_m1_fused_grid() {
    static int G = 0;
    if (G == 0) {
        int dev = 0, n_sm = 0, occ = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_m1_fused_kernel, 256, 0);
        G = n_sm * occ;
        if (G > 256) G = 256;
        if (const char* e = std::getenv("PIPE2_HC_FUSE_G")) { int g = atoi(e); if (g > 0 && g < G) G = g; }
    }
    return G;
}

// 1 ブロック 2 行 / 2 反復までの作りなので、常駐ブロック数が足りない (N=260, 2048/8=256 → 130 未満) ときは使わない
static bool hc_v2_on(); static bool hc_v2_cond(int N, int n_embd);
bool hc_m1_fused_ok() { return (hc_v2_on() && hc_v2_cond(260, 2048)) || hc_m1_fused_grid() >= 130; }

void launch_hc_m1_fused(const void* W_dn, const __half* X_h16, float* Y, int N, int K, float scale,
                        const void* W_up, const float* xn, float* mixed, __half* mixed_h16, int n_embd, cudaStream_t stream);
static void launch_hc_m1_fused_v2_raw(const void*, const __half*, float*, int, int, float, const void*, const float*, float*, __half*, int, cudaStream_t);
static bool hc_v2_on(); static bool hc_v2_cond(int N, int n_embd);
void launch_hc_m1_fused(const void* W_dn, const __half* X_h16, float* Y, int N, int K, float scale,
                        const void* W_up, const float* xn, float* mixed, __half* mixed_h16, int n_embd, cudaStream_t stream) {
    if (hc_v2_on() && hc_v2_cond(N, n_embd)) { launch_hc_m1_fused_v2_raw(W_dn, X_h16, Y, N, K, scale, W_up, xn, mixed, mixed_h16, n_embd, stream); return; }
    int G = hc_m1_fused_grid();
    hc_m1_fused_kernel<<<G, 256, 0, stream>>>(reinterpret_cast<const BlockQ4H64*>(W_dn), X_h16, Y, N, K, scale,
                                              reinterpret_cast<const BlockQ4H64*>(W_up), xn, mixed, mixed_h16, n_embd);
}

// ---- HC 融合 V2 (PIPE2_HC_FUSE_V2=1、2026-12-13、既定オフ) ----
// V1 と同じ演算順序でビット一致を保ったまま、(1) down は 1 ブロックが 2 行を同じループで読む (同期 1 組)、
// (2) up は c=0..3 の 4 本の縮約を交互に進める、(3) 最後の 1 ブロックが 16 チャンク全部に WHT をかける代わりに、
// チャンク (128 要素 = up の 16 反復) ごとの到着カウンタで、最後に書いたブロックがそのチャンクだけ WHT する。
// カウンタは V1 と別。g_v2_chunk はそのチャンクの WHT 担当が 0 に戻し、arrive/done は最後に終わったブロックが 0 に戻す。
__device__ unsigned int g_hc_v2_arrive;
__device__ unsigned int g_hc_v2_done;
__device__ unsigned int g_hc_v2_chunk[64];

__global__ void __launch_bounds__(256, 4) hc_m1_fused_v2_kernel(
    const BlockQ4H64* __restrict__ W_dn, const __half* __restrict__ X_h16, float* __restrict__ Y, int N, int K, float scale_out,
    const BlockQ4H64* __restrict__ W_up, const float* __restrict__ xn, float* __restrict__ mixed, __half* __restrict__ mixed_h16, int n_embd) {
    const int G = gridDim.x;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, grp = lane >> 3, sub = lane & 7;
    __shared__ float smem[2][8];
    __shared__ __align__(16) __half s_lo[256];
    __shared__ unsigned s_chunk_last;

    // ---- A: down、2 行を同時に (各行の加算順は V1 と同じ) ----
    {
        int n_blocks = K >> 6;
        const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
        uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);
        for (int row0 = blockIdx.x; row0 < N; row0 += 2 * G) {
            int row1 = row0 + G;
            bool has1 = row1 < N;
            const BlockQ4H64* rp0 = W_dn + (size_t)row0 * n_blocks;
            const BlockQ4H64* rp1 = W_dn + (size_t)(has1 ? row1 : row0) * n_blocks;
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 2
            for (int b = warp_id * 4 + grp; b < n_blocks; b += 32) {
                uint4 raw = __ldg(X8 + (b << 3) + sub);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                const BlockQ4H64* bk0 = rp0 + b; const BlockQ4H64* bk1 = rp1 + b;
                float d0 = __half2float(__ushort_as_half(__ldg(&bk0->d_fp16)));
                float d1 = __half2float(__ushort_as_half(__ldg(&bk1->d_fp16)));
                const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bk0->qs + (sub << 2));
                const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bk1->qs + (sub << 2));
                uint32_t a4 = (uint32_t)__ldg(q0) | ((uint32_t)__ldg(q0 + 1) << 16);
                uint32_t b4 = (uint32_t)__ldg(q1) | ((uint32_t)__ldg(q1 + 1) << 16);
                __half2 sv0 = __hmul2(q4_byte_to_h2_shfl((a4      ) & 0xFFu, lut4_h), x2[0]);
                __half2 sv1 = __hmul2(q4_byte_to_h2_shfl((b4      ) & 0xFFu, lut4_h), x2[0]);
                sv0 = __hfma2(q4_byte_to_h2_shfl((a4 >>  8) & 0xFFu, lut4_h), x2[1], sv0);
                sv1 = __hfma2(q4_byte_to_h2_shfl((b4 >>  8) & 0xFFu, lut4_h), x2[1], sv1);
                sv0 = __hfma2(q4_byte_to_h2_shfl((a4 >> 16) & 0xFFu, lut4_h), x2[2], sv0);
                sv1 = __hfma2(q4_byte_to_h2_shfl((b4 >> 16) & 0xFFu, lut4_h), x2[2], sv1);
                sv0 = __hfma2(q4_byte_to_h2_shfl((a4 >> 24),         lut4_h), x2[3], sv0);
                sv1 = __hfma2(q4_byte_to_h2_shfl((b4 >> 24),         lut4_h), x2[3], sv1);
                acc0 += d0 * (__half2float(sv0.x) + __half2float(sv0.y));
                acc1 += d1 * (__half2float(sv1.x) + __half2float(sv1.y));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc0 += __shfl_down_sync(0xffffffff, acc0, off);
                acc1 += __shfl_down_sync(0xffffffff, acc1, off);
            }
            if (lane == 0) { smem[0][warp_id] = acc0; smem[1][warp_id] = acc1; }
            __syncthreads();
            if (tid < 2 && (tid == 0 || has1)) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += smem[tid][w];
                Y[tid == 0 ? row0 : row1] = tot * scale_out;
            }
            __syncthreads();
        }
    }
    // ---- 待ち合わせ (全ブロック常駐が前提。launch 側で V2 自身の常駐数から G を決める) ----
    if (tid == 0) {
        __threadfence();
        atomicAdd(&g_hc_v2_arrive, 1u);
        while (atomicAdd(&g_hc_v2_arrive, 0u) < (unsigned)G) { __nanosleep(32); }
        __threadfence();
    }
    __syncthreads();
    // ---- B: lo = WHT(SiLU(Y)) (V1 と同じ) ----
    if (tid < 64) {
        int w = tid >> 5, ln = tid & 31;
        float4 av = __ldcg(reinterpret_cast<const float4*>(Y + w * 128) + ln);
        float v0 = av.x / (1.0f + expf(-av.x));
        float v1 = av.y / (1.0f + expf(-av.y));
        float v2 = av.z / (1.0f + expf(-av.z));
        float v3 = av.w / (1.0f + expf(-av.w));
        wht128_warp_b(v0, v1, v2, v3, ln);
        reinterpret_cast<uint2*>(s_lo + w * 128)[ln] = pack_f4_to_h4(v0, v1, v2, v3);
    }
    __syncthreads();
    // ---- C: up + pre-mix、4 本の縮約を交互に。反復ごとにチャンク到着を数え、最後のブロックがそのチャンクを WHT ----
    {
        int k8 = (grp << 3) + sub;
        uint4 x_reg = reinterpret_cast<const uint4*>(s_lo)[k8];
        const __half2* x2 = reinterpret_cast<const __half2*>(&x_reg);
        uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);
        for (int it = blockIdx.x; it < (n_embd >> 3); it += G) {
            int i = it * 8 + warp_id;
            float g[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const BlockQ4H64* blk = W_up + (size_t)(c * n_embd + i) * 4 + grp;
                float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
                const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
                uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
                __half2 sv = __hmul2(q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h), x2[0]);
                sv = __hfma2(q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h), x2[1], sv);
                sv = __hfma2(q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h), x2[2], sv);
                sv = __hfma2(q4_byte_to_h2_shfl((q4 >> 24),         lut4_h), x2[3], sv);
                g[c] = d * (__half2float(sv.x) + __half2float(sv.y));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) g[c] += __shfl_down_sync(0xffffffff, g[c], off);
            }
            if (lane == 0) {
                float mix_acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) { float xv = xn[(size_t)c * n_embd + i]; mix_acc += xv / (1.0f + expf(-g[c])); }
                mixed[i] = mix_acc * 0.25f;
                __threadfence();     // 書いた warp 自身が可視化してからチャンク到着を数える
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                unsigned prev = atomicAdd(&g_hc_v2_chunk[it >> 4], 1u);
                s_chunk_last = (prev == 15u);
            }
            __syncthreads();
            if (s_chunk_last) {      // チャンク (it>>4) の 128 要素がそろった → warp 0 が WHT-128 → FP16 (fwht_128_warp_h16_kernel と同じ)
                if (warp_id == 0) {
                    __threadfence();
                    int idx4 = ((it >> 4) << 5) + lane;
                    float4 xv = __ldcg(reinterpret_cast<const float4*>(mixed) + idx4);
                    wht128_warp_b(xv.x, xv.y, xv.z, xv.w, lane);
                    reinterpret_cast<uint2*>(mixed_h16)[idx4] = pack_f4_to_h4(xv.x, xv.y, xv.z, xv.w);
                    if (lane == 0) g_hc_v2_chunk[it >> 4] = 0;
                }
            }
        }
    }
    // ---- 後始末: 最後に終わったブロックが arrive/done を戻す (全ブロックが待ち合わせを抜けた後なので安全) ----
    if (tid == 0) {
        __threadfence();
        unsigned prev = atomicAdd(&g_hc_v2_done, 1u);
        if (prev == (unsigned)G - 1) { g_hc_v2_arrive = 0; g_hc_v2_done = 0; __threadfence(); }
    }
}

struct HcV2Info { int regs, spill, occ, n_sm, grid; };
static HcV2Info hc_v2_info() {       // V2 自身の属性・常駐数で決める (V1 の値は使わない)
    static HcV2Info I = {-1, -1, 0, 0, 0};
    if (I.regs < 0) {
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&I.n_sm, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncAttributes fa{}; cudaFuncGetAttributes(&fa, hc_m1_fused_v2_kernel);
        I.regs = fa.numRegs; I.spill = (int)fa.localSizeBytes;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&I.occ, hc_m1_fused_v2_kernel, 256, 0);
        I.grid = I.n_sm * I.occ;
        if (I.grid > 256) I.grid = 256;
        if (const char* e = std::getenv("PIPE2_HC_FUSE_G")) { int g = atoi(e); if (g > 0 && g < I.grid) I.grid = g; }
    }
    return I;
}
// 条件: 全ブロック同時常駐 (grid = SM 数 × 常駐数)、down 2 行/ブロックで N を覆う (2G >= N)、up のチャンク数 <= 64、spill なし
static bool hc_v2_cond(int N, int n_embd) {
    HcV2Info I = hc_v2_info();
    return I.spill == 0 && I.grid >= 1 && 2 * I.grid >= N && (n_embd >> 7) <= 64 && (n_embd & 127) == 0;
}
static bool hc_v2_on() {
    static const bool on = std::getenv("PIPE2_HC_FUSE_V2") && atoi(std::getenv("PIPE2_HC_FUSE_V2")) != 0;
    return on;
}
static void launch_hc_m1_fused_v2_raw(const void* W_dn, const __half* X_h16, float* Y, int N, int K, float scale,
                                      const void* W_up, const float* xn, float* mixed, __half* mixed_h16, int n_embd, cudaStream_t stream) {
    hc_m1_fused_v2_kernel<<<hc_v2_info().grid, 256, 0, stream>>>(reinterpret_cast<const BlockQ4H64*>(W_dn), X_h16, Y, N, K, scale,
                                                                 reinterpret_cast<const BlockQ4H64*>(W_up), xn, mixed, mixed_h16, n_embd);
}

// ---- Q8H_G64 (64 値ごとに fp16 スケール + int8、Hadamard 回転済み) の batched GEMV: DFlash2 draft の高精度版用 ----
struct BlockQ8H64 { uint16_t d_fp16; int8_t qs[64]; };
static_assert(sizeof(BlockQ8H64) == 66, "BlockQ8H64 size");

template<int BM>
__global__ void gemm_q8h64_batched_h16_kernel(const BlockQ8H64* __restrict__ W, const __half* __restrict__ X_h16,
                                              float* __restrict__ Y, int M, int N, int K, float scale_out) {
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id, m_base = blockIdx.y * BM;
    if (row >= N || m_base >= M) return;
    int grp = lane >> 3, sub = lane & 7;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    int n_blocks = K >> 6;
    const BlockQ8H64* row_ptr = W + (size_t)row * n_blocks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int k8_stride = K >> 3;
    #pragma unroll 2
    for (int b = grp; b < n_blocks; b += 4) {
        const BlockQ8H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 3));
        __half2 w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t u = __ldg(qp + i);
            w[i] = __halves2half2(__int2half_rn((int)(int8_t)(u & 0xFF)), __int2half_rn((int)(int8_t)(u >> 8)));
        }
        int k8 = (b << 3) + sub;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (gm < M) {
                uint4 raw = __ldg(X8 + (size_t)gm * k8_stride + k8);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                // int8 x fp16 は fp16 累積だと桁あふれしうるので FP32 で
                float sacc = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { float2 wf = __half22float2(w[i]), xf = __half22float2(x2[i]); sacc += wf.x * xf.x + wf.y * xf.y; }
                acc[m] += d * sacc;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (gm < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) Y[(size_t)gm * N + row] = v * scale_out;
        }
    }
}

void launch_gemm_q8h64_batched_h16(const void* W, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    const BlockQ8H64* w = reinterpret_cast<const BlockQ8H64*>(W);
    int blocks = (N + 7) / 8;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mm = M - m0 < 8 ? M - m0 : 8;
        const __half* x = X_h16 + (size_t)m0 * K; float* y = Y + (size_t)m0 * N;
        if (mm == 1)      gemm_q8h64_batched_h16_kernel<1><<<dim3(blocks, 1), 256, 0, stream>>>(w, x, y, mm, N, K, scale);
        else if (mm <= 4) gemm_q8h64_batched_h16_kernel<4><<<dim3(blocks, 1), 256, 0, stream>>>(w, x, y, mm, N, K, scale);
        else              gemm_q8h64_batched_h16_kernel<8><<<dim3(blocks, 1), 256, 0, stream>>>(w, x, y, mm, N, K, scale);
    }
}

void launch_grouped_rms_norm_batched(const float* x, const float* w, float* out, int M, int hc, int n_embd, float eps, cudaStream_t stream) {
    dim3 grid(hc, M);
    grouped_rms_norm_batched_kernel<<<grid, 256, 0, stream>>>(x, w, out, M, hc, n_embd, eps);
}

__global__ void hc_pre_mix_batched_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int M, int hc, int n_embd) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.0f;
    size_t base = (size_t)m * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        size_t idx = base + (size_t)c * n_embd + i;
        acc += xn[idx] / (1.0f + expf(-gate[idx]));
    }
    mixed[(size_t)m * n_embd + i] = acc / (float)hc;
}

void launch_hc_pre_mix_batched(const float* xn, const float* gate, float* mixed, int M, int hc, int n_embd, cudaStream_t stream) {
    dim3 grid((n_embd + 255) / 256, M);
    hc_pre_mix_batched_kernel<<<grid, 256, 0, stream>>>(xn, gate, mixed, M, hc, n_embd);
}

template<bool LO_H16>
__global__ void hc_post_combine_batched_kernel(float* __restrict__ res, const float* __restrict__ block_out, const void* __restrict__ lo_inj, int M, int hc, int n_embd, int lo_inj_stride) {
    int m = blockIdx.y;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int stride4 = n_embd >> 2;
    if (i4 >= stride4) return;
    float4 b = reinterpret_cast<const float4*>(block_out)[(size_t)m * stride4 + i4];
    float4* res4 = reinterpret_cast<float4*>(res);
    size_t base4 = (size_t)m * hc * stride4 + i4;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            float inj_v = LO_H16 ? __half2float(__ldg(reinterpret_cast<const __half*>(lo_inj) + (size_t)m * lo_inj_stride + 256 + c))
                                 : __ldg(reinterpret_cast<const float*>(lo_inj) + (size_t)m * lo_inj_stride + 256 + c);
            float w = 2.0f / (1.0f + expf(-inj_v));
            size_t off = base4 + (size_t)c * stride4;
            float4 r = res4[off];
            res4[off] = make_float4(r.x + b.x * w, r.y + b.y * w, r.z + b.z * w, r.w + b.w * w);
        }
    }
}

void launch_hc_post_combine_batched(float* res, const float* block_out, const void* lo_inj, int M, int hc, int n_embd, int lo_inj_stride, cudaStream_t stream, bool lo_inj_h16) {
    int stride4 = n_embd >> 2;
    dim3 grid((stride4 + 255) / 256, M);
    if (lo_inj_h16) hc_post_combine_batched_kernel<true><<<grid, 256, 0, stream>>>(res, block_out, lo_inj, M, hc, n_embd, lo_inj_stride);
    else            hc_post_combine_batched_kernel<false><<<grid, 256, 0, stream>>>(res, block_out, lo_inj, M, hc, n_embd, lo_inj_stride);
}

// lo_inj [M, 260] の先頭 256 要素を SiLU + WHT-128 ワープバタフライ -> FP16 出力! (float / __half 両対応!)
template<bool LO_H16>
__global__ void hc_lo_silu_fwht_batched_kernel(const void* __restrict__ lo_inj, __half* __restrict__ lo_h16, int M, int lo_inj_stride) {
    int m = blockIdx.x;
    if (m >= M) return;
    int warp_id = threadIdx.x >> 5; // 0..1 (2 chunks of 128 = 256)
    int lane    = threadIdx.x & 31;
    uint2* dst4 = reinterpret_cast<uint2*>(lo_h16 + (size_t)m * 256 + warp_id * 128);
    float4 av;
    if constexpr (LO_H16) {
        const __half* src = reinterpret_cast<const __half*>(lo_inj) + (size_t)m * lo_inj_stride + warp_id * 128 + (lane << 2);
        av = make_float4(__half2float(src[0]), __half2float(src[1]), __half2float(src[2]), __half2float(src[3]));
    } else {
        const float4* src4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(lo_inj) + (size_t)m * lo_inj_stride + warp_id * 128);
        av = src4[lane];
    }
    float v0 = av.x / (1.0f + expf(-av.x));
    float v1 = av.y / (1.0f + expf(-av.y));
    float v2 = av.z / (1.0f + expf(-av.z));
    float v3 = av.w / (1.0f + expf(-av.w));
    wht128_warp_b(v0, v1, v2, v3, lane);
    dst4[lane] = pack_f4_to_h4(v0, v1, v2, v3);
}

void launch_hc_lo_silu_fwht_batched(const void* lo_inj, __half* lo_h16, int M, int lo_inj_stride, cudaStream_t stream, bool lo_inj_h16) {
    if (lo_inj_h16) hc_lo_silu_fwht_batched_kernel<true><<<M, 64, 0, stream>>>(lo_inj, lo_h16, M, lo_inj_stride);
    else            hc_lo_silu_fwht_batched_kernel<false><<<M, 64, 0, stream>>>(lo_inj, lo_h16, M, lo_inj_stride);
}

// --- 4. GDN Batched Step (1回の ssm_state 読み書きで M トークン連続更新！) ---
// M >= 32 用: 2D 全並列 Conv1D + SiLU (32 x M = 32,768 blocks 完全並列! float / __half 両対応!)
template<typename QkvzT>
__global__ void gdn_conv_silu_2d_kernel(
    const QkvzT* __restrict__ qkvz,       // [M, 12288]
    const float* __restrict__ conv_w,     // [8192, 4]
    const float* __restrict__ conv_state, // [8192, 3] (read-only)
    float*       __restrict__ qkv_out,    // [M, 8192]
    int M) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int m  = blockIdx.y;
    if (ch >= 8192 || m >= M) return;
    const float* w = conv_w + ch * 4;
    const float* st = conv_state + ch * 3;
    float x0 = (m >= 3) ? (float)__ldg(qkvz + (size_t)(m - 3) * 12288 + ch) : __ldg(st + m);
    float x1 = (m >= 2) ? (float)__ldg(qkvz + (size_t)(m - 2) * 12288 + ch) : __ldg(st + m + 1);
    float x2 = (m >= 1) ? (float)__ldg(qkvz + (size_t)(m - 1) * 12288 + ch) : __ldg(st + 2);
    float x3 = (float)__ldg(qkvz + (size_t)m * 12288 + ch);
    float y = __ldg(w) * x0 + __ldg(w + 1) * x1 + __ldg(w + 2) * x2 + __ldg(w + 3) * x3;
    qkv_out[(size_t)m * 8192 + ch] = y / (1.0f + expf(-y));
}

template<typename QkvzT>
__global__ void gdn_conv_state_update_kernel(
    const QkvzT* __restrict__ qkvz,
    float* __restrict__ conv_state,
    int M) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192) return;
    float* st = conv_state + ch * 3;
    st[0] = (float)qkvz[(size_t)(M - 3) * 12288 + ch];
    st[1] = (float)qkvz[(size_t)(M - 2) * 12288 + ch];
    st[2] = (float)qkvz[(size_t)(M - 1) * 12288 + ch];
}

__global__ void gdn_conv_silu_batched_kernel(
    const float* __restrict__ qkvz, // [M, 12288]
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state, // [8192, 3]
    float* __restrict__ qkv_out,    // [M, 8192]
    int M,
    float* __restrict__ conv_state_out = nullptr) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192) return;
    const float* st_in = conv_state + ch * 3;
    float* st_out = (conv_state_out ? conv_state_out : conv_state) + ch * 3;
    const float* w = conv_w + ch * 4;
    float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int m = 0; m < M; ++m) {
        float x_cur = qkvz[(size_t)m * 12288 + ch];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_cur;
        s0 = s1; s1 = s2; s2 = x_cur;
        qkv_out[(size_t)m * 8192 + ch] = y / (1.0f + expf(-y));
    }
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
}

__global__ void gdn_deltanet_batched_kernel(
    const float* __restrict__ qkv_conv, // [M, 8192]
    const float* __restrict__ qkvz,     // [M, 12288] (z at +8192)
    const float* __restrict__ ba,       // [M, 64]
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state,      // [32, 128, 128]
    float* __restrict__ out_normed,     // [M, 4096]
    int M, float eps,
    float* __restrict__ ssm_state_out = nullptr) {
    constexpr int D = 128;
    int vh = blockIdx.x;
    int kh = vh & 15;
    int tid = threadIdx.x; // 0..511
    int j = tid & 127;
    int q = tid >> 7;
    int i_start = q * 32;

    __shared__ float sq_vec[D], sk_vec[D], sv_vec[D], s_out[D], s_part[4][D];
    __shared__ float s_g, s_beta;

    float* S_head = ssm_state + (size_t)vh * (D * D);
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = S_head[(i_start + r) * D + j];

    for (int m = 0; m < M; ++m) {
        const float* qc = qkv_conv + (size_t)m * 8192;
        const float* z_ptr = qkvz + (size_t)m * 12288 + 8192;
        const float* ba_m = ba + (size_t)m * 64;

        if (tid < D) {
            sq_vec[tid] = qc[kh * D + tid];
            sk_vec[tid] = qc[2048 + kh * D + tid];
            sv_vec[tid] = qc[4096 + vh * D + tid];
        }
        if (tid == 0) {
            s_beta = 1.0f / (1.0f + expf(-ba_m[vh]));
            float ab = ba_m[32 + vh] + ssm_dt[vh];
            float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
            s_g = expf(sp * ssm_a[vh]);
        }
        __syncthreads();

        {
            float q2 = (tid < D) ? (sq_vec[tid] * sq_vec[tid]) : 0.0f;
            float k2 = (tid < D) ? (sk_vec[tid] * sk_vec[tid]) : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q2 += __shfl_down_sync(0xffffffff, q2, off);
                k2 += __shfl_down_sync(0xffffffff, k2, off);
            }
            __shared__ float wq[4], wk[4], inv_q, inv_k;
            if (tid < D && (tid & 31) == 0) { wq[tid >> 5] = q2; wk[tid >> 5] = k2; }
            __syncthreads();
            if (tid == 0) {
                inv_q = rsqrtf(wq[0]+wq[1]+wq[2]+wq[3] + eps) * rsqrtf((float)D);
                inv_k = rsqrtf(wk[0]+wk[1]+wk[2]+wk[3] + eps);
            }
            __syncthreads();
            if (tid < D) { sq_vec[tid] *= inv_q; sk_vec[tid] *= inv_k; }
        }
        __syncthreads();

        float g = s_g, beta = s_beta;
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float sv = s_reg[r] * g;
            s_reg[r] = sv;
            kv_part += sv * sk_vec[i_start + r];
        }
        s_part[q][j] = kv_part;
        __syncthreads();
        if (q == 0) s_part[0][j] = beta * (sv_vec[j] - (s_part[0][j]+s_part[1][j]+s_part[2][j]+s_part[3][j]));
        __syncthreads();
        float delta_j = s_part[0][j];

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float sv = s_reg[r] + sk_vec[i_start + r] * delta_j;
            s_reg[r] = sv;
            out_part += sv * sq_vec[i_start + r];
        }
        s_part[q][j] = out_part;
        __syncthreads();
        if (q == 0) s_out[j] = s_part[0][j]+s_part[1][j]+s_part[2][j]+s_part[3][j];
        __syncthreads();

        {
            float v = (tid < D) ? s_out[tid] : 0.0f;
            float v2 = v * v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
            __shared__ float wn[4], inv_n;
            if (tid < D && (tid & 31) == 0) wn[tid >> 5] = v2;
            __syncthreads();
            if (tid == 0) inv_n = rsqrtf((wn[0]+wn[1]+wn[2]+wn[3]) / (float)D + eps);
            __syncthreads();
            if (tid < D) {
                float gate = 1.0f / (1.0f + expf(-z_ptr[vh * D + tid]));
                out_normed[(size_t)m * 4096 + vh * D + tid] = v * inv_n * ssm_norm[tid] * gate;
            }
        }
        __syncthreads();
    }

    // 最後に 1 回だけ S_out を書き戻す！(ssm_state_out 指定時は入力 ssm_state を無傷に保持)
    float* S_out = (ssm_state_out ? ssm_state_out : ssm_state) + (size_t)vh * (D * D);
    #pragma unroll
    for (int r = 0; r < 32; ++r) S_out[(i_start + r) * D + j] = s_reg[r];
}

// --- 4b. Prefill 専用 (M >= 32): 同期ゼロ・4倍並列 DeltaNet (128 blocks, __syncthreads 307K -> 0回!) ---
__global__ void gdn_prep_qk_norm_kernel(float* __restrict__ qkv_conv, int M, float eps) {
    // grid=(32, M): blockIdx.x 0..15 -> Q (0..2047, scale * rsqrt(128)), 16..31 -> K (2048..4095)
    int m = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    float* ptr = qkv_conv + (size_t)m * 8192 + h * 128;
    float v = ptr[tid];
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float ws[4], inv;
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = ws[0] + ws[1] + ws[2] + ws[3];
        inv = rsqrtf(tot + eps) * ((h < 16) ? 0.08838834764831845f : 1.0f); // 1/sqrt(128)
    }
    __syncthreads();
    ptr[tid] = v * inv;
}

__global__ void gdn_deltanet_syncfree_kernel(
    const float* __restrict__ qkv_conv, // [M, 8192] (q,k は正規化済み!)
    const float* __restrict__ ba,       // [M, 64]
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    float*       __restrict__ ssm_state,// [32, 128, 128]
    float*       __restrict__ out_raw,  // [M, 4096]
    int M) {
    // grid=(32 heads, 4 col-blocks), block=128 (32 cols x 4 threads/col) -> __syncthreads() 完全ゼロ!
    constexpr int D = 128;
    int vh = blockIdx.x;               // 0..31
    int kh = vh & 15;                  // 0..15
    int tid = threadIdx.x;             // 0..127
    int j = blockIdx.y * 32 + (tid >> 2); // 0..127 (担当列)
    int sub = tid & 3;                 // 0..3 (列内 4分割, 隣接4レーン!)
    int i_start = sub * 32;

    float dt_h = __ldg(ssm_dt + vh);
    float a_h  = __ldg(ssm_a  + vh);

    float* S_head = ssm_state + (size_t)vh * (D * D);
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = S_head[(i_start + r) * D + j];

    for (int m = 0; m < M; ++m) {
        const float* qc = qkv_conv + (size_t)m * 8192;
        const float* q_ptr = qc + kh * D + i_start;
        const float* k_ptr = qc + 2048 + kh * D + i_start;
        float v_j = __ldg(qc + 4096 + vh * D + j);

        const float* ba_m = ba + (size_t)m * 64;
        float beta = 1.0f / (1.0f + expf(-__ldg(ba_m + vh)));
        float ab   = __ldg(ba_m + 32 + vh) + dt_h;
        float sp   = (ab > 20.0f) ? ab : log1pf(expf(ab));
        float g    = expf(sp * a_h);

        const float4* q4 = reinterpret_cast<const float4*>(q_ptr);
        const float4* k4 = reinterpret_cast<const float4*>(k_ptr);
        float4 kr[8];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r4 = 0; r4 < 8; ++r4) {
            float4 kv = __ldg(k4 + r4);
            kr[r4] = kv;
            int r = r4 * 4;
            s_reg[r + 0] *= g; s_reg[r + 1] *= g; s_reg[r + 2] *= g; s_reg[r + 3] *= g;
            kv_part += s_reg[r + 0] * kv.x + s_reg[r + 1] * kv.y + s_reg[r + 2] * kv.z + s_reg[r + 3] * kv.w;
        }
        kv_part += __shfl_xor_sync(0xffffffff, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffff, kv_part, 2);
        float delta_j = beta * (v_j - kv_part);

        float out_part = 0.0f;
        #pragma unroll
        for (int r4 = 0; r4 < 8; ++r4) {
            float4 qv = __ldg(q4 + r4);
            float4 kv = kr[r4];
            int r = r4 * 4;
            s_reg[r + 0] += kv.x * delta_j;
            s_reg[r + 1] += kv.y * delta_j;
            s_reg[r + 2] += kv.z * delta_j;
            s_reg[r + 3] += kv.w * delta_j;
            out_part += s_reg[r + 0] * qv.x + s_reg[r + 1] * qv.y + s_reg[r + 2] * qv.z + s_reg[r + 3] * qv.w;
        }
        out_part += __shfl_xor_sync(0xffffffff, out_part, 1);
        out_part += __shfl_xor_sync(0xffffffff, out_part, 2);
        if (sub == 0) out_raw[(size_t)m * 4096 + vh * D + j] = out_part;
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) S_head[(i_start + r) * D + j] = s_reg[r];
}

template<typename QkvzT>
__global__ void gdn_out_norm_gate_kernel(
    float* __restrict__ out_buf,        // [M, 4096] in-place
    const QkvzT* __restrict__ qkvz,     // [M, 12288] (z は +8192)
    const float* __restrict__ ssm_norm, // [128]
    int M, float eps) {
    int m = blockIdx.y;
    int vh = blockIdx.x; // 0..31
    int tid = threadIdx.x; // 0..127
    float* ptr = out_buf + (size_t)m * 4096 + vh * 128;
    float v = ptr[tid];
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float ws[4], inv;
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / 128.0f + eps);
    __syncthreads();
    float z = (float)__ldg(qkvz + (size_t)m * 12288 + 8192 + vh * 128 + tid);
    float gate = 1.0f / (1.0f + expf(-z));
    ptr[tid] = v * inv * __ldg(ssm_norm + tid) * gate;
}

// --- 4b'. 試作 (2026-12-13、PIPE2_GDN_FUSE_NORM=1、既定オフ): conv+SiLU と q/k の L2 正規化を 1 回の書き出しに融合 ---
// gdn_conv_silu_2d_kernel → gdn_prep_qk_norm_kernel と同じ式・同じ足し順 (ビット一致を狙う)。grid=(64, M)、block 128。
// blockIdx.x 0..15 = Q の head (scale 1/sqrt(128))、16..31 = K の head、32..63 = V (正規化なし)。qkv_conv の読み戻し 1 回分を省く。
template<typename QkvzT>
__global__ void gdn_conv_silu_qknorm_kernel(
    const QkvzT* __restrict__ qkvz, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ qkv_out, int M, float eps) {
    int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    int ch = h * 128 + tid;
    const float* w = conv_w + ch * 4;
    const float* st = conv_state + ch * 3;
    float x0 = (m >= 3) ? (float)__ldg(qkvz + (size_t)(m - 3) * 12288 + ch) : __ldg(st + m);
    float x1 = (m >= 2) ? (float)__ldg(qkvz + (size_t)(m - 2) * 12288 + ch) : __ldg(st + m + 1);
    float x2 = (m >= 1) ? (float)__ldg(qkvz + (size_t)(m - 1) * 12288 + ch) : __ldg(st + 2);
    float x3 = (float)__ldg(qkvz + (size_t)m * 12288 + ch);
    float y = __ldg(w) * x0 + __ldg(w + 1) * x1 + __ldg(w + 2) * x2 + __ldg(w + 3) * x3;
    float v = y / (1.0f + expf(-y));
    if (h < 32) {   // ブロック内で一様 (h はブロックごと)
        float sq = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        __shared__ float ws[4], inv;
        if ((tid & 31) == 0) ws[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = ws[0] + ws[1] + ws[2] + ws[3];
            inv = rsqrtf(tot + eps) * ((h < 16) ? 0.08838834764831845f : 1.0f);
        }
        __syncthreads();
        v = v * inv;
    }
    qkv_out[(size_t)m * 8192 + ch] = v;
}

// --- 4b''. 試作 (2026-12-13、PIPE2_GDN_FUSE_OUT=1、既定オフ、prefill だけ): out_norm_gate と WHT-128→FP16 を融合 ---
// gdn_out_norm_gate_kernel と同じ式・同じ足し順で正規化し、FP32 の書き戻しを省いて、fwht_128_warp_h16_kernel と同じ並び
// (lane が連続 4 要素) で warp 0 が WHT して FP16 を書く。FP32 の out_buf は更新しない (dbg_sum の gdn_mid は古い値になる)。
__half*& g_gdn_out_h16_host() { static __half* p = nullptr; return p; }
template<typename QkvzT>
__global__ void gdn_out_norm_gate_fwht_kernel(
    const float* __restrict__ out_buf, const QkvzT* __restrict__ qkvz, const float* __restrict__ ssm_norm,
    __half* __restrict__ y, int M, float eps) {
    int m = blockIdx.y, vh = blockIdx.x, tid = threadIdx.x;
    const float* ptr = out_buf + (size_t)m * 4096 + vh * 128;
    float v = ptr[tid];
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float ws[4], inv;
    __shared__ __align__(16) float sv[128];
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / 128.0f + eps);
    __syncthreads();
    float z = (float)__ldg(qkvz + (size_t)m * 12288 + 8192 + vh * 128 + tid);
    float gate = 1.0f / (1.0f + expf(-z));
    sv[tid] = v * inv * __ldg(ssm_norm + tid) * gate;
    __syncthreads();
    if (tid < 32) {
        float4 xv = reinterpret_cast<const float4*>(sv)[tid];
        wht128_warp_b(xv.x, xv.y, xv.z, xv.w, tid);
        __half2 h01 = __floats2half2_rn(xv.x, xv.y), h23 = __floats2half2_rn(xv.z, xv.w);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h01); o.y = *reinterpret_cast<uint32_t*>(&h23);
        reinterpret_cast<uint2*>(y + (size_t)m * 4096 + vh * 128)[tid] = o;
    }
}
void set_gdn_out_h16(__half* p) { g_gdn_out_h16_host() = p; }

// --- 4c. Prefill 専用 (M >= 64): 2段階 Chunk-32 WY Tensor Core GDN ---
// Stage 1 (gdn_wy_prep_chunk32_kernel): grid=(32 heads, n_ch) = 最大 1,024 blocks 完全並列!
//   全チャンク独立な KK/QK, A=(I+L)^-1, W=A@K_bg, U=A@V_b, Q_g, K_end, P_masked を重複ゼロで一括算出!
// Stage 2 (gdn_wy_scan_chunk32_kernel): grid=(32 heads, 4 col-blocks) = 128 blocks, SMEM 32.0 KB (3 blocks/SM!)
//   純粋 WMMA のみで状態 S_sub[128,32] (FP32 レジスタ常駐) を 32 ステップ更新＋O 出力!

// 区間の時刻記録 (再生の道具だけが設定する。nullptr なら何もしない): ブロックごとに 8 個の clock64
__device__ long long* g_wy_prof = nullptr;
__device__ int g_wy_diag = 0;
__device__ int g_wy_fs8 = 0;    // 1 = 前進代入を 8 warp で (各 warp が 1 列、lane が後続行を同時更新。積和の順は同じ)   // 診断 (再生の道具だけ): 1 = 前進代入を飛ばす、2 = 中間の書き出しを飛ばす。時間の見積もり専用で結果は正しくない
#define WYP(i) do { if (g_wy_prof && tid == 0) g_wy_prof[((size_t)blockIdx.y * 32 + blockIdx.x) * 8 + (i)] = clock64(); } while (0)
__global__ void gdn_wy_prep_chunk32_kernel(
    const float* __restrict__ qkv_conv, // [M, 8192] (q, k 正規化済み)
    const float* __restrict__ ba,       // [M, 64]
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    __half*      __restrict__ P_all,    // [32, n_ch, 32, 32]
    __half*      __restrict__ W_all,    // [32, n_ch, 32, 128]
    __half*      __restrict__ U_all,    // [32, n_ch, 32, 128]
    __half*      __restrict__ Qg_all,   // [32, n_ch, 32, 128]
    __half*      __restrict__ Kend_all, // [32, n_ch, 32, 128]
    float*       __restrict__ G_chunk,  // [32, n_ch]
    int M, int n_ch) {
    constexpr int D = 128;
    int vh      = blockIdx.x; // 0..31
    int ch      = blockIdx.y; // 0..n_ch-1
    int kh      = vh & 15;
    int m0      = ch * 32;
    int cur_c   = (M - m0 < 32) ? (M - m0) : 32;
    int tid     = threadIdx.x; // 0..255
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    WYP(0);
    __shared__ __half s_Q[32][136];   // 8,704 B
    __shared__ __half s_K[32][136];   // 8,704 B
    __shared__ __half s_W[32][136];   // 8,704 B (K_bg -> W, V_b -> U)
    __shared__ __half s_A_h[32][40];  // 2,560 B
    __shared__ float  s_beta[32];
    __shared__ float  s_G[32];
    __shared__ union {
        struct {
            float A[32][36]; // 4,608 B
            float P[32][36]; // 4,608 B
        } ap;
        float tmp[8][256];   // 8,192 B
    } uf; // 合計 ~38 KB (< 48 KB 静的 SMEM, 2 blocks/SM!)

    // Step 0: beta, log_g, 累積 G[t]
    if (tid < 32) {
        float b_v = 0.0f, lg = 0.0f;
        if (tid < cur_c) {
            const float* ba_m = ba + (size_t)(m0 + tid) * 64;
            b_v = 1.0f / (1.0f + expf(-__ldg(ba_m + vh)));
            float ab = __ldg(ba_m + 32 + vh) + __ldg(ssm_dt + vh);
            float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
            lg = sp * __ldg(ssm_a + vh);
        }
        s_beta[tid] = b_v;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffff, lg, off);
            if (tid >= off) lg += up;
        }
        s_G[tid] = lg;
    }
    __syncthreads();

    WYP(1);
    float g_last = s_G[cur_c - 1];
    if (tid == 0) G_chunk[(size_t)vh * n_ch + ch] = expf(g_last);

    size_t blk128_off = ((size_t)vh * n_ch + ch) * (32 * 128);
    size_t blk32_off  = ((size_t)vh * n_ch + ch) * (32 * 32);

    // Step 1: Q, K, K_bg ロード ＋ Qg_all / Kend_all をそのまま一発書き出し!
    #pragma unroll
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        int t = idx >> 7;
        int d = idx & 127;
        if (t < cur_c) {
            const float* qc = qkv_conv + (size_t)(m0 + t) * 8192;
            float qv = __ldg(qc + kh * D + d);
            float kv = __ldg(qc + 2048 + kh * D + d);
            float eg = expf(s_G[t]);
            float ege = expf(g_last - s_G[t]);
            s_Q[t][d] = __float2half(qv);
            s_K[t][d] = __float2half(kv);
            s_W[t][d] = __float2half(kv * (s_beta[t] * eg));
            if (!(g_wy_diag & 2)) { Qg_all[blk128_off + idx]   = __float2half(qv * eg);
            Kend_all[blk128_off + idx] = __float2half(kv * ege); }
        } else {
            __half z = __float2half(0.0f);
            s_Q[t][d] = z; s_K[t][d] = z; s_W[t][d] = z;
            Qg_all[blk128_off + idx]   = z;
            Kend_all[blk128_off + idx] = z;
        }
    }
    __syncthreads();
    WYP(2);

    // Step 2: KK (warps 0..3) & QK (warps 4..7) を WMMA 同時並列計算
    {
        int qid = warp_id & 3;
        int rb  = (qid >> 1) * 16;
        int cb  = (qid & 1) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_gram;
        wmma::fill_fragment(c_gram, 0.0f);
        const __half* A_src = (warp_id < 4) ? &s_K[rb][0] : &s_Q[rb][0];
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, A_src + kk, 136);
            wmma::load_matrix_sync(fb, &s_K[cb][kk], 136);
            wmma::mma_sync(c_gram, fa, fb, c_gram);
        }
        if (warp_id < 4) wmma::store_matrix_sync(&uf.ap.A[rb][cb], c_gram, 36, wmma::mem_row_major);
        else             wmma::store_matrix_sync(&uf.ap.P[rb][cb], c_gram, 36, wmma::mem_row_major);
    }
    __syncthreads();
    WYP(3);

    // Step 3: P_masked -> P_all 書き出し、L -> uf.ap.P、A_init -> uf.ap.A
    // ついでに s_Q (もう不要!) に V_b[32, 128] を先読みロード!
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 256) {
        int i = idx >> 5;
        int j = idx & 31;
        float dec = (i >= j && i < cur_c && j < cur_c) ? expf(s_G[i] - s_G[j]) : 0.0f;
        if (!(g_wy_diag & 2)) P_all[blk32_off + idx] = __float2half((i >= j && i < cur_c && j < cur_c) ? (uf.ap.P[i][j] * dec) : 0.0f);
        float l_ij = (i > j && i < cur_c) ? (s_beta[i] * dec * uf.ap.A[i][j]) : 0.0f;
        uf.ap.P[i][j] = l_ij;
        uf.ap.A[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        int t = idx >> 7;
        int d = idx & 127;
        if (t < cur_c) {
            float vv = __ldg(qkv_conv + (size_t)(m0 + t) * 8192 + 4096 + vh * D + d);
            s_Q[t][d] = __float2half(vv * s_beta[t]);
        } else {
            s_Q[t][d] = __float2half(0.0f);
        }
    }
    __syncthreads();
    WYP(4);

    // 前進代入 A = (I + L)^-1 (1,024 blocks 完全並列なので 31 ステップが一瞬!)
    if (g_wy_fs8 && !(g_wy_diag & 1)) {
        // 列 j を 1 warp で解く: lane i が A[i][j] の途中値を持ち、k を昇順に進めて確定した A[k][j] を配る
        const int i = lane;
        float prow[32];
        #pragma unroll
        for (int k = 0; k < 32; ++k) prow[k] = uf.ap.P[i][k];
        for (int j = warp_id; j < cur_c - 1; j += 8) {
            float sum = (i > j && i < cur_c) ? -uf.ap.P[i][j] : 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (k > j && k < cur_c) {
                    const float akj = __shfl_sync(0xffffffff, sum, k);
                    if (i > k && i < cur_c) sum -= prow[k] * akj;
                }
            }
            if (i > j && i < cur_c) uf.ap.A[i][j] = sum;
        }
    } else
    if (warp_id == 0 && !(g_wy_diag & 1)) {
        for (int i = 1; i < cur_c; ++i) {
            if (lane < i) {
                float sum = -uf.ap.P[i][lane];
                for (int k = lane + 1; k < i; ++k) {
                    sum -= uf.ap.P[i][k] * uf.ap.A[k][lane];
                }
                uf.ap.A[i][lane] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    WYP(5);

    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 256) {
        int i = idx >> 5;
        int j = idx & 31;
        s_A_h[i][j] = __float2half((i < cur_c && j < cur_c) ? uf.ap.A[i][j] : 0.0f);
    }
    __syncthreads();
    WYP(6);

    // Step 4: W = A @ K_bg (s_W) ＆ U = A @ V_b (s_Q) を全 8 warps で計算し直接 W_all / U_all へ書き出し!
    {
        int c_off = warp_id * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> w0, w1, u0, u1;
        wmma::fill_fragment(w0, 0.0f); wmma::fill_fragment(w1, 0.0f);
        wmma::fill_fragment(u0, 0.0f); wmma::fill_fragment(u1, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fbw, fbu;
            wmma::load_matrix_sync(fa0, &s_A_h[0][kk],  40);
            wmma::load_matrix_sync(fa1, &s_A_h[16][kk], 40);
            wmma::load_matrix_sync(fbw, &s_W[kk][c_off], 136);
            wmma::load_matrix_sync(fbu, &s_Q[kk][c_off], 136);
            wmma::mma_sync(w0, fa0, fbw, w0); wmma::mma_sync(w1, fa1, fbw, w1);
            wmma::mma_sync(u0, fa0, fbu, u0); wmma::mma_sync(u1, fa1, fbu, u1);
        }
        auto store16 = [&](wmma::fragment<wmma::accumulator, 16, 16, 16, float>& fr, __half* dst_base, int r_off) {
            wmma::store_matrix_sync(uf.tmp[warp_id], fr, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int t = r_off + (e >> 4);
                int d = c_off + (e & 15);
                if (!(g_wy_diag & 2)) dst_base[blk128_off + t * 128 + d] = (t < cur_c) ? __float2half(uf.tmp[warp_id][e]) : __float2half(0.0f);
            }
            __syncwarp();
        };
        store16(w0, W_all, 0); store16(w1, W_all, 16);
        store16(u0, U_all, 0); store16(u1, U_all, 16);
    }
    __syncthreads();
    WYP(7);
}

// Stage 2: SMEM ちょうど 32.0 KB (3 blocks/SM = 108 blocks 同時稼働!)、純粋 WMMA 状態スキャン!
__global__ void gdn_wy_scan_chunk32_kernel(
    const __half* __restrict__ P_all,    // [32, n_ch, 32, 32]
    const __half* __restrict__ W_all,    // [32, n_ch, 32, 128]
    const __half* __restrict__ U_all,    // [32, n_ch, 32, 128]
    const __half* __restrict__ Qg_all,   // [32, n_ch, 32, 128]
    const __half* __restrict__ Kend_all, // [32, n_ch, 32, 128]
    const float*  __restrict__ G_chunk,  // [32, n_ch]
    float*        __restrict__ ssm_state,// [32, 128, 128]
    float*        __restrict__ out_raw,  // [M, 4096]
    int M, int n_ch) {
    constexpr int D = 128;
    int vh       = blockIdx.x;      // 0..31
    int col_base = blockIdx.y * 32; // 0, 32, 64, 96
    int tid      = threadIdx.x;     // 0..255
    int warp_id  = tid >> 5;
    int lane     = tid & 31;

    __shared__ __half s_S_h[128][40]; // 10,240 B
    __shared__ union {
        __half h[32][136]; // 8,704 B (W -> K_end)
        float  tmp[8][256];// 8,192 B (s_S_h / u 書き出し時共用)
    } u_wk;
    __shared__ union {
        __half h[32][136]; // 8,704 B (Q_g)
        float  tmp[4][256];// 4,096 B (O 書き出し時共用)
    } u_q;
    __shared__ __half s_U[32][40];    // 2,560 B (u = U - W @ S)
    __shared__ __half s_P[32][40];    // 2,560 B (P_masked)
    // 合計 = 32,768 B (ちょうど 32.0 KB! 3 blocks/SM!)

    float* S_head = ssm_state + (size_t)vh * (D * D);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc0, s_acc1;
    wmma::load_matrix_sync(s_acc0, S_head + (warp_id * 16) * D + col_base +  0, D, wmma::mem_row_major);
    wmma::load_matrix_sync(s_acc1, S_head + (warp_id * 16) * D + col_base + 16, D, wmma::mem_row_major);

    for (int ch = 0; ch < n_ch; ++ch) {
        int m0    = ch * 32;
        int cur_c = (M - m0 < 32) ? (M - m0) : 32;
        size_t blk128_off = ((size_t)vh * n_ch + ch) * (32 * 128);
        size_t blk32_off  = ((size_t)vh * n_ch + ch) * (32 * 32);

        // 1. S_sub -> s_S_h[128][40] (u_wk.tmp 使用)
        wmma::store_matrix_sync(u_wk.tmp[warp_id], s_acc0, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int e = lane; e < 256; e += 32) {
            s_S_h[warp_id * 16 + (e >> 4)][e & 15] = __float2half(u_wk.tmp[warp_id][e]);
        }
        __syncwarp();
        wmma::store_matrix_sync(u_wk.tmp[warp_id], s_acc1, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int e = lane; e < 256; e += 32) {
            s_S_h[warp_id * 16 + (e >> 4)][16 + (e & 15)] = __float2half(u_wk.tmp[warp_id][e]);
        }
        __syncthreads();

        // 2. W, Q_g, P_masked を uint4 コアレスロード! (32x128 = 512 uint4 -> 256 threads x 2)
        const uint4* W8  = reinterpret_cast<const uint4*>(W_all  + blk128_off);
        const uint4* Qg8 = reinterpret_cast<const uint4*>(Qg_all + blk128_off);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 256;
            int t   = idx >> 4;
            int c8  = idx & 15;
            *reinterpret_cast<uint4*>(&u_wk.h[t][c8 << 3]) = __ldg(W8  + idx);
            *reinterpret_cast<uint4*>(&u_q.h[t][c8 << 3])  = __ldg(Qg8 + idx);
        }
        const uint2* P4 = reinterpret_cast<const uint2*>(P_all + blk32_off);
        {
            int t  = tid >> 3;
            int c4 = tid & 7;
            *reinterpret_cast<uint2*>(&s_P[t][c4 << 2]) = __ldg(P4 + tid);
        }
        __syncthreads();

        // 3. W @ S_sub (warps 0..3) & Q_g @ S_sub (warps 4..7) 同時並列 WMMA!
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_main;
        wmma::fill_fragment(c_main, 0.0f);
        {
            int qid = warp_id & 3;
            int rb  = (qid >> 1) * 16;
            int cb  = (qid & 1) * 16;
            const __half* A_src = (warp_id < 4) ? &u_wk.h[rb][0] : &u_q.h[rb][0];
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, A_src + kk, 136);
                wmma::load_matrix_sync(fb, &s_S_h[kk][cb], 40);
                wmma::mma_sync(c_main, fa, fb, c_main);
            }
        }
        __syncthreads(); // u_wk.h (W) 読み終わり -> u_wk.tmp 再利用 OK!

        // 4. u = U - W @ S_sub -> s_U[32][40] (warps 0..3)
        if (warp_id < 4) {
            int rb = (warp_id >> 1) * 16;
            int cb = (warp_id & 1) * 16;
            wmma::store_matrix_sync(u_wk.tmp[warp_id], c_main, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int t = rb + (e >> 4);
                int j = cb + (e & 15);
                if (t < cur_c) {
                    float uv = __half2float(__ldg(U_all + blk128_off + t * 128 + col_base + j));
                    s_U[t][j] = __float2half(uv - u_wk.tmp[warp_id][e]);
                } else {
                    s_U[t][j] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 5. K_end を u_wk.h へ uint4 コアレスロード (warps 4..7 は同時に O = Q_g@S + P@u を計算!)
        const uint4* Ke8 = reinterpret_cast<const uint4*>(Kend_all + blk128_off);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 256;
            int t   = idx >> 4;
            int c8  = idx & 15;
            *reinterpret_cast<uint4*>(&u_wk.h[t][c8 << 3]) = __ldg(Ke8 + idx);
        }
        if (warp_id >= 4) {
            int qid = warp_id - 4;
            int rb  = (qid >> 1) * 16;
            int cb  = (qid & 1) * 16;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_P[rb][kk], 40);
                wmma::load_matrix_sync(fb, &s_U[kk][cb], 40);
                wmma::mma_sync(c_main, fa, fb, c_main);
            }
            wmma::store_matrix_sync(u_q.tmp[qid], c_main, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int t = rb + (e >> 4);
                int j = cb + (e & 15);
                if (t < cur_c) {
                    out_raw[(size_t)(m0 + t) * 4096 + vh * D + col_base + j] = u_q.tmp[qid][e];
                }
            }
        }
        __syncthreads();

        // 6. S_sub = g_chunk * S_sub + K_end^T @ u (全 8 warps, 2 ステップ!)
        {
            float g_ch = __ldg(G_chunk + (size_t)vh * n_ch + ch);
            #pragma unroll
            for (int e = 0; e < s_acc0.num_elements; ++e) {
                s_acc0.x[e] *= g_ch;
                s_acc1.x[e] *= g_ch;
            }
            int row_off = warp_id * 16;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
                wmma::load_matrix_sync(fa,  &u_wk.h[kk][row_off], 136);
                wmma::load_matrix_sync(fb0, &s_U[kk][0],  40);
                wmma::load_matrix_sync(fb1, &s_U[kk][16], 40);
                wmma::mma_sync(s_acc0, fa, fb0, s_acc0);
                wmma::mma_sync(s_acc1, fa, fb1, s_acc1);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(S_head + (warp_id * 16) * D + col_base +  0, s_acc0, D, wmma::mem_row_major);
    wmma::store_matrix_sync(S_head + (warp_id * 16) * D + col_base + 16, s_acc1, D, wmma::mem_row_major);
}

// 単独再生用 (tools/gdn_replay): which 1 = wy_prep だけ、2 = wy_scan だけ、3 = 両方
__declspec(dllexport) void gdn_wy_replay(const float* qkv_conv, const float* ba, const float* ssm_dt, const float* ssm_a, void* wy_scratch,
                   float* ssm_state, float* out_raw, int M, int which, cudaStream_t stream) {
    int n_ch = (M + 31) >> 5;
    size_t sz32 = (size_t)32 * n_ch * 32 * 32, sz128 = (size_t)32 * n_ch * 32 * 128;
    __half* P_all = reinterpret_cast<__half*>(wy_scratch);
    __half* W_all = P_all + sz32; __half* U_all = W_all + sz128; __half* Qg_all = U_all + sz128; __half* Ke_all = Qg_all + sz128;
    float* G_chunk = reinterpret_cast<float*>(Ke_all + sz128);
    if (which & 1) gdn_wy_prep_chunk32_kernel<<<dim3(32, n_ch), 256, 0, stream>>>(qkv_conv, ba, ssm_dt, ssm_a, P_all, W_all, U_all, Qg_all, Ke_all, G_chunk, M, n_ch);
    if (which & 2) gdn_wy_scan_chunk32_kernel<<<dim3(32, 4), 256, 0, stream>>>(P_all, W_all, U_all, Qg_all, Ke_all, G_chunk, ssm_state, out_raw, M, n_ch);
}
__declspec(dllexport) void gdn_wy_set_fs8(int v) { cudaMemcpyToSymbol(g_wy_fs8, &v, sizeof(v)); }
__declspec(dllexport) void gdn_wy_set_diag(int v) { cudaMemcpyToSymbol(g_wy_diag, &v, sizeof(v)); }
__declspec(dllexport) void gdn_wy_set_prof(long long* d) { cudaMemcpyToSymbol(g_wy_prof, &d, sizeof(d)); }
__declspec(dllexport) size_t gdn_wy_scratch_bytes(int M) { int n_ch = (M + 31) >> 5; return ((size_t)32 * n_ch * 32 * 32 + 4 * (size_t)32 * n_ch * 32 * 128) * 2 + (size_t)32 * n_ch * 4; }
// 書き出し (PIPE2_GDN_DUMP=フォルダ, PIPE2_GDN_DUMPCALL=n 番目の wy 呼び出し、既定 0): 入力・状態の前後・中間・出力
static void gdn_dump(const char* tag, const void* d, size_t bytes) {
    static const char* dir = std::getenv("PIPE2_GDN_DUMP");
    std::vector<char> h(bytes); cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost);
    std::string fn = std::string(dir) + "/" + tag + ".bin"; FILE* f = fopen(fn.c_str(), "wb"); if (f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
}

// WY 作業領域の容量 (2026-12-13): エンジンが確保した実際のバイト数を登録し、各呼び出しの前に必要量と比べる。
// 足りなければ WY 経路を使わず syncfree 経路に落とし、1 回だけ警告する (以前は 48 MiB に M=2048 の 68 MiB+8 KiB を書いていた)。
static size_t g_wy_scratch_cap = 0;
__declspec(dllexport) void gdn_wy_set_scratch_capacity(size_t bytes) { g_wy_scratch_cap = bytes; }
// DFlash2 verification only. Each CTA owns Cols output columns of a head.
// Preserve the baseline's four 32-term dot products and left-to-right sums.
// Inputs are committed states, outputs are speculative state backups.
template<int Cols, bool LocalDelta=false>
__global__ void gdn_verify_cols(const float* __restrict__ qc, const float* __restrict__ ba,
    const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ state,
    float* __restrict__ next, float* __restrict__ raw, int M) {
    static_assert(Cols == 32 || Cols == 64);
    const int h=blockIdx.x, tid=threadIdx.x, q=tid/Cols, j=tid%Cols;
    const int col=blockIdx.y*Cols+j;
    const int base=h*16384+q*32*128+col;
    float reg[32];
    #pragma unroll
    for(int r=0;r<32;++r) reg[r]=state[base+r*128];
    __shared__ float dots[4][Cols], delta[Cols], y[4][Cols];
    __shared__ float key[128], query[128];
    for(int m=0;m<M;++m) {
        const float* row=qc+m*8192;
        if(tid<128) {
            query[tid]=row[(h&15)*128+tid];
            key[tid]=row[2048+(h&15)*128+tid];
        }
        const float beta=1.0f/(1.0f+expf(-ba[m*64+h]));
        const float ab=ba[m*64+32+h]+dt[h];
        const float g=expf(((ab>20.0f)?ab:log1pf(expf(ab)))*a[h]);
        __syncthreads();
        float kv=0.0f;
        #pragma unroll
        for(int r=0;r<32;++r) {
            reg[r]*=g;
            kv+=reg[r]*key[q*32+r];
        }
        dots[q][j]=kv;
        __syncthreads();
        // All four warps see the same dots after the barrier above. Recompute
        // the same left-to-right expression in registers. The y barrier below
        // keeps the next iteration from overwriting dots before all reads.
        float dj;
        if constexpr(LocalDelta) {
            dj=beta*(row[4096+h*128+col]-(dots[0][j]+dots[1][j]+dots[2][j]+dots[3][j]));
        } else {
            if(q==0) delta[j]=beta*(row[4096+h*128+col]-(dots[0][j]+dots[1][j]+dots[2][j]+dots[3][j]));
            __syncthreads();
            dj=delta[j];
        }
        float v=0.0f;
        #pragma unroll
        for(int r=0;r<32;++r) {
            reg[r]+=key[q*32+r]*dj;
            v+=reg[r]*query[q*32+r];
        }
        y[q][j]=v;
        __syncthreads();
        if(q==0) raw[m*4096+h*128+col]=y[0][j]+y[1][j]+y[2][j]+y[3][j];
    }
    #pragma unroll
    for(int r=0;r<32;++r) next[base+r*128]=reg[r];
}

void launch_gdn_batched_step(
    const void* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* qkv_conv_scratch, float* out_normed,
    int M, float eps, cudaStream_t stream, void* wy_scratch, bool qkvz_h16,
    float* conv_state_out, float* ssm_state_out, bool verify_df, __half* verify_fwht) {
    static const bool gdn_old = (std::getenv("PIPE2_GDN_OLD") != nullptr);
    static const bool gdn_sf  = (std::getenv("PIPE2_GDN_SYNCFREE") != nullptr);
    if (M >= 32 && !gdn_old) {
        static const bool fuse_norm = [] { const char* e = std::getenv("PIPE2_GDN_FUSE_NORM"); return e && atoi(e) == 1; }();
        if (qkvz_h16) {
            const __half* qh = reinterpret_cast<const __half*>(qkvz);
            if (fuse_norm) gdn_conv_silu_qknorm_kernel<__half><<<dim3(64, M), 128, 0, stream>>>(qh, conv_w, conv_state, qkv_conv_scratch, M, eps);
            else gdn_conv_silu_2d_kernel<__half><<<dim3(8192 / 256, M), 256, 0, stream>>>(qh, conv_w, conv_state, qkv_conv_scratch, M);
            gdn_conv_state_update_kernel<__half><<<8192 / 256, 256, 0, stream>>>(qh, conv_state, M);
        } else {
            const float* qf = reinterpret_cast<const float*>(qkvz);
            if (fuse_norm) gdn_conv_silu_qknorm_kernel<float><<<dim3(64, M), 128, 0, stream>>>(qf, conv_w, conv_state, qkv_conv_scratch, M, eps);
            else gdn_conv_silu_2d_kernel<float><<<dim3(8192 / 256, M), 256, 0, stream>>>(qf, conv_w, conv_state, qkv_conv_scratch, M);
            gdn_conv_state_update_kernel<float><<<8192 / 256, 256, 0, stream>>>(qf, conv_state, M);
        }
        if (!fuse_norm) gdn_prep_qk_norm_kernel<<<dim3(32, M), 128, 0, stream>>>(qkv_conv_scratch, M, eps);
        bool wy_fits = wy_scratch && gdn_wy_scratch_bytes(M) <= g_wy_scratch_cap;
        if (M >= 64 && wy_scratch && !wy_fits) {
            static bool warned = false;
            if (!warned) { warned = true; fprintf(stderr, "[Pipe2] ★ GDN WY 作業領域が足りない (M=%d 必要 %zu バイト、確保 %zu バイト)。syncfree 経路に切り替える\n", M, gdn_wy_scratch_bytes(M), g_wy_scratch_cap); }
        }
        if (M >= 64 && wy_fits && !gdn_sf) {
            int n_ch = (M + 31) >> 5;
            size_t sz32  = (size_t)32 * n_ch * 32 * 32;
            size_t sz128 = (size_t)32 * n_ch * 32 * 128;
            __half* base    = reinterpret_cast<__half*>(wy_scratch);
            __half* P_all   = base;
            __half* W_all   = P_all   + sz32;
            __half* U_all   = W_all   + sz128;
            __half* Qg_all  = U_all   + sz128;
            __half* Ke_all  = Qg_all  + sz128;
            float*  G_chunk = reinterpret_cast<float*>(Ke_all + sz128);
            static const bool fs8_once = [] { int v = std::getenv("PIPE2_GDN_FS8") ? atoi(std::getenv("PIPE2_GDN_FS8")) : 1; cudaMemcpyToSymbol(g_wy_fs8, &v, sizeof(v)); return true; }(); (void)fs8_once;
            static const char* ddir = std::getenv("PIPE2_GDN_DUMP");
            static const int dcall = std::getenv("PIPE2_GDN_DUMPCALL") ? atoi(std::getenv("PIPE2_GDN_DUMPCALL")) : 0;
            static int ncall = 0;
            const bool dump = ddir && ncall++ == dcall;
            if (dump) {
                cudaStreamSynchronize(stream);
                FILE* f = fopen((std::string(ddir) + "/M.txt").c_str(), "w"); if (f) { fprintf(f, "%d\n", M); fclose(f); }
                gdn_dump("qkv_conv", qkv_conv_scratch, (size_t)M * 8192 * 4); gdn_dump("ba", ba, (size_t)M * 64 * 4);
                gdn_dump("ssm_dt", ssm_dt, 128); gdn_dump("ssm_a", ssm_a, 128); gdn_dump("state_in", ssm_state, (size_t)32 * 128 * 128 * 4);
            }
            gdn_wy_prep_chunk32_kernel<<<dim3(32, n_ch), 256, 0, stream>>>(
                qkv_conv_scratch, ba, ssm_dt, ssm_a,
                P_all, W_all, U_all, Qg_all, Ke_all, G_chunk, M, n_ch);
            if (dump) { cudaStreamSynchronize(stream); gdn_dump("mid", wy_scratch, ((size_t)sz32 + 4 * sz128) * 2 + (size_t)32 * n_ch * 4); }
            gdn_wy_scan_chunk32_kernel<<<dim3(32, 4), 256, 0, stream>>>(
                P_all, W_all, U_all, Qg_all, Ke_all, G_chunk, ssm_state, out_normed, M, n_ch);
            if (dump) { cudaStreamSynchronize(stream); gdn_dump("state_out", ssm_state, (size_t)32 * 128 * 128 * 4); gdn_dump("out_raw", out_normed, (size_t)M * 4096 * 4); }
        } else {
            gdn_deltanet_syncfree_kernel<<<dim3(32, 4), 128, 0, stream>>>(
                qkv_conv_scratch, ba, ssm_dt, ssm_a, ssm_state, out_normed, M);
        }
        if (__half* oh = g_gdn_out_h16_host()) {   // 試作 PIPE2_GDN_FUSE_OUT (呼び出し側が設定し、WHT を省く)
            if (qkvz_h16) gdn_out_norm_gate_fwht_kernel<__half><<<dim3(32, M), 128, 0, stream>>>(out_normed, reinterpret_cast<const __half*>(qkvz), ssm_norm, oh, M, eps);
            else          gdn_out_norm_gate_fwht_kernel<float><<<dim3(32, M), 128, 0, stream>>>(out_normed, reinterpret_cast<const float*>(qkvz), ssm_norm, oh, M, eps);
        } else if (qkvz_h16) {
            gdn_out_norm_gate_kernel<__half><<<dim3(32, M), 128, 0, stream>>>(out_normed, reinterpret_cast<const __half*>(qkvz), ssm_norm, M, eps);
        } else {
            gdn_out_norm_gate_kernel<float><<<dim3(32, M), 128, 0, stream>>>(out_normed, reinterpret_cast<const float*>(qkvz), ssm_norm, M, eps);
        }
        return;
    }
    const float* qf = reinterpret_cast<const float*>(qkvz);
    gdn_conv_silu_batched_kernel<<<8192 / 256, 256, 0, stream>>>(qf, conv_w, conv_state, qkv_conv_scratch, M, conv_state_out);
    if (verify_df && M>=2 && M<=8 && conv_state_out && ssm_state_out && !qkvz_h16) {
        static const int cols=[] {
            const char* v=std::getenv("PIPE2_DF2_GDN_COLS");
            return v && !std::strcmp(v,"32") ? 32 : v && !std::strcmp(v,"64") ? 64 : 0;
        }();
        if(cols || verify_fwht) {
            gdn_prep_qk_norm_kernel<<<dim3(32,M),128,0,stream>>>(qkv_conv_scratch,M,eps);
            static const bool local_delta=[] {
                const char* v=std::getenv("PIPE2_VERIFY_LOCAL_DELTA");
                return v && !std::strcmp(v,"1");
            }();
            if(cols==32 && local_delta)
                gdn_verify_cols<32,true><<<dim3(32,4),128,0,stream>>>(qkv_conv_scratch,ba,ssm_dt,ssm_a,ssm_state,ssm_state_out,out_normed,M);
            else if(cols!=64)
                gdn_verify_cols<32><<<dim3(32,4),128,0,stream>>>(qkv_conv_scratch,ba,ssm_dt,ssm_a,ssm_state,ssm_state_out,out_normed,M);
            else
                gdn_verify_cols<64><<<dim3(32,2),256,0,stream>>>(qkv_conv_scratch,ba,ssm_dt,ssm_a,ssm_state,ssm_state_out,out_normed,M);
            if (verify_fwht)
                gdn_out_norm_gate_fwht_kernel<float><<<dim3(32,M),128,0,stream>>>(out_normed,qf,ssm_norm,verify_fwht,M,eps);
            else gdn_out_norm_gate_kernel<float><<<dim3(32,M),128,0,stream>>>(out_normed,qf,ssm_norm,M,eps);
            return;
        }
    }
    gdn_deltanet_batched_kernel<<<32, 512, 0, stream>>>(
        qkv_conv_scratch, qf, ba, ssm_dt, ssm_a, ssm_norm, ssm_state, out_normed, M, eps, ssm_state_out);
}

// --- 5. Full Attention Batched (Q/K Norm + RoPE + KV Write + Causal GQA) ---
__global__ void qk_norm_rope_batched_kernel(
    float* __restrict__ q_full, float* __restrict__ k, float* __restrict__ gate_out,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    int M, int start_pos, const int32_t* __restrict__ d_start_pos, float rope_base, float eps) {
    int m = blockIdx.y;
    int h = blockIdx.x; // 0..17 (16 q + 2 k)
    int tid = threadIdx.x; // 0..255
    bool is_q = (h < 16);
    int kh = h - 16;
    int pos = (d_start_pos ? *d_start_pos : start_pos) + m;

    float val = 0.0f;
    if (is_q) {
        size_t q_off = (size_t)m * 8192 + h * 512;
        val = q_full[q_off + tid];
        gate_out[(size_t)m * 4096 + h * 256 + tid] = q_full[q_off + 256 + tid];
    } else {
        val = k[(size_t)m * 512 + kh * 256 + tid];
    }

    float sq = val * val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float wsum[8], inv_rms, svec[256];
    if ((tid & 31) == 0) wsum[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += wsum[i];
        inv_rms = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    svec[tid] = val * inv_rms * (is_q ? q_norm_w[tid] : k_norm_w[tid]);
    __syncthreads();

    float out_v = svec[tid];
    if (tid < 64) {
        int pair_i = (tid < 32) ? tid : (tid - 32);
        float theta = (float)pos / powf(rope_base, (float)(2 * pair_i) / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = svec[pair_i], x1 = svec[pair_i + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    if (is_q) q_full[(size_t)m * 8192 + h * 512 + tid] = out_v;
    else      k[(size_t)m * 512 + kh * 256 + tid] = out_v;
}

__global__ void kv_write_batched_kernel(const float* __restrict__ k_cur, const float* __restrict__ v_cur, BlockQ4H64* __restrict__ k_cache, BlockQ4H64* __restrict__ v_cache, int M, int start_pos, const int32_t* __restrict__ d_start_pos) {
    int m = blockIdx.y;
    int kh = blockIdx.x;
    int tid = threadIdx.x;
    int sp = d_start_pos ? *d_start_pos : start_pos;
    size_t dst4 = ((size_t)(sp + m) * 2 + kh) * 4;
    size_t src  = ((size_t)m * 2 + kh) * 256 + tid;
    __shared__ float s_wht[256];
    write_rotg4_head(k_cur[src], s_wht, k_cache + dst4, tid);
    write_rotg4_head(v_cur[src], s_wht, v_cache + dst4, tid);
}

__global__ void gqa_batched_kernel(
    const float* __restrict__ q_full, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ attn_out, int M, int start_pos, const int32_t* __restrict__ d_start_pos, float kq_scale) {
    constexpr int D = 256;
    int m  = blockIdx.y;
    int qh = blockIdx.x;
    int kh = qh >> 3;
    int tid = threadIdx.x;
    int seq_len = (d_start_pos ? *d_start_pos : start_pos) + m + 1;

    __shared__ float s_wht[256];
    float q_val = wht256_block_norm(q_full[(size_t)m * 8192 + qh * 512 + tid] * kq_scale, s_wht, tid);
    float acc_o = 0.0f, m_max = -1e30f, l_sum = 0.0f;
    __shared__ float wsum[8], s_score;

    for (int t = 0; t < seq_len; ++t) {
        size_t head4 = ((size_t)t * 2 + kh) * 4;
        float prod = q_val * read_rotg4_elem(k_cache + head4, tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if ((tid & 31) == 0) wsum[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f; for (int i = 0; i < 8; ++i) dot += wsum[i];
            s_score = dot;
        }
        __syncthreads();
        float sc = s_score;
        float nm = fmaxf(m_max, sc);
        float al = expf(m_max - nm);
        float p  = expf(sc - nm);
        acc_o = acc_o * al + p * read_rotg4_elem(v_cache + head4, tid);
        l_sum = l_sum * al + p;
        m_max = nm;
    }
    attn_out[(size_t)m * 4096 + qh * D + tid] = wht256_block_norm(acc_o / fmaxf(l_sum, 1e-8f), s_wht, tid);
}

// 8-Query 共有 KV ロード版 GQA Prefill (RotG4 4-bit 回転 KV!)
__global__ void gqa_prefill_8q_kernel(
    const float* __restrict__ q_full, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ attn_out, int M, int start_pos, float kq_scale) {
    constexpr int D = 256;
    int qh = blockIdx.x;
    int m0 = blockIdx.y * 8;
    int kh = qh >> 3;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int cnt = M - m0;
    if (cnt <= 0) return;
    if (cnt > 8) cnt = 8;

    __shared__ float s_wht[256];
    float q_reg[8], acc_o[8], m_max[8], l_sum[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < cnt) q_reg[k] = wht256_block_norm(q_full[(size_t)(m0 + k) * 8192 + qh * 512 + tid] * kq_scale, s_wht, tid);
        else         q_reg[k] = 0.0f;
        acc_o[k] = 0.0f;
        m_max[k] = -1e30f;
        l_sum[k] = 0.0f;
    }

    __shared__ float wsum[8][8];
    __shared__ float s_score[8];

    int t_end = start_pos + m0 + cnt;
    for (int t = 0; t < t_end; ++t) {
        size_t head4 = ((size_t)t * 2 + kh) * 4;
        float kt = read_rotg4_elem(k_cache + head4, tid);
        float vt = read_rotg4_elem(v_cache + head4, tid);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float prod = q_reg[k] * kt;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
            if (lane == 0) wsum[k][wid] = prod;
        }
        __syncthreads();
        if (tid < 8) {
            float dot = wsum[tid][0] + wsum[tid][1] + wsum[tid][2] + wsum[tid][3]
                      + wsum[tid][4] + wsum[tid][5] + wsum[tid][6] + wsum[tid][7];
            s_score[tid] = dot;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < cnt && t <= start_pos + m0 + k) {
                float sc = s_score[k];
                float nm = fmaxf(m_max[k], sc);
                float al = expf(m_max[k] - nm);
                float p  = expf(sc - nm);
                acc_o[k] = acc_o[k] * al + p * vt;
                l_sum[k] = l_sum[k] * al + p;
                m_max[k] = nm;
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < cnt) {
            attn_out[(size_t)(m0 + k) * 4096 + qh * D + tid] = wht256_block_norm(acc_o[k] / fmaxf(l_sum[k], 1e-8f), s_wht, tid);
        }
    }
}

void launch_full_attn_batched_step(
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    int M, int start_pos, float rope_base, float eps, cudaStream_t stream) {
    qk_norm_rope_batched_kernel<<<dim3(18, M), 256, 0, stream>>>(q_full, k_cur, gate_out, q_norm_w, k_norm_w, M, start_pos, nullptr, rope_base, eps);
    kv_write_batched_kernel<<<dim3(2, M), 256, 0, stream>>>(k_cur, v_cur, k_cache, v_cache, M, start_pos, nullptr);
    if (M >= 8) {
        gqa_prefill_8q_kernel<<<dim3(16, (M + 7) >> 3), 256, 0, stream>>>(q_full, k_cache, v_cache, attn_out, M, start_pos, 1.0f / 16.0f);
    } else {
        gqa_batched_kernel<<<dim3(16, M), 256, 0, stream>>>(q_full, k_cache, v_cache, attn_out, M, start_pos, nullptr, 1.0f / 16.0f);
    }
}

// ===================== KV 長方向に分割する GQA Attention (Flash-Decoding 第 1 段階、PIPE2_ATTN_SPLIT=幅、既定オフ) =====================
// 旧カーネル (gqa_decode_kernel / gqa_batched_kernel) と同じ計算: q を WHT256 で回転 → RotG4 の K と内積 → online softmax で V を累積 →
// 出力を WHT256 で戻す。違いは KV を幅 W ごとの区間に分け、区間ごとに別ブロックで部分結果 (最大値 m、指数和 l、累積 o[256]、FP32) を作り、
// 最後に 1 つのブロックで安定に集約すること。q の回転は前処理で 1 回、出力の逆回転は集約で 1 回だけ (区間ごとに重複させない)。
// grid は 32K 上限の区間数で固定し、実際の長さ (デバイス上の位置 + m + 1) を超える区間は「空」(l = 0) を書いてすぐ終わる → CUDA Graph でも同じ grid で再生できる。
// 作業領域は全層共有 (層ごとに使い終わってから次の層が使う。同じストリームで順に実行)。
static int    g_as_w = 0, g_as_maxm = 0, g_as_nsplit = 0;
static float* g_as_qrot = nullptr;   // [maxM][16][256]
static float* g_as_po   = nullptr;   // [maxM][16][nsplit][256]
static float* g_as_pml  = nullptr;   // [maxM][16][nsplit][2]  (m, l)

size_t attn_split_configure(int width, int max_ctx, int max_m) {
    if (width <= 0) { g_as_w = 0; return 0; }
    if (width != 256 && width != 512 && width != 1024 && width != 2048) { fprintf(stderr, "[Pipe2] PIPE2_ATTN_SPLIT は 256/512/1024/2048 のどれか (指定 %d) → 無効\n", width); g_as_w = 0; return 0; }
    g_as_w = width; g_as_maxm = max_m; g_as_nsplit = (max_ctx + width - 1) / width;
    size_t b_q = (size_t)max_m * 16 * 256 * 4, b_o = (size_t)max_m * 16 * g_as_nsplit * 256 * 4, b_ml = (size_t)max_m * 16 * g_as_nsplit * 2 * 4;
    if (cudaMalloc(&g_as_qrot, b_q) != cudaSuccess || cudaMalloc(&g_as_po, b_o) != cudaSuccess || cudaMalloc(&g_as_pml, b_ml) != cudaSuccess) {
        fprintf(stderr, "[Pipe2] 分割 Attention の作業領域を確保できない → 無効\n"); g_as_w = 0; return 0; }
    return b_q + b_o + b_ml;
}
int attn_split_width() { return g_as_w; }

__global__ void attn_split_qrot_kernel(const float* __restrict__ q_full, float* __restrict__ qrot, float kq_scale) {
    int qh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    __shared__ float s_wht[256];
    qrot[((size_t)m * 16 + qh) * 256 + tid] = wht256_block_norm(q_full[(size_t)m * 8192 + qh * 512 + tid] * kq_scale, s_wht, tid);
}

__global__ void attn_split_part_kernel(const float* __restrict__ qrot, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
                                       float* __restrict__ po, float* __restrict__ pml, const int32_t* __restrict__ d_pos, int width, int nsplit) {
    int qh = blockIdx.x, sp = blockIdx.y, m = blockIdx.z, tid = threadIdx.x, kh = qh >> 3;
    int seq_len = d_pos[0] + m + 1;   // verify の因果マスク: 行 m は start_pos + m まで (M=1 の decode も同じ式)
    int t0 = sp * width, t1 = min(t0 + width, seq_len);
    size_t slot = ((size_t)m * 16 + qh) * nsplit + sp;
    if (t0 >= seq_len) { if (tid == 0) { pml[slot * 2] = -1e30f; pml[slot * 2 + 1] = 0.0f; } return; }   // 空の区間
    float q_val = qrot[((size_t)m * 16 + qh) * 256 + tid];
    float acc_o = 0.0f, m_max = -1e30f, l_sum = 0.0f;
    __shared__ float wsum[8], s_score;
    for (int t = t0; t < t1; ++t) {   // 区間の中は旧カーネルと同じ online softmax
        size_t head4 = ((size_t)t * 2 + kh) * 4;
        float prod = q_val * read_rotg4_elem(k_cache + head4, tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if ((tid & 31) == 0) wsum[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) { float dot = 0.0f; for (int i = 0; i < 8; ++i) dot += wsum[i]; s_score = dot; }
        __syncthreads();
        float sc = s_score, nm = fmaxf(m_max, sc), al = expf(m_max - nm), p = expf(sc - nm);
        acc_o = acc_o * al + p * read_rotg4_elem(v_cache + head4, tid);
        l_sum = l_sum * al + p; m_max = nm;
    }
    po[slot * 256 + tid] = acc_o;
    if (tid == 0) { pml[slot * 2] = m_max; pml[slot * 2 + 1] = l_sum; }
}

template<bool Live=false>
__global__ void attn_split_combine_kernel(const float* __restrict__ po, const float* __restrict__ pml, float* __restrict__ attn_out, int nsplit, const int32_t* pos=nullptr) {
    if constexpr(Live) nsplit=pipe2_live_splits(pos[0]+int(gridDim.y),nsplit);
    int qh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    size_t base = ((size_t)m * 16 + qh) * nsplit;
    float g = -1e30f;
    for (int s = 0; s < nsplit; ++s) if (pml[(base + s) * 2 + 1] > 0.0f) g = fmaxf(g, pml[(base + s) * 2]);
    float o = 0.0f, l = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        float ls = pml[(base + s) * 2 + 1];
        if (ls <= 0.0f) continue;   // 空の区間 (長さを超えた区間) は飛ばす
        float w = expf(pml[(base + s) * 2] - g);
        o += po[(base + s) * 256 + tid] * w; l += ls * w;
    }
    __shared__ float s_wht[256];
    attn_out[(size_t)m * 4096 + qh * 256 + tid] = wht256_block_norm(o / fmaxf(l, 1e-8f), s_wht, tid);
}


// ---- 第 2 段階の候補 (PIPE2_ATTN_SHARE、既定 0 = 第 1 段階の分割版 A) ----
// 1 ブロック = KV ヘッド 1 つ × 区間 1 つ × 行のまとまり。8 warp がトークンを 1 つずつ受け持ち (warp w はトークン t0+w, t0+w+8, …)、
// レーンは 256 要素のうち連続 8 要素を持つ。読んだ K/V を H 個の q ヘッドと R 行で使い回すので、KV の読み出しは A の 1/(H·R)。
// トークンごとの __syncthreads は無く、warp 内の shuffle だけで内積をそろえる。最後にブロック内で 8 warp の部分結果を FP32 で集約し、
// A と同じ形の部分結果 (m, l, o[256]) を書く → 統合カーネルは A と共通。各行の因果マスク (t < 位置 + 行 + 1) は行ごとに判定する。
//   B: H=8, R=1 (同じ KV ヘッドの q ヘッド間で共有)   C: H=1, R=2/4/8 (verify の行間で共有)   D: H=8, R=2 (両方)
static int g_as_share = 0;
static int g_as_bal = 0;   // PIPE2_ATTN_BAL54: target split count for the M=1 B4 kernel (0 = off)
extern "C" __declspec(dllexport) void pipe2_attn_set_bal(int target) { g_as_bal = target; }
static bool g_as_alloc_only = false;   // 作業領域だけ確保して旧カーネルを使う (prefill の切り分け用、PIPE2_ATTN_SPLIT_ALLOC_ONLY=1)
extern "C" __declspec(dllexport) void pipe2_attn_set_alloc_only(int on) { g_as_alloc_only = on != 0; }
extern "C" __declspec(dllexport) void pipe2_attn_set_share(int share) { g_as_share = share; }
int attn_split_share() { return g_as_share; }

__device__ __forceinline__ void rotg4_read8(const BlockQ4H64* __restrict__ head4, int lane, float* out) {
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(head4 + (lane >> 3));   // 34 B のブロック、2 B 境界
    float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
    const uint16_t* qs = reinterpret_cast<const uint16_t*>(blk + 2 + (lane & 7) * 4);
    unsigned w = (unsigned)__ldg(qs) | ((unsigned)__ldg(qs + 1) << 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = (float)((int)((w >> (4 * i)) & 15) - 8) * d;
}

template <int H, int R, int NS = 0, bool SEL = false>
__global__ void __launch_bounds__(256, 1) attn_share_part_kernel(const float* __restrict__ qrot, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
        float* __restrict__ po, float* __restrict__ pml, const int32_t* __restrict__ d_pos, int width, int nsplit, int M, const uint16_t* __restrict__ sel) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int hx = blockIdx.x, sp = blockIdx.y, row0 = blockIdx.z * R;
    const int qh0 = hx * H, kh = qh0 >> 3;   // H = 1 KV ヘッドの q ヘッドのうち 1 ブロックが受け持つ数 (8, 4, 2, 1)
    const int pos0 = d_pos[0];
    if constexpr (NS == -2) {
        nsplit=pipe2_live_splits(pos0+M,nsplit);
        if(sp>=nsplit) return; // Uniform CTA exit; combine uses this same stride.
    }
    if constexpr (NS == -1 || NS == -2) {
        static_assert(H==8 && R==1 && !SEL);
        width=pipe2_kv_width(pos0+M,nsplit);
        if (sp*width >= pos0+row0+1) {
            // Empty blocks still overwrite the mass so a shorter prompt
            // cannot see contributions left by an earlier longer prompt.
            if (tid<H) {
                const size_t slot=((size_t)row0*16+qh0+tid)*nsplit+sp;
                pml[slot*2]=-1e30f;
                pml[slot*2+1]=0.0f;
            }
            return;
        }
    }
    if constexpr (NS > 0) width = pipe2_attn_bal_width(pos0 + row0 + 1, width, NS);   // only instantiated for M=1: split width from the valid length
    const int t0 = sp * width;
    const int rmax = min(R, M - row0);
    // SEL (生成の QSA、M=1): t は選択の表の添字。長さは選んだ数で、KV の位置は sel[t]
    // 複数行 (共通 QSA verify): SEL は R=1 で行 = row0。行ごとの選択数と表 (幅 2051) を使う。M=1 では row0=0 で従来と同じ
    const int len = SEL ? pipe2::qsa_selected_count(pos0 + row0) : pos0 + row0 + rmax;
    if constexpr (SEL) sel += (size_t)row0 * 2051;
    const int t1 = min(t0 + width, len);   // 最後の有効な行の長さまで
    float q[H][R][8], acc[H][R][8], mx[H][R], ls[H][R];
    #pragma unroll
    for (int h = 0; h < H; ++h)
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = min(row0 + r, M - 1);
            const float* qp = qrot + ((size_t)row * 16 + qh0 + h) * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { q[h][r][i] = qp[i]; acc[h][r][i] = 0.0f; }
            mx[h][r] = -1e30f; ls[h][r] = 0.0f;
        }
    for (int t = t0 + w; t < t1; t += 8) {
        float kv[8], vv[8];
        const size_t head4 = ((size_t)(SEL ? (int)__ldg(sel + t) : t) * 2 + kh) * 4;
        rotg4_read8(k_cache + head4, lane, kv);
        rotg4_read8(v_cache + head4, lane, vv);
        #pragma unroll
        for (int h = 0; h < H; ++h)
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) d += q[h][r][i] * kv[i];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffff, d, off);
                if (t < (SEL ? len : pos0 + row0 + r + 1)) {   // 行ごとの因果マスク
                    float nm = fmaxf(mx[h][r], d), al = expf(mx[h][r] - nm), p = expf(d - nm);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[h][r][i] = acc[h][r][i] * al + p * vv[i];
                    ls[h][r] = ls[h][r] * al + p; mx[h][r] = nm;
                }
            }
    }
    // ブロック内で 8 warp を集約
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    #pragma unroll
    for (int h = 0; h < H; ++h)
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (lane == 0) { s_m[w] = mx[h][r]; s_l[w] = ls[h][r]; }
            __syncthreads();
            float g = -1e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (s_l[j] > 0.0f) g = fmaxf(g, s_m[j]);
            float sc = ls[h][r] > 0.0f ? expf(mx[h][r] - g) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_o[w][lane * 8 + i] = acc[h][r][i] * sc;
            __syncthreads();
            if (row0 + r < M) {
                float o = 0.0f, L = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o += s_o[j][tid]; if (s_l[j] > 0.0f) L += s_l[j] * expf(s_m[j] - g); }
                size_t slot = ((size_t)(row0 + r) * 16 + qh0 + h) * nsplit + sp;
                po[slot * 256 + tid] = o;
                if (tid == 0) { pml[slot * 2] = L > 0.0f ? g : -1e30f; pml[slot * 2 + 1] = L; }
            }
            __syncthreads();
        }
}

template <int H, int R, int NS = 0>
static void launch_share_part(int M, const int32_t* d_pos, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, cudaStream_t stream) {
    dim3 grid(16 / H, g_as_nsplit, (M + R - 1) / R);
    attn_share_part_kernel<H, R, NS><<<grid, 256, 0, stream>>>(g_as_qrot, k_cache, v_cache, g_as_po, g_as_pml, d_pos, g_as_w, g_as_nsplit, M, nullptr);
}
// 戻り値: 部分結果を書いたら true (share 0 や不明な値は false → 呼び出し側が A の部分カーネルを使う)
static bool launch_share_dispatch(int share, int M, const int32_t* d_pos, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, cudaStream_t stream, bool decode = false) {
    switch (share) {
    case 1: launch_share_part<8, 1>(M, d_pos, k_cache, v_cache, stream); return true;                 // B
    case 2: if (M <= 2) launch_share_part<1, 2>(M, d_pos, k_cache, v_cache, stream);                   // C
            else if (M <= 4) launch_share_part<1, 4>(M, d_pos, k_cache, v_cache, stream);
            else launch_share_part<1, 8>(M, d_pos, k_cache, v_cache, stream); return true;
    case 3: launch_share_part<8, 2>(M, d_pos, k_cache, v_cache, stream); return true;                 // D
    // 第 3 段階 A (2026-12-13 Codex): M=1 だけ、1 ブロックが受け持つ q ヘッドを 4 / 2 に減らす (レジスタと直列の処理を減らし、ブロックを増やす)。M>1 は B のまま
    case 4: if (M == 1) { if (decode && g_as_bal > 0 && g_as_w == 512 && g_as_nsplit >= g_as_bal) launch_share_part<4, 1, 54>(M, d_pos, k_cache, v_cache, stream); else launch_share_part<4, 1>(M, d_pos, k_cache, v_cache, stream); } else launch_share_part<8, 1>(M, d_pos, k_cache, v_cache, stream); return true;   // B4
    case 5: if (M == 1) launch_share_part<2, 1>(M, d_pos, k_cache, v_cache, stream); else launch_share_part<8, 1>(M, d_pos, k_cache, v_cache, stream); return true;   // B2
    default: return false;
    }
}
// q_full [M][8192] (q は各ヘッド 512 の先頭 256)、attn_out [M][4096]、d_pos: 行 0 の位置 (デバイス)。M <= g_as_maxm
bool launch_attn_split(const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out,
                       int M, const int32_t* d_pos, float kq_scale, cudaStream_t stream, bool decode, int kv_bucket) {
    if (g_as_w <= 0 || g_as_alloc_only || M < 1 || M > g_as_maxm) return false;
    attn_split_qrot_kernel<<<dim3(16, M), 256, 0, stream>>>(q_full, g_as_qrot, kq_scale);
    int share = (M == 1 && g_as_share == 2) ? 0 : g_as_share;   // M=1 では行の共有は意味がないので A
    if (kv_bucket==kVerifyLiveBucket && M>=2 && M<=8 && share==4 && !decode) {
        const int ns=pipe2_kv_splits(3,g_as_nsplit);
        attn_share_part_kernel<8,1,-2><<<dim3(2,ns,M),256,0,stream>>>(
            g_as_qrot,k_cache,v_cache,g_as_po,g_as_pml,d_pos,g_as_w,ns,M,nullptr);
        attn_split_combine_kernel<true><<<dim3(16,M),256,0,stream>>>(g_as_po,g_as_pml,attn_out,ns,d_pos);
        return true;
    }
    if (kv_bucket>0 && kv_bucket<=5 && M>=2 && M<=8 && share==4 && !decode) {
        const int ns=pipe2_kv_splits(kv_bucket,g_as_nsplit);
        attn_share_part_kernel<8,1,-1><<<dim3(2,ns,M),256,0,stream>>>(
            g_as_qrot,k_cache,v_cache,g_as_po,g_as_pml,d_pos,g_as_w,ns,M,nullptr);
        attn_split_combine_kernel<<<dim3(16,M),256,0,stream>>>(g_as_po,g_as_pml,attn_out,ns);
        return true;
    }
    if (!launch_share_dispatch(share, M, d_pos, k_cache, v_cache, stream, decode))
        attn_split_part_kernel<<<dim3(16, g_as_nsplit, M), 256, 0, stream>>>(g_as_qrot, k_cache, v_cache, g_as_po, g_as_pml, d_pos, g_as_w, g_as_nsplit);
    attn_split_combine_kernel<<<dim3(16, M), 256, 0, stream>>>(g_as_po, g_as_pml, attn_out, g_as_nsplit);
    return true;
}

// 検証用 (DLL から呼ぶ): 乱数の q と、乱数を RotG4 に書いた KV で、旧カーネル (gqa_batched_kernel) と分割版を比べ、
// さらに CPU の倍精度参照 (同じ RotG4 の値を復号して計算) とも比べる。ctx = 行 0 の位置 (行 m の長さは ctx + m + 1)
__global__ void attn_selftest_fill_kernel(BlockQ4H64* cache, int n_tok, unsigned seed) {
    int t = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x;
    unsigned x = seed ^ (t * 2654435761u) ^ (kh * 40503u) ^ (tid * 2246822519u);
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    float v = ((x & 0xFFFFFF) / 16777216.0f - 0.5f) * 4.0f;
    __shared__ float s_wht[256];
    write_rotg4_head(v, s_wht, cache + ((size_t)t * 2 + kh) * 4, tid);
}
// alloc_ctx / alloc_m: 作業領域を確保する大きさ (0 なら試験の長さぴったり。実運用と同じ 32768 / 8 で空の区間が大量にある場合も試す)
// pre_ctx > 0: 同じ作業領域で先に長さ pre_ctx (行 0) の Attention を 1 回流して部分結果を汚してから、本番の長さで試す (長い入力 → 短い入力)
extern "C" __declspec(dllexport) int pipe2_attn_split_selftest(int ctx, int M, int width, int alloc_ctx, int alloc_m, int pre_ctx, double* out_metrics) {
    // out_metrics: [0] 旧 vs 分割 相対RMS、[1] 最大絶対誤差、[2] cos、[3] NaN/Inf 数、[4] 分割 vs 倍精度参照 相対RMS、[5] 旧 vs 参照 相対RMS、[6] 分割 最大絶対誤差 (参照比)
    const int n_tok = std::max(ctx + M, pre_ctx > 0 ? pre_ctx + M : 0);
    BlockQ4H64 *kc = nullptr, *vc = nullptr; float *q = nullptr, *o_old = nullptr, *o_new = nullptr; int32_t* dp = nullptr;
    cudaMalloc(&kc, (size_t)n_tok * 2 * 4 * sizeof(BlockQ4H64)); cudaMalloc(&vc, (size_t)n_tok * 2 * 4 * sizeof(BlockQ4H64));
    cudaMalloc(&q, (size_t)M * 8192 * 4); cudaMalloc(&o_old, (size_t)M * 4096 * 4); cudaMalloc(&o_new, (size_t)M * 4096 * 4); cudaMalloc(&dp, 4);
    attn_selftest_fill_kernel<<<dim3(n_tok, 2), 256>>>(kc, n_tok, 12345u);
    attn_selftest_fill_kernel<<<dim3(n_tok, 2), 256>>>(vc, n_tok, 67890u);
    std::vector<float> hq((size_t)M * 8192);
    unsigned r = 777u; for (auto& x : hq) { r = r * 1664525u + 1013904223u; x = ((r >> 8) / 16777216.0f - 0.5f) * 8.0f; }
    cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, &ctx, 4, cudaMemcpyHostToDevice);
    gqa_batched_kernel<<<dim3(16, M), 256>>>(q, kc, vc, o_old, M, 0, dp, 1.0f / 16.0f);
    int sw = g_as_w, sm = g_as_maxm, sn = g_as_nsplit; float *sq = g_as_qrot, *so = g_as_po, *sl = g_as_pml;
    g_as_w = 0; size_t vram = attn_split_configure(width, alloc_ctx > 0 ? alloc_ctx : n_tok, alloc_m > 0 ? alloc_m : M);
    const char* mode_env=std::getenv("PIPE2_ATTN_TEST_DYNAMIC");
    const int test_mode=mode_env ? std::atoi(mode_env) : 0;
    bool ok = true;
    if (pre_ctx > 0) {   // 先に長い入力で作業領域を使う (結果は捨てる)
        cudaMemcpy(dp, &pre_ctx, 4, cudaMemcpyHostToDevice);
        ok = launch_attn_split(q, kc, vc, o_new, M, dp, 1.0f / 16.0f, 0, !test_mode, pipe2_kv_bucket(pre_ctx+M,test_mode));
        cudaMemcpy(dp, &ctx, 4, cudaMemcpyHostToDevice);
        cudaMemset(o_new, 0xFF, (size_t)M * 4096 * 4);   // 前の出力が残っても合格しないように NaN で埋める
    }
    ok = ok && launch_attn_split(q, kc, vc, o_new, M, dp, 1.0f / 16.0f, 0, !test_mode, pipe2_kv_bucket(ctx+M,test_mode));
    cudaDeviceSynchronize();
    std::vector<float> a((size_t)M * 4096), b((size_t)M * 4096);
    cudaMemcpy(a.data(), o_old, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), o_new, b.size() * 4, cudaMemcpyDeviceToHost);
    // 倍精度参照: KV を復号 (回転された値のまま)、q を同じ WHT で回転、softmax、出力を WHT で戻す
    std::vector<BlockQ4H64> hk((size_t)n_tok * 8), hv((size_t)n_tok * 8);
    cudaMemcpy(hk.data(), kc, hk.size() * sizeof(BlockQ4H64), cudaMemcpyDeviceToHost); cudaMemcpy(hv.data(), vc, hv.size() * sizeof(BlockQ4H64), cudaMemcpyDeviceToHost);
    auto deq = [](const BlockQ4H64* h4, int i) { const BlockQ4H64& bl = h4[i >> 6]; int sub = i & 63; uint8_t by = bl.qs[sub >> 1]; int qq = (sub & 1) ? (by >> 4) : (by & 15);
        __half_raw hr; hr.x = bl.d_fp16; return (double)(qq - 8) * (double)__half2float(__half(hr)); };
    auto wht = [](std::vector<double>& v) { for (int st = 1; st < 256; st <<= 1) for (int i = 0; i < 256; ++i) if (!(i & st)) { double x = v[i], y = v[i | st]; v[i] = x + y; v[i | st] = x - y; } for (auto& x : v) x *= 0.0625; };
    double se_ab = 0, sr_a = 0, mx_ab = 0, dot = 0, na = 0, nb = 0, se_br = 0, se_ar = 0, sr_r = 0, mx_br = 0; int bad = 0;
    for (int m = 0; m < M; ++m) for (int qh = 0; qh < 16; ++qh) {
        int kh = qh >> 3, L = ctx + m + 1;
        std::vector<double> qv(256), acc(256, 0.0);
        for (int i = 0; i < 256; ++i) qv[i] = (double)hq[(size_t)m * 8192 + qh * 512 + i] / 16.0;
        wht(qv);
        std::vector<double> sc(L); double mxs = -1e300;
        for (int t = 0; t < L; ++t) { double d = 0; const BlockQ4H64* h4 = &hk[((size_t)t * 2 + kh) * 4]; for (int i = 0; i < 256; ++i) d += qv[i] * deq(h4, i); sc[t] = d; mxs = std::max(mxs, d); }
        double l = 0; for (int t = 0; t < L; ++t) { double p = std::exp(sc[t] - mxs); l += p; const BlockQ4H64* h4 = &hv[((size_t)t * 2 + kh) * 4]; for (int i = 0; i < 256; ++i) acc[i] += p * deq(h4, i); }
        for (auto& x : acc) x /= l;
        wht(acc);
        for (int i = 0; i < 256; ++i) {
            double va = a[(size_t)m * 4096 + qh * 256 + i], vb = b[(size_t)m * 4096 + qh * 256 + i], vr = acc[i];
            if (!std::isfinite(vb)) { ++bad; continue; }
            se_ab += (va - vb) * (va - vb); sr_a += va * va; mx_ab = std::max(mx_ab, std::fabs(va - vb)); dot += va * vb; na += va * va; nb += vb * vb;
            se_br += (vb - vr) * (vb - vr); se_ar += (va - vr) * (va - vr); sr_r += vr * vr; mx_br = std::max(mx_br, std::fabs(vb - vr));
        }
    }
    out_metrics[0] = std::sqrt(se_ab / std::max(sr_a, 1e-30)); out_metrics[1] = mx_ab; out_metrics[2] = dot / std::sqrt(std::max(na * nb, 1e-30)); out_metrics[3] = bad;
    out_metrics[4] = std::sqrt(se_br / std::max(sr_r, 1e-30)); out_metrics[5] = std::sqrt(se_ar / std::max(sr_r, 1e-30)); out_metrics[6] = mx_br; out_metrics[7] = (double)vram;
    cudaFree(g_as_qrot); cudaFree(g_as_po); cudaFree(g_as_pml);
    g_as_w = sw; g_as_maxm = sm; g_as_nsplit = sn; g_as_qrot = sq; g_as_po = so; g_as_pml = sl;
    cudaFree(kc); cudaFree(vc); cudaFree(q); cudaFree(o_old); cudaFree(o_new); cudaFree(dp);
    return ok && cudaGetLastError() == cudaSuccess ? 0 : 1;
}

void launch_full_attn_batched_step_dpos(
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    int M, const int32_t* d_start_pos, float rope_base, float eps, cudaStream_t stream, int kv_bucket) {
    qk_norm_rope_batched_kernel<<<dim3(18, M), 256, 0, stream>>>(q_full, k_cur, gate_out, q_norm_w, k_norm_w, M, 0, d_start_pos, rope_base, eps);
    kv_write_batched_kernel<<<dim3(2, M), 256, 0, stream>>>(k_cur, v_cur, k_cache, v_cache, M, 0, d_start_pos);
    if (!launch_attn_split(q_full, k_cache, v_cache, attn_out, M, d_start_pos, 1.0f / 16.0f, stream, false, kv_bucket))   // PIPE2_ATTN_SPLIT (既定オフ) なら分割版
        gqa_batched_kernel<<<dim3(16, M), 256, 0, stream>>>(q_full, k_cache, v_cache, attn_out, M, 0, d_start_pos, 1.0f / 16.0f);
}

// --- 6. Router Top-8 Batched & Shared Expert Add Batched ---
template<bool WarpPick=false>
__device__ __forceinline__ void route_rows(const float* __restrict__ logits, int32_t* __restrict__ top_ids, float* __restrict__ top_w, int M, int n_expert) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float wtmp[8], s_max, s_inv; // 最大値/逆数は wtmp と別に置く (wtmp[0] を他 warp が読む前に上書きする競合があった)
    int tid = threadIdx.x;
    const float* lm = logits + (size_t)m * n_expert;
    float val = (tid < n_expert) ? lm[tid] : -1e30f;

    float mx = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if ((tid & 31) == 0) wtmp[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) { float r = wtmp[0]; for (int i = 1; i < 8; ++i) r = fmaxf(r, wtmp[i]); s_max = r; }
    __syncthreads();
    float ex = (tid < n_expert) ? expf(val - s_max) : 0.0f;

    float sm = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
    if ((tid & 31) == 0) wtmp[tid >> 5] = sm;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f; for (int i = 0; i < 8; ++i) s += wtmp[i];
        s_inv = 1.0f / s;
    }
    __syncthreads();
    // 全 256 スレッド並列 Top-8 選出 (従来の tid==0 シリアル 2048 回ループを完全並列化!)
    float my_p = ex * s_inv;
#if __CUDA_ARCH__ >= 800
    if constexpr (WarpPick) {
        // Softmax produces nonnegative values. Reserve zero for removed IDs
        // so underflowed experts still participate in lowest-ID tie breaks.
        __shared__ unsigned prob[256];
        prob[tid] = __float_as_uint(my_p) + 1u;
        __syncthreads();
        if (tid >= 32) return;
        unsigned v[8];
        #pragma unroll
        for (int j=0;j<8;++j) v[j]=prob[tid+32*j];
        float sum=0.f, weight=0.f;
        int expert=0;
        #pragma unroll
        for (int k=0;k<8;++k) {
            unsigned best=0;
            #pragma unroll
            for (int j=0;j<8;++j) best=max(best,v[j]);
            best=__reduce_max_sync(0xffffffffu,best);
            int local=256;
            #pragma unroll
            for (int j=7;j>=0;--j) if(v[j]==best) local=tid+32*j;
            const int chosen=__reduce_min_sync(0xffffffffu,local);
            const float w=__uint_as_float(best-1u);
            sum+=w;
            if(tid==k) { expert=chosen; weight=w; }
            #pragma unroll
            for (int j=0;j<8;++j) if(tid+32*j==chosen) v[j]=0;
        }
        if(tid<8) {
            top_ids[m*8+tid]=expert;
            top_w[m*8+tid]=weight/fmaxf(sum,1e-8f);
        }
        return;
    }
#endif
    int   my_e = tid;
    __shared__ float s_bval[8];
    __shared__ int   s_bidx[8];
    __shared__ float s_sum8;
    __shared__ int   s_pick;
    if (tid == 0) s_sum8 = 0.0f;
    __syncthreads();

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int32_t* ids = top_ids + (size_t)m * 8;
    float*   ws  = top_w   + (size_t)m * 8;

    for (int k = 0; k < 8; ++k) {
        float bv = my_p;
        int   bi = my_e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int   oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bval[warp_id] = bv; s_bidx[warp_id] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = s_bval[0]; int fi = s_bidx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_bval[w] > fv || (s_bval[w] == fv && s_bidx[w] < fi)) { fv = s_bval[w]; fi = s_bidx[w]; }
            }
            ids[k] = fi;
            ws[k]  = fv;
            s_sum8 += fv;
            s_pick = fi; // s_bidx[0] は次の周で warp 0 が上書きするので別変数に置く (読み終わる前に上書きされる競合があった)
        }
        __syncthreads();
        if (tid == s_pick) my_p = -2.0f;
    }
    if (tid < 8) {
        ws[tid] /= fmaxf(s_sum8, 1e-8f);
    }
}
template<bool WarpPick>
__global__ void router_topk8_batched_kernel(const float* __restrict__ logits, int32_t* __restrict__ top_ids, float* __restrict__ top_w, int M, int n_expert) {
    route_rows<WarpPick>(logits,top_ids,top_w,M,n_expert);
}
// One CTA per row. Publish the eight logical IDs before the last CTA
// remaps the entire batch. No spinning or cross-block barrier.
template<bool Lite>
__global__ void verify_cache_kernel(const float* logits,int* ids,float* w,int M,LruState* s) {
    int i=threadIdx.x;
    route_rows<true>(logits,s->logical,w,M,256);
    __syncthreads();
    __shared__ int last;
    if(i==0) {
        unsigned ticket;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(ticket) : "l"(&s->arrivals) : "memory");
        last=(ticket==M-1);
        if(last) s->arrivals=0;
    }
    __syncthreads();
    if(!last) return;
    if constexpr(Lite) {
        plan_small(s,ids,8*M,s->logical);
        return;
    }
    if(i<8*M) ids[i]=reinterpret_cast<volatile int*>(s->logical)[i];
    __syncthreads();
    plan_ids(s,ids,8*M);
}
void fused_verify_router(const float* logits,int* ids,float* w,int M,LruState* s,cudaStream_t st,bool lite) {
    if(lite) verify_cache_kernel<true><<<M,256,0,st>>>(logits,ids,w,M,s);
    else verify_cache_kernel<false><<<M,256,0,st>>>(logits,ids,w,M,s);
}

void launch_router_verify256(const float* logits, int32_t* ids, float* w, int M, cudaStream_t st) {
    router_topk8_batched_kernel<true><<<M,256,0,st>>>(logits,ids,w,M,256);
}

void launch_router_topk8_batched(const float* logits, int32_t* top_ids, float* top_w, int M, int n_expert, cudaStream_t stream) {
    router_topk8_batched_kernel<false><<<M, 256, 0, stream>>>(logits, top_ids, top_w, M, n_expert);
}

template<bool SH_H16>
__global__ void shexp_gate_add_batched_kernel(float* __restrict__ out, const void* __restrict__ shexp, const float* __restrict__ gate_scalars, int M, int n_embd) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float g = 1.0f / (1.0f + expf(-gate_scalars[m]));
    float sv = SH_H16 ? __half2float(__ldg(reinterpret_cast<const __half*>(shexp) + (size_t)m * n_embd + i))
                      : __ldg(reinterpret_cast<const float*>(shexp) + (size_t)m * n_embd + i);
    out[(size_t)m * n_embd + i] += sv * g;
}

void launch_shexp_gate_add_batched(float* out, const void* shexp, const float* gate_scalars, int M, int n_embd, cudaStream_t stream, bool shexp_h16) {
    if (shexp_h16) shexp_gate_add_batched_kernel<true><<<dim3((n_embd + 255) / 256, M), 256, 0, stream>>>(out, shexp, gate_scalars, M, n_embd);
    else           shexp_gate_add_batched_kernel<false><<<dim3((n_embd + 255) / 256, M), 256, 0, stream>>>(out, shexp, gate_scalars, M, n_embd);
}

// --- 7. ゼロスピル版 グルーピング Batched MoE (Prefill M=32..128 専用: 最大 1024 チャンク!) ---
// dedup_scratch レイアウト (10272 int32s = 41 KB):
//   [0]          : num_chunks
//   [16..1039]   : chunk_expert[1024]
//   [1040..2063] : chunk_count[1024] (1..4)
//   [2064..6159] : chunk_me[1024 * 4] (packed (m << 3) | e_idx)
//   [6160..10255]: chunk_w[1024 * 4]  (float reinterpreted)
static constexpr int MOE_OFF_EXP = 16;
static constexpr int MOE_OFF_CNT = 1040;
static constexpr int MOE_OFF_ME  = 2064;
static constexpr int MOE_OFF_W   = 6160;

// Verify has at most 64 chunks. Reuse the unused tail of the expert array.
static constexpr int MOE_OFF_PACK = MOE_OFF_EXP + 64;
static_assert(MOE_OFF_PACK % 2 == 0);
static_assert(MOE_OFF_PACK + 128 <= MOE_OFF_CNT);
template<bool Small = false, bool HeavyFirst = false, bool HitFirst = false, int Pack = 0>
__global__ void moe_group_experts_kernel(
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    int32_t*       __restrict__ scratch,
    int M, const LruState* pending=nullptr) {
    static_assert(!HitFirst || (Small && !HeavyFirst));
    __shared__ unsigned char cold[HitFirst?256:1];
    int tid = threadIdx.x; // 0..255 (1 thread = 1 expert)
    int total_pairs = M * 8; // max 1024 (M <= 128)
    __shared__ int32_t s_ids[Small ? 1 : 1024];
    __shared__ float s_ws[Small ? 64 : 1024];
    __shared__ unsigned masks[2][Small ? 256 : 1];
    int cnt = 0;
    if constexpr (Small) {
        // One bit per original pair, including repeated experts across tokens.
        if constexpr(HitFirst) cold[tid]=0;
        masks[0][tid] = masks[1][tid] = 0;
        __syncthreads();
        if constexpr(HitFirst) {
            if(tid<pending->count) cold[pending->dst[tid]]=1;
        }
        if (tid < total_pairs) {
            unsigned id = (unsigned)top_ids[tid];
            if (id < 256) atomicOr(&masks[tid >> 5][id], 1u << (tid & 31));
            s_ws[tid] = top_w[tid];
        }
        __syncthreads();
        cnt = __popc(masks[0][tid]) + __popc(masks[1][tid]);
    } else {
        for (int i = tid; i < total_pairs; i += 256) {
            s_ids[i] = top_ids[i];
            s_ws[i] = top_w[i];
        }
        __syncthreads();
        for (int i = 0; i < total_pairs; ++i) if (s_ids[i] == tid) ++cnt;
    }
    int n_ch = (cnt + 3) >> 2;

    // 256-thread exclusive prefix sum of n_ch
    int lane = tid & 31;
    int wid  = tid >> 5;
    // M<=8: at most 64 chunks. Four 7-bit fields never carry.
    // Keep each expert contiguous, with larger fan-in at lower grid indices.
    static_assert(!HeavyFirst || Small);
    int shift = HeavyFirst ? 7 * (4 - min(4, max(1, cnt))) : 0;
    if constexpr(HitFirst) shift=cold[tid]?16:0;
    int packed = n_ch << shift;
    int v = packed;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffff, v, off);
        if (lane >= off) v += up;
    }
    __shared__ int warp_sums[8];
    if (lane == 31) warp_sums[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int ws = (lane < 8) ? warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int up = __shfl_up_sync(0xffffffff, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) warp_sums[lane] = ws;
    }
    __syncthreads();
    int excl = (v - packed) + (wid > 0 ? warp_sums[wid - 1] : 0);
    if constexpr(HitFirst) {
        // Two independent prefix sums. Keep the original output pair indices.
        int hits=warp_sums[7]&65535;
        excl=cold[tid]?hits+(excl>>16):(excl&65535);
        if(tid==255) {
            scratch[0]=hits+(warp_sums[7]>>16);
            scratch[1]=hits;
        }
    } else if constexpr (HeavyFirst) {
        const int all = warp_sums[7];
        int earlier = all & ((1 << shift) - 1);
        excl = ((excl >> shift) & 127) + (earlier & 127)
             + ((earlier >> 7) & 127) + ((earlier >> 14) & 127);
        if (tid == 255) scratch[0] = (all & 127) + ((all >> 7) & 127)
                                    + ((all >> 14) & 127) + (all >> 21);
    } else if (tid == 255) scratch[0] = excl + n_ch;

    if (cnt > 0) {
        int32_t* chunk_expert = scratch + MOE_OFF_EXP;
        int32_t* chunk_count  = scratch + MOE_OFF_CNT;
        int32_t* chunk_me     = scratch + MOE_OFF_ME;
        float*   chunk_w      = reinterpret_cast<float*>(scratch + MOE_OFF_W);

        for (int c = 0; c < n_ch; ++c) {
            int out_c = excl + c;
            int take  = cnt - c * 4;
            if (take > 4) take = 4;
            chunk_expert[out_c] = tid;
            chunk_count[out_c]  = take;
        }
        if constexpr (Small) {
            int dst = excl * 4;
            unsigned ids = 0;
            #pragma unroll
            for (int w=0; w<2; ++w) {
                unsigned bits = masks[w][tid];
                while (bits) {
                    const int i = 32*w + __ffs(bits) - 1;
                    if constexpr(Pack) {
                        if(!(dst & 3)) ids=0;
                        ids |= unsigned(i) << (8*(dst & 3));
                        if((dst & 3)==3 || dst+1==excl*4+cnt) {
                            int idx=dst>>2;
                            if constexpr(Pack==1) scratch[MOE_OFF_PACK+idx]=int(ids);
                            else if constexpr(Pack==3) {
                                reinterpret_cast<uint2*>(scratch+MOE_OFF_PACK)[idx]=
                                    make_uint2(tid | (((dst&3)+1)<<8),ids);
                            }
                            else {
                                int take=(dst&3)+1;
                                scratch[MOE_OFF_PACK+2*idx]=tid | (take<<8);
                                scratch[MOE_OFF_PACK+2*idx+1]=int(ids);
                            }
                        }
                    }
                    chunk_me[dst] = i;
                    chunk_w[dst++] = s_ws[i];
                    bits &= bits - 1;
                }
            }
            return;
        }
        int found = 0;
        for (int i = 0; i < total_pairs; ++i) {
            if (s_ids[i] == tid) {
                int out_c = excl + (found >> 2);
                int k     = found & 3;
                chunk_me[out_c * 4 + k] = i;
                chunk_w[out_c * 4 + k]  = s_ws[i];
                ++found;
            }
        }
    }
}

__global__ void moe_q3h128_gu_grouped_kernel(
    const TileQ3H128_16* __restrict__ W_gate,
    const TileQ3H128_16* __restrict__ W_up,
    const __half*        __restrict__ X_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ inter_out,
    int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_ff) return;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c];
    int me[4], m_id[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            me[k]   = scratch[MOE_OFF_ME + c * 4 + k];
            m_id[k] = me[k] >> 3;
        } else {
            me[k] = 0; m_id[k] = 0;
        }
    }

    int n_blks = n_embd >> 7;
    size_t tile_idx = ((size_t)expert * (n_ff >> 4) + (row >> 4)) * n_blks;
    int r_in_t = row & 15;
    const TileQ3H128_16* gp = W_gate + tile_idx;
    const TileQ3H128_16* up = W_up   + tile_idx;
    const uint2* X4 = reinterpret_cast<const uint2*>(X_h16);
    int k4_stride = n_embd >> 2;

    int hi_b   = lane >> 1;
    int hi_sh  = (lane & 1) << 2;
    const uint32_t c1028_u = 0x64046404u;
    const __half2 c1028 = *reinterpret_cast<const __half2*>(&c1028_u);
    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 2
    for (int b = 0; b < n_blks; ++b) {
        const TileQ3H128_16* bg = gp + b;
        float dg = __half2float(__ushort_as_half(__ldg(&bg->d_fp16[r_in_t])));
        uint8_t lg = __ldg(&bg->lo2[r_in_t][lane]);
        uint8_t hg = (__ldg(&bg->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;
        uint32_t g0 = (lg & 0x03) | ((hg & 0x01) << 2);
        uint32_t g1 = ((lg >> 2) & 0x03) | ((hg & 0x02) << 1);
        uint32_t g2 = ((lg >> 4) & 0x03) | ((hg & 0x04));
        uint32_t g3 = ((lg >> 6) & 0x03) | ((hg & 0x08) >> 1);
        __half2 hg01 = q3_pair_to_h2(g0, g1);
        __half2 hg23 = q3_pair_to_h2(g2, g3);

        const TileQ3H128_16* bu = up + b;
        float du = __half2float(__ushort_as_half(__ldg(&bu->d_fp16[r_in_t])));
        uint8_t lu = __ldg(&bu->lo2[r_in_t][lane]);
        uint8_t hu = (__ldg(&bu->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;
        uint32_t u0 = (lu & 0x03) | ((hu & 0x01) << 2);
        uint32_t u1 = ((lu >> 2) & 0x03) | ((hu & 0x02) << 1);
        uint32_t u2 = ((lu >> 4) & 0x03) | ((hu & 0x04));
        uint32_t u3 = ((lu >> 6) & 0x03) | ((hu & 0x08) >> 1);
        __half2 hu01 = q3_pair_to_h2(u0, u1);
        __half2 hu23 = q3_pair_to_h2(u2, u3);

        int x_off = (b << 5) + lane;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                uint2 raw = __ldg(X4 + (size_t)m_id[k] * k4_stride + x_off);
                __half2 x01 = *reinterpret_cast<const __half2*>(&raw.x);
                __half2 x23 = *reinterpret_cast<const __half2*>(&raw.y);
                __half2 sg = __hfma2(hg23, x23, __hmul2(hg01, x01));
                __half2 su = __hfma2(hu23, x23, __hmul2(hu01, x01));
                g_acc[k] += dg * (__half2float(sg.x) + __half2float(sg.y));
                u_acc[k] += du * (__half2float(su.x) + __half2float(su.y));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            float gv = g_acc[k], uv = u_acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_down_sync(0xffffffff, gv, off);
                uv += __shfl_down_sync(0xffffffff, uv, off);
            }
            if (lane == 0) {
                inter_out[(size_t)me[k] * n_ff + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
}

__global__ void moe_q3h128_dn_grouped_kernel(
    const TileQ3H128_16* __restrict__ W_down,
    const __half*        __restrict__ inter_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_embd) return;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c];
    const float* chunk_w = reinterpret_cast<const float*>(scratch + MOE_OFF_W);
    int me[4];
    float ew[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            me[k] = scratch[MOE_OFF_ME + c * 4 + k];
            ew[k] = chunk_w[c * 4 + k];
        } else {
            me[k] = 0; ew[k] = 0.0f;
        }
    }

    int n_blks = n_ff >> 7;
    size_t tile_idx = ((size_t)expert * (n_embd >> 4) + (row >> 4)) * n_blks;
    int r_in_t = row & 15;
    const TileQ3H128_16* dp = W_down + tile_idx;
    const uint2* I4 = reinterpret_cast<const uint2*>(inter_h16);
    int k4_stride = n_ff >> 2;

    int hi_b   = lane >> 1;
    int hi_sh  = (lane & 1) << 2;
    const uint32_t c1028_u = 0x64046404u;
    const __half2 c1028 = *reinterpret_cast<const __half2*>(&c1028_u);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int b = 0; b < n_blks; ++b) {
        const TileQ3H128_16* blk = dp + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16[r_in_t])));
        uint8_t lo = __ldg(&blk->lo2[r_in_t][lane]);
        uint8_t hi = (__ldg(&blk->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;
        uint32_t q0 = (lo & 0x03) | ((hi & 0x01) << 2);
        uint32_t q1 = ((lo >> 2) & 0x03) | ((hi & 0x02) << 1);
        uint32_t q2 = ((lo >> 4) & 0x03) | ((hi & 0x04));
        uint32_t q3 = ((lo >> 6) & 0x03) | ((hi & 0x08) >> 1);
        __half2 hw01 = q3_pair_to_h2(q0, q1);
        __half2 hw23 = q3_pair_to_h2(q2, q3);

        int x_off = (b << 5) + lane;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                uint2 raw = __ldg(I4 + (size_t)me[k] * k4_stride + x_off);
                __half2 x01 = *reinterpret_cast<const __half2*>(&raw.x);
                __half2 x23 = *reinterpret_cast<const __half2*>(&raw.y);
                __half2 s = __hfma2(hw23, x23, __hmul2(hw01, x01));
                acc[k] += d * (__half2float(s.x) + __half2float(s.y));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            float v = acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) out[(size_t)me[k] * n_embd + row] = v * ew[k]; // 部分和バッファ [M*8, n_embd]
        }
    }
}

__global__ void moe_q2h128_gu_grouped_kernel(
    const BlockQ2H128* __restrict__ W_gate,
    const BlockQ2H128* __restrict__ W_up,
    const __half*      __restrict__ X_h16,
    const int32_t*     __restrict__ scratch,
    float*             __restrict__ inter_out,
    int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_ff) return;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c];
    int me[4], m_id[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            me[k]   = scratch[MOE_OFF_ME + c * 4 + k];
            m_id[k] = me[k] >> 3;
        } else {
            me[k] = 0; m_id[k] = 0;
        }
    }

    int n_blks = n_embd >> 7;
    size_t exp_stride = (size_t)n_ff * n_blks;
    const BlockQ2H128* gp = W_gate + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const BlockQ2H128* up = W_up   + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const uint2* X4 = reinterpret_cast<const uint2*>(X_h16);
    int k4_stride = n_embd >> 2;
    bool hi_half = (lane >= 16);

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 2
    for (int b = 0; b < n_blks; ++b) {
        const BlockQ2H128* bg = gp + b;
        float dg = __half2float(__ushort_as_half(__ldg(hi_half ? &bg->d1_fp16 : &bg->d0_fp16)));
        uint8_t qg = __ldg(&bg->qs[lane]);
        float wg0 = dg * ((float)((qg      ) & 3) - 1.5f);
        float wg1 = dg * ((float)((qg >>  2) & 3) - 1.5f);
        float wg2 = dg * ((float)((qg >>  4) & 3) - 1.5f);
        float wg3 = dg * ((float)((qg >>  6) & 3) - 1.5f);

        const BlockQ2H128* bu = up + b;
        float du = __half2float(__ushort_as_half(__ldg(hi_half ? &bu->d1_fp16 : &bu->d0_fp16)));
        uint8_t qu = __ldg(&bu->qs[lane]);
        float wu0 = du * ((float)((qu      ) & 3) - 1.5f);
        float wu1 = du * ((float)((qu >>  2) & 3) - 1.5f);
        float wu2 = du * ((float)((qu >>  4) & 3) - 1.5f);
        float wu3 = du * ((float)((qu >>  6) & 3) - 1.5f);

        int x_off = (b << 5) + lane;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                uint2 raw = __ldg(X4 + (size_t)m_id[k] * k4_stride + x_off);
                float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                g_acc[k] += wg0 * x01.x + wg1 * x01.y + wg2 * x23.x + wg3 * x23.y;
                u_acc[k] += wu0 * x01.x + wu1 * x01.y + wu2 * x23.x + wu3 * x23.y;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            float gv = g_acc[k], uv = u_acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_down_sync(0xffffffff, gv, off);
                uv += __shfl_down_sync(0xffffffff, uv, off);
            }
            if (lane == 0) {
                inter_out[(size_t)me[k] * n_ff + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
}

__global__ void moe_q2h128_dn_grouped_kernel(
    const BlockQ2H128* __restrict__ W_down,
    const __half*      __restrict__ inter_h16,
    const int32_t*     __restrict__ scratch,
    float*             __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_embd) return;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c];
    const float* chunk_w = reinterpret_cast<const float*>(scratch + MOE_OFF_W);
    int me[4];
    float ew[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            me[k] = scratch[MOE_OFF_ME + c * 4 + k];
            ew[k] = chunk_w[c * 4 + k];
        } else {
            me[k] = 0; ew[k] = 0.0f;
        }
    }

    int n_blks = n_ff >> 7;
    size_t exp_stride = (size_t)n_embd * n_blks;
    const BlockQ2H128* dp = W_down + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const uint2* I4 = reinterpret_cast<const uint2*>(inter_h16);
    int k4_stride = n_ff >> 2;
    bool hi_half = (lane >= 16);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int b = 0; b < n_blks; ++b) {
        const BlockQ2H128* blk = dp + b;
        float d = __half2float(__ushort_as_half(__ldg(hi_half ? &blk->d1_fp16 : &blk->d0_fp16)));
        uint8_t q = __ldg(&blk->qs[lane]);
        float w0 = d * ((float)((q      ) & 3) - 1.5f);
        float w1 = d * ((float)((q >>  2) & 3) - 1.5f);
        float w2 = d * ((float)((q >>  4) & 3) - 1.5f);
        float w3 = d * ((float)((q >>  6) & 3) - 1.5f);

        int x_off = (b << 5) + lane;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                uint2 raw = __ldg(I4 + (size_t)me[k] * k4_stride + x_off);
                float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                acc[k] += w0 * x01.x + w1 * x01.y + w2 * x23.x + w3 * x23.y;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            float v = acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) out[(size_t)me[k] * n_embd + row] = v * ew[k]; // 部分和バッファ [M*8, n_embd]
        }
    }
}

// --- 7a. 並列 Batched MoE (M=1..15 Verify/8P用: 16行=16ワープ=TileQ3H128_16 1個まるごと100%コアレス!) ---
__global__ void moe_q3h128_gu_batched_kernel(
    const TileQ3H128_16* __restrict__ W_gate,
    const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ inter_out,
    int n_ff, int n_embd) {
    int m       = blockIdx.z;
    int e_idx   = blockIdx.y;
    int warp_id = threadIdx.x >> 5; // 0..15 (= r_in_t!)
    int lane    = threadIdx.x & 31;
    int tile_r  = blockIdx.x;
    int row     = (tile_r << 4) + warp_id;
    if (row >= n_ff) return;

    int expert = __ldg(top_ids + (size_t)m * 8 + e_idx);
    int n_blks = n_embd >> 7;
    size_t tile_idx = ((size_t)expert * (n_ff >> 4) + tile_r) * n_blks;
    int r_in_t = warp_id;
    const TileQ3H128_16* gp = W_gate + tile_idx;
    const TileQ3H128_16* up = W_up   + tile_idx;
    const uint2* x4 = reinterpret_cast<const uint2*>(X_h16 + (size_t)m * n_embd);

    int hi_b   = lane >> 1;
    int hi_sh  = (lane & 1) << 2;
    const uint32_t c1028_u = 0x64046404u;
    const __half2 c1028 = *reinterpret_cast<const __half2*>(&c1028_u);
    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < n_blks; ++b) {
        uint2 raw = __ldg(x4 + (b << 5) + lane);
        __half2 x01 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 x23 = *reinterpret_cast<const __half2*>(&raw.y);

        const TileQ3H128_16* bg = gp + b;
        float dg = __half2float(__ushort_as_half(__ldg(&bg->d_fp16[r_in_t])));
        uint8_t lg = __ldg(&bg->lo2[r_in_t][lane]);
        uint8_t hg = (__ldg(&bg->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;
        uint32_t g0 = (lg & 0x03) | ((hg & 0x01) << 2);
        uint32_t g1 = ((lg >> 2) & 0x03) | ((hg & 0x02) << 1);
        uint32_t g2 = ((lg >> 4) & 0x03) | ((hg & 0x04));
        uint32_t g3 = ((lg >> 6) & 0x03) | ((hg & 0x08) >> 1);
        __half2 gs = __hmul2(q3_pair_to_h2(g0, g1), x01);
        gs = __hfma2(q3_pair_to_h2(g2, g3), x23, gs);
        g_acc += dg * (__half2float(gs.x) + __half2float(gs.y));

        const TileQ3H128_16* bu = up + b;
        float du = __half2float(__ushort_as_half(__ldg(&bu->d_fp16[r_in_t])));
        uint8_t lu = __ldg(&bu->lo2[r_in_t][lane]);
        uint8_t hu = (__ldg(&bu->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;
        uint32_t u0 = (lu & 0x03) | ((hu & 0x01) << 2);
        uint32_t u1 = ((lu >> 2) & 0x03) | ((hu & 0x02) << 1);
        uint32_t u2 = ((lu >> 4) & 0x03) | ((hu & 0x04));
        uint32_t u3 = ((lu >> 6) & 0x03) | ((hu & 0x08) >> 1);
        __half2 us = __hmul2(q3_pair_to_h2(u0, u1), x01);
        us = __hfma2(q3_pair_to_h2(u2, u3), x23, us);
        u_acc += du * (__half2float(us.x) + __half2float(us.y));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xffffffff, g_acc, off);
        u_acc += __shfl_down_sync(0xffffffff, u_acc, off);
    }
    if (lane == 0) {
        inter_out[((size_t)m * 8 + e_idx) * n_ff + row] = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
    }
}

__global__ void moe_q3h128_dn_batched_kernel(
    const TileQ3H128_16* __restrict__ W_down,
    const __half* __restrict__ inter_h16, // [M, 8, n_ff]
    const int32_t* __restrict__ top_ids,  // [M, 8]
    const float* __restrict__ top_w,      // [M, 8]
    float* __restrict__ out,              // [M, n_embd]
    int n_embd, int n_ff) {
    int m       = blockIdx.y;
    int warp_id = threadIdx.x >> 5; // 0..15 (= r_in_t!)
    int lane    = threadIdx.x & 31;
    int tile_r  = blockIdx.x;
    int row     = (tile_r << 4) + warp_id;
    if (row >= n_embd) return;

    int n_blks = n_ff >> 7;
    int r_in_t = warp_id;
    int hi_b   = lane >> 1;
    int hi_sh  = (lane & 1) << 2;

    const uint32_t c1028_u = 0x64046404u;
    const __half2 c1028 = *reinterpret_cast<const __half2*>(&c1028_u);
    float total = 0.0f;
    #pragma unroll
    for (int e_idx = 0; e_idx < 8; ++e_idx) {
        int expert = __ldg(top_ids + (size_t)m * 8 + e_idx);
        float ew   = __ldg(top_w   + (size_t)m * 8 + e_idx);
        size_t tile_idx = ((size_t)expert * (n_embd >> 4) + tile_r) * n_blks;
        const TileQ3H128_16* dp = W_down + tile_idx;
        const uint2* x4 = reinterpret_cast<const uint2*>(inter_h16 + ((size_t)m * 8 + e_idx) * n_ff);
        float acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < n_blks; ++b) {
            const TileQ3H128_16* blk = dp + b;
            float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16[r_in_t])));
            uint8_t lo = __ldg(&blk->lo2[r_in_t][lane]);
            uint8_t hi = (__ldg(&blk->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;
            uint32_t q0 = (lo & 0x03) | ((hi & 0x01) << 2);
            uint32_t q1 = ((lo >> 2) & 0x03) | ((hi & 0x02) << 1);
            uint32_t q2 = ((lo >> 4) & 0x03) | ((hi & 0x04));
            uint32_t q3 = ((lo >> 6) & 0x03) | ((hi & 0x08) >> 1);
            uint2 raw = __ldg(x4 + (b << 5) + lane);
            __half2 x01 = *reinterpret_cast<const __half2*>(&raw.x);
            __half2 x23 = *reinterpret_cast<const __half2*>(&raw.y);
            __half2 s = __hmul2(q3_pair_to_h2(q0, q1), x01);
            s = __hfma2(q3_pair_to_h2(q2, q3), x23, s);
            acc += d * (__half2float(s.x) + __half2float(s.y));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) total += acc * ew;
    }
    if (lane == 0) out[(size_t)m * n_embd + row] = total;
}

// --- 7b. Prefill 専用: wmma FP16 Tensor Core MoE (MAX_CHUNK=32, M<=1024 -> max 8192 pairs, max 512 chunks!) ---
// dedup_scratch レイアウト (20480 int32s 内に収容):
//   [0]           : num_chunks
//   [16..527]     : chunk_expert[512]
//   [528..1039]   : chunk_count[512] (1..32)
//   [1040..1551]  : chunk_off[512]   (offset into me_list / w_list)
//   [1552..9743]  : me_list[8192]
//   [9744..17935] : w_list[8192] (float)
// M<=4096: pairs<=32768, chunks <= 32768/32 + 256 = 1280 (枠は 1536、配置は 72000 int32 内。12-12 に 2 チャンクまとめ試験のため拡大)
static constexpr int WMMA_OFF_EXP = 16;
static constexpr int WMMA_OFF_CNT = 16 + 1536;
static constexpr int WMMA_OFF_OFF = 16 + 1536 * 2;
static constexpr int WMMA_OFF_ME  = 16 + 1536 * 3;
static constexpr int WMMA_OFF_W   = 16 + 1536 * 3 + 32768;

template<int CHUNK>
__global__ void moe_group_experts_wmma_kernel(
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    int32_t*       __restrict__ scratch,
    int M) {
    int tid = threadIdx.x; // 0..255
    int total_pairs = M * 8; // max 8192 (M <= 1024)
    const int32_t* s_ids = top_ids; // M<=2048 で 64KB になるので smem に写さず直接読む

    // エキスパートごとの件数 (共有メモリの atomic で数える。旧: 全スレッドが全件をなめていた)
    __shared__ int s_cnt[256], s_pos[256], s_exi[256];
    s_cnt[tid] = 0; s_pos[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) atomicAdd(&s_cnt[s_ids[i]], 1);
    __syncthreads();
    int cnt = s_cnt[tid];
    int n_ch = (cnt + CHUNK - 1) / CHUNK;

    int lane = tid & 31;
    int wid  = tid >> 5;
    // Exclusive prefix sum for both n_ch (chunks) and cnt (item offsets)
    int vc = n_ch, vi = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xffffffff, vc, off);
        int ui = __shfl_up_sync(0xffffffff, vi, off);
        if (lane >= off) { vc += uc; vi += ui; }
    }
    __shared__ int ws_c[8], ws_i[8];
    if (lane == 31) { ws_c[wid] = vc; ws_i[wid] = vi; }
    __syncthreads();
    if (wid == 0) {
        int wc = (lane < 8) ? ws_c[lane] : 0;
        int wi = (lane < 8) ? ws_i[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int uc = __shfl_up_sync(0xffffffff, wc, off);
            int ui = __shfl_up_sync(0xffffffff, wi, off);
            if (lane >= off) { wc += uc; wi += ui; }
        }
        if (lane < 8) { ws_c[lane] = wc; ws_i[lane] = wi; }
    }
    __syncthreads();
    int excl_c = (vc - n_ch) + (wid > 0 ? ws_c[wid - 1] : 0);
    int excl_i = (vi - cnt)  + (wid > 0 ? ws_i[wid - 1] : 0);
    if (tid == 255) scratch[0] = excl_c + n_ch;

    if (cnt > 0) {
        int32_t* c_exp = scratch + WMMA_OFF_EXP;
        int32_t* c_cnt = scratch + WMMA_OFF_CNT;
        int32_t* c_off = scratch + WMMA_OFF_OFF;
        int32_t* l_me  = scratch + WMMA_OFF_ME;
        float*   l_w   = reinterpret_cast<float*>(scratch + WMMA_OFF_W);

        for (int c = 0; c < n_ch; ++c) {
            int take = cnt - c * CHUNK;
            if (take > CHUNK) take = CHUNK;
            c_exp[excl_c + c] = tid;
            c_cnt[excl_c + c] = take;
            c_off[excl_c + c] = excl_i + c * CHUNK;
        }
    }
    s_exi[tid] = excl_i;
    __syncthreads();
    {
        int32_t* l_me = scratch + WMMA_OFF_ME;
        float*   l_w  = reinterpret_cast<float*>(scratch + WMMA_OFF_W);
        // 全スレッドで並べる。リスト内の順序は行ごとに独立な計算なので結果に影響しない
        for (int i = tid; i < total_pairs; i += 256) {
            int e = s_ids[i];
            int q = s_exi[e] + atomicAdd(&s_pos[e], 1);
            l_me[q] = i;
            l_w[q]  = __ldg(top_w + i);
        }
    }
}

static constexpr int WMMA_SMEM_LD_X = 136; // 128 + 8 half パディング (s_X: 16x136 = 4.35 KB)
static constexpr int WMMA_SMEM_LD_W = 72;  // 64 + 8 half パディング (s_W: 64x72 = 9.22 KB, 計 13.57 KB -> 7 blocks/SM!)

__device__ __forceinline__ void dequant_q3h_half_from_reg(
    __half2 d2, uint4 lo16, uint2 hi8, int half_idx, __half* __restrict__ s_W_warp, int lane) {
    // 1回だけ uint4(512B連続) + uint2(256B連続) で読んだレジスタから __shfl_xor_sync で 32スレッド全稼働展開!
    int r = lane >> 1;
    int h = lane & 1;
    uint32_t lx, ly, hi4;
    if (half_idx == 0) {
        uint32_t sh_x = __shfl_xor_sync(0xffffffff, lo16.z, 1);
        uint32_t sh_y = __shfl_xor_sync(0xffffffff, lo16.w, 1);
        uint32_t sh_h = __shfl_xor_sync(0xffffffff, hi8.y,  1);
        lx  = (h == 0) ? lo16.x : sh_x;
        ly  = (h == 0) ? lo16.y : sh_y;
        hi4 = (h == 0) ? hi8.x  : sh_h;
    } else {
        uint32_t sh_x = __shfl_xor_sync(0xffffffff, lo16.x, 1);
        uint32_t sh_y = __shfl_xor_sync(0xffffffff, lo16.y, 1);
        uint32_t sh_h = __shfl_xor_sync(0xffffffff, hi8.x,  1);
        lx  = (h == 0) ? sh_x : lo16.z;
        ly  = (h == 0) ? sh_y : lo16.w;
        hi4 = (h == 0) ? sh_h : hi8.y;
    }

    const uint32_t c1028_u = 0x64046404u;
    const __half2 c1028 = *reinterpret_cast<const __half2*>(&c1028_u);
    uint2* dst_row = reinterpret_cast<uint2*>(s_W_warp + r * WMMA_SMEM_LD_W) + (h << 3);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t lo = ((k < 4) ? (lx >> (k << 3)) : (ly >> ((k - 4) << 3))) & 0xFFu;
        uint32_t hi = (hi4 >> (k << 2)) & 0x0Fu;
        uint32_t q0 = (lo & 0x03u)        | ((hi & 0x01u) << 2);
        uint32_t q1 = ((lo >> 2) & 0x03u) | ((hi & 0x02u) << 1);
        uint32_t q2 = ((lo >> 4) & 0x03u) | ((hi & 0x04u)     );
        uint32_t q3 = ((lo >> 6) & 0x03u) | ((hi & 0x08u) >> 1);
        __half2 h01 = __hmul2(d2, q3_pair_to_h2(q0, q1));
        __half2 h23 = __hmul2(d2, q3_pair_to_h2(q2, q3));
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&h01);
        packed.y = *reinterpret_cast<uint32_t*>(&h23);
        dst_row[k] = packed;
    }
}

template<typename AccT>
__global__ void moe_q3h128_gu_wmma_kernel(
    const TileQ3H128_16* __restrict__ W_gate,
    const TileQ3H128_16* __restrict__ W_up,
    const __half*        __restrict__ X_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ inter_out,
    int n_ff, int n_embd) {
    // 8 warps (256 threads): warps 0..3 = W_gate, warps 4..7 = W_up -> 2 accumulators/warp (スピルゼロで WMMA_CHUNK=32!)
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    if (row_base >= n_ff) return;

    int tid     = threadIdx.x; // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    bool is_up  = (warp_id >= 4);
    int w_row   = (warp_id & 3) * 16;

    int expert = scratch[WMMA_OFF_EXP + c];
    int cnt    = scratch[WMMA_OFF_CNT + c]; // 1..32
    int off    = scratch[WMMA_OFF_OFF + c];

    __shared__ int32_t s_me[32];
    __shared__ int32_t s_m[32];
    if (tid < 32) {
        if (tid < cnt) {
            int me = scratch[WMMA_OFF_ME + off + tid];
            s_me[tid] = me;
            s_m[tid]  = me >> 3;
        } else {
            s_me[tid] = 0;
            s_m[tid]  = 0;
        }
    }
    __syncthreads();

    __shared__ __half s_X[32][WMMA_SMEM_LD_X];  // 8.7 KB
    __shared__ __half s_W[128][WMMA_SMEM_LD_W]; // 18.4 KB (warps 0..7 独立)

    int n_blks = n_embd >> 7;
    size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int k8_stride = n_embd >> 3;
    const bool has_hi = (cnt > 16);

    wmma::fragment<wmma::accumulator, 16, 16, 16, AccT> f0, f1;
    wmma::fill_fragment(f0, (AccT)0.0f);
    if (has_hi) wmma::fill_fragment(f1, (AccT)0.0f);

    __half* s_W_warp = &s_W[warp_id * 16][0];
    for (int b = 0; b < n_blks; ++b) {
        // 256スレッドで s_X[0..15] (1 uint4/thread), has_hi なら s_X[16..31] (+1 uint4/thread)
        {
            int k_tok = tid >> 4; // 0..15
            int col8  = tid & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        if (has_hi) {
            int k_tok = 16 + (tid >> 4); // 16..31
            int col8  = tid & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        __syncthreads();

        // 16行×128要素を 3命令 (uint4 512B + uint2 256B + uint16 32B) で一括 100% コアレスロード!
        const TileQ3H128_16* tile = w_exp + (size_t)((row_base + w_row) >> 4) * n_blks + b;
        __half2 d2_w = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[lane >> 1])));
        uint4 lo16_w = __ldg(reinterpret_cast<const uint4*>(tile->lo2[lane >> 1] + ((lane & 1) << 4)));
        uint2 hi8_w  = __ldg(reinterpret_cast<const uint2*>(tile->hi1[lane >> 1] + ((lane & 1) << 3)));

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int x_off = half_idx * 64;
            __syncwarp(); // 前の周の WMMA 読み込みが warp 内で終わってから s_W を上書きする
            dequant_q3h_half_from_reg(d2_w, lo16_w, hi8_w, half_idx, s_W_warp, lane);
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0;
                wmma::load_matrix_sync(fa,  s_W_warp + kk,      WMMA_SMEM_LD_W);
                wmma::load_matrix_sync(fb0, &s_X[0][x_off + kk], WMMA_SMEM_LD_X);
                wmma::mma_sync(f0, fa, fb0, f0);
                if (has_hi) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb1;
                    wmma::load_matrix_sync(fb1, &s_X[16][x_off + kk], WMMA_SMEM_LD_X);
                    wmma::mma_sync(f1, fa, fb1, f1);
                }
            }
        }
        __syncthreads();
    }

    // Reuse s_W (18.4 KB) for AccT s_og[64][32] + s_ou[64][32] (8 KB for half / 16 KB for float)
    AccT* s_og = reinterpret_cast<AccT*>(&s_W[0][0]);
    AccT* s_ou = s_og + 64 * 32;
    AccT* dst_o = is_up ? s_ou : s_og;
    wmma::store_matrix_sync(dst_o + w_row * 32,      f0, 32, wmma::mem_row_major);
    if (has_hi) wmma::store_matrix_sync(dst_o + w_row * 32 + 16, f1, 32, wmma::mem_row_major);
    __syncthreads();

    int r_out = tid & 63;
    int k_par = tid >> 6; // 0..3
    for (int k = k_par; k < cnt; k += 4) {
        float g = (float)s_og[r_out * 32 + k];
        float u = (float)s_ou[r_out * 32 + k];
        inter_out[(size_t)s_me[k] * n_ff + row_base + r_out] = (g / (1.0f + expf(-g))) * u;
    }
}

// ---- MoE gate/up (Q3H128): 重みを smem を通さずレジスタで直接 mma の A 断片にする版 ----
// 1 block = 8 warp: warp 0-3 = gate の 16 行ずつ, warp 4-7 = up の同じ行。トークンは最大 32 (CHUNK)。
// mma m16n8k16 (FP16 累積) を 128 要素ごとに FP32 へ足す。
__device__ __forceinline__ void moe_mma16(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void moe_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
// lo/hi: 1 行分 (lo2 32B = 8 語, hi1 16B = 4 語)。ks (0..7) の A 断片の 2 つの half2 (要素 16ks+2t,+1 と +8,+9) を返す
__device__ __forceinline__ void q3_frag_pair(const uint32_t* lo, const uint32_t* hi, int ks, int t, const uint32_t* s_lut, __half2 d2,
                                             uint32_t& x0, uint32_t& x1) {
    uint32_t lw = lo[ks] >> (4 * t);
    uint32_t hw = hi[ks >> 1] >> ((ks & 1) * 16 + 2 * t);
    uint32_t q0 = (lw & 3u) | ((hw & 1u) << 2), q1 = ((lw >> 2) & 3u) | ((hw & 2u) << 1);
    uint32_t q2 = ((lw >> 16) & 3u) | (((hw >> 8) & 1u) << 2), q3 = ((lw >> 18) & 3u) | (((hw >> 8) & 2u) << 1);
    uint32_t u0 = s_lut[q0 | (q1 << 3)], u1 = s_lut[q2 | (q3 << 3)];
    __half2 h0 = __hmul2(d2, *reinterpret_cast<const __half2*>(&u0));
    __half2 h1 = __hmul2(d2, *reinterpret_cast<const __half2*>(&u1));
    x0 = *reinterpret_cast<uint32_t*>(&h0); x1 = *reinterpret_cast<uint32_t*>(&h1);
}
__global__ void __launch_bounds__(256, 4) moe_q3h128_gu_mma_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 16;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[32][WMMA_SMEM_LD_X];
    __shared__ float s_ou[64][33];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    const int k8_stride = n_embd >> 3;
    const bool has_hi = cnt > 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < (has_hi ? 512 : 256); i += 256) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        const TileQ3H128_16* tile = w_exp + b;
        uint32_t loA[8], loB[8], hiA[4], hiB[4];
        { const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
          uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), w0 = __ldg(pb), w1 = __ldg(pb + 1);
          loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w;
          loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w;
          uint4 h0 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g])), h1 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8]));
          hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; }
        const __half2 dA = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g])));
        const __half2 dB = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
        __syncthreads();
        uint32_t hacc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0, a1, a2, a3;
            q3_frag_pair(loA, hiA, ks, t, s_lut, dA, a0, a2);
            q3_frag_pair(loB, hiB, ks, t, s_lut, dB, a1, a3);
            uint32_t b0, b1, b2, b3;
            moe_ldsm4(b0, b1, b2, b3, &s_X[xt][ks * 16 + xc]);
            moe_mma16(hacc[0], a0, a1, a2, a3, b0, b1);
            moe_mma16(hacc[1], a0, a1, a2, a3, b2, b3);
            if (has_hi) {
                moe_ldsm4(b0, b1, b2, b3, &s_X[16 + xt][ks * 16 + xc]);
                moe_mma16(hacc[2], a0, a1, a2, a3, b0, b1);
                moe_mma16(hacc[3], a0, a1, a2, a3, b2, b3);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
            float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
            acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y;
        }
    }
    // up の結果を smem へ、gate の warp が SiLU(gate) * up を書く
    if (is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int k = nt * 8 + 2 * t;
            s_ou[w_row + g][k] = acc[nt][0]; s_ou[w_row + g][k + 1] = acc[nt][1];
            s_ou[w_row + g + 8][k] = acc[nt][2]; s_ou[w_row + g + 8][k + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (!is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) {
                    float gv = acc[nt][e];
                    inter_out[(size_t)s_me[k] * n_ff + row_base + r] = (gv / (1.0f + expf(-gv))) * s_ou[r][k];
                }
            }
        }
    }
}
template <int DIAG>
__global__ void __launch_bounds__(256, (DIAG >= 4 ? DIAG - 2 : 1)) moe_q3h128_gu_mma_diag_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 16;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[32][WMMA_SMEM_LD_X];
    __shared__ float s_ou[64][33];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    const int k8_stride = n_embd >> 3;
    const bool has_hi = cnt > 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < (has_hi ? 512 : 256); i += 256) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        const TileQ3H128_16* tile = w_exp + b;
        uint32_t loA[8], loB[8], hiA[4], hiB[4];
        { const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
          uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), w0 = __ldg(pb), w1 = __ldg(pb + 1);
          loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w;
          loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w;
          uint4 h0 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g])), h1 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8]));
          hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; }
        const __half2 dA = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g])));
        const __half2 dB = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
        __syncthreads();
        uint32_t hacc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0, a1, a2, a3;
            if (DIAG < 4 && (DIAG & 1)) { a0 = loA[ks] & 0x3bff3bffu; a2 = hiA[ks & 3] & 0x3bff3bffu; a1 = loB[ks] & 0x3bff3bffu; a3 = hiB[ks & 3] & 0x3bff3bffu; }
            else { q3_frag_pair(loA, hiA, ks, t, s_lut, dA, a0, a2);
            q3_frag_pair(loB, hiB, ks, t, s_lut, dB, a1, a3); }
            uint32_t b0, b1, b2, b3;
            moe_ldsm4(b0, b1, b2, b3, &s_X[xt][ks * 16 + xc]);
            if (DIAG < 4 && (DIAG & 2)) { hacc[0][0] ^= a0 ^ a1 ^ b0; hacc[1][0] ^= a2 ^ a3 ^ b2; }
            else {
            moe_mma16(hacc[0], a0, a1, a2, a3, b0, b1);
            moe_mma16(hacc[1], a0, a1, a2, a3, b2, b3);
            if (has_hi) {
                moe_ldsm4(b0, b1, b2, b3, &s_X[16 + xt][ks * 16 + xc]);
                moe_mma16(hacc[2], a0, a1, a2, a3, b0, b1);
                moe_mma16(hacc[3], a0, a1, a2, a3, b2, b3);
            } }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
            float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
            acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y;
        }
    }
    // up の結果を smem へ、gate の warp が SiLU(gate) * up を書く
    if (is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int k = nt * 8 + 2 * t;
            s_ou[w_row + g][k] = acc[nt][0]; s_ou[w_row + g][k + 1] = acc[nt][1];
            s_ou[w_row + g + 8][k] = acc[nt][2]; s_ou[w_row + g + 8][k + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (!is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) {
                    float gv = acc[nt][e];
                    inter_out[(size_t)s_me[k] * n_ff + row_base + r] = (gv / (1.0f + expf(-gv))) * s_ou[r][k];
                }
            }
        }
    }
}
static int q3_mma_mask() { // 診断: 1=gu, 2=dn (Q3 down の層)
    static const int v = std::getenv("PIPE2_Q3_MMA") ? atoi(std::getenv("PIPE2_Q3_MMA")) : 3;
    return v;
}
static bool moe_gu_mma_on() {
    static const bool v = !(std::getenv("PIPE2_MOE_MMA") && atoi(std::getenv("PIPE2_MOE_MMA")) == 0);
    return v;
}
// ---- MoE down (Q3H128 タイル): gu の mma 版と同じ展開で、4 warp x 16 行、トークン最大 32 ----
template<typename OT>
__global__ void __launch_bounds__(128) moe_q3h128_dn_mma_kernel(
    const TileQ3H128_16* __restrict__ W_down, const __half* __restrict__ inter_h16,
    const int32_t* __restrict__ scratch, OT* __restrict__ out, int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    const int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);
    __shared__ int32_t s_me[32];
    __shared__ float s_ew[32];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[32][WMMA_SMEM_LD_X];
    if (tid < 32) { bool v = tid < cnt; s_me[tid] = v ? scratch[WMMA_OFF_ME + off + tid] : 0; s_ew[tid] = v ? l_w[off + tid] : 0.f; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_ff >> 7;
    const int w_row = warp * 16;
    const TileQ3H128_16* tiles = W_down + (size_t)expert * (size_t)(n_embd >> 4) * n_blks + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    const int k8_stride = n_ff >> 3;
    const bool has_hi = cnt > 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < (has_hi ? 512 : 256); i += 128) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        const TileQ3H128_16* tile = tiles + b;
        uint32_t loA[8], loB[8], hiA[4], hiB[4];
        { const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
          uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), w0 = __ldg(pb), w1 = __ldg(pb + 1);
          loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w;
          loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w;
          uint4 h0 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g])), h1 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8]));
          hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; }
        const __half2 dA = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g])));
        const __half2 dB = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
        __syncthreads();
        uint32_t hacc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0, a1, a2, a3;
            q3_frag_pair(loA, hiA, ks, t, s_lut, dA, a0, a2);
            q3_frag_pair(loB, hiB, ks, t, s_lut, dB, a1, a3);
            uint32_t b0, b1, b2, b3;
            moe_ldsm4(b0, b1, b2, b3, &s_X[xt][ks * 16 + xc]);
            moe_mma16(hacc[0], a0, a1, a2, a3, b0, b1);
            moe_mma16(hacc[1], a0, a1, a2, a3, b2, b3);
            if (has_hi) {
                moe_ldsm4(b0, b1, b2, b3, &s_X[16 + xt][ks * 16 + xc]);
                moe_mma16(hacc[2], a0, a1, a2, a3, b0, b1);
                moe_mma16(hacc[3], a0, a1, a2, a3, b2, b3);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
            float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
            acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y;
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
            if (k < cnt) out[(size_t)s_me[k] * n_embd + row_base + r] = (OT)(acc[nt][e] * s_ew[k]);
        }
    }
}

template<typename AccT>
__global__ void moe_q3h128_dn_wmma_kernel(
    const TileQ3H128_16* __restrict__ W_down,
    const __half*        __restrict__ inter_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    if (row_base >= n_embd) return;

    int tid     = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    int expert = scratch[WMMA_OFF_EXP + c];
    int cnt    = scratch[WMMA_OFF_CNT + c]; // 1..32
    int off    = scratch[WMMA_OFF_OFF + c];
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);

    __shared__ int32_t s_me[32];
    __shared__ float   s_ew[32];
    if (tid < 32) {
        if (tid < cnt) {
            s_me[tid] = scratch[WMMA_OFF_ME + off + tid];
            s_ew[tid] = l_w[off + tid];
        } else {
            s_me[tid] = 0;
            s_ew[tid] = 0.0f;
        }
    }
    __syncthreads();

    __shared__ __half s_X[32][WMMA_SMEM_LD_X]; // 8.7 KB
    __shared__ __half s_W[64][WMMA_SMEM_LD_W]; // 9.2 KB (計 17.9 KB!)

    int n_blks = n_ff >> 7;
    size_t exp_stride = (size_t)(n_embd >> 4) * n_blks;
    const TileQ3H128_16* dp_exp = W_down + (size_t)expert * exp_stride;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    int k8_stride = n_ff >> 3;
    const bool has_hi = (cnt > 16);

    wmma::fragment<wmma::accumulator, 16, 16, 16, AccT> fd0, fd1;
    wmma::fill_fragment(fd0, (AccT)0.0f);
    if (has_hi) wmma::fill_fragment(fd1, (AccT)0.0f);

    int w_row = warp_id * 16;
    __half* s_W_warp = &s_W[w_row][0];
    for (int b = 0; b < n_blks; ++b) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx8 = it * 128 + tid;
            int k_tok = idx8 >> 4;
            int col8  = idx8 & 15;
            uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        if (has_hi) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx8 = it * 128 + tid;
                int k_tok = 16 + (idx8 >> 4);
                int col8  = idx8 & 15;
                uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
            }
        }
        __syncthreads();

        const TileQ3H128_16* tile = dp_exp + (size_t)((row_base + w_row) >> 4) * n_blks + b;
        __half2 d2_w = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[lane >> 1])));
        uint4 lo16_w = __ldg(reinterpret_cast<const uint4*>(tile->lo2[lane >> 1] + ((lane & 1) << 4)));
        uint2 hi8_w  = __ldg(reinterpret_cast<const uint2*>(tile->hi1[lane >> 1] + ((lane & 1) << 3)));

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int x_off = half_idx * 64;
            __syncwarp(); // 前の周の WMMA 読み込みが warp 内で終わってから s_W を上書きする
            dequant_q3h_half_from_reg(d2_w, lo16_w, hi8_w, half_idx, s_W_warp, lane);
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0;
                wmma::load_matrix_sync(fa,  &s_W[w_row][kk],     WMMA_SMEM_LD_W);
                wmma::load_matrix_sync(fb0, &s_X[0][x_off + kk], WMMA_SMEM_LD_X);
                wmma::mma_sync(fd0, fa, fb0, fd0);
                if (has_hi) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb1;
                    wmma::load_matrix_sync(fb1, &s_X[16][x_off + kk], WMMA_SMEM_LD_X);
                    wmma::mma_sync(fd1, fa, fb1, fd1);
                }
            }
        }
        __syncthreads();
    }

    // Reuse s_W (9.2 KB) for AccT s_od[64][32] (4 KB for half / 8 KB for float)
    AccT* s_od = reinterpret_cast<AccT*>(&s_W[0][0]);
    wmma::store_matrix_sync(s_od + w_row * 32,      fd0, 32, wmma::mem_row_major);
    if (has_hi) wmma::store_matrix_sync(s_od + w_row * 32 + 16, fd1, 32, wmma::mem_row_major);
    __syncthreads();

    int r_out = tid & 63;
    int k_par = tid >> 6; // 0 or 1
    for (int k = k_par; k < cnt; k += 2) {
        out[(size_t)s_me[k] * n_embd + row_base + r_out] = (float)s_od[r_out * 32 + k] * s_ew[k]; // 部分和バッファ [M*8, n_embd]
    }
}

__device__ __forceinline__ void dequant_q2h_16rows_half_warp(
    const BlockQ2H128* __restrict__ W_exp, int w_row_base, int b, int n_blks,
    int half_idx, __half* __restrict__ s_W_warp, int lane) {
    // 1 warp (32 threads) で 2 行同時 × 8 回 = 16 行の 64 要素を IEEE754 FP16 マジック定数変換!
    int sub_r = lane >> 4;
    int sub_l = lane & 15;
    int lb    = (half_idx << 4) + sub_l;
    const uint32_t c513_5_u = 0x60036003u; // (513.5, 513.5) in FP16
    const __half2 c513_5 = *reinterpret_cast<const __half2*>(&c513_5_u);
    #pragma unroll
    for (int rr = 0; rr < 16; rr += 2) {
        int r_local = rr + sub_r;
        const BlockQ2H128* blk = W_exp + (size_t)(w_row_base + r_local) * n_blks + b;
        __half2 d2 = __half2half2(__ushort_as_half(__ldg(half_idx ? &blk->d1_fp16 : &blk->d0_fp16)));
        uint8_t q = __ldg(&blk->qs[lb]);
        uint32_t q0 = (uint32_t)((q      ) & 3) << 1;
        uint32_t q1 = (uint32_t)((q >>  2) & 3) << 1;
        uint32_t q2 = (uint32_t)((q >>  4) & 3) << 1;
        uint32_t q3 = (uint32_t)((q >>  6) & 3) << 1;
        uint32_t u01 = 0x60006000u | q0 | (q1 << 16);
        uint32_t u23 = 0x60006000u | q2 | (q3 << 16);
        __half2 h01 = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&u01), c513_5));
        __half2 h23 = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&u23), c513_5));
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&h01);
        packed.y = *reinterpret_cast<uint32_t*>(&h23);
        reinterpret_cast<uint2*>(s_W_warp + r_local * WMMA_SMEM_LD_W)[sub_l] = packed;
    }
}

__global__ void moe_q2h128_gu_wmma_kernel(
    const BlockQ2H128* __restrict__ W_gate,
    const BlockQ2H128* __restrict__ W_up,
    const __half*      __restrict__ X_h16,
    const int32_t*     __restrict__ scratch,
    float*             __restrict__ inter_out,
    int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    if (row_base >= n_ff) return;

    int tid     = threadIdx.x; // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    bool is_up  = (warp_id >= 4);
    int w_row   = (warp_id & 3) * 16;

    int expert = scratch[WMMA_OFF_EXP + c];
    int cnt    = scratch[WMMA_OFF_CNT + c];
    int off    = scratch[WMMA_OFF_OFF + c];

    __shared__ int32_t s_me[32];
    __shared__ int32_t s_m[32];
    if (tid < 32) {
        if (tid < cnt) {
            int me = scratch[WMMA_OFF_ME + off + tid];
            s_me[tid] = me;
            s_m[tid]  = me >> 3;
        } else {
            s_me[tid] = 0;
            s_m[tid]  = 0;
        }
    }
    __syncthreads();

    __shared__ __half s_X[32][WMMA_SMEM_LD_X];
    __shared__ __half s_W[128][WMMA_SMEM_LD_W];

    int n_blks = n_embd >> 7;
    size_t exp_stride = (size_t)n_ff * n_blks;
    const BlockQ2H128* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int k8_stride = n_embd >> 3;
    const bool has_hi = (cnt > 16);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> f0, f1;
    wmma::fill_fragment(f0, 0.0f);
    if (has_hi) wmma::fill_fragment(f1, 0.0f);

    __half* s_W_warp = &s_W[warp_id * 16][0];
    for (int b = 0; b < n_blks; ++b) {
        {
            int k_tok = tid >> 4;
            int col8  = tid & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        if (has_hi) {
            int k_tok = 16 + (tid >> 4);
            int col8  = tid & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        __syncthreads();

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int x_off = half_idx * 64;
            __syncwarp(); // 前の周の WMMA 読み込みが warp 内で終わってから s_W を上書きする
            dequant_q2h_16rows_half_warp(w_exp, row_base + w_row, b, n_blks, half_idx, s_W_warp, lane);
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0;
                wmma::load_matrix_sync(fa,  s_W_warp + kk,       WMMA_SMEM_LD_W);
                wmma::load_matrix_sync(fb0, &s_X[0][x_off + kk], WMMA_SMEM_LD_X);
                wmma::mma_sync(f0, fa, fb0, f0);
                if (has_hi) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb1;
                    wmma::load_matrix_sync(fb1, &s_X[16][x_off + kk], WMMA_SMEM_LD_X);
                    wmma::mma_sync(f1, fa, fb1, f1);
                }
            }
        }
        __syncthreads();
    }

    float* s_og = reinterpret_cast<float*>(&s_W[0][0]);
    float* s_ou = s_og + 64 * 32;
    float* dst_o = is_up ? s_ou : s_og;
    wmma::store_matrix_sync(dst_o + w_row * 32,      f0, 32, wmma::mem_row_major);
    if (has_hi) wmma::store_matrix_sync(dst_o + w_row * 32 + 16, f1, 32, wmma::mem_row_major);
    __syncthreads();

    int r_out = tid & 63;
    int k_par = tid >> 6; // 0..3
    for (int k = k_par; k < cnt; k += 4) {
        float g = s_og[r_out * 32 + k];
        float u = s_ou[r_out * 32 + k];
        inter_out[(size_t)s_me[k] * n_ff + row_base + r_out] = (g / (1.0f + expf(-g))) * u;
    }
}

// ---- MoE gate/up/down (Q3H128) mma 版のトークン数可変 (CH = 32/64)。CH=64 で 1 回の重み展開を最大 64 トークンに使う ----
#define Q3_LOAD_TILE(tile) \
        uint32_t loA[8], loB[8], hiA[4], hiB[4]; \
        { const uint4* pa = reinterpret_cast<const uint4*>((tile)->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>((tile)->lo2[g + 8]); \
          uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), w0 = __ldg(pb), w1 = __ldg(pb + 1); \
          loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w; \
          loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w; \
          uint4 h0 = __ldg(reinterpret_cast<const uint4*>((tile)->hi1[g])), h1 = __ldg(reinterpret_cast<const uint4*>((tile)->hi1[g + 8])); \
          hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; } \
        const __half2 dA = __half2half2(__ushort_as_half(__ldg(&(tile)->d_fp16[g]))); \
        const __half2 dB = __half2half2(__ushort_as_half(__ldg(&(tile)->d_fp16[g + 8])));
// 1 タイル (16 行 x 128) をトークン ng*16 個に掛ける。結果は acc[CH/8][4] に FP32 で足す
#define Q3_MMA_BODY(NT) \
        uint32_t hacc[NT][2]; \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) hacc[i][0] = hacc[i][1] = 0u; \
        _Pragma("unroll") for (int ks = 0; ks < 8; ++ks) { \
            uint32_t a0, a1, a2, a3; \
            q3_frag_pair(loA, hiA, ks, t, s_lut, dA, a0, a2); \
            q3_frag_pair(loB, hiB, ks, t, s_lut, dB, a1, a3); \
            _Pragma("unroll") for (int gi = 0; gi < NT / 2; ++gi) { \
                if (gi < ng) { uint32_t b0, b1, b2, b3; \
                    moe_ldsm4(b0, b1, b2, b3, &s_X[gi * 16 + xt][ks * 16 + xc]); \
                    moe_mma16(hacc[2 * gi], a0, a1, a2, a3, b0, b1); \
                    moe_mma16(hacc[2 * gi + 1], a0, a1, a2, a3, b2, b3); } } } \
        _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
            float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0])); \
            float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1])); \
            acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y; }

template <int CH>
__global__ void __launch_bounds__(256) moe_q3h128_gu_mma_ch_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    constexpr int NT = CH / 8;
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 16;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const int ng = (cnt + 15) >> 4;
    __shared__ int32_t s_me[CH], s_m[CH];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[CH][WMMA_SMEM_LD_X];
    __shared__ float s_ou[64][CH + 1];
    if (tid < CH) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    const int k8_stride = n_embd >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < ng * 256; i += 256) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        const TileQ3H128_16* tile = w_exp + b;
        Q3_LOAD_TILE(tile)
        __syncthreads();
        Q3_MMA_BODY(NT)
    }
    if (is_up) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int k = nt * 8 + 2 * t;
            s_ou[w_row + g][k] = acc[nt][0]; s_ou[w_row + g][k + 1] = acc[nt][1];
            s_ou[w_row + g + 8][k] = acc[nt][2]; s_ou[w_row + g + 8][k + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (!is_up) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) {
                    float gv = acc[nt][e];
                    inter_out[(size_t)s_me[k] * n_ff + row_base + r] = (gv / (1.0f + expf(-gv))) * s_ou[r][k];
                }
            }
        }
    }
}
template <int CH>
__global__ void __launch_bounds__(128) moe_q3h128_dn_mma_ch_kernel(
    const TileQ3H128_16* __restrict__ W_down, const __half* __restrict__ inter_h16,
    const int32_t* __restrict__ scratch, float* __restrict__ out, int n_embd, int n_ff) {
    constexpr int NT = CH / 8;
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    const int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const int ng = (cnt + 15) >> 4;
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);
    __shared__ int32_t s_me[CH];
    __shared__ float s_ew[CH];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[CH][WMMA_SMEM_LD_X];
    if (tid < CH) { bool v = tid < cnt; s_me[tid] = v ? scratch[WMMA_OFF_ME + off + tid] : 0; s_ew[tid] = v ? l_w[off + tid] : 0.f; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_ff >> 7;
    const int w_row = warp * 16;
    const TileQ3H128_16* tiles = W_down + (size_t)expert * (size_t)(n_embd >> 4) * n_blks + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    const int k8_stride = n_ff >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < ng * 256; i += 128) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        const TileQ3H128_16* tile = tiles + b;
        Q3_LOAD_TILE(tile)
        __syncthreads();
        Q3_MMA_BODY(NT)
    }
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
            if (k < cnt) out[(size_t)s_me[k] * n_embd + row_base + r] = acc[nt][e] * s_ew[k];
        }
    }
}
// ---- MoE gate/up (Q3H128) mma 版 + 先読み: 入力 X は cp.async で 2 面、重みは次のタイルをレジスタへ先に読む ----
__device__ __forceinline__ void moe_cp16(void* smem, const void* gmem, bool pred) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(gmem), "r"(sz));
}
__global__ void __launch_bounds__(256, 3) moe_q3h128_gu_mma_pipe_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    constexpr int NT = 4;
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 16;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const int ng = (cnt + 15) >> 4;
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_Xb[2][32][WMMA_SMEM_LD_X];
    __shared__ float s_ou[64][33];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    const int k8_stride = n_embd >> 3;
    // 1 スレッドが受け持つ X の 16B (最大 512 個 = 2 回)
    auto loadX = [&](int b, int buf) {
        for (int i = tid; i < ng * 256; i += 256) {
            int k_tok = i >> 4, col8 = i & 15; bool ok = k_tok < cnt;
            moe_cp16(&s_Xb[buf][k_tok][col8 * 8], X8 + (size_t)(ok ? s_m[k_tok] : 0) * k8_stride + (b << 4) + col8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[NT][4];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    uint4 nv0, nv1, nw0, nw1, nh0, nh1; unsigned short ndA, ndB;
    auto loadW = [&](int b) {
        const TileQ3H128_16* tile = w_exp + b;
        const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
        nv0 = __ldg(pa); nv1 = __ldg(pa + 1); nw0 = __ldg(pb); nw1 = __ldg(pb + 1);
        nh0 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g])); nh1 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8]));
        ndA = __ldg(&tile->d_fp16[g]); ndB = __ldg(&tile->d_fp16[g + 8]);
    };
    loadX(0, 0); loadW(0);
    for (int b = 0; b < n_blks; ++b) {
        const int buf = b & 1;
        uint32_t loA[8] = {nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w};
        uint32_t loB[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        uint32_t hiA[4] = {nh0.x, nh0.y, nh0.z, nh0.w}, hiB[4] = {nh1.x, nh1.y, nh1.z, nh1.w};
        const __half2 dA = __half2half2(__ushort_as_half(ndA)), dB = __half2half2(__ushort_as_half(ndB));
        if (b + 1 < n_blks) { loadX(b + 1, buf ^ 1); loadW(b + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        auto& s_X = s_Xb[buf];
        Q3_MMA_BODY(NT)
        __syncthreads();
    }
    if (is_up) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int k = nt * 8 + 2 * t;
            s_ou[w_row + g][k] = acc[nt][0]; s_ou[w_row + g][k + 1] = acc[nt][1];
            s_ou[w_row + g + 8][k] = acc[nt][2]; s_ou[w_row + g + 8][k + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (!is_up) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) {
                    float gv = acc[nt][e];
                    inter_out[(size_t)s_me[k] * n_ff + row_base + r] = (gv / (1.0f + expf(-gv))) * s_ou[r][k];
                }
            }
        }
    }
}
// ---- MoE gate/up (Q3H128) mma 版、1 block = 128 行 (warp ごとに 16 行タイル x 2)。入力 X の読み直しを半分にする ----
__global__ void __launch_bounds__(256) moe_q3h128_gu_mma2_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 32;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const int ng = (cnt + 15) >> 4;
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[32][WMMA_SMEM_LD_X];
    __shared__ float s_ou[128][33];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    const int k8_stride = n_embd >> 3;
    float acc[2][4][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < ng * 256; i += 256) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        uint32_t lo[2][2][8], hi[2][2][4]; __half2 d[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const TileQ3H128_16* tile = w_exp + (size_t)r * n_blks + b;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g + 8 * h]);
                uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1);
                lo[r][h][0] = v0.x; lo[r][h][1] = v0.y; lo[r][h][2] = v0.z; lo[r][h][3] = v0.w;
                lo[r][h][4] = v1.x; lo[r][h][5] = v1.y; lo[r][h][6] = v1.z; lo[r][h][7] = v1.w;
                uint4 hh = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8 * h]));
                hi[r][h][0] = hh.x; hi[r][h][1] = hh.y; hi[r][h][2] = hh.z; hi[r][h][3] = hh.w;
                d[r][h] = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8 * h])));
            }
        }
        __syncthreads();
        uint32_t hacc[2][4][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int i = 0; i < 4; ++i) hacc[r][i][0] = hacc[r][i][1] = 0u;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a[2][4];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                q3_frag_pair(lo[r][0], hi[r][0], ks, t, s_lut, d[r][0], a[r][0], a[r][2]);
                q3_frag_pair(lo[r][1], hi[r][1], ks, t, s_lut, d[r][1], a[r][1], a[r][3]);
            }
            #pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                if (gi < ng) {
                    uint32_t b0, b1, b2, b3;
                    moe_ldsm4(b0, b1, b2, b3, &s_X[gi * 16 + xt][ks * 16 + xc]);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        moe_mma16(hacc[r][2 * gi], a[r][0], a[r][1], a[r][2], a[r][3], b0, b1);
                        moe_mma16(hacc[r][2 * gi + 1], a[r][0], a[r][1], a[r][2], a[r][3], b2, b3);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][nt][1]));
                acc[r][nt][0] += x.x; acc[r][nt][1] += x.y; acc[r][nt][2] += y.x; acc[r][nt][3] += y.y;
            }
    }
    if (is_up) {
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int k = nt * 8 + 2 * t, rr = w_row + r * 16 + g;
                s_ou[rr][k] = acc[r][nt][0]; s_ou[rr][k + 1] = acc[r][nt][1];
                s_ou[rr + 8][k] = acc[r][nt][2]; s_ou[rr + 8][k + 1] = acc[r][nt][3];
            }
    }
    __syncthreads();
    if (!is_up) {
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int k = nt * 8 + 2 * t + (e & 1), rr = w_row + r * 16 + g + ((e >> 1) << 3);
                    if (k < cnt) {
                        float gv = acc[r][nt][e];
                        inter_out[(size_t)s_me[k] * n_ff + row_base + rr] = (gv / (1.0f + expf(-gv))) * s_ou[rr][k];
                    }
                }
    }
}
// kernels_basic.cu の wht128_warp_inplace と同じ演算 (別の翻訳単位なので写し。変えるときは両方)
__device__ __forceinline__ void moe_wht128_warp_inplace(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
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
    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    v0 *= inv_sqrt_128;
    v1 *= inv_sqrt_128;
    v2 *= inv_sqrt_128;
    v3 *= inv_sqrt_128;
}
// MoE gate/up + WHT-128 + FP16 化の融合 (PIPE2_MOE_GUWHT=1、既定オフ、2026-12-14)。GU2 (128 行) の主ループそのまま、FP32 中間をグローバルに書かない
__global__ void __launch_bounds__(256) moe_q3h128_gu_mma2_wht_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    __half* __restrict__ inter_h16, int n_ff, int n_embd) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 32;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const int ng = (cnt + 15) >> 4;
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ uint32_t s_lut[64];
    __shared__ __align__(16) __half s_X[32][WMMA_SMEM_LD_X];
    __shared__ float s_ou[128][33];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + (size_t)expert * exp_stride + (size_t)((row_base + w_row) >> 4) * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    const int k8_stride = n_embd >> 3;
    float acc[2][4][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        for (int i = tid; i < ng * 256; i += 256) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(X8 + (size_t)s_m[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        uint32_t lo[2][2][8], hi[2][2][4]; __half2 d[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const TileQ3H128_16* tile = w_exp + (size_t)r * n_blks + b;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g + 8 * h]);
                uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1);
                lo[r][h][0] = v0.x; lo[r][h][1] = v0.y; lo[r][h][2] = v0.z; lo[r][h][3] = v0.w;
                lo[r][h][4] = v1.x; lo[r][h][5] = v1.y; lo[r][h][6] = v1.z; lo[r][h][7] = v1.w;
                uint4 hh = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8 * h]));
                hi[r][h][0] = hh.x; hi[r][h][1] = hh.y; hi[r][h][2] = hh.z; hi[r][h][3] = hh.w;
                d[r][h] = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8 * h])));
            }
        }
        __syncthreads();
        uint32_t hacc[2][4][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int i = 0; i < 4; ++i) hacc[r][i][0] = hacc[r][i][1] = 0u;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a[2][4];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                q3_frag_pair(lo[r][0], hi[r][0], ks, t, s_lut, d[r][0], a[r][0], a[r][2]);
                q3_frag_pair(lo[r][1], hi[r][1], ks, t, s_lut, d[r][1], a[r][1], a[r][3]);
            }
            #pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                if (gi < ng) {
                    uint32_t b0, b1, b2, b3;
                    moe_ldsm4(b0, b1, b2, b3, &s_X[gi * 16 + xt][ks * 16 + xc]);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        moe_mma16(hacc[r][2 * gi], a[r][0], a[r][1], a[r][2], a[r][3], b0, b1);
                        moe_mma16(hacc[r][2 * gi + 1], a[r][0], a[r][1], a[r][2], a[r][3], b2, b3);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][nt][1]));
                acc[r][nt][0] += x.x; acc[r][nt][1] += x.y; acc[r][nt][2] += y.x; acc[r][nt][3] += y.y;
            }
    }
    if (is_up) {
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int k = nt * 8 + 2 * t, rr = w_row + r * 16 + g;
                s_ou[rr][k] = acc[r][nt][0]; s_ou[rr][k + 1] = acc[r][nt][1];
                s_ou[rr + 8][k] = acc[r][nt][2]; s_ou[rr + 8][k + 1] = acc[r][nt][3];
            }
    }
    __syncthreads();
    // ここまで GU2 と同じ。SiLU(gate)*up を s_ou に上書きし (各要素は同じスレッドが読んで書く)、全スレッドで同期してから
    // 有効トークンごとに 1 warp で WHT-128 (fwht_128_warp_h16_kernel と同じ演算) と FP16 化をして、同じ位置 [me][row_base..+128) に書く
    if (!is_up) {
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int k = nt * 8 + 2 * t + (e & 1), rr = w_row + r * 16 + g + ((e >> 1) << 3);
                    if (k < cnt) {
                        float gv = acc[r][nt][e];
                        s_ou[rr][k] = (gv / (1.0f + expf(-gv))) * s_ou[rr][k];
                    }
                }
    }
    __syncthreads();
    for (int k = warp; k < cnt; k += 8) {   // cnt はブロック内で同じなので warp 単位で一様 (shfl は全 lane)
        float v0 = s_ou[lane * 4][k], v1 = s_ou[lane * 4 + 1][k], v2 = s_ou[lane * 4 + 2][k], v3 = s_ou[lane * 4 + 3][k];
        moe_wht128_warp_inplace(v0, v1, v2, v3, lane);
        __half2 h01 = __floats2half2_rn(v0, v1), h23 = __floats2half2_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h01); o.y = *reinterpret_cast<uint32_t*>(&h23);
        reinterpret_cast<uint2*>(inter_h16 + (size_t)s_me[k] * n_ff + row_base)[lane] = o;
    }
}
// ---- MoE gate/up (Q3H128) warp 特化版: warp 8 = 読み込み担当 (cp.async で S 段先まで smem へ)、warp 0-7 = 計算担当 ----
// 名前付きバリア: 1+s = 段 s が埋まった, 1+S+s = 段 s が空いた (どちらも 288 スレッド)
template <int S>
__global__ void __launch_bounds__(288, 1) moe_q3h128_gu_ws_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    constexpr int XB = 32 * WMMA_SMEM_LD_X * 2;          // 1 段の入力 8704 B
    constexpr int WB = 8 * (int)sizeof(TileQ3H128_16);    // 1 段の重み 6400 B
    constexpr int SB = XB + WB;
    extern __shared__ __align__(16) uint8_t ws_smem[];
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    const int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const int ng = (cnt + 15) >> 4;
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ uint32_t s_lut[64];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const size_t exp_stride = (size_t)(n_ff >> 4) * n_blks;
    if (warp == 8) {
        // 読み込み担当
        const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
        const int k8_stride = n_embd >> 3;
        const int nx = ng * 256;
        for (int b = 0; b < n_blks; ++b) {
            const int st = b % S;
            if (b >= S) asm volatile("bar.sync %0, 288;\n" :: "r"(1 + S + st));
            uint8_t* base = ws_smem + st * SB;
            for (int i = lane; i < nx; i += 32) {
                int k_tok = i >> 4, col8 = i & 15; bool ok = k_tok < cnt;
                moe_cp16(base + (k_tok * WMMA_SMEM_LD_X + col8 * 8) * 2, X8 + (size_t)(ok ? s_m[k_tok] : 0) * k8_stride + (b << 4) + col8, ok);
            }
            for (int i = lane; i < 8 * 50; i += 32) {
                int tl = i / 50, q = i % 50;
                const TileQ3H128_16* src = (tl < 4 ? W_gate : W_up) + (size_t)expert * exp_stride + (size_t)((row_base >> 4) + (tl & 3)) * n_blks + b;
                moe_cp16(base + XB + tl * (int)sizeof(TileQ3H128_16) + q * 16, reinterpret_cast<const uint4*>(src) + q, true);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            if (b >= 1) { asm volatile("cp.async.wait_group 1;\n" ::); __threadfence_block(); asm volatile("bar.arrive %0, 288;\n" :: "r"(1 + (b - 1) % S)); }
        }
        asm volatile("cp.async.wait_group 0;\n" ::); __threadfence_block();
        asm volatile("bar.arrive %0, 288;\n" :: "r"(1 + (n_blks - 1) % S));
        return;
    }
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < n_blks; ++b) {
        const int st = b % S;
        asm volatile("bar.sync %0, 288;\n" :: "r"(1 + st));
        uint8_t* base = ws_smem + st * SB;
        __half (*s_X)[WMMA_SMEM_LD_X] = reinterpret_cast<__half (*)[WMMA_SMEM_LD_X]>(base);
        const TileQ3H128_16* tile = reinterpret_cast<const TileQ3H128_16*>(base + XB) + (warp & 7);
        uint32_t loA[8], loB[8], hiA[4], hiB[4];
        { const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
          uint4 v0 = pa[0], v1 = pa[1], w0 = pb[0], w1 = pb[1];
          loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w;
          loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w;
          uint4 h0 = *reinterpret_cast<const uint4*>(tile->hi1[g]), h1 = *reinterpret_cast<const uint4*>(tile->hi1[g + 8]);
          hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; }
        const __half2 dA = __half2half2(__ushort_as_half(tile->d_fp16[g]));
        const __half2 dB = __half2half2(__ushort_as_half(tile->d_fp16[g + 8]));
        Q3_MMA_BODY(4)
        asm volatile("bar.arrive %0, 288;\n" :: "r"(1 + S + st));
    }
    // up の結果を渡す (段 0 の領域を使う。全段の読み込みは終わっている)
    asm volatile("bar.sync 15, 256;\n" ::);
    float (*s_ou)[33] = reinterpret_cast<float (*)[33]>(ws_smem);
    if (is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int k = nt * 8 + 2 * t;
            s_ou[w_row + g][k] = acc[nt][0]; s_ou[w_row + g][k + 1] = acc[nt][1];
            s_ou[w_row + g + 8][k] = acc[nt][2]; s_ou[w_row + g + 8][k + 1] = acc[nt][3];
        }
    }
    asm volatile("bar.sync 15, 256;\n" ::);
    if (!is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) {
                    float gv = acc[nt][e];
                    inter_out[(size_t)s_me[k] * n_ff + row_base + r] = (gv / (1.0f + expf(-gv))) * s_ou[r][k];
                }
            }
    }
}
static bool moe_pipe_on() { static const bool v = std::getenv("PIPE2_MOE_PIPE") != nullptr; return v; }
static bool i8_gu_run(const void* Wg, const void* Wu, const __half* X, const int32_t* sc, float* out, int n_ff, int n_embd, int max_ch, int M, cudaStream_t st);
static int g_gu_M = 0;   // launch_q3_gu_mma の呼び出し元が入れる (INT8 版の入力量子化に使う)
static bool moe_guwht_on() { static const bool on = std::getenv("PIPE2_MOE_GUWHT") && atoi(std::getenv("PIPE2_MOE_GUWHT")) != 0; return on; }
// 融合版を使えたら true (inter_h16 に WHT 後の FP16 を書く)。ほかの gate/up 試作 (INT8・診断・warp 特化・GU2・PIPE) が指定されていれば使わず、今の経路のまま
static bool gu_wht_try(const void* Wg, const void* Wu, const __half* X, const int32_t* sc, __half* outh, int n_ff, int n_embd, int max_ch, cudaStream_t st) {
    if (!moe_guwht_on() || (n_ff % 128) != 0 || !outh) return false;
    static const bool other = (std::getenv("PIPE2_MOE_I8GU") && atoi(std::getenv("PIPE2_MOE_I8GU")) != 0) || std::getenv("PIPE2_MOE_DIAG") || std::getenv("PIPE2_MOE_WS") || std::getenv("PIPE2_MOE_GU2") || std::getenv("PIPE2_MOE_PIPE");
    if (other) return false;
    moe_q3h128_gu_mma2_wht_kernel<<<dim3(n_ff / 128, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wu), X, sc, outh, n_ff, n_embd);
    return true;
}
static void launch_q3_gu_mma(const void* Wg, const void* Wu, const __half* X, const int32_t* sc, float* out, int n_ff, int n_embd, int max_ch, cudaStream_t st) {
    static const bool i8 = std::getenv("PIPE2_MOE_I8GU") && atoi(std::getenv("PIPE2_MOE_I8GU")) != 0;   // Q3 gate/up を INT8 計算で (カーネル内展開、追加の重みなし)
    if (i8 && g_gu_M > 0 && i8_gu_run(Wg, Wu, X, sc, out, n_ff, n_embd, max_ch, g_gu_M, st)) return;
    static const int dg = std::getenv("PIPE2_MOE_DIAG") ? atoi(std::getenv("PIPE2_MOE_DIAG")) : 0;
    if (dg) { auto* a = reinterpret_cast<const TileQ3H128_16*>(Wg); auto* b = reinterpret_cast<const TileQ3H128_16*>(Wu);
        if (dg == 1) moe_q3h128_gu_mma_diag_kernel<1><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(a, b, X, sc, out, n_ff, n_embd);
        else if (dg == 2) moe_q3h128_gu_mma_diag_kernel<2><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(a, b, X, sc, out, n_ff, n_embd);
        else if (dg == 5) moe_q3h128_gu_mma_diag_kernel<5><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(a, b, X, sc, out, n_ff, n_embd);
        else if (dg == 6) moe_q3h128_gu_mma_diag_kernel<6><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(a, b, X, sc, out, n_ff, n_embd);
        else moe_q3h128_gu_mma_diag_kernel<3><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(a, b, X, sc, out, n_ff, n_embd);
        return; }
    static const int ws = std::getenv("PIPE2_MOE_WS") ? atoi(std::getenv("PIPE2_MOE_WS")) : 0;
    if (ws >= 2 && ws <= 4) {
        auto* a = reinterpret_cast<const TileQ3H128_16*>(Wg); auto* b = reinterpret_cast<const TileQ3H128_16*>(Wu);
        const int sm = ws * (32 * WMMA_SMEM_LD_X * 2 + 8 * (int)sizeof(TileQ3H128_16));
        static bool at = false;
        if (!at) { cudaFuncSetAttribute(moe_q3h128_gu_ws_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 15104);
                   cudaFuncSetAttribute(moe_q3h128_gu_ws_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 15104);
                   cudaFuncSetAttribute(moe_q3h128_gu_ws_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 15104); at = true; }
        if (ws == 2) moe_q3h128_gu_ws_kernel<2><<<dim3(n_ff / 64, max_ch), 288, sm, st>>>(a, b, X, sc, out, n_ff, n_embd);
        else if (ws == 3) moe_q3h128_gu_ws_kernel<3><<<dim3(n_ff / 64, max_ch), 288, sm, st>>>(a, b, X, sc, out, n_ff, n_embd);
        else moe_q3h128_gu_ws_kernel<4><<<dim3(n_ff / 64, max_ch), 288, sm, st>>>(a, b, X, sc, out, n_ff, n_embd);
        return; }
    static const bool two = std::getenv("PIPE2_MOE_GU2") != nullptr;
    if (two && n_ff % 128 == 0) {
        moe_q3h128_gu_mma2_kernel<<<dim3(n_ff / 128, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wu), X, sc, out, n_ff, n_embd);
        return; }
    if (moe_pipe_on())
        moe_q3h128_gu_mma_pipe_kernel<<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wu), X, sc, out, n_ff, n_embd);
    else
        moe_q3h128_gu_mma_kernel<<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wu), X, sc, out, n_ff, n_embd);
}

static int moe_ch() { static const int v = std::getenv("PIPE2_MOE_CH") ? atoi(std::getenv("PIPE2_MOE_CH")) : 32; return v; }

// M >= 128 の経路で、down が部分和に実際に書く型が FP16 か (書き込み側と容量の事前判定が同じ条件を使う)
bool moe_dn_part_h16(bool gu_is_q2h, bool dn_is_q2h, bool dn_is_q4h) {
    static const bool fp32_acc = (std::getenv("PIPE2_MOE_FP32_ACC") != nullptr);
    if (dn_is_q2h || fp32_acc || !moe_gu_mma_on() || !moe_dn_h16_on()) return false;
    if (dn_is_q4h) return true;
    if (!(q3_mma_mask() & 2)) return false;
    if (!gu_is_q2h && moe_ch() == 64 && q3_mma_mask() == 3) return false;   // 64 行版は FP32
    return true;
}

void launch_moe_q3h128_batched(
    const void* W_gate, const void* W_up, const void* W_down,
    const __half* X_h16, const int32_t* top_ids, const float* top_w,
    float* inter_buf, __half* inter_h16_buf, float* out, int32_t* dedup_scratch,
    int M, int n_embd, int n_ff, cudaStream_t stream, const MoePart& mp) {
    if (M >= 128 && dedup_scratch) {
        static const bool fp32_acc = (std::getenv("PIPE2_MOE_FP32_ACC") != nullptr);
        int max_ch = M * 8;
        if (max_ch > M * 8 / 32 + 256) max_ch = M * 8 / 32 + 256; // M=2048 で 768 (従来どおり)
        if (moe_ch() == 64 && !fp32_acc && moe_gu_mma_on() && q3_mma_mask() == 3) {
            moe_group_experts_wmma_kernel<64><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
            const int mc = max_ch > 512 ? 512 : max_ch;
            moe_q3h128_gu_mma_ch_kernel<64><<<dim3(n_ff / 64, mc), 256, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up),
                X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
            float* part = moe_part_begin(mp, M, n_embd, false, stream);
            moe_q3h128_dn_mma_ch_kernel<64><<<dim3(n_embd / 64, mc), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            launch_moe_dn_part_reduce(part, out, M, n_embd, stream);
            return;
        }
        moe_group_experts_wmma_kernel<32><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        bool gw = false;   // PIPE2_MOE_GUWHT の融合版を使った (別の WHT は不要)
        if (fp32_acc) {
            moe_q3h128_gu_wmma_kernel<float><<<dim3(n_ff / 64, max_ch), 256, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_gate),
                reinterpret_cast<const TileQ3H128_16*>(W_up),
                X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        } else if (moe_gu_mma_on() && (q3_mma_mask() & 1)) {
            g_gu_M = M; if (!(gw = gu_wht_try(W_gate, W_up, X_h16, dedup_scratch, inter_h16_buf, n_ff, n_embd, max_ch, stream))) launch_q3_gu_mma(W_gate, W_up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd, max_ch, stream); g_gu_M = 0;
        } else {
            moe_q3h128_gu_wmma_kernel<__half><<<dim3(n_ff / 64, max_ch), 256, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_gate),
                reinterpret_cast<const TileQ3H128_16*>(W_up),
                X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        }
        if (!gw) launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
        float* part = moe_part_begin(mp, M, n_embd, !fp32_acc && moe_gu_mma_on() && (q3_mma_mask() & 2) && moe_dn_h16_on(), stream); // 部分和 [M*8, n_embd] (atomicAdd をやめて結果を毎回同じにする)
        bool dn_h16_used = false;
        if (!fp32_acc && moe_gu_mma_on() && (q3_mma_mask() & 2)) {
            { if (moe_dn_h16_on() && launch_q3_dn_rt(W_down, inter_h16_buf, dedup_scratch, reinterpret_cast<__half*>(part), n_embd, n_ff, max_ch, stream)) dn_h16_used = true;
              else if (!moe_dn_h16_on() && launch_q3_dn_rt(W_down, inter_h16_buf, dedup_scratch, part, n_embd, n_ff, max_ch, stream)) {}
              else { if (moe_dn_h16_on()) { moe_q3h128_dn_mma_kernel<__half><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down), inter_h16_buf, dedup_scratch, reinterpret_cast<__half*>(part), n_embd, n_ff); dn_h16_used = true; }
              else moe_q3h128_dn_mma_kernel<float><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff); } }
        } else if (fp32_acc) {
            moe_q3h128_dn_wmma_kernel<float><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        } else {
            moe_q3h128_dn_wmma_kernel<__half><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        }
        if (dn_h16_used) launch_moe_dn_part_reduce_h16(part, out, M, n_embd, stream); else launch_moe_dn_part_reduce(part, out, M, n_embd, stream); // 8 スロットを決まった順序で合計
        return;
    }
    if (M >= 32 && dedup_scratch) {
        moe_group_experts_kernel<false><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        moe_q3h128_gu_grouped_kernel<<<dim3((n_ff + 7) / 8, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate),
            reinterpret_cast<const TileQ3H128_16*>(W_up),
            X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
        float* part = moe_part_begin(mp, M, n_embd, false, stream); // 部分和 [M*8, n_embd] (atomicAdd をやめて結果を毎回同じにする)
        bool dn_h16_used = false;
        moe_q3h128_dn_grouped_kernel<<<dim3((n_embd + 7) / 8, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_down),
            inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        if (dn_h16_used) launch_moe_dn_part_reduce_h16(part, out, M, n_embd, stream); else launch_moe_dn_part_reduce(part, out, M, n_embd, stream); // 8 スロットを決まった順序で合計
        return;
    }
    launch_moe_q3h128_tile_gu(W_gate, W_up, X_h16, true, top_ids, inter_buf, M, n_ff, n_embd, stream);
    launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
    launch_moe_q3h128_tile_dn(W_down, inter_h16_buf, true, top_ids, top_w, out, M, n_embd, n_ff, stream);
}

// --- 7b. Q2H_G128 並列 Batched MoE (レジスタスピルゼロ + FP16 入力 uint2 ロード!) ---
__global__ void moe_q2h128_gu_batched_kernel(
    const BlockQ2H128* __restrict__ W_gate,
    const BlockQ2H128* __restrict__ W_up,
    const __half* __restrict__ X_h16,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ inter_out,
    int n_ff, int n_embd) {
    int m       = blockIdx.z;
    int e_idx   = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_ff) return;

    int expert = __ldg(top_ids + (size_t)m * 8 + e_idx);
    int n_blks = n_embd >> 7;
    size_t exp_stride = (size_t)n_ff * n_blks;
    const BlockQ2H128* gp = W_gate + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const BlockQ2H128* up = W_up   + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const uint2* x4 = reinterpret_cast<const uint2*>(X_h16 + (size_t)m * n_embd);
    bool hi_half = (lane >= 16);
    const uint32_t c513_5_u = 0x60036003u;
    const __half2 c513_5 = *reinterpret_cast<const __half2*>(&c513_5_u);

    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < n_blks; ++b) {
        uint2 raw = __ldg(x4 + (b << 5) + lane);
        __half2 x01 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 x23 = *reinterpret_cast<const __half2*>(&raw.y);

        const BlockQ2H128* bg = gp + b;
        float dg = __half2float(__ushort_as_half(__ldg(hi_half ? &bg->d1_fp16 : &bg->d0_fp16)));
        uint8_t qg = __ldg(&bg->qs[lane]);
        uint32_t g01 = 0x60006000u | ((uint32_t)((qg & 3) << 1)) | ((uint32_t)(((qg >> 2) & 3) << 1) << 16);
        uint32_t g23 = 0x60006000u | ((uint32_t)(((qg >> 4) & 3) << 1)) | ((uint32_t)(((qg >> 6) & 3) << 1) << 16);
        __half2 gs = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&g01), c513_5), x01);
        gs = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&g23), c513_5), x23, gs);
        g_acc += dg * (__half2float(gs.x) + __half2float(gs.y));

        const BlockQ2H128* bu = up + b;
        float du = __half2float(__ushort_as_half(__ldg(hi_half ? &bu->d1_fp16 : &bu->d0_fp16)));
        uint8_t qu = __ldg(&bu->qs[lane]);
        uint32_t u01 = 0x60006000u | ((uint32_t)((qu & 3) << 1)) | ((uint32_t)(((qu >> 2) & 3) << 1) << 16);
        uint32_t u23 = 0x60006000u | ((uint32_t)(((qu >> 4) & 3) << 1)) | ((uint32_t)(((qu >> 6) & 3) << 1) << 16);
        __half2 us = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u01), c513_5), x01);
        us = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&u23), c513_5), x23, us);
        u_acc += du * (__half2float(us.x) + __half2float(us.y));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xffffffff, g_acc, off);
        u_acc += __shfl_down_sync(0xffffffff, u_acc, off);
    }
    if (lane == 0) {
        inter_out[((size_t)m * 8 + e_idx) * n_ff + row] = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
    }
}

__global__ void moe_q2h128_dn_batched_kernel(
    const BlockQ2H128* __restrict__ W_down,
    const __half* __restrict__ inter_h16,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    float* __restrict__ out,
    int n_embd, int n_ff) {
    int m       = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_embd) return;

    int n_blks = n_ff >> 7;
    size_t exp_stride = (size_t)n_embd * n_blks;
    bool hi_half = (lane >= 16);

    float total = 0.0f;
    #pragma unroll
    for (int e_idx = 0; e_idx < 8; ++e_idx) {
        int expert = __ldg(top_ids + (size_t)m * 8 + e_idx);
        float ew   = __ldg(top_w   + (size_t)m * 8 + e_idx);
        const BlockQ2H128* dp = W_down + (size_t)expert * exp_stride + (size_t)row * n_blks;
        const uint2* x4 = reinterpret_cast<const uint2*>(inter_h16 + ((size_t)m * 8 + e_idx) * n_ff);
        float acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < n_blks; ++b) {
            const BlockQ2H128* blk = dp + b;
            float d = __half2float(__ushort_as_half(__ldg(hi_half ? &blk->d1_fp16 : &blk->d0_fp16)));
            uint8_t q = __ldg(&blk->qs[lane]);
            uint2 raw = __ldg(x4 + (b << 5) + lane);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            acc += d * (((float)((q      ) & 3) - 1.5f) * x01.x
                      + ((float)((q >>  2) & 3) - 1.5f) * x01.y
                      + ((float)((q >>  4) & 3) - 1.5f) * x23.x
                      + ((float)((q >>  6) & 3) - 1.5f) * x23.y);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) total += acc * ew;
    }
    if (lane == 0) out[(size_t)m * n_embd + row] = total;
}

void launch_moe_q2h128_batched(
    const void* W_gate, const void* W_up, const void* W_down,
    const __half* X_h16, const int32_t* top_ids, const float* top_w,
    float* inter_buf, __half* inter_h16_buf, float* out, int32_t* dedup_scratch,
    int M, int n_embd, int n_ff, cudaStream_t stream, const MoePart& mp) {
    if (M >= 32 && dedup_scratch) {
        moe_group_experts_kernel<false><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        moe_q2h128_gu_grouped_kernel<<<dim3((n_ff + 7) / 8, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const BlockQ2H128*>(W_gate),
            reinterpret_cast<const BlockQ2H128*>(W_up),
            X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
        float* part = moe_part_begin(mp, M, n_embd, false, stream); // 部分和 [M*8, n_embd] (atomicAdd をやめて結果を毎回同じにする)
        bool dn_h16_used = false;
        moe_q2h128_dn_grouped_kernel<<<dim3((n_embd + 7) / 8, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const BlockQ2H128*>(W_down),
            inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        if (dn_h16_used) launch_moe_dn_part_reduce_h16(part, out, M, n_embd, stream); else launch_moe_dn_part_reduce(part, out, M, n_embd, stream); // 8 スロットを決まった順序で合計
        return;
    }
    moe_q2h128_gu_batched_kernel<<<dim3((n_ff + 7) / 8, 8, M), 256, 0, stream>>>(
        reinterpret_cast<const BlockQ2H128*>(W_gate),
        reinterpret_cast<const BlockQ2H128*>(W_up),
        X_h16, top_ids, inter_buf, n_ff, n_embd);
    launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
    moe_q2h128_dn_batched_kernel<<<dim3((n_embd + 7) / 8, M), 256, 0, stream>>>(
        reinterpret_cast<const BlockQ2H128*>(W_down),
        inter_h16_buf, top_ids, top_w, out, n_embd, n_ff);
}

// --- 7d. 小 M (2..31, DFlash2 Verify & 8並列) 専用: TileQ3H128_16 コアレス + エキスパート重複排除カーネル ---
// 1 Warp = 16行 x 1タイル を uint4/uint2 で 1 回だけロードし、同一エキスパートを共有する最大 4 トークンを一括積和！
// MoE 単体比較用 (2026-12-13): null でなければ grouped gate/up の gate / up (SiLU 前) を [行*8+slot][n_ff][2] に書く
__device__ float* g_gu_dbg_grouped = nullptr;
void set_gu_dbg_grouped(float* p) { cudaMemcpyToSymbol(g_gu_dbg_grouped, &p, sizeof(p)); }
// F32=true (試作、PIPE2_MOE_GU_F32=1): 積和を FP16 (__hfma2) ではなく、通常経路の tile_row_dot64 と同じ FP32・同じ順序で行う
__device__ __forceinline__ __half2 pair_bits_h2(uint32_t u) { return __halves2half2(__ushort_as_half(u & 65535u), __ushort_as_half(u >> 16)); }
template<bool F32, bool PairTable = false, int Layout = 0, int Tune = 0>
__device__ __forceinline__ void compute_gu_chunk(
    const TileQ3H128_16* __restrict__ W_gate,
    const TileQ3H128_16* __restrict__ W_up,
    const __half*        __restrict__ X_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ inter_out,
    int n_ff, int n_embd,int c) {
    // Each 256-thread group owns a separate 16-row output and partial sums.
    // Tune 2 shares the input and pair LUT across two groups in one CTA.
    constexpr int Tiles = Tune==2 ? 2 : 1;
    const int group = Tiles==2 ? threadIdx.x >> 8 : 0;
    int rt = blockIdx.x * Tiles + group;
    int tid = Tiles==2 ? (threadIdx.x & 255) : threadIdx.x;
    int warp = tid >> 5;  // 0..3 gate, 4..7 up
    int lane = tid & 31;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c]; // 1..4
    int me[4], m_id[4];
    // Verify has at most 8*8 pairs. Keep four byte-sized IDs in a register.
    unsigned packed_ids = 0;
    if constexpr (Tune==5) {
        const uint2 pair=reinterpret_cast<const uint2*>(scratch+MOE_OFF_PACK)[c];
        expert=pair.x&255;
        cnt=pair.x>>8;
        packed_ids=pair.y;
    } else if constexpr (Tune==4 || Tune==6 || Tune==7) {
        const int meta=scratch[MOE_OFF_PACK+2*c];
        expert=meta&255;
        cnt=meta>>8;
        packed_ids=unsigned(scratch[MOE_OFF_PACK+2*c+1]);
    } else if constexpr(Tune==3) {
        packed_ids=unsigned(scratch[MOE_OFF_PACK+c]);
    } else if constexpr (Tune==0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                me[k]   = scratch[MOE_OFF_ME + c * 4 + k];
                m_id[k] = me[k] >> 3;
            } else {
                me[k] = 0; m_id[k] = 0;
            }
        }
    } else {
        #pragma unroll
        for (int k=0; k<4; ++k) {
            if (k<cnt) packed_ids |= unsigned(scratch[MOE_OFF_ME + 4*c + k]) << (8*k);
        }
    }
    // 共有メモリに cnt 個の入力ベクトル (__half [2048]) を一括ロード (最大 16 KB)
    __shared__ __align__(16) __half sx[4][Layout==2 ? 2304 : 2048];
    // Index with the packed 4 low bits and 2 high bits of a Q3 pair.
    // Reorder once per block, retaining the existing LM8 or linear LUT.
    // Tune 7: singleton warps stage disjoint 512-half slices in sx[0]
    // (Gate) and sx[1] (Up). Only the final partials cross warps.
    const bool local=Tune==7 && cnt==1;
    __shared__ uint32_t tables[Tune==7 ? 512 : PairTable ? 64 : 1];
    uint32_t* pairs=tables+(local ? warp*64 : 0);
    if constexpr (PairTable) {
        if (local) {
            #pragma unroll
            for(int i=lane;i<64;i+=32) {
                const int lo=(i&3)|((i>>2)&4);
                const int hi=((i>>2)&3)|((i>>3)&4);
                pairs[i]=__ldg(&g_q3_b_h2[lo|(hi<<3)]);
            }
        } else if (threadIdx.x < 64) {
            const int lo = (tid & 3) | ((tid >> 2) & 4);
            const int hi = ((tid >> 2) & 3) | ((tid >> 3) & 4);
            pairs[tid] = __ldg(&g_q3_b_h2[lo | (hi << 3)]);
        }
    }
    __shared__ float partial[Tiles][2][4][4][16];
    auto& s_part = partial[group];
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int k8 = n_embd >> 3; // 256
    if (local) {
        const int token=(packed_ids & 255u)>>3;
        uint4* dst=reinterpret_cast<uint4*>(sx[warp>>2]);
        #pragma unroll
        for(int j=0;j<64;j+=32) {
            const int i=(warp&3)*64+lane+j;
            dst[i]=__ldg(X8+token*256+i);
        }
        __syncwarp();
    } else {
        for (int k = group; k < cnt; k += Tiles) {
            uint4* dst8 = reinterpret_cast<uint4*>(sx[k]);
            int token;
            if constexpr (Tune==0) token=m_id[k];
            else token=((packed_ids >> (8*k)) & 255u) >> 3;
            const uint4* src8 = X8 + (size_t)token * k8;
            for (int i = tid; i < k8; i += 256) dst8[Layout==1 ? (i ^ ((i>>3)&1)) : Layout==2 ? i+(i>>3) : i] = __ldg(src8 + i);
        }
        __syncthreads();
    }

    int n_blks = n_embd >> 7; // 16
    int bq     = n_blks >> 2; // 4
    int is_up  = warp >> 2;
    int bg     = warp & 3;
    int r      = lane >> 1;
    int h      = lane & 1;
    const TileQ3H128_16* base = (is_up ? W_up : W_gate) + ((size_t)expert * (n_ff >> 4) + rt) * n_blks;
    uint32_t lut3_h = __ldg(&g_q3_b_h[lane & 7]);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int b = bg * bq + j;
        const TileQ3H128_16* tile = base + b;
        uint4 lo = __ldg(reinterpret_cast<const uint4*>(tile->lo2[r] + (h << 4)));
        uint2 hi = __ldg(reinterpret_cast<const uint2*>(tile->hi1[r] + (h << 3)));
        float d  = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[r])));
        const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint32_t hw[2] = {hi.x, hi.y};
        // Split the broadcast addresses of even and odd lanes across banks.
        int x_base = (2*b+h)*(Layout==2 ? 72 : 64);

        if constexpr (F32) {
            float lut3f = g_q3_b_f[lane & 7];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < cnt) {
                    float a = 0.0f;
                    #pragma unroll
                    for (int i4 = 0; i4 < 16; ++i4) {
                        uint32_t lb = (lw[i4 >> 2] >> ((i4 & 3) << 3)) & 0xFFu;
                        uint32_t hb = (hw[i4 >> 3] >> ((i4 & 7) << 2)) & 0x0Fu;
                        int q0 = (int)((lb & 0x03u)        | ((hb & 0x01u) << 2));
                        int q1 = (int)(((lb >> 2) & 0x03u) | ((hb & 0x02u) << 1));
                        int q2 = (int)(((lb >> 4) & 0x03u) | ((hb & 0x04u)     ));
                        int q3 = (int)(((lb >> 6) & 0x03u) | ((hb & 0x08u) >> 1));
                        const __half* xp = sx[k] + ((x_base + (i4 << 2)) ^ (Layout==1 ? (h<<3) : 0));
                        a += __shfl_sync(0xffffffff, lut3f, q0) * __half2float(xp[0])
                           + __shfl_sync(0xffffffff, lut3f, q1) * __half2float(xp[1])
                           + __shfl_sync(0xffffffff, lut3f, q2) * __half2float(xp[2])
                           + __shfl_sync(0xffffffff, lut3f, q3) * __half2float(xp[3]);
                    }
                    acc[k] += d * a;
                } else {   // shfl の参加をそろえる (cnt 未満でも全 lane が同じ回数呼ぶ)
                    #pragma unroll
                    for (int i4 = 0; i4 < 16; ++i4) { (void)__shfl_sync(0xffffffff, lut3f, 0); (void)__shfl_sync(0xffffffff, lut3f, 0); (void)__shfl_sync(0xffffffff, lut3f, 0); (void)__shfl_sync(0xffffffff, lut3f, 0); }
                }
            }
        } else if (cnt == 1) {
            __half2 s0 = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int i4 = 0; i4 < 16; ++i4) {
                uint32_t lb = (lw[i4 >> 2] >> ((i4 & 3) << 3)) & 0xFFu;
                uint32_t hb = (hw[i4 >> 3] >> ((i4 & 7) << 2)) & 0x0Fu;
                uint32_t q0 = (lb & 0x03u)        | ((hb & 0x01u) << 2);
                uint32_t q1 = ((lb >> 2) & 0x03u) | ((hb & 0x02u) << 1);
                uint32_t q2 = ((lb >> 4) & 0x03u) | ((hb & 0x04u)     );
                uint32_t q3 = ((lb >> 6) & 0x03u) | ((hb & 0x08u) >> 1);
                const __half2* x2 = reinterpret_cast<const __half2*>(sx[local ? is_up : 0] + ((x_base + (i4 << 2)) ^ (Layout==1 ? (h<<3) : 0)));
                s0 = __hfma2((PairTable ? pair_bits_h2(pairs[((lb >> 0) & 15u) | (((hb >> 0) & 3u) << 4)]) : q3_pair_to_h2_shfl(q0, q1, lut3_h)), x2[0], s0);
                s0 = __hfma2((PairTable ? pair_bits_h2(pairs[((lb >> 4) & 15u) | (((hb >> 2) & 3u) << 4)]) : q3_pair_to_h2_shfl(q2, q3, lut3_h)), x2[1], s0);
            }
            acc[0] += d * (__half2float(s0.x) + __half2float(s0.y));
        } else {
            __half2 sum2[4] = {
                __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f),
                __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f)
            };
            #pragma unroll
            for (int i4 = 0; i4 < 16; ++i4) {
                uint32_t lb = (lw[i4 >> 2] >> ((i4 & 3) << 3)) & 0xFFu;
                uint32_t hb = (hw[i4 >> 3] >> ((i4 & 7) << 2)) & 0x0Fu;
                uint32_t q0 = (lb & 0x03u)        | ((hb & 0x01u) << 2);
                uint32_t q1 = ((lb >> 2) & 0x03u) | ((hb & 0x02u) << 1);
                uint32_t q2 = ((lb >> 4) & 0x03u) | ((hb & 0x04u)     );
                uint32_t q3 = ((lb >> 6) & 0x03u) | ((hb & 0x08u) >> 1);
                __half2 h01 = (PairTable ? pair_bits_h2(pairs[((lb >> 0) & 15u) | (((hb >> 0) & 3u) << 4)]) : q3_pair_to_h2_shfl(q0, q1, lut3_h));
                __half2 h23 = (PairTable ? pair_bits_h2(pairs[((lb >> 4) & 15u) | (((hb >> 2) & 3u) << 4)]) : q3_pair_to_h2_shfl(q2, q3, lut3_h));
                int xo = ((x_base + (i4 << 2)) ^ (Layout==1 ? (h<<3) : 0));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < cnt) {
                        const __half2* x2 = reinterpret_cast<const __half2*>(sx[k] + xo);
                        sum2[k] = __hfma2(h01, x2[0], sum2[k]);
                        sum2[k] = __hfma2(h23, x2[1], sum2[k]);
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < cnt) acc[k] += d * (__half2float(sum2[k].x) + __half2float(sum2[k].y));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            acc[k] += __shfl_xor_sync(0xffffffff, acc[k], 1);
            if (h == 0 && !((Tune==6 || Tune==7) && warp==0)) s_part[is_up][bg][k][r] = acc[k];
        }
    }
    __syncthreads();
    // Warp 0 retains its own Gate contribution. Keep the same sum order.
    if constexpr (Tune==6 || Tune==7) {
        if(warp==0 && h==0) {
            #pragma unroll
            for(int k=0;k<4;++k) if(k<cnt) {
                int pair=(packed_ids>>(8*k))&255u;
                float g=acc[k]+s_part[0][1][k][r]+s_part[0][2][k][r]+s_part[0][3][k][r];
                float u=s_part[1][0][k][r]+s_part[1][1][k][r]+s_part[1][2][k][r]+s_part[1][3][k][r];
                size_t o=(size_t)pair*n_ff+rt*16+r;
                inter_out[o]=(g/(1.0f+expf(-g)))*u;
                if(float* dbg=g_gu_dbg_grouped) { dbg[2*o]=g; dbg[2*o+1]=u; }
            }
        }
    } else if (tid < 64) {
        int k = tid >> 4;
        int rr = tid & 15;
        if (k < cnt) {
            int out_pair;
            if constexpr (Tune==0) out_pair=me[k];
            else out_pair=(packed_ids >> (8*k)) & 255u;
            float g = s_part[0][0][k][rr] + s_part[0][1][k][rr] + s_part[0][2][k][rr] + s_part[0][3][k][rr];
            float u = s_part[1][0][k][rr] + s_part[1][1][k][rr] + s_part[1][2][k][rr] + s_part[1][3][k][rr];
            inter_out[(size_t)out_pair * n_ff + rt * 16 + rr] = (g / (1.0f + expf(-g))) * u;
            if (float* dbg = g_gu_dbg_grouped) { size_t o = ((size_t)out_pair * n_ff + rt * 16 + rr) * 2; dbg[o] = g; dbg[o + 1] = u; }
        }
    }
}
template<bool F32, bool PairTable = false, int Layout = 0, int Tune = 0, int Phase = 0>
__global__ void moe_q3h128_tile_gu_grouped_kernel(
    const TileQ3H128_16* __restrict__ W_gate,
    const TileQ3H128_16* __restrict__ W_up,
    const __half*        __restrict__ X_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ inter_out,
    int n_ff, int n_embd) {
    if constexpr(Phase==2) {
        // Most layers miss zero or one expert. Bound the empty grid and
        // stride through larger miss sets, synchronizing before shared reuse.
        for(int c=scratch[1]+blockIdx.y;c<scratch[0];c+=gridDim.y) {
            compute_gu_chunk<F32,PairTable,Layout,Tune>(W_gate,W_up,X_h16,scratch,inter_out,n_ff,n_embd,c);
            __syncthreads();
        }
    } else {
        int c=blockIdx.y;
        if(c>=scratch[Phase==1?1:0]) return;
        compute_gu_chunk<F32,PairTable,Layout,Tune>(W_gate,W_up,X_h16,scratch,inter_out,n_ff,n_embd,c);
    }
}

__global__ void moe_q3h128_tile_dn_grouped_kernel(
    const TileQ3H128_16* __restrict__ W_down,
    const __half*        __restrict__ inter_h16,
    const int32_t*       __restrict__ scratch,
    float*               __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int rt   = blockIdx.x; // 0 .. n_embd/16 - 1
    int tid  = threadIdx.x; // 0..127 (4 warps = 4 K-blocks)
    int warp = tid >> 5;
    int lane = tid & 31;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c]; // 1..4
    const float* chunk_w = reinterpret_cast<const float*>(scratch + MOE_OFF_W);
    int me[4], m_id[4];
    float ew[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            me[k]   = scratch[MOE_OFF_ME + c * 4 + k];
            m_id[k] = me[k] >> 3;
            ew[k]   = chunk_w[c * 4 + k];
        } else {
            me[k] = 0; m_id[k] = 0; ew[k] = 0.0f;
        }
    }

    __shared__ __align__(16) __half sx[4][512];
    __shared__ float s_part[4][4][16];
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    int k8 = n_ff >> 3; // 64
    for (int k = 0; k < cnt; ++k) {
        if (tid < k8) reinterpret_cast<uint4*>(sx[k])[tid] = __ldg(I8 + (size_t)me[k] * k8 + tid);
    }
    __syncthreads();

    int n_blks = n_ff >> 7; // 4
    int r = lane >> 1;
    int h = lane & 1;
    const TileQ3H128_16* tile = W_down + ((size_t)expert * (n_embd >> 4) + rt) * n_blks + warp;
    uint4 lo = __ldg(reinterpret_cast<const uint4*>(tile->lo2[r] + (h << 4)));
    uint2 hi = __ldg(reinterpret_cast<const uint2*>(tile->hi1[r] + (h << 3)));
    float d  = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[r])));
    const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
    const uint32_t hw[2] = {hi.x, hi.y};
    int x_base = (warp << 7) + (h << 6);
    uint32_t lut3_h = __ldg(&g_q3_b_h[lane & 7]);

    if (cnt == 1) {
        __half2 s0 = __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int i4 = 0; i4 < 16; ++i4) {
            uint32_t lb = (lw[i4 >> 2] >> ((i4 & 3) << 3)) & 0xFFu;
            uint32_t hb = (hw[i4 >> 3] >> ((i4 & 7) << 2)) & 0x0Fu;
            uint32_t q0 = (lb & 0x03u)        | ((hb & 0x01u) << 2);
            uint32_t q1 = ((lb >> 2) & 0x03u) | ((hb & 0x02u) << 1);
            uint32_t q2 = ((lb >> 4) & 0x03u) | ((hb & 0x04u)     );
            uint32_t q3 = ((lb >> 6) & 0x03u) | ((hb & 0x08u) >> 1);
            const __half2* x2 = reinterpret_cast<const __half2*>(sx[0] + x_base + (i4 << 2));
            s0 = __hfma2(q3_pair_to_h2_shfl(q0, q1, lut3_h), x2[0], s0);
            s0 = __hfma2(q3_pair_to_h2_shfl(q2, q3, lut3_h), x2[1], s0);
        }
        float v = d * (__half2float(s0.x) + __half2float(s0.y));
        v += __shfl_xor_sync(0xffffffff, v, 1);
        if (h == 0) s_part[warp][0][r] = v;
    } else {
        __half2 sum2[4] = {
            __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f),
            __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f)
        };
        #pragma unroll
        for (int i4 = 0; i4 < 16; ++i4) {
            uint32_t lb = (lw[i4 >> 2] >> ((i4 & 3) << 3)) & 0xFFu;
            uint32_t hb = (hw[i4 >> 3] >> ((i4 & 7) << 2)) & 0x0Fu;
            uint32_t q0 = (lb & 0x03u)        | ((hb & 0x01u) << 2);
            uint32_t q1 = ((lb >> 2) & 0x03u) | ((hb & 0x02u) << 1);
            uint32_t q2 = ((lb >> 4) & 0x03u) | ((hb & 0x04u)     );
            uint32_t q3 = ((lb >> 6) & 0x03u) | ((hb & 0x08u) >> 1);
            __half2 h01 = q3_pair_to_h2_shfl(q0, q1, lut3_h);
            __half2 h23 = q3_pair_to_h2_shfl(q2, q3, lut3_h);
            int xo = x_base + (i4 << 2);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < cnt) {
                    const __half2* x2 = reinterpret_cast<const __half2*>(sx[k] + xo);
                    sum2[k] = __hfma2(h01, x2[0], sum2[k]);
                    sum2[k] = __hfma2(h23, x2[1], sum2[k]);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                float v = d * (__half2float(sum2[k].x) + __half2float(sum2[k].y));
                v += __shfl_xor_sync(0xffffffff, v, 1);
                if (h == 0) s_part[warp][k][r] = v;
            }
        }
    }
    __syncthreads();
    if (tid < 64) {
        int k = tid >> 4;
        int rr = tid & 15;
        if (k < cnt) {
            float tot = (s_part[0][k][rr] + s_part[1][k][rr] + s_part[2][k][rr] + s_part[3][k][rr]) * ew[k];
            // out は [M*8, n_embd] の部分和バッファ。(トークン, スロット) ごとに書き込み先が 1 つなので atomic 不要。
            // 8 スロットの合計は moe_dn_part_reduce_kernel が決まった順序で取る (atomicAdd の順序揺れで結果が毎回変わっていた)
            (void)m_id;
            out[(size_t)me[k] * n_embd + rt * 16 + rr] = tot;
        }
    }
}

// --- 7e. MoE Down Q4H_G64 高精度カーネル群 (M=1 / Grouped M=2..127 / WMMA M>=128) ---
__global__ void moe_q4h64_dn_batched_kernel(
    const BlockQ4H64* __restrict__ W_down,
    const __half*     __restrict__ inter_h16,
    const int32_t*    __restrict__ top_ids,
    const float*      __restrict__ top_w,
    float*            __restrict__ out,
    int n_embd, int n_ff) {
    int m       = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_embd) return;

    int n_blks = n_ff >> 6; // 8 for n_ff=512
    size_t exp_stride = (size_t)n_embd * n_blks;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    int k8_stride = n_ff >> 3; // 64
    int grp = lane >> 3; // 0..3
    int sub = lane & 7;  // 0..7
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);

    float total = 0.0f;
    #pragma unroll
    for (int e_idx = 0; e_idx < 8; ++e_idx) {
        int expert = __ldg(top_ids + (size_t)m * 8 + e_idx);
        float ew   = __ldg(top_w   + (size_t)m * 8 + e_idx);
        const TileQ4H64_16* dp = reinterpret_cast<const TileQ4H64_16*>(W_down) + ((size_t)expert * (n_embd >> 4) + (row >> 4)) * n_blks; const int rr16 = row & 15; (void)exp_stride; // TileQ4H64_16 (16 行タイル)
        const uint4* ie8 = I8 + ((size_t)m * 8 + e_idx) * k8_stride;
        float acc = 0.0f;
        #pragma unroll
        for (int b = grp; b < n_blks; b += 4) {
            const TileQ4H64_16* blk = dp + b;
            float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16[rr16])));
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs[rr16] + (sub << 2));
            uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
            __half2 h01 = q4_byte_to_h2<false>((q4      ) & 0xFFu);
            __half2 h23 = q4_byte_to_h2<false>((q4 >>  8) & 0xFFu);
            __half2 h45 = q4_byte_to_h2<false>((q4 >> 16) & 0xFFu);
            __half2 h67 = q4_byte_to_h2<false>((q4 >> 24)        );
            uint4 raw = __ldg(ie8 + (b << 3) + sub);
            const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
            __half2 s = __hmul2(h01, x2[0]);
            s = __hfma2(h23, x2[1], s);
            s = __hfma2(h45, x2[2], s);
            s = __hfma2(h67, x2[3], s);
            acc += d * (__half2float(s.x) + __half2float(s.y));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) total += acc * ew;
    }
    if (lane == 0) out[(size_t)m * n_embd + row] = total;
}

// ---- M=1 MoE 融合カーネル (Q3H tile gate/up -> WHT-128 -> Q4H down) ----
// 常駐できる数だけブロックを立て (G 個)、gate/up の仕事 (32 行タイル x 8 expert) を分け合う → 原子カウンタで全ブロックの完了を待つ
// → 各ブロックが中間値 4096 個に WHT をかけて共有メモリへ (FP16) → down の仕事 (8 行 x 256) を分け合う。
// 計算の順序は moe_q3h128_tile_gu_kernel / fwht_128_warp_h16_kernel / moe_q4h64_dn_batched_kernel と同じ (結果はビット一致)。
__device__ unsigned int g_moe_fuse_arrive;
__device__ unsigned int g_moe_fuse_exit;

__device__ __forceinline__ float tile_row_dot64_b(const TileQ3H128_16* __restrict__ tile, int r, int h, const float* __restrict__ xs, float lut3) {
    uint4 lo = __ldg(reinterpret_cast<const uint4*>(tile->lo2[r] + (h << 4)));
    uint2 hi = __ldg(reinterpret_cast<const uint2*>(tile->hi1[r] + (h << 3)));
    float d  = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[r])));
    const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
    const uint32_t hw[2] = {hi.x, hi.y};
    float acc = 0.0f;
    #pragma unroll
    for (int i4 = 0; i4 < 16; ++i4) {
        uint32_t lb = (lw[i4 >> 2] >> ((i4 & 3) << 3)) & 0xFFu;
        uint32_t hb = (hw[i4 >> 3] >> ((i4 & 7) << 2)) & 0x0Fu;
        float4 xv = *reinterpret_cast<const float4*>(xs + (i4 << 2));
        int q0 = (int)((lb & 0x03u)        | ((hb & 0x01u) << 2));
        int q1 = (int)(((lb >> 2) & 0x03u) | ((hb & 0x02u) << 1));
        int q2 = (int)(((lb >> 4) & 0x03u) | ((hb & 0x04u)     ));
        int q3 = (int)(((lb >> 6) & 0x03u) | ((hb & 0x08u) >> 1));
        acc += __shfl_sync(0xffffffff, lut3, q0) * xv.x
             + __shfl_sync(0xffffffff, lut3, q1) * xv.y
             + __shfl_sync(0xffffffff, lut3, q2) * xv.z
             + __shfl_sync(0xffffffff, lut3, q3) * xv.w;
    }
    return d * acc;
}

__global__ void __launch_bounds__(256, 4) moe_m1_fused_q3gu_q4dn_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const BlockQ4H64* __restrict__ W_down,
    const __half* __restrict__ X_h16, const int32_t* __restrict__ top_ids, const float* __restrict__ top_w,
    float* __restrict__ inter_buf, float* __restrict__ out, int n_embd, int n_ff) {
    const int G = gridDim.x;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float sx[32 * 68];          // X (2048) を 64 要素ごとに 68 パディング
    __shared__ float s_part[2][4][16];
    __shared__ __align__(16) __half s_inter[8 * 512];    // WHT 後の中間値 (FP16)

    // ---- Phase A: gate/up ----
    for (int i = tid; i < n_embd; i += 256) sx[(i >> 6) * 68 + (i & 63)] = __half2float(X_h16[i]);
    __syncthreads();
    {
        int n_blks = n_embd >> 7, bq = n_blks >> 2;
        int is_up = warp >> 2, bg = warp & 3;
        int r = lane >> 1, h = lane & 1;
        float lut3 = g_q3_b_f[lane & 7];
        int n_items = (n_ff >> 4) * 8;
        for (int item = blockIdx.x; item < n_items; item += G) {
            int rt = item % (n_ff >> 4), e_idx = item / (n_ff >> 4);
            int expert = __ldg(top_ids + e_idx);
            const TileQ3H128_16* base = (is_up ? W_up : W_gate) + ((size_t)expert * (n_ff >> 4) + rt) * n_blks;
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = bg * bq + j;
                acc += tile_row_dot64_b(base + b, r, h, sx + ((b << 1) + h) * 68, lut3);
            }
            acc += __shfl_xor_sync(0xffffffff, acc, 1);
            if (h == 0) s_part[is_up][bg][r] = acc;
            __syncthreads();
            if (tid < 16) {
                float g = s_part[0][0][tid] + s_part[0][1][tid] + s_part[0][2][tid] + s_part[0][3][tid];
                float u = s_part[1][0][tid] + s_part[1][1][tid] + s_part[1][2][tid] + s_part[1][3][tid];
                inter_buf[(size_t)e_idx * n_ff + rt * 16 + tid] = (g / (1.0f + expf(-g))) * u;
            }
            __syncthreads();
        }
    }

    // ---- 全ブロックの待ち合わせ ----
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(&g_moe_fuse_arrive, 1u);
        while (atomicAdd(&g_moe_fuse_arrive, 0u) < (unsigned)G) { __nanosleep(64); }
        __threadfence();
    }
    __syncthreads();

    // ---- WHT-128 (fwht_128_warp_h16_kernel と同じ計算) → 共有メモリ ----
    {
        const float4* x4 = reinterpret_cast<const float4*>(inter_buf);
        for (int c = warp; c < (8 * n_ff) >> 7; c += 8) {
            int idx4 = (c << 5) + lane;
            float4 xv = __ldcg(x4 + idx4); // L1 を経由せず読む (他ブロックが書いた値)
            wht128_warp_b(xv.x, xv.y, xv.z, xv.w, lane);
            reinterpret_cast<uint2*>(s_inter)[idx4] = pack_f4_to_h4(xv.x, xv.y, xv.z, xv.w);
        }
    }
    __syncthreads();

    // ---- Phase B: down。1 ブロック = 16 行タイル x 8 expert (warp = expert)。lane: r = lane>>1 (行), h = lane&1 (16B 半分)
    // 足し算の順序は moe_q4h64_dn_batched_kernel (lane = grp*8+sub, 2 ブロック加算 → shfl_down 16/8/4/2/1) をレジスタ上で再現 (ビット一致)。
    {
        __shared__ float s_res[8][16];
        const int n_blks = n_ff >> 6; // 8
        const int r = lane >> 1, h = lane & 1;
        const int expert = __ldg(top_ids + warp);
        const float ew   = __ldg(top_w + warp);
        const uint4* I8 = reinterpret_cast<const uint4*>(s_inter) + warp * (n_ff >> 3);
        const TileQ4H64_16* Wt = reinterpret_cast<const TileQ4H64_16*>(W_down) + (size_t)expert * (n_embd >> 4) * n_blks;
        for (int rt = blockIdx.x; rt < (n_embd >> 4); rt += G) {
            const TileQ4H64_16* tb = Wt + (size_t)rt * n_blks;
            uint4 q[8]; float dd[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                q[b]  = __ldg(reinterpret_cast<const uint4*>(tb[b].qs[r] + (h << 4)));
                dd[b] = __half2float(__ushort_as_half(__ldg(&tb[b].d_fp16[r])));
            }
            float v[8][4];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint32_t qw[4] = {q[b].x, q[b].y, q[b].z, q[b].w};
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t q4 = qw[jj];
                    __half2 h01 = q4_byte_to_h2<false>((q4      ) & 0xFFu);
                    __half2 h23 = q4_byte_to_h2<false>((q4 >>  8) & 0xFFu);
                    __half2 h45 = q4_byte_to_h2<false>((q4 >> 16) & 0xFFu);
                    __half2 h67 = q4_byte_to_h2<false>((q4 >> 24)        );
                    uint4 raw = I8[(b << 3) + (h << 2) + jj];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                    __half2 sv = __hmul2(h01, x2[0]);
                    sv = __hfma2(h23, x2[1], sv);
                    sv = __hfma2(h45, x2[2], sv);
                    sv = __hfma2(h67, x2[3], sv);
                    v[b][jj] = dd[b] * (__half2float(sv.x) + __half2float(sv.y));
                }
            }
            // p[g][j] = (0 + v[g]) + v[g+4] → t1 = p[g]+p[g+2] → t2 = t1[0]+t1[1] → t3 = t2[j]+t2[j+4](相方 lane) → t4 → t5
            float t2[4];
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                float p0 = (0.0f + v[0][jj]) + v[4][jj];
                float p1 = (0.0f + v[1][jj]) + v[5][jj];
                float p2 = (0.0f + v[2][jj]) + v[6][jj];
                float p3 = (0.0f + v[3][jj]) + v[7][jj];
                t2[jj] = (p0 + p2) + (p1 + p3);
            }
            float o0 = __shfl_xor_sync(0xffffffff, t2[0], 1), o1 = __shfl_xor_sync(0xffffffff, t2[1], 1);
            float o2 = __shfl_xor_sync(0xffffffff, t2[2], 1), o3 = __shfl_xor_sync(0xffffffff, t2[3], 1);
            if (h == 0) {
                float t3_0 = t2[0] + o0, t3_1 = t2[1] + o1, t3_2 = t2[2] + o2, t3_3 = t2[3] + o3;
                float acc = (t3_0 + t3_2) + (t3_1 + t3_3);
                s_res[warp][r] = acc * ew;
            }
            __syncthreads();
            if (tid < 16) {
                float total = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) total += s_res[e][tid];
                out[rt * 16 + tid] = total;
            }
            __syncthreads();
        }
    }

    // ---- 後片付け: 最後に抜けるブロックがカウンタを 0 に戻す (次の起動 / Graph 再生用) ----
    if (tid == 0) {
        unsigned prev = atomicAdd(&g_moe_fuse_exit, 1u);
        if (prev == (unsigned)G - 1) { g_moe_fuse_arrive = 0; g_moe_fuse_exit = 0; __threadfence(); }
    }
}

__global__ void moe_q4h64_dn_grouped_kernel(
    const BlockQ4H64* __restrict__ W_down,
    const __half*     __restrict__ inter_h16,
    const int32_t*    __restrict__ scratch,
    float*            __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_embd) return;

    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c];
    const float* chunk_w = reinterpret_cast<const float*>(scratch + MOE_OFF_W);
    int me[4];
    float ew[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            me[k] = scratch[MOE_OFF_ME + c * 4 + k];
            ew[k] = chunk_w[c * 4 + k];
        } else {
            me[k] = 0; ew[k] = 0.0f;
        }
    }

    int n_blks = n_ff >> 6; // 8
    size_t exp_stride = (size_t)n_embd * n_blks;
    const TileQ4H64_16* dp = reinterpret_cast<const TileQ4H64_16*>(W_down) + ((size_t)expert * (n_embd >> 4) + (row >> 4)) * n_blks; const int rr16 = row & 15; (void)exp_stride; // TileQ4H64_16 (16 行タイル)
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    int k8_stride = n_ff >> 3; // 64
    int grp = lane >> 3; // 0..3
    int sub = lane & 7;  // 0..7
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int b = grp; b < n_blks; b += 4) {
        const TileQ4H64_16* blk = dp + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16[rr16])));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs[rr16] + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
        __half2 h01 = q4_byte_to_h2<false>((q4      ) & 0xFFu);
        __half2 h23 = q4_byte_to_h2<false>((q4 >>  8) & 0xFFu);
        __half2 h45 = q4_byte_to_h2<false>((q4 >> 16) & 0xFFu);
        __half2 h67 = q4_byte_to_h2<false>((q4 >> 24)        );
        int k8 = (b << 3) + sub;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                uint4 raw = __ldg(I8 + (size_t)me[k] * k8_stride + k8);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                __half2 s = __hmul2(h01, x2[0]);
                s = __hfma2(h23, x2[1], s);
                s = __hfma2(h45, x2[2], s);
                s = __hfma2(h67, x2[3], s);
                acc[k] += d * (__half2float(s.x) + __half2float(s.y));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < cnt) {
            float v = acc[k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            // out は [M*8, n_embd] の部分和バッファ (moe_dn_part_reduce_kernel で決まった順序で合計する)
            if (lane == 0) out[(size_t)me[k] * n_embd + row] = v * ew[k];
        }
    }
}

// まとめ版 Down (M=2..127) のタイル読み版: 1 warp = 16 行タイル x 1 チャンク (最大 4 トークン)。lane: r = lane>>1, h = lane&1。
// 足し算の順序は moe_q4h64_dn_grouped_kernel (lane = grp*8+sub, 2 ブロック加算 → shfl_down 16/8/4/2/1) をレジスタ上で再現しビット一致。
template<int Mode = 0, int Warps = 8>
__global__ void __launch_bounds__(Warps * 32) moe_q4h64_dn_grouped_tile_kernel(
    const TileQ4H64_16* __restrict__ W_down,
    const __half*       __restrict__ inter_h16,
    const int32_t*      __restrict__ scratch,
    float*              __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Mode 0 preserves the original global reads. Modes 1/2 are restricted
    // to full Verify tiles (2048 outputs, 512 inputs, <=4 pairs per chunk).
    int rt = blockIdx.x * Warps + warp;
    if constexpr (Mode == 0) { if ((rt << 4) >= n_embd) return; }
    int r = lane >> 1, h = lane & 1;
    int expert = scratch[MOE_OFF_EXP + c];
    int cnt    = scratch[MOE_OFF_CNT + c];
    // Mode 3 reuses Verify meta IDs and loads inputs through the read-only cache.
    unsigned ids=0;
    if constexpr(Mode==3) {
        const int meta=scratch[MOE_OFF_PACK+2*c];
        expert=meta&255;
        cnt=meta>>8;
        ids=unsigned(scratch[MOE_OFF_PACK+2*c+1]);
    }
    const float* chunk_w = reinterpret_cast<const float*>(scratch + MOE_OFF_W);
    const int n_blks = n_ff >> 6; // 8
    const TileQ4H64_16* tb = W_down + ((size_t)expert * (n_embd >> 4) + rt) * n_blks;
    __shared__ uint32_t lut[Mode ? 256 : 1];
    __shared__ uint4 inputs[Mode == 2 ? 256 : 1];
    if constexpr (Mode != 0) {
        for (int i=threadIdx.x; i<256; i+=Warps*32)
            lut[i] = __ldg(&g_q4_t_h2[i]);
        if constexpr (Mode == 2) {
            for (int i=threadIdx.x; i<cnt*64; i+=Warps*32) {
                int pair = scratch[MOE_OFF_ME + c*4 + (i >> 6)];
                inputs[i] = __ldg(reinterpret_cast<const uint4*>(inter_h16) + pair*64 + (i & 63));
            }
        }
        __syncthreads();
    }
    uint4 q[8]; float dd[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        q[b]  = __ldg(reinterpret_cast<const uint4*>(tb[b].qs[r] + (h << 4)));
        dd[b] = __half2float(__ushort_as_half(__ldg(&tb[b].d_fp16[r])));
    }
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    const int k8_stride = n_ff >> 3;
    for (int k = 0; k < cnt; ++k) {
        int me = Mode==3 ? int((ids>>(8*k))&255u) : scratch[MOE_OFF_ME + c * 4 + k];
        float ew = chunk_w[c * 4 + k];
        const uint4* ie8 = I8 + (size_t)me * k8_stride;
        float v[8][4];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t qw[4] = {q[b].x, q[b].y, q[b].z, q[b].w};
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                uint32_t q4 = qw[jj];
                __half2 h01 = Mode ? pair_bits_h2(lut[(q4 >> 0) & 255u]) : q4_byte_to_h2<false>((q4      ) & 0xFFu);
                __half2 h23 = Mode ? pair_bits_h2(lut[(q4 >> 8) & 255u]) : q4_byte_to_h2<false>((q4 >>  8) & 0xFFu);
                __half2 h45 = Mode ? pair_bits_h2(lut[(q4 >> 16) & 255u]) : q4_byte_to_h2<false>((q4 >> 16) & 0xFFu);
                __half2 h67 = Mode ? pair_bits_h2(lut[(q4 >> 24) & 255u]) : q4_byte_to_h2<false>((q4 >> 24)        );
                const int offset = (b << 3) + (h << 2) + jj;
                uint4 raw = Mode == 2 ? inputs[k*64 + offset] : __ldg(ie8 + offset);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                __half2 sv = __hmul2(h01, x2[0]);
                sv = __hfma2(h23, x2[1], sv);
                sv = __hfma2(h45, x2[2], sv);
                sv = __hfma2(h67, x2[3], sv);
                v[b][jj] = dd[b] * (__half2float(sv.x) + __half2float(sv.y));
            }
        }
        float t2[4];
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            float p0 = (0.0f + v[0][jj]) + v[4][jj];
            float p1 = (0.0f + v[1][jj]) + v[5][jj];
            float p2 = (0.0f + v[2][jj]) + v[6][jj];
            float p3 = (0.0f + v[3][jj]) + v[7][jj];
            t2[jj] = (p0 + p2) + (p1 + p3);
        }
        float o0 = __shfl_xor_sync(0xffffffff, t2[0], 1), o1 = __shfl_xor_sync(0xffffffff, t2[1], 1);
        float o2 = __shfl_xor_sync(0xffffffff, t2[2], 1), o3 = __shfl_xor_sync(0xffffffff, t2[3], 1);
        if (h == 0) {
            float t3_0 = t2[0] + o0, t3_1 = t2[1] + o1, t3_2 = t2[2] + o2, t3_3 = t2[3] + o3;
            float acc = (t3_0 + t3_2) + (t3_1 + t3_3);
            out[(size_t)me * n_embd + (rt << 4) + r] = acc * ew;
        }
    }
}

template<typename AccT>
__global__ void moe_q4h64_dn_wmma_kernel(
    const BlockQ4H64* __restrict__ W_down,
    const __half*     __restrict__ inter_h16,
    const int32_t*    __restrict__ scratch,
    float*            __restrict__ out,
    int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    int row_base = blockIdx.x * 64;
    if (row_base >= n_embd) return;

    int tid     = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    int expert = scratch[WMMA_OFF_EXP + c];
    int cnt    = scratch[WMMA_OFF_CNT + c]; // 1..32
    int off    = scratch[WMMA_OFF_OFF + c];
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);

    __shared__ int32_t s_me[32];
    __shared__ float   s_ew[32];
    if (tid < 32) {
        if (tid < cnt) {
            s_me[tid] = scratch[WMMA_OFF_ME + off + tid];
            s_ew[tid] = l_w[off + tid];
        } else {
            s_me[tid] = 0;
            s_ew[tid] = 0.0f;
        }
    }
    __syncthreads();

    __shared__ __half s_X[32][WMMA_SMEM_LD_X];
    __shared__ __half s_W[64][WMMA_SMEM_LD_W];

    int n_blks128 = n_ff >> 7; // 4
    int n_blks64  = n_ff >> 6; // 8
    size_t exp_stride = (size_t)n_embd * n_blks64;
    const BlockQ4H64* dp_exp = W_down + (size_t)expert * exp_stride;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    int k8_stride = n_ff >> 3;
    const bool has_hi = (cnt > 16);

    wmma::fragment<wmma::accumulator, 16, 16, 16, AccT> fd0, fd1;
    wmma::fill_fragment(fd0, (AccT)0.0f);
    if (has_hi) wmma::fill_fragment(fd1, (AccT)0.0f);

    int w_row = warp_id * 16;
    __half* s_W_warp = &s_W[w_row][0];
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);
    int r_l = lane >> 1; // 0..15
    int h_l = lane & 1;  // 0..1 (32 elems each)

    for (int b = 0; b < n_blks128; ++b) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx8 = it * 128 + tid;
            int k_tok = idx8 >> 4;
            int col8  = idx8 & 15;
            uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        if (has_hi) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx8 = it * 128 + tid;
                int k_tok = 16 + (idx8 >> 4);
                int col8  = idx8 & 15;
                uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int b64 = (b << 1) + half_idx;
            const int wrow = row_base + w_row + r_l;
            const TileQ4H64_16* blk = reinterpret_cast<const TileQ4H64_16*>(dp_exp) + (size_t)(wrow >> 4) * n_blks64 + b64; // TileQ4H64_16 (16 行タイル)
            __half2 d2 = __half2half2(__ushort_as_half(__ldg(&blk->d_fp16[wrow & 15])));
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs[wrow & 15] + (h_l << 4));
            __half2* dst2 = reinterpret_cast<__half2*>(s_W_warp + r_l * WMMA_SMEM_LD_W + (h_l << 5));
            __syncwarp(); // 前の周の WMMA 読み込みが warp 内で終わってから s_W を上書きする
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t q4 = (uint32_t)__ldg(qp16 + j * 2) | ((uint32_t)__ldg(qp16 + j * 2 + 1) << 16);
                dst2[j * 4 + 0] = __hmul2(d2, q4_byte_to_h2<false>((q4      ) & 0xFFu));
                dst2[j * 4 + 1] = __hmul2(d2, q4_byte_to_h2<false>((q4 >>  8) & 0xFFu));
                dst2[j * 4 + 2] = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 16) & 0xFFu));
                dst2[j * 4 + 3] = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 24)        ));
            }
            __syncwarp();
            int x_off = half_idx * 64;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0;
                wmma::load_matrix_sync(fa,  &s_W[w_row][kk],     WMMA_SMEM_LD_W);
                wmma::load_matrix_sync(fb0, &s_X[0][x_off + kk], WMMA_SMEM_LD_X);
                wmma::mma_sync(fd0, fa, fb0, fd0);
                if (has_hi) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb1;
                    wmma::load_matrix_sync(fb1, &s_X[16][x_off + kk], WMMA_SMEM_LD_X);
                    wmma::mma_sync(fd1, fa, fb1, fd1);
                }
            }
        }
        __syncthreads();
    }

    AccT* s_od = reinterpret_cast<AccT*>(&s_W[0][0]);
    wmma::store_matrix_sync(s_od + w_row * 32,      fd0, 32, wmma::mem_row_major);
    if (has_hi) wmma::store_matrix_sync(s_od + w_row * 32 + 16, fd1, 32, wmma::mem_row_major);
    __syncthreads();

    int r_out = tid & 63;
    int k_par = tid >> 6;
    for (int k = k_par; k < cnt; k += 2) {
        out[(size_t)s_me[k] * n_embd + row_base + r_out] = (float)s_od[r_out * 32 + k] * s_ew[k]; // 部分和バッファ [M*8, n_embd]
    }
}

// ---- MoE down (Q4H64): 重みをレジスタで直接 mma の A 断片にする版 (4 warp x 16 行、トークン最大 32) ----
template<typename OT>
__global__ void __launch_bounds__(128) moe_q4h64_dn_mma_kernel(
    const BlockQ4H64* __restrict__ W_down, const __half* __restrict__ inter_h16,
    const int32_t* __restrict__ scratch, OT* __restrict__ out, int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    const int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);
    __shared__ int32_t s_me[32];
    __shared__ float s_ew[32];
    __shared__ uint32_t s_lut[256];
    __shared__ __align__(16) __half s_X[32][WMMA_SMEM_LD_X];
    if (tid < 32) { bool v = tid < cnt; s_me[tid] = v ? scratch[WMMA_OFF_ME + off + tid] : 0; s_ew[tid] = v ? l_w[off + tid] : 0.f; }
    for (int i = tid; i < 256; i += 128) s_lut[i] = g_q4_t_h2[i];
    __syncthreads();
    const int n_blks64 = n_ff >> 6;
    const int w_row = warp * 16;
    const TileQ4H64_16* tiles = reinterpret_cast<const TileQ4H64_16*>(W_down + (size_t)expert * n_embd * n_blks64)
                              + (size_t)((row_base + w_row) >> 4) * n_blks64;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    const int k8_stride = n_ff >> 3;
    const bool has_hi = cnt > 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int b = 0; b < (n_ff >> 7); ++b) {
        __syncthreads();
        for (int i = tid; i < (has_hi ? 512 : 256); i += 128) {
            int k_tok = i >> 4, col8 = i & 15;
            uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + (b << 4) + col8) : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[k_tok][0])[col8] = v;
        }
        uint32_t wA[2][8], wB[2][8]; __half2 dA[2], dB[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const TileQ4H64_16* tile = tiles + 2 * b + h;
            const uint4* pa = reinterpret_cast<const uint4*>(tile->qs[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->qs[g + 8]);
            uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), u0 = __ldg(pb), u1 = __ldg(pb + 1);
            wA[h][0] = v0.x; wA[h][1] = v0.y; wA[h][2] = v0.z; wA[h][3] = v0.w; wA[h][4] = v1.x; wA[h][5] = v1.y; wA[h][6] = v1.z; wA[h][7] = v1.w;
            wB[h][0] = u0.x; wB[h][1] = u0.y; wB[h][2] = u0.z; wB[h][3] = u0.w; wB[h][4] = u1.x; wB[h][5] = u1.y; wB[h][6] = u1.z; wB[h][7] = u1.w;
            dA[h] = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g])));
            dB[h] = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
        }
        __syncthreads();
        uint32_t hacc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int h = ks >> 2, kq = ks & 3;
            auto dq = [&](uint32_t w, __half2 d) -> uint32_t {
                uint32_t u = s_lut[(w >> (8 * t)) & 0xFFu];
                __half2 r = __hmul2(d, *reinterpret_cast<const __half2*>(&u));
                return *reinterpret_cast<uint32_t*>(&r);
            };
            uint32_t a0 = dq(wA[h][2 * kq], dA[h]), a2 = dq(wA[h][2 * kq + 1], dA[h]);
            uint32_t a1 = dq(wB[h][2 * kq], dB[h]), a3 = dq(wB[h][2 * kq + 1], dB[h]);
            uint32_t b0, b1, b2, b3;
            moe_ldsm4(b0, b1, b2, b3, &s_X[xt][ks * 16 + xc]);
            moe_mma16(hacc[0], a0, a1, a2, a3, b0, b1);
            moe_mma16(hacc[1], a0, a1, a2, a3, b2, b3);
            if (has_hi) {
                moe_ldsm4(b0, b1, b2, b3, &s_X[16 + xt][ks * 16 + xc]);
                moe_mma16(hacc[2], a0, a1, a2, a3, b0, b1);
                moe_mma16(hacc[3], a0, a1, a2, a3, b2, b3);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
            float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
            acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y;
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
            if (k < cnt) out[(size_t)s_me[k] * n_embd + row_base + r] = (OT)(acc[nt][e] * s_ew[k]);
        }
    }
}

// Down (Q4H64) の行まとめ版 (PIPE2_DN_RT=2/4/8): 1 ブロックがチャンク (32 トークン) の入力を共有メモリに 1 回だけ載せ、
// 64 行 x RT を順に計算する。元の版は 64 行ごとに同じ入力を読み直していた (L2 から 1 回の Down で約 768 MB)。
// 重みは次の 128 列ぶんを先読みする。計算の順序は moe_q4h64_dn_mma_kernel と同じ (結果はビット一致)。
template<typename OT, int RT, int NW = 4>
__global__ void __launch_bounds__(NW * 32) moe_q4h64_dn_mma_rt_kernel(
    const BlockQ4H64* __restrict__ W_down, const __half* __restrict__ inter_h16,
    const int32_t* __restrict__ scratch, OT* __restrict__ out, int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    extern __shared__ __align__(16) unsigned char dn_smem[];
    const int LDX = n_ff + 8;
    __half* s_X = reinterpret_cast<__half*>(dn_smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);
    __shared__ int32_t s_me[32];
    __shared__ float s_ew[32];
    __shared__ uint32_t s_lut[256];
    if (tid < 32) { bool v = tid < cnt; s_me[tid] = v ? scratch[WMMA_OFF_ME + off + tid] : 0; s_ew[tid] = v ? l_w[off + tid] : 0.f; }
    for (int i = tid; i < 256; i += NW * 32) s_lut[i] = g_q4_t_h2[i];
    __syncthreads();
    const bool has_hi = cnt > 16;
    const int n_tok = has_hi ? 32 : 16;
    const int k8_stride = n_ff >> 3;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    for (int i = tid; i < n_tok * k8_stride; i += NW * 32) {
        int k_tok = i / k8_stride, col8 = i - k_tok * k8_stride;
        uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + col8) : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(s_X + (size_t)k_tok * LDX)[col8] = v;
    }
    __syncthreads();
    const int n_blks64 = n_ff >> 6;
    const int nb = n_ff >> 7;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int rt = 0; rt < RT; ++rt) {
        const int row_base = (blockIdx.x * RT + rt) * (NW * 16);
        const int w_row = warp * 16;
        const TileQ4H64_16* tiles = reinterpret_cast<const TileQ4H64_16*>(W_down + (size_t)expert * n_embd * n_blks64)
                                  + (size_t)((row_base + w_row) >> 4) * n_blks64;
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        uint32_t wA[2][8], wB[2][8]; __half2 dA[2], dB[2];
        auto ldw = [&](int b) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const TileQ4H64_16* tile = tiles + 2 * b + h;
                const uint4* pa = reinterpret_cast<const uint4*>(tile->qs[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->qs[g + 8]);
                uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), u0 = __ldg(pb), u1 = __ldg(pb + 1);
                wA[h][0] = v0.x; wA[h][1] = v0.y; wA[h][2] = v0.z; wA[h][3] = v0.w; wA[h][4] = v1.x; wA[h][5] = v1.y; wA[h][6] = v1.z; wA[h][7] = v1.w;
                wB[h][0] = u0.x; wB[h][1] = u0.y; wB[h][2] = u0.z; wB[h][3] = u0.w; wB[h][4] = u1.x; wB[h][5] = u1.y; wB[h][6] = u1.z; wB[h][7] = u1.w;
                dA[h] = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g])));
                dB[h] = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
            }
        };
        ldw(0);
        for (int b = 0; b < nb; ++b) {
            uint32_t cA[2][8], cB[2][8]; __half2 cdA[2], cdB[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int q = 0; q < 8; ++q) { cA[h][q] = wA[h][q]; cB[h][q] = wB[h][q]; }
                cdA[h] = dA[h]; cdB[h] = dB[h];
            }
            if (b + 1 < nb) ldw(b + 1);
            uint32_t hacc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int h = ks >> 2, kq = ks & 3;
                auto dq = [&](uint32_t w, __half2 d) -> uint32_t {
                    uint32_t u = s_lut[(w >> (8 * t)) & 0xFFu];
                    __half2 r = __hmul2(d, *reinterpret_cast<const __half2*>(&u));
                    return *reinterpret_cast<uint32_t*>(&r);
                };
                uint32_t a0 = dq(cA[h][2 * kq], cdA[h]), a2 = dq(cA[h][2 * kq + 1], cdA[h]);
                uint32_t a1 = dq(cB[h][2 * kq], cdB[h]), a3 = dq(cB[h][2 * kq + 1], cdB[h]);
                uint32_t b0, b1, b2, b3;
                const int kc = b * 128 + ks * 16 + xc;
                moe_ldsm4(b0, b1, b2, b3, s_X + (size_t)xt * LDX + kc);
                moe_mma16(hacc[0], a0, a1, a2, a3, b0, b1);
                moe_mma16(hacc[1], a0, a1, a2, a3, b2, b3);
                if (has_hi) {
                    moe_ldsm4(b0, b1, b2, b3, s_X + (size_t)(16 + xt) * LDX + kc);
                    moe_mma16(hacc[2], a0, a1, a2, a3, b0, b1);
                    moe_mma16(hacc[3], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
                acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y;
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) out[(size_t)s_me[k] * n_embd + row_base + r] = (OT)(acc[nt][e] * s_ew[k]);
            }
        }
    }
}

// Down (Q3H128) の行まとめ版: Q4 版 (moe_q4h64_dn_mma_rt_kernel) と同じ作り。結果は moe_q3h128_dn_mma_kernel とビット一致。
template<typename OT, int RT, int NW>
__global__ void __launch_bounds__(NW * 32) moe_q3h128_dn_mma_rt_kernel(
    const TileQ3H128_16* __restrict__ W_down, const __half* __restrict__ inter_h16,
    const int32_t* __restrict__ scratch, OT* __restrict__ out, int n_embd, int n_ff) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    extern __shared__ __align__(16) unsigned char dn_smem[];
    const int LDX = n_ff + 8;
    __half* s_X = reinterpret_cast<__half*>(dn_smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    const float* l_w = reinterpret_cast<const float*>(scratch + WMMA_OFF_W);
    __shared__ int32_t s_me[32];
    __shared__ float s_ew[32];
    __shared__ uint32_t s_lut[64];
    if (tid < 32) { bool v = tid < cnt; s_me[tid] = v ? scratch[WMMA_OFF_ME + off + tid] : 0; s_ew[tid] = v ? l_w[off + tid] : 0.f; }
    if (tid < 64) s_lut[tid] = g_q3_b_h2[tid];
    __syncthreads();
    const bool has_hi = cnt > 16;
    const int n_tok = has_hi ? 32 : 16;
    const int k8_stride = n_ff >> 3;
    const uint4* I8 = reinterpret_cast<const uint4*>(inter_h16);
    for (int i = tid; i < n_tok * k8_stride; i += NW * 32) {
        int k_tok = i / k8_stride, col8 = i - k_tok * k8_stride;
        uint4 v = (k_tok < cnt) ? __ldg(I8 + (size_t)s_me[k_tok] * k8_stride + col8) : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(s_X + (size_t)k_tok * LDX)[col8] = v;
    }
    __syncthreads();
    const int n_blks = n_ff >> 7;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    for (int rt = 0; rt < RT; ++rt) {
        const int row_base = (blockIdx.x * RT + rt) * (NW * 16);
        const int w_row = warp * 16;
        const TileQ3H128_16* tiles = W_down + (size_t)expert * (size_t)(n_embd >> 4) * n_blks + (size_t)((row_base + w_row) >> 4) * n_blks;
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        for (int b = 0; b < n_blks; ++b) {
            const TileQ3H128_16* tile = tiles + b;
            uint32_t loA[8], loB[8], hiA[4], hiB[4];
            { const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
              uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), w0 = __ldg(pb), w1 = __ldg(pb + 1);
              loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w;
              loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w;
              uint4 h0 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g])), h1 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8]));
              hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; }
            const __half2 dA = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g])));
            const __half2 dB = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
            uint32_t hacc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                q3_frag_pair(loA, hiA, ks, t, s_lut, dA, a0, a2);
                q3_frag_pair(loB, hiB, ks, t, s_lut, dB, a1, a3);
                uint32_t b0, b1, b2, b3;
                const int kc = b * 128 + ks * 16 + xc;
                moe_ldsm4(b0, b1, b2, b3, s_X + (size_t)xt * LDX + kc);
                moe_mma16(hacc[0], a0, a1, a2, a3, b0, b1);
                moe_mma16(hacc[1], a0, a1, a2, a3, b2, b3);
                if (has_hi) {
                    moe_ldsm4(b0, b1, b2, b3, s_X + (size_t)(16 + xt) * LDX + kc);
                    moe_mma16(hacc[2], a0, a1, a2, a3, b0, b1);
                    moe_mma16(hacc[3], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
                acc[nt][0] += x.x; acc[nt][1] += x.y; acc[nt][2] += y.x; acc[nt][3] += y.y;
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) out[(size_t)s_me[k] * n_embd + row_base + r] = (OT)(acc[nt][e] * s_ew[k]);
            }
        }
    }
}

template<typename OT>
static bool launch_q3_dn_rt(const void* W, const __half* inter, const int32_t* scr, OT* out, int n_embd, int n_ff, int max_ch, cudaStream_t st) {
    static const int rt = std::getenv("PIPE2_DN3_RT") ? atoi(std::getenv("PIPE2_DN3_RT")) : 16; // 0 で元の版
    if (rt != 16 || n_embd != 2048) return false;
    const size_t sm = (size_t)32 * (n_ff + 8) * sizeof(__half);
    auto kern = moe_q3h128_dn_mma_rt_kernel<OT, 16, 8>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    kern<<<dim3(1, max_ch), 256, sm, st>>>(reinterpret_cast<const TileQ3H128_16*>(W), inter, scr, out, n_embd, n_ff);
    return true;
}

static int moe_dn_rt() {
    static const int v = std::getenv("PIPE2_DN_RT") ? atoi(std::getenv("PIPE2_DN_RT")) : 16; // 既定: 8 warp x 16 タイル = 1 チャンク 1 ブロック (0 で元の版)
    return v;
}

template<typename OT>
static bool launch_q4_dn_rt(const void* W, const __half* inter, const int32_t* scr, OT* out, int n_embd, int n_ff, int max_ch, cudaStream_t st) {
    const int rt = moe_dn_rt();
    static const int nw = std::getenv("PIPE2_DN_NW") ? atoi(std::getenv("PIPE2_DN_NW")) : 8;
    if (nw == 16) {
        if (rt <= 0 || (n_embd / 256) % rt) return false;
        const size_t sm16 = (size_t)32 * (n_ff + 8) * sizeof(__half);
        auto go16 = [&](auto kern) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm16);
            kern<<<dim3(n_embd / 256 / rt, max_ch), 512, sm16, st>>>(reinterpret_cast<const BlockQ4H64*>(W), inter, scr, out, n_embd, n_ff);
        };
        if (rt == 8) go16(moe_q4h64_dn_mma_rt_kernel<OT, 8, 16>);
        else if (rt == 4) go16(moe_q4h64_dn_mma_rt_kernel<OT, 4, 16>);
        else return false;
        return true;
    }
    if (nw == 8) {
        if (rt <= 0 || (n_embd / 128) % rt) return false;
        const size_t sm8 = (size_t)32 * (n_ff + 8) * sizeof(__half);
        auto go8 = [&](auto kern) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm8);
            kern<<<dim3(n_embd / 128 / rt, max_ch), 256, sm8, st>>>(reinterpret_cast<const BlockQ4H64*>(W), inter, scr, out, n_embd, n_ff);
        };
        if (rt == 1) go8(moe_q4h64_dn_mma_rt_kernel<OT, 1, 8>);
        else if (rt == 4) go8(moe_q4h64_dn_mma_rt_kernel<OT, 4, 8>);
        else if (rt == 16) go8(moe_q4h64_dn_mma_rt_kernel<OT, 16, 8>);
        else if (rt == 8) go8(moe_q4h64_dn_mma_rt_kernel<OT, 8, 8>);
        else return false;
        return true;
    }
    if (rt <= 1 || (n_embd / 64) % rt) return false;
    const size_t sm = (size_t)32 * (n_ff + 8) * sizeof(__half);
    auto go = [&](auto kern) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        kern<<<dim3(n_embd / 64 / rt, max_ch), 128, sm, st>>>(reinterpret_cast<const BlockQ4H64*>(W), inter, scr, out, n_embd, n_ff);
    };
    if (rt == 2) go(moe_q4h64_dn_mma_rt_kernel<OT, 2>);
    else if (rt == 4) go(moe_q4h64_dn_mma_rt_kernel<OT, 4>);
    else if (rt == 8) go(moe_q4h64_dn_mma_rt_kernel<OT, 8>);
    else if (rt == 16) go(moe_q4h64_dn_mma_rt_kernel<OT, 16>);
    else if (rt == 32) go(moe_q4h64_dn_mma_rt_kernel<OT, 32>);
    else return false;
    return true;
}

// ============================================================================
// 試験: Q3 gate/up を INT8 の行列計算で (PIPE2_MOE_I8T=層番号、2026-12-12)
// 重みは Q3 の符号 (8 段) を int8 の段 (round(level * k)) に置き換え、入力はトークンごとに int8 化する。
// mma.m16n8k32.s8 で 128 列ごとに int32 で合計し、行のスケール d を掛けて float に足す。
// PRE=true は事前に int8 へ展開した重み (断片の並び) を読む版。
// ============================================================================
__device__ uint32_t g_i8_lv[2];      // 段 0..3 / 4..7 の int8 (byte_perm 用)
__device__ uint32_t g_i8_spL[256];   // lo2 の 1 バイト (2bit x4) → byte_perm の選択子
__device__ uint32_t g_i8_spH[16];    // hi1 の 4bit → 選択子の bit2

__global__ void quant_x_i8_kernel(const __half* __restrict__ X, int8_t* __restrict__ X8, float* __restrict__ xs, int K) {
    const int m = blockIdx.x, tid = threadIdx.x;
    const __half2* x = reinterpret_cast<const __half2*>(X + (size_t)m * K);
    float mx = 0.f;
    for (int i = tid; i < K / 2; i += 256) { float2 v = __half22float2(x[i]); mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y))); }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    mx = s_mx[0]; for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_mx[w]);
    const float inv = mx > 0.f ? 127.f / mx : 0.f;
    char2* o = reinterpret_cast<char2*>(X8 + (size_t)m * K);
    for (int i = tid; i < K / 2; i += 256) { float2 v = __half22float2(x[i]); o[i] = make_char2((signed char)__float2int_rn(v.x * inv), (signed char)__float2int_rn(v.y * inv)); }
    if (tid == 0) xs[m] = mx / 127.f;
}

__device__ __forceinline__ void mma_s8_16832(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 1 行分の lo (8 語) / hi (4 語) から、32 列組 kk の A 断片 2 語 (列 4t..4t+3 と 16+4t..16+4t+3) を作る
__device__ __forceinline__ void q3_i8_frag(const uint32_t* lo, const uint32_t* hi, int kk, int t, const uint32_t* spL, const uint32_t* spH,
                                           uint32_t lv0, uint32_t lv1, uint32_t& x0, uint32_t& x1) {
    uint32_t L0 = (lo[2 * kk] >> (8 * t)) & 0xFFu, L1 = (lo[2 * kk + 1] >> (8 * t)) & 0xFFu;
    uint32_t H0 = (hi[kk] >> (4 * t)) & 15u, H1 = (hi[kk] >> (16 + 4 * t)) & 15u;
    x0 = __byte_perm(lv0, lv1, spL[L0] | spH[H0]);
    x1 = __byte_perm(lv0, lv1, spL[L1] | spH[H1]);
}

template <bool PRE>
__global__ void __launch_bounds__(256, 4) moe_q3_gu_i8_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const uint4* __restrict__ P_gate, const uint4* __restrict__ P_up,
    const int8_t* __restrict__ X8, const float* __restrict__ xs, const int32_t* __restrict__ scratch,
    float* __restrict__ inter_out, int n_ff, int n_embd, float inv_k) {
    int c = blockIdx.y;
    if (c >= scratch[0]) return;
    const int row_base = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const bool is_up = warp >= 4;
    const int w_row = (warp & 3) * 16;
    const int expert = scratch[WMMA_OFF_EXP + c], cnt = scratch[WMMA_OFF_CNT + c], off = scratch[WMMA_OFF_OFF + c];
    __shared__ int32_t s_me[32], s_m[32];
    __shared__ float s_xs[32];
    __shared__ uint32_t s_spL[256], s_spH[16];
    __shared__ __align__(16) int8_t s_X[32][144];
    __shared__ float s_ou[64][33];
    if (tid < 32) { int me = (tid < cnt) ? scratch[WMMA_OFF_ME + off + tid] : 0; s_me[tid] = me; s_m[tid] = me >> 3; s_xs[tid] = (tid < cnt) ? xs[me >> 3] : 0.f; }
    if (!PRE) { s_spL[tid] = g_i8_spL[tid]; if (tid < 16) s_spH[tid] = g_i8_spH[tid]; }
    const uint32_t lv0 = g_i8_lv[0], lv1 = g_i8_lv[1];
    __syncthreads();
    const int n_blks = n_embd >> 7;
    const int tile16 = (row_base + w_row) >> 4;
    const size_t exp_tiles = (size_t)(n_ff >> 4);
    const TileQ3H128_16* w_exp = (is_up ? W_up : W_gate) + ((size_t)expert * exp_tiles + tile16) * n_blks;
    const uint4* p_exp = PRE ? (is_up ? P_up : P_gate) + (((size_t)expert * exp_tiles + tile16) * n_blks) * 128 + lane * 4 : nullptr;
    const uint4* X16 = reinterpret_cast<const uint4*>(X8);
    const int k16_stride = n_embd >> 4;
    const bool has_hi = cnt > 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    for (int b = 0; b < n_blks; ++b) {
        __syncthreads();
        {   // 32 トークン x 128 バイト = 256 x uint4
            int k_tok = tid >> 3, col = tid & 7;
            if (k_tok < (has_hi ? 32 : 16)) {
                uint4 v = (k_tok < cnt) ? __ldg(X16 + (size_t)s_m[k_tok] * k16_stride + (b << 3) + col) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_X[k_tok][col * 16]) = v;
            }
        }
        const TileQ3H128_16* tile = w_exp + b;
        uint32_t fa[4][4]; // [kk][a0..a3]
        if (PRE) {
            const uint4* pp = p_exp + (size_t)b * 128;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) { uint4 v = __ldg(pp + kk); fa[kk][0] = v.x; fa[kk][1] = v.y; fa[kk][2] = v.z; fa[kk][3] = v.w; }
        } else {
            uint32_t loA[8], loB[8], hiA[4], hiB[4];
            { const uint4* pa = reinterpret_cast<const uint4*>(tile->lo2[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->lo2[g + 8]);
              uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), w0 = __ldg(pb), w1 = __ldg(pb + 1);
              loA[0] = v0.x; loA[1] = v0.y; loA[2] = v0.z; loA[3] = v0.w; loA[4] = v1.x; loA[5] = v1.y; loA[6] = v1.z; loA[7] = v1.w;
              loB[0] = w0.x; loB[1] = w0.y; loB[2] = w0.z; loB[3] = w0.w; loB[4] = w1.x; loB[5] = w1.y; loB[6] = w1.z; loB[7] = w1.w;
              uint4 h0 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g])), h1 = __ldg(reinterpret_cast<const uint4*>(tile->hi1[g + 8]));
              hiA[0] = h0.x; hiA[1] = h0.y; hiA[2] = h0.z; hiA[3] = h0.w; hiB[0] = h1.x; hiB[1] = h1.y; hiB[2] = h1.z; hiB[3] = h1.w; }
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q3_i8_frag(loA, hiA, kk, t, s_spL, s_spH, lv0, lv1, fa[kk][0], fa[kk][2]);
                q3_i8_frag(loB, hiB, kk, t, s_spL, s_spH, lv0, lv1, fa[kk][1], fa[kk][3]);
            }
        }
        const float dA = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[g])));
        const float dB = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
        __syncthreads();
        int iacc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) iacc[i][0] = iacc[i][1] = iacc[i][2] = iacc[i][3] = 0;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt >= 2 && !has_hi) break;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + g][kk * 32 + 4 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[nt * 8 + g][kk * 32 + 16 + 4 * t]);
                mma_s8_16832(iacc[nt], fa[kk][0], fa[kk][1], fa[kk][2], fa[kk][3], b0, b1);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] += dA * (float)iacc[nt][0]; acc[nt][1] += dA * (float)iacc[nt][1];
            acc[nt][2] += dB * (float)iacc[nt][2]; acc[nt][3] += dB * (float)iacc[nt][3];
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int k = nt * 8 + 2 * t;
        const float s0 = s_xs[k] * inv_k, s1 = s_xs[k + 1] * inv_k;
        acc[nt][0] *= s0; acc[nt][1] *= s1; acc[nt][2] *= s0; acc[nt][3] *= s1;
    }
    if (is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int k = nt * 8 + 2 * t;
            s_ou[w_row + g][k] = acc[nt][0]; s_ou[w_row + g][k + 1] = acc[nt][1];
            s_ou[w_row + g + 8][k] = acc[nt][2]; s_ou[w_row + g + 8][k + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (!is_up) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int k = nt * 8 + 2 * t + (e & 1), r = w_row + g + ((e >> 1) << 3);
                if (k < cnt) {
                    float gv = acc[nt][e];
                    inter_out[(size_t)s_me[k] * n_ff + row_base + r] = (gv / (1.0f + expf(-gv))) * s_ou[r][k];
                }
            }
        }
    }
}

// 事前展開: Q3 タイル → 断片の並び (16 行 x 128 列ごとに 32 レーン x 4 uint4)
__global__ void q3_to_i8frag_kernel(const TileQ3H128_16* __restrict__ W, uint4* __restrict__ P, size_t n_tiles) {
    size_t i = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= n_tiles) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const TileQ3H128_16* tile = W + i;
    uint32_t loA[8], loB[8], hiA[4], hiB[4];
    for (int j = 0; j < 8; ++j) { loA[j] = reinterpret_cast<const uint32_t*>(tile->lo2[g])[j]; loB[j] = reinterpret_cast<const uint32_t*>(tile->lo2[g + 8])[j]; }
    for (int j = 0; j < 4; ++j) { hiA[j] = reinterpret_cast<const uint32_t*>(tile->hi1[g])[j]; hiB[j] = reinterpret_cast<const uint32_t*>(tile->hi1[g + 8])[j]; }
    const uint32_t lv0 = g_i8_lv[0], lv1 = g_i8_lv[1];
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t a0, a1, a2, a3;
        q3_i8_frag(loA, hiA, kk, t, g_i8_spL, g_i8_spH, lv0, lv1, a0, a2);
        q3_i8_frag(loB, hiB, kk, t, g_i8_spL, g_i8_spH, lv0, lv1, a1, a3);
        P[i * 128 + lane * 4 + kk] = make_uint4(a0, a1, a2, a3);
    }
}

// 本番用の INT8 gate/up (PIPE2_MOE_I8GU=1): 段の int8 化は最初の 1 回だけ (Q3 の段は全層共通)
static bool i8_gu_run(const void* Wg, const void* Wu, const __half* X, const int32_t* sc, float* out, int n_ff, int n_embd, int max_ch, int M, cudaStream_t st) {
    static float inv_k = 0.f;
    static int8_t* X8 = nullptr; static float* xs = nullptr; static int cap = 0;
    if (inv_k == 0.f) {
        uint32_t h2[64]; cudaMemcpyFromSymbol(h2, g_q3_b_h2, sizeof(h2));
        float lv[8]; for (int i = 0; i < 8; ++i) { __half_raw r; r.x = (unsigned short)(h2[i] & 0xFFFF); lv[i] = __half2float(__half(r)); }
        float amax = 0; for (float v : lv) amax = std::max(amax, std::fabs(v));
        float best_k = 127.f / amax, best_e = 1e9f;
        for (float k = 20.f; k * amax <= 127.49f; k += 0.01f) {
            float e = 0; for (float v : lv) if (v != 0.f) e = std::max(e, std::fabs(std::nearbyint(v * k) / k - v) / std::fabs(v));
            if (e < best_e) { best_e = e; best_k = k; }
        }
        int8_t q8[8]; for (int i = 0; i < 8; ++i) q8[i] = (int8_t)std::nearbyint(lv[i] * best_k);
        uint32_t hlv[2]; std::memcpy(hlv, q8, 8);
        uint32_t spL[256], spH[16];
        for (int L = 0; L < 256; ++L) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= ((L >> (2 * i)) & 3u) << (4 * i); spL[L] = v; }
        for (int H = 0; H < 16; ++H) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= ((H >> i) & 1u) << (4 * i + 2); spH[H] = v; }
        cudaMemcpyToSymbol(g_i8_lv, hlv, sizeof(hlv)); cudaMemcpyToSymbol(g_i8_spL, spL, sizeof(spL)); cudaMemcpyToSymbol(g_i8_spH, spH, sizeof(spH));
        inv_k = 1.f / best_k;
        fprintf(stderr, "[MOE-I8GU] on: k=%.2f max level rel err %.4f\n", best_k, best_e);
    }
    if (M > cap) {
        if (X8) { cudaFree(X8); cudaFree(xs); }
        if (cudaMalloc(&X8, (size_t)M * n_embd) != cudaSuccess || cudaMalloc(&xs, (size_t)M * 4) != cudaSuccess) { cudaGetLastError(); X8 = nullptr; xs = nullptr; cap = 0; return false; }
        cap = M;
    }
    quant_x_i8_kernel<<<M, 256, 0, st>>>(X, X8, xs, n_embd);
    moe_q3_gu_i8_kernel<false><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wu),
        nullptr, nullptr, X8, xs, sc, out, n_ff, n_embd, inv_k);
    return true;
}

void moe_i8_gu_test(const void* Wg, const void* Wu, const void* Wd, bool dn_q4, const __half* X, const int32_t* top_ids, const float* top_w,
                    const float* ref_out, int M, int n_embd, int n_ff, int layer, cudaStream_t st, const MoePart& mp) {
    // 段の int8 化: Q3 の 8 段を読み出し、相対誤差が最小の k (最大 |段| * k <= 127) を選ぶ
    uint32_t h2[64]; cudaMemcpyFromSymbol(h2, g_q3_b_h2, sizeof(h2));
    float lv[8]; for (int i = 0; i < 8; ++i) { __half_raw r; r.x = (unsigned short)(h2[i] & 0xFFFF); lv[i] = __half2float(__half(r)); }
    float amax = 0; for (float v : lv) amax = std::max(amax, std::fabs(v));
    float best_k = 127.f / amax, best_e = 1e9f;
    for (float k = 20.f; k * amax <= 127.49f; k += 0.01f) {
        float e = 0; for (float v : lv) if (v != 0.f) e = std::max(e, std::fabs(std::nearbyint(v * k) / k - v) / std::fabs(v));
        if (e < best_e) { best_e = e; best_k = k; }
    }
    int8_t q8[8]; for (int i = 0; i < 8; ++i) q8[i] = (int8_t)std::nearbyint(lv[i] * best_k);
    uint32_t hlv[2]; std::memcpy(hlv, q8, 8);
    uint32_t spL[256], spH[16];
    for (int L = 0; L < 256; ++L) { uint32_t s = 0; for (int i = 0; i < 4; ++i) s |= ((L >> (2 * i)) & 3u) << (4 * i); spL[L] = s; }
    for (int H = 0; H < 16; ++H) { uint32_t s = 0; for (int i = 0; i < 4; ++i) s |= ((H >> i) & 1u) << (4 * i + 2); spH[H] = s; }
    cudaMemcpyToSymbol(g_i8_lv, hlv, sizeof(hlv)); cudaMemcpyToSymbol(g_i8_spL, spL, sizeof(spL)); cudaMemcpyToSymbol(g_i8_spH, spH, sizeof(spH));
    fprintf(stderr, "[I8T] layer %d levels:", layer); for (int i = 0; i < 8; ++i) fprintf(stderr, " %.4f->%d", lv[i], q8[i]);
    fprintf(stderr, "  k=%.2f max rel err %.4f\n", best_k, best_e);

    int32_t* scr; float *interA, *interB, *outA, *outB, *xs; __half* interh; int8_t* X8;
    const size_t ni = (size_t)M * 8 * n_ff;
    cudaMalloc(&scr, 72000 * 4); cudaMalloc(&interA, ni * 4); cudaMalloc(&interB, ni * 4); cudaMalloc(&interh, ni * 2);
    cudaMalloc(&outA, (size_t)M * n_embd * 4); cudaMalloc(&outB, (size_t)M * n_embd * 4); cudaMalloc(&X8, (size_t)M * n_embd); cudaMalloc(&xs, M * 4);
    int max_ch = M * 8; if (max_ch > M * 8 / 32 + 256) max_ch = M * 8 / 32 + 256;
    moe_group_experts_wmma_kernel<32><<<1, 256, 0, st>>>(top_ids, top_w, scr, M);
    const float inv_k = 1.f / best_k;
    auto runA = [&]() { launch_q3_gu_mma(Wg, Wu, X, scr, interA, n_ff, n_embd, max_ch, st); };
    auto runB = [&]() {
        quant_x_i8_kernel<<<M, 256, 0, st>>>(X, X8, xs, n_embd);
        moe_q3_gu_i8_kernel<false><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wu),
            nullptr, nullptr, X8, xs, scr, interB, n_ff, n_embd, inv_k);
    };
    auto tail = [&](const float* inter, float* out) { // fwht → down → 合計 (本番と同じ道)
        launch_fwht_128_h16(inter, interh, M * 8, n_ff, st);
        float* part = moe_part_begin(mp, M, n_embd, true, st);
        if (dn_q4) launch_q4_dn_rt(Wd, interh, scr, reinterpret_cast<__half*>(part), n_embd, n_ff, max_ch, st);
        else launch_q3_dn_rt(Wd, interh, scr, reinterpret_cast<__half*>(part), n_embd, n_ff, max_ch, st);
        launch_moe_dn_part_reduce_h16(part, out, M, n_embd, st);
    };
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto timeit = [&](auto fn) { float ms; cudaEventRecord(e0, st); fn(); cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); return ms; };
    runA(); runB(); cudaStreamSynchronize(st);
    const int R = 20; float tA = 0, tB = 0;
    for (int r = 0; r < R; ++r) { if (r & 1) { tB += timeit(runB); tA += timeit(runA); } else { tA += timeit(runA); tB += timeit(runB); } }
    float tQ = 0; for (int r = 0; r < R; ++r) tQ += timeit([&]() { quant_x_i8_kernel<<<M, 256, 0, st>>>(X, X8, xs, n_embd); });
    // 誤差: gate/up 出力と層出力
    std::vector<float> a(ni), b(ni);
    cudaMemcpy(a.data(), interA, ni * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), interB, ni * 4, cudaMemcpyDeviceToHost);
    auto relerr = [](const std::vector<float>& x, const std::vector<float>& y, double& mx) { double se = 0, sr = 0; mx = 0;
        for (size_t i = 0; i < x.size(); ++i) { double d = (double)y[i] - x[i]; se += d * d; sr += (double)x[i] * x[i]; mx = std::max(mx, std::fabs(d)); } return std::sqrt(se / std::max(sr, 1e-30)); };
    double m1; double r1 = relerr(a, b, m1);
    tail(interA, outA); tail(interB, outB); cudaStreamSynchronize(st);
    const size_t no = (size_t)M * n_embd;
    std::vector<float> oa(no), ob(no), orf(no);
    cudaMemcpy(oa.data(), outA, no * 4, cudaMemcpyDeviceToHost); cudaMemcpy(ob.data(), outB, no * 4, cudaMemcpyDeviceToHost); cudaMemcpy(orf.data(), ref_out, no * 4, cudaMemcpyDeviceToHost);
    double m0, m2; double r0 = relerr(orf, oa, m0); double r2 = relerr(oa, ob, m2);
    fprintf(stderr, "[I8T] layer %d gu: Q3(now) %.3f ms | i8 in-kernel %.3f ms (quant %.3f) = %+.1f%%\n", layer, tA / R, tB / R, tQ / R, 100.0 * (tB - tA) / tA);
    fprintf(stderr, "[I8T] layer %d err: gu rel-RMS %.4f (max %.3g) | layer out rel-RMS %.4f (max %.3g) | check now-vs-engine %.2g\n", layer, r1, m1, r2, m2, r0);
    // 事前展開版: gate 1 本分だけ確保し、up にも同じものを使う (読み込み量と計算量は本物と同じ、出力は比較用の gate=up 版と照合)
    const size_t n_tiles = (size_t)256 * (n_ff >> 4) * (n_embd >> 7);
    uint4* P = nullptr;
    if (cudaMalloc(&P, n_tiles * 128 * sizeof(uint4)) != cudaSuccess) { cudaGetLastError(); fprintf(stderr, "[I8T] pre: no VRAM for %.0f MiB\n", n_tiles * 2048.0 / 1048576); }
    else {
        q3_to_i8frag_kernel<<<(unsigned)((n_tiles + 7) / 8), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), P, n_tiles);
        auto runP = [&]() { quant_x_i8_kernel<<<M, 256, 0, st>>>(X, X8, xs, n_embd);
            moe_q3_gu_i8_kernel<true><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wg),
                P, P, X8, xs, scr, interB, n_ff, n_embd, inv_k); };
        auto runG = [&]() { quant_x_i8_kernel<<<M, 256, 0, st>>>(X, X8, xs, n_embd);
            moe_q3_gu_i8_kernel<false><<<dim3(n_ff / 64, max_ch), 256, 0, st>>>(reinterpret_cast<const TileQ3H128_16*>(Wg), reinterpret_cast<const TileQ3H128_16*>(Wg),
                nullptr, nullptr, X8, xs, scr, interA, n_ff, n_embd, inv_k); };
        runP(); runG(); cudaStreamSynchronize(st);
        float tP = 0, tG = 0; for (int r = 0; r < R; ++r) { if (r & 1) { tG += timeit(runG); tP += timeit(runP); } else { tP += timeit(runP); tG += timeit(runG); } }
        cudaMemcpy(a.data(), interA, ni * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), interB, ni * 4, cudaMemcpyDeviceToHost);
        double mp; double rp = relerr(a, b, mp);
        fprintf(stderr, "[I8T] layer %d pre-expanded i8 %.3f ms (in-kernel same data %.3f ms) vs Q3(now) %.3f = %+.1f%%; layout check diff %.2g; extra %.0f MiB per matrix\n",
            layer, tP / R, tG / R, tA / R, 100.0 * (tP - tA) / tA, rp, n_tiles * 2048.0 / 1048576);
        cudaFree(P);
    }
    cudaFree(scr); cudaFree(interA); cudaFree(interB); cudaFree(interh); cudaFree(outA); cudaFree(outB); cudaFree(X8); cudaFree(xs);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// Q3-FP4 F64 gate/up (PIPE2_FP4GU のサイドカーを読んだ時だけ。W_gate = K3 タイル、W_up = テンソル係数)
int fp4gu_engine_run(const void* W, const void* gs, const __half* X, const int32_t* sc, float* out, int M, int n_ff, int n_embd, int max_ch, cudaStream_t st);
void fp4gu_prealloc(int M, int n_embd);
static bool g_fp4gu_any = false;               // F64 の層が 1 つでもある
static std::vector<const void*> g_f64_gate;     // F64 の層の gate ポインタ (層ごとの混合用、PIPE2_FP4GU_KEEP_Q3)
void fp4gu_register_layer(const void* gate) { g_f64_gate.push_back(gate); }
static long long g_mix_q3_calls = 0, g_mix_q3_tok = 0;   // 混合時に Q3 の層を通った MoE 呼び出し (PIPE2_FP4GU_LOG の集計用、Graph 再生は数えない)
static int32_t* g_fp4gu_scr = nullptr;   // decode (M=1) は並べ替え領域を渡されないので専用のものを使う
// 照合用: エンジンと同じ並べ替え (CHUNK 32) を GPU で作る
__declspec(dllexport) void moe_group_wmma32_for_test(const int32_t* top_ids, const float* top_w, int32_t* scr, int M, cudaStream_t st) {
    moe_group_experts_wmma_kernel<32><<<1, 256, 0, st>>>(top_ids, top_w, scr, M);
}
void set_fp4gu_mode(bool on) {
    g_fp4gu_any = on;
    if (on && !g_fp4gu_scr) { cudaMalloc(&g_fp4gu_scr, 72000 * sizeof(int32_t)); fp4gu_prealloc(2048, 2048); }
}
bool g_moe_test_nofuse = false, g_moe_test_nodedup = false; int g_moe_test_gu = 0, g_moe_test_dn = 0;   // MoE 単体比較用 (pipe2_moe_path_test だけが立てる)
void launch_moe_mixed_batched(
    const void* W_gate, const void* W_up, const void* W_down,
    const __half* X_h16, const int32_t* top_ids, const float* top_w,
    float* inter_buf, __half* inter_h16_buf, float* out, int32_t* dedup_scratch,
    bool gu_is_q2h, bool dn_is_q2h, int M, int n_embd, int n_ff, cudaStream_t stream, const MoePart& mp,
    bool dn_is_q4h, const VerifyMoeOptions* verify) {
    static const bool dn_tile = !(std::getenv("PIPE2_DN_TILE") && atoi(std::getenv("PIPE2_DN_TILE")) == 0); // まとめ版 Down をタイル読みで
    static const bool no_small_dedup = (std::getenv("PIPE2_MOE_NO_DEDUP") != nullptr);
    static const bool fp32_acc = (std::getenv("PIPE2_MOE_FP32_ACC") != nullptr);
    // この呼び出しの層が F64 か (gate ポインタで判定。prefill / decode / verify / CUDA Graph の取り込みとも同じ関数を通る)
    const bool g_fp4gu = g_fp4gu_any && std::find(g_f64_gate.begin(), g_f64_gate.end(), W_gate) != g_f64_gate.end();
    if (g_fp4gu_any && !g_fp4gu) { g_mix_q3_calls++; g_mix_q3_tok += M; }
    const bool small_group=M>=2 && M<32 && dedup_scratch && !gu_is_q2h && !dn_is_q2h && !no_small_dedup && !g_moe_test_nodedup && !g_fp4gu;
    cudaEvent_t down_ready=verify?verify->down_ready:nullptr;
    cudaEvent_t gu_ready=verify?verify->gu_ready:nullptr;
    if(!small_group && gu_ready && cudaStreamWaitEvent(stream,gu_ready,0)!=cudaSuccess) std::abort();
    if(!small_group && down_ready && cudaStreamWaitEvent(stream,down_ready,0)!=cudaSuccess) std::abort();
    if (small_group) {
        const int flags = verify && M <= 8 ? verify->flags : 0;
        cudaEvent_t* marks = verify ? verify->marks : nullptr;
        static const int schedule = [] {
            const char* p = std::getenv("PIPE2_MOE_SCHEDULE");
            return p && (p[0]=='1' || p[0]=='2' || p[0]=='3') && !p[1] ? p[0]-'0' : 0;
        }();
        const bool can_schedule = (flags & 1) && dn_is_q4h && dn_tile && n_embd==2048 && n_ff==512;
        const bool heavy = can_schedule && (schedule==1 || schedule==2);
        const bool four_warps = can_schedule && (schedule==2 || schedule==3);
        const bool split_gu=gu_ready && verify->pending && flags==3 && !heavy && n_embd==2048 && n_ff==512;
        static const int pack_mode=[] {
            const char* p=std::getenv("PIPE2_VERIFY_PACK");
            int mode=p && !std::strcmp(p,"ids") ? 1 : p && !std::strcmp(p,"meta") ? 2 : p && !std::strcmp(p,"pair") ? 3 : 0;
            if(mode) fprintf(stderr,"[Verify] pack=%d\n",mode);
            return mode;
        }();
        const int pack=flags==3 && !heavy && !split_gu && n_embd==2048 && n_ff==512 ? pack_mode : 0;
        if(pack==1) moe_group_experts_kernel<true,false,false,1><<<1,256,0,stream>>>(top_ids,top_w,dedup_scratch,M);
        else if(pack==2) moe_group_experts_kernel<true,false,false,2><<<1,256,0,stream>>>(top_ids,top_w,dedup_scratch,M);
        else if(pack==3) moe_group_experts_kernel<true,false,false,3><<<1,256,0,stream>>>(top_ids,top_w,dedup_scratch,M);
        else if (split_gu) moe_group_experts_kernel<true,false,true><<<1,256,0,stream>>>(top_ids,top_w,dedup_scratch,M,verify->pending);
        else if (heavy) moe_group_experts_kernel<true,true><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        else if (flags & 1) moe_group_experts_kernel<true><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        else moe_group_experts_kernel<false><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        if (marks) cudaEventRecordWithFlags(marks[0], stream, cudaEventRecordExternal);
        // gate/up: 1 = 通常 (top_ids 順、FP32 累積) / 0 = grouped (既定) / grouped の FP32 累積版 (試作: PIPE2_MOE_GU_F32=1 か試験フラグ)
        static const bool gu_f32_env = std::getenv("PIPE2_MOE_GU_F32") && atoi(std::getenv("PIPE2_MOE_GU_F32")) != 0;
        static const int layout=[] {
            const char* p=std::getenv("PIPE2_VERIFY_GU_LAYOUT");
            return p && !std::strcmp(p,"xor") ? 1 : p && !std::strcmp(p,"pad") ? 2 : 0;
        }();
        static const int gu_tune = [] {
            const char* v = std::getenv("PIPE2_VERIFY_GU_BLOCK");
            return v && (v[0]=='1' || v[0]=='2') && !v[1] ? v[0]-'0' : 0;
        }();
        const bool early=split_gu && gu_tune==1 && !layout && !gu_f32_env && !g_moe_test_gu;
        if(gu_ready && !early && cudaStreamWaitEvent(stream,gu_ready,0)!=cudaSuccess) std::abort();
        if(early) {
            auto gate=reinterpret_cast<const TileQ3H128_16*>(W_gate);
            auto up=reinterpret_cast<const TileQ3H128_16*>(W_up);
            moe_q3h128_tile_gu_grouped_kernel<false,true,0,1,1><<<dim3(32,M*8),256,0,stream>>>(
                gate,up,X_h16,dedup_scratch,inter_buf,n_ff,n_embd);
            if(cudaStreamWaitEvent(stream,gu_ready,0)!=cudaSuccess) std::abort();
            moe_q3h128_tile_gu_grouped_kernel<false,true,0,1,2><<<dim3(32,2),256,0,stream>>>(
                gate,up,X_h16,dedup_scratch,inter_buf,n_ff,n_embd);
        }
        else if (g_moe_test_gu == 1) launch_moe_q3h128_tile_gu(W_gate, W_up, X_h16, true, top_ids, inter_buf, M, n_ff, n_embd, stream);
        else if (gu_f32_env || g_moe_test_gu == 2) moe_q3h128_tile_gu_grouped_kernel<true><<<dim3(n_ff >> 4, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up), X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        else if (gu_tune && (flags & 2) && n_embd==2048 && n_ff==512 && !layout) {
            auto gate = reinterpret_cast<const TileQ3H128_16*>(W_gate);
            auto up = reinterpret_cast<const TileQ3H128_16*>(W_up);
            static const int gu_reduce=[] {
                const char* p=std::getenv("PIPE2_VERIFY_GU_REDUCE");
                int mode=p && !std::strcmp(p,"reg") ? 1 : p && !std::strcmp(p,"warp") ? 2 : 0;
                if(mode) fprintf(stderr,"[Verify] GU reduce=%d\n",mode);
                return mode;
            }();
            if (pack==1 && gu_tune==1)
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,3><<<dim3(32,M*8),256,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            else if (pack==2 && gu_tune==1 && gu_reduce==1)
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,6><<<dim3(32,M*8),256,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            else if (pack==2 && gu_tune==1 && gu_reduce==2)
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,7><<<dim3(32,M*8),256,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            else if (pack==2 && gu_tune==1)
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,4><<<dim3(32,M*8),256,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            else if (pack==3 && gu_tune==1)
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,5><<<dim3(32,M*8),256,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            else if (gu_tune==2)
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,2><<<dim3(16,M*8),512,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            else
                moe_q3h128_tile_gu_grouped_kernel<false,true,0,1><<<dim3(32,M*8),256,0,stream>>>(
                    gate, up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        }
        else if ((flags & 2) && n_embd==2048 && layout==1) moe_q3h128_tile_gu_grouped_kernel<false,true,1><<<dim3(n_ff >> 4, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up), X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        else if ((flags & 2) && n_embd==2048 && layout==2) moe_q3h128_tile_gu_grouped_kernel<false,true,2><<<dim3(n_ff >> 4, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up), X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        else if (flags & 2) moe_q3h128_tile_gu_grouped_kernel<false,true><<<dim3(n_ff >> 4, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up), X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        else moe_q3h128_tile_gu_grouped_kernel<false><<<dim3(n_ff >> 4, M * 8), 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate),
            reinterpret_cast<const TileQ3H128_16*>(W_up),
            X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        if (marks) cudaEventRecordWithFlags(marks[1], stream, cudaEventRecordExternal);
        launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
        if(down_ready && cudaStreamWaitEvent(stream,down_ready,0)!=cudaSuccess) std::abort();
        // Q3 Down only. FWHT output keeps the original token x top-8 order.
        // The direct kernel already weights and reduces all experts per token.
        static const bool dn_f32 = std::getenv("PIPE2_MOE_DN_F32") && atoi(std::getenv("PIPE2_MOE_DN_F32")) == 1;
        if (dn_f32 && !dn_is_q4h && n_ff == 512 && n_embd == 2048) {
            launch_moe_q3h128_tile_dn(W_down, inter_h16_buf, true, top_ids, top_w, out, M, n_embd, n_ff, stream);
            return;
        }
        if (g_moe_test_dn == 1 && dn_is_q4h) {   // down: 通常 (top_ids・top_w で直接 out へ)
            moe_q4h64_dn_batched_kernel<<<dim3((n_embd + 7) / 8, M), 256, 0, stream>>>(
                reinterpret_cast<const BlockQ4H64*>(W_down), inter_h16_buf, top_ids, top_w, out, n_embd, n_ff);
            return;
        }
        float* part = moe_part_begin(mp, M, n_embd, false, stream);
        if (dn_is_q4h) {
            static const int dn_mode = [] {
                const char* v = std::getenv("PIPE2_VERIFY_DN");
                return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0]-'0' : 0;
            }();
            if (four_warps && dn_mode==2 && pack==2 && verify->defer_fp32) {
                static const int fuse=[] {
                    const char* p=std::getenv("PIPE2_VERIFY_DN_ADD");
                    int mode=p && !std::strcmp(p,"sum") ? 1 : p && !std::strcmp(p,"cached") ? 2 : 0;
                    if(mode) fprintf(stderr,"[Verify] Down add=%d\n",mode);
                    return mode;
                }();
                if(fuse) {
                    auto weights=reinterpret_cast<const TileQ4H64_16*>(W_down);
                    if(fuse==2)
                        moe_q4h64_dn_grouped_tile_kernel<3,4><<<dim3(32,M*8),128,0,stream>>>(
                            weights,inter_h16_buf,dedup_scratch,part,n_embd,n_ff);
                    else
                        moe_q4h64_dn_grouped_tile_kernel<2,4><<<dim3(32,M*8),128,0,stream>>>(
                            weights,inter_h16_buf,dedup_scratch,part,n_embd,n_ff);
                    if(marks) cudaEventRecordWithFlags(marks[2],stream,cudaEventRecordExternal);
                    *verify->defer_fp32=true;
                    return;
                }
            }
            if (four_warps && dn_mode==2) {
                // Preserve both shared LUT and shared input staging for the 128-thread CTA.
                moe_q4h64_dn_grouped_tile_kernel<2,4><<<dim3(32,M*8),128,0,stream>>>(
                    reinterpret_cast<const TileQ4H64_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            } else if (four_warps && !dn_mode) {
                moe_q4h64_dn_grouped_tile_kernel<0,4><<<dim3(32,M*8),128,0,stream>>>(
                    reinterpret_cast<const TileQ4H64_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            } else if (dn_tile && verify && M <= 8 && n_embd == 2048 && n_ff == 512 && dn_mode) {
                auto weights = reinterpret_cast<const TileQ4H64_16*>(W_down);
                if (dn_mode == 1)
                    moe_q4h64_dn_grouped_tile_kernel<1><<<dim3(16,M*8),256,0,stream>>>(
                        weights, inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
                else if (dn_mode == 2)
                    moe_q4h64_dn_grouped_tile_kernel<2><<<dim3(16,M*8),256,0,stream>>>(
                        weights, inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
                else
                    moe_q4h64_dn_grouped_tile_kernel<1,4><<<dim3(32,M*8),128,0,stream>>>(
                        weights, inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            } else if (dn_tile) moe_q4h64_dn_grouped_tile_kernel<0><<<dim3((n_embd >> 4) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const TileQ4H64_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            else moe_q4h64_dn_grouped_kernel<<<dim3((n_embd + 7) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const BlockQ4H64*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        } else {
            moe_q3h128_tile_dn_grouped_kernel<<<dim3(n_embd >> 4, M * 8), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        }
        if (marks) cudaEventRecordWithFlags(marks[2], stream, cudaEventRecordExternal);
        launch_moe_dn_part_reduce(part, out, M, n_embd, stream);
        return;
    }
    if (std::getenv("PIPE2_MOE_DNCOUNT")) fprintf(stderr, "[MOE-DNC0] M=%d q4dn=%d q2gu=%d q2dn=%d\n", M, (int)dn_is_q4h, (int)gu_is_q2h, (int)dn_is_q2h);
    if (g_fp4gu && !dedup_scratch) dedup_scratch = g_fp4gu_scr;
    if (g_fp4gu && dn_is_q2h) { fprintf(stderr, "[FP4GU] 並べ替え用の領域が無い経路 (M=%d) は未対応\n", M); exit(1); }
    if ((M >= 128 || g_fp4gu) && dedup_scratch && !dn_is_q2h) {
        if (!gu_is_q2h && !dn_is_q4h && !g_fp4gu) {
            launch_moe_q3h128_batched(W_gate, W_up, W_down, X_h16, top_ids, top_w,
                                      inter_buf, inter_h16_buf, out, dedup_scratch, M, n_embd, n_ff, stream, mp);
            return;
        }
        int max_ch = M * 8;
        if (max_ch > M * 8 / 32 + 256) max_ch = M * 8 / 32 + 256; // M=2048 で 768 (従来どおり)
        moe_group_experts_wmma_kernel<32><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        bool gw = false;   // PIPE2_MOE_GUWHT の融合版を使った (別の WHT は不要)
        if (g_fp4gu) {
            const int path = fp4gu_engine_run(W_gate, W_up, X_h16, dedup_scratch, inter_buf, M, n_ff, n_embd, max_ch, stream);
            static long long n_path[3] = {0, 0, 0}; static long long n_tok[3] = {0, 0, 0}; static bool reg = false;
            n_path[path]++; n_tok[path] += M;
            if (!reg && std::getenv("PIPE2_FP4GU_LOG")) { reg = true; std::atexit([] { fprintf(stderr, "[FP4GU] 集計: 展開経路 %lld 回 (%lld トークン)、T1+K3opt %lld 回 (%lld トークン)、Q3 の層 %lld 回 (%lld トークン)\n", n_path[1], n_tok[1], n_path[2], n_tok[2], g_mix_q3_calls, g_mix_q3_tok); }); }
            static const int log_every = std::getenv("PIPE2_FP4GU_LOG_EVERY") ? std::max(1, atoi(std::getenv("PIPE2_FP4GU_LOG_EVERY"))) : 40;   // 1 にすると要求の前後の差を正確に取れる
            if (std::getenv("PIPE2_FP4GU_LOG") && path == 2 && n_path[2] % log_every == 0)   // サーバーは強制終了するので、K3opt 40 回 (= 1 チャンク分) ごとに累計を出す (読みの前後の差で確認)
                fprintf(stderr, "[FP4GU] 途中集計: 展開経路 %lld 回 (%lld トークン)、T1+K3opt %lld 回 (%lld トークン)、Q3 の層 %lld 回 (%lld トークン)\n", n_path[1], n_tok[1], n_path[2], n_tok[2], g_mix_q3_calls, g_mix_q3_tok);
            static int logged = 0; static int seen[8] = {0};
            if (std::getenv("PIPE2_FP4GU_LOG") && logged < 8) { bool nw = true; for (int i = 0; i < logged; ++i) if (seen[i] == M * 4 + path) nw = false;
                if (nw) { seen[logged++] = M * 4 + path; fprintf(stderr, "[FP4GU] M=%d -> %s\n", M, path == 1 ? "展開 (FP16 入力)" : "T1 + K3opt"); } }
        } else if (gu_is_q2h) {
            moe_q2h128_gu_wmma_kernel<<<dim3(n_ff / 64, max_ch), 256, 0, stream>>>(
                reinterpret_cast<const BlockQ2H128*>(W_gate),
                reinterpret_cast<const BlockQ2H128*>(W_up),
                X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        } else {
            if (fp32_acc) {
                moe_q3h128_gu_wmma_kernel<float><<<dim3(n_ff / 64, max_ch), 256, 0, stream>>>(
                    reinterpret_cast<const TileQ3H128_16*>(W_gate),
                    reinterpret_cast<const TileQ3H128_16*>(W_up),
                    X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            } else if (moe_gu_mma_on()) {
                g_gu_M = M; if (!(gw = gu_wht_try(W_gate, W_up, X_h16, dedup_scratch, inter_h16_buf, n_ff, n_embd, max_ch, stream))) launch_q3_gu_mma(W_gate, W_up, X_h16, dedup_scratch, inter_buf, n_ff, n_embd, max_ch, stream); g_gu_M = 0;
            } else {
                moe_q3h128_gu_wmma_kernel<__half><<<dim3(n_ff / 64, max_ch), 256, 0, stream>>>(
                    reinterpret_cast<const TileQ3H128_16*>(W_gate),
                    reinterpret_cast<const TileQ3H128_16*>(W_up),
                    X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
            }
        }
        if (!gw) launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
        float* part = moe_part_begin(mp, M, n_embd, !fp32_acc && moe_gu_mma_on() && moe_dn_h16_on() && (dn_is_q4h || (q3_mma_mask() & 2)), stream); // 部分和 [M*8, n_embd] (atomicAdd をやめて結果を毎回同じにする)
        bool dn_h16_used = false;
        auto dn_q4_run = [&]() {
        if (dn_is_q4h) {
            if (fp32_acc) {
                moe_q4h64_dn_wmma_kernel<float><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                    reinterpret_cast<const BlockQ4H64*>(W_down),
                    inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            } else if (moe_gu_mma_on()) {
                { if (moe_dn_h16_on() && launch_q4_dn_rt(W_down, inter_h16_buf, dedup_scratch, reinterpret_cast<__half*>(part), n_embd, n_ff, max_ch, stream)) dn_h16_used = true;
                  else if (!moe_dn_h16_on() && launch_q4_dn_rt(W_down, inter_h16_buf, dedup_scratch, part, n_embd, n_ff, max_ch, stream)) {}
                  else { if (moe_dn_h16_on()) { moe_q4h64_dn_mma_kernel<__half><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                    reinterpret_cast<const BlockQ4H64*>(W_down),
                    inter_h16_buf, dedup_scratch, reinterpret_cast<__half*>(part), n_embd, n_ff); dn_h16_used = true; }
              else moe_q4h64_dn_mma_kernel<float><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                    reinterpret_cast<const BlockQ4H64*>(W_down),
                    inter_h16_buf, dedup_scratch, part, n_embd, n_ff); } }
            } else {
                moe_q4h64_dn_wmma_kernel<__half><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                    reinterpret_cast<const BlockQ4H64*>(W_down),
                    inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            }
        } else if (!fp32_acc && moe_gu_mma_on() && (q3_mma_mask() & 2)) {
            { if (moe_dn_h16_on() && launch_q3_dn_rt(W_down, inter_h16_buf, dedup_scratch, reinterpret_cast<__half*>(part), n_embd, n_ff, max_ch, stream)) dn_h16_used = true;
              else if (!moe_dn_h16_on() && launch_q3_dn_rt(W_down, inter_h16_buf, dedup_scratch, part, n_embd, n_ff, max_ch, stream)) {}
              else { if (moe_dn_h16_on()) { moe_q3h128_dn_mma_kernel<__half><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down), inter_h16_buf, dedup_scratch, reinterpret_cast<__half*>(part), n_embd, n_ff); dn_h16_used = true; }
              else moe_q3h128_dn_mma_kernel<float><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff); } }
        } else {
            moe_q3h128_dn_wmma_kernel<float><<<dim3(n_embd / 64, max_ch), 128, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        }
        };
        dn_q4_run();
        if (g_moe_defer_reduce && dn_h16_used && M >= 128) { g_moe_deferred = true; return; }   // 合算は共有 expert の加算と一緒にエンジン側で
        auto red_run = [&]() { if (dn_h16_used) launch_moe_dn_part_reduce_h16(part, out, M, n_embd, stream); else launch_moe_dn_part_reduce(part, out, M, n_embd, stream); }; // 8 スロットを決まった順序で合計
        red_run();
        {   // 試験 (PIPE2_MOE_DNT=n): Q4 down を使う M=2048 の n 番目の呼び出しで、保存された入力 (inter_h16、並べ替え) のまま down と合計を再実行して照合・計時
            static const int dnt = std::getenv("PIPE2_MOE_DNT") ? atoi(std::getenv("PIPE2_MOE_DNT")) : -1;
            static int dnc = 0;
            if (dnt >= 0 && dn_is_q4h && M == 2048 && dnc++ == dnt) {
                const size_t nx = (size_t)M * n_embd;
                cudaStreamSynchronize(stream);
                std::vector<float> ref(nx), chk(nx); cudaMemcpy(ref.data(), out, nx * 4, cudaMemcpyDeviceToHost);
                cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
                std::vector<int32_t> hs(72000); cudaMemcpy(hs.data(), dedup_scratch, hs.size() * 4, cudaMemcpyDeviceToHost);
                const int max_full = max_ch, n_valid = hs[0];
                std::vector<float> td, tr, tv; const int R = 30;
                for (int r = 0; r < R; ++r) {   // 交互: 768 列 (現行) と有効なまとまり数だけ (診断)
                    max_ch = max_full;
                    cudaEventRecord(e0, stream); dn_q4_run(); cudaEventRecord(e1, stream); red_run(); cudaEventRecord(e2, stream); cudaEventSynchronize(e2);
                    float a, b2; cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&b2, e1, e2); td.push_back(a); tr.push_back(b2);
                    max_ch = n_valid;
                    cudaEventRecord(e0, stream); dn_q4_run(); cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&a, e0, e1); tv.push_back(a);
                }
                red_run(); cudaStreamSynchronize(stream);
                std::vector<float> chv(nx); cudaMemcpy(chv.data(), out, nx * 4, cudaMemcpyDeviceToHost);
                max_ch = max_full; dn_q4_run(); red_run();
                cudaMemcpy(chk.data(), out, nx * 4, cudaMemcpyDeviceToHost);
                size_t nd = 0, ndv = 0; for (size_t i = 0; i < nx; ++i) { nd += memcmp(&ref[i], &chk[i], 4) != 0; ndv += memcmp(&ref[i], &chv[i], 4) != 0; }
                std::sort(td.begin(), td.end()); std::sort(tr.begin(), tr.end()); std::sort(tv.begin(), tv.end());
                fprintf(stderr, "[MOE-DNT] valid-only (%d of %d columns): down median %.3f ms (min %.3f); out vs engine: %s (%zu differ)\n",
                        n_valid, max_full, tv[R / 2], tv[0], ndv ? "DIFF" : "bit-identical", ndv);
                fprintf(stderr, "[MOE-DNT] call %d M=%d max_ch=%d h16=%d: down median %.3f ms (min %.3f), reduce median %.3f ms, down+reduce %.3f ms; rerun vs engine out: %s (%zu differ)\n",
                        dnt, M, max_ch, (int)dn_h16_used, td[R / 2], td[0], tr[R / 2], td[R / 2] + tr[R / 2], nd ? "DIFF" : "bit-identical", nd);
                fprintf(stderr, "[MOE-DNT] dedup header: %d %d %d %d\n", hs[0], hs[1], hs[2], hs[3]);
                cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            }
        }
        return;
    }
    if (M >= 32 && dedup_scratch && M <= 128) {
        moe_group_experts_kernel<false><<<1, 256, 0, stream>>>(top_ids, top_w, dedup_scratch, M);
        if (gu_is_q2h) {
            moe_q2h128_gu_grouped_kernel<<<dim3((n_ff + 7) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const BlockQ2H128*>(W_gate),
                reinterpret_cast<const BlockQ2H128*>(W_up),
                X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        } else {
            moe_q3h128_gu_grouped_kernel<<<dim3((n_ff + 7) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_gate),
                reinterpret_cast<const TileQ3H128_16*>(W_up),
                X_h16, dedup_scratch, inter_buf, n_ff, n_embd);
        }
        launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
        float* part = moe_part_begin(mp, M, n_embd, false, stream); // 部分和 [M*8, n_embd] (atomicAdd をやめて結果を毎回同じにする)
        bool dn_h16_used = false;
        if (dn_is_q2h) {
            moe_q2h128_dn_grouped_kernel<<<dim3((n_embd + 7) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const BlockQ2H128*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        } else if (dn_is_q4h) {
            if (dn_tile) moe_q4h64_dn_grouped_tile_kernel<0><<<dim3((n_embd >> 4) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const TileQ4H64_16*>(W_down), inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
            else moe_q4h64_dn_grouped_kernel<<<dim3((n_embd + 7) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const BlockQ4H64*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        } else {
            moe_q3h128_dn_grouped_kernel<<<dim3((n_embd + 7) / 8, M * 8), 256, 0, stream>>>(
                reinterpret_cast<const TileQ3H128_16*>(W_down),
                inter_h16_buf, dedup_scratch, part, n_embd, n_ff);
        }
        if (dn_h16_used) launch_moe_dn_part_reduce_h16(part, out, M, n_embd, stream); else launch_moe_dn_part_reduce(part, out, M, n_embd, stream); // 8 スロットを決まった順序で合計
        return;
    }
    static const bool moe_fuse = !(std::getenv("PIPE2_MOE_FUSE") && atoi(std::getenv("PIPE2_MOE_FUSE")) == 0);
    if (moe_fuse && !g_moe_test_nofuse && M == 1 && !gu_is_q2h && dn_is_q4h && n_ff == 512 && n_embd == 2048) {
        // gate/up → WHT → down を 1 カーネルで (起動と後片付けの固定時間を 2 回分削る)。ブロック数は全部が同時に常駐できる数
        static int G = 0;
        if (G == 0) {
            int dev = 0, n_sm = 0, occ = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, moe_m1_fused_q3gu_q4dn_kernel, 256, 0);
            G = n_sm * occ;
            if (G > 256) G = 256;
            if (const char* e = std::getenv("PIPE2_MOE_FUSE_G")) { int g = atoi(e); if (g > 0 && g < G) G = g; }
        }
        moe_m1_fused_q3gu_q4dn_kernel<<<G, 256, 0, stream>>>(
            reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up),
            reinterpret_cast<const BlockQ4H64*>(W_down), X_h16, top_ids, top_w, inter_buf, out, n_embd, n_ff);
        return;
    }
    if (gu_is_q2h) {
        moe_q2h128_gu_batched_kernel<<<dim3((n_ff + 7) / 8, 8, M), 256, 0, stream>>>(
            reinterpret_cast<const BlockQ2H128*>(W_gate),
            reinterpret_cast<const BlockQ2H128*>(W_up),
            X_h16, top_ids, inter_buf, n_ff, n_embd);
    } else {
        launch_moe_q3h128_tile_gu(W_gate, W_up, X_h16, true, top_ids, inter_buf, M, n_ff, n_embd, stream);
    }
    launch_fwht_128_h16(inter_buf, inter_h16_buf, M * 8, n_ff, stream);
    if (dn_is_q2h) {
        moe_q2h128_dn_batched_kernel<<<dim3((n_embd + 7) / 8, M), 256, 0, stream>>>(
            reinterpret_cast<const BlockQ2H128*>(W_down),
            inter_h16_buf, top_ids, top_w, out, n_embd, n_ff);
    } else if (dn_is_q4h) {
        moe_q4h64_dn_batched_kernel<<<dim3((n_embd + 7) / 8, M), 256, 0, stream>>>(
            reinterpret_cast<const BlockQ4H64*>(W_down),
            inter_h16_buf, top_ids, top_w, out, n_embd, n_ff);
    } else {
        launch_moe_q3h128_tile_dn(W_down, inter_h16_buf, true, top_ids, top_w, out, M, n_embd, n_ff, stream);
    }
}

// --- 8. DFlash2 用: 5 層ターゲット特徴量抽出 (hc 4-stream mean -> [M, 5 * 2048]) ---
__global__ void hc_stream_mean_batched_kernel(
    const float* __restrict__ res_hc, float* __restrict__ tap_dst,
    int M, int hc, int n_embd, int tap_idx, int n_taps) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.0f;
    size_t base = (size_t)m * hc * n_embd;
    for (int c = 0; c < hc; ++c) acc += res_hc[base + (size_t)c * n_embd + i];
    tap_dst[((size_t)m * n_taps + tap_idx) * n_embd + i] = acc / (float)hc;
}

// DFlash2 の block-input tap: HC で混ぜて正規化した attention 直前の入力 (cur [M, D]) をそのまま tap 欄へ
__global__ void tap_copy_batched_kernel(const float* __restrict__ cur, float* __restrict__ tap_dst, int n_embd, int tap_idx, int n_taps) {
    int m = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    tap_dst[((size_t)m * n_taps + tap_idx) * n_embd + i] = cur[(size_t)m * n_embd + i];
}
void launch_tap_copy_batched(const float* cur, float* tap_dst, int M, int n_embd, int tap_idx, int n_taps, cudaStream_t stream) {
    tap_copy_batched_kernel<<<dim3((n_embd + 255) / 256, M), 256, 0, stream>>>(cur, tap_dst, n_embd, tap_idx, n_taps);
}
int df2_tap_shift() { // 診断用: tap を取る層をずらす (PIPE2_DF2_TAP_SHIFT)
    static const int v = std::getenv("PIPE2_DF2_TAP_SHIFT") ? atoi(std::getenv("PIPE2_DF2_TAP_SHIFT")) : 0;
    return v;
}
bool df2_tap_block_input() {
    static const bool v = !(std::getenv("PIPE2_DF2_TAP") && std::string(std::getenv("PIPE2_DF2_TAP")) == "mean");
    return v;
}

void launch_hc_stream_mean_batched(const float* res_hc, float* tap_dst, int M, int hc, int n_embd, int tap_idx, int n_taps, cudaStream_t stream) {
    hc_stream_mean_batched_kernel<<<dim3((n_embd + 255) / 256, M), 256, 0, stream>>>(res_hc, tap_dst, M, hc, n_embd, tap_idx, n_taps);
}

// --- 9. Batched Argmax (M blocks, 256 threads) ---
__global__ void argmax_batched_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int n_vocab) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* lm = logits + (size_t)m * n_vocab;
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n_vocab; i += 256) {
        float v = lm[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = si[0];
}

void launch_argmax_batched(const float* logits, int32_t* out_ids, int M, int n_vocab, cudaStream_t stream) {
    argmax_batched_kernel<<<M, 256, 0, stream>>>(logits, out_ids, M, n_vocab);
}

__global__ void argmax_batched_mapped_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ id_map,
    int32_t* __restrict__ out_ids, int M, int n_vocab) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* lm = logits + (size_t)m * n_vocab;
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n_vocab; i += 256) {
        float v = lm[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = id_map ? id_map[si[0]] : si[0];
}

void launch_argmax_batched_mapped(
    const float* logits, const int32_t* id_map, int32_t* out_ids, int M, int n_vocab, cudaStream_t stream) {
    argmax_batched_mapped_kernel<<<M, 256, 0, stream>>>(logits, id_map, out_ids, M, n_vocab);
}

// --- 9b. GPU 内 Top-K / Top-P / Temperature / Repeat-Penalty サンプラー (CUDA Graph 完全互換) ---
__global__ void sample_batched_kernel(
    float* __restrict__ logits,
    const SampleParams* __restrict__ d_params,
    const int32_t* __restrict__ d_recent_toks,
    int32_t* __restrict__ out_ids,
    int M, int n_vocab) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;

    SampleParams p = *d_params;
    float* lm = logits + (size_t)m * n_vocab;

    // 1. Repeat Penalty (直近最大 64 トークンに直接適用: 重複 ID は最初の 1 回だけ適用)
    if (p.repeat_penalty > 1.0f && p.n_recent > 0 && d_recent_toks != nullptr) {
        int nr = p.n_recent > 64 ? 64 : p.n_recent;
        if (tid < nr) {
            int32_t tok = d_recent_toks[tid];
            if (tok >= 0 && tok < n_vocab) {
                bool dup = false;
                for (int prev = 0; prev < tid; ++prev) {
                    if (d_recent_toks[prev] == tok) { dup = true; break; }
                }
                if (!dup) {
                    float v = lm[tok];
                    lm[tok] = (v > 0.0f) ? (v / p.repeat_penalty) : (v * p.repeat_penalty);
                }
            }
        }
        __syncthreads();
    }

    // 2. temp <= 0 なら高速 argmax (greedy)
    if (p.temp <= 0.0f) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int i = tid; i < n_vocab; i += 256) {
            float v = lm[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        __shared__ float sv[256];
        __shared__ int32_t si[256];
        sv[tid] = best_v; si[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) out_ids[m] = si[0];
        return;
    }

    // 3. temp > 0: 各スレッドがローカル Top-4 を収集 (256 * 4 = 1024 候補)
    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;
    int32_t bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;
    for (int i = tid; i < n_vocab; i += 256) {
        float v = lm[i];
        if (v > bv3) {
            if (v > bv0) {
                bv3 = bv2; bi3 = bi2; bv2 = bv1; bi2 = bi1; bv1 = bv0; bi1 = bi0; bv0 = v; bi0 = i;
            } else if (v > bv1) {
                bv3 = bv2; bi3 = bi2; bv2 = bv1; bi2 = bi1; bv1 = v; bi1 = i;
            } else if (v > bv2) {
                bv3 = bv2; bi3 = bi2; bv2 = v; bi2 = i;
            } else {
                bv3 = v; bi3 = i;
            }
        }
    }

    __shared__ float   pool_v[1024];
    __shared__ int32_t pool_i[1024];
    pool_v[tid]       = bv0; pool_i[tid]       = bi0;
    pool_v[tid + 256] = bv1; pool_i[tid + 256] = bi1;
    pool_v[tid + 512] = bv2; pool_i[tid + 512] = bi2;
    pool_v[tid + 768] = bv3; pool_i[tid + 768] = bi3;
    __syncthreads();

    int K = p.top_k;
    if (K <= 0 || K > 64) K = 64;

    __shared__ float   top_v[64];
    __shared__ int32_t top_i[64];
    __shared__ float   rv[256];
    __shared__ int32_t rp_idx[256];

    for (int k = 0; k < K; ++k) {
        // 4 要素から最大値
        float mv = pool_v[tid];
        int32_t mp = tid;
        float v1 = pool_v[tid + 256]; if (v1 > mv) { mv = v1; mp = tid + 256; }
        float v2 = pool_v[tid + 512]; if (v2 > mv) { mv = v2; mp = tid + 512; }
        float v3 = pool_v[tid + 768]; if (v3 > mv) { mv = v3; mp = tid + 768; }
        rv[tid] = mv; rp_idx[tid] = mp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && rv[tid + s] > rv[tid]) { rv[tid] = rv[tid + s]; rp_idx[tid] = rp_idx[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            int win = rp_idx[0];
            top_v[k] = rv[0];
            top_i[k] = pool_i[win];
            pool_v[win] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float inv_t = 1.0f / fmaxf(p.temp, 1e-5f);
        float max_l = top_v[0];
        float probs[64];
        float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) {
            float pr = expf((top_v[k] - max_l) * inv_t);
            probs[k] = pr;
            sum_p += pr;
        }
        float inv_s = 1.0f / fmaxf(sum_p, 1e-12f);
        float top_p_lim = (p.top_p > 0.0f && p.top_p < 1.0f) ? p.top_p : 1.0f;
        float cum = 0.0f;
        int cut = K;
        for (int k = 0; k < K; ++k) {
            probs[k] *= inv_s;
            cum += probs[k];
            if (cum >= top_p_lim) { cut = k + 1; break; }
        }
        // xorshift64* で一様乱数 [0, 1)
        uint64_t x = p.seed ^ ((uint64_t)(m + 1) * 0x9E3779B97F4A7C15ULL);
        if (x == 0) x = 0x9E3779B97F4A7C15ULL;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t r64 = x * 0x2545F4914F6CDD1DULL;
        float u = (float)((r64 >> 40) & 0xFFFFFFu) / 16777216.0f * cum;
        float acc = 0.0f;
        int32_t chosen = top_i[0];
        for (int k = 0; k < cut; ++k) {
            acc += probs[k];
            if (u <= acc || k == cut - 1) { chosen = top_i[k]; break; }
        }
        out_ids[m] = chosen;
    }
}

void launch_sample_batched(
    float* logits, const SampleParams* d_params, const int32_t* d_recent_toks,
    int32_t* out_ids, int M, int n_vocab, cudaStream_t stream) {
    sample_batched_kernel<<<M, 256, 0, stream>>>(logits, d_params, d_recent_toks, out_ids, M, n_vocab);
}

__global__ void gather_q4h64_rows_kernel(
    const uint16_t* __restrict__ src_u16, const int32_t* __restrict__ row_ids,
    uint16_t* __restrict__ dst_u16, int n_rows, int row_u16_len) {
    int r = blockIdx.x;
    if (r >= n_rows) return;
    int src_r = row_ids[r];
    const uint16_t* sp = src_u16 + (size_t)src_r * row_u16_len;
    uint16_t* dp = dst_u16 + (size_t)r * row_u16_len;
    for (int i = threadIdx.x; i < row_u16_len; i += blockDim.x) dp[i] = sp[i];
}

void launch_gather_q4h64_rows(
    const void* src_w, const int32_t* row_ids, void* dst_w, int n_rows, int K, cudaStream_t stream) {
    int n_blks = K >> 6;
    int row_u16_len = n_blks * (int)(sizeof(BlockQ4H64) / 2); // 32 * 17 = 544 uint16s/row
    gather_q4h64_rows_kernel<<<n_rows, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src_w), row_ids, reinterpret_cast<uint16_t*>(dst_w), n_rows, row_u16_len);
}

// --- 9. 8並列独立スロット専用カーネル (GDN & FullAttn) ---
__global__ void gdn_conv_silu_parallel_kernel(
    const float* __restrict__ qkvz, // [S, 12288]
    const float* __restrict__ conv_w,
    float* __restrict__ conv_states_base, size_t conv_slot_stride,
    float* __restrict__ qkv_out,    // [S, 8192]
    int S) {
    int s  = blockIdx.y;
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S || ch >= 8192) return;
    float* st = conv_states_base + (size_t)s * conv_slot_stride + ch * 3;
    const float* w = conv_w + ch * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x_cur = qkvz[(size_t)s * 12288 + ch];
    float y = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * x_cur;
    st[0] = s1; st[1] = s2; st[2] = x_cur;
    qkv_out[(size_t)s * 8192 + ch] = y / (1.0f + expf(-y));
}

__global__ void gdn_deltanet_parallel_kernel(
    const float* __restrict__ qkv_conv, // [S, 8192]
    const float* __restrict__ qkvz,     // [S, 12288]
    const float* __restrict__ ba,       // [S, 64]
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_states_base, size_t ssm_slot_stride,
    float* __restrict__ out_normed,     // [S, 4096]
    int S, float eps) {
    constexpr int D = 128;
    int s   = blockIdx.y;
    int vh  = blockIdx.x;
    int kh  = vh & 15;
    int tid = threadIdx.x; // 0..511
    int j   = tid & 127;
    int q   = tid >> 7;
    int i_start = q * 32;

    __shared__ float sq_vec[D], sk_vec[D], sv_vec[D], s_out[D], s_part[4][D];
    __shared__ float s_g, s_beta;

    float* S_head = ssm_states_base + (size_t)s * ssm_slot_stride + (size_t)vh * (D * D);
    const float* qc    = qkv_conv + (size_t)s * 8192;
    const float* z_ptr = qkvz     + (size_t)s * 12288 + 8192;
    const float* ba_s  = ba       + (size_t)s * 64;

    if (tid < D) {
        sq_vec[tid] = qc[kh * D + tid];
        sk_vec[tid] = qc[2048 + kh * D + tid];
        sv_vec[tid] = qc[4096 + vh * D + tid];
    }
    if (tid == 0) {
        s_beta = 1.0f / (1.0f + expf(-ba_s[vh]));
        float ab = ba_s[32 + vh] + ssm_dt[vh];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        s_g = expf(sp * ssm_a[vh]);
    }
    __syncthreads();

    {
        float q2 = (tid < D) ? (sq_vec[tid] * sq_vec[tid]) : 0.0f;
        float k2 = (tid < D) ? (sk_vec[tid] * sk_vec[tid]) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_down_sync(0xffffffff, q2, off);
            k2 += __shfl_down_sync(0xffffffff, k2, off);
        }
        __shared__ float wq[4], wk[4], inv_q, inv_k;
        if (tid < D && (tid & 31) == 0) { wq[tid >> 5] = q2; wk[tid >> 5] = k2; }
        __syncthreads();
        if (tid == 0) {
            inv_q = rsqrtf(wq[0]+wq[1]+wq[2]+wq[3] + eps) * rsqrtf((float)D);
            inv_k = rsqrtf(wk[0]+wk[1]+wk[2]+wk[3] + eps);
        }
        __syncthreads();
        if (tid < D) { sq_vec[tid] *= inv_q; sk_vec[tid] *= inv_k; }
    }
    __syncthreads();

    float s_reg[32];
    float g = s_g, beta = s_beta;
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float sv = S_head[(i_start + r) * D + j] * g;
        s_reg[r] = sv;
        kv_part += sv * sk_vec[i_start + r];
    }
    s_part[q][j] = kv_part;
    __syncthreads();
    if (q == 0) s_part[0][j] = beta * (sv_vec[j] - (s_part[0][j]+s_part[1][j]+s_part[2][j]+s_part[3][j]));
    __syncthreads();
    float delta_j = s_part[0][j];

    float out_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float sv = s_reg[r] + sk_vec[i_start + r] * delta_j;
        S_head[(i_start + r) * D + j] = sv;
        out_part += sv * sq_vec[i_start + r];
    }
    s_part[q][j] = out_part;
    __syncthreads();
    if (q == 0) s_out[j] = s_part[0][j]+s_part[1][j]+s_part[2][j]+s_part[3][j];
    __syncthreads();

    {
        float v = (tid < D) ? s_out[tid] : 0.0f;
        float v2 = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
        __shared__ float wo[4], inv_o;
        if (tid < D && (tid & 31) == 0) wo[tid >> 5] = v2;
        __syncthreads();
        if (tid == 0) inv_o = rsqrtf((wo[0]+wo[1]+wo[2]+wo[3]) / (float)D + eps);
        __syncthreads();
        if (tid < D) {
            float gate = 1.0f / (1.0f + expf(-z_ptr[vh * D + tid]));
            out_normed[(size_t)s * 4096 + vh * D + tid] = v * inv_o * ssm_norm[tid] * gate;
        }
    }
}

void launch_gdn_parallel_step(
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_states_base, size_t conv_slot_stride,
    float* ssm_states_base,  size_t ssm_slot_stride,
    float* qkv_conv_scratch, float* out_normed,
    int S, float eps, cudaStream_t stream) {
    gdn_conv_silu_parallel_kernel<<<dim3(8192 / 256, S), 256, 0, stream>>>(
        qkvz, conv_w, conv_states_base, conv_slot_stride, qkv_conv_scratch, S);
    gdn_deltanet_parallel_kernel<<<dim3(32, S), 512, 0, stream>>>(
        qkv_conv_scratch, qkvz, ba, ssm_dt, ssm_a, ssm_norm,
        ssm_states_base, ssm_slot_stride, out_normed, S, eps);
}

__global__ void qk_norm_rope_parallel_kernel(
    float* __restrict__ q_full, float* __restrict__ k, float* __restrict__ gate_out,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    int S, const int32_t* __restrict__ d_slot_pos, float rope_base, float eps) {
    int s = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x;
    bool is_q = (h < 16);
    int kh = h - 16;
    int pos = d_slot_pos[s];

    float val = 0.0f;
    if (is_q) {
        size_t q_off = (size_t)s * 8192 + h * 512;
        val = q_full[q_off + tid];
        gate_out[(size_t)s * 4096 + h * 256 + tid] = q_full[q_off + 256 + tid];
    } else {
        val = k[(size_t)s * 512 + kh * 256 + tid];
    }
    float sq = val * val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float wsum[8], inv_rms, svec[256];
    if ((tid & 31) == 0) wsum[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += wsum[i];
        inv_rms = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    svec[tid] = val * inv_rms * (is_q ? q_norm_w[tid] : k_norm_w[tid]);
    __syncthreads();

    float out_v = svec[tid];
    if (tid < 64) {
        int pair_i = (tid < 32) ? tid : (tid - 32);
        float theta = (float)pos / powf(rope_base, (float)(2 * pair_i) / 64.0f);
        float c = cosf(theta), sn = sinf(theta);
        float x0 = svec[pair_i], x1 = svec[pair_i + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
    }
    if (is_q) q_full[(size_t)s * 8192 + h * 512 + tid] = out_v;
    else      k[(size_t)s * 512 + kh * 256 + tid] = out_v;
}

__global__ void kv_write_parallel_kernel(
    const float* __restrict__ k_cur, const float* __restrict__ v_cur,
    BlockQ4H64* __restrict__ k_caches_base, BlockQ4H64* __restrict__ v_caches_base,
    size_t kv_slot_stride, const int32_t* __restrict__ d_slot_pos) {
    int s = blockIdx.y;
    int kh = blockIdx.x;
    int tid = threadIdx.x;
    int pos = d_slot_pos[s];
    size_t dst4 = (size_t)s * kv_slot_stride + ((size_t)pos * 2 + kh) * 4;
    size_t src  = ((size_t)s * 2 + kh) * 256 + tid;
    __shared__ float s_wht[256];
    write_rotg4_head(k_cur[src], s_wht, k_caches_base + dst4, tid);
    write_rotg4_head(v_cur[src], s_wht, v_caches_base + dst4, tid);
}

__global__ void gqa_parallel_kernel(
    const float* __restrict__ q_full,
    const BlockQ4H64* __restrict__ k_caches_base, const BlockQ4H64* __restrict__ v_caches_base,
    size_t kv_slot_stride, float* __restrict__ attn_out,
    const int32_t* __restrict__ d_slot_pos, float kq_scale) {
    constexpr int D = 256;
    int s  = blockIdx.y;
    int qh = blockIdx.x;
    int kh = qh >> 3;
    int tid = threadIdx.x;
    int seq_len = d_slot_pos[s] + 1;

    const BlockQ4H64* kc = k_caches_base + (size_t)s * kv_slot_stride;
    const BlockQ4H64* vc = v_caches_base + (size_t)s * kv_slot_stride;
    __shared__ float s_wht[256];
    float q_val = wht256_block_norm(q_full[(size_t)s * 8192 + qh * 512 + tid] * kq_scale, s_wht, tid);
    float acc_o = 0.0f, m_max = -1e30f, l_sum = 0.0f;
    __shared__ float wsum[8], s_score;

    for (int t = 0; t < seq_len; ++t) {
        size_t head4 = ((size_t)t * 2 + kh) * 4;
        float prod = q_val * read_rotg4_elem(kc + head4, tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if ((tid & 31) == 0) wsum[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f; for (int i = 0; i < 8; ++i) dot += wsum[i];
            s_score = dot;
        }
        __syncthreads();
        float sc = s_score;
        float nm = fmaxf(m_max, sc);
        float al = expf(m_max - nm);
        float p  = expf(sc - nm);
        acc_o = acc_o * al + p * read_rotg4_elem(vc + head4, tid);
        l_sum = l_sum * al + p;
        m_max = nm;
    }
    attn_out[(size_t)s * 4096 + qh * D + tid] = wht256_block_norm(acc_o / fmaxf(l_sum, 1e-8f), s_wht, tid);
}

void launch_full_attn_parallel_step(
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_caches_base, BlockQ4H64* v_caches_base, size_t kv_slot_stride,
    float* attn_out, int S, const int32_t* d_slot_pos, float rope_base, float eps, cudaStream_t stream) {
    qk_norm_rope_parallel_kernel<<<dim3(18, S), 256, 0, stream>>>(q_full, k_cur, gate_out, q_norm_w, k_norm_w, S, d_slot_pos, rope_base, eps);
    kv_write_parallel_kernel<<<dim3(2, S), 256, 0, stream>>>(k_cur, v_cur, k_caches_base, v_caches_base, kv_slot_stride, d_slot_pos);
    gqa_parallel_kernel<<<dim3(16, S), 256, 0, stream>>>(q_full, k_caches_base, v_caches_base, kv_slot_stride, attn_out, d_slot_pos, 1.0f / 16.0f);
}

__global__ void broadcast_emb_to_hc_kernel(const float4* __restrict__ emb, float4* __restrict__ res_hc, int M, int hc, int stride4) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= stride4) return;
    float4 v = emb[(size_t)m * stride4 + i];
    size_t base = (size_t)m * hc * stride4 + i;
    #pragma unroll
    for (int c = 0; c < 4; ++c) res_hc[base + (size_t)c * stride4] = v;
}

void launch_broadcast_emb_to_hc(const float* emb, float* res_hc, int M, int hc, int n_embd, cudaStream_t stream) {
    int stride4 = n_embd >> 2;
    broadcast_emb_to_hc_kernel<<<dim3((stride4 + 255) / 256, M), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(emb), reinterpret_cast<float4*>(res_hc), M, hc, stride4);
}

// --- 10. Prefill 専用: Q4H_G64 -> FP16 展開 + cuBLAS Tensor Core GEMM ---
__global__ void dequant_q4h64_to_fp16_kernel(const BlockQ4H64* __restrict__ W, uint4* __restrict__ W_fp16_8, size_t n_vec8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    size_t blk_idx = idx >> 3;
    int sub = (int)(idx & 7);
    const BlockQ4H64* blk = W + blk_idx;
    __half2 d2 = __half2half2(__ushort_as_half(__ldg(&blk->d_fp16)));
    const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
    uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);

    __half2 h01 = __hmul2(d2, q4_byte_to_h2<false>((q4      ) & 0xFFu));
    __half2 h23 = __hmul2(d2, q4_byte_to_h2<false>((q4 >>  8) & 0xFFu));
    __half2 h45 = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 16) & 0xFFu));
    __half2 h67 = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 24)        ));
    uint4 out;
    out.x = *reinterpret_cast<uint32_t*>(&h01);
    out.y = *reinterpret_cast<uint32_t*>(&h23);
    out.z = *reinterpret_cast<uint32_t*>(&h45);
    out.w = *reinterpret_cast<uint32_t*>(&h67);
    W_fp16_8[idx] = out;
}

void launch_dequant_q4h64_to_fp16(const void* W_q4, __half* W_fp16, int N, int K, cudaStream_t stream) {
    size_t n_vec8 = ((size_t)N * K) >> 3;
    int blocks = (int)((n_vec8 + 255) >> 8);
    dequant_q4h64_to_fp16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const BlockQ4H64*>(W_q4), reinterpret_cast<uint4*>(W_fp16), n_vec8);
}

// --- 10b. オンザフライ Q4H_G64 WMMA GEMM (FP16 VRAM 100MB 展開往復を完全消去! 帯域 8.5分の1!) ---
template<bool OUT_FP16>
__global__ void gemm_q4h64_wmma_kernel(
    const BlockQ4H64* __restrict__ W,
    const __half* __restrict__ X_h16,
    float* __restrict__ Y_f32,
    __half* __restrict__ Y_h16,
    int M, int N, int K, float scale) {
    // 1 block = 64(M) x 64(N), BK = 64, 256 threads = 8 warps (2x4 layout, 2 acc/warp = zero spill!)
    int m_base = blockIdx.y * 64;
    int n_base = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp_id = tid >> 5; // 0..7
    int lane    = tid & 31;
    int wm = warp_id >> 2;  // 0..1
    int wn = warp_id & 3;   // 0..3

    union SharedMem {
        struct {
            __half s_X[64][72];
            __half s_W[64][72];
        } h;
        float out[8][256];
    };
    __shared__ SharedMem smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int K8 = K >> 3;
    int n_blk_per_row = K >> 6;
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);

    for (int k_base = 0; k_base < K; k_base += 64) {
        int k8_base = k_base >> 3;
        int kb = k_base >> 6;

        // 1. X[64, 64] -> s_X (uint4 128-bit coalesced load)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int lm  = idx >> 3;
            int lk8 = idx & 7;
            int gm  = m_base + lm;
            uint4 xv = (gm < M) ? __ldg(X8 + (size_t)gm * K8 + k8_base + lk8) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smem.h.s_X[lm][lk8 << 3]) = xv;
        }

        // 2. W_q4h64[64, 64] -> on-the-fly FP16 magic dequant -> s_W
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int ln  = idx >> 3;
            int sub = idx & 7;
            int gn  = n_base + ln;
            uint4 wv = make_uint4(0, 0, 0, 0);
            if (gn < N) {
                const BlockQ4H64* blk = W + (size_t)gn * n_blk_per_row + kb;
                __half2 d2 = __half2half2(__ushort_as_half(__ldg(&blk->d_fp16)));
                const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
                uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
                __half2 h01 = __hmul2(d2, q4_byte_to_h2<false>((q4      ) & 0xFFu));
                __half2 h23 = __hmul2(d2, q4_byte_to_h2<false>((q4 >>  8) & 0xFFu));
                __half2 h45 = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 16) & 0xFFu));
                __half2 h67 = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 24)        ));
                wv.x = *reinterpret_cast<uint32_t*>(&h01);
                wv.y = *reinterpret_cast<uint32_t*>(&h23);
                wv.z = *reinterpret_cast<uint32_t*>(&h45);
                wv.w = *reinterpret_cast<uint32_t*>(&h67);
            }
            *reinterpret_cast<uint4*>(&smem.h.s_W[ln][sub << 3]) = wv;
        }
        __syncthreads();

        // 3. WMMA 16x16x16 x 4 steps (BK = 64)
        #pragma unroll
        for (int k16 = 0; k16 < 64; k16 += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(b_frag, &smem.h.s_W[wn * 16][k16], 72);
            wmma::load_matrix_sync(a0, &smem.h.s_X[wm * 32 + 0][k16], 72);
            wmma::mma_sync(c_frag[0], a0, b_frag, c_frag[0]);
            wmma::load_matrix_sync(a1, &smem.h.s_X[wm * 32 + 16][k16], 72);
            wmma::mma_sync(c_frag[1], a1, b_frag, c_frag[1]);
        }
        __syncthreads();
    }

    // Epilogue: smem.out[warp_id] 経由で安全に書き出し
    #pragma unroll
    for (int sm = 0; sm < 2; ++sm) {
        wmma::store_matrix_sync(smem.out[warp_id], c_frag[sm], 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int e = lane; e < 256; e += 32) {
            int rm = e >> 4;
            int rn = e & 15;
            int gm = m_base + wm * 32 + sm * 16 + rm;
            int gn = n_base + wn * 16 + rn;
            if (gm < M && gn < N) {
                float val = smem.out[warp_id][e] * scale;
                if constexpr (OUT_FP16) {
                    Y_h16[(size_t)gm * N + gn] = __float2half(val);
                } else {
                    Y_f32[(size_t)gm * N + gn] = val;
                }
            }
        }
        __syncwarp();
    }
}

void launch_gemm_q4h64_tc(
    void* cublas_handle, const void* W_q4, __half* W_fp16_scratch,
    const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    if (M < 32 || !cublas_handle || !W_fp16_scratch || (size_t)N * K > (size_t)12288 * 2048) {
        launch_gemm_q4h64_batched_h16(W_q4, X_h16, Y, M, N, K, scale, stream);
        return;
    }
    launch_dequant_q4h64_to_fp16(W_q4, W_fp16_scratch, N, K, stream);
    float alpha = scale;
    float beta  = 0.0f;
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W_fp16_scratch, CUDA_R_16F, K,
        X_h16,          CUDA_R_16F, K,
        &beta,
        Y,              CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// ============================================================================
// HC up 投影 + Pre-Mix + WHT-128 の融合版 (PIPE2_HC_FUSEUP=1、2026-12-12)
// 元は cuBLAS が gate_hc [M, 8192] FP16 (2048 トークンで 33.5MB) を書き、Pre-Mix が読み直していた。
// ここでは 64 トークン x 128 列 (d) のブロックが c=0..3 の gate を順に計算し、その場で
// mix += xn * sigmoid(gate) に足す。gate は元と同じく FP16 に丸めてから使う。重みは元と同じ FP16 展開 (scratch) を読む。
// ============================================================================
__global__ void __launch_bounds__(256, 2) hc_up_pre_mix_fused_kernel(
    const __half* __restrict__ W, const __half* __restrict__ lo_h, const __half* __restrict__ xn,
    float* __restrict__ mixed, __half* __restrict__ mixed_h16, int M, int n_embd) {
    constexpr int K = 256, LDK = 72, LDD = 136, LDM = 132;
    extern __shared__ __align__(16) unsigned char hfu_smem[];
    __half* s_X = reinterpret_cast<__half*>(hfu_smem);            // [64][72]   9,216 B
    __half* s_W = s_X + 64 * LDK;                                    // [128][72] 18,432 B
    __half* s_N = s_W + 128 * LDK;                                   // [64][136] 17,408 B
    float*  s_M = reinterpret_cast<float*>(hfu_smem);                // [64][132] 33,792 B (最後に上を再利用)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int d0 = blockIdx.x * 128, m0 = blockIdx.y * 64;
    const int rw = (warp & 3) * 32, tw = (warp >> 2) * 32;   // warp の担当: d 32 行 x トークン 32
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;  // B (トークン) の ldmatrix
    const int ar = lane & 15, ac = (lane >> 4) * 8;                           // A (重み行) の ldmatrix
    float mix[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) mix[i][j][0] = mix[i][j][1] = mix[i][j][2] = mix[i][j][3] = 0.f;
    for (int c = 0; c < 4; ++c) {
        float acc[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
        for (int kc = 0; kc < K / 64; ++kc) {
            __syncthreads();
            for (int i = tid; i < 64 * 8; i += 256) {   // X: 64 トークン x 64 列
                int r = i >> 3, cc = i & 7, m = m0 + r;
                uint4 v = (m < M) ? *reinterpret_cast<const uint4*>(lo_h + (size_t)m * K + kc * 64 + cc * 8) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s_X + r * LDK + cc * 8) = v;
            }
            for (int i = tid; i < 128 * 8; i += 256) {  // W: 128 行 x 64 列
                int r = i >> 3, cc = i & 7;
                *reinterpret_cast<uint4*>(s_W + r * LDK + cc * 8) =
                    *reinterpret_cast<const uint4*>(W + (size_t)(c * n_embd + d0 + r) * K + kc * 64 + cc * 8);
            }
            __syncthreads();
            uint32_t hacc[2][4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) hacc[i][j][0] = hacc[i][j][1] = 0u;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) moe_ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], s_W + (rw + mt * 16 + ar) * LDK + ks * 16 + ac);
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b0, b1, b2, b3;
                    moe_ldsm4(b0, b1, b2, b3, s_X + (tw + np * 16 + xt) * LDK + ks * 16 + xc);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        moe_mma16(hacc[mt][np * 2],     a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                        moe_mma16(hacc[mt][np * 2 + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b2, b3);
                    }
                }
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mt][nt][0]));
                    float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mt][nt][1]));
                    acc[mt][nt][0] += x.x; acc[mt][nt][1] += x.y; acc[mt][nt][2] += y.x; acc[mt][nt][3] += y.y;
                }
        }
        // xn[m, c, d0..d0+127] を共有メモリへ
        __syncthreads();
        for (int i = tid; i < 64 * 16; i += 256) {
            int r = i >> 4, cc = i & 15, m = m0 + r;
            uint4 v = (m < M) ? *reinterpret_cast<const uint4*>(xn + ((size_t)m * 4 + c) * n_embd + d0 + cc * 8) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(s_N + r * LDD + cc * 8) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int d = rw + mt * 16 + g + ((e >> 1) << 3), tok = tw + nt * 8 + 2 * t + (e & 1);
                    const float gv = __half2float(__float2half(acc[mt][nt][e]));
                    const float xv = __half2float(s_N[tok * LDD + d]);
                    mix[mt][nt][e] += xv / (1.0f + expf(-gv));
                }
    }
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = rw + mt * 16 + g + ((e >> 1) << 3), tok = tw + nt * 8 + 2 * t + (e & 1);
                s_M[tok * LDM + d] = mix[mt][nt][e] * 0.25f;
            }
    __syncthreads();
    for (int r = warp; r < 64; r += 8) {
        const int m = m0 + r;
        if (m >= M) break;
        float4 v = *reinterpret_cast<const float4*>(s_M + r * LDM + lane * 4);
        const size_t o4 = (size_t)m * (n_embd >> 2) + (d0 >> 2) + lane;
        reinterpret_cast<float4*>(mixed)[o4] = v;
        wht128_warp_b(v.x, v.y, v.z, v.w, lane);
        reinterpret_cast<uint2*>(mixed_h16)[o4] = pack_f4_to_h4(v.x, v.y, v.z, v.w);
    }
}

bool hc_fuseup_on() {
    static const bool on = std::getenv("PIPE2_HC_FUSEUP") && atoi(std::getenv("PIPE2_HC_FUSEUP")) != 0;
    return on;
}

void launch_hc_up_pre_mix_fused(const void* W_up_q4, __half* W_fp16_scratch, const __half* lo_h, const __half* xn_h16,
                                float* mixed, __half* mixed_h16, int M, int n_embd, cudaStream_t stream) {
    launch_dequant_q4h64_to_fp16(W_up_q4, W_fp16_scratch, 4 * n_embd, 256, stream);
    const int sm = (64 * 72 + 128 * 72 + 64 * 136) * 2;
    static bool at = false;
    if (!at) { cudaFuncSetAttribute(hc_up_pre_mix_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); at = true; }
    hc_up_pre_mix_fused_kernel<<<dim3(n_embd / 128, (M + 63) / 64), 256, sm, stream>>>(W_fp16_scratch, lo_h, xn_h16, mixed, mixed_h16, M, n_embd);
}

void launch_gemm_q4h64_tc_h16(
    void* cublas_handle, const void* W_q4, __half* W_fp16_scratch,
    const __half* X_h16, __half* Y_h16, int M, int N, int K, float scale, cudaStream_t stream) {
    static const bool use_f32_acc = (std::getenv("PIPE2_CUBLAS_32F") != nullptr);
    launch_dequant_q4h64_to_fp16(W_q4, W_fp16_scratch, N, K, stream);
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    if (use_f32_acc) {
        float alpha = scale;
        float beta  = 0.0f;
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W_fp16_scratch, CUDA_R_16F, K,
            X_h16,          CUDA_R_16F, K,
            &beta,
            Y_h16,          CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        __half alpha_h = __float2half(scale);
        __half beta_h  = __float2half(0.0f);
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha_h,
            W_fp16_scratch, CUDA_R_16F, K,
            X_h16,          CUDA_R_16F, K,
            &beta_h,
            Y_h16,          CUDA_R_16F, N,
            CUBLAS_COMPUTE_16F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// PIPE2_HC_NOWHT=1 (既定オフ): HC down_inject の入力を WHT(xn) ではなく xn にし、WHT は重み側へ移す。
// y = W·(H x) = (W H) x。H (WHT-128) は対称・正規直交なので、W の各行の 128 区間に H をかければよい。
// 展開した FP16 重みに FP32 で H をかけて FP16 へ丸め直す。xn_h (FP16 33.5MB) の書き出しと読み込みが無くなる。
bool hc_nowht_on() { static const bool v = std::getenv("PIPE2_HC_NOWHT") && atoi(std::getenv("PIPE2_HC_NOWHT")) != 0; return v; }

__global__ void wht128_rows_fp16_inplace_kernel(__half* __restrict__ W, size_t n_chunks) {
    size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_chunks) return;
    int lane = threadIdx.x & 31;
    uint2* p = reinterpret_cast<uint2*>(W + w * 128) + lane;
    uint2 u = *p;
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    float v0 = a.x, v1 = a.y, v2 = b.x, v3 = b.y;
    wht128_warp_b(v0, v1, v2, v3, lane);
    *p = pack_f4_to_h4(v0, v1, v2, v3);
}

void launch_gemm_q4h64_tc_h16_kwht(
    void* cublas_handle, const void* W_q4, __half* W_fp16_scratch,
    const __half* X_h16, __half* Y_h16, int M, int N, int K, float scale, cudaStream_t stream) {
    launch_dequant_q4h64_to_fp16(W_q4, W_fp16_scratch, N, K, stream);
    const size_t n_chunks = ((size_t)N * K) >> 7;
    wht128_rows_fp16_inplace_kernel<<<(unsigned)((n_chunks + 7) >> 3), 256, 0, stream>>>(W_fp16_scratch, n_chunks);
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    __half alpha_h = __float2half(scale);
    __half beta_h  = __float2half(0.0f);
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha_h,
        W_fp16_scratch, CUDA_R_16F, K, X_h16, CUDA_R_16F, K, &beta_h, Y_h16, CUDA_R_16F, N,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// --- 11. Prefill 専用: cuBLAS Tensor Core Flash-Prefill GQA (28K Attention 20x 高速化!) ---
__global__ void gqa_tc_gather_q_init_kernel(
    const float* __restrict__ q_full, __half* __restrict__ Q_fp16,
    float* __restrict__ O_f32, float* __restrict__ m_buf, float* __restrict__ l_buf,
    int M, int kh, float kq_scale) {
    int r = blockIdx.x; // 0 .. M*8 - 1
    int d = threadIdx.x; // 0..255
    int m = r >> 3;
    int qh = kh * 8 + (r & 7);
    __shared__ float s_wht[256];
    float q_rot = wht256_block_norm(q_full[(size_t)m * 8192 + qh * 512 + d] * kq_scale, s_wht, d);
    Q_fp16[(size_t)r * 256 + d] = __float2half(q_rot);
    O_f32[(size_t)r * 256 + d] = 0.0f;
    if (d == 0) {
        m_buf[r] = -1e30f;
        l_buf[r] = 0.0f;
    }
}

__global__ void gqa_tc_gather_kv_kernel(
    const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    uint4* __restrict__ K_fp16_8, uint4* __restrict__ V_fp16_8,
    int t0, int cur_bk, int kh) {
    // 1 warp (32 threads) = 1 token (256 elems = 32 x uint4), 1 block (256 threads) = 8 tokens!
    int t = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (t >= cur_bk) return;
    int lane = threadIdx.x & 31;
    int grp  = lane >> 3; // 0..3
    int sub  = lane & 7;  // 0..7 (x4 bytes = 8 nibbles = 8 halfs)
    size_t blk_off = ((size_t)(t0 + t) * 2 + kh) * 4 + grp;
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);

    auto deq8 = [&](const BlockQ4H64* blk) -> uint4 {
        __half2 d2 = __half2half2(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
        uint32_t u01 = 0x64006400u | (q4 & 0x0Fu)         | (((q4 >>  4) & 0x0Fu) << 16);
        uint32_t u23 = 0x64006400u | ((q4 >>  8) & 0x0Fu) | (((q4 >> 12) & 0x0Fu) << 16);
        uint32_t u45 = 0x64006400u | ((q4 >> 16) & 0x0Fu) | (((q4 >> 20) & 0x0Fu) << 16);
        uint32_t u67 = 0x64006400u | ((q4 >> 24) & 0x0Fu) | (((q4 >> 28) & 0x0Fu) << 16);
        __half2 h01 = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&u01), c1032));
        __half2 h23 = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&u23), c1032));
        __half2 h45 = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&u45), c1032));
        __half2 h67 = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&u67), c1032));
        uint4 out;
        out.x = *reinterpret_cast<uint32_t*>(&h01);
        out.y = *reinterpret_cast<uint32_t*>(&h23);
        out.z = *reinterpret_cast<uint32_t*>(&h45);
        out.w = *reinterpret_cast<uint32_t*>(&h67);
        return out;
    };

    size_t dst8 = (size_t)t * 32 + lane;
    K_fp16_8[dst8] = deq8(k_cache + blk_off);
    V_fp16_8[dst8] = deq8(v_cache + blk_off);
}

__global__ void gqa_tc_online_softmax_kernel(
    const float* __restrict__ S_f32, __half* __restrict__ P_fp16,
    float* __restrict__ O_f32, float* __restrict__ m_buf, float* __restrict__ l_buf,
    int cur_bk, int t0, int start_pos) {
    int r = blockIdx.x; // 0 .. M*8 - 1
    int tid = threadIdx.x; // 0..255
    int m = r >> 3;
    int max_t = start_pos + m;
    const float* sr = S_f32 + (size_t)r * cur_bk;
    __half* pr = P_fp16 + (size_t)r * cur_bk;

    if (t0 > max_t) {
        for (int t = tid; t < cur_bk; t += 256) pr[t] = __float2half(0.0f);
        return;
    }

    float loc_max = -1e30f;
    for (int t = tid; t < cur_bk; t += 256) {
        if (t0 + t <= max_t) loc_max = fmaxf(loc_max, sr[t]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_max = fmaxf(loc_max, __shfl_down_sync(0xffffffff, loc_max, off));
    __shared__ float ws[8], s_mnew, s_alpha;
    if ((tid & 31) == 0) ws[tid >> 5] = loc_max;
    __syncthreads();
    if (tid == 0) {
        float bmax = ws[0];
        for (int w = 1; w < 8; ++w) bmax = fmaxf(bmax, ws[w]);
        float mold = m_buf[r];
        float mnew = fmaxf(mold, bmax);
        s_mnew = mnew;
        s_alpha = expf(mold - mnew);
        m_buf[r] = mnew;
    }
    __syncthreads();
    float mnew = s_mnew, alpha = s_alpha;

    float loc_sum = 0.0f;
    for (int t = tid; t < cur_bk; t += 256) {
        float p = (t0 + t <= max_t) ? expf(sr[t] - mnew) : 0.0f;
        pr[t] = __float2half(p);
        loc_sum += p;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_sum += __shfl_down_sync(0xffffffff, loc_sum, off);
    if ((tid & 31) == 0) ws[tid >> 5] = loc_sum;
    __syncthreads();
    if (tid == 0) {
        float bsum = 0.0f;
        for (int w = 0; w < 8; ++w) bsum += ws[w];
        l_buf[r] = l_buf[r] * alpha + bsum;
    }
    O_f32[(size_t)r * 256 + tid] *= alpha;
}

__global__ void gqa_tc_scatter_o_kernel(
    const float* __restrict__ O_f32, const float* __restrict__ l_buf,
    float* __restrict__ attn_out, int kh) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    int m = r >> 3;
    int qh = kh * 8 + (r & 7);
    __shared__ float s_wht[256];
    float out_v = wht256_block_norm(O_f32[(size_t)r * 256 + d] / fmaxf(l_buf[r], 1e-8f), s_wht, d);
    attn_out[(size_t)m * 4096 + qh * 256 + d] = out_v;
}

// ---- flash attention 型の prefill attention (S を GPU メモリに書かない) ----
// 1 block = 128 行 (16 トークン x 同じ KV ヘッドを使う 8 個の Q ヘッド)、8 warp x 16 行。KV は 16 トークンずつ Q4 から smem へ展開。
#define FA_QS 264
#define FA_VS 24
__device__ __forceinline__ uint4 fa_deq8(const BlockQ4H64* blk, int sub) {
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);
    __half2 d2 = __half2half2(__ushort_as_half(__ldg(&blk->d_fp16)));
    const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
    uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
    uint32_t u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t x = 0x64006400u | ((q4 >> (8 * j)) & 0x0Fu) | (((q4 >> (8 * j + 4)) & 0x0Fu) << 16);
        __half2 h = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&x), c1032));
        u[j] = *reinterpret_cast<uint32_t*>(&h);
    }
    return make_uint4(u[0], u[1], u[2], u[3]);
}
__device__ __forceinline__ uint4 fa_deq8_raw(uint16_t dbits, uint32_t q4) {
    const uint32_t c1032_u = 0x64086408u;
    const __half2 c1032 = *reinterpret_cast<const __half2*>(&c1032_u);
    __half2 d2 = __half2half2(__ushort_as_half(dbits));
    uint32_t u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t x = 0x64006400u | ((q4 >> (8 * j)) & 0x0Fu) | (((q4 >> (8 * j + 4)) & 0x0Fu) << 16);
        __half2 h = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&x), c1032));
        u[j] = *reinterpret_cast<uint32_t*>(&h);
    }
    return make_uint4(u[0], u[1], u[2], u[3]);
}
__device__ __forceinline__ void fa_load_raw(const BlockQ4H64* blk, int sub, uint16_t& d, uint32_t& q) {
    d = __ldg(&blk->d_fp16);
    const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
    q = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
}
__device__ __forceinline__ void fa_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// FP16 累積の mma (このカードでは FP32 累積の 2 倍速)。短い区間だけ使い、結果は FP32 に足す
__device__ __forceinline__ void fa_mma16(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void fa_ldsm4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ float2 fa_h2f(uint32_t x) { return __half22float2(*reinterpret_cast<const __half2*>(&x)); }
__device__ __forceinline__ uint32_t fa_pack(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t*>(&h);
}
// 診断用 (PIPE2_FA_FRAC=25..100): 各行が読む KV を因果範囲の末尾 frac% だけにする。時間の見積もり専用で出力は正しくない
__device__ int g_fa_frac = 100;
template <bool FullTile, int DG = 0>
__global__ void __launch_bounds__(256, 1) gqa_flash_kernel(
    const __half* __restrict__ Q, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ O, float* __restrict__ l_out, int cur_m, int sub_start) {
    // smem (XOR で 16B 単位を入れ替えて bank 衝突を避ける、隙間なし):
    //   Qs [128][256], Ks [32][256]: 行 r の 16B 塊 c は c ^ (r & 7) に置く
    //   Vs [32][256]: K と同じ配置。B 断片は ldmatrix(.trans) で読む
    extern __shared__ __align__(16) unsigned char fa_sm[];
    const int kh = blockIdx.y, bx = gridDim.x - 1 - blockIdx.x; // 後ろのトークン (KV が長い) から先に
    Q += (size_t)kh * cur_m * 8 * 256; O += (size_t)kh * cur_m * 8 * 256; l_out += (size_t)kh * cur_m * 8;
    __half* Qs = reinterpret_cast<__half*>(fa_sm);
    __half* Ks = Qs + 128 * 256;
    __half* Vs = Ks + 32 * 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int R = cur_m * 8, r0 = bx * 128, wr = warp * 16;
    for (int i = tid; i < 128 * 32; i += 256) {
        int rr = i >> 5, c = i & 31;
        uint4 v = (r0 + rr < R) ? reinterpret_cast<const uint4*>(Q)[(size_t)(r0 + rr) * 32 + c] : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Qs + rr * 256 + ((c ^ (rr & 7)) << 3)) = v;
    }
    float o[32][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const int last_tok = min(bx * 16 + 15, cur_m - 1);
    const int tok_hi = sub_start + last_tok;
    const int pos0 = sub_start + min((r0 + wr + g) >> 3, last_tok);
    const int pos1 = sub_start + min((r0 + wr + g + 8) >> 3, last_tok);
    // ldmatrix の各 lane が指す行
    const int qrow = wr + (lane & 7) + ((lane >> 3) & 1) * 8;          // A (Q): 行 +8 が lane 8-15/24-31、塊 +1 が lane 16-31
    const __half* qrp = Qs + qrow * 256; const int qsw = qrow & 7;
    const int ktk = (lane & 7) + (lane >> 4) * 8, kco = (lane >> 3) & 1;  // B (K): トークン +8 が lane 16-31、塊 +1 が lane 8-15/24-31
    const int vtk = (lane & 7) + ((lane >> 3) & 1) * 8, vco = lane >> 4;  // B (V, trans): トークン +8 が lane 8-15/24-31、塊 +1 が lane 16-31
    // 次の 32 トークン分の Q4 生データを先読みする (計算中に読み込みを隠す)
    uint16_t rkd[4], rvd[4]; uint32_t rkq[4], rvq[4];
    auto fetch = [&](int kbase, bool complete) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int u = tid + it * 256;
            int tk = u >> 5, ln = u & 31, grp = ln >> 3, sub = ln & 7, tp = kbase + tk;
            if ((FullTile && complete) || tp <= tok_hi) {
                size_t off = ((size_t)tp * 2 + kh) * 4 + grp;
                fa_load_raw(k_cache + off, sub, rkd[it], rkq[it]);
                fa_load_raw(v_cache + off, sub, rvd[it], rvq[it]);
            } else { rkd[it] = rvd[it] = 0; rkq[it] = rvq[it] = 0x88888888u; }
        }
    };
    const int kstart = (g_fa_frac >= 100) ? 0 : ((int)((long long)(tok_hi + 1) * (100 - g_fa_frac) / 100) & ~31);
    fetch(kstart, kstart + 31 <= tok_hi);
    for (int k0 = kstart; k0 <= tok_hi; k0 += 32) {
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int u = tid + it * 256;
            int tk = u >> 5, c = u & 31;
            uint4 kv, vv;
            if (DG & 1) { kv = make_uint4(rkq[it], rkd[it], 0, 0); vv = make_uint4(rvq[it], rvd[it], 0, 0); }
            else { kv = fa_deq8_raw(rkd[it], rkq[it]); vv = fa_deq8_raw(rvd[it], rvq[it]); }
            *reinterpret_cast<uint4*>(Ks + tk * 256 + ((c ^ (tk & 7)) << 3)) = kv;
            *reinterpret_cast<uint4*>(Vs + tk * 256 + ((c ^ (tk & 7)) << 3)) = vv;
        }
        __syncthreads();
        if (k0 + 32 <= tok_hi) fetch(k0 + 32, k0 + 63 <= tok_hi);
        if (k0 > pos1) continue; // この warp の行はすべてマスク
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f; }
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t acc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const int ks = kg * 4 + kq;
                uint32_t a0, a1, a2, a3;
                fa_ldsm4(a0, a1, a2, a3, qrp + (((2 * ks + (lane >> 4)) ^ qsw) << 3));
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int tk = np * 16 + ktk;
                    uint32_t b0, b1, b2, b3;
                    fa_ldsm4(b0, b1, b2, b3, Ks + tk * 256 + (((2 * ks + kco) ^ (tk & 7)) << 3));
                    if (DG & 2) { acc[2 * np][0] ^= a0 ^ b0 ^ a2; acc[2 * np + 1][0] ^= a1 ^ b2 ^ a3 ^ b1 ^ b3; }
                    else { fa_mma16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                    fa_mma16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3); }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = fa_h2f(acc[nt][0]), y = fa_h2f(acc[nt][1]);
                s[nt][0] += x.x; s[nt][1] += x.y; s[nt][2] += y.x; s[nt][3] += y.y;
            }
        }
        if (DG & 8) { uint32_t pz[4][2];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { pz[nt][0] = fa_pack(s[nt][0], s[nt][1]); pz[nt][1] = fa_pack(s[nt][2], s[nt][3]); }
            #pragma unroll
            for (int np = 0; np < 16; ++np) {
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int tk = kk * 16 + vtk; uint32_t b0, b1, b2, b3;
                    fa_ldsm4t(b0, b1, b2, b3, Vs + tk * 256 + (((2 * np + vco) ^ (tk & 7)) << 3));
                    o[2 * np][0] += __uint_as_float(b0 ^ pz[2 * kk][0]); o[2 * np + 1][0] += __uint_as_float(b2 ^ b3 ^ b1);
                }
            }
            continue; }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int col = k0 + nt * 8 + 2 * t + (e & 1);
                if ((!FullTile || k0 + 31 > pos0) && col > ((e < 2) ? pos0 : pos1)) s[nt][e] = -INFINITY;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        // DG&16: Q に log2(e) を掛けてあるので exp2 を直接使う。DG&32: さらに exp2 を half2 で 2 個ずつ
        float al0, al1;
        if (DG & 48) { al0 = exp2f(m0 - n0); al1 = exp2f(m1 - n1); }
        else { al0 = __expf(m0 - n0); al1 = __expf(m1 - n1); }
        m0 = n0; m1 = n1;
        uint32_t pa[4][2];
        float ps0 = 0.f, ps1 = 0.f;
        if (DG & 32) {
            __half2 hs0 = __float2half2_rn(0.f), hs1 = hs0;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                __half2 e0 = h2exp2(__floats2half2_rn(s[nt][0] - n0, s[nt][1] - n0));
                __half2 e1 = h2exp2(__floats2half2_rn(s[nt][2] - n1, s[nt][3] - n1));
                hs0 = __hadd2(hs0, e0); hs1 = __hadd2(hs1, e1);
                pa[nt][0] = *reinterpret_cast<uint32_t*>(&e0); pa[nt][1] = *reinterpret_cast<uint32_t*>(&e1);
            }
            float2 a = __half22float2(hs0), b = __half22float2(hs1);
            ps0 = a.x + a.y; ps1 = b.x + b.y;
        } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0, p1, p2, p3;
            if (DG & 16) { p0 = exp2f(s[nt][0] - n0); p1 = exp2f(s[nt][1] - n0); p2 = exp2f(s[nt][2] - n1); p3 = exp2f(s[nt][3] - n1); }
            else { p0 = __expf(s[nt][0] - n0); p1 = __expf(s[nt][1] - n0); p2 = __expf(s[nt][2] - n1); p3 = __expf(s[nt][3] - n1); }
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[nt][0] = fa_pack(p0, p1); pa[nt][1] = fa_pack(p2, p3);
        }
        }
        l0 = l0 * al0 + ps0; l1 = l1 * al1 + ps1;
        if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) { // 最大値が変わらない時は再スケール不要
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }
        }
        // PV: 32 トークン分を FP16 累積 → FP32 の o に足す
        #pragma unroll
        for (int np = 0; np < 16; ++np) {
            uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int tk = kk * 16 + vtk;
                uint32_t b0, b1, b2, b3;
                fa_ldsm4t(b0, b1, b2, b3, Vs + tk * 256 + (((2 * np + vco) ^ (tk & 7)) << 3));
                if (DG & 4) { acc0[0] ^= pa[2 * kk][0] ^ b0 ^ b1; acc1[0] ^= pa[2 * kk + 1][1] ^ b2 ^ b3; }
                else { fa_mma16(acc0, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
                fa_mma16(acc1, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b2, b3); }
            }
            float2 x = fa_h2f(acc0[0]), y = fa_h2f(acc0[1]);
            o[2 * np][0] += x.x; o[2 * np][1] += x.y; o[2 * np][2] += y.x; o[2 * np][3] += y.y;
            x = fa_h2f(acc1[0]); y = fa_h2f(acc1[1]);
            o[2 * np + 1][0] += x.x; o[2 * np + 1][1] += x.y; o[2 * np + 1][2] += y.x; o[2 * np + 1][3] += y.y;
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    int ra = r0 + wr + g, rb = ra + 8;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        int c = nt * 8 + 2 * t;
        if (ra < R) *reinterpret_cast<float2*>(O + (size_t)ra * 256 + c) = make_float2(o[nt][0], o[nt][1]);
        if (rb < R) *reinterpret_cast<float2*>(O + (size_t)rb * 256 + c) = make_float2(o[nt][2], o[nt][3]);
    }
    if (t == 0) { if (ra < R) l_out[ra] = l0; if (rb < R) l_out[rb] = l1; }
}
// 作り直し版: WARPS x 16 行 (= WARPS*2 トークン x 8 ヘッド)、KV は KT トークンずつ。smem を減らして 1 SM に複数ブロック載せる
template <int WARPS, int KT, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB) gqa_flash2_kernel(
    const __half* __restrict__ Q, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ O, float* __restrict__ l_out, int cur_m, int sub_start) {
    // smem (XOR で 16B 単位を入れ替えて bank 衝突を避ける、隙間なし):
    //   Qs [128][256], Ks [32][256]: 行 r の 16B 塊 c は c ^ (r & 7) に置く
    //   Vs [32][256]: K と同じ配置。B 断片は ldmatrix(.trans) で読む
    extern __shared__ __align__(16) unsigned char fa_sm[];
    const int kh = blockIdx.y, bx = gridDim.x - 1 - blockIdx.x; // 後ろのトークン (KV が長い) から先に
    Q += (size_t)kh * cur_m * 8 * 256; O += (size_t)kh * cur_m * 8 * 256; l_out += (size_t)kh * cur_m * 8;
    __half* Qs = reinterpret_cast<__half*>(fa_sm);
    constexpr int NT = WARPS * 32, ROWS = WARPS * 16, TB = WARPS * 2, IT = KT * 32 / NT;
    __half* Ks = Qs + ROWS * 256;
    __half* Vs = Ks + KT * 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int R = cur_m * 8, r0 = bx * ROWS, wr = warp * 16;
    for (int i = tid; i < ROWS * 32; i += NT) {
        int rr = i >> 5, c = i & 31;
        uint4 v = (r0 + rr < R) ? reinterpret_cast<const uint4*>(Q)[(size_t)(r0 + rr) * 32 + c] : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Qs + rr * 256 + ((c ^ (rr & 7)) << 3)) = v;
    }
    float o[32][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const int last_tok = min(bx * TB + TB - 1, cur_m - 1);
    const int tok_hi = sub_start + last_tok;
    const int pos0 = sub_start + min((r0 + wr + g) >> 3, last_tok);
    const int pos1 = sub_start + min((r0 + wr + g + 8) >> 3, last_tok);
    // ldmatrix の各 lane が指す行
    const int qrow = wr + (lane & 7) + ((lane >> 3) & 1) * 8;          // A (Q): 行 +8 が lane 8-15/24-31、塊 +1 が lane 16-31
    const __half* qrp = Qs + qrow * 256; const int qsw = qrow & 7;
    const int ktk = (lane & 7) + (lane >> 4) * 8, kco = (lane >> 3) & 1;  // B (K): トークン +8 が lane 16-31、塊 +1 が lane 8-15/24-31
    const int vtk = (lane & 7) + ((lane >> 3) & 1) * 8, vco = lane >> 4;  // B (V, trans): トークン +8 が lane 8-15/24-31、塊 +1 が lane 16-31
    // 次の 32 トークン分の Q4 生データを先読みする (計算中に読み込みを隠す)
    uint16_t rkd[IT], rvd[IT]; uint32_t rkq[IT], rvq[IT];
    auto fetch = [&](int kbase, bool complete) {
        #pragma unroll
        for (int it = 0; it < IT; ++it) {
            int u = tid + it * NT;
            int tk = u >> 5, ln = u & 31, grp = ln >> 3, sub = ln & 7, tp = kbase + tk;
            if ((false && complete) || tp <= tok_hi) {
                size_t off = ((size_t)tp * 2 + kh) * 4 + grp;
                fa_load_raw(k_cache + off, sub, rkd[it], rkq[it]);
                fa_load_raw(v_cache + off, sub, rvd[it], rvq[it]);
            } else { rkd[it] = rvd[it] = 0; rkq[it] = rvq[it] = 0x88888888u; }
        }
    };
    fetch(0, tok_hi >= KT - 1);
    for (int k0 = 0; k0 <= tok_hi; k0 += KT) {
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < IT; ++it) {
            int u = tid + it * NT;
            int tk = u >> 5, c = u & 31;
            uint4 kv, vv;
            if (false) { kv = make_uint4(rkq[it], rkd[it], 0, 0); vv = make_uint4(rvq[it], rvd[it], 0, 0); }
            else { kv = fa_deq8_raw(rkd[it], rkq[it]); vv = fa_deq8_raw(rvd[it], rvq[it]); }
            *reinterpret_cast<uint4*>(Ks + tk * 256 + ((c ^ (tk & 7)) << 3)) = kv;
            *reinterpret_cast<uint4*>(Vs + tk * 256 + ((c ^ (tk & 7)) << 3)) = vv;
        }
        __syncthreads();
        if (k0 + KT <= tok_hi) fetch(k0 + KT, k0 + 2 * KT - 1 <= tok_hi);
        if (k0 > pos1) continue; // この warp の行はすべてマスク
        float s[KT / 8][4];
        #pragma unroll
        for (int nt = 0; nt < KT / 8; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f; }
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t acc[KT / 8][2];
            _Pragma("unroll") for (int i = 0; i < KT / 8; ++i) acc[i][0] = acc[i][1] = 0u;
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const int ks = kg * 4 + kq;
                uint32_t a0, a1, a2, a3;
                fa_ldsm4(a0, a1, a2, a3, qrp + (((2 * ks + (lane >> 4)) ^ qsw) << 3));
                #pragma unroll
                for (int np = 0; np < KT / 16; ++np) {
                    const int tk = np * 16 + ktk;
                    uint32_t b0, b1, b2, b3;
                    fa_ldsm4(b0, b1, b2, b3, Ks + tk * 256 + (((2 * ks + kco) ^ (tk & 7)) << 3));
                    if (false) { acc[2 * np][0] ^= a0 ^ b0 ^ a2; acc[2 * np + 1][0] ^= a1 ^ b2 ^ a3 ^ b1 ^ b3; }
                    else { fa_mma16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                    fa_mma16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3); }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) {
                float2 x = fa_h2f(acc[nt][0]), y = fa_h2f(acc[nt][1]);
                s[nt][0] += x.x; s[nt][1] += x.y; s[nt][2] += y.x; s[nt][3] += y.y;
            }
        }
        if (false) { uint32_t pz[KT / 8][2];
            #pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) { pz[nt][0] = fa_pack(s[nt][0], s[nt][1]); pz[nt][1] = fa_pack(s[nt][2], s[nt][3]); }
            #pragma unroll
            for (int np = 0; np < 16; ++np) {
                #pragma unroll
                for (int kk = 0; kk < KT / 16; ++kk) {
                    const int tk = kk * 16 + vtk; uint32_t b0, b1, b2, b3;
                    fa_ldsm4t(b0, b1, b2, b3, Vs + tk * 256 + (((2 * np + vco) ^ (tk & 7)) << 3));
                    o[2 * np][0] += __uint_as_float(b0 ^ pz[2 * kk][0]); o[2 * np + 1][0] += __uint_as_float(b2 ^ b3 ^ b1);
                }
            }
            continue; }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < KT / 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int col = k0 + nt * 8 + 2 * t + (e & 1);
                if ((!false || k0 + KT - 1 > pos0) && col > ((e < 2) ? pos0 : pos1)) s[nt][e] = -INFINITY;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        // DG&16: Q に log2(e) を掛けてあるので exp2 を直接使う。DG&32: さらに exp2 を half2 で 2 個ずつ
        float al0, al1;
        if (false) { al0 = exp2f(m0 - n0); al1 = exp2f(m1 - n1); }
        else { al0 = __expf(m0 - n0); al1 = __expf(m1 - n1); }
        m0 = n0; m1 = n1;
        uint32_t pa[KT / 8][2];
        float ps0 = 0.f, ps1 = 0.f;
        if (false) {
            __half2 hs0 = __float2half2_rn(0.f), hs1 = hs0;
            #pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) {
                __half2 e0 = h2exp2(__floats2half2_rn(s[nt][0] - n0, s[nt][1] - n0));
                __half2 e1 = h2exp2(__floats2half2_rn(s[nt][2] - n1, s[nt][3] - n1));
                hs0 = __hadd2(hs0, e0); hs1 = __hadd2(hs1, e1);
                pa[nt][0] = *reinterpret_cast<uint32_t*>(&e0); pa[nt][1] = *reinterpret_cast<uint32_t*>(&e1);
            }
            float2 a = __half22float2(hs0), b = __half22float2(hs1);
            ps0 = a.x + a.y; ps1 = b.x + b.y;
        } else {
        #pragma unroll
        for (int nt = 0; nt < KT / 8; ++nt) {
            float p0, p1, p2, p3;
            if (false) { p0 = exp2f(s[nt][0] - n0); p1 = exp2f(s[nt][1] - n0); p2 = exp2f(s[nt][2] - n1); p3 = exp2f(s[nt][3] - n1); }
            else { p0 = __expf(s[nt][0] - n0); p1 = __expf(s[nt][1] - n0); p2 = __expf(s[nt][2] - n1); p3 = __expf(s[nt][3] - n1); }
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[nt][0] = fa_pack(p0, p1); pa[nt][1] = fa_pack(p2, p3);
        }
        }
        l0 = l0 * al0 + ps0; l1 = l1 * al1 + ps1;
        if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) { // 最大値が変わらない時は再スケール不要
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }
        }
        // PV: 32 トークン分を FP16 累積 → FP32 の o に足す
        #pragma unroll
        for (int np = 0; np < 16; ++np) {
            uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
            #pragma unroll
            for (int kk = 0; kk < KT / 16; ++kk) {
                const int tk = kk * 16 + vtk;
                uint32_t b0, b1, b2, b3;
                fa_ldsm4t(b0, b1, b2, b3, Vs + tk * 256 + (((2 * np + vco) ^ (tk & 7)) << 3));
                if (false) { acc0[0] ^= pa[2 * kk][0] ^ b0 ^ b1; acc1[0] ^= pa[2 * kk + 1][1] ^ b2 ^ b3; }
                else { fa_mma16(acc0, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
                fa_mma16(acc1, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b2, b3); }
            }
            float2 x = fa_h2f(acc0[0]), y = fa_h2f(acc0[1]);
            o[2 * np][0] += x.x; o[2 * np][1] += x.y; o[2 * np][2] += y.x; o[2 * np][3] += y.y;
            x = fa_h2f(acc1[0]); y = fa_h2f(acc1[1]);
            o[2 * np + 1][0] += x.x; o[2 * np + 1][1] += x.y; o[2 * np + 1][2] += y.x; o[2 * np + 1][3] += y.y;
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    int ra = r0 + wr + g, rb = ra + 8;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        int c = nt * 8 + 2 * t;
        if (ra < R) *reinterpret_cast<float2*>(O + (size_t)ra * 256 + c) = make_float2(o[nt][0], o[nt][1]);
        if (rb < R) *reinterpret_cast<float2*>(O + (size_t)rb * 256 + c) = make_float2(o[nt][2], o[nt][3]);
    }
    if (t == 0) { if (ra < R) l_out[ra] = l0; if (rb < R) l_out[rb] = l1; }
}
// ---- QSA 再生 (診断用、PIPE2_QSA_REPLAY=選択ファイル) ----
// Basalt の選択 (QSA 層 1 つ分、[28434][2051] uint16、0xFFFF=空き) をそのまま使い、Attention だけを選んだ位置で計算する。
// PIPE2_QSA_MODE: 1=4 トークン単位の詰め読み (union をトークン単位で作る)、2=32 トークンのタイル単位で読む、3=全位置 (dense を同じカーネルで)
// 8 トークン (64 行) を 1 グループにし、8 query の選択の union を読む。各 query には自分が選んだ位置だけを有効にする。
#define QSA_W 2051
#define QSA_G 8
#define QSA_CAP 32768
__global__ void __launch_bounds__(256) qsa_union_kernel(const uint16_t* __restrict__ sel, int cur_m, int abs0, int mode,
    int* __restrict__ upos, uint16_t* __restrict__ umask, int* __restrict__ ucnt) {
    extern __shared__ uint32_t qm[];  // 2 位置で 1 語 (下位 16bit = 偶数位置、上位 = 奇数位置)。bit q = グループ内 q 番目の query が選んだ
    __shared__ int scn[256];
    const int grp = blockIdx.x, t0 = grp * QSA_G, ntok = min(QSA_G, cur_m - t0);
    const int P = abs0 + t0 + ntok, nw = (P + 1) >> 1;
    for (int i = threadIdx.x; i < nw; i += 256) qm[i] = 0;
    __syncthreads();
    for (int q = 0; q < ntok; ++q) {
        const int pos = abs0 + t0 + q, cnt = (mode == 3) ? pos + 1 : 4 * min(512, (pos + 1) / 4) + (pos + 1) % 4;  // 参照の規則: 512 ブロック + 未完成の末尾
        const uint16_t* s = sel + (size_t)(t0 + q) * QSA_W;
        for (int j = threadIdx.x; j < cnt; j += 256) {
            int p = (mode == 3) ? j : (int)s[j];
            atomicOr(&qm[p >> 1], (1u << q) << ((p & 1) * 16));
        }
    }
    __syncthreads();
    if (mode == 2) {  // 32 トークンのタイル: 1 つでも選ばれていればタイル全体を読む (bit15 = 読むだけ、どの query にも無効)
        for (int ti = threadIdx.x; ti * 32 < P; ti += 256) {
            const int w0 = ti * 16, w1 = min(w0 + 16, nw);
            uint32_t any = 0;
            for (int w = w0; w < w1; ++w) any |= qm[w];
            if (any) for (int w = w0; w < w1; ++w) {
                uint32_t f = 0x8000u | ((2 * w + 1 < P) ? 0x80000000u : 0u);
                qm[w] |= f;
            }
        }
        __syncthreads();
    }
    const int chunk = (P + 255) / 256, b = threadIdx.x * chunk, e = min(b + chunk, P);
    int c = 0;
    for (int p = b; p < e; ++p) c += ((qm[p >> 1] >> ((p & 1) * 16)) & 0xFFFFu) != 0;
    scn[threadIdx.x] = c;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        int v = (threadIdx.x >= off) ? scn[threadIdx.x - off] : 0;
        __syncthreads();
        scn[threadIdx.x] += v;
        __syncthreads();
    }
    int o = scn[threadIdx.x] - c;
    const int total = scn[255];
    int* up = upos + (size_t)grp * QSA_CAP; uint16_t* um = umask + (size_t)grp * QSA_CAP;
    for (int p = b; p < e; ++p) {
        uint32_t m = (qm[p >> 1] >> ((p & 1) * 16)) & 0xFFFFu;
        if (m) { up[o] = p; um[o] = (uint16_t)m; ++o; }
    }
    const int padded = (total + 31) & ~31;
    for (int i = total + threadIdx.x; i < padded; i += 256) { up[i] = -1; um[i] = 0; }
    if (threadIdx.x == 0) ucnt[grp] = total;
}
// 連続 4 件: union の 4 スロットごとに、位置が p, p+1, p+2, p+3 と並んでいれば基点 p、そうでなければ -1
__global__ void qsa_run4_kernel(const int* __restrict__ upos, const int* __restrict__ ucnt, int* __restrict__ run4, unsigned long long* __restrict__ stat) {
    const int grp = blockIdx.x, n = ucnt[grp];
    const int* up = upos + (size_t)grp * QSA_CAP; int* rr = run4 + (size_t)grp * (QSA_CAP / 4);
    int hit = 0;
    for (int j = threadIdx.x; j * 4 < n; j += blockDim.x) {
        const int s0 = j * 4, p = up[s0];
        const bool ok = s0 + 3 < n && p >= 0 && up[s0 + 3] == p + 3;   // 昇順で重複なしなので両端だけで連続が決まる
        rr[j] = ok ? p : -1; hit += ok;
    }
    if (stat) { for (int o = 16; o; o >>= 1) hit += __shfl_xor_sync(0xffffffff, hit, o);
        if ((threadIdx.x & 31) == 0 && hit) atomicAdd(stat, (unsigned long long)hit * 4);
        if (threadIdx.x == 0) atomicAdd(stat + 1, (unsigned long long)n); }
}
// 本体: gqa_flash_kernel と同じ計算 (FP16 累積 mma、online softmax)。読む KV を union の位置リストから集める。
template <int WARPS, bool RUN4 = false, bool GEN = false>
__global__ void __launch_bounds__(WARPS * 32, 1) gqa_qsa_kernel(
    const __half* __restrict__ Q, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ O, float* __restrict__ l_out, int cur_m,
    const int* __restrict__ upos, const uint16_t* __restrict__ umask, const int* __restrict__ ucnt, const int* __restrict__ run4 = nullptr) {
    constexpr int NT = WARPS * 32, ROWS = WARPS * 16, UN = 1024 / NT;
    static_assert(ROWS == QSA_G * 8, "group = QSA_G tokens x 8 heads");
    extern __shared__ __align__(16) unsigned char fa_sm[];
    const int kh = blockIdx.y, grp = gridDim.x - 1 - blockIdx.x;
    Q += (size_t)kh * cur_m * 8 * 256; O += (size_t)kh * cur_m * 8 * 256; l_out += (size_t)kh * cur_m * 8;
    __half* Qs = reinterpret_cast<__half*>(fa_sm);
    __half* Ks = Qs + ROWS * 256;
    __half* Vs = Ks + 32 * 256;
    uint16_t* Ms = reinterpret_cast<uint16_t*>(Vs + 32 * 256);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int R = cur_m * 8, r0 = grp * ROWS, wr = warp * 16;
    for (int i = tid; i < ROWS * 32; i += NT) {
        int rr = i >> 5, c = i & 31;
        uint4 v = (r0 + rr < R) ? reinterpret_cast<const uint4*>(Q)[(size_t)(r0 + rr) * 32 + c] : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Qs + rr * 256 + ((c ^ (rr & 7)) << 3)) = v;
    }
    float o[32][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const int q0 = (wr + g) >> 3, q1 = (wr + g + 8) >> 3;  // この lane の 2 行が属するグループ内の query 番号
    const int qrow = wr + (lane & 7) + ((lane >> 3) & 1) * 8;
    const __half* qrp = Qs + qrow * 256; const int qsw = qrow & 7;
    const int ktk = (lane & 7) + (lane >> 4) * 8, kco = (lane >> 3) & 1;
    const int vtk = (lane & 7) + ((lane >> 3) & 1) * 8, vco = lane >> 4;
    const int n = ucnt[grp];
    const int* up = upos + (size_t)grp * QSA_CAP; const uint16_t* um = umask + (size_t)grp * QSA_CAP;
    uint16_t rkd[UN], rvd[UN]; uint32_t rkq[UN], rvq[UN]; uint16_t mnext = 0;
    auto fetch = [&](int kbase) {
        #pragma unroll
        for (int it = 0; it < UN; ++it) {
            int u = tid + it * NT;
            int tk = u >> 5, ln = u & 31, gq = ln >> 3, sub = ln & 7;
            int tp;
            if constexpr (RUN4) {   // 4 件そろった区間は基点 + オフセット、端数は今までどおり位置ごとに
                const int b = (kbase + tk < n) ? __ldg(run4 + (size_t)grp * (QSA_CAP / 4) + ((kbase + tk) >> 2)) : -1;
                tp = (b >= 0) ? b + (tk & 3) : ((kbase + tk < n) ? __ldg(up + kbase + tk) : -1);
            } else if constexpr (GEN) tp = (kbase + tk < n) ? kbase + tk : -1;   // 対照実験: 全位置選択で位置表を読まずに番号から作る
            else tp = (kbase + tk < n) ? __ldg(up + kbase + tk) : -1;
            if (tp >= 0) {
                size_t off = ((size_t)tp * 2 + kh) * 4 + gq;
                fa_load_raw(k_cache + off, sub, rkd[it], rkq[it]);
                fa_load_raw(v_cache + off, sub, rvd[it], rvq[it]);
            } else { rkd[it] = rvd[it] = 0; rkq[it] = rvq[it] = 0x88888888u; }
        }
        if (tid < 32) mnext = (kbase + tid < n) ? __ldg(um + kbase + tid) : (uint16_t)0;
    };
    fetch(0);
    for (int k0 = 0; k0 < n; k0 += 32) {
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < UN; ++it) {
            int u = tid + it * NT;
            int tk = u >> 5, c = u & 31;
            uint4 kv = fa_deq8_raw(rkd[it], rkq[it]), vv = fa_deq8_raw(rvd[it], rvq[it]);
            *reinterpret_cast<uint4*>(Ks + tk * 256 + ((c ^ (tk & 7)) << 3)) = kv;
            *reinterpret_cast<uint4*>(Vs + tk * 256 + ((c ^ (tk & 7)) << 3)) = vv;
        }
        if (tid < 32) Ms[tid] = mnext;
        __syncthreads();
        if (k0 + 32 < n) fetch(k0 + 32);
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f; }
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t acc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const int ks = kg * 4 + kq;
                uint32_t a0, a1, a2, a3;
                fa_ldsm4(a0, a1, a2, a3, qrp + (((2 * ks + (lane >> 4)) ^ qsw) << 3));
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int tk = np * 16 + ktk;
                    uint32_t b0, b1, b2, b3;
                    fa_ldsm4(b0, b1, b2, b3, Ks + tk * 256 + (((2 * ks + kco) ^ (tk & 7)) << 3));
                    fa_mma16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                    fa_mma16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = fa_h2f(acc[nt][0]), y = fa_h2f(acc[nt][1]);
                s[nt][0] += x.x; s[nt][1] += x.y; s[nt][2] += y.x; s[nt][3] += y.y;
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = nt * 8 + 2 * t + (e & 1);
                if (!((Ms[col] >> ((e < 2) ? q0 : q1)) & 1)) s[nt][e] = -INFINITY;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        float al0 = __expf(m0 - n0), al1 = __expf(m1 - n1);
        m0 = n0; m1 = n1;
        uint32_t pa[4][2];
        float ps0 = 0.f, ps1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = __expf(s[nt][0] - n0), p1 = __expf(s[nt][1] - n0), p2 = __expf(s[nt][2] - n1), p3 = __expf(s[nt][3] - n1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[nt][0] = fa_pack(p0, p1); pa[nt][1] = fa_pack(p2, p3);
        }
        l0 = l0 * al0 + ps0; l1 = l1 * al1 + ps1;
        if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) {
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }
        }
        #pragma unroll
        for (int np = 0; np < 16; ++np) {
            uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int tk = kk * 16 + vtk;
                uint32_t b0, b1, b2, b3;
                fa_ldsm4t(b0, b1, b2, b3, Vs + tk * 256 + (((2 * np + vco) ^ (tk & 7)) << 3));
                fa_mma16(acc0, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
                fa_mma16(acc1, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b2, b3);
            }
            float2 x = fa_h2f(acc0[0]), y = fa_h2f(acc0[1]);
            o[2 * np][0] += x.x; o[2 * np][1] += x.y; o[2 * np][2] += y.x; o[2 * np][3] += y.y;
            x = fa_h2f(acc1[0]); y = fa_h2f(acc1[1]);
            o[2 * np + 1][0] += x.x; o[2 * np + 1][1] += x.y; o[2 * np + 1][2] += y.x; o[2 * np + 1][3] += y.y;
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    int ra = r0 + wr + g, rb = ra + 8;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        int c = nt * 8 + 2 * t;
        if (ra < R) *reinterpret_cast<float2*>(O + (size_t)ra * 256 + c) = make_float2(o[nt][0], o[nt][1]);
        if (rb < R) *reinterpret_cast<float2*>(O + (size_t)rb * 256 + c) = make_float2(o[nt][2], o[nt][3]);
    }
    if (t == 0) { if (ra < R) l_out[ra] = l0; if (rb < R) l_out[rb] = l1; }
}
#define QSA8_SMEM ((64 * 256 + 2 * 2 * 32 * 256) * 2 + 128)
// 8 warp 版: 同じ 64 行 (8 query x 8 head) を、union の 32 位置タイルを交互に受け持つ 4 warp x 2 組で計算し、最後に softmax を統合する
__global__ void __launch_bounds__(256, 1) gqa_qsa8_kernel(
    const __half* __restrict__ Q, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ O, float* __restrict__ l_out, int cur_m,
    const int* __restrict__ upos, const uint16_t* __restrict__ umask, const int* __restrict__ ucnt) {
    constexpr int NT = 128, ROWS = 64, UN = 1024 / NT; constexpr bool RUN4 = false, GEN = false; const int* run4 = nullptr;
    static_assert(ROWS == QSA_G * 8, "group = QSA_G tokens x 8 heads");
    extern __shared__ __align__(16) unsigned char fa_sm[];
    const int kh = blockIdx.y, grp = gridDim.x - 1 - blockIdx.x;
    Q += (size_t)kh * cur_m * 8 * 256; O += (size_t)kh * cur_m * 8 * 256; l_out += (size_t)kh * cur_m * 8;
    __half* Qs = reinterpret_cast<__half*>(fa_sm);
    const int hh = threadIdx.x >> 7;   // 組 0 / 1
    __half* Ks = Qs + ROWS * 256 + hh * (2 * 32 * 256);
    __half* Vs = Ks + 32 * 256;
    uint16_t* Ms = reinterpret_cast<uint16_t*>(Qs + ROWS * 256 + 2 * (2 * 32 * 256)) + hh * 32;
    const int tid = threadIdx.x & 127, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int R = cur_m * 8, r0 = grp * ROWS, wr = warp * 16;
    for (int i = threadIdx.x; i < ROWS * 32; i += 256) {
        int rr = i >> 5, c = i & 31;
        uint4 v = (r0 + rr < R) ? reinterpret_cast<const uint4*>(Q)[(size_t)(r0 + rr) * 32 + c] : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Qs + rr * 256 + ((c ^ (rr & 7)) << 3)) = v;
    }
    float o[32][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const int q0 = (wr + g) >> 3, q1 = (wr + g + 8) >> 3;  // この lane の 2 行が属するグループ内の query 番号
    const int qrow = wr + (lane & 7) + ((lane >> 3) & 1) * 8;
    const __half* qrp = Qs + qrow * 256; const int qsw = qrow & 7;
    const int ktk = (lane & 7) + (lane >> 4) * 8, kco = (lane >> 3) & 1;
    const int vtk = (lane & 7) + ((lane >> 3) & 1) * 8, vco = lane >> 4;
    const int n = ucnt[grp];
    const int* up = upos + (size_t)grp * QSA_CAP; const uint16_t* um = umask + (size_t)grp * QSA_CAP;
    uint16_t rkd[UN], rvd[UN]; uint32_t rkq[UN], rvq[UN]; uint16_t mnext = 0;
    auto fetch = [&](int kbase) {
        #pragma unroll
        for (int it = 0; it < UN; ++it) {
            int u = tid + it * NT;
            int tk = u >> 5, ln = u & 31, gq = ln >> 3, sub = ln & 7;
            int tp;
            if constexpr (RUN4) {   // 4 件そろった区間は基点 + オフセット、端数は今までどおり位置ごとに
                const int b = (kbase + tk < n) ? __ldg(run4 + (size_t)grp * (QSA_CAP / 4) + ((kbase + tk) >> 2)) : -1;
                tp = (b >= 0) ? b + (tk & 3) : ((kbase + tk < n) ? __ldg(up + kbase + tk) : -1);
            } else if constexpr (GEN) tp = (kbase + tk < n) ? kbase + tk : -1;   // 対照実験: 全位置選択で位置表を読まずに番号から作る
            else tp = (kbase + tk < n) ? __ldg(up + kbase + tk) : -1;
            if (tp >= 0) {
                size_t off = ((size_t)tp * 2 + kh) * 4 + gq;
                fa_load_raw(k_cache + off, sub, rkd[it], rkq[it]);
                fa_load_raw(v_cache + off, sub, rvd[it], rvq[it]);
            } else { rkd[it] = rvd[it] = 0; rkq[it] = rvq[it] = 0x88888888u; }
        }
        if (tid < 32) mnext = (kbase + tid < n) ? __ldg(um + kbase + tid) : (uint16_t)0;
    };
    fetch(hh * 32);
    const int nIt = (n + 63) / 64;
    for (int it2 = 0; it2 < nIt; ++it2) {
        const int k0 = it2 * 64 + hh * 32;
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < UN; ++it) {
            int u = tid + it * NT;
            int tk = u >> 5, c = u & 31;
            uint4 kv = fa_deq8_raw(rkd[it], rkq[it]), vv = fa_deq8_raw(rvd[it], rvq[it]);
            *reinterpret_cast<uint4*>(Ks + tk * 256 + ((c ^ (tk & 7)) << 3)) = kv;
            *reinterpret_cast<uint4*>(Vs + tk * 256 + ((c ^ (tk & 7)) << 3)) = vv;
        }
        if (tid < 32) Ms[tid] = mnext;
        __syncthreads();
        if (it2 + 1 < nIt) fetch(k0 + 64);
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f; }
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t acc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const int ks = kg * 4 + kq;
                uint32_t a0, a1, a2, a3;
                fa_ldsm4(a0, a1, a2, a3, qrp + (((2 * ks + (lane >> 4)) ^ qsw) << 3));
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int tk = np * 16 + ktk;
                    uint32_t b0, b1, b2, b3;
                    fa_ldsm4(b0, b1, b2, b3, Ks + tk * 256 + (((2 * ks + kco) ^ (tk & 7)) << 3));
                    fa_mma16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                    fa_mma16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 x = fa_h2f(acc[nt][0]), y = fa_h2f(acc[nt][1]);
                s[nt][0] += x.x; s[nt][1] += x.y; s[nt][2] += y.x; s[nt][3] += y.y;
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = nt * 8 + 2 * t + (e & 1);
                if (!((Ms[col] >> ((e < 2) ? q0 : q1)) & 1)) s[nt][e] = -INFINITY;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        float al0 = __expf(m0 - n0), al1 = __expf(m1 - n1);
        m0 = n0; m1 = n1;
        uint32_t pa[4][2];
        float ps0 = 0.f, ps1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = __expf(s[nt][0] - n0), p1 = __expf(s[nt][1] - n0), p2 = __expf(s[nt][2] - n1), p3 = __expf(s[nt][3] - n1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[nt][0] = fa_pack(p0, p1); pa[nt][1] = fa_pack(p2, p3);
        }
        l0 = l0 * al0 + ps0; l1 = l1 * al1 + ps1;
        if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) {
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) { o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1; }
        }
        #pragma unroll
        for (int np = 0; np < 16; ++np) {
            uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int tk = kk * 16 + vtk;
                uint32_t b0, b1, b2, b3;
                fa_ldsm4t(b0, b1, b2, b3, Vs + tk * 256 + (((2 * np + vco) ^ (tk & 7)) << 3));
                fa_mma16(acc0, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
                fa_mma16(acc1, pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b2, b3);
            }
            float2 x = fa_h2f(acc0[0]), y = fa_h2f(acc0[1]);
            o[2 * np][0] += x.x; o[2 * np][1] += x.y; o[2 * np][2] += y.x; o[2 * np][3] += y.y;
            x = fa_h2f(acc1[0]); y = fa_h2f(acc1[1]);
            o[2 * np + 1][0] += x.x; o[2 * np + 1][1] += x.y; o[2 * np + 1][2] += y.x; o[2 * np + 1][3] += y.y;
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    // 統合: 組 1 が m, l, o を共有メモリへ置き、組 0 が e^(m_i - m) を掛けて足す (空の側は l = o = 0 で m = -1e30 なので寄与 0)
    __syncthreads();
    float* Os = reinterpret_cast<float*>(Qs + ROWS * 256);   // 64 行 x 256 = 64 KB (K/V 領域)
    float* MLs = reinterpret_cast<float*>(Qs);                // 64 行 x (m, l)
    const int la = wr + g, lb = la + 8;
    if (hh == 1) {
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) { int c = nt * 8 + 2 * t;
            *reinterpret_cast<float2*>(Os + la * 256 + c) = make_float2(o[nt][0], o[nt][1]);
            *reinterpret_cast<float2*>(Os + lb * 256 + c) = make_float2(o[nt][2], o[nt][3]); }
        if (t == 0) { MLs[la * 2] = m0; MLs[la * 2 + 1] = l0; MLs[lb * 2] = m1; MLs[lb * 2 + 1] = l1; }
    }
    __syncthreads();
    if (hh == 1) return;
    {
        const float ma = MLs[la * 2], lA = MLs[la * 2 + 1], mb = MLs[lb * 2], lB = MLs[lb * 2 + 1];
        const float na = fmaxf(m0, ma), nb = fmaxf(m1, mb);
        const float s0a = __expf(m0 - na), s1a = __expf(ma - na), s0b = __expf(m1 - nb), s1b = __expf(mb - nb);
        l0 = l0 * s0a + lA * s1a; l1 = l1 * s0b + lB * s1b;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) { int c = nt * 8 + 2 * t;
            float2 xa = *reinterpret_cast<const float2*>(Os + la * 256 + c), xb = *reinterpret_cast<const float2*>(Os + lb * 256 + c);
            o[nt][0] = o[nt][0] * s0a + xa.x * s1a; o[nt][1] = o[nt][1] * s0a + xa.y * s1a;
            o[nt][2] = o[nt][2] * s0b + xb.x * s1b; o[nt][3] = o[nt][3] * s0b + xb.y * s1b; }
    }
    int ra = r0 + wr + g, rb = ra + 8;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        int c = nt * 8 + 2 * t;
        if (ra < R) *reinterpret_cast<float2*>(O + (size_t)ra * 256 + c) = make_float2(o[nt][0], o[nt][1]);
        if (rb < R) *reinterpret_cast<float2*>(O + (size_t)rb * 256 + c) = make_float2(o[nt][2], o[nt][3]);
    }
    if (t == 0) { if (ra < R) l_out[ra] = l0; if (rb < R) l_out[rb] = l1; }
}
// 照合用の単純な参照: 1 ブロック = 1 行 (トークン x ヘッド)、その query 自身が選んだ位置だけを FP32 で計算 (K/V は Q4 を FP32 に展開)
__device__ __forceinline__ float qsa_q4_val(const BlockQ4H64* blk, int i) {
    const int sub = i >> 3, j = (i & 7) >> 1;
    const uint8_t b = blk->qs[sub * 4 + j];
    const int nib = (i & 1) ? (b >> 4) : (b & 0xF);
    return __half2float(__ushort_as_half(blk->d_fp16)) * (float)(nib - 8);
}
__global__ void __launch_bounds__(256) qsa_ref_kernel(const __half* __restrict__ Q, const BlockQ4H64* __restrict__ k_cache, const BlockQ4H64* __restrict__ v_cache,
    const float* __restrict__ O, const float* __restrict__ l_out, int cur_m, int abs0, const uint16_t* __restrict__ sel, int mode, float* __restrict__ stats) {
    const int kh = blockIdx.y, r = blockIdx.x, d = threadIdx.x, R = cur_m * 8;
    const int tok = r >> 3, pos = abs0 + tok;
    const __half* q = Q + (size_t)kh * R * 256 + (size_t)r * 256;
    const float qd = __half2float(q[d]);
    __shared__ float red[8];
    float m = -1e30f, l = 0.f, acc = 0.f;
    const int cnt = (mode == 3) ? pos + 1 : 4 * min(512, (pos + 1) / 4) + (pos + 1) % 4;
    for (int j = 0; j < cnt; ++j) {
        const int p = (mode == 3) ? j : (int)sel[(size_t)tok * QSA_W + j];
        const size_t off = ((size_t)p * 2 + kh) * 4 + (d >> 6);
        float x = qd * qsa_q4_val(k_cache + off, d & 63);
        for (int o2 = 16; o2; o2 >>= 1) x += __shfl_xor_sync(0xffffffff, x, o2);
        if ((d & 31) == 0) red[d >> 5] = x;
        __syncthreads();
        float sc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sc += red[w];
        __syncthreads();
        const float nm = fmaxf(m, sc), a = __expf(m - nm), pz = __expf(sc - nm);
        l = l * a + pz; acc = acc * a + pz * qsa_q4_val(v_cache + off, d & 63); m = nm;
    }
    const float ref = acc / l, got = O[(size_t)kh * R * 256 + (size_t)r * 256 + d] / l_out[(size_t)kh * R + r];
    const float df = got - ref;
    atomicAdd(&stats[0], df * df); atomicAdd(&stats[1], ref * ref);
    atomicMax(reinterpret_cast<int*>(&stats[2]), __float_as_int(fabsf(df)));
    if (!(df == df)) atomicAdd(&stats[3], 1.f);
}
// ---- QSA インデクサー (PIPE2_QSA_IX=1、既定オフ) ----
// 参照: Strata の q4_attn_ref.py (HF modeling_qwen4_moe の抜き出し) / llama.cpp qwen4exp.cpp。
//   q: 専用射影 [4 head x 128] -> head ごとの RMSNorm (重みは 1+w 済み) -> RoPE (先頭 64 次元、NeoX 型)
//   k: 専用射影 [128] -> 4 トークンの生のキーを平均 -> RMSNorm -> RoPE (ブロック先頭の位置)
//   点数 = sum_h relu(q_h . k_g) / sqrt(128)。完成したブロックの中から min(512, 完成数) 個を選び (同点は小さい番号)、未完成の末尾ブロックを足す
#define IX_H 4
#define IX_D 128
#define IX_B 4
#define IX_GW 512
static bool g_ix_ready = false;
// 確保の記録 (PIPE2_QSA_MEMLOG=1): 確保の前後の空き VRAM と、失敗した場所・大きさ
static void qsa_malloc(void** p, size_t bytes, const char* what) {
    static const bool lg = std::getenv("PIPE2_QSA_MEMLOG") != nullptr;
    cudaError_t e = cudaMalloc(p, bytes);
    size_t fr = 0, tot = 0; if (lg || e != cudaSuccess) cudaMemGetInfo(&fr, &tot);
    if (e != cudaSuccess) fprintf(stderr, "[QSA-MEM] FAILED %s %.1f MiB (%s), free %.1f MiB\n", what, bytes / 1048576.0, cudaGetErrorString(e), fr / 1048576.0);
    else if (lg) fprintf(stderr, "[QSA-MEM] %s %.1f MiB, free after %.1f MiB\n", what, bytes / 1048576.0, fr / 1048576.0);
}
static FILE* qsa_pathlog() { static FILE* f = std::getenv("PIPE2_QSA_PATHLOG") ? fopen(std::getenv("PIPE2_QSA_PATHLOG"), "a") : nullptr; return f; }
static uint16_t* g_ix_sel = nullptr;  // [2048][QSA_W]
bool qsa_union_on() { static const bool v = !(std::getenv("PIPE2_QSA_UNION") && std::strcmp(std::getenv("PIPE2_QSA_UNION"), "0") == 0); return v; }   // 既定オン、0 で従来の別確保
bool qsa_ix_on() { static const bool v = std::getenv("PIPE2_QSA_IX") && atoi(std::getenv("PIPE2_QSA_IX")) != 0; return v; }
__device__ __forceinline__ float ix_block_sum128(float v, float* red) {  // 128 スレッドの合計
    #pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    return t;
}
__constant__ double c_ix_invf[32];   // base^(-2i/64)
__device__ __forceinline__ float ix_rope(const float* sv, int d, int pos, float base) {
    if (d >= 64) return sv[d];
    const int i = d & 31;
    double th = (double)pos * c_ix_invf[i];            // 位置が大きいので角度は倍精度で求め、2π で割った余りを float で
    th -= 6.283185307179586 * floor(th * 0.15915494309189535);
    float c, s; sincosf((float)th, &s, &c);
    return (d < 32) ? (sv[i] * c - sv[i + 32] * s) : (sv[i] * s + sv[i + 32] * c);
}
__global__ void ix_f32_to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) { float4 v = *reinterpret_cast<const float4*>(x + i);
        y[i] = __float2bfloat16(v.x); y[i + 1] = __float2bfloat16(v.y); y[i + 2] = __float2bfloat16(v.z); y[i + 3] = __float2bfloat16(v.w); }
    else for (; i < n; ++i) y[i] = __float2bfloat16(x[i]);
}
__global__ void __launch_bounds__(128) ix_q_prep_kernel(const float* __restrict__ qraw, const float* __restrict__ qn, float* __restrict__ qi, int start_pos, float base, float eps, const int32_t* __restrict__ d_pos) {
    const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    if (d_pos) start_pos = d_pos[0];
    __shared__ float red[4], sv[128];
    const float v = qraw[(size_t)m * 512 + h * 128 + d];
    const float inv = rsqrtf(ix_block_sum128(v * v, red) / 128.0f + eps);
    sv[d] = v * inv * qn[d];
    __syncthreads();
    qi[(size_t)m * 512 + h * 128 + d] = ix_rope(sv, d, start_pos + m, base);
}
__global__ void __launch_bounds__(128) ix_k_pool_kernel(const float* __restrict__ kraw, const float* __restrict__ kn, float* __restrict__ pooled, int g0, float base, float eps) {
    const int b = blockIdx.x, d = threadIdx.x, g = g0 + b;
    __shared__ float red[4], sv[128];
    float v = 0.f;
    #pragma unroll
    for (int j = 0; j < IX_B; ++j) v += kraw[(size_t)(b * IX_B + j) * 128 + d];
    v *= (1.0f / IX_B);
    const float inv = rsqrtf(ix_block_sum128(v * v, red) / 128.0f + eps);
    sv[d] = v * inv * kn[d];
    __syncthreads();
    pooled[(size_t)g * 128 + d] = ix_rope(sv, d, g * IX_B, base);
}
// 点数 (テンソルコア版): 64 query x 64 ブロック、4 warp (各 16 query x 64 ブロック)。q と k を FP16 にして m16n8k16 (FP32 累積)
__global__ void __launch_bounds__(128) ix_score_mma_kernel(const float* __restrict__ qi, const float* __restrict__ pooled, float* __restrict__ S, int M, int start_pos, int Gs) {
    __shared__ __align__(16) __half qs[64][136];
    __shared__ __align__(16) __half ks[64][136];
    const int gt = blockIdx.x * 64, mt = blockIdx.y * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mlast = min(mt + 63, M - 1);
    if (gt >= (start_pos + mlast + 1) / IX_B) return;
    float tot[8][4] = {};
    for (int h = 0; h < IX_H; ++h) {
        __syncthreads();
        for (int i = tid; i < 64 * 64; i += 128) {
            const int r = i >> 6, c = (i & 63) * 2;
            float2 qv = (mt + r < M) ? *reinterpret_cast<const float2*>(qi + (size_t)(mt + r) * 512 + h * 128 + c) : make_float2(0.f, 0.f);
            float2 kv = (gt + r < Gs) ? *reinterpret_cast<const float2*>(pooled + (size_t)(gt + r) * 128 + c) : make_float2(0.f, 0.f);
            *reinterpret_cast<__half2*>(&qs[r][c]) = __floats2half2_rn(qv.x, qv.y);
            *reinterpret_cast<__half2*>(&ks[r][c]) = __floats2half2_rn(kv.x, kv.y);
        }
        __syncthreads();
        float acc[8][4] = {};
        const int qr = warp * 16;
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&qs[qr + g][kk + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&qs[qr + g + 8][kk + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&qs[qr + g][kk + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&qs[qr + g + 8][kk + 2 * t + 8]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&ks[nt * 8 + g][kk + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&ks[nt * 8 + g][kk + 2 * t + 8]);
                fa_mma(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) tot[nt][e] += fmaxf(acc[nt][e], 0.f);
    }
    const float sc = rsqrtf(128.0f);
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int m = mt + warp * 16 + g + hr * 8;
        if (m >= M) continue;
        const int cg = (start_pos + m + 1) / IX_B;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int gg = gt + nt * 8 + 2 * t + e;
                if (gg < Gs) S[(size_t)m * Gs + gg] = (gg < cg) ? tot[nt][hr * 2 + e] * sc : -INFINITY;
            }
    }
}
// 点数: 64 query x 64 ブロックのタイル、256 スレッド (各 4x4)。head ごとに smem へ載せて FP32 で内積
__global__ void __launch_bounds__(256) ix_score_kernel(const float* __restrict__ qi, const float* __restrict__ pooled, float* __restrict__ S, int M, int start_pos, int Gs) {
    extern __shared__ float ixs[];
    float* qs = ixs;              // [64][129]
    float* ks = ixs + 64 * 129;   // [64][129]
    const int gt = blockIdx.x * 64, mt = blockIdx.y * 64, tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int mlast = min(mt + 63, M - 1);
    if (gt >= (start_pos + mlast + 1) / IX_B) return;   // このタイルのどの query にも見えないブロック
    float tot[4][4] = {};
    for (int h = 0; h < IX_H; ++h) {
        for (int i = tid; i < 64 * 128; i += 256) {
            const int r = i >> 7, c = i & 127;
            qs[r * 129 + c] = (mt + r < M) ? qi[(size_t)(mt + r) * 512 + h * 128 + c] : 0.f;
            ks[r * 129 + c] = (gt + r < Gs) ? pooled[(size_t)(gt + r) * 128 + c] : 0.f;
        }
        __syncthreads();
        float a[4][4] = {};
        for (int c = 0; c < 128; ++c) {
            float qv[4], kv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { qv[i] = qs[(ty + 16 * i) * 129 + c]; kv[i] = ks[(tx + 16 * i) * 129 + c]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) a[i][j] = fmaf(qv[i], kv[j], a[i][j]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) tot[i][j] += fmaxf(a[i][j], 0.f);
        __syncthreads();
    }
    const float sc = rsqrtf(128.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = mt + ty + 16 * i;
        if (m >= M) continue;
        const int cg = (start_pos + m + 1) / IX_B;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int g = gt + tx + 16 * j;
            if (g < Gs) S[(size_t)m * Gs + g] = (g < cg) ? tot[i][j] * sc : -INFINITY;
        }
    }
}
__device__ __forceinline__ uint32_t ix_key(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ int ix_scan256(int v, int* sh, int& total) {  // 256 スレッドの排他的累積和
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    int pre = 0; total = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { if (i < w) pre += sh[i]; total += sh[i]; }
    __syncthreads();
    return pre + x - v;
}
// top-k: 1 ブロック = 1 query。基数選択で k 番目の点数を求め、番号順に詰めて書く (同点は小さい番号から)
__global__ void __launch_bounds__(256) ix_topk_kernel(const float* __restrict__ S, int Gs, uint16_t* __restrict__ sel, int start_pos, const int32_t* __restrict__ d_pos) {
    const int m = blockIdx.x, p = (d_pos ? d_pos[0] : start_pos) + m, cg = (p + 1) / IX_B, rem = (p + 1) % IX_B, tid = threadIdx.x;
    uint16_t* out = sel + (size_t)m * QSA_W;
    if (cg <= IX_GW) { for (int i = tid; i <= p; i += 256) out[i] = (uint16_t)i; return; }
    const int k = IX_GW;
    const float* row = S + (size_t)m * Gs;
    __shared__ int hist[256], sh[8], s_digit, s_kk;
    uint32_t prefix = 0, mask = 0; int kk = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int g = tid; g < cg; g += 256) { uint32_t key = ix_key(row[g]); if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1); }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, d = 255;
            for (; d > 0; --d) { if (cum + hist[d] >= kk) break; cum += hist[d]; }
            s_digit = d; s_kk = kk - cum;
        }
        __syncthreads();
        prefix |= (uint32_t)s_digit << shift; mask |= 255u << shift; kk = s_kk;
        __syncthreads();
    }
    const uint32_t T = prefix;   // k 番目の点数のキー。T と同じ点数のものは kk 個だけ取る
    int base = 0, eqtaken = 0;
    for (int c0 = 0; c0 < cg; c0 += 256) {
        const int g = c0 + tid;
        const uint32_t key = (g < cg) ? ix_key(row[g]) : 0u;
        const int gt = (g < cg) && key > T, eq = (g < cg) && key == T;
        int teq, ttake;
        const int eq_ex = ix_scan256(eq, sh, teq);
        const int take = gt || (eq && eqtaken + eq_ex < kk);
        const int pos_ex = ix_scan256(take, sh, ttake);
        if (take) {
            #pragma unroll
            for (int j = 0; j < IX_B; ++j) out[(base + pos_ex) * IX_B + j] = (uint16_t)(g * IX_B + j);
        }
        base += ttake; eqtaken += teq;
    }
    if (tid < rem) out[k * IX_B + tid] = (uint16_t)(cg * IX_B + tid);
}
static float* qsa_dec_pooled_ptr(QsaDecodeState* s, int ai);
static float* g_ix_S = nullptr; static int g_ix_Gs = 0;
static float *g_ix_qraw = nullptr, *g_ix_kraw = nullptr, *g_ix_qi = nullptr, *g_ix_pooled = nullptr;
static void ix_debug(int ai, const void* wq, const void* wk, const float* qn, const float* kn, const float* x, int M, int start_pos, cudaStream_t st, const float* pooled);
void qsa_indexer_prefill(void* cublas, int ai, const void* wq, const void* wk, const float* qn, const float* kn, const float* x, int M, int start_pos, int max_ctx, float base, float eps, cudaStream_t st, float* union_base, QsaDecodeState* dec) {
    // dec (生成の QSA): 履歴はエンジンの状態が持つ。途中のブロックから始まる読みでも射影と履歴の更新は行い、選択だけを作らない
    g_ix_ready = false;
    if ((start_pos % IX_B != 0 && !dec) || M > 2048 || M < 1) {   // 途中のブロックから始まる読みは未対応 (dense のまま)
        if (qsa_pathlog()) { fprintf(qsa_pathlog(), "IX ai=%d start=%d M=%d mod4=%d skip=%s\n", ai, start_pos, M, start_pos % 4, start_pos % IX_B ? "start_not_mult4" : "M_range"); fflush(qsa_pathlog()); }
        return;
    }
    if (qsa_pathlog()) { fprintf(qsa_pathlog(), "IX ai=%d start=%d M=%d mod4=%d run\n", ai, start_pos, M, start_pos % 4); fflush(qsa_pathlog()); }
    const int gmax = max_ctx / IX_B;
    // 点数表の行数 (PIPE2_QSA_IXROWS、64 の倍数、既定 512。2048 = 以前の版で、点数表は 512 の 4 倍)
    static const int SR = [] { int v = std::getenv("PIPE2_QSA_IXROWS") ? atoi(std::getenv("PIPE2_QSA_IXROWS")) : 512; return (v >= 64 && v <= 2048 && v % 64 == 0) ? v : 512; }();
    if (!dec && !g_ix_pooled) qsa_malloc((void**)&g_ix_pooled, (size_t)10 * gmax * 128 * 4, "ix_pooled");   // 会話の履歴 (層をまたいで残る) は常に自分で確保
    static bool ix_inited = false;
    if (!ix_inited) {
        ix_inited = true;
        cudaFuncSetAttribute(ix_score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 64 * 129 * 4);
        double invf[32]; for (int i = 0; i < 32; ++i) invf[i] = pow((double)base, -(double)(2 * i) / 64.0);
        cudaMemcpyToSymbol(c_ix_invf, invf, sizeof(invf));
    }
    // 一時領域: union_base があり収まれば union の 104 MiB から (試作、PIPE2_QSA_UNION=1)。それ以外は従来どおり別に確保。
    // g_ix_* は呼び出しごとに付け替える (エンジンの作り直しで古いアドレスを残さない)。読む側は同じ呼び出しが立てた g_ix_ready のときだけ
    static float *own_qraw = nullptr, *own_kraw = nullptr, *own_qi = nullptr, *own_S = nullptr; static uint16_t* own_sel = nullptr; static __nv_bfloat16* own_xb = nullptr;
    const pipe2::QsaLayout lay = pipe2::qsa_union_layout(SR, gmax, QSA_W);
    const bool in_union = union_base && lay.fits;
    __nv_bfloat16* xb;
    if (in_union) {
        uint8_t* u = reinterpret_cast<uint8_t*>(union_base + pipe2::kQsaUnionBegin);
        g_ix_S = reinterpret_cast<float*>(u + lay.S); g_ix_sel = reinterpret_cast<uint16_t*>(u + lay.sel); xb = reinterpret_cast<__nv_bfloat16*>(u + lay.xb);
        g_ix_qraw = reinterpret_cast<float*>(u + lay.qraw); g_ix_qi = reinterpret_cast<float*>(u + lay.qi); g_ix_kraw = reinterpret_cast<float*>(u + lay.kraw);
    } else {
        if (!own_qraw) {
            qsa_malloc((void**)&own_qraw, (size_t)2048 * 512 * 4, "ix_qraw"); qsa_malloc((void**)&own_kraw, (size_t)2048 * 128 * 4, "ix_kraw"); qsa_malloc((void**)&own_qi, (size_t)2048 * 512 * 4, "ix_qi");
            qsa_malloc((void**)&own_S, (size_t)SR * gmax * 4, "ix_S"); qsa_malloc((void**)&own_sel, (size_t)2048 * QSA_W * 2, "ix_sel"); qsa_malloc((void**)&own_xb, (size_t)2048 * 2048 * 2, "ix_xbf16");
        }
        g_ix_S = own_S; g_ix_sel = own_sel; xb = own_xb; g_ix_qraw = own_qraw; g_ix_qi = own_qi; g_ix_kraw = own_kraw;
    }
    static int told = -1;
    if (union_base && told != (int)in_union) { told = in_union; printf("[Pipe2] QSA temp buffers: %s (%.1f MiB, cap %.1f MiB)\n", in_union ? "union (from 104 MiB)" : "own (does not fit)", lay.total / 1048576.0, pipe2::kQsaUnionCap / 1048576.0); fflush(stdout); }
    static const int slow = std::getenv("PIPE2_QSA_IXSLOW") ? atoi(std::getenv("PIPE2_QSA_IXSLOW")) : 0;  // 照合用: 1 = 射影と点数を FP32 の素朴な版で
    float* pooled = dec ? qsa_dec_pooled_ptr(dec, ai) : g_ix_pooled + (size_t)ai * gmax * 128;
    if (slow || !cublas) {
        launch_gemm_bf16_batched((const __nv_bfloat16*)wq, x, g_ix_qraw, M, 512, 2048, st);
        launch_gemm_bf16_batched((const __nv_bfloat16*)wk, x, g_ix_kraw, M, 128, 2048, st);
    } else {
        const size_t n = (size_t)M * 2048;
        ix_f32_to_bf16_kernel<<<(unsigned)((n / 4 + 255) / 256), 256, 0, st>>>(x, xb, n);
        cublasHandle_t hb = (cublasHandle_t)cublas; cublasSetStream(hb, st);
        const float one = 1.f, zero = 0.f;
        cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, 512, M, 2048, &one, wq, CUDA_R_16BF, 2048, xb, CUDA_R_16BF, 2048, &zero, g_ix_qraw, CUDA_R_32F, 512, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const cublasStatus_t ks = cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, 128, M, 2048, &one, wk, CUDA_R_16BF, 2048, xb, CUDA_R_16BF, 2048, &zero, g_ix_kraw, CUDA_R_32F, 128, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (ks != CUBLAS_STATUS_SUCCESS && dec) qsa_dec_set_error(dec);
    }
    if (dec) {
        qsa_dec_history_prefill(dec, ai, g_ix_kraw, kn, M, start_pos, eps, st);
        if (start_pos % IX_B != 0) return;   // 選択は作らない (この読みは密)
    }
    ix_q_prep_kernel<<<dim3(IX_H, M), 128, 0, st>>>(g_ix_qraw, qn, g_ix_qi, start_pos, base, eps, nullptr);
    const int ng = M / IX_B;
    if (ng > 0 && !dec) ix_k_pool_kernel<<<ng, 128, 0, st>>>(g_ix_kraw, kn, pooled, start_pos / IX_B, base, eps);
    const int Gs = (start_pos + M) / IX_B;
    g_ix_Gs = Gs;
    for (int r0 = 0; r0 < M; r0 += SR) {   // SR 行ずつ: 点数をつけて top-k を確定してから、同じ点数表を次の行に使う
        const int rm = std::min(SR, M - r0), sp = start_pos + r0;
        const float* qrow = g_ix_qi + (size_t)r0 * 512;
        if (Gs > IX_GW && (sp + rm) / IX_B > IX_GW) {
            if (slow) ix_score_kernel<<<dim3((Gs + 63) / 64, (rm + 63) / 64), 256, 2 * 64 * 129 * 4, st>>>(qrow, pooled, g_ix_S, rm, sp, Gs);
            else ix_score_mma_kernel<<<dim3((Gs + 63) / 64, (rm + 63) / 64), 128, 0, st>>>(qrow, pooled, g_ix_S, rm, sp, Gs);
        }
        ix_topk_kernel<<<rm, 256, 0, st>>>(g_ix_S, Gs, g_ix_sel + (size_t)r0 * QSA_W, sp, nullptr);
    }
    g_ix_ready = true;
    ix_debug(ai, wq, wk, qn, kn, x, M, start_pos, st, pooled);
}
// 照合用の書き出し (PIPE2_QSA_IXDUMP=フォルダ): 指定層 (PIPE2_QSA_IXLAYER、既定 0) の入力・射影・選択をチャンクごとに追記
static void ix_debug(int ai, const void* wq, const void* wk, const float* qn, const float* kn, const float* x, int M, int start_pos, cudaStream_t st, const float* pooled) {
    static const char* dir = std::getenv("PIPE2_QSA_IXDUMP");
    static const int lay = std::getenv("PIPE2_QSA_IXLAYER") ? atoi(std::getenv("PIPE2_QSA_IXLAYER")) : 0;
    static int last_start = -1;
    if (!dir || ai != lay || start_pos <= last_start) return;   // 最初の読み 1 回分だけ
    last_start = start_pos;
    cudaStreamSynchronize(st);
    auto app = [&](const char* name, const void* d, size_t bytes) {
        std::vector<char> h(bytes); cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost);
        std::string pth = std::string(dir) + "/" + name; FILE* f = fopen(pth.c_str(), "ab"); fwrite(h.data(), 1, bytes, f); fclose(f);
    };
    if (start_pos == 0) {
        for (const char* n : {"wq.bin", "wk.bin", "qn.bin", "kn.bin", "x.bin", "qraw.bin", "kraw.bin", "sel.bin", "qi.bin", "S.bin", "pooled.bin"}) { std::string pth = std::string(dir) + "/" + n; remove(pth.c_str()); }
        app("wq.bin", wq, (size_t)512 * 2048 * 2); app("wk.bin", wk, (size_t)128 * 2048 * 2); app("qn.bin", qn, 512); app("kn.bin", kn, 512);
    }
    app("x.bin", x, (size_t)M * 2048 * 4); app("qraw.bin", g_ix_qraw, (size_t)M * 512 * 4); app("kraw.bin", g_ix_kraw, (size_t)M * 128 * 4);
    app("sel.bin", g_ix_sel, (size_t)M * QSA_W * 2);
    app("qi.bin", g_ix_qi, (size_t)M * 512 * 4);
    {   // 点数の抜き取り: 位置が 101 の倍数、2,048〜2,063、末尾 8 行
        const int Gs = g_ix_Gs; std::vector<float> row(Gs > 0 ? Gs : 1);
        std::string pth = std::string(dir) + "/S.bin"; FILE* f = fopen(pth.c_str(), "ab");
        for (int m = 0; m < M && Gs > 512; ++m) {
            const int p = start_pos + m;
            if (!(p % 101 == 0 || (p >= 2048 && p < 2064) || m >= M - 8)) continue;
            if (!std::getenv("PIPE2_QSA_IXROWS") || atoi(std::getenv("PIPE2_QSA_IXROWS")) != 2048) break;   // 行を分けると点数表は最後の行群だけ
            cudaMemcpy(row.data(), g_ix_S + (size_t)m * Gs, (size_t)Gs * 4, cudaMemcpyDeviceToHost);
            int hdr[2] = {p, Gs}; fwrite(hdr, 4, 2, f); fwrite(row.data(), 4, Gs, f);
        }
        fclose(f);
    }
    fprintf(stderr, "[QSA-IX] dumped layer %d rows %d-%d\n", ai, start_pos, start_pos + M - 1);
    if (M / IX_B > 0) app("pooled.bin", pooled + (size_t)(start_pos / IX_B) * 128, (size_t)(M / IX_B) * 128 * 4);
}
static int qsa_mode() { static const int v = std::getenv("PIPE2_QSA_MODE") ? atoi(std::getenv("PIPE2_QSA_MODE")) : 0; return v; }
// ext_sel: インデクサーが作った選択 (この起動の行から始まる)。nullptr ならファイルの選択を使う
static void qsa_replay(const __half* Qf, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* Of, float* lf, int cur_m, int abs0, cudaStream_t st, const uint16_t* ext_sel = nullptr) {
    static uint16_t* h_sel = nullptr; static uint16_t* d_sel = nullptr; static int* d_upos = nullptr; static uint16_t* d_umask = nullptr; static int* d_ucnt = nullptr;
    static int* d_run4 = nullptr; static unsigned long long* d_rstat = nullptr;
    static float* d_stats = nullptr; static int n_rows = 0; static int calls = 0;
    const int mode = ext_sel ? 1 : qsa_mode();
    if (!d_upos) {
        const size_t rowb = (size_t)QSA_W * 2;
        if (const char* path = std::getenv("PIPE2_QSA_REPLAY")) {
            FILE* f = fopen(path, "rb");
            if (!f) { fprintf(stderr, "[QSA] cannot open %s\n", path); exit(1); }
            const int L = std::getenv("PIPE2_QSA_LAYER") ? atoi(std::getenv("PIPE2_QSA_LAYER")) : 0;
            _fseeki64(f, 0, SEEK_END); n_rows = (int)(_ftelli64(f) / (10LL * (long long)rowb));
            cudaMallocHost(&h_sel, rowb * n_rows);
            _fseeki64(f, (long long)L * n_rows * rowb, SEEK_SET);
            size_t got = fread(h_sel, rowb, n_rows, f); fclose(f);
            fprintf(stderr, "[QSA] replay layer %d of %s: %zu rows, mode %d\n", L, path, got, mode);
        } else if (mode != 3 && !ext_sel) { fprintf(stderr, "[QSA] PIPE2_QSA_REPLAY is required\n"); exit(1); }
        qsa_malloc((void**)&d_sel, rowb * 1024, "replay_sel");
        qsa_malloc((void**)&d_upos, (size_t)128 * QSA_CAP * 4, "union_pos"); qsa_malloc((void**)&d_umask, (size_t)128 * QSA_CAP * 2, "union_mask"); qsa_malloc((void**)&d_ucnt, 128 * 4, "union_cnt");
        qsa_malloc((void**)&d_stats, 16, "stats");
        cudaFuncSetAttribute(qsa_union_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, QSA_CAP * 2);
        cudaFuncSetAttribute(gqa_qsa_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (64 * 256 + 2 * 32 * 256) * 2 + 64);
        cudaFuncSetAttribute(gqa_qsa8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, QSA8_SMEM);
        cudaFuncSetAttribute(gqa_qsa_kernel<4, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (64 * 256 + 2 * 32 * 256) * 2 + 64);
        cudaFuncSetAttribute(gqa_qsa_kernel<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (64 * 256 + 2 * 32 * 256) * 2 + 64);
        qsa_malloc((void**)&d_run4, (size_t)128 * QSA_CAP, "run4"); qsa_malloc((void**)&d_rstat, 16, "run4_stat"); cudaMemset(d_rstat, 0, 16);
    }
    static const bool run4 = std::getenv("PIPE2_QSA_RUN4") && atoi(std::getenv("PIPE2_QSA_RUN4"));
    static const bool rstat = std::getenv("PIPE2_QSA_RUNSTAT") != nullptr;
    const uint16_t* use_sel = ext_sel ? ext_sel : d_sel;
    if (mode != 3 && !ext_sel) {
        if (abs0 + cur_m > n_rows) { fprintf(stderr, "[QSA] position %d is beyond the dump (%d rows)\n", abs0 + cur_m, n_rows); exit(1); }
        cudaMemcpyAsync(d_sel, h_sel + (size_t)abs0 * QSA_W, (size_t)cur_m * QSA_W * 2, cudaMemcpyHostToDevice, st);
    }
    const int ng = (cur_m + QSA_G - 1) / QSA_G;
    const int P = abs0 + cur_m;
    qsa_union_kernel<<<ng, 256, ((P + 1) / 2) * 4, st>>>(use_sel, cur_m, abs0, mode, d_upos, d_umask, d_ucnt);
    if (run4 || rstat) qsa_run4_kernel<<<ng, 256, 0, st>>>(d_upos, d_ucnt, d_run4, rstat ? d_rstat : nullptr);
    static const bool gen = std::getenv("PIPE2_QSA_GEN") && atoi(std::getenv("PIPE2_QSA_GEN"));
    if (gen && mode != 3) { fprintf(stderr, "[QSA] PIPE2_QSA_GEN needs PIPE2_QSA_MODE=3\n"); exit(1); }
    static bool occ_done = false;
    if (!occ_done && std::getenv("PIPE2_QSA_OCC")) {
        occ_done = true;
        auto rep = [](const char* nm, const void* f, int thr, size_t dsm) { cudaFuncAttributes a; cudaFuncGetAttributes(&a, f); int nb = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, thr, dsm);
            fprintf(stderr, "[OCC] %-24s thr %d regs %d static smem %zu dyn smem %zu local %zu -> blocks/SM %d (warps/SM %d)\n", nm, thr, a.numRegs, a.sharedSizeBytes, dsm, a.localSizeBytes, nb, nb * thr / 32); };
        rep("gqa_qsa<4>", (const void*)gqa_qsa_kernel<4>, 128, (64 * 256 + 2 * 32 * 256) * 2 + 64);
        rep("gqa_qsa8", (const void*)gqa_qsa8_kernel, 256, QSA8_SMEM);
        rep("gqa_flash<true>", (const void*)gqa_flash_kernel<true>, 256, (size_t)((128 * 256 + 32 * 256 + 256 * 32) * 2));
        rep("gqa_flash<false>", (const void*)gqa_flash_kernel<false>, 256, (size_t)((128 * 256 + 32 * 256 + 256 * 32) * 2));
        int dev; cudaGetDevice(&dev); cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev);
        fprintf(stderr, "[OCC] SMs %d, grid at cur_m=2048: qsa %d blocks, flash %d blocks\n", pr.multiProcessorCount, 2 * ((2048 + 7) / 8), 2 * ((2048 + 15) / 16));
    }
    static const bool w8 = !(std::getenv("PIPE2_QSA_W8") && atoi(std::getenv("PIPE2_QSA_W8")) == 0);
    if (w8) gqa_qsa8_kernel<<<dim3(ng, 2), 256, QSA8_SMEM, st>>>(Qf, k_cache, v_cache, Of, lf, cur_m, d_upos, d_umask, d_ucnt);
    else if (gen) gqa_qsa_kernel<4, false, true><<<dim3(ng, 2), 128, (64 * 256 + 2 * 32 * 256) * 2 + 64, st>>>(Qf, k_cache, v_cache, Of, lf, cur_m, d_upos, d_umask, d_ucnt);
    else if (run4) gqa_qsa_kernel<4, true><<<dim3(ng, 2), 128, (64 * 256 + 2 * 32 * 256) * 2 + 64, st>>>(Qf, k_cache, v_cache, Of, lf, cur_m, d_upos, d_umask, d_ucnt, d_run4);
    else gqa_qsa_kernel<4><<<dim3(ng, 2), 128, (64 * 256 + 2 * 32 * 256) * 2 + 64, st>>>(Qf, k_cache, v_cache, Of, lf, cur_m, d_upos, d_umask, d_ucnt);
    if (rstat) { unsigned long long h[2]; cudaMemcpyAsync(h, d_rstat, 16, cudaMemcpyDeviceToHost, st); cudaStreamSynchronize(st);
        fprintf(stderr, "[QSA-RUN4] cumulative: %llu of %llu positions in 4-runs (%.1f%%)\n", h[0], h[1], 100.0 * h[0] / (h[1] ? h[1] : 1)); }
    static const bool chk = std::getenv("PIPE2_QSA_CHECK") != nullptr;
    if (chk && (calls % 20) < 2 && calls < 280) {  // 各チャンクの最初の Attention 層 (2 回の呼び出し) を照合
        cudaMemsetAsync(d_stats, 0, 16, st);
        qsa_ref_kernel<<<dim3(cur_m * 8, 2), 256, 0, st>>>(Qf, k_cache, v_cache, Of, lf, cur_m, abs0, use_sel, mode, d_stats);
        float hs[4]; cudaMemcpyAsync(hs, d_stats, 16, cudaMemcpyDeviceToHost, st); cudaStreamSynchronize(st);
        int un_max = 0; std::vector<int> hc(ng); cudaMemcpy(hc.data(), d_ucnt, ng * 4, cudaMemcpyDeviceToHost);
        long long un_sum = 0; for (int c : hc) { un_sum += c; un_max = std::max(un_max, c); }
        fprintf(stderr, "[QSA] pos %5d-%5d: rel-RMS %.2e max|d| %.3e nan %g | union avg %.0f max %d\n", abs0, abs0 + cur_m - 1,
                sqrtf(hs[0] / hs[1]), hs[2], hs[3], (double)un_sum / ng, un_max);
    }
    ++calls;
}
static int fa_exp_mode() { static const int v = std::getenv("PIPE2_FA_EXP") ? atoi(std::getenv("PIPE2_FA_EXP")) : 0; return v; }
static bool fa_prefill_on() {
    static const bool v = !(std::getenv("PIPE2_FA") && atoi(std::getenv("PIPE2_FA")) == 0);
    return v;
}

void launch_full_attn_prefill_tc(
    void* cublas_handle, __half* scratch_fp16,
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    int M, int start_pos, float rope_base, float eps, cudaStream_t stream) {
    if (M < 32 || !cublas_handle || !scratch_fp16) {
        if (qsa_pathlog()) { fprintf(qsa_pathlog(), "AT start=%d m=%d mod4=%d path=step reason=M_lt_32 ix_ready=%d\n", start_pos, M, start_pos % 4, (int)g_ix_ready); fflush(qsa_pathlog()); }
        g_ix_ready = false;   // this layer's selection is not used; do not leave it for another call
        launch_full_attn_batched_step(q_full, k_cur, v_cur, gate_out, q_norm_w, k_norm_w, k_cache, v_cache, attn_out, M, start_pos, rope_base, eps, stream);
        return;
    }
    qk_norm_rope_batched_kernel<<<dim3(18, M), 256, 0, stream>>>(q_full, k_cur, gate_out, q_norm_w, k_norm_w, M, start_pos, nullptr, rope_base, eps);
    kv_write_batched_kernel<<<dim3(2, M), 256, 0, stream>>>(k_cur, v_cur, k_cache, v_cache, M, start_pos, nullptr);

    if (fa_prefill_on()) {
        { static bool fs = false; if (!fs) { fs = true; if (const char* e = std::getenv("PIPE2_FA_FRAC")) { int v = atoi(e); cudaMemcpyToSymbol(g_fa_frac, &v, sizeof(int)); } } }
        // scratch: Q [2][1024*8][256] fp16 = 8MB, O [2][1024*8][256] f32 = 16MB, m/l 各 64KB
        uint8_t* fb = reinterpret_cast<uint8_t*>(scratch_fp16);
        __half* Qf = reinterpret_cast<__half*>(fb);
        float*  Of = reinterpret_cast<float*>(fb + 8 * 1024 * 1024);
        float*  mf = reinterpret_cast<float*>(fb + 24 * 1024 * 1024);
        float*  lf = reinterpret_cast<float*>(fb + 24 * 1024 * 1024 + 65536);
        const int fa_smem = (128 * 256 + 32 * 256 + 256 * 32) * 2; // 96KB
        static bool attr = false;
        static const bool full_tile = std::getenv("PIPE2_FA_FULL_TILE") != nullptr;
        if (!attr) {
            if (full_tile) cudaFuncSetAttribute(gqa_flash_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fa_smem);
            else cudaFuncSetAttribute(gqa_flash_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, fa_smem);
            attr = true;
        }
        const bool ix_sel = g_ix_ready; g_ix_ready = false;  // インデクサーの選択はこの層の 1 回だけ使う
        for (int m0 = 0; m0 < M; m0 += 1024) {
            int cur_m = M - m0; if (cur_m > 1024) cur_m = 1024;
            if (qsa_pathlog()) { const bool sp = ix_sel && (start_pos + m0 + cur_m) / IX_B > IX_GW;
                static const bool w8l = !(std::getenv("PIPE2_QSA_W8") && atoi(std::getenv("PIPE2_QSA_W8")) == 0);
                fprintf(qsa_pathlog(), "AT start=%d m=%d mod4=%d path=%s reason=%s\n", start_pos + m0, cur_m, (start_pos + m0) % 4,
                    sp ? (w8l ? "qsa8" : "qsa4") : "dense", sp ? "sparse" : (ix_sel ? "all_selected" : "no_indexer")); fflush(qsa_pathlog()); }
            int R = cur_m * 8;
            float* q_sub = q_full + (size_t)m0 * 8192;
            float* o_sub = attn_out + (size_t)m0 * 4096;
            for (int kh = 0; kh < 2; ++kh)
                gqa_tc_gather_q_init_kernel<<<R, 256, 0, stream>>>(q_sub, Qf + (size_t)kh * R * 256, Of + (size_t)kh * R * 256, mf + kh * R, lf + kh * R, cur_m, kh,
                    fa_exp_mode() ? 1.4426950408889634f / 16.0f : 1.0f / 16.0f);
            static const int fdg = std::getenv("PIPE2_FA_DIAG") ? atoi(std::getenv("PIPE2_FA_DIAG")) : 0;
            #define FAD(D) { static bool a = false; if (!a) { cudaFuncSetAttribute(gqa_flash_kernel<false, D>, cudaFuncAttributeMaxDynamicSharedMemorySize, fa_smem); a = true; } \
                gqa_flash_kernel<false, D><<<dim3((cur_m + 15) / 16, 2), 256, fa_smem, stream>>>(Qf, k_cache, v_cache, Of, lf, cur_m, start_pos + m0); }
            static const int f2 = std::getenv("PIPE2_FA2") ? atoi(std::getenv("PIPE2_FA2")) : 0;
            #define FA2(W, KT, MB) { const int sm2 = (W * 16 * 256 + 2 * KT * 256) * 2; static bool a = false; \
                if (!a) { cudaFuncSetAttribute(gqa_flash2_kernel<W, KT, MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm2); a = true; } \
                gqa_flash2_kernel<W, KT, MB><<<dim3((cur_m + 2 * W - 1) / (2 * W), 2), W * 32, sm2, stream>>>(Qf, k_cache, v_cache, Of, lf, cur_m, start_pos + m0); }
            if (ix_sel && (start_pos + m0 + cur_m) / IX_B > IX_GW) qsa_replay(Qf, k_cache, v_cache, Of, lf, cur_m, start_pos + m0, stream, g_ix_sel + (size_t)m0 * QSA_W); else
            if (!ix_sel && qsa_mode()) qsa_replay(Qf, k_cache, v_cache, Of, lf, cur_m, start_pos + m0, stream); else
            if (f2 == 1) FA2(4, 16, 2) else if (f2 == 2) FA2(4, 32, 1) else if (f2 == 3) FA2(8, 16, 1) else if (f2 == 4) FA2(2, 16, 4) else if (f2 == 5) FA2(4, 16, 3) else
            #undef FA2
            if (fa_exp_mode() == 1) FAD(16) else if (fa_exp_mode() == 2) FAD(32) else if (fdg == 15) FAD(15) else if (fdg == 9) FAD(9) else if (fdg == 1) FAD(1) else if (fdg == 2) FAD(2) else if (fdg == 4) FAD(4) else if (fdg == 6) FAD(6) else if (fdg == 7) FAD(7) else
            #undef FAD
            if (full_tile) gqa_flash_kernel<true><<<dim3((cur_m + 15) / 16, 2), 256, fa_smem, stream>>>(Qf, k_cache, v_cache, Of, lf, cur_m, start_pos + m0);
            else gqa_flash_kernel<false><<<dim3((cur_m + 15) / 16, 2), 256, fa_smem, stream>>>(Qf, k_cache, v_cache, Of, lf, cur_m, start_pos + m0);
            for (int kh = 0; kh < 2; ++kh)
                gqa_tc_scatter_o_kernel<<<R, 256, 0, stream>>>(Of + (size_t)kh * R * 256, lf + kh * R, o_sub, kh);
        }
        return;
    }
    constexpr int BK = 1024;
    uint8_t* base = reinterpret_cast<uint8_t*>(scratch_fp16);
    __half* Q_fp16 = reinterpret_cast<__half*>(base + 0);
    __half* K_fp16 = reinterpret_cast<__half*>(base + 2 * 1024 * 1024);
    __half* V_fp16 = reinterpret_cast<__half*>(base + 3 * 1024 * 1024);
    float*  S_f32  = reinterpret_cast<float*> (base + 4 * 1024 * 1024);
    __half* P_fp16 = reinterpret_cast<__half*>(base + 20 * 1024 * 1024);
    float*  O_f32  = reinterpret_cast<float*> (base + 28 * 1024 * 1024);
    float*  m_buf  = reinterpret_cast<float*> (base + 32 * 1024 * 1024);
    float*  l_buf  = reinterpret_cast<float*> (base + 33 * 1024 * 1024);

    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    const float one = 1.0f, zero = 0.0f;

    // 512 クエリ一括処理 (KV 読込 8x 削減! 48 MB スクラッチ内 33.1 MB 使用で追加 VRAM ゼロ!)
    for (int m0 = 0; m0 < M; m0 += 512) {
        int cur_m = M - m0;
        if (cur_m > 512) cur_m = 512;
        int R = cur_m * 8;
        int sub_start = start_pos + m0;
        int total_kv = sub_start + cur_m;
        float* q_sub = q_full + (size_t)m0 * 8192;
        float* o_sub = attn_out + (size_t)m0 * 4096;

        for (int kh = 0; kh < 2; ++kh) {
            gqa_tc_gather_q_init_kernel<<<R, 256, 0, stream>>>(q_sub, Q_fp16, O_f32, m_buf, l_buf, cur_m, kh, 1.0f / 16.0f);
            for (int t0 = 0; t0 < total_kv; t0 += BK) {
                int cur_bk = total_kv - t0;
                if (cur_bk > BK) cur_bk = BK;
                gqa_tc_gather_kv_kernel<<<(cur_bk + 7) >> 3, 256, 0, stream>>>(
                    k_cache, v_cache, reinterpret_cast<uint4*>(K_fp16), reinterpret_cast<uint4*>(V_fp16), t0, cur_bk, kh);
                cublasGemmEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N,
                    cur_bk, R, 256,
                    &one,
                    K_fp16, CUDA_R_16F, 256,
                    Q_fp16, CUDA_R_16F, 256,
                    &zero,
                    S_f32,  CUDA_R_32F, cur_bk,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                gqa_tc_online_softmax_kernel<<<R, 256, 0, stream>>>(S_f32, P_fp16, O_f32, m_buf, l_buf, cur_bk, t0, sub_start);
                cublasGemmEx(
                    h, CUBLAS_OP_N, CUBLAS_OP_N,
                    256, R, cur_bk,
                    &one,
                    V_fp16, CUDA_R_16F, 256,
                    P_fp16, CUDA_R_16F, cur_bk,
                    &one,
                    O_f32,  CUDA_R_32F, 256,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            gqa_tc_scatter_o_kernel<<<R, 256, 0, stream>>>(O_f32, l_buf, o_sub, kh);
        }
    }
}

// --- 12. Prefill 専用: GDN Chunked WY Tensor Core (C=64, 32-Head StridedBatched TF32 GEMM!) ---
__global__ void gdn_wy_prep_kernel(
    const float* __restrict__ qkv_conv, // [M, 8192]
    const float* __restrict__ ba,       // [M, 64]
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ Q_buf,          // [32, C, 128]
    float* __restrict__ K_buf,          // [32, C, 128]
    float* __restrict__ Q_g,            // [32, C, 128]
    float* __restrict__ K_g,            // [32, C, 128]
    float* __restrict__ K_end,          // [32, C, 128]
    float* __restrict__ V_b,            // [32, C, 128]
    float* __restrict__ G_cum,          // [32, C]
    float* __restrict__ beta_out,       // [32, C]
    int m0, int cur_c, float eps) {
    constexpr int D = 128;
    int vh = blockIdx.x; // 0..31
    int kh = vh & 15;
    int tid = threadIdx.x; // 0..127

    __shared__ float s_G[64], s_beta[64];
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int t = 0; t < cur_c; ++t) {
            const float* ba_t = ba + (size_t)(m0 + t) * 64;
            s_beta[t] = 1.0f / (1.0f + expf(-ba_t[vh]));
            float ab = ba_t[32 + vh] + ssm_dt[vh];
            float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
            acc_g += sp * ssm_a[vh];
            s_G[t] = acc_g;
            G_cum[vh * cur_c + t]    = acc_g;
            beta_out[vh * cur_c + t] = s_beta[t];
        }
    }
    __syncthreads();
    float G_last = s_G[cur_c - 1];

    for (int t = 0; t < cur_c; ++t) {
        const float* qc = qkv_conv + (size_t)(m0 + t) * 8192;
        float qv = qc[kh * D + tid];
        float kv = qc[2048 + kh * D + tid];
        float vv = qc[4096 + vh * D + tid];

        float q2 = qv * qv, k2 = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_down_sync(0xffffffff, q2, off);
            k2 += __shfl_down_sync(0xffffffff, k2, off);
        }
        __shared__ float wq[4], wk[4], inv_q, inv_k;
        if ((tid & 31) == 0) { wq[tid >> 5] = q2; wk[tid >> 5] = k2; }
        __syncthreads();
        if (tid == 0) {
            inv_q = rsqrtf(wq[0] + wq[1] + wq[2] + wq[3] + eps) * rsqrtf((float)D);
            inv_k = rsqrtf(wk[0] + wk[1] + wk[2] + wk[3] + eps);
        }
        __syncthreads();
        qv *= inv_q;
        kv *= inv_k;

        float gt = s_G[t];
        float bt = s_beta[t];
        float eg = expf(gt);
        float eg_end = expf(G_last - gt);
        size_t off = ((size_t)vh * cur_c + t) * D + tid;
        Q_buf[off] = qv;
        K_buf[off] = kv;
        Q_g[off]   = qv * eg;
        K_g[off]   = kv * (bt * eg);
        K_end[off] = kv * eg_end;
        V_b[off]   = vv * bt;
    }
}

__global__ void gdn_wy_invert_A_kernel(
    float* __restrict__ A_buf,          // [32, C, C] in: K@K^T, out: (I+M)^{-1}
    const float* __restrict__ G_cum,    // [32, C]
    const float* __restrict__ beta_in,  // [32, C]
    int cur_c) {
    int vh = blockIdx.x;
    int s  = threadIdx.x; // 0..63
    __shared__ float sM[64][64];
    __shared__ float sA[64][64];
    __shared__ float sG[64], sB[64];

    if (s < cur_c) {
        sG[s] = G_cum[vh * cur_c + s];
        sB[s] = beta_in[vh * cur_c + s];
    }
    __syncthreads();

    float* A_vh = A_buf + (size_t)vh * cur_c * cur_c;
    if (s < cur_c) {
        for (int t = 0; t < cur_c; ++t) {
            sM[t][s] = (t > s) ? (sB[t] * expf(sG[t] - sG[s]) * A_vh[t * cur_c + s]) : 0.0f;
            sA[t][s] = (t == s) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    for (int t = 1; t < cur_c; ++t) {
        float sum = 0.0f;
        if (s < t) {
            for (int r = s; r < t; ++r) sum += sM[t][r] * sA[r][s];
        }
        __syncthreads();
        if (s < t) sA[t][s] = -sum;
        __syncthreads();
    }

    if (s < cur_c) {
        for (int t = 0; t < cur_c; ++t) {
            A_vh[t * cur_c + s] = sA[t][s];
        }
    }
}

__global__ void gdn_wy_mask_P_and_scale_S_kernel(
    float* __restrict__ P_buf,          // [32, C, C]
    float* __restrict__ ssm_state,      // [32, 128, 128]
    const float* __restrict__ G_cum,    // [32, C]
    int cur_c) {
    int vh  = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Mask P_buf [C * C]
    int cc = cur_c * cur_c;
    if (idx < cc) {
        int t = idx / cur_c;
        int s = idx % cur_c;
        float* p = P_buf + (size_t)vh * cc + idx;
        if (t >= s) *p *= expf(G_cum[vh * cur_c + t] - G_cum[vh * cur_c + s]);
        else        *p = 0.0f;
    }
    // Scale ssm_state [128 * 128] by exp(G_last) (Note: done in separate pass? No, S_0 is STILL needed for O = Q_g @ S_0!)
    (void)ssm_state;
}

__global__ void gdn_wy_scale_S_kernel(float* __restrict__ ssm_state, const float* __restrict__ G_cum, int cur_c) {
    int vh = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128 * 128) return;
    float eg = expf(G_cum[vh * cur_c + (cur_c - 1)]);
    ssm_state[(size_t)vh * (128 * 128) + idx] *= eg;
}

__global__ void gdn_wy_norm_gate_kernel(
    const float* __restrict__ O_buf,    // [32, C, 128]
    const float* __restrict__ qkvz,     // [M, 12288] (z at +8192)
    const float* __restrict__ ssm_norm, // [128]
    float* __restrict__ out_normed,     // [M, 4096]
    int m0, int cur_c, float eps) {
    constexpr int D = 128;
    int vh  = blockIdx.x;
    int t   = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    float v = O_buf[((size_t)vh * cur_c + t) * D + tid];
    float v2 = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
    __shared__ float wn[4], inv_n;
    if ((tid & 31) == 0) wn[tid >> 5] = v2;
    __syncthreads();
    if (tid == 0) inv_n = rsqrtf((wn[0] + wn[1] + wn[2] + wn[3]) / (float)D + eps);
    __syncthreads();
    float z = qkvz[(size_t)(m0 + t) * 12288 + 8192 + vh * D + tid];
    float gate = 1.0f / (1.0f + expf(-z));
    out_normed[(size_t)(m0 + t) * 4096 + vh * D + tid] = v * inv_n * ssm_norm[tid] * gate;
}

void launch_gdn_prefill_wy_tc(
    void* cublas_handle, __half* scratch_fp16,
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* qkv_conv_scratch, float* out_normed,
    int M, float eps, cudaStream_t stream) {
    if (M < 32 || !cublas_handle || !scratch_fp16) {
        launch_gdn_batched_step(qkvz, ba, conv_w, ssm_dt, ssm_a, ssm_norm, conv_state, ssm_state, qkv_conv_scratch, out_normed, M, eps, stream);
        return;
    }
    gdn_conv_silu_batched_kernel<<<8192 / 256, 256, 0, stream>>>(qkvz, conv_w, conv_state, qkv_conv_scratch, M);

    constexpr int D = 128;
    constexpr int C_MAX = 64;
    uint8_t* base = reinterpret_cast<uint8_t*>(scratch_fp16);
    float* Q_buf  = reinterpret_cast<float*>(base + 0 * 1024 * 1024);
    float* K_buf  = reinterpret_cast<float*>(base + 1 * 1024 * 1024);
    float* Q_g    = reinterpret_cast<float*>(base + 2 * 1024 * 1024);
    float* K_g    = reinterpret_cast<float*>(base + 3 * 1024 * 1024);
    float* K_end  = reinterpret_cast<float*>(base + 4 * 1024 * 1024);
    float* V_b    = reinterpret_cast<float*>(base + 5 * 1024 * 1024);
    float* W_buf  = reinterpret_cast<float*>(base + 6 * 1024 * 1024);
    float* V_new  = reinterpret_cast<float*>(base + 7 * 1024 * 1024);
    float* O_buf  = reinterpret_cast<float*>(base + 8 * 1024 * 1024);
    float* A_buf  = reinterpret_cast<float*>(base + 9 * 1024 * 1024);
    float* P_buf  = reinterpret_cast<float*>(base + 10 * 1024 * 1024);
    float* G_cum  = reinterpret_cast<float*>(base + 11 * 1024 * 1024);
    float* beta_b = reinterpret_cast<float*>(base + 11 * 1024 * 1024 + 16384);

    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    const float one = 1.0f, zero = 0.0f, neg_one = -1.0f;

    for (int m0 = 0; m0 < M; m0 += C_MAX) {
        int cur_c = M - m0;
        if (cur_c > C_MAX) cur_c = C_MAX;
        long long sCD = (long long)cur_c * D;
        long long sCC = (long long)cur_c * cur_c;
        long long sDD = (long long)D * D;

        // 1. Prepare Q, K, Q_g, K_g, K_end, V_b, G_cum, beta
        gdn_wy_prep_kernel<<<32, 128, 0, stream>>>(
            qkv_conv_scratch, ba, ssm_dt, ssm_a,
            Q_buf, K_buf, Q_g, K_g, K_end, V_b, G_cum, beta_b, m0, cur_c, eps);

        // 2. A_buf = K @ K^T  -> invert (I + M)
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            cur_c, cur_c, D, &one,
            K_buf, CUDA_R_32F, D, sCD,
            K_buf, CUDA_R_32F, D, sCD,
            &zero,
            A_buf, CUDA_R_32F, cur_c, sCC,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        gdn_wy_invert_A_kernel<<<32, 64, 0, stream>>>(A_buf, G_cum, beta_b, cur_c);

        // 3. W = A @ K_g, V_new = A @ V_b
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N,
            D, cur_c, cur_c, &one,
            K_g,   CUDA_R_32F, D, sCD,
            A_buf, CUDA_R_32F, cur_c, sCC,
            &zero,
            W_buf, CUDA_R_32F, D, sCD,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N,
            D, cur_c, cur_c, &one,
            V_b,   CUDA_R_32F, D, sCD,
            A_buf, CUDA_R_32F, cur_c, sCC,
            &zero,
            V_new, CUDA_R_32F, D, sCD,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 4. V_new -= W @ S_0
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N,
            D, cur_c, D, &neg_one,
            ssm_state, CUDA_R_32F, D, sDD,
            W_buf,     CUDA_R_32F, D, sCD,
            &one,
            V_new,     CUDA_R_32F, D, sCD,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 5. P = tril(exp(G_t - G_s) * Q @ K^T)
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            cur_c, cur_c, D, &one,
            K_buf, CUDA_R_32F, D, sCD,
            Q_buf, CUDA_R_32F, D, sCD,
            &zero,
            P_buf, CUDA_R_32F, cur_c, sCC,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        gdn_wy_mask_P_and_scale_S_kernel<<<dim3((cur_c * cur_c + 255) / 256, 32), 256, 0, stream>>>(P_buf, ssm_state, G_cum, cur_c);

        // 6. O = Q_g @ S_0 + P @ V_new
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N,
            D, cur_c, D, &one,
            ssm_state, CUDA_R_32F, D, sDD,
            Q_g,       CUDA_R_32F, D, sCD,
            &zero,
            O_buf,     CUDA_R_32F, D, sCD,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N,
            D, cur_c, cur_c, &one,
            V_new, CUDA_R_32F, D, sCD,
            P_buf, CUDA_R_32F, cur_c, sCC,
            &one,
            O_buf, CUDA_R_32F, D, sCD,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 7. S_0 = exp(G_last) * S_0 + K_end^T @ V_new
        gdn_wy_scale_S_kernel<<<dim3((D * D + 255) / 256, 32), 256, 0, stream>>>(ssm_state, G_cum, cur_c);
        cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_N, CUBLAS_OP_T,
            D, D, cur_c, &one,
            V_new,     CUDA_R_32F, D, sCD,
            K_end,     CUDA_R_32F, D, sCD,
            &one,
            ssm_state, CUDA_R_32F, D, sDD,
            32, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 8. Final RMSNorm + Sigmoid Gate
        gdn_wy_norm_gate_kernel<<<dim3(32, cur_c), 128, 0, stream>>>(O_buf, qkvz, ssm_norm, out_normed, m0, cur_c, eps);
    }
}

// --- 13. ロード時 GPU Repack: BlockQ3H128 [n_exp, n_rows, n_blks] -> TileQ3H128_16 [n_exp, n_rows/16, n_blks] ---
__global__ void repack_q3h128_to_tile16_kernel(
    const BlockQ3H128* __restrict__ src,
    TileQ3H128_16*     __restrict__ dst,
    int n_exp, int n_rows, int n_blks) {
    int n_rt = n_rows >> 4;
    size_t total_tiles = (size_t)n_exp * n_rt * n_blks;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_tiles) return;

    int b  = (int)(tid % n_blks);
    size_t tmp = tid / n_blks;
    int rt = (int)(tmp % n_rt);
    int e  = (int)(tmp / n_rt);

    TileQ3H128_16* out = dst + tid;
    size_t src_base = ((size_t)e * n_rows + (size_t)rt * 16) * n_blks + b;
    for (int r = 0; r < 16; ++r) {
        const BlockQ3H128* blk = src + src_base + (size_t)r * n_blks;
        out->d_fp16[r] = blk->d_fp16;
        for (int i = 0; i < 32; ++i) out->lo2[r][i] = blk->lo2[i];
        for (int i = 0; i < 16; ++i) out->hi1[r][i] = blk->hi1[i];
    }
}

void launch_repack_q3h128_to_tile16(void* W_gpu, void* tmp_gpu, int n_exp, int n_rows, int n_blks, cudaStream_t stream) {
    size_t total_tiles = (size_t)n_exp * (n_rows >> 4) * n_blks;
    size_t bytes = total_tiles * sizeof(TileQ3H128_16);
    int blocks = (int)((total_tiles + 255) / 256);
    repack_q3h128_to_tile16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const BlockQ3H128*>(W_gpu),
        reinterpret_cast<TileQ3H128_16*>(tmp_gpu),
        n_exp, n_rows, n_blks);
    cudaMemcpyAsync(W_gpu, tmp_gpu, bytes, cudaMemcpyDeviceToDevice, stream);
}

// --- 12. TileQ4H64_16 SoA リパック & 16B コアレス uint4 GEMM / Dequant / Gather ---
__global__ void repack_q4h64_to_tile16_kernel(
    const BlockQ4H64* __restrict__ src,
    TileQ4H64_16*     __restrict__ dst,
    int n_exp, int n_rows, int n_blks) {
    int n_rt = n_rows >> 4;
    size_t total_tiles = (size_t)n_exp * n_rt * n_blks;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_tiles) return;

    int b  = (int)(tid % n_blks);
    size_t tmp = tid / n_blks;
    int rt = (int)(tmp % n_rt);
    int e  = (int)(tmp / n_rt);

    TileQ4H64_16* out = dst + tid;
    size_t src_base = ((size_t)e * n_rows + (size_t)rt * 16) * n_blks + b;
    for (int r = 0; r < 16; ++r) {
        const BlockQ4H64* blk = src + src_base + (size_t)r * n_blks;
        out->d_fp16[r] = blk->d_fp16;
        for (int i = 0; i < 32; ++i) out->qs[r][i] = blk->qs[i];
    }
}

bool nvf4_is_registered(const void* p);
void launch_repack_q4h64_to_tile16(void* W_gpu, void* tmp_gpu, int n_exp, int n_rows, int n_blks, cudaStream_t stream) {
    if (nvf4_is_registered(W_gpu)) return; // NVFP4 に置き換え済み (中身は NVFP4)
    size_t total_tiles = (size_t)n_exp * (n_rows >> 4) * n_blks;
    size_t bytes = total_tiles * sizeof(TileQ4H64_16);
    int blocks = (int)((total_tiles + 255) / 256);
    repack_q4h64_to_tile16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const BlockQ4H64*>(W_gpu),
        reinterpret_cast<TileQ4H64_16*>(tmp_gpu),
        n_exp, n_rows, n_blks);
    cudaMemcpyAsync(W_gpu, tmp_gpu, bytes, cudaMemcpyDeviceToDevice, stream);
}

static __device__ __forceinline__ __half2 dot_q4_u32_x8(uint32_t q4, uint4 xraw, __half2 s, uint32_t lut4_h) {
    const __half2* x2 = reinterpret_cast<const __half2*>(&xraw);
    s = __hfma2(q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h), x2[0], s);
    s = __hfma2(q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h), x2[1], s);
    s = __hfma2(q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h), x2[2], s);
    s = __hfma2(q4_byte_to_h2_shfl((q4 >> 24),         lut4_h), x2[3], s);
    return s;
}

template<int BM, int NWARPS, bool EXACT>
__global__ void gemm_q4h64_tile16_h16_kernel(
    const TileQ4H64_16* __restrict__ W,
    const __half*       __restrict__ X_h16,
    float*              __restrict__ Y,
    int M, int N, int K, float scale_out) {
    int rt     = blockIdx.x; // 0 .. N/16 - 1
    int m_base = blockIdx.y * BM;
    if ((rt << 4) >= N || m_base >= M) return;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r    = lane >> 1; // 0..15 (row in tile)
    int h    = lane & 1;  // 0..1 (half of 64-elem block = 32 elems = 16B)

    int n_blks = K >> 6;
    const TileQ4H64_16* row_tiles = W + (size_t)rt * n_blks;
    const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
    int k8_stride = K >> 3;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);

    #pragma unroll 2
    for (int b = warp; b < n_blks; b += NWARPS) {
        const TileQ4H64_16* tile = row_tiles + b;
        float d = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[r])));
        uint4 q16 = __ldg(reinterpret_cast<const uint4*>(tile->qs[r] + (h << 4)));
        int k8 = (b << 3) + (h << 2);

        // 4bit → half2 の変換は M によらないので 1 回だけ (旧: 行 m ごとに shfl 32 回をやり直していた)。hfma の順序は同じ
        __half2 wq[16];
        {
            const uint32_t qw[4] = {q16.x, q16.y, q16.z, q16.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wq[j * 4 + 0] = q4_byte_to_h2_shfl((qw[j]      ) & 0xFFu, lut4_h);
                wq[j * 4 + 1] = q4_byte_to_h2_shfl((qw[j] >>  8) & 0xFFu, lut4_h);
                wq[j * 4 + 2] = q4_byte_to_h2_shfl((qw[j] >> 16) & 0xFFu, lut4_h);
                wq[j * 4 + 3] = q4_byte_to_h2_shfl((qw[j] >> 24),         lut4_h);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            int gm = m_base + m;
            if (EXACT || gm < M) {
                const uint4* xm = X8 + (size_t)gm * k8_stride + k8;
                __half2 s = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 xr = __ldg(xm + j);
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr);
                    s = __hfma2(wq[j * 4 + 0], x2[0], s);
                    s = __hfma2(wq[j * 4 + 1], x2[1], s);
                    s = __hfma2(wq[j * 4 + 2], x2[2], s);
                    s = __hfma2(wq[j * 4 + 3], x2[3], s);
                }
                acc[m] += d * (__half2float(s.x) + __half2float(s.y));
            }
        }
    }

    __shared__ float s_part[NWARPS][BM][16];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        int gm = m_base + m;
        if (EXACT || gm < M) {
            float v = acc[m] + __shfl_xor_sync(0xffffffff, acc[m], 1);
            if (h == 0) s_part[warp][m][r] = v;
        }
    }
    __syncthreads();

    int total_out = BM * 16;
    for (int idx = tid; idx < total_out; idx += NWARPS * 32) {
        int m  = idx >> 4;
        int rr = idx & 15;
        int gm = m_base + m;
        if (EXACT || gm < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot += s_part[w][m][rr];
            Y[(size_t)gm * N + (rt << 4) + rr] = tot * scale_out;
        }
    }
}

// tensor core 版 (mma m16n8k16, FP32 累積)。1 warp = 1 タイル (16 行 x 64)、列 = トークン (最大 8)。
// k の並びは lane が連続 8 バイトを持つよう入れ替え (B も同じ並び): lane (g=lane>>2, t=lane&3) は行 g, g+8 の byte 8t..8t+7、
// step s で a0/a2 = byte 8t+2s / 8t+2s+1、b0/b1 = X[16t+4s .. +3]。M に関係なく同じ計算 (列ごとに独立) なので M=1 と検証が一致する。
template<int NWARPS, bool Pair=false, int FixedK=0, bool Table=false>
__global__ void __launch_bounds__(NWARPS * 32) gemm_q4h64_tile16_mma_kernel(
    const TileQ4H64_16* __restrict__ W, const __half* __restrict__ X_h16, float* __restrict__ Y,
    int M, int N, int K, float scale_out,
    const TileQ4H64_16* W2=nullptr, float* Y2=nullptr) {
    int rt = blockIdx.x, m_base = blockIdx.y * 8;
    // Two independent 512-row projections share X. Each CTA owns one 16-row tile.
    if constexpr (Pair) {
        if (rt >= 32) { rt -= 32; W = W2; Y = Y2; }
    }
    if constexpr (FixedK) K = FixedK;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    int n_blks = K >> 6;
    const TileQ4H64_16* row_tiles = W + (size_t)rt * n_blks;
    int col = m_base + g;
    bool has_col = col < M;
    const uint4* Xc = reinterpret_cast<const uint4*>(X_h16 + (size_t)(has_col ? col : 0) * K);
    __shared__ uint32_t pairs[Table ? 256 : 1];
    uint32_t lut4_h = 0;
    if constexpr (Table) {
        static_assert(NWARPS == 4);
        const int tid = threadIdx.x;
        pairs[tid] = __ldg(&g_q4_t_h2[tid]);
        pairs[tid+128] = __ldg(&g_q4_t_h2[tid+128]);
        __syncthreads();
    } else lut4_h = __ldg(&g_q4_t_h[lane & 15]);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f; // (g,2t) (g,2t+1) (g+8,2t) (g+8,2t+1)
    constexpr int unroll_k = FixedK ? 4 : 2;
    #pragma unroll unroll_k
    for (int b = warp; b < n_blks; b += NWARPS) {
        const TileQ4H64_16* tile = row_tiles + b;
        uint2 qa = __ldg(reinterpret_cast<const uint2*>(tile->qs[g] + (t << 3)));
        uint2 qb = __ldg(reinterpret_cast<const uint2*>(tile->qs[g + 8] + (t << 3)));
        float d0 = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[g])));
        float d1 = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[g + 8])));
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (has_col) { x0 = __ldg(Xc + (b << 3) + (t << 1)); x1 = __ldg(Xc + (b << 3) + (t << 1) + 1); }
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        const uint32_t qaw[2] = {qa.x, qa.y}, qbw[2] = {qb.x, qb.y};
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            uint32_t wa = qaw[s2 >> 1] >> ((s2 & 1) << 4), wb = qbw[s2 >> 1] >> ((s2 & 1) << 4);
            uint32_t a0, a1, a2, a3;
            if constexpr (Table) {
                a0 = pairs[wa & 255u]; a2 = pairs[(wa >> 8) & 255u];
                a1 = pairs[wb & 255u]; a3 = pairs[(wb >> 8) & 255u];
            } else {
                __half2 a0h = q4_byte_to_h2_shfl(wa & 0xFFu, lut4_h);
                __half2 a2h = q4_byte_to_h2_shfl((wa >> 8) & 0xFFu, lut4_h);
                __half2 a1h = q4_byte_to_h2_shfl(wb & 0xFFu, lut4_h);
                __half2 a3h = q4_byte_to_h2_shfl((wb >> 8) & 0xFFu, lut4_h);
                a0 = *reinterpret_cast<uint32_t*>(&a0h), a1 = *reinterpret_cast<uint32_t*>(&a1h);
                a2 = *reinterpret_cast<uint32_t*>(&a2h), a3 = *reinterpret_cast<uint32_t*>(&a3h);
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb[2 * s2]), "r"(xb[2 * s2 + 1]));
        }
        acc0 += d0 * c0; acc1 += d0 * c1; acc2 += d1 * c2; acc3 += d1 * c3;
    }
    __shared__ float s_part[NWARPS][16][8];
    s_part[warp][g][2 * t] = acc0; s_part[warp][g][2 * t + 1] = acc1;
    s_part[warp][g + 8][2 * t] = acc2; s_part[warp][g + 8][2 * t + 1] = acc3;
    __syncthreads();
    for (int idx = threadIdx.x; idx < 128; idx += NWARPS * 32) {
        int rr = idx >> 3, cc = idx & 7, gm = m_base + cc;
        if (gm < M) {
            float tot = 0.f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot += s_part[w][rr][cc];
            Y[(size_t)gm * N + (rt << 4) + rr] = tot * scale_out;
        }
    }
}

// M=1: every MMA column may use the same input. Only column zero
// (lane 4*g, fragments c0/c2) is scaled, reduced and written.
template<bool Table>
__device__ __forceinline__ uint32_t unpack_m1(unsigned byte,unsigned lut,const unsigned* pairs) {
    if constexpr(Table) return pairs[byte];
    unsigned lo=__shfl_sync(0xffffffffu,lut,byte&15);
    unsigned hi=__shfl_sync(0xffffffffu,lut,byte>>4);
    return lo|(hi<<16);
}
template<bool Table>
__device__ __forceinline__ void single_block_mma(const TileQ4H64_16* tiles,
        const uint4* x,int b,int g,int t,unsigned lut4_h,const unsigned* pairs,
        float& upper,float& lower) {
    const auto* tile=tiles+b;
    uint2 qa=__ldg(reinterpret_cast<const uint2*>(tile->qs[g]+8*t));
    uint2 qb=__ldg(reinterpret_cast<const uint2*>(tile->qs[g+8]+8*t));
    float d0=__half2float(__ushort_as_half(__ldg(&tile->d_fp16[g])));
    float d1=__half2float(__ushort_as_half(__ldg(&tile->d_fp16[g+8])));
    uint4 x0=__ldg(x+8*b+2*t), x1=__ldg(x+8*b+2*t+1);
    const uint32_t xb[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
    const uint32_t qaw[2]={qa.x,qa.y},qbw[2]={qb.x,qb.y};
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
        uint32_t wa = qaw[s2 >> 1] >> ((s2 & 1) << 4), wb = qbw[s2 >> 1] >> ((s2 & 1) << 4);
        uint32_t a0=unpack_m1<Table>(wa&255u,lut4_h,pairs);
        uint32_t a2=unpack_m1<Table>((wa>>8)&255u,lut4_h,pairs);
        uint32_t a1=unpack_m1<Table>(wb&255u,lut4_h,pairs);
        uint32_t a3=unpack_m1<Table>((wb>>8)&255u,lut4_h,pairs);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb[2 * s2]), "r"(xb[2 * s2 + 1]));
    }
    upper+=d0*c0;
    lower+=d1*c2;
}

template<int NW,int K,bool Table,bool Pair=false>
__global__ void __launch_bounds__(NW*32) tile16_single_mma(
        const TileQ4H64_16* __restrict__ W, const __half* __restrict__ X,
        float* __restrict__ Y,float scale,
        const TileQ4H64_16* W2=nullptr,float* Y2=nullptr) {
    int rt=blockIdx.x;
    if constexpr(Pair) {
        static_assert(K==2048 && NW==8);
        if(rt>=32) { rt-=32; W=W2; Y=Y2; }
    }
    static_assert(K%(64*NW)==0);
    constexpr int blocks=K/64;
    int tid=threadIdx.x,warp=tid/32,lane=tid&31,g=lane/4,t=lane&3;
    __shared__ unsigned pairs[Table?256:1];
    unsigned lut4_h=0;
    if constexpr(Table) {
        for(int i=tid;i<256;i+=NW*32) pairs[i]=__ldg(&g_q4_t_h2[i]);
        __syncthreads();
    } else lut4_h=__ldg(&g_q4_t_h[lane&15]);
    const auto* tiles=W+(size_t)rt*blocks;
    const auto* x=reinterpret_cast<const uint4*>(X);
    float upper=0.f,lower=0.f;
    #pragma unroll 2
    for(int b=warp;b<blocks;b+=NW) {
        single_block_mma<Table>(tiles,x,b,g,t,lut4_h,pairs,upper,lower);
    }
    __shared__ float partial[NW][16];
    if(t==0) {
        partial[warp][g]=upper;
        partial[warp][g+8]=lower;
    }
    __syncthreads();
    if(tid<16) {
        float sum=0.f;
        #pragma unroll
        for(int w=0;w<NW;w++) sum+=partial[w][tid];
        Y[rt*16+tid]=sum*scale;
    }
}
// M=1, N=12288, K=2048. Two 16-row tiles share a 256-entry LUT.
// Each warp owns two independent residues modulo four, preserving the
// original FP32 accumulation sequence and reduction order.
__global__ void __launch_bounds__(128) qkvz_12288_m1(
        const TileQ4H64_16* __restrict__ w,const __half* __restrict__ input,
        float* __restrict__ y,float scale) {
    __shared__ unsigned pairs[256];
    __shared__ float partial[2][4][16];
    int tid=threadIdx.x, row=tid>>6, parity=(tid>>5)&1;
    int g=(tid>>2)&7, t=tid&3;
    pairs[tid]=__ldg(&g_q4_t_h2[tid]);
    pairs[tid+128]=__ldg(&g_q4_t_h2[tid+128]);
    __syncthreads();
    const auto* tiles=w+(blockIdx.x*2+row)*32;
    const auto* x=reinterpret_cast<const uint4*>(input);
    float a=0.f,b=0.f,c=0.f,d=0.f;
    #pragma unroll 2
    for(int k=0;k<32;k+=4) {
        single_block_mma<true>(tiles,x,k+parity,g,t,0,pairs,a,b);
        single_block_mma<true>(tiles,x,k+parity+2,g,t,0,pairs,c,d);
    }
    if(t==0) {
        partial[row][parity][g]=a;
        partial[row][parity][g+8]=b;
        partial[row][parity+2][g]=c;
        partial[row][parity+2][g+8]=d;
    }
    __syncthreads();
    if(tid<32) {
        float sum=0.f;
        #pragma unroll
        for(int k=0;k<4;k++) sum+=partial[tid>>4][k][tid&15];
        y[blockIdx.x*32+tid]=sum*scale;
    }
}

template<bool Table>
static void single_mma_launch(const TileQ4H64_16* w,const __half* x,float* y,
                              int n,int k,float scale,cudaStream_t st) {
    if(n==512) tile16_single_mma<8,2048,Table><<<n/16,256,0,st>>>(w,x,y,scale);
    else if(k==512) tile16_single_mma<4,512,Table><<<n/16,128,0,st>>>(w,x,y,scale);
    else if(k==4096) tile16_single_mma<4,4096,Table><<<n/16,128,0,st>>>(w,x,y,scale);
    else tile16_single_mma<4,2048,Table><<<n/16,128,0,st>>>(w,x,y,scale);
}
template<int NWARPS>
static void launch_gemm_q4h64_tile16_h16_nw(const TileQ4H64_16* wptr, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    int n_rt = N >> 4;
    int th = NWARPS * 32;
    static const bool tc = !(std::getenv("PIPE2_TC_TILE") && atoi(std::getenv("PIPE2_TC_TILE")) == 0); // 既定オン (PIPE2_TC_TILE=0 で half2 版)。m1_ppl で KL 0.015・ppl 劣化なし
    if (tc) { gemm_q4h64_tile16_mma_kernel<NWARPS><<<dim3(n_rt, (M + 7) >> 3), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale); return; }
    if (M == 1)      gemm_q4h64_tile16_h16_kernel<1, NWARPS, true><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 2) gemm_q4h64_tile16_h16_kernel<2, NWARPS, true><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 3) gemm_q4h64_tile16_h16_kernel<3, NWARPS, true><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 4) gemm_q4h64_tile16_h16_kernel<4, NWARPS, true><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 5) gemm_q4h64_tile16_h16_kernel<5, NWARPS, true><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M == 8) gemm_q4h64_tile16_h16_kernel<8, NWARPS, true><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else if (M < 8)  gemm_q4h64_tile16_h16_kernel<8, NWARPS, false><<<dim3(n_rt, 1), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
    else             gemm_q4h64_tile16_h16_kernel<8, NWARPS, false><<<dim3(n_rt, (M + 7) >> 3), th, 0, stream>>>(wptr, X_h16, Y, M, N, K, scale);
}

void tile16_single_reference(const void* w,const __half* x,float* y,int n,int k,float scale,cudaStream_t st) {
    auto* p=static_cast<const TileQ4H64_16*>(w);
    if(n==512) launch_gemm_q4h64_tile16_h16_nw<8>(p,x,y,1,n,k,scale,st);
    else launch_gemm_q4h64_tile16_h16_nw<4>(p,x,y,1,n,k,scale,st);
}
static bool try_gemv_nvf4(const void* W, const __half* X, float* Y, int M, int N, int K, float scale, cudaStream_t stream);
static int tile16_mode() {
    static const int mode=[] {
        const char* v=std::getenv("PIPE2_TILE16_OPT");
        return v ? atoi(v) : 0;
    }();
    return mode;
}

static int single_policy() {
    static const int single=[] {
        const char* p=std::getenv("PIPE2_TILE16_SINGLE");
        const char* tc=std::getenv("PIPE2_TC_TILE");
        if(!p || (tc && !atoi(tc))) return 0;
        return !strcmp(p,"compact")?1:!strcmp(p,"table")?2:!strcmp(p,"auto")?3:!strcmp(p,"qkvz")?4:0;
    }();
    return single;
}

void launch_tile16_pair512(const void* A, const void* B, const __half* X, float* Ya, float* Yb, int M, int K, cudaStream_t stream) {
    static const bool compatible = (!std::getenv("PIPE2_TC_TILE") || atoi(std::getenv("PIPE2_TC_TILE")) != 0)
        && (!std::getenv("PIPE2_NW_SMALL") || atoi(std::getenv("PIPE2_NW_SMALL")) != 16);
    if (M==1 && K==2048 && compatible && single_policy()>=3 &&
        !nvf4_is_registered(A) && !nvf4_is_registered(B)) {
        tile16_single_mma<8,2048,true,true><<<64,256,0,stream>>>(
            static_cast<const TileQ4H64_16*>(A),X,Ya,1.f,static_cast<const TileQ4H64_16*>(B),Yb);
        return;
    }
    if (tile16_mode() && compatible && M>=2 && M<=8 && K==2048 &&
        !nvf4_is_registered(A) && !nvf4_is_registered(B)) {
        gemm_q4h64_tile16_mma_kernel<8,true,2048><<<64,256,0,stream>>>(
            static_cast<const TileQ4H64_16*>(A), X, Ya, M, 512, K, 1.f,
            static_cast<const TileQ4H64_16*>(B), Yb);
        return;
    }
    launch_gemm_q4h64_tile16_h16(A,X,Ya,M,512,K,1.f,stream);
    launch_gemm_q4h64_tile16_h16(B,X,Yb,M,512,K,1.f,stream);
}

void launch_gemm_q4h64_tile16_h16(const void* W_tile, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    if (try_gemv_nvf4(W_tile, X_h16, Y, M, N, K, scale, stream)) return;
    const TileQ4H64_16* wptr = reinterpret_cast<const TileQ4H64_16*>(W_tile);
    static const bool fixed_tc = tile16_mode()==2 &&
        (!std::getenv("PIPE2_TC_TILE") || atoi(std::getenv("PIPE2_TC_TILE")) != 0);
    if (fixed_tc && M>=2 && M<=8 && N>1024 && N%16==0 && (K==2048 || K==4096)) {
        static const int table=[] {
            const char* v=std::getenv("PIPE2_TILE16_PAIRS");
            int mode=v && !strcmp(v,"all") ? 2 : v && !strcmp(v,"head") ? 1 :
                     v && !strcmp(v,"layer") ? 3 : 0;
            if(mode) fprintf(stderr,"[Tile16] pairs=%d\n",mode);
            return mode;
        }();
        // Restrict the layer experiment to attention Q and QKVZ shapes.
        const bool layer = N==8192 || N==12288;
        if (K==2048 && (table==2 || (table==1 && N>=65536) || (table==3 && layer)))
            gemm_q4h64_tile16_mma_kernel<4,false,2048,true><<<N/16,128,0,stream>>>(wptr,X_h16,Y,M,N,K,scale);
        else if (K==2048) gemm_q4h64_tile16_mma_kernel<4,false,2048><<<N/16,128,0,stream>>>(wptr,X_h16,Y,M,N,K,scale);
        else gemm_q4h64_tile16_mma_kernel<4,false,4096><<<N/16,128,0,stream>>>(wptr,X_h16,Y,M,N,K,scale);
        return;
    }
    static const int nw_small = std::getenv("PIPE2_NW_SMALL") ? atoi(std::getenv("PIPE2_NW_SMALL")) : 8; // 16 は M=1 速度が変わらず、サーバー測定でコード/難問が下がったので既定は 8
    // N が小さいとブロック数が SM 数 (36) に届かないので、1 ブロックの warp を増やして読み込みの並行数を稼ぐ
    const int single=single_policy();
    if(M==1 && single>=3) {
        if(single==4 && N==12288 && K==2048) {
            qkvz_12288_m1<<<384,128,0,stream>>>(wptr,X_h16,Y,scale);
            return;
        }
        if((N==512 && K==2048 && nw_small!=16) || (N==2048 && K==4096)) {
            single_mma_launch<true>(wptr,X_h16,Y,N,K,scale,stream);
            return;
        }
        if(N==2048 && K==512) {
            single_mma_launch<false>(wptr,X_h16,Y,N,K,scale,stream);
            return;
        }
        // Keep generic MMA for the vocabulary head, Q and unknown shapes.
    }
    if((single==1 || single==2) && M==1 && N%16==0 &&
       ((N==512 && K==2048 && nw_small!=16) ||
        (N>1024 && (K==512 || K==2048 || K==4096)))) {
        if(single==1) single_mma_launch<false>(wptr,X_h16,Y,N,K,scale,stream);
        else single_mma_launch<true>(wptr,X_h16,Y,N,K,scale,stream);
        return;
    }
    if (N <= 1024 && K >= 512 && nw_small == 16) launch_gemm_q4h64_tile16_h16_nw<16>(wptr, X_h16, Y, M, N, K, scale, stream);
    else if (N <= 1024 && K >= 512) launch_gemm_q4h64_tile16_h16_nw<8>(wptr, X_h16, Y, M, N, K, scale, stream);
    else                       launch_gemm_q4h64_tile16_h16_nw<4>(wptr, X_h16, Y, M, N, K, scale, stream);
}

__global__ void dequant_q4h64_tile16_to_fp16_kernel(
    const TileQ4H64_16* __restrict__ W_tile,
    uint4*              __restrict__ W_fp16_8,
    int n_rt, int n_blks) {
    size_t tile_idx = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    size_t total_tiles = (size_t)n_rt * n_blks;
    if (tile_idx >= total_tiles) return;

    int lane = threadIdx.x & 31;
    int r    = lane >> 1; // 0..15
    int h    = lane & 1;  // 0..1
    int rt   = (int)(tile_idx / n_blks);
    int b    = (int)(tile_idx % n_blks);

    const TileQ4H64_16* tile = W_tile + tile_idx;
    __half2 d2 = __half2half2(__ushort_as_half(__ldg(&tile->d_fp16[r])));
    uint4 q16  = __ldg(reinterpret_cast<const uint4*>(tile->qs[r] + (h << 4)));
    const uint32_t qw[4] = {q16.x, q16.y, q16.z, q16.w};

    size_t k8_stride = (size_t)n_blks << 3;
    uint4* dst = W_fp16_8 + (size_t)((rt << 4) + r) * k8_stride + (b << 3) + (h << 2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t q4 = qw[j];
        __half2 h01 = __hmul2(d2, q4_byte_to_h2<false>((q4      ) & 0xFFu));
        __half2 h23 = __hmul2(d2, q4_byte_to_h2<false>((q4 >>  8) & 0xFFu));
        __half2 h45 = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 16) & 0xFFu));
        __half2 h67 = __hmul2(d2, q4_byte_to_h2<false>((q4 >> 24)        ));
        uint4 out;
        out.x = *reinterpret_cast<uint32_t*>(&h01);
        out.y = *reinterpret_cast<uint32_t*>(&h23);
        out.z = *reinterpret_cast<uint32_t*>(&h45);
        out.w = *reinterpret_cast<uint32_t*>(&h67);
        dst[j] = out;
    }
}

// ---- 自前の行列計算 (cuBLAS の置き換え): Y[M,N] = scale * X[M,K] . W[N,K]^T、W は TileQ4H64_16 ----
// 1 block = 8 warp x 16 行 (= 128 行) x 64 トークン。重みはレジスタで直接 mma の A 断片に (smem を通さない)。
// mma は FP16 累積、64 要素 (1 タイル) ごとに d を掛けて FP32 に足す。
#define OG_BM 64
#define OG_LDX 72
__device__ __forceinline__ void og_cp16(void* smem, const void* gmem, bool pred) {
    uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    int n = pred ? 16 : 0; // 0 なら 0 埋め
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem), "r"(n));
}
template <bool OUT_H16>
__global__ void __launch_bounds__(256) gemm_q4t_mma_kernel(
    const TileQ4H64_16* __restrict__ W, const __half* __restrict__ X, void* __restrict__ Yv,
    int M, int N, int K, float scale) {
    __shared__ __align__(16) __half s_X[2][OG_BM][OG_LDX];
    __shared__ uint32_t s_lut[256];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    s_lut[tid] = g_q4_t_h2[tid];
    // blockIdx.x = トークン方向 (隣のブロックが同じ重みを使い回し L2 に当たる), blockIdx.y = 重みの行方向
    const int n0 = blockIdx.y * 128 + warp * 16, m0 = blockIdx.x * OG_BM;
    const bool active = n0 < N;
    const int nb = K >> 6;
    const TileQ4H64_16* wt = W + (size_t)((active ? n0 : 0) >> 4) * nb;
    const int k8 = K >> 3;
    auto load_x = [&](int b, int buf) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int i = tid + it * 256, r = i >> 3, c8 = i & 7;
            bool ok = m0 + r < M;
            const __half* src = X + ((size_t)(ok ? m0 + r : 0) * k8 + (b << 3) + c8) * 8;
            og_cp16(&s_X[buf][r][c8 * 8], src, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    uint32_t wA[8], wB[8]; uint16_t dAh, dBh;
    auto load_w = [&](int b) {
        const TileQ4H64_16* tile = wt + b;
        const uint4* pa = reinterpret_cast<const uint4*>(tile->qs[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->qs[g + 8]);
        uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), u0 = __ldg(pb), u1 = __ldg(pb + 1);
        wA[0] = v0.x; wA[1] = v0.y; wA[2] = v0.z; wA[3] = v0.w; wA[4] = v1.x; wA[5] = v1.y; wA[6] = v1.z; wA[7] = v1.w;
        wB[0] = u0.x; wB[1] = u0.y; wB[2] = u0.z; wB[3] = u0.w; wB[4] = u1.x; wB[5] = u1.y; wB[6] = u1.z; wB[7] = u1.w;
        dAh = __ldg(&tile->d_fp16[g]); dBh = __ldg(&tile->d_fp16[g + 8]);
    };
    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 8;
    load_x(0, 0);
    load_w(0);
    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        // 今の段の重みを取り出し、次の段を先読み
        uint32_t cA[8], cB[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) { cA[q] = wA[q]; cB[q] = wB[q]; }
        const float dA = __half2float(__ushort_as_half(dAh)), dB = __half2float(__ushort_as_half(dBh));
        if (b + 1 < nb) { load_x(b + 1, buf ^ 1); load_w(b + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (active) {
            uint32_t hacc[8][2];
            #pragma unroll
            for (int q = 0; q < 8; ++q) hacc[q][0] = hacc[q][1] = 0u;
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const int sh = 8 * t;
                uint32_t a0 = s_lut[(cA[2 * kq] >> sh) & 0xFFu], a2 = s_lut[(cA[2 * kq + 1] >> sh) & 0xFFu];
                uint32_t a1 = s_lut[(cB[2 * kq] >> sh) & 0xFFu], a3 = s_lut[(cB[2 * kq + 1] >> sh) & 0xFFu];
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    moe_ldsm4(b0, b1, b2, b3, &s_X[buf][np * 16 + xt][kq * 16 + xc]);
                    moe_mma16(hacc[2 * np], a0, a1, a2, a3, b0, b1);
                    moe_mma16(hacc[2 * np + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
                acc[nt][0] += x.x * dA; acc[nt][1] += x.y * dA; acc[nt][2] += y.x * dB; acc[nt][3] += y.y * dB;
            }
        }
        __syncthreads(); // この段の s_X を読み終えてから、次の次の段で上書きする
    }
    if (!active) return;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int m = m0 + nt * 8 + 2 * t + (e & 1), n = n0 + g + ((e >> 1) << 3);
            if (m < M) {
                float v = acc[nt][e] * scale;
                if (OUT_H16) reinterpret_cast<__half*>(Yv)[(size_t)m * N + n] = __float2half(v);
                else reinterpret_cast<float*>(Yv)[(size_t)m * N + n] = v;
            }
        }
    }
}
// ---- FP8 版 (試作): 重み Q4 -> e4m3 表、入力はトークンごとのスケールで e4m3、mma m16n8k32 (FP16 累積) ----
// 値の大きさ: 重みの表の最大を 8、入力の各トークンの最大を 32 にそろえる (積 <= 256、64 要素で <= 16384: FP16 累積に収まる)
#define F8_LDX 80   // 64 バイト + 16 (bank をずらす)
__global__ void quant_x_e4m3_kernel(const __half* __restrict__ X, uint8_t* __restrict__ Xq, float* __restrict__ xs, int K) {
    const int m = blockIdx.x, tid = threadIdx.x;
    const __half* xr = X + (size_t)m * K;
    float mx = 0.f;
    for (int i = tid; i < K; i += 256) mx = fmaxf(mx, fabsf(__half2float(xr[i])));
    __shared__ float red[8];
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    const float inv = mx > 0.f ? 32.f / mx : 0.f;
    if (tid == 0) xs[m] = mx > 0.f ? mx / 32.f : 0.f;
    for (int i = tid * 2; i < K; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const __half2*>(xr + i));
        __nv_fp8x2_storage_t q = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(Xq + (size_t)m * K + i) = q;
    }
}
__device__ __forceinline__ void f8_mma(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <bool OUT_H16, int BM>
__global__ void __launch_bounds__(256) gemm_q4t_f8_kernel(
    const TileQ4H64_16* __restrict__ W, const uint8_t* __restrict__ Xq, const float* __restrict__ xs, void* __restrict__ Yv,
    int M, int N, int K, float scale) {
    extern __shared__ __align__(16) uint8_t f8_smem[];
    uint8_t (*s_X)[BM][F8_LDX] = reinterpret_cast<uint8_t (*)[BM][F8_LDX]>(f8_smem);
    __shared__ uint32_t s_lut[256]; // 1 バイト (符号 2 つ) -> e4m3 2 バイト (下位 16bit)
    __shared__ float s_wscale;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    {
        float mx = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(g_q4_t_f[i]));
        const float F = 8.f / mx;
        float lo = g_q4_t_f[tid & 15] * F, hi = g_q4_t_f[tid >> 4] * F;
        s_lut[tid] = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
        if (tid == 0) s_wscale = 1.f / F;
    }
    const int n0 = blockIdx.y * 128 + warp * 16, m0 = blockIdx.x * BM;
    const bool active = n0 < N;
    const int nb = K >> 6;
    const TileQ4H64_16* wt = W + (size_t)((active ? n0 : 0) >> 4) * nb;
    auto load_x = [&](int b, int buf) {
        // 64 トークン x 64 バイト = 256 個の 16B
        #pragma unroll
        for (int it = 0; it < BM / 64; ++it) {
            int r = (tid >> 2) + it * 64, c16 = tid & 3;
            bool ok = m0 + r < M;
            const uint8_t* src = Xq + (size_t)(ok ? m0 + r : 0) * K + (b << 6) + c16 * 16;
            og_cp16(&s_X[buf][r][c16 * 16], src, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    uint32_t wA[8], wB[8]; uint16_t dAh, dBh;
    auto load_w = [&](int b) {
        const TileQ4H64_16* tile = wt + b;
        const uint4* pa = reinterpret_cast<const uint4*>(tile->qs[g]); const uint4* pb = reinterpret_cast<const uint4*>(tile->qs[g + 8]);
        uint4 v0 = __ldg(pa), v1 = __ldg(pa + 1), u0 = __ldg(pb), u1 = __ldg(pb + 1);
        wA[0] = v0.x; wA[1] = v0.y; wA[2] = v0.z; wA[3] = v0.w; wA[4] = v1.x; wA[5] = v1.y; wA[6] = v1.z; wA[7] = v1.w;
        wB[0] = u0.x; wB[1] = u0.y; wB[2] = u0.z; wB[3] = u0.w; wB[4] = u1.x; wB[5] = u1.y; wB[6] = u1.z; wB[7] = u1.w;
        dAh = __ldg(&tile->d_fp16[g]); dBh = __ldg(&tile->d_fp16[g + 8]);
    };
    float acc[BM / 8][4];
    #pragma unroll
    for (int i = 0; i < BM / 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 16;
    load_x(0, 0);
    load_w(0);
    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        uint32_t cA[8], cB[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) { cA[q] = wA[q]; cB[q] = wB[q]; }
        const float dA = __half2float(__ushort_as_half(dAh)), dB = __half2float(__ushort_as_half(dBh));
        if (b + 1 < nb) { load_x(b + 1, buf ^ 1); load_w(b + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (active) {
            uint32_t hacc[BM / 8][2];
            #pragma unroll
            for (int q = 0; q < BM / 8; ++q) hacc[q][0] = hacc[q][1] = 0u;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                // 要素 32ks+4t..+3 = 重みのバイト 16ks+2t, +1 (語 4ks + t/2 の 16bit 半分)
                const int sh = 16 * (t & 1);
                uint32_t xa = cA[4 * ks + (t >> 1)] >> sh, xa2 = cA[4 * ks + 2 + (t >> 1)] >> sh;
                uint32_t xb = cB[4 * ks + (t >> 1)] >> sh, xb2 = cB[4 * ks + 2 + (t >> 1)] >> sh;
                uint32_t a0 = s_lut[xa & 0xFFu] | (s_lut[(xa >> 8) & 0xFFu] << 16);
                uint32_t a1 = s_lut[xb & 0xFFu] | (s_lut[(xb >> 8) & 0xFFu] << 16);
                uint32_t a2 = s_lut[xa2 & 0xFFu] | (s_lut[(xa2 >> 8) & 0xFFu] << 16);
                uint32_t a3 = s_lut[xb2 & 0xFFu] | (s_lut[(xb2 >> 8) & 0xFFu] << 16);
                #pragma unroll
                for (int np = 0; np < BM / 16; ++np) {
                    uint32_t b0, b1, b2, b3;
                    moe_ldsm4(b0, b1, b2, b3, &s_X[buf][np * 16 + xt][ks * 32 + xc]);
                    f8_mma(hacc[2 * np], a0, a1, a2, a3, b0, b1);
                    f8_mma(hacc[2 * np + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < BM / 8; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[nt][1]));
                acc[nt][0] += x.x * dA; acc[nt][1] += x.y * dA; acc[nt][2] += y.x * dB; acc[nt][3] += y.y * dB;
            }
        }
        __syncthreads();
    }
    if (!active) return;
    const float ws = s_wscale * scale;
    #pragma unroll
    for (int nt = 0; nt < BM / 8; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int m = m0 + nt * 8 + 2 * t + (e & 1), n = n0 + g + ((e >> 1) << 3);
            if (m < M) {
                float v = acc[nt][e] * ws * __ldg(&xs[m]);
                if (OUT_H16) reinterpret_cast<__half*>(Yv)[(size_t)m * N + n] = __float2half(v);
                else reinterpret_cast<float*>(Yv)[(size_t)m * N + n] = v;
            }
        }
    }
}
// ---- FP8 版 2: ワープを 2 次元に並べる (重み 4 x 32 行, トークン 2 x 64)。重みの生データも cp.async で smem に置く ----
// 1 ワープが読む X は 64 トークン分だけ (以前は全トークン) になり、smem の読み出しが 1/4 になる
template <bool OUT_H16>
__global__ void __launch_bounds__(256) gemm_q4t_f8w_kernel(
    const TileQ4H64_16* __restrict__ W, const uint8_t* __restrict__ Xq, const float* __restrict__ xs, void* __restrict__ Yv,
    int M, int N, int K, float scale) {
    constexpr int BM = 128;
    __shared__ __align__(16) uint8_t s_X[2][BM][F8_LDX];
    __shared__ __align__(16) TileQ4H64_16 s_W[2][8];
    __shared__ uint32_t s_lut[256];
    __shared__ float s_wscale;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp & 3, wt = warp >> 2;
    {
        float mx = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(g_q4_t_f[i]));
        const float F = 8.f / mx;
        s_lut[tid] = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(g_q4_t_f[tid & 15] * F, g_q4_t_f[tid >> 4] * F), __NV_SATFINITE, __NV_E4M3);
        if (tid == 0) s_wscale = 1.f / F;
    }
    const int nrow0 = blockIdx.y * 128, m0 = blockIdx.x * BM;
    const int nb = K >> 6;
    const TileQ4H64_16* wt0 = W + (size_t)(nrow0 >> 4) * nb;
    auto load = [&](int b, int buf) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = (tid >> 2) + it * 64, c16 = tid & 3;
            bool ok = m0 + r < M;
            og_cp16(&s_X[buf][r][c16 * 16], Xq + (size_t)(ok ? m0 + r : 0) * K + (b << 6) + c16 * 16, ok);
        }
        for (int i = tid; i < 8 * 34; i += 256) {
            int rt = i / 34, c = i % 34;
            og_cp16(reinterpret_cast<uint8_t*>(&s_W[buf][rt]) + c * 16, reinterpret_cast<const uint8_t*>(wt0 + (size_t)rt * nb + b) + c * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[2][8][4];
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[f][i][0] = acc[f][i][1] = acc[f][i][2] = acc[f][i][3] = 0.f;
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 16;
    load(0, 0);
    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        if (b + 1 < nb) { load(b + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        uint32_t hacc[2][8][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f)
            #pragma unroll
            for (int q = 0; q < 8; ++q) hacc[f][q][0] = hacc[f][q][1] = 0u;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[2][4];
            const int sh = 16 * (t & 1);
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const TileQ4H64_16& T = s_W[buf][wr * 2 + f];
                const uint32_t* ra = reinterpret_cast<const uint32_t*>(T.qs[g]);
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(T.qs[g + 8]);
                uint32_t xa = ra[4 * ks + (t >> 1)] >> sh, xa2 = ra[4 * ks + 2 + (t >> 1)] >> sh;
                uint32_t xb = rb[4 * ks + (t >> 1)] >> sh, xb2 = rb[4 * ks + 2 + (t >> 1)] >> sh;
                a[f][0] = s_lut[xa & 0xFFu] | (s_lut[(xa >> 8) & 0xFFu] << 16);
                a[f][1] = s_lut[xb & 0xFFu] | (s_lut[(xb >> 8) & 0xFFu] << 16);
                a[f][2] = s_lut[xa2 & 0xFFu] | (s_lut[(xa2 >> 8) & 0xFFu] << 16);
                a[f][3] = s_lut[xb2 & 0xFFu] | (s_lut[(xb2 >> 8) & 0xFFu] << 16);
            }
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                moe_ldsm4(b0, b1, b2, b3, &s_X[buf][wt * 64 + np * 16 + xt][ks * 32 + xc]);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    f8_mma(hacc[f][2 * np], a[f][0], a[f][1], a[f][2], a[f][3], b0, b1);
                    f8_mma(hacc[f][2 * np + 1], a[f][0], a[f][1], a[f][2], a[f][3], b2, b3);
                }
            }
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const TileQ4H64_16& T = s_W[buf][wr * 2 + f];
            const float dA = __half2float(__ushort_as_half(T.d_fp16[g])), dB = __half2float(__ushort_as_half(T.d_fp16[g + 8]));
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 x = __half22float2(*reinterpret_cast<const __half2*>(&hacc[f][nt][0]));
                float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hacc[f][nt][1]));
                acc[f][nt][0] += x.x * dA; acc[f][nt][1] += x.y * dA; acc[f][nt][2] += y.x * dB; acc[f][nt][3] += y.y * dB;
            }
        }
        __syncthreads();
    }
    const float ws = s_wscale * scale;
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int m = m0 + wt * 64 + nt * 8 + 2 * t + (e & 1), n = nrow0 + wr * 32 + f * 16 + g + ((e >> 1) << 3);
                if (m < M) {
                    float v = acc[f][nt][e] * ws * __ldg(&xs[m]);
                    if (OUT_H16) reinterpret_cast<__half*>(Yv)[(size_t)m * N + n] = __float2half(v);
                    else reinterpret_cast<float*>(Yv)[(size_t)m * N + n] = v;
                }
            }
}

__device__ __forceinline__ void f8_mma32(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 16 行タイルごとに d の指数部の最大
__global__ void q4t_emax_kernel(const TileQ4H64_16* __restrict__ W, int nb, int* __restrict__ emax) {
    const int rt = blockIdx.x; int mx = 0;
    for (int i = threadIdx.x; i < nb * 16; i += blockDim.x) mx = max(mx, (int)((W[(size_t)rt * nb + i / 16].d_fp16[i & 15] >> 10) & 31));
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ int r[8]; if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = mx; __syncthreads();
    if (threadIdx.x == 0) { for (int w = 1; w < 8; ++w) mx = max(mx, r[w]); emax[rt] = mx; }
}
// ---- FP8 版 3 (逃げ道1+2): d を表引きに混ぜる (d = 2^e x 係数32段)、指数は FP8 の指数部への引き算、mma は FP32 累積 ----
// ---- (以下は版 2 を元に) FP8 版 2: ワープを 2 次元に並べる (重み 4 x 32 行, トークン 2 x 64)。重みの生データも cp.async で smem に置く ----
// 1 ワープが読む X は 64 トークン分だけ (以前は全トークン) になり、smem の読み出しが 1/4 になる
template <bool OUT_H16>
__global__ void __launch_bounds__(256) gemm_q4t_f8d_kernel(
    const TileQ4H64_16* __restrict__ W, const uint8_t* __restrict__ Xq, const float* __restrict__ xs, void* __restrict__ Yv,
    int M, int N, int K, float scale, const int* __restrict__ emax_rt) {
    constexpr int BM = 128;
    __shared__ __align__(16) uint8_t s_X[2][BM][F8_LDX];
    __shared__ __align__(16) TileQ4H64_16 s_W[2][8];
    extern __shared__ uint32_t s_lut[]; // [32 係数][256]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp & 3, wt = warp >> 2;
    // 表: 値 x 係数 (1 + (i+0.5)/32) x 16。|値|<=8 なので最大 256 (e4m3 に収まる)、最小の非 0 は 16 (指数部 11)
    for (int i = tid; i < 32 * 256; i += 256) {
        const int c = i >> 8, by = i & 255; const float mc = 16.f * (1.f + (c + 0.5f) / 32.f);
        s_lut[i] = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(g_q4_t_f[by & 15] * mc, g_q4_t_f[by >> 4] * mc), __NV_SATFINITE, __NV_E4M3);
    }
    const int nrow0 = blockIdx.y * 128, m0 = blockIdx.x * BM;
    const int nb = K >> 6;
    const TileQ4H64_16* wt0 = W + (size_t)(nrow0 >> 4) * nb;
    auto load = [&](int b, int buf) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = (tid >> 2) + it * 64, c16 = tid & 3;
            bool ok = m0 + r < M;
            og_cp16(&s_X[buf][r][c16 * 16], Xq + (size_t)(ok ? m0 + r : 0) * K + (b << 6) + c16 * 16, ok);
        }
        for (int i = tid; i < 8 * 34; i += 256) {
            int rt = i / 34, c = i % 34;
            og_cp16(reinterpret_cast<uint8_t*>(&s_W[buf][rt]) + c * 16, reinterpret_cast<const uint8_t*>(wt0 + (size_t)rt * nb + b) + c * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[2][8][4];
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[f][i][0] = acc[f][i][1] = acc[f][i][2] = acc[f][i][3] = 0.f;
    const int em0 = __ldg(&emax_rt[(nrow0 >> 4) + wr * 2]), em1 = __ldg(&emax_rt[(nrow0 >> 4) + wr * 2 + 1]);
    const int xt = (lane & 7) + (lane >> 4) * 8, xc = ((lane >> 3) & 1) * 16;
    load(0, 0);
    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        if (b + 1 < nb) { load(b + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        // 行 g / g+8 の d を (係数, 指数差) に
        const uint32_t* lutA[2]; const uint32_t* lutB[2]; uint32_t subA[2], subB[2], keepA[2], keepB[2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const TileQ4H64_16& T = s_W[buf][wr * 2 + f];
            const int em = f ? em1 : em0;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t dh = T.d_fp16[g + 8 * h];
                const int e = (dh >> 10) & 31, sh = em - e;
                const bool ok = e != 0 && sh <= 10;
                const uint32_t* L = s_lut + (((dh >> 5) & 31) << 8);
                const uint32_t sub = (uint32_t)(ok ? sh : 0) * 0x08080808u, keep = ok ? 0xFFFFFFFFu : 0u;
                if (h) { lutB[f] = L; subB[f] = sub; keepB[f] = keep; } else { lutA[f] = L; subA[f] = sub; keepA[f] = keep; }
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[2][4];
            const int sh = 16 * (t & 1);
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const TileQ4H64_16& T = s_W[buf][wr * 2 + f];
                const uint32_t* ra = reinterpret_cast<const uint32_t*>(T.qs[g]);
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(T.qs[g + 8]);
                uint32_t xa = ra[4 * ks + (t >> 1)] >> sh, xa2 = ra[4 * ks + 2 + (t >> 1)] >> sh;
                uint32_t xb = rb[4 * ks + (t >> 1)] >> sh, xb2 = rb[4 * ks + 2 + (t >> 1)] >> sh;
                uint32_t v0 = lutA[f][xa & 0xFFu] | (lutA[f][(xa >> 8) & 0xFFu] << 16);
                uint32_t v1 = lutB[f][xb & 0xFFu] | (lutB[f][(xb >> 8) & 0xFFu] << 16);
                uint32_t v2 = lutA[f][xa2 & 0xFFu] | (lutA[f][(xa2 >> 8) & 0xFFu] << 16);
                uint32_t v3 = lutB[f][xb2 & 0xFFu] | (lutB[f][(xb2 >> 8) & 0xFFu] << 16);
                // 0 でないバイトだけ指数部から引く (0 は 0 のまま)
                a[f][0] = __vsub4(v0, subA[f] & __vcmpne4(v0 & 0x7F7F7F7Fu, 0u)) & keepA[f];
                a[f][1] = __vsub4(v1, subB[f] & __vcmpne4(v1 & 0x7F7F7F7Fu, 0u)) & keepB[f];
                a[f][2] = __vsub4(v2, subA[f] & __vcmpne4(v2 & 0x7F7F7F7Fu, 0u)) & keepA[f];
                a[f][3] = __vsub4(v3, subB[f] & __vcmpne4(v3 & 0x7F7F7F7Fu, 0u)) & keepB[f];
            }
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                moe_ldsm4(b0, b1, b2, b3, &s_X[buf][wt * 64 + np * 16 + xt][ks * 32 + xc]);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    f8_mma32(acc[f][2 * np], a[f][0], a[f][1], a[f][2], a[f][3], b0, b1);
                    f8_mma32(acc[f][2 * np + 1], a[f][0], a[f][1], a[f][2], a[f][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }
    // 実際の値 = 格納値 / 16 x 2^(emax - 15)
    const float wsf[2] = {scale * exp2f((float)(em0 - 15)) / 16.f, scale * exp2f((float)(em1 - 15)) / 16.f};
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int m = m0 + wt * 64 + nt * 8 + 2 * t + (e & 1), n = nrow0 + wr * 32 + f * 16 + g + ((e >> 1) << 3);
                if (m < M) {
                    float v = acc[f][nt][e] * wsf[f] * __ldg(&xs[m]);
                    if (OUT_H16) reinterpret_cast<__half*>(Yv)[(size_t)m * N + n] = __float2half(v);
                    else reinterpret_cast<float*>(Yv)[(size_t)m * N + n] = v;
                }
            }
}

template <bool OUT_H16>
static void launch_gemm_q4t_f8(const void* W, const __half* X, void* scratch, void* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    (void)scratch; // 作業領域は専用に確保 (aux の作業領域は小さい)
    static uint8_t* s_buf = nullptr; static size_t s_cap = 0;
    size_t need = (size_t)M * K + 256 + (size_t)M * 4;
    if (need > s_cap) { cudaStreamSynchronize(stream); if (s_buf) cudaFree(s_buf); cudaMalloc(&s_buf, need); s_cap = need; }
    uint8_t* Xq = s_buf;
    float* xs = reinterpret_cast<float*>(Xq + (size_t)M * K + 256);
    quant_x_e4m3_kernel<<<M, 256, 0, stream>>>(X, Xq, xs, K);
    static const int bm = std::getenv("PIPE2_F8_BM") ? atoi(std::getenv("PIPE2_F8_BM")) : 128;
    #define F8_GO(B) { dim3 grid((M + B - 1) / B, (N + 127) / 128); size_t sm = 2 * B * F8_LDX; \
        gemm_q4t_f8_kernel<OUT_H16, B><<<grid, 256, sm, stream>>>(reinterpret_cast<const TileQ4H64_16*>(W), Xq, xs, Y, M, N, K, scale); }
    if (bm == 2 && (N & 127) == 0) {
        static int* s_em = nullptr; static int s_emc = 0;
        if (N / 16 > s_emc) { cudaStreamSynchronize(stream); if (s_em) cudaFree(s_em); cudaMalloc(&s_em, (N / 16) * 4); s_emc = N / 16; }
        q4t_emax_kernel<<<N / 16, 256, 0, stream>>>(reinterpret_cast<const TileQ4H64_16*>(W), K >> 6, s_em);
        static bool attr = false;
        if (!attr) { cudaFuncSetAttribute(gemm_q4t_f8d_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
                     cudaFuncSetAttribute(gemm_q4t_f8d_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768); attr = true; }
        dim3 grid((M + 127) / 128, N / 128);
        gemm_q4t_f8d_kernel<OUT_H16><<<grid, 256, 32768, stream>>>(reinterpret_cast<const TileQ4H64_16*>(W), Xq, xs, Y, M, N, K, scale, s_em); return; }
    if (bm == 1 && (N & 127) == 0) { dim3 grid((M + 127) / 128, N / 128);
        gemm_q4t_f8w_kernel<OUT_H16><<<grid, 256, 0, stream>>>(reinterpret_cast<const TileQ4H64_16*>(W), Xq, xs, Y, M, N, K, scale); return; }
    if (bm >= 256 && M > 128) F8_GO(256) else if (bm >= 128 && M > 64) F8_GO(128) else F8_GO(64)
    #undef F8_GO
    return;
    gemm_q4t_f8_kernel<OUT_H16, 64><<<1, 256, 0, stream>>>(reinterpret_cast<const TileQ4H64_16*>(W), Xq, xs, Y, M, N, K, scale);
}
static int own_gemm_mode() { // 0: cuBLAS, 1: 自前 FP16, 2: 自前 FP8
    static const int v = std::getenv("PIPE2_OWN_GEMM") ? atoi(std::getenv("PIPE2_OWN_GEMM")) : 0;
    return v;
}

static bool own_gemm_on() {
    // 既定オフ: FP16 のままでは cuBLAS (h16816, FP16 累積で約 85 TFLOPS) と同等で得がない。FP8 版の土台
    static const bool v = std::getenv("PIPE2_OWN_GEMM") && atoi(std::getenv("PIPE2_OWN_GEMM")) == 1;
    return v;
}
static int own_gemm_max_n() { // これより出力行が多い行列は cuBLAS (大きい行列は cuBLAS の方が速い)
    static const int v = std::getenv("PIPE2_OWN_GEMM_MAXN") ? atoi(std::getenv("PIPE2_OWN_GEMM_MAXN")) : 4096;
    return v;
}
template <bool OUT_H16>
static void launch_gemm_q4t_mma(const void* W, const __half* X, void* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    dim3 grid((M + OG_BM - 1) / OG_BM, (N + 127) / 128);
    gemm_q4t_mma_kernel<OUT_H16><<<grid, 256, 0, stream>>>(reinterpret_cast<const TileQ4H64_16*>(W), X, Y, M, N, K, scale);
}

void launch_dequant_q4h64_tile16_to_fp16(const void* W_tile, __half* W_fp16, int N, int K, cudaStream_t stream) {
    int n_rt = N >> 4;
    int n_blks = K >> 6;
    size_t total_tiles = (size_t)n_rt * n_blks;
    int blocks = (int)((total_tiles + 7) >> 3); // 8 warps/block = 8 tiles/block
    dequant_q4h64_tile16_to_fp16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const TileQ4H64_16*>(W_tile), reinterpret_cast<uint4*>(W_fp16), n_rt, n_blks);
}

// ======== NVFP4 (5060 Ti / sm_120a 専用): 重み NVFP4 + 入力 FP4 2 段 (X = X1 + X2) の読み用行列計算 ========
// 重みのタイル (576 B): [32 レーン][4 語] (mma A 断片) + [16 行] スケール語。入力のタイル (288 B): [32 レーン][2 語] + [8 トークン] スケール語
struct NvF4W { const uint32_t* tiles; float gs; };
static std::unordered_map<const void*, NvF4W>& nvf4_map() { static std::unordered_map<const void*, NvF4W> m; return m; }
bool nvf4_is_registered(const void* p) { return nvf4_map().count(p) != 0; }
void register_nvf4_weight(const void* q4_ptr, const void* nvf4_tiles, float gs) { nvf4_map()[q4_ptr] = {reinterpret_cast<const uint32_t*>(nvf4_tiles), gs}; }
static bool g_nvf4_in_check = false;
static bool nvf4_check_on() { static const bool v = std::getenv("PIPE2_NVF4_CHECK") != nullptr; return v; }
static bool nvf4_on() { static const bool v = !(std::getenv("PIPE2_NVF4_OFF")); return v; }

__device__ __forceinline__ uint32_t e2m1_code(float v) {
    float a = fabsf(v);
    uint32_t i = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.f);
    return i | (v < 0.f ? 8u : 0u);
}
__device__ __forceinline__ float e2m1_val(uint32_t c) {
    const uint32_t i = c & 7u; // 0,.5,1,1.5,2,3,4,6 (表を使わない)
    float x = i < 4 ? 0.5f * (float)i : (i == 7 ? 6.f : (float)(i - 2));
    return (c & 8) ? -x : x;
}
// 1 ブロック = 1 トークン、1 スレッド = 連続 8 要素 (FP4 1 語)。2 スレッドで 16 要素のスケールを決める
__global__ void quant_x_nvf4x2_kernel(const __half* __restrict__ X, uint32_t* __restrict__ Xq, float* __restrict__ xs, int K) {
    const int m = blockIdx.x, tid = threadIdx.x, nb = K >> 6;
    const __half* xr = X + (size_t)m * K;
    float mx = 0.f;
    for (int i = tid * 8; i < K; i += 2048) {
        uint4 u = *reinterpret_cast<const uint4*>(xr + i); const __half2* h = reinterpret_cast<const __half2*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float2 f = __half22float2(h[j]); mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y))); }
    }
    __shared__ float red[8];
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    mx = red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    const float gs = mx > 0.f ? mx / (448.f * 6.f) : 1.f;
    if (tid == 0) xs[m] = gs;
    const int mt = m >> 3, g = m & 7;
    for (int i = tid; i < (K >> 3); i += 256) {
        const int kb = i >> 3, kk0 = (i & 7) * 8;
        uint4 u = *reinterpret_cast<const uint4*>(xr + i * 8); const __half2* h = reinterpret_cast<const __half2*>(&u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float2 f = __half22float2(h[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
        uint32_t* tile = Xq + ((size_t)mt * nb + kb) * 144; // 2 段 x 72 語
        const int widx = (g * 4 + ((kk0 & 31) >> 3)) * 2 + (kk0 >= 32 ? 1 : 0);
        const int sbyte = kk0 >> 4;
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            float a = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(v[j]));
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
            __nv_fp8_storage_t sc = __nv_cvt_float_to_fp8(a / 6.f / gs, __NV_SATFINITE, __NV_E4M3);
            __half_raw hr = __nv_cvt_fp8_to_halfraw(sc, __NV_E4M3);
            const float sv = __half2float(*reinterpret_cast<__half*>(&hr)) * gs;
            const float inv = sv > 0.f ? 1.f / sv : 0.f;
            uint32_t w = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t c = e2m1_code(v[j] * inv);
                w |= c << (4 * j);
                v[j] -= e2m1_val(c) * sv; // 残り (2 段目へ)
            }
            uint32_t* tt = tile + st * 72;
            tt[widx] = w;
            if (!(i & 1)) reinterpret_cast<uint8_t*>(tt + 64 + g)[sbyte] = (uint8_t)sc;
        }
    }
}
// 速い版: 1 block = 8 トークン (1 タイル列)。warp がタイル (8 トークン x 64) を 1 枚ずつ作る。レーン (g,t) が自分の語をそのまま書く
__device__ __forceinline__ uint32_t nvf4_q8(float* v, float sv_inv, float sv) {
    uint32_t w = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { uint32_t c = e2m1_code(v[j] * sv_inv); w |= c << (4 * j); v[j] -= e2m1_val(c) * sv; }
    return w;
}
__global__ void __launch_bounds__(256) quant_x_nvf4x2_tile_kernel(const __half* __restrict__ X, uint32_t* __restrict__ Xq, float* __restrict__ xs, int M, int K) {
    const int mt = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, nb = K >> 6;
    __shared__ float s_gs[8];
    { // トークンごとの最大 (warp w がトークン w)
        const int m = mt * 8 + warp; float mx = 0.f;
        if (m < M) for (int i = lane * 8; i < K; i += 256) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + i)); const __half2* h = reinterpret_cast<const __half2*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 f = __half22float2(h[j]); mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y))); }
        }
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if (lane == 0) { float gs = mx > 0.f ? mx / (448.f * 6.f) : 1.f; s_gs[warp] = gs; if (m < M) xs[m] = gs; }
    }
    __syncthreads();
    const int m = mt * 8 + g; const bool ok = m < M; const float gs = s_gs[g];
    for (int kb = warp; kb < nb; kb += 8) {
        float v0[8], v1[8];
        uint4 u0 = ok ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + kb * 64 + 8 * t)) : make_uint4(0, 0, 0, 0);
        uint4 u1 = ok ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + kb * 64 + 32 + 8 * t)) : make_uint4(0, 0, 0, 0);
        const __half2* h0 = reinterpret_cast<const __half2*>(&u0); const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float2 a = __half22float2(h0[j]), b = __half22float2(h1[j]); v0[2*j] = a.x; v0[2*j+1] = a.y; v1[2*j] = b.x; v1[2*j+1] = b.y; }
        uint32_t* tile = Xq + ((size_t)mt * nb + kb) * 144;
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            float a0 = 0.f, a1 = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { a0 = fmaxf(a0, fabsf(v0[j])); a1 = fmaxf(a1, fabsf(v1[j])); }
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffff, a0, 1)); a1 = fmaxf(a1, __shfl_xor_sync(0xffffffff, a1, 1)); // t の対 = 16 要素
            __nv_fp8_storage_t c0 = __nv_cvt_float_to_fp8(a0 / 6.f / gs, __NV_SATFINITE, __NV_E4M3);
            __nv_fp8_storage_t c1 = __nv_cvt_float_to_fp8(a1 / 6.f / gs, __NV_SATFINITE, __NV_E4M3);
            __half_raw r0 = __nv_cvt_fp8_to_halfraw(c0, __NV_E4M3), r1 = __nv_cvt_fp8_to_halfraw(c1, __NV_E4M3);
            const float s0 = __half2float(*reinterpret_cast<__half*>(&r0)) * gs, s1 = __half2float(*reinterpret_cast<__half*>(&r1)) * gs;
            uint2 w; w.x = nvf4_q8(v0, s0 > 0.f ? 1.f / s0 : 0.f, s0); w.y = nvf4_q8(v1, s1 > 0.f ? 1.f / s1 : 0.f, s1);
            uint32_t* tt = tile + st * 72;
            *reinterpret_cast<uint2*>(tt + lane * 2) = w;
            // スケール語 (トークン g): バイト0 = t0 の c0, 1 = t2 の c0, 2 = t0 の c1, 3 = t2 の c1
            uint32_t mine = (uint32_t)c0 | ((uint32_t)c1 << 16);
            uint32_t other = __shfl_down_sync(0xffffffff, mine, 2);
            if (t == 0) tt[64 + g] = (mine & 0x00FF00FFu) | ((other & 0x00FF00FFu) << 8);
        }
    }
}
__device__ __forceinline__ void nvf4_mma(float* c, uint4 a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
// 1 block = 重み 128 行 x トークン 128。warp = 重み 32 行 (2 タイル) x トークン 64 (8 タイル)
template <bool OUT_H16, int KS>
__global__ void __launch_bounds__(256) gemm_nvf4x2_kernel(
    const uint32_t* __restrict__ W, float gsW, const uint32_t* __restrict__ Xq, const float* __restrict__ xs,
    void* __restrict__ Yv, int M, int N, int K, float scale) {
    extern __shared__ __align__(16) uint32_t nv_smem[];
    // [buf][KS][8 重みタイル + 16 入力タイル][144]
    auto sW = [&](int buf, int ks, int rt) { return nv_smem + ((buf * KS + ks) * 24 + rt) * 144; };
    auto sX = [&](int buf, int ks, int tt) { return nv_smem + ((buf * KS + ks) * 24 + 8 + tt) * 144; };
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp & 3, wt = warp >> 2;
    const int nrt0 = blockIdx.y * 8, mt0 = blockIdx.x * 16, nb = K >> 6, n_mt = (M + 7) >> 3;
    const int nst = (nb + KS - 1) / KS;
    auto load = [&](int stg, int buf) {
        for (int i = tid; i < KS * 24 * 36; i += 256) {
            int ks = i / (24 * 36), r = i % (24 * 36), tl = r / 36, c = r % 36, b = stg * KS + ks;
            bool okb = b < nb;
            if (tl < 8) og_cp16(sW(buf, ks, tl) + c * 4, W + ((size_t)(nrt0 + tl) * nb + (okb ? b : 0)) * 144 + c * 4, okb);
            else { int tt = tl - 8; bool ok = okb && mt0 + tt < n_mt;
                   og_cp16(sX(buf, ks, tt) + c * 4, Xq + ((size_t)(ok ? mt0 + tt : 0) * nb + (okb ? b : 0)) * 144 + c * 4, ok); }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[2][8][4];
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[f][j][0] = acc[f][j][1] = acc[f][j][2] = acc[f][j][3] = 0.f;
    load(0, 0);
    for (int st0 = 0; st0 < nst; ++st0) {
        const int buf = st0 & 1;
        if (st0 + 1 < nst) { load(st0 + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            uint4 a[2]; uint32_t sa[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const uint32_t* T = sW(buf, ks, wr * 2 + f);
                a[f] = *reinterpret_cast<const uint4*>(T + lane * 4);
                sa[f] = T[128 + (t == 1 ? g + 8 : g)];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int sg = 0; sg < 2; ++sg) {
                    const uint32_t* X = sX(buf, ks, wt * 8 + j) + sg * 72;
                    uint2 bb = *reinterpret_cast<const uint2*>(X + lane * 2);
                    uint32_t sb = X[64 + g];
                    nvf4_mma(acc[0][j], a[0], bb.x, bb.y, sa[0], sb);
                    nvf4_mma(acc[1][j], a[1], bb.x, bb.y, sa[1], sb);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int m = (mt0 + wt * 8 + j) * 8 + 2 * t + (e & 1), n = (nrt0 + wr * 2 + f) * 16 + g + ((e >> 1) << 3);
                if (m < M) {
                    float v = acc[f][j][e] * gsW * __ldg(&xs[m]) * scale;
                    if (OUT_H16) reinterpret_cast<__half*>(Yv)[(size_t)m * N + n] = __float2half(v);
                    else reinterpret_cast<float*>(Yv)[(size_t)m * N + n] = v;
                }
            }
}
// NVFP4 重み x FP16 入力 (少ないトークン: 書き・検証)。1 block = 重み 16 行 (1 タイル列)、NW warp で K を分ける
// 重みはハードの FP4->FP16x2 変換、8 要素の積を half2 で足してから 16 要素ごとのスケールを掛けて FP32 へ
__device__ __forceinline__ __half2 fp4x2_h2(uint32_t byte) {
    __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&r);
}
__device__ __forceinline__ float nvf4_dot8(uint32_t w, const __half2* x) { // w: 8 個の fp4, x: 4 個の half2
    __half2 a = __hmul2(fp4x2_h2(w & 0xFF), x[0]);
    a = __hfma2(fp4x2_h2((w >> 8) & 0xFF), x[1], a);
    a = __hfma2(fp4x2_h2((w >> 16) & 0xFF), x[2], a);
    a = __hfma2(fp4x2_h2(w >> 24), x[3], a);
    float2 f = __half22float2(a); return f.x + f.y;
}
template <int MT, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_nvf4_kernel(const uint32_t* __restrict__ W, float gsW, const __half* __restrict__ X,
                                                        float* __restrict__ Y, int M, int N, int K, float scale) {
    const int rt = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, nb = K >> 6;
    float acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m][0] = acc[m][1] = 0.f;
    const uint32_t* wt = W + (size_t)rt * nb * 144;
    for (int b = warp; b < nb; b += NW) {
        const uint32_t* T = wt + (size_t)b * 144;
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(T + lane * 4));
        const uint32_t sA = __ldg(T + 128 + g), sB = __ldg(T + 128 + g + 8);
        auto sc = [&](uint32_t sw, int blk) { __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sw >> (8 * blk)) & 0xFF), __NV_E4M3); return __half2float(*reinterpret_cast<__half*>(&h)); };
        const float s0 = sc(sA, t >> 1), s1 = sc(sB, t >> 1), s2 = sc(sA, 2 + (t >> 1)), s3 = sc(sB, 2 + (t >> 1));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const __half* xr = X + (size_t)m * K + b * 64;
                uint4 u0 = __ldg(reinterpret_cast<const uint4*>(xr + 8 * t)), u1 = __ldg(reinterpret_cast<const uint4*>(xr + 32 + 8 * t));
                const __half2* h0 = reinterpret_cast<const __half2*>(&u0); const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
                acc[m][0] += nvf4_dot8(q.x, h0) * s0 + nvf4_dot8(q.z, h1) * s2;
                acc[m][1] += nvf4_dot8(q.y, h0) * s1 + nvf4_dot8(q.w, h1) * s3;
            }
        }
    }
    __shared__ float red[NW][MT][16];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a0 = acc[m][0], a1 = acc[m][1];
        a0 += __shfl_xor_sync(0xffffffff, a0, 1); a0 += __shfl_xor_sync(0xffffffff, a0, 2);
        a1 += __shfl_xor_sync(0xffffffff, a1, 1); a1 += __shfl_xor_sync(0xffffffff, a1, 2);
        if (t == 0) { red[warp][m][g] = a0; red[warp][m][g + 8] = a1; }
    }
    __syncthreads();
    for (int i = tid; i < MT * 16; i += NW * 32) {
        int m = i >> 4, r = i & 15;
        if (m < M) { float v = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) v += red[w][m][r];
            Y[(size_t)m * N + rt * 16 + r] = v * gsW * scale; }
    }
}
template <int MT>
static void gemv_nvf4_go(const uint32_t* w, float gs, const __half* x, float* y, int mm, int N, int K, float scale, cudaStream_t stream) {
    const int blocks = N / 16;
    if (blocks < 72 && (K >> 6) >= 16) gemv_nvf4_kernel<MT, 16><<<blocks, 512, 0, stream>>>(w, gs, x, y, mm, N, K, scale);
    else if (blocks < 256) gemv_nvf4_kernel<MT, 8><<<blocks, 256, 0, stream>>>(w, gs, x, y, mm, N, K, scale);
    else gemv_nvf4_kernel<MT, 4><<<blocks, 128, 0, stream>>>(w, gs, x, y, mm, N, K, scale);
}
static bool try_gemv_nvf4(const void* W, const __half* X, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    auto it = nvf4_map().find(W);
    if (it == nvf4_map().end()) return false;
    const uint32_t* w = it->second.tiles; const float gs = it->second.gs;
    for (int m0 = 0; m0 < M; m0 += 16) {
        int mm = M - m0 < 16 ? M - m0 : 16;
        const __half* x = X + (size_t)m0 * K; float* y = Y + (size_t)m0 * N;
        if (mm == 1) gemv_nvf4_go<1>(w, gs, x, y, mm, N, K, scale, stream);
        else if (mm <= 4) gemv_nvf4_go<4>(w, gs, x, y, mm, N, K, scale, stream);
        else if (mm <= 8) gemv_nvf4_go<8>(w, gs, x, y, mm, N, K, scale, stream);
        else gemv_nvf4_go<16>(w, gs, x, y, mm, N, K, scale, stream);
    }
    return true;
}
template <bool OUT_H16>
static void nvf4_multiply(const NvF4W& weight, const uint32_t* Xq, const float* xs,
    void* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    dim3 grid((M + 127) / 128, N / 128);
    static const int ks = std::getenv("PIPE2_NVF4_KS") ? atoi(std::getenv("PIPE2_NVF4_KS")) : 1;
    #define NVG(KS) { const size_t sm = 2 * KS * 24 * 144 * 4; static bool at = false; \
        if (!at) { cudaFuncSetAttribute(gemm_nvf4x2_kernel<OUT_H16, KS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); at = true; } \
        gemm_nvf4x2_kernel<OUT_H16, KS><<<grid, 256, sm, stream>>>(weight.tiles, weight.gs, Xq, xs, Y, M, N, K, scale); }
    // qkv_gate (12288x2048) だけ KS を変える試験用 (PIPE2_NVF4_KS_QKV、未指定なら共通の KS)
    static const int ks_qkv = std::getenv("PIPE2_NVF4_KS_QKV") ? atoi(std::getenv("PIPE2_NVF4_KS_QKV")) : 0;
    const int k_use = (ks_qkv > 0 && N == 12288 && K == 2048) ? ks_qkv : ks;
    if (k_use >= 4) NVG(4) else if (k_use == 3) NVG(3) else if (k_use == 2) NVG(2) else NVG(1)
    #undef NVG
}

bool try_nvf4_qkv(const void* qw, const void* kw, const void* vw, const __half* input,
    float* q, float* k, float* v, int M, int K, void* scratch, size_t capacity,
    cudaStream_t st, cudaStream_t aux, bool parallel, cudaEvent_t ready, cudaEvent_t done) {
    static const bool enabled = std::getenv("PIPE2_NVF4_SHARE_QKV") != nullptr;
    if (!enabled || !nvf4_on() || nvf4_check_on() || M < 16 || (K & 63) || !scratch) return false;
    const auto& weights = nvf4_map();
    auto wq = weights.find(qw), wk = weights.find(kw), wv = weights.find(vw);
    if (wq == weights.end() || wk == weights.end() || wv == weights.end()) return false;
    const int tiles = (M + 7) / 8;
    const size_t words = (size_t)tiles * (K / 64) * 144;
    if ((words + (size_t)tiles * 8) * sizeof(uint32_t) > capacity) return false;
    auto* packed = static_cast<uint32_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(packed + words);
    quant_x_nvf4x2_tile_kernel<<<tiles, 256, 0, st>>>(input, packed, scales, M, K);
    if (parallel) {
        cudaEventRecord(ready, st);
        cudaStreamWaitEvent(aux, ready, 0);
    }
    cudaStream_t kv_stream = parallel ? aux : st;
    nvf4_multiply<false>(wk->second, packed, scales, k, M, 512, K, 1.0f, kv_stream);
    nvf4_multiply<false>(wv->second, packed, scales, v, M, 512, K, 1.0f, kv_stream);
    if (parallel) cudaEventRecord(done, aux);
    nvf4_multiply<false>(wq->second, packed, scales, q, M, 8192, K, 1.0f, st);
    if (parallel) cudaStreamWaitEvent(st, done, 0);
    return true;
}

template <bool OUT_H16>
static bool try_gemm_nvf4(const void* W_q4, const __half* X, void* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    if (!nvf4_on() || M < 16 || (N & 127) || (K & 63)) return false;
    auto it = nvf4_map().find(W_q4);
    if (it == nvf4_map().end()) return false;
    static uint8_t* s_buf = nullptr; static size_t s_cap = 0;
    const int n_mt = (M + 7) >> 3;
    size_t need = (size_t)n_mt * (K >> 6) * 144 * 4 + 256 + (size_t)n_mt * 8 * 4;
    if (need > s_cap) { cudaStreamSynchronize(stream); if (s_buf) cudaFree(s_buf); cudaMalloc(&s_buf, need); s_cap = need; }
    uint32_t* Xq = reinterpret_cast<uint32_t*>(s_buf);
    float* xs = reinterpret_cast<float*>(s_buf + (size_t)n_mt * (K >> 6) * 144 * 4 + 256);
    quant_x_nvf4x2_tile_kernel<<<n_mt, 256, 0, stream>>>(X, Xq, xs, M, K);
    nvf4_multiply<OUT_H16>(it->second, Xq, xs, Y, M, N, K, scale, stream);
    return true;
}

void launch_gemm_q4h64_tile16_tc(
    void* cublas_handle, const void* W_tile, __half* W_fp16_scratch,
    const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    if (nvf4_check_on() && !g_nvf4_in_check && nvf4_map().count(W_tile)) {
        static int calls = 0;
        float* ref = nullptr; cudaMalloc(&ref, (size_t)M * N * 4);
        g_nvf4_in_check = true; launch_gemm_q4h64_tile16_tc(cublas_handle, W_tile, W_fp16_scratch, X_h16, ref, M, N, K, scale, stream); g_nvf4_in_check = false;
        try_gemm_nvf4<false>(W_tile, X_h16, Y, M, N, K, scale, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> a((size_t)M * N), r((size_t)M * N);
        cudaMemcpy(a.data(), Y, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(r.data(), ref, r.size() * 4, cudaMemcpyDeviceToHost); cudaFree(ref);
        double e = 0, n2 = 0; for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - r[i]; e += d * d; n2 += (double)r[i] * r[i]; }
        if (calls++ < 40) printf("[nvf4 chk f32] M=%d N=%d K=%d rel=%.4f\n", M, N, K, sqrt(e / (n2 + 1e-30)));
        return;
    }
    if (!g_nvf4_in_check && try_gemm_nvf4<false>(W_tile, X_h16, Y, M, N, K, scale, stream)) return;
    if (!cublas_handle || !W_fp16_scratch || M < 16) {
        launch_gemm_q4h64_tile16_h16(W_tile, X_h16, Y, M, N, K, scale, stream);
        return;
    }
    if (own_gemm_mode() == 2 && N <= own_gemm_max_n() && (N & 15) == 0 && (K & 63) == 0) { launch_gemm_q4t_f8<false>(W_tile, X_h16, W_fp16_scratch, Y, M, N, K, scale, stream); return; }
    if (own_gemm_on() && N <= own_gemm_max_n() && (N & 15) == 0 && (K & 63) == 0) { launch_gemm_q4t_mma<false>(W_tile, X_h16, Y, M, N, K, scale, stream); return; }
    launch_dequant_q4h64_tile16_to_fp16(W_tile, W_fp16_scratch, N, K, stream);
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    float alpha = scale, beta = 0.0f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &alpha,
                 W_fp16_scratch, CUDA_R_16F, K,
                 X_h16,          CUDA_R_16F, K,
                 &beta,
                 Y,              CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void launch_gemm_q4h64_tile16_tc_h16(
    void* cublas_handle, const void* W_tile, __half* W_fp16_scratch,
    const __half* X_h16, __half* Y_h16, int M, int N, int K, float scale, cudaStream_t stream) {
    if (nvf4_check_on() && !g_nvf4_in_check && nvf4_map().count(W_tile)) { // 診断: cuBLAS の結果と比べる
        static int calls = 0;
        __half* ref = nullptr; cudaMalloc(&ref, (size_t)M * N * 2);
        g_nvf4_in_check = true; launch_gemm_q4h64_tile16_tc_h16(cublas_handle, W_tile, W_fp16_scratch, X_h16, ref, M, N, K, scale, stream); g_nvf4_in_check = false;
        try_gemm_nvf4<true>(W_tile, X_h16, Y_h16, M, N, K, scale, stream);
        cudaStreamSynchronize(stream);
        std::vector<__half> a((size_t)M * N), r((size_t)M * N);
        cudaMemcpy(a.data(), Y_h16, a.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(r.data(), ref, r.size() * 2, cudaMemcpyDeviceToHost); cudaFree(ref);
        double e = 0, n2 = 0; for (size_t i = 0; i < a.size(); ++i) { double d = (double)__half2float(a[i]) - __half2float(r[i]); e += d * d; n2 += (double)__half2float(r[i]) * __half2float(r[i]); }
        if (calls++ < 40) printf("[nvf4 chk h16] M=%d N=%d K=%d rel=%.4f\n", M, N, K, sqrt(e / (n2 + 1e-30)));
        return;
    }
    if (!g_nvf4_in_check && try_gemm_nvf4<true>(W_tile, X_h16, Y_h16, M, N, K, scale, stream)) return;
    if (own_gemm_mode() == 2 && N <= own_gemm_max_n() && (N & 15) == 0 && (K & 63) == 0) { launch_gemm_q4t_f8<true>(W_tile, X_h16, W_fp16_scratch, Y_h16, M, N, K, scale, stream); return; }
    if (own_gemm_on() && N <= own_gemm_max_n() && (N & 15) == 0 && (K & 63) == 0) { launch_gemm_q4t_mma<true>(W_tile, X_h16, Y_h16, M, N, K, scale, stream); return; }
    launch_dequant_q4h64_tile16_to_fp16(W_tile, W_fp16_scratch, N, K, stream);
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(h, stream);
    __half alpha = __float2half(scale), beta = __float2half(0.0f);
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &alpha,
                 W_fp16_scratch, CUDA_R_16F, K,
                 X_h16,          CUDA_R_16F, K,
                 &beta,
                 Y_h16,          CUDA_R_16F, N,
                 CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

__global__ void gather_q4h64_tile16_rows_kernel(
    const TileQ4H64_16* __restrict__ src_tile,
    const int32_t*      __restrict__ row_ids,
    BlockQ4H64*         __restrict__ dst_blk,
    int n_rows, int n_blks) {
    int i = blockIdx.x;
    if (i >= n_rows) return;
    int src_row = row_ids[i];
    int rt = src_row >> 4;
    int r  = src_row & 15;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        const TileQ4H64_16* tile = src_tile + (size_t)rt * n_blks + b;
        BlockQ4H64* out = dst_blk + (size_t)i * n_blks + b;
        out->d_fp16 = tile->d_fp16[r];
        for (int j = 0; j < 32; ++j) out->qs[j] = tile->qs[r][j];
    }
}

void launch_gather_q4h64_tile16_rows(const void* src_tile, const int32_t* row_ids, void* dst_blk, int n_rows, int K, cudaStream_t stream) {
    int n_blks = K >> 6;
    gather_q4h64_tile16_rows_kernel<<<n_rows, 32, 0, stream>>>(
        reinterpret_cast<const TileQ4H64_16*>(src_tile), row_ids, reinterpret_cast<BlockQ4H64*>(dst_blk), n_rows, n_blks);
}

// 単体の速さ (DLL から呼ぶ): 乱数の KV (行 0 の位置 ctx) で、旧カーネル・分割版 (q 回転 / 部分 / 統合) を iters 回ずつ測る。
// out: [0] 旧 ms、[1] q 回転 ms、[2] 部分 ms、[3] 統合 ms、[4] 分割の合計 ms (3 つを続けて流した時間)、
//      [5] 部分カーネルのレジスタ数、[6] ローカルメモリ (spill) B/スレッド、[7] 共有メモリ B、[8] SM あたりの同時ブロック数、[9] 部分カーネルが読む KV の量 (MiB、理論値)
extern "C" __declspec(dllexport) int pipe2_attn_bench(int ctx, int M, int width, int share, int iters, double* out) {
    const int n_tok = ctx + M;
    BlockQ4H64 *kc = nullptr, *vc = nullptr; float *q = nullptr, *o = nullptr; int32_t* dp = nullptr;
    cudaMalloc(&kc, (size_t)n_tok * 8 * sizeof(BlockQ4H64)); cudaMalloc(&vc, (size_t)n_tok * 8 * sizeof(BlockQ4H64));
    cudaMalloc(&q, (size_t)M * 8192 * 4); cudaMalloc(&o, (size_t)M * 4096 * 4); cudaMalloc(&dp, 4);
    attn_selftest_fill_kernel<<<dim3(n_tok, 2), 256>>>(kc, n_tok, 1u); attn_selftest_fill_kernel<<<dim3(n_tok, 2), 256>>>(vc, n_tok, 2u);
    cudaMemset(q, 0, (size_t)M * 8192 * 4); cudaMemcpy(dp, &ctx, 4, cudaMemcpyHostToDevice);
    int sw = g_as_w, sm = g_as_maxm, sn = g_as_nsplit, ss = g_as_share; float *sq = g_as_qrot, *so = g_as_po, *sl = g_as_pml;
    g_as_w = 0; attn_split_configure(width, 32768, 8); g_as_share = share;
    int eff = (M == 1 && share == 2) ? 0 : share;
    cudaEvent_t e[5]; for (auto& x : e) cudaEventCreate(&x);
    float t_old = 0, t_q = 0, t_p = 0, t_c = 0, t_all = 0, ms;
    for (int it = -2; it < iters; ++it) {   // 最初の 2 回は暖機
        cudaEventRecord(e[0]);
        if (M == 1) gqa_decode_kernel_ext(q, kc, vc, o, dp, 1.0f / 16.0f, 0); else gqa_batched_kernel<<<dim3(16, M), 256>>>(q, kc, vc, o, M, 0, dp, 1.0f / 16.0f);
        cudaEventRecord(e[1]);
        attn_split_qrot_kernel<<<dim3(16, M), 256>>>(q, g_as_qrot, 1.0f / 16.0f);
        cudaEventRecord(e[2]);
        if (!launch_share_dispatch(eff, M, dp, kc, vc, 0)) attn_split_part_kernel<<<dim3(16, g_as_nsplit, M), 256>>>(g_as_qrot, kc, vc, g_as_po, g_as_pml, dp, g_as_w, g_as_nsplit);
        cudaEventRecord(e[3]);
        attn_split_combine_kernel<<<dim3(16, M), 256>>>(g_as_po, g_as_pml, o, g_as_nsplit);
        cudaEventRecord(e[4]); cudaEventSynchronize(e[4]);
        if (it < 0) continue;
        cudaEventElapsedTime(&ms, e[0], e[1]); t_old += ms; cudaEventElapsedTime(&ms, e[1], e[2]); t_q += ms;
        cudaEventElapsedTime(&ms, e[2], e[3]); t_p += ms; cudaEventElapsedTime(&ms, e[3], e[4]); t_c += ms; cudaEventElapsedTime(&ms, e[1], e[4]); t_all += ms;
    }
    out[0] = t_old / iters; out[1] = t_q / iters; out[2] = t_p / iters; out[3] = t_c / iters; out[4] = t_all / iters;
    cudaFuncAttributes fa{}; const void* fn = (const void*)attn_split_part_kernel; int H = 16, R = 1;
    if (eff == 1) { fn = (const void*)attn_share_part_kernel<8, 1>; H = 2; }
    else if (eff == 2) { fn = M <= 2 ? (const void*)attn_share_part_kernel<1, 2> : M <= 4 ? (const void*)attn_share_part_kernel<1, 4> : (const void*)attn_share_part_kernel<1, 8>; R = M <= 2 ? 2 : M <= 4 ? 4 : 8; }
    else if (eff == 3) { fn = (const void*)attn_share_part_kernel<8, 2>; H = 2; R = 2; }
    else if (eff == 4) { fn = M == 1 ? (const void*)attn_share_part_kernel<4, 1> : (const void*)attn_share_part_kernel<8, 1>; H = M == 1 ? 4 : 2; }
    else if (eff == 5) { fn = M == 1 ? (const void*)attn_share_part_kernel<2, 1> : (const void*)attn_share_part_kernel<8, 1>; H = M == 1 ? 8 : 2; }
    cudaFuncGetAttributes(&fa, fn); int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 256, 0);
    out[5] = fa.numRegs; out[6] = (double)fa.localSizeBytes; out[7] = (double)fa.sharedSizeBytes; out[8] = nb;
    // KV を読む回数 = ブロックの (ヘッド方向の数) × (行方向の数)。1 トークン・1 KV ヘッドの K+V = 272 B
    double reads = (eff == 0) ? 16.0 / 2.0 * M : (eff == 1 ? 1.0 * M : (eff == 2 ? 8.0 * ((M + R - 1) / R) : eff == 3 ? 1.0 * ((M + R - 1) / R) : (M == 1 ? H / 2.0 : 1.0 * M)));   // B4/B2 の M=1: 1 KV ヘッドを 8/共有数 回読む
    out[9] = (double)(ctx + M) * 2 * 272 * reads / 1048576.0;
    for (auto& x : e) cudaEventDestroy(x);
    cudaFree(g_as_qrot); cudaFree(g_as_po); cudaFree(g_as_pml);
    g_as_w = sw; g_as_maxm = sm; g_as_nsplit = sn; g_as_share = ss; g_as_qrot = sq; g_as_po = so; g_as_pml = sl;
    cudaFree(kc); cudaFree(vc); cudaFree(q); cudaFree(o); cudaFree(dp);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}


// B4 / M=1 wave-model bench (2026-12-14 Codex): real split grid (max_ctx 32768), random KV, part and combine timed separately, old kernel not run.
// out: [0] part median ms, [1] part min ms, [2] combine median ms, [3] qrot median ms, [4] regs, [5] local B, [6] static shared B, [7] max active blocks/SM,
//      [8] SM count, [9] launched part blocks, [10] active part blocks (splits that hold tokens), [11] split count,
//      [12] part p10, [13] part p90, [14] part max, [15] (qrot+part+combine) median, [16] split width used. bal: 0 = current, 54 = PIPE2_ATTN_BAL54
extern "C" __declspec(dllexport) int pipe2_attn_bench_b4(int len, int width, int iters, unsigned qseed, int bal, double* out) {
    if (len < 1 || len > 32768 || iters < 1 || (bal != 0 && (bal != 54 || width != 512))) return 1;
    BlockQ4H64 *kc = nullptr, *vc = nullptr; float *q = nullptr, *o = nullptr; int32_t* dp = nullptr;
    bool ok = cudaMalloc(&kc, (size_t)len * 8 * sizeof(BlockQ4H64)) == cudaSuccess && cudaMalloc(&vc, (size_t)len * 8 * sizeof(BlockQ4H64)) == cudaSuccess
        && cudaMalloc(&q, 8192 * 4) == cudaSuccess && cudaMalloc(&o, 4096 * 4) == cudaSuccess && cudaMalloc(&dp, 4) == cudaSuccess;
    int sw = g_as_w, sm = g_as_maxm, sn = g_as_nsplit; float *sq = g_as_qrot, *so = g_as_po, *sl = g_as_pml;
    g_as_w = 0; ok = ok && attn_split_configure(width, 32768, 8) > 0;
    if (ok) {
        attn_selftest_fill_kernel<<<dim3(len, 2), 256>>>(kc, len, 1u); attn_selftest_fill_kernel<<<dim3(len, 2), 256>>>(vc, len, 2u);
        std::vector<float> hq(8192, 0.0f);   // qseed 0 = zero Q, otherwise fixed-seed pseudo random in [-1, 1)
        if (qseed) { unsigned x = qseed; for (auto& v : hq) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = ((x & 0xFFFFFF) / 16777216.0f - 0.5f) * 2.0f; } }
        const int ctx = len - 1;
        ok = cudaMemcpy(q, hq.data(), 8192 * 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(dp, &ctx, 4, cudaMemcpyHostToDevice) == cudaSuccess;
        cudaEvent_t e[4] = {}; for (auto& x : e) ok = ok && cudaEventCreate(&x) == cudaSuccess;
        std::vector<float> tq, tp, tc; float ms;
        auto rec = [&](int i) { ok = ok && cudaEventRecord(e[i]) == cudaSuccess; };
        auto el = [&](int a, std::vector<float>& v) { ms = -1.0f; ok = ok && cudaEventElapsedTime(&ms, e[a], e[a + 1]) == cudaSuccess && std::isfinite(ms) && ms > 0.0f; v.push_back(ms); };
        std::vector<float> tt;
        for (int it = -5; ok && it < iters; ++it) {
            rec(0); attn_split_qrot_kernel<<<dim3(16, 1), 256>>>(q, g_as_qrot, 1.0f / 16.0f);
            rec(1); if (bal) launch_share_part<4, 1, 54>(1, dp, kc, vc, 0); else launch_share_part<4, 1>(1, dp, kc, vc, 0);
            rec(2); attn_split_combine_kernel<<<dim3(16, 1), 256>>>(g_as_po, g_as_pml, o, g_as_nsplit);
            rec(3); ok = ok && cudaEventSynchronize(e[3]) == cudaSuccess;
            if (it < 0) continue;
            el(0, tq); el(1, tp); el(2, tc); tt.push_back(tq.back() + tp.back() + tc.back());
        }
        for (auto& x : e) if (x) cudaEventDestroy(x);
        ok = ok && (int)tp.size() == iters;
        if (ok) {
        std::sort(tq.begin(), tq.end()); std::sort(tp.begin(), tp.end()); std::sort(tc.begin(), tc.end()); std::sort(tt.begin(), tt.end());
        const void* fn = bal ? (const void*)attn_share_part_kernel<4, 1, 54> : (const void*)attn_share_part_kernel<4, 1>;
        cudaFuncAttributes fa{}; int nb = 0, dev = 0, sms = 0;
        ok = cudaFuncGetAttributes(&fa, fn) == cudaSuccess && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 256, 0) == cudaSuccess
            && cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nb > 0 && sms > 0;
        out[0] = tp[iters / 2]; out[1] = tp[0]; out[2] = tc[iters / 2]; out[3] = tq[iters / 2];
        out[4] = fa.numRegs; out[5] = (double)fa.localSizeBytes; out[6] = (double)fa.sharedSizeBytes; out[7] = nb; out[8] = sms;
        const int w_eff = pipe2_attn_bal_width(len, width, bal);
        out[9] = 4.0 * g_as_nsplit; out[10] = 4.0 * ((len + w_eff - 1) / w_eff); out[11] = g_as_nsplit;
        out[12] = tp[iters / 10]; out[13] = tp[iters * 9 / 10]; out[14] = tp[iters - 1]; out[15] = tt[iters / 2]; out[16] = w_eff;
        }
        cudaFree(g_as_qrot); cudaFree(g_as_po); cudaFree(g_as_pml);
    }
    g_as_w = sw; g_as_maxm = sm; g_as_nsplit = sn; g_as_qrot = sq; g_as_po = so; g_as_pml = sl;
    cudaFree(kc); cudaFree(vc); cudaFree(q); cudaFree(o); cudaFree(dp);
    return ok && cudaGetLastError() == cudaSuccess ? 0 : 1;
}


// B8 と B4/B2 の出力の一致 (2026-12-13 Codex): 同じ q・KV・作業領域 (32K・M8 で確保) で方式 sa と sb を流し、出力の最大絶対差と NaN/Inf 数を返す
extern "C" __declspec(dllexport) int pipe2_attn_share_eq(int ctx, int M, int width, int sa, int sb, int pre_ctx, double* out) {
    const int n_tok = std::max(ctx + M, pre_ctx > 0 ? pre_ctx + M : 0);
    BlockQ4H64 *kc = nullptr, *vc = nullptr; float *q = nullptr, *oa = nullptr, *ob = nullptr; int32_t* dp = nullptr;
    cudaMalloc(&kc, (size_t)n_tok * 2 * 4 * sizeof(BlockQ4H64)); cudaMalloc(&vc, (size_t)n_tok * 2 * 4 * sizeof(BlockQ4H64));
    cudaMalloc(&q, (size_t)M * 8192 * 4); cudaMalloc(&oa, (size_t)M * 4096 * 4); cudaMalloc(&ob, (size_t)M * 4096 * 4); cudaMalloc(&dp, 4);
    attn_selftest_fill_kernel<<<dim3(n_tok, 2), 256>>>(kc, n_tok, 12345u);
    attn_selftest_fill_kernel<<<dim3(n_tok, 2), 256>>>(vc, n_tok, 67890u);
    std::vector<float> hq((size_t)M * 8192); unsigned x = 777u;
    for (auto& v : hq) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = ((x & 0xFFFFFF) / 16777216.0f - 0.5f) * 2.0f; }
    cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
    int sw = g_as_w, sm = g_as_maxm, sn = g_as_nsplit, ss = g_as_share, sbal = g_as_bal; float *sq = g_as_qrot, *so = g_as_po, *sl = g_as_pml;
    g_as_w = 0; attn_split_configure(width, 32768, 8);
    auto run = [&](int sh, float* o) {
        g_as_share = sh % 100; g_as_bal = sh >= 100 ? 54 : 0;   // share + 100 = with PIPE2_ATTN_BAL54
        if (pre_ctx > 0) { int p = pre_ctx; cudaMemcpy(dp, &p, 4, cudaMemcpyHostToDevice); launch_attn_split(q, kc, vc, o, M, dp, 1.0f / 16.0f, 0, true); }
        cudaMemcpy(dp, &ctx, 4, cudaMemcpyHostToDevice); launch_attn_split(q, kc, vc, o, M, dp, 1.0f / 16.0f, 0, true);
    };
    run(sa, oa); run(sb, ob); cudaDeviceSynchronize();
    std::vector<float> ha((size_t)M * 4096), hb((size_t)M * 4096);
    cudaMemcpy(ha.data(), oa, ha.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hb.data(), ob, hb.size() * 4, cudaMemcpyDeviceToHost);
    double mx = 0; int bad = 0, neq = 0;
    for (size_t i = 0; i < ha.size(); ++i) { if (!std::isfinite(ha[i]) || !std::isfinite(hb[i])) ++bad; double d = std::fabs((double)ha[i] - hb[i]); if (d > mx) mx = d; if (ha[i] != hb[i]) ++neq; }
    double se = 0, sr = 0; for (size_t i = 0; i < ha.size(); ++i) { double d = (double)ha[i] - hb[i]; se += d * d; sr += (double)ha[i] * ha[i]; }
    out[0] = mx; out[1] = bad; out[2] = neq; out[3] = std::sqrt(se / std::max(sr, 1e-30));
    cudaFree(g_as_qrot); cudaFree(g_as_po); cudaFree(g_as_pml);
    g_as_w = sw; g_as_maxm = sm; g_as_nsplit = sn; g_as_share = ss; g_as_bal = sbal; g_as_qrot = sq; g_as_po = so; g_as_pml = sl;
    cudaFree(kc); cudaFree(vc); cudaFree(q); cudaFree(oa); cudaFree(ob); cudaFree(dp);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}


// ---- HC 融合 V2 の試験 (2026-12-13): 乱数の重み・入力で 未融合 / V1 / V2 を比べ、Graph 連続再生の安定性と速さを測る ----
// out: [0..5] V2 regs, spill, occ, grid, cond, V1 grid / [6..8] V2 と V1 の不一致要素数 (Y, mixed, mixed_h16)
//      [9..11] V2 と未融合の不一致要素数 / [12] Graph 再生で 1 回目と違った回数 / [13] 再生後のカウンタ残り (非 0 の数)
//      [14] V1 µs/回 [15] V2 µs/回 (Graph 内で連続 iters 回) [16] 未融合 µs/回 [17] V1 と未融合の不一致 (mixed_h16)
int hc_fuse_v2_test_impl(int N, int reps, int iters, unsigned seed, double* out) {
    set_quant_luts(true, true);   // 2026-12-14: 表を入れないと重みがすべて 0 の試験になる (hc6 はこの状態だったとみられる)
    const int K = 8192, D = 2048, nbk = K >> 6;
    size_t wdn = (size_t)N * nbk, wup = (size_t)4 * D * 4;
    std::vector<BlockQ4H64> hdn(wdn), hup(wup);
    std::vector<__half> hx(K); std::vector<float> hxn(4 * D);
    uint32_t r = seed ? seed : 12345u;
    auto rnd = [&]() { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
    auto frnd = [&]() { return (float)((rnd() & 0xFFFFFF) / 16777216.0 * 2.0 - 1.0); };
    for (auto* v : {&hdn, &hup}) for (auto& b : *v) { b.d_fp16 = __half_as_ushort(__float2half(0.002f + 0.01f * fabsf(frnd()))); for (auto& q : b.qs) q = (uint8_t)rnd(); }
    for (auto& x : hx) x = __float2half(frnd() * 2.0f);
    for (auto& x : hxn) x = frnd() * 3.0f;
    BlockQ4H64 *d_dn, *d_up; __half *d_x, *d_lo, *d_mh[3]; float *d_xn, *d_Y[3], *d_mx[3];
    cudaMalloc(&d_dn, wdn * sizeof(BlockQ4H64)); cudaMalloc(&d_up, wup * sizeof(BlockQ4H64));
    cudaMalloc(&d_x, K * 2); cudaMalloc(&d_lo, 256 * 2); cudaMalloc(&d_xn, 4 * D * 4);
    for (int i = 0; i < 3; ++i) { cudaMalloc(&d_Y[i], 260 * 4); cudaMalloc(&d_mx[i], D * 4); cudaMalloc(&d_mh[i], D * 2);
        cudaMemset(d_Y[i], 0, 260 * 4); cudaMemset(d_mx[i], 0, D * 4); cudaMemset(d_mh[i], 0, D * 2); }
    cudaMemcpy(d_dn, hdn.data(), wdn * sizeof(BlockQ4H64), cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, hup.data(), wup * sizeof(BlockQ4H64), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, hx.data(), K * 2, cudaMemcpyHostToDevice); cudaMemcpy(d_xn, hxn.data(), 4 * D * 4, cudaMemcpyHostToDevice);
    cudaStream_t st; cudaStreamCreate(&st);
    HcV2Info I = hc_v2_info(); int G1 = hc_m1_fused_grid();
    out[0] = I.regs; out[1] = I.spill; out[2] = I.occ; out[3] = I.grid; out[4] = hc_v2_cond(N, D); out[5] = G1;
    auto run_ref = [&](int k) { launch_hc_down_silu_fwht_m1(d_dn, d_x, d_Y[k], d_lo, N, K, 0.25f, st); launch_hc_up_pre_mix_batched_h16(d_up, d_lo, d_xn, d_mx[k], d_mh[k], 1, D, st); };
    auto run_v1 = [&](int k) { hc_m1_fused_kernel<<<G1, 256, 0, st>>>(d_dn, d_x, d_Y[k], N, K, 0.25f, d_up, d_xn, d_mx[k], d_mh[k], D); };
    auto run_v2 = [&](int k) { launch_hc_m1_fused_v2_raw(d_dn, d_x, d_Y[k], N, K, 0.25f, d_up, d_xn, d_mx[k], d_mh[k], D, st); };
    run_ref(0); run_v1(1); run_v2(2); cudaStreamSynchronize(st);
    { std::vector<float> y0(N); if (cudaMemcpy(y0.data(), d_Y[0], N * 4, cudaMemcpyDeviceToHost) != cudaSuccess || std::all_of(y0.begin(), y0.end(), [](float v) { return v == 0.0f || !std::isfinite(v); })) return 5; }
    if (cudaGetLastError() != cudaSuccess) return -1;
    auto fetch = [&](int k, std::vector<uint32_t>& y, std::vector<uint32_t>& m, std::vector<uint16_t>& h) {
        y.resize(N); m.resize(D); h.resize(D);
        cudaMemcpy(y.data(), d_Y[k], N * 4, cudaMemcpyDeviceToHost); cudaMemcpy(m.data(), d_mx[k], D * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h.data(), d_mh[k], D * 2, cudaMemcpyDeviceToHost); };
    auto ndiff = [](auto& a, auto& b) { int n = 0; for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i]; return n; };
    std::vector<uint32_t> y0, m0, y1, m1, y2, m2; std::vector<uint16_t> h0, h1, h2;
    fetch(0, y0, m0, h0); fetch(1, y1, m1, h1); fetch(2, y2, m2, h2);
    out[6] = ndiff(y2, y1); out[7] = ndiff(m2, m1); out[8] = ndiff(h2, h1);
    out[9] = ndiff(y2, y0); out[10] = ndiff(m2, m0); out[11] = ndiff(h2, h0); out[17] = ndiff(h1, h0);
    // Graph に V2 を 1 回だけ捕捉 → reps 回連続再生、毎回 1 回目と比べる (出力は毎回 0 で消してから)
    cudaGraph_t g; cudaGraphExec_t ge; int bad = 0;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal); run_v2(2); cudaStreamEndCapture(st, &g); cudaGraphInstantiate(&ge, g, 0);
    for (int k = 0; k < reps; ++k) {
        cudaMemsetAsync(d_mh[2], 0, D * 2, st); cudaMemsetAsync(d_mx[2], 0, D * 4, st);
        cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
        std::vector<uint32_t> yy, mm; std::vector<uint16_t> hh; fetch(2, yy, mm, hh);
        if (ndiff(yy, y2) || ndiff(mm, m2) || ndiff(hh, h2)) ++bad;
    }
    out[12] = bad;
    unsigned cnt[66]; cudaMemcpyFromSymbol(cnt, g_hc_v2_arrive, 4); cudaMemcpyFromSymbol(cnt + 1, g_hc_v2_done, 4); cudaMemcpyFromSymbol(cnt + 2, g_hc_v2_chunk, 64 * 4);
    int nz = 0; for (int i = 0; i < 66; ++i) nz += cnt[i] != 0; out[13] = nz;
    // 速さ: 各方式を iters 回並べた Graph を 1 本作って再生 (起動の隙間を除く)
    auto time_graph = [&](auto fn) {
        cudaGraph_t gg; cudaGraphExec_t gx; cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        for (int k = 0; k < iters; ++k) fn(2);
        cudaStreamEndCapture(st, &gg); cudaGraphInstantiate(&gx, gg, 0);
        cudaGraphLaunch(gx, st); cudaStreamSynchronize(st);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float best = 1e30f;
        for (int t = 0; t < 5; ++t) { cudaEventRecord(a, st); cudaGraphLaunch(gx, st); cudaEventRecord(b, st); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms; }
        cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(gx); cudaGraphDestroy(gg);
        return best * 1000.0 / iters; };
    out[14] = time_graph(run_v1); out[15] = time_graph(run_v2); out[16] = time_graph(run_ref);
    int err = cudaGetLastError() != cudaSuccess;
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
    cudaFree(d_dn); cudaFree(d_up); cudaFree(d_x); cudaFree(d_lo); cudaFree(d_xn);
    for (int i = 0; i < 3; ++i) { cudaFree(d_Y[i]); cudaFree(d_mx[i]); cudaFree(d_mh[i]); }
    return err ? -2 : 0;
}

} // namespace pipe2

extern "C" __declspec(dllexport) int pipe2_hc_fuse_v2_test(int N, int reps, int iters, unsigned seed, double* out) { return pipe2::hc_fuse_v2_test_impl(N, reps, iters, seed, out); }

// ---- 単体試験 (2026-12-13): GDN の prefill 試作 (FUSE_NORM・BA8) が旧経路とビット一致か。乱数の入力を GPU で作る ----
namespace pipe2 {
__global__ void gdn_test_fill_kernel(float* p, size_t n, unsigned seed, float scale) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned x = (unsigned)i * 2654435761u ^ seed; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
    p[i] = ((x & 0xffffff) / 16777216.0f - 0.5f) * scale;
}
__global__ void gdn_test_f2bf_kernel(const float* a, __nv_bfloat16* b, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) b[i] = __float2bfloat16(a[i]); }
__global__ void gdn_test_f2h_kernel(const float* a, __half* b, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) b[i] = __float2half(a[i]); }
}
// out[11]: 8 FUSE_OUT の不一致数、9 旧 (norm+WHT) µs、10 新 µs
// out[8]: 0 FUSE_NORM の不一致数、1 最大差、2 BA8 の不一致数、3 最大差、4 旧 conv+norm µs、5 新 µs、6 旧 ba µs、7 新 ba µs
// ---- MoE gate/up + WHT 融合の単体試験 (2026-12-14): 今の 64 行 gate/up + fwht_128_warp_h16 と融合版を同じ乱数入力で比べる ----
namespace pipe2 {
__global__ void guwht_test_fill_tiles(TileQ3H128_16* w, size_t n, unsigned sd) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    uint32_t* p = reinterpret_cast<uint32_t*>(w + i);
    for (int q = 0; q < (int)(sizeof(TileQ3H128_16) / 4); ++q) { uint32_t h = (uint32_t)(i * 2654435761u) ^ (q * 40503u) ^ sd; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; p[q] = h; }
    for (int r = 0; r < 16; ++r) { uint32_t h = (uint32_t)(i * 16 + r) * 2246822519u ^ sd; h ^= h >> 16; w[i].d_fp16[r] = __half_as_ushort(__float2half(0.004f + 0.004f * (h & 7))); }
}
__global__ void guwht_test_fill_x(__half* x, size_t n, unsigned sd) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    uint32_t h = (uint32_t)i * 2654435761u ^ sd; h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
    x[i] = __float2half(((h & 0xFFFF) / 32768.f - 1.f) * 2.f);
}
__global__ void guwht_test_fill_ids(int32_t* ids, float* w, int M, unsigned sd) {   // トークンごとに異なる 8 expert。半分のトークンは少数の expert に偏らせる (実データの偏りに近づける)
    int m = blockIdx.x * blockDim.x + threadIdx.x; if (m >= M) return;
    uint32_t h = (uint32_t)m * 2654435761u ^ sd; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    int base = (h & 1) ? (int)((h >> 8) % 6) : (int)((h >> 8) % 256);
    for (int j = 0; j < 8; ++j) { ids[m * 8 + j] = (base + j * 37) & 255; w[m * 8 + j] = 0.125f; }
}
__global__ void guwht_test_cmp(const __half* a, const __half* b, size_t n, unsigned long long* bad, unsigned long long* nonfin) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned short x = __half_as_ushort(a[i]), y = __half_as_ushort(b[i]);
    if (x != y) atomicAdd(bad, 1ull);
    if (!isfinite(__half2float(b[i]))) atomicAdd(nonfin, 1ull);
}
}  // namespace pipe2
// out[0] 不一致の要素数、out[1] 今の版 (gate/up + WHT) の平均 ms、out[2] 融合版の平均 ms、out[3] 融合版の NaN/Inf の数、out[4] チャンク数、out[5] 16 件以下のチャンク数
extern "C" __declspec(dllexport) int pipe2_moe_guwht_test(int M, unsigned seed, int reps, float* out) {
    using namespace pipe2;
    const int n_ff = 512, n_embd = 2048, NE = 256;
    const size_t nt = (size_t)NE * (n_ff / 16) * (n_embd / 128), ne = (size_t)M * 8 * n_ff;
    TileQ3H128_16 *wg, *wu; __half *x, *hA, *hB; float *inter, *tw; int32_t *ids, *sc; unsigned long long* cnt;
    const size_t sc_n = WMMA_OFF_W + 32768 + 64;
    if (cudaMalloc(&wg, nt * sizeof(TileQ3H128_16)) || cudaMalloc(&wu, nt * sizeof(TileQ3H128_16)) || cudaMalloc(&x, (size_t)M * n_embd * 2)
        || cudaMalloc(&hA, ne * 2) || cudaMalloc(&hB, ne * 2) || cudaMalloc(&inter, ne * 4) || cudaMalloc(&tw, (size_t)M * 32) || cudaMalloc(&ids, (size_t)M * 32)
        || cudaMalloc(&sc, sc_n * 4) || cudaMalloc(&cnt, 16)) return -1;
    guwht_test_fill_tiles<<<(unsigned)((nt + 255) / 256), 256>>>(wg, nt, seed); guwht_test_fill_tiles<<<(unsigned)((nt + 255) / 256), 256>>>(wu, nt, seed ^ 0x9e3779b9u);
    guwht_test_fill_x<<<(unsigned)(((size_t)M * n_embd + 255) / 256), 256>>>(x, (size_t)M * n_embd, seed + 7);
    guwht_test_fill_ids<<<(M + 127) / 128, 128>>>(ids, tw, M, seed + 11);
    int max_ch = M * 8; if (max_ch > M * 8 / 32 + 256) max_ch = M * 8 / 32 + 256;
    moe_group_experts_wmma_kernel<32><<<1, 256>>>(ids, tw, sc, M);
    cudaMemset(hA, 0x00, ne * 2); cudaMemset(hB, 0xFF, ne * 2);   // 書かれない場所があれば不一致になる
    auto runA = [&]() { launch_q3_gu_mma(wg, wu, x, sc, inter, n_ff, n_embd, max_ch, 0); launch_fwht_128_h16(inter, hA, M * 8, n_ff, 0); };
    auto runB = [&]() { moe_q3h128_gu_mma2_wht_kernel<<<dim3(n_ff / 128, max_ch), 256>>>(wg, wu, x, sc, hB, n_ff, n_embd); };
    runA(); runB();
    if (cudaDeviceSynchronize() != cudaSuccess) return -2;
    cudaMemset(cnt, 0, 16);
    guwht_test_cmp<<<(unsigned)((ne + 255) / 256), 256>>>(hA, hB, ne, cnt, cnt + 1);
    unsigned long long hc[2]; cudaMemcpy(hc, cnt, 16, cudaMemcpyDeviceToHost);
    std::vector<int32_t> hs(WMMA_OFF_OFF); cudaMemcpy(hs.data(), sc, hs.size() * 4, cudaMemcpyDeviceToHost);
    int n16 = 0; for (int c = 0; c < hs[0]; ++c) n16 += hs[WMMA_OFF_CNT + c] <= 16;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float ta = 0, tb = 0, ms;
    for (int r = 0; r < reps; ++r) {   // 交互に測る
        cudaEventRecord(e0); runA(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); ta += ms;
        cudaEventRecord(e0); runB(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); tb += ms;
    }
    cudaError_t err = cudaDeviceSynchronize();
    out[0] = (float)hc[0]; out[1] = reps ? ta / reps : 0; out[2] = reps ? tb / reps : 0; out[3] = (float)hc[1]; out[4] = (float)hs[0]; out[5] = (float)n16;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(wg); cudaFree(wu); cudaFree(x); cudaFree(hA); cudaFree(hB); cudaFree(inter); cudaFree(tw); cudaFree(ids); cudaFree(sc); cudaFree(cnt);
    return err == cudaSuccess ? 0 : -3;
}
extern "C" __declspec(dllexport) int pipe2_gdn_proto_test(int M, int K, unsigned seed, int reps, float* out) {
    using namespace pipe2;
    float *qf, *cw, *cs, *o1, *o2, *xf, *wf, *y1, *y2; __half* qh; __nv_bfloat16* wb;
    size_t nq = (size_t)M * 12288, no = (size_t)M * 8192;
    if (cudaMalloc(&qf, nq * 4) || cudaMalloc(&qh, nq * 2) || cudaMalloc(&cw, 8192 * 16) || cudaMalloc(&cs, 8192 * 12) || cudaMalloc(&o1, no * 4) || cudaMalloc(&o2, no * 4)
        || cudaMalloc(&xf, (size_t)M * K * 4) || cudaMalloc(&wf, (size_t)64 * K * 4) || cudaMalloc(&wb, (size_t)64 * K * 2) || cudaMalloc(&y1, (size_t)M * 64 * 4) || cudaMalloc(&y2, (size_t)M * 64 * 4)) return -1;
    auto fill = [&](float* p, size_t n, unsigned sd, float sc) { gdn_test_fill_kernel<<<(unsigned)((n + 255) / 256), 256>>>(p, n, sd, sc); };
    fill(qf, nq, seed, 4.f); fill(cw, 8192 * 4, seed + 1, 1.f); fill(cs, 8192 * 3, seed + 2, 4.f); fill(xf, (size_t)M * K, seed + 3, 2.f); fill(wf, (size_t)64 * K, seed + 4, 0.1f);
    gdn_test_f2h_kernel<<<(unsigned)((nq + 255) / 256), 256>>>(qf, qh, nq); gdn_test_f2bf_kernel<<<(64 * K + 255) / 256, 256>>>(wf, wb, (size_t)64 * K);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float ms;
    const float eps = 1e-6f;
    auto old_conv = [&]() { gdn_conv_silu_2d_kernel<__half><<<dim3(8192 / 256, M), 256>>>(qh, cw, cs, o1, M); gdn_prep_qk_norm_kernel<<<dim3(32, M), 128>>>(o1, M, eps); };
    auto new_conv = [&]() { gdn_conv_silu_qknorm_kernel<__half><<<dim3(64, M), 128>>>(qh, cw, cs, o2, M, eps); };
    auto old_ba = [&]() { gemm_bf16_batched_wide_k_kernel<16, false><<<dim3(64, (M + 15) >> 4), 256>>>(wb, xf, y1, M, 64, K); };
    auto new_ba = [&]() { gemm_bf16_batched_rows_kernel<4, 8><<<dim3(8, (M + 3) / 4), 256>>>(wb, xf, y2, M, 64, K); };
    auto timeit = [&](auto f) { f(); cudaEventRecord(e0); for (int i = 0; i < reps; ++i) f(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); return 1000.f * ms / reps; };
    if ((M & 15) == 0) { /* 旧の EXACT 版は M%16==0 で選ばれる。足し順は同じなので false 版で比べる */ }
    out[4] = timeit(old_conv); out[5] = timeit(new_conv); out[6] = timeit(old_ba); out[7] = timeit(new_ba);
    if (cudaDeviceSynchronize() != cudaSuccess) return -2;
    auto cmp = [&](float* a, float* b, size_t n, float* cnt, float* mx) {
        std::vector<float> A(n), B(n); cudaMemcpy(A.data(), a, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(B.data(), b, n * 4, cudaMemcpyDeviceToHost);
        size_t c = 0; float m = 0; for (size_t i = 0; i < n; ++i) { if (memcmp(&A[i], &B[i], 4)) { ++c; m = fmaxf(m, fabsf(A[i] - B[i])); } } *cnt = (float)c; *mx = m; };
    cmp(o1, o2, no, out + 0, out + 1); cmp(y1, y2, (size_t)M * 64, out + 2, out + 3);
    {   // FUSE_OUT: o1 (M x 8192 の前半 4096 列を out_buf として使う) と qh (z) で比べる
        float* ob; __half *h1, *h2; size_t n4 = (size_t)M * 4096;
        cudaMalloc(&ob, n4 * 4); cudaMalloc(&h1, n4 * 2); cudaMalloc(&h2, n4 * 2);
        fill(ob, n4, seed + 5, 3.f); fill(cw, 128, seed + 6, 2.f);   // cw の先頭 128 を ssm_norm に流用
        float* ob2; cudaMalloc(&ob2, n4 * 4);
        auto old_out = [&]() { cudaMemcpyAsync(ob2, ob, n4 * 4, cudaMemcpyDeviceToDevice); gdn_out_norm_gate_kernel<__half><<<dim3(32, M), 128>>>(ob2, qh, cw, M, eps); launch_fwht_128_h16(ob2, h1, M, 4096, 0); };
        auto new_out = [&]() { cudaMemcpyAsync(ob2, ob, n4 * 4, cudaMemcpyDeviceToDevice); gdn_out_norm_gate_fwht_kernel<__half><<<dim3(32, M), 128>>>(ob2, qh, cw, h2, M, eps); };
        out[9] = timeit(old_out); out[10] = timeit(new_out);   // 両方に同じコピーの時間が入る
        cudaDeviceSynchronize();
        std::vector<uint16_t> A(n4), B(n4); cudaMemcpy(A.data(), h1, n4 * 2, cudaMemcpyDeviceToHost); cudaMemcpy(B.data(), h2, n4 * 2, cudaMemcpyDeviceToHost);
        size_t c = 0; for (size_t i = 0; i < n4; ++i) c += A[i] != B[i]; out[8] = (float)c;
        cudaFree(ob); cudaFree(ob2); cudaFree(h1); cudaFree(h2);
    }
    for (void* p : {(void*)qf, (void*)qh, (void*)cw, (void*)cs, (void*)o1, (void*)o2, (void*)xf, (void*)wf, (void*)wb, (void*)y1, (void*)y2}) cudaFree(p);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return 0;
}

#include "hc_diag.inl"   // HC 単体診断 (hcdiag1)
extern "C" __declspec(dllexport) int pipe2_hc_diag(int n, int rotate, const char* csv) { return pipe2::hc_diag_impl(n, rotate, csv); }

#include "qsa_decode.inl"   // 生成の QSA の単体試作 (2026-12-14、エンジンには未組み込み)
#include "qsa_engine.inl"   // 生成の QSA のエンジン側 (PIPE2_QSA_DECODE=1)
#include "qsa_verify.inl"   // 共通 QSA verify (M=2〜8、PIPE2_QSA_VERIFY=1、既定オフ)
extern "C" __declspec(dllexport) int pipe2_qsa_decode_diag(int n, const char* csv) { return pipe2::qsa_decode_diag_impl(n, csv); }

namespace pipe2 {
// ---- MTP の prefill 追いつき (バッチ、2026-12-16) ----
// cat[m*4+s] = [en[m] (2048), hn[m][s*2048..] (2048)]
__global__ void mtp_cat_kernel(const float* __restrict__ en, const float* __restrict__ hn, float* __restrict__ cat) {
    const int row = blockIdx.x, s = blockIdx.y; const float* e = en + (size_t)row * 2048; const float* h = hn + (size_t)row * 8192 + (size_t)s * 2048;
    float* o = cat + ((size_t)row * 4 + s) * 4096;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) { o[i] = e[i]; o[2048 + i] = h[i]; }
}
void launch_mtp_cat(const float* en, const float* hn, float* cat, int M, cudaStream_t st) { mtp_cat_kernel<<<dim3(M, 4), 256, 0, st>>>(en, hn, cat); }
// attention の K/V の正規化 + RoPE と KV の書き込みだけ (Attention の計算はしない)。q_full は使わない値を処理するだけ
void launch_mtp_rope_kv_write(float* q_full, float* k_cur, const float* v_cur, float* gate_out, const float* q_norm_w, const float* k_norm_w,
                              BlockQ4H64* k_cache, BlockQ4H64* v_cache, int M, int start_pos, float rope_base, float eps, cudaStream_t st) {
    qk_norm_rope_batched_kernel<<<dim3(18, M), 256, 0, st>>>(q_full, k_cur, gate_out, q_norm_w, k_norm_w, M, start_pos, nullptr, rope_base, eps);
    kv_write_batched_kernel<<<dim3(2, M), 256, 0, st>>>(k_cur, v_cur, k_cache, v_cache, M, start_pos, nullptr);
}
}  // namespace pipe2
