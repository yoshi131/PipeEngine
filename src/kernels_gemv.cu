#include "pipe2_kernels.cuh"

namespace pipe2 {

static __constant__ float c_q3_gemv_f[8] = {
    -4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f
};
static __constant__ float c_q4_gemv_f[16] = {
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f
};

void set_quant_luts_gemv(bool q3_is_lm, bool q4_is_lm) {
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
    cudaMemcpyToSymbol(c_q3_gemv_f, q3_is_lm ? kQ3LM : kQ3Lin, sizeof(kQ3Lin));
    cudaMemcpyToSymbol(c_q4_gemv_f, q4_is_lm ? kQ4LM : kQ4Lin, sizeof(kQ4Lin));
}

// --- 1. Q4H_G64 超高速 GEMV (SMEM 入力キャッシュ + 8 Warps/Block + 32-bit 4B ロード) ---
// 64要素 = BlockQ4H64 (34B: 2B fp16 scale + 32B nibbles)
// 1 Warp (32 threads) = 4 グループ (4 x 8 threads):
//   各スレッドが 4 bytes (8要素) を一括ロード → 8スレッドで 1 BlockQ4H64 (64要素) を処理！
//   1 Warp で 4 Blocks = 256 要素を一気に処理！
//   ※ K <= 8192 (32 KB) のときは x を SMEM に 1 回ロードして 8 Warps (8行) で完全共有！
template<int WARPS_PER_BLOCK>
__global__ void gemv_q4h64_fast_kernel(
    const BlockQ4H64* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, float scale_out) {
    extern __shared__ float s_x[];
    int tid = threadIdx.x;
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;

    // 入力ベクトル x[K] を float4 で協調ロード（K は 256 の倍数なので完全アライン）
    int k4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < k4; i += BLOCK_THREADS) {
        sx4[i] = x4[i];
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    int n_blocks = K >> 6; // K / 64 (必ず 4 の倍数)
    const BlockQ4H64* row_ptr = W + (size_t)row * n_blocks;

    // Warp 内 32 スレッドを 4 グループ (grp=0..3) × 8 スレッド (sub=0..7) に分割
    // sub (0..7) は qs[sub*4 .. sub*4+3] の 4 bytes (= 8要素) を担当
    int grp = lane >> 3; // 0..3
    int sub = lane & 7;  // 0..7
    float lut4 = c_q4_gemv_f[lane & 15];

    float acc = 0.0f;
    for (int b = grp; b < n_blocks; b += 4) {
        const BlockQ4H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));

        // 4 bytes (8 nibbles = 8 要素) を unaligned-safe にロード
        const uint8_t* qp = blk->qs + (sub << 2);
        uint32_t q4;
        memcpy(&q4, qp, 4);

        int k_base = (b << 6) + (sub << 3);
        float4 xv0 = *reinterpret_cast<const float4*>(s_x + k_base);
        float4 xv1 = *reinterpret_cast<const float4*>(s_x + k_base + 4);

        float sum8 = 0.0f;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4      ) & 0x0F) * xv0.x;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >>  4) & 0x0F) * xv0.y;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >>  8) & 0x0F) * xv0.z;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 12) & 0x0F) * xv0.w;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 16) & 0x0F) * xv1.x;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 20) & 0x0F) * xv1.y;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 24) & 0x0F) * xv1.z;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 28) & 0x0F) * xv1.w;
        acc += d * sum8;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) {
        y[row] = acc * scale_out;
    }
}

// K=8192 & 小 N (例: hc_*_down_inject N=260, K=8192) 向け高並列カーネル
// 1 Block (256 threads = 8 Warps) = 1 出力行を K 軸 8 分割並列で処理（SMEM ゼロ、36 SM フル稼働！）
__global__ void gemv_q4h64_wide_k_kernel(
    const BlockQ4H64* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, float scale_out) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x; // 0..255
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    int n_blocks = K >> 6; // 128 for K=8192
    const BlockQ4H64* row_ptr = W + (size_t)row * n_blocks;

    // 8 Warps × 4 groups/warp = 32 groups -> 各 group (8 threads) が 4 blocks 担当！
    int global_grp = (tid >> 3); // 0..31
    int sub        = (tid & 7);  // 0..7
    float lut4     = c_q4_gemv_f[lane & 15];

    float acc = 0.0f;
    for (int b = global_grp; b < n_blocks; b += 32) {
        const BlockQ4H64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        const uint8_t* qp = blk->qs + (sub << 2);
        uint32_t q4;
        memcpy(&q4, qp, 4);
        int k_base = (b << 6) + (sub << 3);
        float4 xv0 = __ldg(reinterpret_cast<const float4*>(x + k_base));
        float4 xv1 = __ldg(reinterpret_cast<const float4*>(x + k_base + 4));
        float sum8 = 0.0f;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4      ) & 0x0F) * xv0.x;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >>  4) & 0x0F) * xv0.y;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >>  8) & 0x0F) * xv0.z;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 12) & 0x0F) * xv0.w;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 16) & 0x0F) * xv1.x;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 20) & 0x0F) * xv1.y;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 24) & 0x0F) * xv1.z;
        sum8 += __shfl_sync(0xffffffff, lut4, (q4 >> 28) & 0x0F) * xv1.w;
        acc += d * sum8;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float wsum[8];
    if (lane == 0) wsum[warp_id] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3] + wsum[4] + wsum[5] + wsum[6] + wsum[7];
        y[row] = tot * scale_out;
    }
}

// Shared Expert Gate + Up 融合カーネル (N=512, K=2048 -> 1回の x SMEM ロードで Gate と Up を同時計算！)
__global__ void shexp_q4h64_gate_up_silu_kernel(
    const BlockQ4H64* __restrict__ W_gate,
    const BlockQ4H64* __restrict__ W_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int N, int K) {
    __shared__ float s_x[2048];
    int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < (K >> 2); i += 256) sx4[i] = x4[i];
    __syncthreads();

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    int n_blocks = K >> 6;
    const BlockQ4H64* g_ptr = W_gate + (size_t)row * n_blocks;
    const BlockQ4H64* u_ptr = W_up   + (size_t)row * n_blocks;
    int grp = lane >> 3;
    int sub = lane & 7;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int b = grp; b < n_blocks; b += 4) {
        int k_base = (b << 6) + (sub << 3);
        float4 xv0 = *reinterpret_cast<const float4*>(s_x + k_base);
        float4 xv1 = *reinterpret_cast<const float4*>(s_x + k_base + 4);
        {
            const BlockQ4H64* blk = g_ptr + b;
            float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
            uint32_t q4; memcpy(&q4, blk->qs + (sub << 2), 4);
            float s8 = c_q4_gemv_f[(q4      )&0x0F]*xv0.x + c_q4_gemv_f[(q4>> 4)&0x0F]*xv0.y
                     + c_q4_gemv_f[(q4>> 8)&0x0F]*xv0.z + c_q4_gemv_f[(q4>>12)&0x0F]*xv0.w
                     + c_q4_gemv_f[(q4>>16)&0x0F]*xv1.x + c_q4_gemv_f[(q4>>20)&0x0F]*xv1.y
                     + c_q4_gemv_f[(q4>>24)&0x0F]*xv1.z + c_q4_gemv_f[(q4>>28)&0x0F]*xv1.w;
            g_acc += d * s8;
        }
        {
            const BlockQ4H64* blk = u_ptr + b;
            float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
            uint32_t q4; memcpy(&q4, blk->qs + (sub << 2), 4);
            float s8 = c_q4_gemv_f[(q4      )&0x0F]*xv0.x + c_q4_gemv_f[(q4>> 4)&0x0F]*xv0.y
                     + c_q4_gemv_f[(q4>> 8)&0x0F]*xv0.z + c_q4_gemv_f[(q4>>12)&0x0F]*xv0.w
                     + c_q4_gemv_f[(q4>>16)&0x0F]*xv1.x + c_q4_gemv_f[(q4>>20)&0x0F]*xv1.y
                     + c_q4_gemv_f[(q4>>24)&0x0F]*xv1.z + c_q4_gemv_f[(q4>>28)&0x0F]*xv1.w;
            u_acc += d * s8;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xffffffff, g_acc, off);
        u_acc += __shfl_down_sync(0xffffffff, u_acc, off);
    }
    if (lane == 0) {
        out[row] = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
    }
}

void launch_gemv_q4h64(const void* W, const float* x_h256, float* y, int N, int K, float scale, cudaStream_t stream) {
    if (K >= 4096 && N <= 512) {
        gemv_q4h64_wide_k_kernel<<<N, 256, 0, stream>>>(
            reinterpret_cast<const BlockQ4H64*>(W), x_h256, y, N, K, scale);
        return;
    }
    constexpr int WPB = 8;
    int blocks = (N + WPB - 1) / WPB;
    size_t smem = (size_t)K * sizeof(float);
    gemv_q4h64_fast_kernel<WPB><<<blocks, WPB * 32, smem, stream>>>(
        reinterpret_cast<const BlockQ4H64*>(W), x_h256, y, N, K, scale);
}

void launch_shexp_q4h64_gate_up_silu(const void* W_gate, const void* W_up, const float* x_h256, float* out, int N, int K, cudaStream_t stream) {
    shexp_q4h64_gate_up_silu_kernel<<<(N + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const BlockQ4H64*>(W_gate),
        reinterpret_cast<const BlockQ4H64*>(W_up), x_h256, out, N, K);
}

// --- 2. BF16 GEMV (SMEM キャッシュ + float4/bfloat162 ベクトルロード) ---
__global__ void gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const __nv_bfloat162* row_ptr = reinterpret_cast<const __nv_bfloat162*>(W + (size_t)row * K);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    int k2 = K >> 1;
    float acc = 0.0f;
    for (int k = lane; k < k2; k += 32) {
        float2 wv = __bfloat1622float2(__ldg(row_ptr + k));
        float2 xv = x2[k];
        acc += wv.x * xv.x + wv.y * xv.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

void launch_gemv_bf16(const __nv_bfloat16* W, const float* x, float* y, int N, int K, cudaStream_t stream) {
    gemv_bf16_kernel<<<(N + 3) / 4, 128, 0, stream>>>(W, x, y, N, K);
}

// --- 3. F32 GEMV (float4 ベクトルロード) ---
__global__ void gemv_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const float4* row_ptr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int k4 = K >> 2;
    float acc = 0.0f;
    for (int k = lane; k < k4; k += 32) {
        float4 wv = __ldg(row_ptr + k);
        float4 xv = x4[k];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

// 行数が少ない (Router 256 行など) 時用: 1 行を 128 スレッドで分担し float4 を 4 本同時に読む
// (旧版は 1 行 1 warp・64 ブロックで 36 SM を埋められず、ロード待ちが露出していた)
__global__ void gemv_f32_row_block_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float4* row_ptr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int k4 = K >> 2;
    float acc = 0.0f;
    for (int k0 = tid; k0 < k4; k0 += 512) {
        float4 w[4], xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = k0 + j * 128;
            w[j]  = (k < k4) ? __ldg(row_ptr + k) : make_float4(0.f, 0.f, 0.f, 0.f);
            xv[j] = (k < k4) ? __ldg(x4 + k)      : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc += w[j].x * xv[j].x + w[j].y * xv[j].y + w[j].z * xv[j].z + w[j].w * xv[j].w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) y[row] = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
}

void launch_gemv_f32(const float* W, const float* x, float* y, int N, int K, cudaStream_t stream) {
    if (N <= 2048 && (K & 3) == 0) {
        gemv_f32_row_block_kernel<<<N, 128, 0, stream>>>(W, x, y, K);
        return;
    }
    gemv_f32_kernel<<<(N + 3) / 4, 128, 0, stream>>>(W, x, y, N, K);
}

// --- 4. Q3H_G128 (TileQ3H128_16 SoA) インライン内積ヘルパ (SMEM 入力 x 参照 + __ldg) ---
__device__ __forceinline__ float dot_q3h128_tile_warp_smem(
    const TileQ3H128_16* __restrict__ tile_row_base,
    int r_in_t,
    const float* __restrict__ s_x,
    int n_blocks, int lane) {
    float acc = 0.0f;
    int hi_b   = lane >> 1;         // 0..15
    int hi_sh  = (lane & 1) << 2;   // 0 or 4

    #pragma unroll 4
    for (int b = 0; b < n_blocks; ++b) {
        const TileQ3H128_16* tile = tile_row_base + b;
        float d = __half2float(__ushort_as_half(__ldg(&tile->d_fp16[r_in_t])));
        uint8_t lo = __ldg(&tile->lo2[r_in_t][lane]);
        uint8_t hi = (__ldg(&tile->hi1[r_in_t][hi_b]) >> hi_sh) & 0x0F;

        int q0 = (int)((lo & 0x03)       | ((hi & 0x01) << 2));
        int q1 = (int)(((lo >> 2) & 0x03) | ((hi & 0x02) << 1));
        int q2 = (int)(((lo >> 4) & 0x03) | ((hi & 0x04)     ));
        int q3 = (int)(((lo >> 6) & 0x03) | ((hi & 0x08) >> 1));

        int k_base = (b << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(s_x + k_base);
        acc += d * (c_q3_gemv_f[q0] * xv.x + c_q3_gemv_f[q1] * xv.y + c_q3_gemv_f[q2] * xv.z + c_q3_gemv_f[q3] * xv.w);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    return acc;
}

// --- 5. MoE メガ融合 #1: 8 Experts Gate/Up + SiLU*Mul (16行=16ワープ=TileQ3H128_16 1個まるごと100%コアレス!) ---
// Grid: (n_ff / 16, 8) = (32, 8) = 256 blocks, Block: 512 (16 Warps = 16 出力行)
__global__ void moe_q3h128_gate_up_silu_kernel(
    const TileQ3H128_16* __restrict__ W_gate,
    const TileQ3H128_16* __restrict__ W_up,
    const float* __restrict__ x_h256,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ inter_out,
    int n_ff, int n_embd) {
    __shared__ float s_x[2048];
    int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x_h256);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < (n_embd >> 2); i += 512) {
        sx4[i] = x4[i];
    }
    __syncthreads();

    int e_idx   = blockIdx.y; // 0..7
    int warp_id = tid >> 5;   // 0..15 (= r_in_t!)
    int lane    = tid & 31;
    int tile_r  = blockIdx.x;
    int row     = (tile_r << 4) + warp_id;
    if (row >= n_ff) return;

    int expert = top_ids[e_idx];
    int n_blks = n_embd >> 7; // 16
    size_t tile_idx = ((size_t)expert * (n_ff >> 4) + tile_r) * n_blks;

    float g_val = dot_q3h128_tile_warp_smem(W_gate + tile_idx, warp_id, s_x, n_blks, lane);
    float u_val = dot_q3h128_tile_warp_smem(W_up   + tile_idx, warp_id, s_x, n_blks, lane);

    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        inter_out[e_idx * n_ff + row] = silu_g * u_val;
    }
}

// --- 4b. TileQ3H128_16 デコード専用: 1 warp = 16行 x 1タイル を uint4/uint2 で 100% コアレス一括ロード ---
// lane: r = lane>>1 (行), h = lane&1 (要素 h*64..h*64+63)。xs は SMEM 上の 64 要素チャンク (68 float パディング)
__device__ __forceinline__ float tile_row_dot64(const TileQ3H128_16* __restrict__ tile, int r, int h, const float* __restrict__ xs, float lut3) {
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

// MoE 単体比較用 (2026-12-13): null でなければ gate / up の値 (SiLU 前) を [行*8+slot][n_ff][2] に書く。通常は null
__device__ float* g_gu_dbg_normal = nullptr;
void set_gu_dbg_normal(float* p) { cudaMemcpyToSymbol(g_gu_dbg_normal, &p, sizeof(p)); }

// Gate/Up + SiLU*Mul: grid (n_ff/16, 8 experts, M), block 256 = 8 warps (0..3 gate / 4..7 up, 各 warp が K の 1/4 を担当)
template<bool XH>
__global__ void moe_q3h128_tile_gu_kernel(
    const TileQ3H128_16* __restrict__ W_gate, const TileQ3H128_16* __restrict__ W_up,
    const void* __restrict__ X, const int32_t* __restrict__ top_ids,
    float* __restrict__ inter_out, int n_ff, int n_embd) {
    int rt = blockIdx.x, e_idx = blockIdx.y, m = blockIdx.z;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float sx[32 * 68];
    __shared__ float s_part[2][4][16];
    for (int i = tid; i < n_embd; i += 256) {
        float v = XH ? __half2float(reinterpret_cast<const __half*>(X)[(size_t)m * n_embd + i])
                     : reinterpret_cast<const float*>(X)[i];
        sx[(i >> 6) * 68 + (i & 63)] = v;
    }
    __syncthreads();
    int expert = __ldg(top_ids + (size_t)m * 8 + e_idx);
    int n_blks = n_embd >> 7;          // 16
    int bq     = n_blks >> 2;          // 4
    int is_up  = warp >> 2, bg = warp & 3;
    int r = lane >> 1, h = lane & 1;
    const TileQ3H128_16* base = (is_up ? W_up : W_gate) + ((size_t)expert * (n_ff >> 4) + rt) * n_blks;
    float lut3 = c_q3_gemv_f[lane & 7];
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int b = bg * bq + j;
        acc += tile_row_dot64(base + b, r, h, sx + ((b << 1) + h) * 68, lut3);
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (h == 0) s_part[is_up][bg][r] = acc;
    __syncthreads();
    if (tid < 16) {
        float g = s_part[0][0][tid] + s_part[0][1][tid] + s_part[0][2][tid] + s_part[0][3][tid];
        float u = s_part[1][0][tid] + s_part[1][1][tid] + s_part[1][2][tid] + s_part[1][3][tid];
        inter_out[((size_t)m * 8 + e_idx) * n_ff + rt * 16 + tid] = (g / (1.0f + expf(-g))) * u;
        if (float* dbg = g_gu_dbg_normal) { size_t o = (((size_t)m * 8 + e_idx) * n_ff + rt * 16 + tid) * 2; dbg[o] = g; dbg[o + 1] = u; }
    }
}

// Down + 重み付き合算: grid (n_embd/16, M), block 256 = 8 warps (= 8 experts), SMEM で expert 合算 (atomic ゼロ)
template<bool XH>
__global__ void moe_q3h128_tile_dn_kernel(
    const TileQ3H128_16* __restrict__ W_down, const void* __restrict__ inter,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_w,
    float* __restrict__ out, int n_embd, int n_ff) {
    int rt = blockIdx.x, m = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float sx[64 * 68];
    __shared__ float s_part[8][16];
    for (int i = tid; i < 8 * n_ff; i += 256) {
        int e = i >> 9, k = i & 511;
        float v = XH ? __half2float(reinterpret_cast<const __half*>(inter)[((size_t)m * 8 + e) * n_ff + k])
                     : reinterpret_cast<const float*>(inter)[i];
        sx[((e << 3) + (k >> 6)) * 68 + (k & 63)] = v;
    }
    __syncthreads();
    int expert = __ldg(top_ids + (size_t)m * 8 + warp);
    float ew   = __ldg(top_w   + (size_t)m * 8 + warp);
    int n_blks = n_ff >> 7; // 4
    int r = lane >> 1, h = lane & 1;
    const TileQ3H128_16* base = W_down + ((size_t)expert * (n_embd >> 4) + rt) * n_blks;
    float lut3 = c_q3_gemv_f[lane & 7];
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) acc += tile_row_dot64(base + b, r, h, sx + ((warp << 3) + (b << 1) + h) * 68, lut3);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (h == 0) s_part[warp][r] = acc * ew;
    __syncthreads();
    if (tid < 16) {
        float t = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) t += s_part[e][tid];
        out[(size_t)m * n_embd + rt * 16 + tid] = t;
    }
}

void launch_moe_q3h128_tile_gu(const void* W_gate, const void* W_up, const void* X, bool x_half,
                               const int32_t* top_ids, float* inter_out, int M, int n_ff, int n_embd, cudaStream_t stream) {
    dim3 grid(n_ff >> 4, 8, M);
    if (x_half) moe_q3h128_tile_gu_kernel<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up), X, top_ids, inter_out, n_ff, n_embd);
    else        moe_q3h128_tile_gu_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const TileQ3H128_16*>(W_gate), reinterpret_cast<const TileQ3H128_16*>(W_up), X, top_ids, inter_out, n_ff, n_embd);
}

void launch_moe_q3h128_tile_dn(const void* W_down, const void* inter, bool x_half,
                               const int32_t* top_ids, const float* top_w, float* out, int M, int n_embd, int n_ff, cudaStream_t stream) {
    dim3 grid(n_embd >> 4, M);
    if (x_half) moe_q3h128_tile_dn_kernel<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const TileQ3H128_16*>(W_down), inter, top_ids, top_w, out, n_embd, n_ff);
    else        moe_q3h128_tile_dn_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const TileQ3H128_16*>(W_down), inter, top_ids, top_w, out, n_embd, n_ff);
}

void launch_moe_q3h128_gate_up_silu(
    const void* W_gate, const void* W_up,
    const float* x_h256, const int32_t* top_ids,
    float* inter_out, int n_ff, int n_embd, cudaStream_t stream) {
    launch_moe_q3h128_tile_gu(W_gate, W_up, x_h256, false, top_ids, inter_out, 1, n_ff, n_embd, stream);
}

void launch_moe_q3h128_down_accum(
    const void* W_down, const float* inter_h256,
    const int32_t* top_ids, const float* top_w,
    float* out, int n_embd, int n_ff, cudaStream_t stream) {
    launch_moe_q3h128_tile_dn(W_down, inter_h256, false, top_ids, top_w, out, 1, n_embd, n_ff, stream);
}

#if 0 // 旧デコード MoE (1行=1warp, 1バイト/lane ロード)
void launch_moe_q3h128_gate_up_silu_legacy(
    const void* W_gate, const void* W_up,
    const float* x_h256, const int32_t* top_ids,
    float* inter_out, int n_ff, int n_embd, cudaStream_t stream) {
    dim3 grid((n_ff + 15) / 16, 8);
    moe_q3h128_gate_up_silu_kernel<<<grid, 512, 0, stream>>>(
        reinterpret_cast<const TileQ3H128_16*>(W_gate),
        reinterpret_cast<const TileQ3H128_16*>(W_up),
        x_h256, top_ids, inter_out, n_ff, n_embd);
}
#endif

// --- 6. MoE メガ融合 #2: 8 Experts Down + 重み付き合算 (16行=16ワープ=TileQ3H128_16 1個まるごと100%コアレス!) ---
// Grid: (n_embd / 16) = 128 blocks, Block: 512 (16 Warps = 16 出力行)
__global__ void moe_q3h128_down_accum_kernel(
    const TileQ3H128_16* __restrict__ W_down,
    const float* __restrict__ inter_h256,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    float* __restrict__ out,
    int n_embd, int n_ff) {
    __shared__ float s_inter[8 * 512];
    __shared__ int32_t s_ids[8];
    __shared__ float s_w[8];

    int tid = threadIdx.x;
    const float4* in4 = reinterpret_cast<const float4*>(inter_h256);
    float4* sin4 = reinterpret_cast<float4*>(s_inter);
    for (int i = tid; i < (8 * n_ff) >> 2; i += 512) {
        sin4[i] = in4[i];
    }
    if (tid < 8) {
        s_ids[tid] = top_ids[tid];
        s_w[tid]   = top_w[tid];
    }
    __syncthreads();

    int warp_id = tid >> 5; // 0..15 (= r_in_t!)
    int lane    = tid & 31;
    int tile_r  = blockIdx.x;
    int row     = (tile_r << 4) + warp_id;
    if (row >= n_embd) return;

    int n_blks = n_ff >> 7; // 4

    float total = 0.0f;
    #pragma unroll
    for (int e_idx = 0; e_idx < 8; ++e_idx) {
        int expert = s_ids[e_idx];
        size_t tile_idx = ((size_t)expert * (n_embd >> 4) + tile_r) * n_blks;
        float v = dot_q3h128_tile_warp_smem(W_down + tile_idx, warp_id, s_inter + e_idx * n_ff, n_blks, lane);
        if (lane == 0) {
            total += v * s_w[e_idx];
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

static void launch_moe_q3h128_down_accum_legacy(
    const void* W_down, const float* inter_h256,
    const int32_t* top_ids, const float* top_w,
    float* out, int n_embd, int n_ff, cudaStream_t stream) {
    moe_q3h128_down_accum_kernel<<<(n_embd + 15) / 16, 512, 0, stream>>>(
        reinterpret_cast<const TileQ3H128_16*>(W_down),
        inter_h256, top_ids, top_w, out, n_embd, n_ff);
}

// --- 7. Q2H_G128 (Lloyd-Max 2.25 bpw, SMEM ゼロ・バリアゼロ・単一 32B コアレスロード) MoE (M=1) ---
__global__ void moe_q2h128_gate_up_silu_kernel(
    const BlockQ2H128* __restrict__ W_gate,
    const BlockQ2H128* __restrict__ W_up,
    const float* __restrict__ x_h,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ inter_out,
    int n_ff, int n_embd) {
    int e_idx   = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 8 + warp_id;
    if (row >= n_ff) return;

    int expert = __ldg(top_ids + e_idx);
    int n_blks = n_embd >> 7;
    size_t exp_stride = (size_t)n_ff * n_blks;
    const BlockQ2H128* gp = W_gate + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const BlockQ2H128* up = W_up   + (size_t)expert * exp_stride + (size_t)row * n_blks;
    const float4* x4 = reinterpret_cast<const float4*>(x_h);
    bool hi_half = (lane >= 16);

    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < n_blks; ++b) {
        float4 xv = __ldg(x4 + (b << 5) + lane);

        const BlockQ2H128* bg = gp + b;
        float dg = __half2float(__ushort_as_half(__ldg(hi_half ? &bg->d1_fp16 : &bg->d0_fp16)));
        uint8_t qg = __ldg(&bg->qs[lane]);
        g_acc += dg * (((float)((qg      ) & 3) - 1.5f) * xv.x
                     + ((float)((qg >>  2) & 3) - 1.5f) * xv.y
                     + ((float)((qg >>  4) & 3) - 1.5f) * xv.z
                     + ((float)((qg >>  6) & 3) - 1.5f) * xv.w);

        const BlockQ2H128* bu = up + b;
        float du = __half2float(__ushort_as_half(__ldg(hi_half ? &bu->d1_fp16 : &bu->d0_fp16)));
        uint8_t qu = __ldg(&bu->qs[lane]);
        u_acc += du * (((float)((qu      ) & 3) - 1.5f) * xv.x
                     + ((float)((qu >>  2) & 3) - 1.5f) * xv.y
                     + ((float)((qu >>  4) & 3) - 1.5f) * xv.z
                     + ((float)((qu >>  6) & 3) - 1.5f) * xv.w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xffffffff, g_acc, off);
        u_acc += __shfl_down_sync(0xffffffff, u_acc, off);
    }
    if (lane == 0) {
        inter_out[e_idx * n_ff + row] = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
    }
}

void launch_moe_q2h128_gate_up_silu(
    const void* W_gate, const void* W_up,
    const float* x_h, const int32_t* top_ids,
    float* inter_out, int n_ff, int n_embd, cudaStream_t stream) {
    dim3 grid((n_ff + 7) / 8, 8);
    moe_q2h128_gate_up_silu_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const BlockQ2H128*>(W_gate),
        reinterpret_cast<const BlockQ2H128*>(W_up),
        x_h, top_ids, inter_out, n_ff, n_embd);
}

__global__ void moe_q2h128_down_accum_kernel(
    const BlockQ2H128* __restrict__ W_down,
    const float* __restrict__ inter_h,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    float* __restrict__ out,
    int n_embd, int n_ff) {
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
        int expert = __ldg(top_ids + e_idx);
        float ew   = __ldg(top_w   + e_idx);
        const BlockQ2H128* dp = W_down + (size_t)expert * exp_stride + (size_t)row * n_blks;
        const float4* x4 = reinterpret_cast<const float4*>(inter_h + e_idx * n_ff);
        float acc = 0.0f;
        #pragma unroll
        for (int b = 0; b < n_blks; ++b) {
            const BlockQ2H128* blk = dp + b;
            float d = __half2float(__ushort_as_half(__ldg(hi_half ? &blk->d1_fp16 : &blk->d0_fp16)));
            uint8_t q = __ldg(&blk->qs[lane]);
            float4 xv = __ldg(x4 + (b << 5) + lane);
            acc += d * (((float)((q      ) & 3) - 1.5f) * xv.x
                      + ((float)((q >>  2) & 3) - 1.5f) * xv.y
                      + ((float)((q >>  4) & 3) - 1.5f) * xv.z
                      + ((float)((q >>  6) & 3) - 1.5f) * xv.w);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) total += acc * ew;
    }
    if (lane == 0) out[row] = total;
}

void launch_moe_q2h128_down_accum(
    const void* W_down, const float* inter_h,
    const int32_t* top_ids, const float* top_w,
    float* out, int n_embd, int n_ff, cudaStream_t stream) {
    moe_q2h128_down_accum_kernel<<<(n_embd + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const BlockQ2H128*>(W_down),
        inter_h, top_ids, top_w, out, n_embd, n_ff);
}

} // namespace pipe2
