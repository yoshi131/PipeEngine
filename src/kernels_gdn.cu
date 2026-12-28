#include "pipe2_kernels.cuh"
#include <cmath>

namespace pipe2 {

// --- GDN 30層 完全融合カーネル (Conv1D + SiLU + L2-Norm + DeltaNet State Update + Gated RMSNorm) ---
// 512 threads/block (4 x 128): 各スレッドは S[128, 128] の 32 要素のみレジスタ保持 → レジスタスピル完全ゼロ！

__global__ void gdn_conv_silu_kernel(
    const float* __restrict__ qkvz,      // [8192 + 4096]
    const float* __restrict__ conv_w,    // [8192, 4] (F32)
    float* __restrict__ conv_state,      // [8192, 3] (in/out)
    float* __restrict__ qkv_out)         // [8192]
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192) return;

    float x_cur = qkvz[ch];
    float* st = conv_state + ch * 3;
    const float* w = conv_w + ch * 4;

    float s0 = st[0], s1 = st[1], s2 = st[2];
    float y = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * x_cur;
    st[0] = s1;
    st[1] = s2;
    st[2] = x_cur;

    qkv_out[ch] = y / (1.0f + expf(-y));
}

// 32 Blocks (= 32 v-heads), 512 threads/block (col j = tid & 127, quarter q = tid >> 7 in 0..3 -> 32 rows/thread)
__global__ void gdn_deltanet_norm_gated_kernel(
    const float* __restrict__ qkv_conv,  // [2048 q | 2048 k | 4096 v]
    const float* __restrict__ z_ptr,     // [4096]
    const float* __restrict__ ba,        // [32 beta | 32 alpha]
    const float* __restrict__ ssm_dt,    // [32]
    const float* __restrict__ ssm_a,     // [32]
    const float* __restrict__ ssm_norm,  // [128]
    float* __restrict__ ssm_state,       // [32, 128, 128]
    float* __restrict__ out_normed,      // [4096]
    float eps)
{
    constexpr int D = 128;
    int vh  = blockIdx.x;   // 0..31
    int kh  = vh & 15;      // 0..15 (fastmodulo(h_idx, 16) と完全一致)
    int tid = threadIdx.x;  // 0..511

    __shared__ float sq_vec[D];
    __shared__ float sk_vec[D];
    __shared__ float sv_vec[D];
    __shared__ float s_out[D];
    __shared__ float s_part[4][D];
    __shared__ float s_g, s_beta;

    if (tid < D) {
        sq_vec[tid] = qkv_conv[kh * D + tid];
        sk_vec[tid] = qkv_conv[2048 + kh * D + tid];
        sv_vec[tid] = qkv_conv[4096 + vh * D + tid];
    }
    if (tid == 0) {
        float beta_raw  = ba[vh];
        float alpha_raw = ba[32 + vh];
        s_beta = 1.0f / (1.0f + expf(-beta_raw));
        float ab = alpha_raw + ssm_dt[vh];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        s_g = expf(sp * ssm_a[vh]);
    }
    __syncthreads();

    // L2-Norm over q and k (全 512 スレッドで __syncthreads() を必ず通過させる！)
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
            float tq = wq[0] + wq[1] + wq[2] + wq[3];
            float tk = wk[0] + wk[1] + wk[2] + wk[3];
            inv_q = rsqrtf(tq + eps) * rsqrtf((float)D);
            inv_k = rsqrtf(tk + eps);
        }
        __syncthreads();
        if (tid < D) {
            sq_vec[tid] *= inv_q;
            sk_vec[tid] *= inv_k;
        }
    }
    __syncthreads();

    // DeltaNet 状態更新: 512 threads -> col j = tid & 127, quarter q = tid >> 7 (0..3), 32 rows/thread
    int j = tid & 127;
    int q = tid >> 7;
    int i_start = q * 32;

    float* S_head = ssm_state + (size_t)vh * (D * D);
    float g = s_g;
    float beta = s_beta;

    float s_reg[32];
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        int i = i_start + r;
        float sv = S_head[i * D + j] * g;
        s_reg[r] = sv;
        kv_part += sv * sk_vec[i];
    }

    s_part[q][j] = kv_part;
    __syncthreads();

    if (q == 0) {
        float kv_mem = s_part[0][j] + s_part[1][j] + s_part[2][j] + s_part[3][j];
        s_part[0][j] = beta * (sv_vec[j] - kv_mem);
    }
    __syncthreads();
    float delta_j = s_part[0][j];

    float out_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        int i = i_start + r;
        float sv = s_reg[r] + sk_vec[i] * delta_j;
        S_head[i * D + j] = sv;
        out_part += sv * sq_vec[i];
    }

    s_part[q][j] = out_part;
    __syncthreads();

    if (q == 0) {
        s_out[j] = s_part[0][j] + s_part[1][j] + s_part[2][j] + s_part[3][j];
    }
    __syncthreads();

    // Gated RMSNorm (全 512 スレッドで __syncthreads() を必ず通過させる！)
    {
        float v  = (tid < D) ? s_out[tid] : 0.0f;
        float v2 = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
        __shared__ float wn[4], inv_n;
        if (tid < D && (tid & 31) == 0) wn[tid >> 5] = v2;
        __syncthreads();
        if (tid == 0) {
            float tot = wn[0] + wn[1] + wn[2] + wn[3];
            inv_n = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        if (tid < D) {
            float z_val = z_ptr[vh * D + tid];
            float gate = 1.0f / (1.0f + expf(-z_val));
            out_normed[vh * D + tid] = v * inv_n * ssm_norm[tid] * gate;
        }
    }
}

void launch_gdn_fused_step(
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* qkv_conv_scratch, float* out_normed,
    float eps, cudaStream_t stream) {
    gdn_conv_silu_kernel<<<8192 / 256, 256, 0, stream>>>(qkvz, conv_w, conv_state, qkv_conv_scratch);
    gdn_deltanet_norm_gated_kernel<<<32, 512, 0, stream>>>(
        qkv_conv_scratch, qkvz + 8192, ba, ssm_dt, ssm_a, ssm_norm, ssm_state, out_normed, eps);
}

} // namespace pipe2
