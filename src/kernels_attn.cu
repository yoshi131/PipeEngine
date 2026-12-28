#include "pipe2_kernels.cuh"
#include <cmath>

namespace pipe2 {

// --- Full GQA Decode Step (RotG4 4-bit WHT-256 回転 KV Cache + 16 Q-heads / 2 KV-heads / head_dim=256) ---
// 1. KV 書き込み (2 blocks, 256 threads)
__global__ void kv_write_rotg4_kernel(
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    BlockQ4H64* __restrict__ k_cache,
    BlockQ4H64* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos) {
    int kh  = blockIdx.x;  // 0..1
    int tid = threadIdx.x; // 0..255
    int pos = d_pos[0];
    size_t dst4 = ((size_t)pos * 2 + kh) * 4;
    size_t src  = (size_t)kh * 256 + tid;
    __shared__ float s_wht[256];
    write_rotg4_head(k_cur[src], s_wht, k_cache + dst4, tid);
    write_rotg4_head(v_cur[src], s_wht, v_cache + dst4, tid);
}

// 2. Online Softmax GQA Decode (16 blocks = 16 q-heads, 256 threads = head_dim)
// ※ q_full は stride=512 ([q(256) | gate(256)])
__global__ void gqa_decode_kernel(
    const float* __restrict__ q_full,
    const BlockQ4H64* __restrict__ k_cache,
    const BlockQ4H64* __restrict__ v_cache,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ d_pos, float kq_scale) {
    constexpr int D = 256;
    int qh  = blockIdx.x;   // 0..15
    int kh  = qh >> 3;      // 0..1 (16 / 2 = 8 q-heads per kv-head)
    int tid = threadIdx.x;  // 0..255
    int seq_len = d_pos[0] + 1;

    __shared__ float s_wht[256];
    float q_val = wht256_block_norm(q_full[qh * 512 + tid] * kq_scale, s_wht, tid);
    float acc_o = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float wsum[8];
    __shared__ float s_score;

    for (int t = 0; t < seq_len; ++t) {
        size_t head4 = ((size_t)t * 2 + kh) * 4;
        float k_val = read_rotg4_elem(k_cache + head4, tid);
        float prod  = q_val * k_val;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if ((tid & 31) == 0) wsum[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot += wsum[i];
            s_score = dot;
        }
        __syncthreads();

        float sc = s_score;
        float new_max = fmaxf(m_max, sc);
        float alpha = expf(m_max - new_max);
        float p     = expf(sc - new_max);
        float v_val = read_rotg4_elem(v_cache + head4, tid);
        acc_o = acc_o * alpha + p * v_val;
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    float out_v = wht256_block_norm(acc_o / fmaxf(l_sum, 1e-8f), s_wht, tid);
    attn_out[qh * D + tid] = out_v;
}

void launch_kv_write_rotg4(const float* k_cur, const float* v_cur, BlockQ4H64* k_cache, BlockQ4H64* v_cache, const int32_t* d_pos, cudaStream_t st) {
    kv_write_rotg4_kernel<<<2, 256, 0, st>>>(k_cur, v_cur, k_cache, v_cache, d_pos);
}

void launch_gqa_decode_step(
    const float* q_full, const float* k_cur, const float* v_cur,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    const int32_t* d_pos, int max_ctx, float kq_scale, cudaStream_t stream) {
    (void)max_ctx;
    kv_write_rotg4_kernel<<<2, 256, 0, stream>>>(k_cur, v_cur, k_cache, v_cache, d_pos);
    if (!launch_attn_split(q_full, k_cache, v_cache, attn_out, 1, d_pos, kq_scale, stream, true))   // PIPE2_ATTN_SPLIT (既定オフ) なら分割版
        gqa_decode_kernel<<<16, 256, 0, stream>>>(q_full, k_cache, v_cache, attn_out, d_pos, kq_scale);
}

// 単体の速さ計測用 (kernels_batched.cu の pipe2_attn_bench から呼ぶ): 旧 decode カーネルをそのまま起動
void gqa_decode_kernel_ext(const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out, const int32_t* d_pos, float kq_scale, cudaStream_t stream) {
    gqa_decode_kernel<<<16, 256, 0, stream>>>(q_full, k_cache, v_cache, attn_out, d_pos, kq_scale);
}

} // namespace pipe2
