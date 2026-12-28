#pragma once
#include "moe_dnpart.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "pipe2_format.h"

namespace pipe2 {

// 16行 × 1ブロック(128要素) の 16B アライン連続 SoA タイル (ちょうど 800 B = 16 * sizeof(BlockQ3H128), 追加 VRAM 0!)
// Prefill WMMA: 32スレッド x uint4 (512B連続) + uint2 (256B連続) の計3命令で16行x128要素一括ロード!
// Decode/Verify: 各行 lo2[r][32] (32B連続) + hi1[r][16] (16B連続) で 1トランザクション完全連続!
struct alignas(16) TileQ3H128_16 {
    uint16_t d_fp16[16];  // 32 B (offset 0)
    uint8_t  lo2[16][32]; // 512 B (offset 32, 16B aligned -> 32 x uint4!)
    uint8_t  hi1[16][16]; // 256 B (offset 544, 16B aligned -> 32 x uint2!)
};
static_assert(sizeof(TileQ3H128_16) == 16 * sizeof(BlockQ3H128), "TileQ3H128_16 must match 16 BlockQ3H128");

// 16行 × 1ブロック(64要素) の 16B アライン連続 SoA タイル (ちょうど 544 B = 16 * sizeof(BlockQ4H64), 追加 VRAM 0!)
// 1 warp (32 threads) = 16行 x 64要素を 16B (uint4) 一発コアレスロード!
struct alignas(16) TileQ4H64_16 {
    uint16_t d_fp16[16];  // 32 B (offset 0, 16B aligned)
    uint8_t  qs[16][32];  // 512 B (offset 32, 16B aligned -> 32 x uint4!)
};
static_assert(sizeof(TileQ4H64_16) == 16 * sizeof(BlockQ4H64), "TileQ4H64_16 must match 16 BlockQ4H64");

#ifdef __CUDACC__
// --- RotG4 (4-bit WHT-256 回転 KV キャッシュ: 256要素 = 4 × BlockQ4H64 = 136 bytes/head, -47% VRAM!) ---
__device__ __forceinline__ float wht256_block_norm(float v, float* s_buf, int tid) {
    s_buf[tid] = v;
    __syncthreads();
    #pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
        float a = s_buf[tid];
        float b = s_buf[tid ^ step];
        __syncthreads();
        s_buf[tid] = (tid & step) ? (b - a) : (a + b);
        __syncthreads();
    }
    return s_buf[tid] * 0.0625f; // 1/sqrt(256) -> H^T H = I (自己逆変換)
}

__device__ __forceinline__ void write_rotg4_head(float v, float* s_buf, BlockQ4H64* dst4, int tid) {
    float rv = wht256_block_norm(v, s_buf, tid);
    int grp = tid >> 6; // 0..3
    int sub = tid & 63; // 0..63
    float av = fabsf(rv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, off));
    __shared__ float s_amax[8];
    if ((tid & 31) == 0) s_amax[tid >> 5] = av;
    __syncthreads();
    float amax = fmaxf(s_amax[grp * 2], s_amax[grp * 2 + 1]);
    float d = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
    __half d16 = __float2half(d);
    float df = __half2float(d16);
    float inv_d = (df > 1e-12f) ? (1.0f / df) : 0.0f;
    int q = __float2int_rn(rv * inv_d) + 8;
    q = (q < 0) ? 0 : ((q > 15) ? 15 : q);
    __shared__ uint8_t s_q[256];
    s_q[tid] = (uint8_t)q;
    __syncthreads();
    if (sub == 0) dst4[grp].d_fp16 = __half_as_ushort(d16);
    if (sub < 32) {
        dst4[grp].qs[sub] = (uint8_t)(s_q[grp * 64 + sub * 2] | (s_q[grp * 64 + sub * 2 + 1] << 4));
    }
    __syncthreads();
}

__device__ __forceinline__ float read_rotg4_elem(const BlockQ4H64* head4, int tid) {
    int grp = tid >> 6;
    int sub = tid & 63;
    const BlockQ4H64* blk = head4 + grp;
    float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
    uint8_t byte = __ldg(&blk->qs[sub >> 1]);
    int q = (sub & 1) ? (byte >> 4) : (byte & 0x0F);
    return (float)(q - 8) * d;
}
#endif

// --- 基本・融合カーネル (kernels_basic.cu) ---
// H256 正規直交 FWHT (x[M, K] -> y[M, K], K は 256 の倍数)
void launch_fwht_256(const float* x, float* y, int M, int K, cudaStream_t stream);
void launch_fwht_128_h16(const float* x, __half* y, int M, int K, cudaStream_t stream);

// Grouped RMSNorm: x[hc, n_embd] * w[hc, n_embd] -> out[hc, n_embd]
void launch_grouped_rms_norm(const float* x, const float* w, float* out, int hc, int n_embd, float eps, cudaStream_t stream);

// HC Pre-Mix: xn[hc, n_embd], gate[hc, n_embd] -> mixed[n_embd] = mean_c(xn[c] * sigmoid(gate[c]))
void launch_hc_pre_mix(const float* xn, const float* gate, float* mixed, int hc, int n_embd, cudaStream_t stream);

// HC Post-Combine: res[hc, n_embd] += block_out[n_embd] * (2 * sigmoid(inject[hc]))
void launch_hc_post_combine(float* res, const float* block_out, const float* inject, int hc, int n_embd, cudaStream_t stream);

// SiLU in-place / out-of-place
void launch_silu(const float* x, float* y, int n, cudaStream_t stream);

// SiLU(gate) * up -> out
void launch_silu_mul(const float* gate, const float* up, float* out, int n, cudaStream_t stream);

// 融合: SiLU(x) + H256 FWHT (n は 256 の倍数)
void launch_silu_fwht_256(const float* x, float* y, int n, cudaStream_t stream);

// 融合: SiLU(gate) * up + H256 FWHT (n は 256 の倍数)
void launch_silu_mul_fwht_256(const float* gate, const float* up, float* y, int n, cudaStream_t stream);
void launch_silu_mul_fwht_128_h16(const float* gate, const float* up, __half* y, int n, cudaStream_t stream);
void launch_silu_mul_fwht_128_h16_in(const __half* gate, const __half* up, __half* y, int n, cudaStream_t stream);

// 融合: out * sigmoid(gate) + H256 FWHT (n は 256 の倍数)
void launch_mul_sigmoid_fwht_256(const float* x, const float* gate, float* y, int n, cudaStream_t stream);
void launch_mul_sigmoid_fwht_128_h16(const float* x, const float* gate, __half* y, int n, cudaStream_t stream);

// GPU Argmax (logits[n] -> out_idx[1])
void launch_argmax(const float* logits, int32_t* out_idx, int n, cudaStream_t stream);

// Router Softmax + Top-8 + 正規化 (logits[256] -> top_ids[8], top_w[8])
void launch_router_topk8(const float* logits, int32_t* top_ids, float* top_w, int n_expert, cudaStream_t stream);

// Shared Expert Gate & Add: out[n_embd] += shexp[n_embd] * sigmoid(gate_scalar)
void launch_shexp_gate_add(float* out, const float* shexp, const float* gate_scalar, int n_embd, cudaStream_t stream);

// Q/K per-head RMSNorm + M-RoPE (d_pos: デバイス上の現在位置ポインタ、CUDA Graph 対応)
void launch_qk_norm_rope(
    float* q_full, float* k, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_base, float eps, cudaStream_t stream);

// Attention output * sigmoid(gate)
void launch_mul_sigmoid(float* out, const float* gate, int n, cudaStream_t stream);

// --- GEMV / MoE 融合カーネル (kernels_gemv.cu) ---
// Q4H_G64 GEMV (M=1): y[N] = scale * (W_q4h[N, K] @ x_h256[K])
void launch_gemv_q4h64(const void* W, const float* x_h256, float* y, int N, int K, float scale, cudaStream_t stream);

// Shared Expert 融合: Gate/Up + SiLU*Mul (1 カーネル)
void launch_shexp_q4h64_gate_up_silu(const void* W_gate, const void* W_up, const float* x_h256, float* out, int N, int K, cudaStream_t stream);

// BF16 GEMV (M=1): y[N] = W_bf16[N, K] @ x[K]
void launch_gemv_bf16(const __nv_bfloat16* W, const float* x, float* y, int N, int K, cudaStream_t stream);

// F32 GEMV (M=1): y[N] = W_f32[N, K] @ x[K]
bool hc_m1_fused_ok();
void launch_gemm_q8h64_batched_h16(const void* W, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream);
void launch_hc_m1_fused(const void* W_dn, const __half* X_h16, float* Y, int N, int K, float scale, const void* W_up, const float* xn, float* mixed, __half* mixed_h16, int n_embd, cudaStream_t stream);
void launch_gemv_f32(const float* W, const float* x, float* y, int N, int K, cudaStream_t stream);

// MoE 融合カーネル #1: 8 experts の Gate/Up + SiLU*Mul (x_h256[2048] -> inter[8, 512])
void launch_moe_q3h128_gate_up_silu(
    const void* W_gate, const void* W_up,
    const float* x_h256, const int32_t* top_ids,
    float* inter_out, int n_ff, int n_embd, cudaStream_t stream);

// MoE 融合カーネル #2: 8 experts の Down + 重み付き合算 (inter_h256[8, 512] -> out[2048])
void launch_moe_q3h128_down_accum(
    const void* W_down, const float* inter_h256,
    const int32_t* top_ids, const float* top_w,
    float* out, int n_embd, int n_ff, cudaStream_t stream);

// Q2H_G128 (Lloyd-Max 2.25 bpw, SMEM ゼロ・バリアゼロ) MoE カーネル
void launch_moe_q2h128_gate_up_silu(
    const void* W_gate, const void* W_up,
    const float* x_h, const int32_t* top_ids,
    float* inter_out, int n_ff, int n_embd, cudaStream_t stream);
void launch_moe_q2h128_down_accum(
    const void* W_down, const float* inter_h,
    const int32_t* top_ids, const float* top_w,
    float* out, int n_embd, int n_ff, cudaStream_t stream);

// --- GDN 完全融合カーネル (kernels_gdn.cu) ---
// Conv1D(k=4) + SiLU + L2-Norm(q,k) + DeltaNet State Update + Gated RMSNorm
void launch_gdn_fused_step(
    const float* qkvz,         // [8192 + 4096]
    const float* ba,           // [32 + 32] (beta, alpha)
    const float* conv_w,       // [8192, 4] (F32)
    const float* ssm_dt,       // [32] (F32)
    const float* ssm_a,        // [32] (F32)
    const float* ssm_norm,     // [128] (F32)
    float* conv_state,         // [8192, 3] (in/out)
    float* ssm_state,          // [32, 128, 128] (in/out)
    float* qkv_conv_scratch,   // [8192] (scratch)
    float* out_normed,         // [4096] (out)
    float eps, cudaStream_t stream);

// --- Full GQA Attention (kernels_attn.cu) ---
// KV Cache (FP16) 書き込み + 単発 GQA Attention (d_pos: デバイス上の現在位置、CUDA Graph 対応)
void launch_gqa_decode_step(
    const float* q,            // [16, 256]
    const float* k_cur,        // [2, 256]
    const float* v_cur,        // [2, 256]
    BlockQ4H64* k_cache,       // [max_ctx, 2, 4] (RotG4 4-bit 回転 KV!)
    BlockQ4H64* v_cache,       // [max_ctx, 2, 4] (RotG4 4-bit 回転 KV!)
    float* attn_out,           // [16, 256]
    const int32_t* d_pos, int max_ctx, float kq_scale, cudaStream_t stream);

// --- PLE 融合カーネル (kernels_basic.cu) ---
bool launch_ple_batched(float* key, const float* value, const float* norm_key_w, const float* norm_q_w, const float* norm_conv_w, const __nv_bfloat16* conv_w, float* ple_conv_state, float* res_hc, int M, float eps, cudaStream_t stream);
void launch_ple_fused_step(
    const float* key,          // [4, 2048]
    const float* value,        // [2048]
    const float* norm_key_w,   // [4, 2048]
    const float* norm_q_w,     // [4, 2048]
    const float* norm_conv_w,  // [4, 2048]
    const __nv_bfloat16* conv_w, // [8192, 4]
    float* ple_conv_state,     // [8192, 9] (hist=(4-1)*3=9)
    float* res_hc,             // [4, 2048] (in/out)
    float eps, cudaStream_t stream);

// --- Batched カーネル (kernels_batched.cu, M = 1..16: Prefill & DFlash2 Verify) ---
void launch_gemm_q4h64_batched(const void* W, const float* X, float* Y, int M, int N, int K, float scale, cudaStream_t stream);
void launch_gemm_q4h64_batched_h16(const void* W, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream, bool force_lin_q4 = false);
void set_quant_luts(bool q3_is_lm, bool q4_is_lm);
void launch_gemm_bf16_batched(const __nv_bfloat16* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream);
void launch_verify_router_gate(const float* router, const float* gate, const float* x,
                               float* logits, float* scalar, int M, cudaStream_t stream);
void launch_gemm_f32_batched(const float* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream);
void launch_grouped_rms_norm_batched(const float* x, const float* w, float* out, int M, int hc, int n_embd, float eps, cudaStream_t stream);
void launch_grouped_rms_norm_wht128_batched(const float* x, const float* w, float* out, __half* out_h16, int M, int hc, int n_embd, float eps, cudaStream_t stream);
void launch_grouped_rms_norm_wht128_h16_batched(const float* x, const float* w, __half* out_h16_xn, __half* out_h16_wht, int M, int hc, int n_embd, float eps, cudaStream_t stream);
void launch_hc_post_combine_rms_norm_wht128_h16_batched(
    float* res, const void* block_out, bool block_out_h16, const void* lo_inj, bool lo_inj_h16, const float* norm_w,
    __half* out_h16_xn, __half* out_h16_wht, int M, int hc, int n_embd, int lo_inj_stride, float eps, cudaStream_t stream);
// M=1 の HC down + SiLU + WHT-128 (hc_lo_silu_fwht_batched まで 1 カーネル)
void launch_hc_down_silu_fwht_m1(const void* W, const __half* X_h16, float* Y, __half* lo_h16, int N, int K, float scale, cudaStream_t stream);
// [shexp ゲート加算 (sh_out != nullptr の時)] + HC Post-Combine + 次の RMSNorm+WHT128 (xn は FP32)
void launch_hc_post_combine_rms_norm_wht128_f32(
    float* res, const float* block_out, const float* sh_out, const float* sh_scalar,
    const float* lo_inj, const float* norm_w, float* out_xn, __half* out_wht_h16,
    int M, int hc, int n_embd, int lo_inj_stride, float eps, cudaStream_t stream);
void launch_hc_pre_mix_batched(const float* xn, const float* gate, float* mixed, int M, int hc, int n_embd, cudaStream_t stream);
void launch_hc_pre_mix_wht128_batched(const float* xn, const float* gate, float* mixed, __half* mixed_h16, int M, int hc, int n_embd, cudaStream_t stream);
void launch_hc_pre_mix_wht128_h16_batched(const __half* xn_h16, const __half* gate_h16, float* mixed, __half* mixed_h16, int M, int hc, int n_embd, cudaStream_t stream);
void launch_hc_up_pre_mix_batched_h16(const void* W_up, const __half* lo_h16, const float* xn, float* mixed, __half* mixed_h16, int M, int n_embd, cudaStream_t stream);
void launch_hc_post_combine_batched(float* res, const float* block_out, const void* lo_inj, int M, int hc, int n_embd, int lo_inj_stride, cudaStream_t stream, bool lo_inj_h16 = false);
void launch_hc_lo_silu_fwht_batched(const void* lo_inj, __half* lo_h16, int M, int lo_inj_stride, cudaStream_t stream, bool lo_inj_h16 = false);
void launch_gdn_batched_step(
    const void* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* qkv_conv_scratch, float* out_normed,
    int M, float eps, cudaStream_t stream, void* wy_scratch = nullptr, bool qkvz_h16 = false,
    float* conv_state_out = nullptr, float* ssm_state_out = nullptr, bool verify_df = false, __half* verify_fwht = nullptr);
void launch_full_attn_batched_step(
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    int M, int start_pos, float rope_base, float eps, cudaStream_t stream);
// KV 長方向に分割する Attention (kernels_batched.cu、PIPE2_ATTN_SPLIT=256/512/1024/2048、既定オフ)。configure は読み込み時に 1 回 (確保したバイト数を返す)
size_t attn_split_configure(int width, int max_ctx, int max_m);
int attn_split_width();
int attn_split_share();
extern "C" __declspec(dllexport) void pipe2_attn_set_share(int share);
extern "C" __declspec(dllexport) void pipe2_attn_set_alloc_only(int on);
extern "C" __declspec(dllexport) void pipe2_attn_set_bal(int target);
void gqa_decode_kernel_ext(const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out, const int32_t* d_pos, float kq_scale, cudaStream_t stream);
bool launch_attn_split(const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out,
                       int M, const int32_t* d_pos, float kq_scale, cudaStream_t stream, bool decode = false, int kv_bucket = 0);   // decode: M=1 の通常の decode (BAL54 の対象)。verify は false のまま
void launch_full_attn_batched_step_dpos(
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    int M, const int32_t* d_start_pos, float rope_base, float eps, cudaStream_t stream, int kv_bucket = 0);
void launch_router_verify256(const float* logits, int32_t* ids, float* w, int M, cudaStream_t st);
void launch_router_topk8_batched(const float* logits, int32_t* top_ids, float* top_w, int M, int n_expert, cudaStream_t stream);
void launch_shexp_gate_add_batched(float* out, const void* shexp, const float* gate_scalars, int M, int n_embd, cudaStream_t stream, bool shexp_h16 = false);
void launch_moe_reduce_shexp(float* out, const void* shexp, const float* gate_scalars, int M, int n_embd, cudaStream_t stream, bool shexp_h16, const MoePart& mp);
extern bool g_moe_defer_reduce, g_moe_deferred;
bool moe_dn_h16_on();
bool moe_dn_part_h16(bool gu_is_q2h, bool dn_is_q2h, bool dn_is_q4h);
bool moe_fuse_sh_on();
void launch_moe_q3h128_batched(
    const void* W_gate, const void* W_up, const void* W_down,
    const __half* X_h16, const int32_t* top_ids, const float* top_w,
    float* inter_buf, __half* inter_h16_buf, float* out, int32_t* dedup_scratch,
    int M, int n_embd, int n_ff, cudaStream_t stream, const MoePart& mp);
void launch_moe_q2h128_batched(
    const void* W_gate, const void* W_up, const void* W_down,
    const __half* X_h16, const int32_t* top_ids, const float* top_w,
    float* inter_buf, __half* inter_h16_buf, float* out, int32_t* dedup_scratch,
    int M, int n_embd, int n_ff, cudaStream_t stream, const MoePart& mp);
void set_fp4gu_mode(bool on);
void fp4gu_register_layer(const void* gate);   // この gate の層は F64 (層ごとの Q3/F64 混合)
// Non-null only during opt-in DFlash2 verify graph capture.
void launch_verify_dn_add(const MoePart& mp, float* out, const float* shared_out,
                          const float* gates, int M, int D, cudaStream_t stream);
struct VerifyMoeOptions {
    int flags;
    cudaEvent_t* marks;
    cudaEvent_t down_ready=nullptr;
    cudaEvent_t gu_ready=nullptr;
    const struct LruState* pending=nullptr;
    bool* defer_fp32=nullptr; // Host-only decision during graph construction.
};
void launch_moe_mixed_batched(
    const void* W_gate, const void* W_up, const void* W_down,
    const __half* X_h16, const int32_t* top_ids, const float* top_w,
    float* inter_buf, __half* inter_h16_buf, float* out, int32_t* dedup_scratch,
    bool gu_is_q2h, bool dn_is_q2h, int M, int n_embd, int n_ff, cudaStream_t stream, const MoePart& mp,
    bool dn_is_q4h = false, const VerifyMoeOptions* verify = nullptr);
void launch_tap_copy_batched(const float* cur, float* tap_dst, int M, int n_embd, int tap_idx, int n_taps, cudaStream_t stream);
bool df2_tap_block_input();
int df2_tap_shift();
void launch_hc_stream_mean_batched(const float* res_hc, float* tap_dst, int M, int hc, int n_embd, int tap_idx, int n_taps, cudaStream_t stream);
struct SampleParams {
    float    temp           = 0.0f;
    float    top_p          = 0.95f;
    int32_t  top_k          = 20;
    float    repeat_penalty = 1.0f;
    uint64_t seed           = 1;
    int32_t  n_recent       = 0;
    int32_t  pad            = 0;
};

void launch_step_input(float* res, float* ple, int32_t* pos, SampleParams* config, int32_t* recent,
                      const float* emb_src, const float* ple_src, const int32_t* pos_src,
                      const SampleParams* config_src, const int32_t* recent_src, cudaStream_t stream);
void launch_argmax_batched(const float* logits, int32_t* out_ids, int M, int n_vocab, cudaStream_t stream);
void launch_argmax_batched_mapped(const float* logits, const int32_t* id_map, int32_t* out_ids, int M, int n_vocab, cudaStream_t stream);
void launch_sample_batched(float* logits, const SampleParams* d_params, const int32_t* d_recent_toks,
                           int32_t* out_ids, int M, int n_vocab, cudaStream_t stream);
void launch_gather_q4h64_rows(const void* src_w, const int32_t* row_ids, void* dst_w, int n_rows, int K, cudaStream_t stream);

// --- 8並列独立スロット専用カーネル (各スロット独立の GDN / FullAttn 状態) ---
void launch_gdn_parallel_step(
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_states_base, size_t conv_slot_stride,
    float* ssm_states_base,  size_t ssm_slot_stride,
    float* qkv_conv_scratch, float* out_normed,
    int S, float eps, cudaStream_t stream);
void launch_full_attn_parallel_step(
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_caches_base, BlockQ4H64* v_caches_base, size_t kv_slot_stride,
    float* attn_out, int S, const int32_t* d_slot_pos, float rope_base, float eps, cudaStream_t stream);
void launch_broadcast_emb_to_hc(const float* emb, float* res_hc, int M, int hc, int n_embd, cudaStream_t stream);
void launch_dequant_q4h64_to_fp16(const void* W_q4, __half* W_fp16, int N, int K, cudaStream_t stream);
void launch_gemm_q4h64_tc(
    void* cublas_handle, const void* W_q4, __half* W_fp16_scratch,
    const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream);
void launch_gemm_q4h64_tc_h16(
    void* cublas_handle, const void* W_q4, __half* W_fp16_scratch,
    const __half* X_h16, __half* Y_h16, int M, int N, int K, float scale, cudaStream_t stream);
void launch_full_attn_prefill_tc(
    void* cublas_handle, __half* scratch_fp16,
    float* q_full, float* k_cur, const float* v_cur, float* gate_out,
    const float* q_norm_w, const float* k_norm_w,
    BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out,
    int M, int start_pos, float rope_base, float eps, cudaStream_t stream);
void launch_gdn_prefill_wy_tc(
    void* cublas_handle, __half* scratch_fp16,
    const float* qkvz, const float* ba, const float* conv_w,
    const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* qkv_conv_scratch, float* out_normed,
    int M, float eps, cudaStream_t stream);

void launch_repack_q3h128_to_tile16(void* W_gpu, void* tmp_gpu, int n_exp, int n_rows, int n_blks, cudaStream_t stream);
void launch_repack_q4h64_to_tile16(void* W_gpu, void* tmp_gpu, int n_exp, int n_rows, int n_blks, cudaStream_t stream);
void launch_tile16_pair512(const void* A, const void* B, const __half* X, float* Ya, float* Yb, int M, int K, cudaStream_t stream);
void launch_gemm_q4h64_tile16_h16(const void* W_tile, const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream);
void launch_dequant_q4h64_tile16_to_fp16(const void* W_tile, __half* W_fp16, int N, int K, cudaStream_t stream);
void moe_i8_gu_test(const void* Wg, const void* Wu, const void* Wd, bool dn_q4, const __half* X, const int32_t* top_ids, const float* top_w,
                    const float* ref_out, int M, int n_embd, int n_ff, int layer, cudaStream_t st, const MoePart& mp);
bool hc_fuseup_on();
void launch_hc_up_pre_mix_fused(const void* W_up_q4, __half* W_fp16_scratch, const __half* lo_h, const __half* xn_h16,
                                float* mixed, __half* mixed_h16, int M, int n_embd, cudaStream_t stream);
bool hc_noxn_on();
bool hc_nowht_on();
void launch_gemm_q4h64_tc_h16_kwht(
    void* cublas_handle, const void* W_q4, __half* W_fp16_scratch,
    const __half* X_h16, __half* Y_h16, int M, int N, int K, float scale, cudaStream_t stream);
void launch_hc_pre_mix_wht128_h16_from_wht(const __half* xn_wht_h16, const __half* gate_h16, float* mixed, __half* mixed_h16, int M, int hc, int n_embd, cudaStream_t stream);
void register_nvf4_weight(const void* q4_ptr, const void* nvf4_tiles, float gs);
bool try_nvf4_qkv(const void* qw, const void* kw, const void* vw, const __half* input,
    float* q, float* k, float* v, int M, int K, void* scratch, size_t capacity,
    cudaStream_t st, cudaStream_t aux, bool parallel, cudaEvent_t ready, cudaEvent_t done);

void launch_gemm_q4h64_tile16_tc(
    void* cublas_handle, const void* W_tile, __half* W_fp16_scratch,
    const __half* X_h16, float* Y, int M, int N, int K, float scale, cudaStream_t stream);
void launch_gemm_q4h64_tile16_tc_h16(
    void* cublas_handle, const void* W_tile, __half* W_fp16_scratch,
    const __half* X_h16, __half* Y_h16, int M, int N, int K, float scale, cudaStream_t stream);
void launch_gather_q4h64_tile16_rows(const void* src_tile, const int32_t* row_ids, void* dst_blk, int n_rows, int K, cudaStream_t stream);
void launch_moe_q3h128_tile_gu(const void* W_gate, const void* W_up, const void* X, bool x_half,
                               const int32_t* top_ids, float* inter_out, int M, int n_ff, int n_embd, cudaStream_t stream);
void launch_moe_q3h128_tile_dn(const void* W_down, const void* inter, bool x_half,
                               const int32_t* top_ids, const float* top_w, float* out, int M, int n_embd, int n_ff, cudaStream_t stream);

// QSA インデクサー (PIPE2_QSA_IX=1、既定オフ): 層の入力 x (FP32 [M,2048]) から選択を作り、次の launch_full_attn_prefill_tc がそれで詰め読みする
struct QsaDecodeState;   // qsa_engine.h
bool qsa_ix_on();
void qsa_indexer_prefill(void* cublas, int ai, const void* wq, const void* wk, const float* qn, const float* kn, const float* x, int M, int start_pos, int max_ctx, float rope_base, float eps, cudaStream_t st, float* union_base, QsaDecodeState* dec = nullptr);   // union_base: d_b_union (一時領域を中に置く) か nullptr
bool qsa_union_on();

} // namespace pipe2
// MTP の prefill 追いつき (バッチ)
namespace pipe2 {
void launch_mtp_cat(const float* en, const float* hn, float* cat, int M, cudaStream_t st);
void launch_mtp_rope_kv_write(float* q_full, float* k_cur, const float* v_cur, float* gate_out, const float* q_norm_w, const float* k_norm_w,
                              BlockQ4H64* k_cache, BlockQ4H64* v_cache, int M, int start_pos, float rope_base, float eps, cudaStream_t st);
}
