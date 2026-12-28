#include "pipe2_dflash2.h"
#include "pipe2_kernels.cuh"
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <math_constants.h>
#include <fstream>
#include <unordered_map>

namespace pipe2 {
// DFlash2 selector の重みと作業領域 (load で設定)
static float* g_df2_conf = nullptr; // [8] 各 draft 位置の 1 位の確率 (位置 1..)
static const void* g_sel_hidden = nullptr;
static const void* g_sel_pred = nullptr;
static const void* g_sel_succ = nullptr;
static int   g_sel_rank = 0;
static int32_t* g_sel_cand = nullptr;   // [8, 16]
static float*   g_sel_unary = nullptr;  // [8, 16]
static float*   g_sel_hp = nullptr;     // [8, 256]


// --- DFlash2 専用カーネル群 ---

__global__ void df2_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int M, int D, float eps) {
    int m = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float* xm = x + (size_t)m * D;
    float* om = out + (size_t)m * D;
    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xm[i]; sq += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float ws[8], inv;
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 8; ++i) tot += ws[i];
        inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float s = inv;
    for (int i = tid; i < D; i += 256) om[i] = xm[i] * s * w[i];
}

// DFlash2 動的 1D Conv (kernel=2, group=16, n_groups=128)
// dynamic: [B, 2 sides, 2 taps, 128 groups]
// base:    [2 sides, 2 taps, 2048]
__global__ void df2_conv_kernel(
    const float* __restrict__ hidden, // [B, 2048]
    const float* __restrict__ dyn,    // [B, 512]
    const float* __restrict__ base,   // [2, 2, 2048]
    float* __restrict__ out,          // [B, 2048]
    int B, int side) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x; // 0..2047
    if (i >= 2048 || b >= B) return;
    int grp = i >> 4; // i / 16 (0..127)

    // side offset in dyn: side * (2 * 128) = side * 256
    const float* dm = dyn + (size_t)b * 512 + side * 256;
    const float* bm = base + (size_t)side * (2 * 2048);

    float w0 = dm[grp]       + bm[i];
    float w1 = dm[128 + grp] + bm[2048 + i];

    float v0 = hidden[(size_t)b * 2048 + i];
    float v1 = (b > 0) ? hidden[(size_t)(b - 1) * 2048 + i] : 0.0f;
    out[(size_t)b * 2048 + i] = w0 * v0 + w1 * v1;
}

// Q/K per-head RMSNorm (head_dim=128) + RoPE (rope_dim=128, half-split)
__global__ void df2_head_norm_rope_kernel(
    float* __restrict__ x, const float* __restrict__ w,
    int M, int n_heads, int start_pos, const int32_t* __restrict__ d_start_pos, float rope_base, float eps) {
    int m = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int sp = d_start_pos ? *d_start_pos : start_pos;
    float* ptr = x + ((size_t)m * n_heads + h) * 128;
    float v = ptr[tid];
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float ws[4], inv, svec[128];
    if ((tid & 31) == 0) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) inv = rsqrtf((ws[0]+ws[1]+ws[2]+ws[3]) / 128.0f + eps);
    __syncthreads();
    svec[tid] = v * inv * w[tid];
    __syncthreads();

    int pair_i = (tid < 64) ? tid : (tid - 64);
    float theta = (float)(sp + m) / powf(rope_base, (float)(2 * pair_i) / 128.0f);
    float c = cosf(theta), s = sinf(theta);
    float x0 = svec[pair_i], x1 = svec[pair_i + 64];
    ptr[tid] = (tid < 64) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

__global__ void df2_kv_write_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                    __half* __restrict__ kc, __half* __restrict__ vc, int M,
                                    int start_pos, const int32_t* __restrict__ d_start_pos) {
    int m = blockIdx.y;
    int kh = blockIdx.x; // 0..1
    int tid = threadIdx.x; // 0..127
    int sp = d_start_pos ? *d_start_pos : start_pos;
    int slot = (sp + m) & 2047; // 2048 リングバッファ
    size_t dst = ((size_t)slot * 2 + kh) * 128 + tid;
    size_t src = ((size_t)m * 2 + kh) * 128 + tid;
    kc[dst] = __float2half(k[src]);
    vc[dst] = __float2half(v[src]);
}

// DFlash2 Attention: Q[B, 16, 128] attends to Context KV [win_start..ctx_len-1] + Block KV [0..B-1] (NON-CAUSAL / 双方向!)
// 1 Warp (32 threads) × 4 dims/thread = 128 dims -> __syncthreads() 完全ゼロ & uint2 コアレスロード！
__global__ void df2_attn_kernel(
    const float* __restrict__ q,       // [B, 16, 128]
    const float* __restrict__ k_blk,   // [B, 2, 128]
    const float* __restrict__ v_blk,   // [B, 2, 128]
    const __half* __restrict__ k_ctx,  // [2048, 2, 128]
    const __half* __restrict__ v_ctx,  // [2048, 2, 128]
    float* __restrict__ out,           // [B, 16, 128]
    int B, int ctx_len_val, const int32_t* __restrict__ d_ctx_len, float kq_scale) {
    int b    = blockIdx.y;
    int qh   = blockIdx.x; // 0..15
    int kh   = qh >> 3;    // 0..1
    int lane = threadIdx.x; // 0..31 (各スレッドが 4 次元: lane*4 .. lane*4+3)
    int ctx_len = d_ctx_len ? *d_ctx_len : ctx_len_val;

    float4 qv = reinterpret_cast<const float4*>(q + ((size_t)b * 16 + qh) * 128)[lane];
    qv.x *= kq_scale; qv.y *= kq_scale; qv.z *= kq_scale; qv.w *= kq_scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    const uint2* k_ctx4 = reinterpret_cast<const uint2*>(k_ctx);
    const uint2* v_ctx4 = reinterpret_cast<const uint2*>(v_ctx);
    const float4* k_blk4 = reinterpret_cast<const float4*>(k_blk);
    const float4* v_blk4 = reinterpret_cast<const float4*>(v_blk);

    int win_start = (ctx_len > 2048) ? (ctx_len - 2048) : 0;
    // 1. Context KV (2048 リングバッファ、バリアゼロ!)
    for (int t = win_start; t < ctx_len; ++t) {
        int slot = t & 2047;
        size_t off4 = ((size_t)slot * 2 + kh) * 32 + lane;
        uint2 kr = __ldg(k_ctx4 + off4);
        float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
        float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
        float sc = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffff, sc, o);
        float nm = fmaxf(m_max, sc);
        float al = expf(m_max - nm);
        float p  = expf(sc - nm);
        uint2 vr = __ldg(v_ctx4 + off4);
        float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
        float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
        o0 = o0 * al + p * v01.x;
        o1 = o1 * al + p * v01.y;
        o2 = o2 * al + p * v23.x;
        o3 = o3 * al + p * v23.y;
        l_sum = l_sum * al + p;
        m_max = nm;
    }
    // 2. Block-internal NON-CAUSAL (Bidirectional) KV (0..B-1)
    for (int j = 0; j < B; ++j) {
        size_t off4 = ((size_t)j * 2 + kh) * 32 + lane;
        float4 kv = k_blk4[off4];
        float sc = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffff, sc, o);
        float nm = fmaxf(m_max, sc);
        float al = expf(m_max - nm);
        float p  = expf(sc - nm);
        float4 vv = v_blk4[off4];
        o0 = o0 * al + p * vv.x;
        o1 = o1 * al + p * vv.y;
        o2 = o2 * al + p * vv.z;
        o3 = o3 * al + p * vv.w;
        l_sum = l_sum * al + p;
        m_max = nm;
    }
    float inv = 1.0f / fmaxf(l_sum, 1e-8f);
    reinterpret_cast<float4*>(out + ((size_t)b * 16 + qh) * 128)[lane] = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
}

__global__ void df2_add_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void df2_silu_mul_kernel(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = g[i];
        g[i] = (v / (1.0f + expf(-v))) * u[i];
    }
}

// --- DFlash2Drafter 実装 ---

DFlash2Drafter::~DFlash2Drafter() {
    cudaFree(d_weights_);
    cudaFree(d_k_cache_); cudaFree(d_v_cache_);
    cudaFree(d_inp_g_); cudaFree(d_hidden_); cudaFree(d_norm_); cudaFree(d_conv_); cudaFree(d_dyn_);
    cudaFree(d_q_); cudaFree(d_k_); cudaFree(d_v_); cudaFree(d_attn_); cudaFree(d_out_);
    cudaFree(d_ff_g_); cudaFree(d_ff_u_); cudaFree(d_ff_h_); cudaFree(d_cur_h_); cudaFree(d_tap_h_);
}

// draft の 2D 重みが Q8H_G64 (dtype 3) なら Q8 版、Q4H_G64 なら従来 (FORCE_LIN) 版
static bool g_df2_q8 = false;
static void df2_gemm(const void* W, const __half* X, float* Y, int M, int N, int K, float scale, cudaStream_t stream) {
    if (g_df2_q8) launch_gemm_q8h64_batched_h16(W, X, Y, M, N, K, scale, stream);
    else          launch_gemm_q4h64_batched_h16(W, X, Y, M, N, K, scale, stream, true);
}

bool DFlash2Drafter::load(const std::string& path, int max_ctx) {
    (void)max_ctx;
    max_ctx_ = KV_CAP; // 2048 リングバッファ固定 (10 MiB, 32K 時 150 MiB 節約!)
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[DF2] cannot open %s\n", path.c_str()); return false; }

    f.read(reinterpret_cast<char*>(&hdr_), sizeof(hdr_));
    if (hdr_.magic != 0x32464450u) { fprintf(stderr, "[DF2] bad magic 0x%x\n", hdr_.magic); return false; }

    std::vector<Df2Entry> entries(hdr_.n_tensors);
    f.read(reinterpret_cast<char*>(entries.data()), sizeof(Df2Entry) * hdr_.n_tensors);

    const size_t align = 256;
    const size_t data_start = ((sizeof(Df2Header) + sizeof(Df2Entry) * hdr_.n_tensors + align - 1) / align) * align;

    size_t total = 0;
    std::vector<size_t> offs(hdr_.n_tensors);
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i) {
        offs[i] = total;
        total += ((entries[i].nbytes + align - 1) / align) * align;
    }

    if (cudaMalloc(&d_weights_, total) != cudaSuccess) return false;
    std::vector<uint8_t> buf(64u << 20);
    std::unordered_map<std::string, const void*> pm;
    g_df2_q8 = false;
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i) if (entries[i].dtype == 3) g_df2_q8 = true;
    if (g_df2_q8) fprintf(stderr, "[DF2] Q8H_G64 weights\n");
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i) {
        const auto& e = entries[i];
        f.seekg((std::streamoff)(data_start + e.offset), std::ios::beg);
        size_t rem = e.nbytes, off = 0;
        while (rem > 0) {
            size_t ch = (rem < buf.size()) ? rem : buf.size();
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)ch);
            cudaMemcpy(d_weights_ + offs[i] + off, buf.data(), ch, cudaMemcpyHostToDevice);
            off += ch; rem -= ch;
        }
        pm[e.name] = d_weights_ + offs[i];
    }

    auto gp = [&](const std::string& n) -> const void* { auto it = pm.find(n); return it != pm.end() ? it->second : nullptr; };
    fc_w_       = gp("fc.weight");
    enc_norm_w_ = (const float*)gp("enc.output_norm.weight");
    out_norm_w_ = (const float*)gp("output_norm.weight");
    g_sel_hidden = gp("selector_hidden.weight");
    g_sel_pred   = gp("selector_predecessor.weight");
    g_sel_succ   = gp("selector_successor.weight");
    g_sel_rank = 0;
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i)
        if (std::string(entries[i].name) == "selector_predecessor.weight") {
            g_sel_rank = (int)entries[i].shape[0];
            if (entries[i].dtype != 2) g_sel_pred = nullptr; // Q4H_G64 のみ対応
        }
    if (!g_df2_conf) { cudaMalloc(&g_df2_conf, 8 * sizeof(float)); cudaMemset(g_df2_conf, 0, 8 * sizeof(float)); }
    if (!g_sel_cand) { cudaMalloc(&g_sel_cand, 8 * 16 * sizeof(int32_t)); cudaMalloc(&g_sel_unary, 8 * 16 * sizeof(float)); cudaMalloc(&g_sel_hp, 8 * 256 * sizeof(float)); }
    fprintf(stderr, "[DF2] selector: %s (rank %d)\n", (g_sel_hidden && g_sel_pred && g_sel_succ) ? "on" : "missing", g_sel_rank);

    layers_.resize(hdr_.n_layer);
    for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        auto& L = layers_[il];
        L.attn_norm      = (const float*)gp(p + "attn_norm.weight");
        L.attn_conv_proj = gp(p + "attn_conv_proj.weight");
        L.attn_conv_base = (const float*)gp(p + "attn_conv_base");
        L.wq             = gp(p + "attn_q.weight");
        L.wk             = gp(p + "attn_k.weight");
        L.wv             = gp(p + "attn_v.weight");
        L.wo             = gp(p + "attn_output.weight");
        L.q_norm         = (const float*)gp(p + "attn_q_norm.weight");
        L.k_norm         = (const float*)gp(p + "attn_k_norm.weight");
        L.ffn_norm       = (const float*)gp(p + "ffn_norm.weight");
        L.ffn_conv_proj  = gp(p + "ffn_conv_proj.weight");
        L.ffn_conv_base  = (const float*)gp(p + "ffn_conv_base");
        L.ffn_gate       = gp(p + "ffn_gate.weight");
        L.ffn_up         = gp(p + "ffn_up.weight");
        L.ffn_down       = gp(p + "ffn_down.weight");
    }

    size_t kv_sz = (size_t)hdr_.n_layer * max_ctx_ * 2 * 128 * sizeof(__half);
    cudaMalloc(&d_k_cache_, kv_sz);
    cudaMalloc(&d_v_cache_, kv_sz);

    constexpr size_t MB = 64;
    cudaMalloc(&d_inp_g_,  MB * 2048  * sizeof(float));
    cudaMalloc(&d_hidden_, MB * 2048  * sizeof(float));
    cudaMalloc(&d_norm_,   MB * 2048  * sizeof(float));
    cudaMalloc(&d_conv_,   MB * 2048  * sizeof(float));
    cudaMalloc(&d_dyn_,    MB * 512   * sizeof(float));
    cudaMalloc(&d_q_,      MB * 2048  * sizeof(float));
    cudaMalloc(&d_k_,      MB * 256   * sizeof(float));
    cudaMalloc(&d_v_,      MB * 256   * sizeof(float));
    cudaMalloc(&d_attn_,   MB * 2048  * sizeof(float));
    cudaMalloc(&d_out_,    MB * 2048  * sizeof(float));
    cudaMalloc(&d_ff_g_,   MB * 6144  * sizeof(float));
    cudaMalloc(&d_ff_u_,   MB * 6144  * sizeof(float));
    cudaMalloc(&d_ff_h_,   MB * 6144  * sizeof(float));
    cudaMalloc(&d_cur_h_,  MB * 2048  * sizeof(float));
    cudaMalloc(&d_tap_h_,  MB * 10240 * sizeof(float));

    printf("[DF2] loaded %u layers (%.1f MiB, Q4H_G64), block_size=%u, taps=[%u,%u,%u,%u,%u]\n",
           hdr_.n_layer, (double)total / (1024.0*1024.0), hdr_.block_size,
           hdr_.target_layers[0], hdr_.target_layers[1], hdr_.target_layers[2], hdr_.target_layers[3], hdr_.target_layers[4]);
    return true;
}

void DFlash2Drafter::reset() {
    // KV cache は ctx_len で管理するためクリア不要
}

void DFlash2Drafter::inject_context(const float* d_tap_feats, int n_inj, int start_pos, cudaStream_t stream) {
    if (!d_weights_ || n_inj <= 0) return;
    __half* tap_h16 = reinterpret_cast<__half*>(d_tap_h_);
    __half* cur_h16 = reinterpret_cast<__half*>(d_cur_h_);
    size_t layer_kv_stride = (size_t)max_ctx_ * 2 * 128;

    for (int off = 0; off < n_inj; off += 64) {
        int cur_n = n_inj - off;
        if (cur_n > 64) cur_n = 64;
        const float* tf_sub = d_tap_feats + (size_t)off * 10240;
        launch_fwht_128_h16(tf_sub, tap_h16, cur_n, 10240, stream);
        df2_gemm(fc_w_, tap_h16, d_norm_, cur_n, 2048, 10240, 1.0f, stream);
        df2_rms_norm_kernel<<<cur_n, 256, 0, stream>>>(d_norm_, enc_norm_w_, d_inp_g_, cur_n, 2048, hdr_.rms_eps);
        launch_fwht_128_h16(d_inp_g_, cur_h16, cur_n, 2048, stream);

        for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            const auto& L = layers_[il];
            df2_gemm(L.wk, cur_h16, d_k_, cur_n, 256, 2048, 1.0f, stream);
            df2_gemm(L.wv, cur_h16, d_v_, cur_n, 256, 2048, 1.0f, stream);
            df2_head_norm_rope_kernel<<<dim3(2, cur_n), 128, 0, stream>>>(d_k_, L.k_norm, cur_n, 2, start_pos + off, nullptr, hdr_.rope_base, hdr_.rms_eps);
            df2_kv_write_kernel<<<dim3(2, cur_n), 128, 0, stream>>>(
                d_k_, d_v_, d_k_cache_ + il * layer_kv_stride, d_v_cache_ + il * layer_kv_stride, cur_n, start_pos + off, nullptr);
        }
    }
}

void DFlash2Drafter::inject_context_dpos(const float* d_tap_feats, int n_inj, const int32_t* d_start_pos, cudaStream_t stream) {
    if (!d_weights_ || n_inj <= 0 || n_inj > 64) return;
    __half* tap_h16 = reinterpret_cast<__half*>(d_tap_h_);
    __half* cur_h16 = reinterpret_cast<__half*>(d_cur_h_);
    size_t layer_kv_stride = (size_t)max_ctx_ * 2 * 128;

    launch_fwht_128_h16(d_tap_feats, tap_h16, n_inj, 10240, stream);
    df2_gemm(fc_w_, tap_h16, d_norm_, n_inj, 2048, 10240, 1.0f, stream);
    df2_rms_norm_kernel<<<n_inj, 256, 0, stream>>>(d_norm_, enc_norm_w_, d_inp_g_, n_inj, 2048, hdr_.rms_eps);
    launch_fwht_128_h16(d_inp_g_, cur_h16, n_inj, 2048, stream);

    for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
        const auto& L = layers_[il];
        df2_gemm(L.wk, cur_h16, d_k_, n_inj, 256, 2048, 1.0f, stream);
        df2_gemm(L.wv, cur_h16, d_v_, n_inj, 256, 2048, 1.0f, stream);
        df2_head_norm_rope_kernel<<<dim3(2, n_inj), 128, 0, stream>>>(d_k_, L.k_norm, n_inj, 2, 0, d_start_pos, hdr_.rope_base, hdr_.rms_eps);
        df2_kv_write_kernel<<<dim3(2, n_inj), 128, 0, stream>>>(
            d_k_, d_v_, d_k_cache_ + il * layer_kv_stride, d_v_cache_ + il * layer_kv_stride, n_inj, 0, d_start_pos);
    }
}

// ================= DFlash2 candidate selector =================
// 各位置の上位 16 候補 (unary = logits) から、直前のトークン pred とのつながり
// score = unary + B[cand] . (A[pred] * hp)  (A/B = predecessor/successor codebook, hp = selector_hidden(out)) で 1 つ選ぶ。
// 位置 0 の pred は anchor (d_out_ids[0] にエンジンが書く)。codebook は Q4H_G64 (Hadamard 回転済み) なので行ごとに逆回転する。

__global__ void df2_topk16_kernel(const float* __restrict__ logits, const int32_t* __restrict__ vmap, int nv,
                                  int32_t* __restrict__ cand, float* __restrict__ unary) {
    int row = blockIdx.x, tid = threadIdx.x;
    const float* lg = logits + (size_t)row * nv;
    float v[16]; int id[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { v[k] = -INFINITY; id[k] = -1; }
    for (int i = tid; i < nv; i += 256) {
        float x = lg[i];
        if (x > v[15]) {
            int k = 15;
            while (k > 0 && v[k - 1] < x) { v[k] = v[k - 1]; id[k] = id[k - 1]; --k; }
            v[k] = x; id[k] = i;
        }
    }
    __shared__ float sv[256 * 16]; __shared__ int si[256 * 16];
    __shared__ float rv[256]; __shared__ int rt[256];
    for (int k = 0; k < 16; ++k) { sv[tid * 16 + k] = v[k]; si[tid * 16 + k] = id[k]; }
    int head = 0;
    __syncthreads();
    for (int r = 0; r < 16; ++r) {
        rv[tid] = head < 16 ? sv[tid * 16 + head] : -INFINITY; rt[tid] = tid;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                float a = rv[tid], b = rv[tid + st];
                if (b > a || (b == a && rt[tid + st] < rt[tid])) { rv[tid] = b; rt[tid] = rt[tid + st]; }
            }
            __syncthreads();
        }
        int w = rt[0];
        if (tid == w) {
            int li = si[tid * 16 + head];
            cand[row * 16 + r] = vmap ? vmap[li] : li;
            unary[row * 16 + r] = sv[tid * 16 + head];
            head++;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void df2_wht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float s = (lane & mask) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xffffffff, v0, mask), o1 = __shfl_xor_sync(0xffffffff, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffff, v2, mask), o3 = __shfl_xor_sync(0xffffffff, v3, mask);
        v0 = o0 + s * v0; v1 = o1 + s * v1; v2 = o2 + s * v2; v3 = o3 + s * v3;
    }
    constexpr float inv = 0.08838834764831845f;
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
}

// Q4H_G64 の 256 要素行を warp で復元 (逆回転込み)。lane は要素 c*128 + 4*lane + t (c=0,1, t=0..3) を持つ
__device__ __forceinline__ void df2_decode_row256(const BlockQ4H64* __restrict__ W, int row, int lane, float o[2][4]) {
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        int e0 = c * 128 + 4 * lane;
        const BlockQ4H64* blk = W + (size_t)row * 4 + (e0 >> 6);
        float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
        int bo = (e0 & 63) >> 1;
        uint8_t b0 = __ldg(&blk->qs[bo]), b1 = __ldg(&blk->qs[bo + 1]);
        o[c][0] = ((int)(b0 & 15) - 8) * d; o[c][1] = ((int)(b0 >> 4) - 8) * d;
        o[c][2] = ((int)(b1 & 15) - 8) * d; o[c][3] = ((int)(b1 >> 4) - 8) * d;
        df2_wht128_warp(o[c][0], o[c][1], o[c][2], o[c][3], lane);
    }
}

__global__ void df2_selector_pick_kernel(const BlockQ4H64* __restrict__ A, const BlockQ4H64* __restrict__ Bc,
                                         const float* __restrict__ hp, const int32_t* __restrict__ cand,
                                         const float* __restrict__ unary, int32_t* __restrict__ out_ids, int n_pred) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_ah[256];
    __shared__ float s_sc[16];
    __shared__ int s_pred;
    if (tid == 0) s_pred = out_ids[0];
    __syncthreads();
    for (int i = 0; i < n_pred; ++i) {
        if (warp == 0) {
            float a[2][4];
            df2_decode_row256(A, s_pred, lane, a);
            #pragma unroll
            for (int c = 0; c < 2; ++c)
                #pragma unroll
                for (int t = 0; t < 4; ++t) { int e = c * 128 + 4 * lane + t; s_ah[e] = a[c][t] * hp[i * 256 + e]; }
        }
        __syncthreads();
        for (int j = warp; j < 16; j += 8) {
            float b[2][4];
            df2_decode_row256(Bc, cand[i * 16 + j], lane, b);
            float dot = 0.f;
            #pragma unroll
            for (int c = 0; c < 2; ++c)
                #pragma unroll
                for (int t = 0; t < 4; ++t) dot += b[c][t] * s_ah[c * 128 + 4 * lane + t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) s_sc[j] = unary[i * 16 + j] + dot;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0; float bv = s_sc[0];
            for (int j = 1; j < 16; ++j) if (s_sc[j] > bv) { bv = s_sc[j]; bj = j; }
            s_pred = cand[i * 16 + bj];
            out_ids[1 + i] = s_pred;
        }
        __syncthreads();
    }
}

static bool df2_selector_on() {
    static const bool v = std::getenv("PIPE2_DF2_SEL") && atoi(std::getenv("PIPE2_DF2_SEL")) != 0; // 既定オフ: サーバーのコード 8 問で採用率が変わらず、draft が少し遅くなる
    return v && g_sel_hidden && g_sel_pred && g_sel_succ && g_sel_rank == 256;
}

// 各行 (draft 位置) の 1 位の確率 = 1 / sum(exp(l - max))
template<bool Joined>
__global__ void df2_conf_kernel(const float* __restrict__ logits, int nv, float* __restrict__ conf, int32_t* ids) {
    int row = blockIdx.x, tid = threadIdx.x;
    const float* lg = logits + (size_t)row * nv;
    float mx = -INFINITY;
    int best = 0;
    for (int i = tid; i < nv; i += 256) {
        float v = lg[i];
        if constexpr (Joined) { if (v > mx) best = i; }
        mx = fmaxf(mx,v);
    }
    __shared__ float red[256];
    red[tid] = mx; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]); __syncthreads(); }
    // Match the original 256-lane reduction's left-biased tie order.
    if constexpr (Joined) {
        __shared__ int winner[256];
        winner[tid] = mx == red[0] ? best : -1;
        __syncthreads();
        for (int st=128; st>0; st>>=1) {
            if(tid<st && winner[tid]<0) winner[tid]=winner[tid+st];
            __syncthreads();
        }
        if(tid==0) ids[row]=winner[0]<0 ? 0 : winner[0];
    }
    mx = red[0]; __syncthreads();
    float se = 0.f;
    for (int i = tid; i < nv; i += 256) se += __expf(lg[i] - mx);
    red[tid] = se; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) red[tid] += red[tid + st]; __syncthreads(); }
    if (tid == 0) conf[row] = 1.0f / red[0];
}
// For the contiguous draft head only. Match argmax_batched tie order.
__global__ void runner_up_kernel(const float* logits, int nv, int32_t* ids) {
    const int row=blockIdx.x, t=threadIdx.x;
    const float* x=logits+(size_t)row*nv;
    const int first=ids[row+1];
    float v=-CUDART_INF_F;
    int id=-1;
    for(int j=t;j<nv;j+=256) {
        const float u=x[j];
        if(j!=first && u>v) { v=u; id=j; }
    }
    __shared__ float val[256];
    __shared__ int ix[256];
    val[t]=v; ix[t]=id;
    __syncthreads();
    for(int step=128;step;step>>=1) {
        if(t<step && val[t+step]>val[t]) { val[t]=val[t+step]; ix[t]=ix[t+step]; }
        __syncthreads();
    }
    if(!t) ids[8+row]=ix[0];
}
void df2_runner_up(const float* logits,int nv,int rows,int32_t* ids,cudaStream_t stream) {
    runner_up_kernel<<<rows,256,0,stream>>>(logits,nv,ids);
}
const float* df2_conf_device() { return g_df2_conf; }

static void run_df2_draft_impl(
    const Df2Header& hdr, const std::vector<Df2Layer>& layers,
    const float* out_norm_w, int max_ctx,
    const __half* d_k_cache, const __half* d_v_cache,
    float* d_hidden, float* d_norm, float* d_conv, float* d_dyn,
    float* d_q, float* d_k, float* d_v, float* d_attn, float* d_out,
    float* d_ff_g, float* d_ff_u, float* d_ff_h, float* d_cur_h,
    const float* d_inp_emb, int B, int ctx_len_val, const int32_t* d_ctx_len,
    const void* target_output_w, int n_vocab,
    float* d_logits_buf, int32_t* d_out_ids,
    cudaStream_t stream, const int32_t* vocab_map) {
    cudaMemcpyAsync(d_hidden, d_inp_emb, (size_t)B * 2048 * sizeof(float), cudaMemcpyDeviceToDevice, stream);

    __half* cur_h16 = reinterpret_cast<__half*>(d_cur_h);
    __half* ff_h16  = reinterpret_cast<__half*>(d_ff_h);
    size_t layer_kv_stride = (size_t)max_ctx * 2 * 128;
    const float kq_scale = 1.0f / sqrtf(128.0f);

    for (uint32_t il = 0; il < hdr.n_layer; ++il) {
        const auto& L = layers[il];

        // Attention block (FP16 half2 Q4H_G64!)
        df2_rms_norm_kernel<<<B, 256, 0, stream>>>(d_hidden, L.attn_norm, d_norm, B, 2048, hdr.rms_eps);
        launch_fwht_128_h16(d_norm, cur_h16, B, 2048, stream);
        df2_gemm(L.attn_conv_proj, cur_h16, d_dyn, B, 512, 2048, 1.0f, stream);
        df2_conv_kernel<<<dim3(2048 / 256, B), 256, 0, stream>>>(d_norm, d_dyn, L.attn_conv_base, d_conv, B, 0);

        launch_fwht_128_h16(d_conv, cur_h16, B, 2048, stream);
        df2_gemm(L.wq, cur_h16, d_q, B, 2048, 2048, 1.0f, stream);
        df2_gemm(L.wk, cur_h16, d_k, B,  256, 2048, 1.0f, stream);
        df2_gemm(L.wv, cur_h16, d_v, B,  256, 2048, 1.0f, stream);
        df2_head_norm_rope_kernel<<<dim3(16, B), 128, 0, stream>>>(d_q, L.q_norm, B, 16, ctx_len_val, d_ctx_len, hdr.rope_base, hdr.rms_eps);
        df2_head_norm_rope_kernel<<<dim3( 2, B), 128, 0, stream>>>(d_k, L.k_norm, B,  2, ctx_len_val, d_ctx_len, hdr.rope_base, hdr.rms_eps);

        df2_attn_kernel<<<dim3(16, B), 32, 0, stream>>>(
            d_q, d_k, d_v,
            d_k_cache + il * layer_kv_stride, d_v_cache + il * layer_kv_stride,
            d_attn, B, ctx_len_val, d_ctx_len, kq_scale);
        launch_fwht_128_h16(d_attn, cur_h16, B, 2048, stream);
        df2_gemm(L.wo, cur_h16, d_out, B, 2048, 2048, 1.0f, stream);
        df2_conv_kernel<<<dim3(2048 / 256, B), 256, 0, stream>>>(d_out, d_dyn, L.attn_conv_base, d_conv, B, 1);
        df2_add_kernel<<<(B * 2048 + 255) / 256, 256, 0, stream>>>(d_hidden, d_conv, B * 2048);

        // FFN block (FP16 half2 Q4H_G64!)
        df2_rms_norm_kernel<<<B, 256, 0, stream>>>(d_hidden, L.ffn_norm, d_norm, B, 2048, hdr.rms_eps);
        launch_fwht_128_h16(d_norm, cur_h16, B, 2048, stream);
        df2_gemm(L.ffn_conv_proj, cur_h16, d_dyn, B, 512, 2048, 1.0f, stream);
        df2_conv_kernel<<<dim3(2048 / 256, B), 256, 0, stream>>>(d_norm, d_dyn, L.ffn_conv_base, d_conv, B, 0);

        launch_fwht_128_h16(d_conv, cur_h16, B, 2048, stream);
        df2_gemm(L.ffn_gate, cur_h16, d_ff_g, B, 6144, 2048, 1.0f, stream);
        df2_gemm(L.ffn_up,   cur_h16, d_ff_u, B, 6144, 2048, 1.0f, stream);
        launch_silu_mul_fwht_128_h16(d_ff_g, d_ff_u, ff_h16, B * 6144, stream);
        df2_gemm(L.ffn_down, ff_h16, d_out, B, 2048, 6144, 1.0f, stream);
        df2_conv_kernel<<<dim3(2048 / 256, B), 256, 0, stream>>>(d_out, d_dyn, L.ffn_conv_base, d_conv, B, 1);
        df2_add_kernel<<<(B * 2048 + 255) / 256, 256, 0, stream>>>(d_hidden, d_conv, B * 2048);
    }

    int n_pred = B - 1;
    if (n_pred > 0) {
        df2_rms_norm_kernel<<<n_pred, 256, 0, stream>>>(d_hidden + 2048, out_norm_w, d_norm, n_pred, 2048, hdr.rms_eps);
        launch_fwht_128_h16(d_norm, cur_h16, n_pred, 2048, stream);
        if (vocab_map) launch_gemm_q4h64_batched_h16(target_output_w, cur_h16, d_logits_buf, n_pred, n_vocab, 2048, 1.0f, stream);
        else           launch_gemm_q4h64_tile16_h16(target_output_w, cur_h16, d_logits_buf, n_pred, n_vocab, 2048, 1.0f, stream);
        static const bool combine = std::getenv("PIPE2_DF2_COMBINE") != nullptr;
        const bool joined = combine && g_df2_conf && !vocab_map && !df2_selector_on();
        if (joined) df2_conf_kernel<true><<<n_pred,256,0,stream>>>(d_logits_buf,n_vocab,g_df2_conf+1,d_out_ids+1);
        else if (g_df2_conf) df2_conf_kernel<false><<<n_pred,256,0,stream>>>(d_logits_buf,n_vocab,g_df2_conf+1,nullptr);
        if (df2_selector_on()) {
            df2_topk16_kernel<<<n_pred, 256, 0, stream>>>(d_logits_buf, vocab_map, n_vocab, g_sel_cand, g_sel_unary);
            df2_gemm(g_sel_hidden, cur_h16, g_sel_hp, n_pred, 256, 2048, 1.0f, stream);
            df2_selector_pick_kernel<<<1, 256, 0, stream>>>(reinterpret_cast<const BlockQ4H64*>(g_sel_pred), reinterpret_cast<const BlockQ4H64*>(g_sel_succ),
                                                           g_sel_hp, g_sel_cand, g_sel_unary, d_out_ids, n_pred);
        } else if (vocab_map) {
            launch_argmax_batched_mapped(d_logits_buf, vocab_map, d_out_ids + 1, n_pred, n_vocab, stream);
        } else if (!joined) {
            launch_argmax_batched(d_logits_buf, d_out_ids + 1, n_pred, n_vocab, stream);
        }
    }
}

void DFlash2Drafter::draft_block(
    const float* d_inp_emb, int B, int ctx_len,
    const void* target_output_w, int n_vocab,
    float* d_logits_buf, int32_t* d_out_ids,
    cudaStream_t stream, const int32_t* vocab_map) {
    run_df2_draft_impl(hdr_, layers_, out_norm_w_, max_ctx_, d_k_cache_, d_v_cache_,
                       d_hidden_, d_norm_, d_conv_, d_dyn_, d_q_, d_k_, d_v_, d_attn_, d_out_,
                       d_ff_g_, d_ff_u_, d_ff_h_, d_cur_h_,
                       d_inp_emb, B, ctx_len, nullptr, target_output_w, n_vocab, d_logits_buf, d_out_ids, stream, vocab_map);
}

void DFlash2Drafter::draft_block_dpos(
    const float* d_inp_emb, int B, const int32_t* d_ctx_len,
    const void* target_output_w, int n_vocab,
    float* d_logits_buf, int32_t* d_out_ids,
    cudaStream_t stream, const int32_t* vocab_map) {
    run_df2_draft_impl(hdr_, layers_, out_norm_w_, max_ctx_, d_k_cache_, d_v_cache_,
                       d_hidden_, d_norm_, d_conv_, d_dyn_, d_q_, d_k_, d_v_, d_attn_, d_out_,
                       d_ff_g_, d_ff_u_, d_ff_h_, d_cur_h_,
                       d_inp_emb, B, 0, d_ctx_len, target_output_w, n_vocab, d_logits_buf, d_out_ids, stream, vocab_map);
}

} // namespace pipe2
