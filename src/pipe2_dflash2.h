#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <string>
#include <vector>

namespace pipe2 {

void df2_runner_up(const float* logits, int nv, int rows, int32_t* ids, cudaStream_t stream);
const float* df2_conf_device(); // draft 位置ごとの 1 位の確率 [8] (位置 1..)

struct Df2Header {
    uint32_t magic;
    uint32_t n_layer;     // 5
    uint32_t n_embd;      // 2048
    uint32_t n_ff;        // 6144
    uint32_t n_head;      // 16
    uint32_t n_head_kv;   // 2
    uint32_t head_dim;    // 128
    uint32_t rope_dim;    // 128
    uint32_t block_size;  // 8
    uint32_t conv_k;      // 2
    uint32_t conv_g;      // 16
    uint32_t sel_rank;    // 256
    uint32_t sel_topk;    // 16
    uint32_t n_taps;      // 5
    uint32_t n_tensors;   // 81
    uint32_t mask_tok_id; // 248077
    float    rope_base;   // 1e7
    float    rms_eps;     // 1e-6
    uint32_t target_layers[8];
};

struct Df2Entry {
    char     name[64];
    uint32_t dtype; // 0=F32, 1=BF16, 2=Q4H_G64
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
};

struct Df2Layer {
    const float* attn_norm;
    const void*  attn_conv_proj; // [512, 2048] Q4H_G64
    const float* attn_conv_base; // [2, 2, 2048]
    const void*  wq;             // [2048, 2048] Q4H_G64
    const void*  wk;             // [256, 2048] Q4H_G64
    const void*  wv;             // [256, 2048] Q4H_G64
    const void*  wo;             // [2048, 2048] Q4H_G64
    const float* q_norm;         // [128]
    const float* k_norm;         // [128]
    const float* ffn_norm;
    const void*  ffn_conv_proj;  // [512, 2048] Q4H_G64
    const float* ffn_conv_base;  // [2, 2, 2048]
    const void*  ffn_gate;       // [6144, 2048] Q4H_G64
    const void*  ffn_up;         // [6144, 2048] Q4H_G64
    const void*  ffn_down;       // [2048, 6144] Q4H_G64
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    bool load(const std::string& path, int max_ctx = 4096);
    void reset();

    // ターゲット特徴量 d_tap_feats [n_inj, 10240] を KV キャッシュの start_pos.. に注入
    void inject_context(const float* d_tap_feats, int n_inj, int start_pos, cudaStream_t stream);
    // CUDA Graph キャプチャ対応版 (n_inj <= 64, start_pos をデバイス上 d_start_pos から取得)
    void inject_context_dpos(const float* d_tap_feats, int n_inj, const int32_t* d_start_pos, cudaStream_t stream);

    // ブロック長 B (2..8) の入力埋め込み d_inp_emb [B, 2048] から
    // ターゲットの output_w (Q4H_G64) または軽量 FlashHead を使用して B 個の argmax を d_out_ids [B] に出力
    void draft_block(
        const float* d_inp_emb, int B, int ctx_len,
        const void* target_output_w, int n_vocab,
        float* d_logits_buf, int32_t* d_out_ids,
        cudaStream_t stream, const int32_t* vocab_map = nullptr);

    // CUDA Graph キャプチャ対応版 (ctx_len をデバイス上 d_pos から取得)
    void draft_block_dpos(
        const float* d_inp_emb, int B, const int32_t* d_ctx_len,
        const void* target_output_w, int n_vocab,
        float* d_logits_buf, int32_t* d_out_ids,
        cudaStream_t stream, const int32_t* vocab_map = nullptr);

    const Df2Header& header() const { return hdr_; }
    bool is_loaded() const { return d_weights_ != nullptr; }

private:
    Df2Header hdr_{};
    uint8_t* d_weights_ = nullptr;
    const void*  fc_w_ = nullptr; // [2048, 10240] Q4H_G64
    const float* enc_norm_w_ = nullptr;
    const float* out_norm_w_ = nullptr;
    std::vector<Df2Layer> layers_;

    static constexpr int KV_CAP = 2048; // DFlash2 スライディング窓 2048 固定リングバッファ (10 MiB!)
    int max_ctx_ = KV_CAP;
    __half* d_k_cache_ = nullptr; // [5, 2048, 2, 128]
    __half* d_v_cache_ = nullptr; // [5, 2048, 2, 128]

    // ワークスペース (MAX_B = 16)
    float* d_inp_g_   = nullptr; // [16, 2048]
    float* d_hidden_  = nullptr; // [16, 2048]
    float* d_norm_    = nullptr; // [16, 2048]
    float* d_conv_    = nullptr; // [16, 2048]
    float* d_dyn_     = nullptr; // [16, 512]
    float* d_q_       = nullptr; // [16, 2048]
    float* d_k_       = nullptr; // [16, 256]
    float* d_v_       = nullptr; // [16, 256]
    float* d_attn_    = nullptr; // [16, 2048]
    float* d_out_     = nullptr; // [16, 2048]
    float* d_ff_g_    = nullptr; // [16, 6144]
    float* d_ff_u_    = nullptr; // [16, 6144]
    float* d_ff_h_    = nullptr; // [16, 6144]
    float* d_cur_h_   = nullptr; // [16, 2048]
    float* d_tap_h_   = nullptr; // [16, 10240]
};

} // namespace pipe2
