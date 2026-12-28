#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include "pipe2_format.h"

#ifdef _WIN32
  #ifdef PIPE2_BUILD_DLL
    #define PIPE2_API __declspec(dllexport)
  #else
    #define PIPE2_API __declspec(dllimport)
  #endif
#else
  #define PIPE2_API
#endif

namespace pipe2 {

struct LayerWeights {
    // HC Attn
    const float* hc_attn_norm        = nullptr;
    const void*  hc_attn_down_inject = nullptr; // Q4H_G64 [260, 8192]
    const void*  hc_attn_up          = nullptr; // Q4H_G64 [8192, 256]
    // HC FFN
    const float* hc_ffn_norm         = nullptr;
    const void*  hc_ffn_down_inject  = nullptr; // Q4H_G64 [260, 8192]
    const void*  hc_ffn_up           = nullptr; // Q4H_G64 [8192, 256]
    // GDN (is_recr == true)
    bool is_recr                     = true;
    const void*  attn_qkv_gate       = nullptr; // Q4H_G64 [12288, 2048]
    const void*  ssm_beta_alpha      = nullptr; // BF16    [64, 2048]
    const float* ssm_conv1d          = nullptr; // F32     [8192, 4]
    const float* ssm_dt              = nullptr; // F32     [32]
    const float* ssm_a               = nullptr; // F32     [32]
    const float* ssm_norm            = nullptr; // F32     [128]
    const void*  ssm_out             = nullptr; // Q4H_G64 [2048, 4096]
    // Full Attn (is_recr == false)
    const void*  attn_q              = nullptr; // Q4H_G64 [8192, 2048]
    const void*  attn_k              = nullptr; // Q4H_G64 [512, 2048]
    const void*  attn_v              = nullptr; // Q4H_G64 [512, 2048]
    const void*  attn_output         = nullptr; // Q4H_G64 [2048, 4096]
    const float* attn_q_norm         = nullptr; // F32     [256]
    const void*  ix_q = nullptr, *ix_k = nullptr;          // QSA インデクサー射影 BF16 [512,2048] / [128,2048]
    const float* ix_qn = nullptr, *ix_kn = nullptr;        // 同 RMSNorm の重み F32 [128] (1+w 済み)
    const float* attn_k_norm         = nullptr; // F32     [256]
    // PLE (layer 1 only)
    bool has_ple                     = false;
    const void*  ple_key             = nullptr; // Q4H_G64 [8192, 2048]
    const void*  ple_value           = nullptr; // Q4H_G64 [2048, 2048]
    const float* ple_norm_key        = nullptr; // F32     [4, 2048]
    const float* ple_norm_query      = nullptr; // F32     [4, 2048]
    const float* ple_norm_conv       = nullptr; // F32     [4, 2048]
    const void*  ple_conv1d          = nullptr; // BF16    [8192, 4]
    // MoE + Shared Expert
    bool moe_gu_is_q2h               = false;   // gate/up: true = Q2H_G128, false = Q3H_G128
    bool moe_dn_is_q2h               = false;   // down:    true = Q2H_G128
    bool moe_dn_is_q4h               = false;   // down:    true = Q4H_G64 (4-bit high precision)
    const float* ffn_gate_inp        = nullptr; // F32     [256, 2048]
    const void*  ffn_gate_exps       = nullptr; // Q3H_G128 [256, 512, 2048]
    const void*  ffn_up_exps         = nullptr; // Q3H_G128 [256, 512, 2048]
    const void*  ffn_down_exps       = nullptr; // Q3H_G128 [256, 2048, 512]
    const float* ffn_gate_inp_shexp  = nullptr; // F32     [1, 2048]
    const void*  ffn_gate_shexp      = nullptr; // Q4H_G64 [512, 2048]
    const void*  ffn_up_shexp        = nullptr; // Q4H_G64 [512, 2048]
    const void*  ffn_down_shexp      = nullptr; // Q4H_G64 [2048, 512]
};

class PIPE2_API Pipe2Engine {
public:
    Pipe2Engine();
    ~Pipe2Engine();

    bool load(const std::string& pipe2_path, const std::string& ple4_path, int max_ctx = 4096);
    bool load_dflash2(const std::string& df2_path);
    void reset_state();

    // 1 トークン前進し、argmax の次トークン ID を返す（logits は GPU 上に保持）
    int32_t step(int32_t token_id, int pos);

    // Batched Prefill (M=16 チャンク一括処理): 最後のトークンの argmax を返す
    int32_t prefill(const int32_t* token_ids, int n_tokens, int start_pos = 0);

    // DFlash2 投機的デコード (100% ロスレス): 最大 max_tokens 個生成し、生成トークン数を返す
    // stats_drafted / stats_accepted は任意（統計用）
    int generate_dflash2(
        int32_t first_token, int start_pos, int max_tokens,
        const int32_t* eos_ids, int n_eos,
        int32_t* out_tokens, int draft_len = 4,
        int* stats_drafted = nullptr, int* stats_accepted = nullptr);

    // DFlash2 ドラフト専用軽量出力ヘッド (FlashHead) を GPU 内で自動構築 (100% ロスレス)
    bool set_draft_vocab(const int32_t* ids, int n_ids);

    // サンプリング設定 (temp <= 0 は厳密 greedy argmax)
    void set_sampling(float temp, float top_p = 0.95f, int top_k = 20, float repeat_penalty = 1.0f, uint64_t seed = 0);

    // デバッグ・検証用: 直前の logits の先頭 n 要素をコピー
    void copy_logits(float* dst, int n);
    // MoE 単体比較 (2026-12-13): 同じ入力 x_h16[M][2048] (FP16 のビット)、Top8 ID・重みで、層 layer の MoE を経路 mode で計算する。
    // mode 0: M=1 融合 (1 行ずつ) / 1: M=1 未融合 (1 行ずつ) / 2: M 行まとめ・重複統合あり (verify の既定) / 3: M 行まとめ・重複統合なし
    // inter[M*8][512] (SiLU(gate)*up、FP32) と inter_h[M*8][512] (WHT 後 FP16) は [行*8+slot] の並び (grouped も同じ並びで書く)。out[M][2048]
    // mode 4〜8 (2026-12-13、M>=2): 重複統合ありの経路で gate/up と down を別々に選ぶ。4 G0 通常+通常 / 5 G1 grouped+grouped / 6 G2 grouped gu+通常 down
    //   / 7 G3 通常 gu+grouped down / 8 G1F grouped (gate/up を FP32 累積にした試作)+grouped down。gu (null 可) に gate/up (SiLU 前) [M*8][512][2]
    int moe_path_test(int layer, int M, const uint16_t* x_h16, const int32_t* ids, const float* w, int mode, float* inter, uint16_t* inter_h, float* out, float* gu = nullptr);
    // 層 layer の MoE 重みの情報: [0] gate/up が Q2H か [1] down が Q2H か [2] down が Q4H か / ptr[3] gate, up, down の GPU 上の場所 (デバッグ用)
    int moe_layer_info(int layer, int* flags);

    // コンポーネント別所要時間 (ms) を計測して標準出力に表示
    void profile_step(int32_t token_id, int pos);
    void profile_verify(int M, int pos);

    // 8並列独立スロットモード (CUDA Graph 1発で S=8 本同時デコード!)
    bool init_parallel(int n_slots = 8, int slot_ctx = 4096);
    void reset_parallel();
    void reset_parallel_slot(int slot);
    int qsa_decode_state(int what, int layer, void* out, int n);
    // 共通 QSA verify (M=2〜8、PIPE2_QSA_VERIFY=1、既定オフ。DFlash2・MTP とは独立した教師強制)。設計: tools/e2e/spec_qsa_mtp_design_20261215.md §9
    bool qsa_verify_enable();
    int qsa_verify_forced(const int32_t* toks, int M, int pos, int32_t* argmax_out);
    int qsa_verify_commit(int n);
    int qsa_verify_info(int what, int arg, double* out);
    int qsa_verify_logits(int row, float* out);
    int probe_set(int on);                                   // 診断: 層ごとの中間値の採取 (既定オフ)
    int probe_read(int row, float* out);
    long long probe_state(int what, void* out, long long cap);
    int diag_kv(int value, int layer, int count, const void* data, long long bytes);
    int qsa_verify_read(int what, int layer, void* out, int n);
    void step_parallel(const int32_t* token_ids, const int32_t* pos_ids, int32_t* out_ids);
    // MTP ドラフト器 (2026-12-16、既定オフ: 環境変数 PIPE2_MTP=1 と mtp_load の両方が要る)。設計: tools/e2e/spec_qsa_mtp_design_20261215.md §14
    bool mtp_load(const std::string& path, int use_draft_vocab);
    void mtp_unload();
    int  mtp_step(int32_t token, int pos, int h_src, int h_row, int kv_only, int32_t* out_tok);
    int  mtp_draft(int32_t token, int pos, int h_src, int h_row, int k, int32_t* out_toks);
    int  mtp_commit_and_draft(const int32_t* toks, int pos0, int n, int32_t bonus, int k, int32_t* out_toks);
    void mtp_prefill_chunk(const int32_t* toks, int M, int p0, const float* emb_host);
    int  mtp_read_kv(int which, int p0, int n, void* out, int cap);
    int  mtp_save_h(int h_src, int h_row);
    int  mtp_config(int what, int value);
    int  mtp_info(int what, double* out);

    const Pipe2Header& header() const { return hdr_; }

private:
    bool fit_kv(long long end, bool fresh);
    struct Impl;
    Impl* impl_ = nullptr;
    Pipe2Header hdr_{};
    std::vector<LayerWeights> layers_;
};

} // namespace pipe2
