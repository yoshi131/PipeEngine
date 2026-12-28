#include "pipe2_engine.h"
#include "pipe2_kernels.cuh"
#include "pipe2_dflash2.h"
#include "df_window.h"
#include "moe_lru_store.h"
#include "df_fallback.h"
#include "df_cost.h"
#include "attn_bal.h"
#include "qsa_engine.h"
#include "qsa_verify.h"
#include "qsa_decode.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <thread>
#include <memory>
#include <unordered_map>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        return false; \
    } \
} while (0)

#define CUDA_CHECK_VOID(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

namespace pipe2 {
size_t gdn_wy_scratch_bytes(int M); void gdn_wy_set_scratch_capacity(size_t bytes);   // kernels_batched.cu

// ---- 層別の比較用プローブ (2026-12-13 Codex)。PIPE2_PROBE=<予測される位置 P> のときだけ有効 (既定オフ、Graph にコピーのノードが入る) ----
// 1 層・1 行あたり PROBE_STRIDE 個の float: [0,8192) 層入力 res_hc / [8192,10240) ブロック入力 cur / [10240,12288) Attention・GDN 出力
// / [12288,12544) router logits / [12544,12552) Top8 ID (int32) / [12552,14600) MoE (routed) 出力。最後の層の次 (n_layer) は Head 入力 cur
// 2026-12-13 追加: [14600,15624) MoE 入力 cur_h (FP16 2048 個をそのままのビットで) / [15624,15632) Top8 の重み (MoE 単体比較の入力)
// 2026-12-16 追加 (pipe2_probe_begin で実行時に有効化した時だけ。step と QSA verify の両方、Graph を使わず eager で実行する):
// [15632,15892) attn 側 HC の lo / [15892,16152) ffn 側 HC の lo / [16152,18200) shared expert 出力 / [18200] shared gate (scalar) / [18201,26393) PLE の後の res_hc
// / [26393,38681) GDN qkvz または Attention q (正規化の前) / [38681,39193) GDN beta_alpha または k / [39193,39705) v / [39705,43801) mixer の出力射影の前
// Head の行 (n_layer): [0,2048) cur、[2048,10240) res_hc、[10240,18432) 最終正規化の後の xn
static constexpr int PROBE_STRIDE = 44032;
static bool g_probe_on = false;
static int probe_pos() { static const int v = std::getenv("PIPE2_PROBE") ? atoi(std::getenv("PIPE2_PROBE")) : -1; return v; }
static float* g_probe = nullptr; static int g_probe_seq = 0;
static void probe_copy(int layer, int off, const void* src, int n, int M, cudaStream_t st) {
    if (probe_pos() < 0 && !g_probe_on) return;
    if (!g_probe) return;   // 確保は load() (Graph の取り込み中は cudaMalloc できない)
    // 行 m は [layer][m] に置く (M=1 も同じ形)。verify の行は src の連続した行
    cudaMemcpy2DAsync(g_probe + ((size_t)layer * 8) * PROBE_STRIDE + off, PROBE_STRIDE * sizeof(float), src, (size_t)n * 4, (size_t)n * 4, M, cudaMemcpyDeviceToDevice, st);
}
// Development diagnostic only. The first verify row consumes the saved M=1
// mixer data before probe_copy overwrites it. Never use this for generation.
static int mix_diag() {
    static const char* env = std::getenv("PIPE2_MIX_DIAG");
    static const int mode = env && probe_pos() >= 0 ? std::atoi(env) : 0;
    return mode;
}
static void mix_row(int il, int off, void* dst, int words, int M, int level, cudaStream_t st) {
    if (!mix_diag() || !g_probe) return;
    if (mix_diag() >= level)
        cudaMemcpyAsync(dst, g_probe + (size_t)il * 8 * PROBE_STRIDE + off,
                        words * sizeof(float), cudaMemcpyDeviceToDevice, st);
    probe_copy(il, off, dst, words, M, st);
}
static void probe_x(int layer, int off, const void* src, int n, int M, cudaStream_t st) { if (g_probe_on) probe_copy(layer, off, src, n, M, st); }
static void probe_dump(int kind, int n_layer, int M, int pos, const int32_t* toks) {
    if (!g_probe) return;
    const char* dir = std::getenv("PIPE2_PROBE_OUT"); std::string fn = std::string(dir ? dir : ".") + "/probe_" + (kind == 1 ? "m1" : "v") + "_" + std::to_string(g_probe_seq++) + ".bin";
    std::vector<float> h((size_t)(n_layer + 1) * 8 * PROBE_STRIDE);
    cudaMemcpy(h.data(), g_probe, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    FILE* f = fopen(fn.c_str(), "wb"); if (!f) return;
    int32_t hd[14] = {0x50524f42, kind, n_layer, M, pos, PROBE_STRIDE, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < M && i < 8; ++i) hd[6 + i] = toks ? toks[i] : 0;
    fwrite(hd, 4, 14, f); fwrite(h.data(), 4, h.size(), f); fclose(f);
}


void tile16_single_reference(const void*,const __half*,float*,int,int,float,cudaStream_t);

struct Pipe2Engine::Impl {
    std::unique_ptr<LruStore> lru;
    int step_pick=0;
    bool single_blas=false, shared_rows=false, shared_output=false;
    int verify_copy_blocks=0, verify_down_blocks=0, verify_wide_blocks=0;
    void cache_ids(int l,int* ids,int rows,cudaStream_t st) {
        if(lru && lru->resident(l)) return;
        if(lru && rows>lru->capacity[l]/8) CUDA_CHECK_VOID(lru->preserve(l,true,st));
        if(lru && lru->fast) {
            fast_lru(lru->states+l,lru->weights[l],ids,rows*8,false,st,nullptr,nullptr,nullptr);
        } else if(lru) launch_lru(lru->states+l,lru->weights[l],ids,rows*8,st);
    }
    cudaStream_t stream = nullptr;

    // 重みメモリ
    uint8_t* d_weights    = nullptr;
    size_t   gpu_w_bytes  = 0;
    uint16_t* h_tok_embd  = nullptr; // Pinned BF16 [248320, 2048]
    uint8_t*  h_ple4      = nullptr; // Pinned Q4_0 PLE table
    size_t    ple4_bytes  = 0;

    // 出力ヘッド重み
    const float* hc_head_norm = nullptr;
    const void*  hc_head_down = nullptr;
    const void*  hc_head_up   = nullptr;
    const void*  output_w     = nullptr;

    // 推論状態（KV + GDN + PLE Conv）
    int kv_rows = 4096;
    int max_ctx = 4096;
    int n_gdn   = 0;
    int n_attn  = 0;
    std::vector<int> layer_to_gdn;
    std::vector<int> layer_to_attn;

    float*  d_conv_states = nullptr; // [n_gdn, 8192, 3]
    float*  d_ssm_states  = nullptr; // [n_gdn, 32, 128, 128]
    float*  d_ple_conv_st = nullptr; // [8192, 9]
    BlockQ4H64* d_k_cache = nullptr; // [n_attn, max_ctx, 2, 4] (RotG4 4-bit 回転 KV, 136B/head!)
    BlockQ4H64* d_v_cache = nullptr; // [n_attn, max_ctx, 2, 4] (RotG4 4-bit 回転 KV, 136B/head!)

    // アクティベーション用ワークスペース（すべて GPU 上、使い回し）
    bool mapped_step = false;
    bool q4_cost_profile = false;
    bool wide_cost = false;
    float *step_emb = nullptr, *step_ple = nullptr;
    int32_t *step_pos = nullptr, *step_recent = nullptr;
    SampleParams *step_cfg = nullptr;
    float* h_emb_pinned   = nullptr; // Pinned F32 [2048] (tok_embd 1行)
    float* h_ple_pinned   = nullptr; // Pinned F32 [2048] (PLE 16*128)
    float* d_res_hc       = nullptr; // [4, 2048]
    float* d_xn           = nullptr; // [4, 2048]
    float* d_xn_h         = nullptr; // [4, 2048] (H256 rotated)
    float* d_lo_inj       = nullptr; // [260] (256 lo + 4 inject)
    float* d_lo_h         = nullptr; // [256]
    float* d_gate_hc      = nullptr; // [4, 2048]
    float* d_cur          = nullptr; // [2048]
    float* d_cur_h        = nullptr; // [2048] (H256 rotated)
    float* d_qkvz         = nullptr; // [12288] (GDN qkv 8192 + z 4096)
    float* d_qkv_conv     = nullptr; // [8192] (GDN conv scratch)
    float* d_ba           = nullptr; // [64]
    float* d_attn_mid     = nullptr; // [4096]
    float* d_attn_mid_h   = nullptr; // [4096]
    float* d_q_full       = nullptr; // [8192]
    float* d_k_cur        = nullptr; // [512]
    float* d_v_cur        = nullptr; // [512]
    float* d_attn_gate    = nullptr; // [4096]
    float* d_block_out    = nullptr; // [2048]
    float* d_ple_emb      = nullptr; // [2048]
    float* d_ple_emb_h    = nullptr; // [2048]
    float* d_ple_key      = nullptr; // [8192]
    float* d_ple_val      = nullptr; // [2048]
    float* d_router_log   = nullptr; // [256]
    int32_t* d_top_ids    = nullptr; // [8]
    float* d_top_w        = nullptr; // [8]
    float* d_moe_inter    = nullptr; // [8, 512]
    float* d_moe_inter_h  = nullptr; // [8, 512]
    float* d_sh_gate      = nullptr; // [512]
    float* d_sh_up        = nullptr; // [512]
    float* d_sh_inter_h   = nullptr; // [512]
    float* d_sh_out       = nullptr; // [2048]
    float* d_sh_scalar    = nullptr; // [1]
    float* d_logits       = nullptr; // [248320]
    int32_t* d_argmax     = nullptr; // [1]
    int32_t* h_argmax     = nullptr; // Pinned [1]
    int32_t* d_pos        = nullptr; // [1]
    int32_t* h_pos        = nullptr; // Pinned [1]

    // 単一 CUDA Graph キャプチャ
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool            graph_ready = false;
    // Separate graph so ordinary step() never reads or updates draft caches.
    bool bridge_step = false;
    cudaGraph_t bridge_graph = nullptr;
    cudaGraphExec_t bridge_exec = nullptr;
    // 生成の QSA (PIPE2_QSA_DECODE=1、既定オフ)。graph は短い長さ (全部を選ぶ) 用の密の経路 + 履歴の更新、graph_qsa は選んだ KV だけを読む経路
    QsaDecodeState*  qdec = nullptr;
    cudaGraph_t      graph_qsa = nullptr;
    cudaGraphExec_t  graph_qsa_exec = nullptr;
    // 診断の採取 (PIPE2_QSA_CAPTURE=フォルダ。pipe2_qsa_decode_state の what 7〜11)。有効な間の step は CUDA Graph を使わず層ごとに保存する
    bool        cap_on = false, cap_error = false, qsa_force_dense = false;
    int         cap_tag = 0;
    std::string cap_dir;
    std::vector<std::pair<int, int>> cap_wide, cap_narrow;
    std::string cap_path(int ai, const char* name) const { return cap_dir + "/t" + std::to_string(cap_tag) + "_L" + std::to_string(ai) + "_" + name + ".bin"; }
    bool cap_dev(const void* src, size_t bytes, FILE* f) {
        std::vector<char> h(bytes);
        return f && cudaMemcpy(h.data(), src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && fwrite(h.data(), 1, bytes, f) == bytes;
    }
    // 位置 p0 から M 行のうち、範囲に入る行を [位置, 行数, 中身] で追記する
    void cap_rows(int ai, const char* name, const void* src, size_t row_bytes, int p0, int M, const std::vector<std::pair<int, int>>& ranges, cudaStream_t st) {
        if (!cap_on) return;
        for (const auto& r : ranges) {
            const int a = std::max(p0, r.first), b = std::min(p0 + M, r.second);
            if (a >= b) continue;
            FILE* f = nullptr;
            const int hdr[2] = {a, b - a};
            const bool ok = cudaStreamSynchronize(st) == cudaSuccess && (f = fopen(cap_path(ai, name).c_str(), "ab")) && fwrite(hdr, 4, 2, f) == 2
                && cap_dev((const char*)src + (size_t)(a - p0) * row_bytes, (size_t)(b - a) * row_bytes, f);
            if (f) fclose(f);
            if (!ok) cap_error = true;
        }
    }
    int             qsa_len = 0;              // K の履歴が覆っている長さ (全 Attention 層で同じ)。-1 = 欠落・不明
    int             qsa_n_sparse = 0, qsa_n_dense = 0;   // 生成の回数 (照合用)
    // 位置 p0 から書き始めてよいか。0 は最初から書き直すので常によい
    bool qsa_can_start(int p0, int n) const {
        if (qsa_history_ok(qsa_len, p0, n, max_ctx)) return true;
        fprintf(stderr, "[Pipe2] 生成の QSA: 履歴が位置 %d まで揃っていない (あるのは %d、要求 %d、上限 %d) → 生成しない\n", p0, qsa_len, n, max_ctx);
        return false;
    }

    // Batched Prefill / Verify 用ワークスペース (MAX_M = 1024, d_b_union 共用で ~168 MB!)
    static constexpr int MAX_M = 2048;
    MoePartOwner moe_part;   // MoE 部分和 (既定は union の中、PIPE2_MOE_DNPART_UNION=0 で自分で確保)
    float* d_b_union = nullptr; // 排他フェーズ共用 GPU スクラッチ (BM * 27000 floats = 26.4 MB)
    cudaStream_t aux_stream   = nullptr; // Shared Expert 並列実行用補助ストリーム
    cudaEvent_t  ev_ffn_start = nullptr;
    cudaEvent_t  ev_shexp_done = nullptr;
    cublasHandle_t cublas_h     = nullptr;
    cublasHandle_t cublas_aux   = nullptr; // aux_stream 専用 cuBLAS ハンドル
    __half* d_w_fp16_scratch     = nullptr; // Tensor Core Prefill 共用スクラッチ: max(FP16 展開 12288×2048、GDN WY の MAX_M 分)。容量は w_fp16_scratch_bytes
    size_t  w_fp16_scratch_bytes = 0;       // 実際に確保したバイト数 (ガード領域は含まない)
    uint8_t* d_wy_guard = nullptr;           // PIPE2_WY_GUARD=1 のときだけ: 作業領域の直後 4 MiB のガード (確認用)
    __half* d_w_fp16_scratch_aux = nullptr; // [512 * 2048] aux_stream 専用スクラッチ (2 MB: ShExp / Attn K,V)
    float* h_b_emb        = nullptr; // Pinned [16, 2048]
    float* h_b_ple        = nullptr; // Pinned [16, 2048]
    float*  d_b_res_hc     = nullptr; // [16, 4, 2048]
    float*  d_b_xn         = nullptr; // [16, 4, 2048]
    __half* d_b_xn_h       = nullptr; // [16, 4, 2048] FP16 WHT-128
    float*  d_b_lo_inj     = nullptr; // [16, 260]
    __half* d_b_lo_h       = nullptr; // [16, 256] FP16 WHT-128
    float*  d_b_gate_hc    = nullptr; // [16, 4, 2048]
    float*  d_b_cur        = nullptr; // [16, 2048]
    __half* d_b_cur_h      = nullptr; // [16, 2048] FP16 WHT-128
    float*  d_b_qkvz       = nullptr; // [16, 12288]
    float*  d_b_qkv_conv   = nullptr; // [16, 8192]
    float*  d_b_ba         = nullptr; // [16, 64]
    float*  d_b_attn_mid   = nullptr; // [16, 4096]
    __half* d_b_attn_mid_h = nullptr; // [16, 4096] FP16 WHT-128
    float*  d_b_q_full     = nullptr; // [16, 8192]
    float*  d_b_k_cur      = nullptr; // [16, 512]
    float*  d_b_v_cur      = nullptr; // [16, 512]
    float*  d_b_attn_gate  = nullptr; // [16, 4096]
    float*  d_b_block_out  = nullptr; // [16, 2048]
    float*  d_b_ple_emb    = nullptr; // [16, 2048]
    __half* d_b_ple_emb_h  = nullptr; // [16, 2048] FP16 WHT-128
    float*  d_b_ple_key    = nullptr; // [16, 8192]
    float*  d_b_ple_val    = nullptr; // [16, 2048]
    float*  d_b_router_log = nullptr; // [16, 256]
    int32_t* d_b_top_ids   = nullptr; // [16, 8]
    float*  d_b_top_w      = nullptr; // [16, 8]
    float*  d_b_sh_gate    = nullptr; // [16, 512]
    float*  d_b_sh_up      = nullptr; // [16, 512]
    __half* d_b_sh_inter_h = nullptr; // [16, 512] FP16 WHT-128
    float*  d_b_sh_out     = nullptr; // [16, 2048]
    float*  d_b_sh_scalar  = nullptr; // [16]
    float*  d_b_moe_inter  = nullptr; // [16, 8, 512]
    __half* d_b_moe_inter_h= nullptr; // [16, 8, 512] FP16 WHT-128
    int32_t* d_b_moe_dedup = nullptr; // [4352] 重複エキスパート統合スクラッチ (17 KB)

    // DFlash2 統合用
    DFlash2Drafter df2;
    float*   d_b_tap_feats  = nullptr; // [16, 5 * 2048]
    float*   d_b_logits     = nullptr; // [8, 248320] (DFlash2 draft / verify 共有)
    int32_t* d_b_argmax     = nullptr; // [8]
    int32_t* h_b_argmax     = nullptr; // Pinned [8]
    float*   d_df2_inp_emb  = nullptr; // [8, 2048]
    float*   h_df2_inp_emb  = nullptr; // Pinned [8, 2048]
    // GDN / PLE 厳密ロールバック用スナップショット & 保存入力
    float*   d_conv_bak     = nullptr; // [30, 8192, 3]
    bool df2_borrowed = false; // Only d_b_res_hc and d_b_tap_feats own the storage below.
    float*   d_ssm_bak      = nullptr; // [30, 32, 128, 128]
    float*   d_ple_conv_bak = nullptr; // [8192, 9]
    float*   d_gdn_qkvz_sav = nullptr; // [30, 8, 12288]
    float*   d_gdn_ba_sav   = nullptr; // [30, 8, 64]
    float*   d_ple_key_sav  = nullptr; // [8, 8192]
    float*   d_ple_val_sav  = nullptr; // [8, 2048]
    float*   d_ple_res_sav  = nullptr; // [8, 8192] (Layer 1 入力)
    // DFlash2 Draft & Target Verify & Rollback+Inject CUDA Graphs (インデックス = M or B: 1..8)
    cudaGraph_t     df2_graph[9]{};
    cudaGraphExec_t df2_graph_exec[9]{};
    cudaGraph_t     verify_graph[6][9]{};
    // Events outlive all captured graphs. Only created in profiling processes.
    std::vector<cudaEvent_t> verify_marks;
    cudaGraphExec_t verify_graph_exec[6][9]{};
    cudaGraph_t     rb_inj_graph[9]{};
    cudaGraphExec_t rb_inj_graph_exec[9]{};
    cudaGraph_t     inj_only_graph[9]{};
    cudaGraphExec_t inj_only_graph_exec[9]{};
    // 共通 QSA verify (PIPE2_QSA_VERIFY=1、既定オフ、2026-12-15 段 1)。DFlash2・MTP とは独立した教師強制の構成。graph の添字: [窓の全行が密 ? 0 : 1][M]、確定は [M][n]
    bool            qv_on = false;
    cudaGraph_t     qv_graph[2][9]{};
    cudaGraphExec_t qv_graph_exec[2][9]{};
    cudaGraph_t     qc_graph[9][9]{};
    cudaGraphExec_t qc_graph_exec[9][9]{};
    cudaEvent_t     qv_ev[4]{};
    int             qv_pos = -1, qv_M = 0, qv_hist = 0;   // 確定待ちの窓 (qv_M == 0 なら無い)
    bool            qv_dense_win = false;
    float           qv_ms_verify = 0, qv_ms_commit = 0; int qv_last_n = 0, qv_last_M = 0;
    double          qv_sum_verify[9]{}, qv_sum_commit_full[9]{}, qv_sum_commit_part[9]{}; int qv_cnt_verify[9]{}, qv_cnt_full[9]{}, qv_cnt_part[9]{};
    size_t          qv_extra_bytes = 0;
    // MTP ドラフト器 (src/pipe2_mtp.inl、既定オフ)。MtpState は inl 側で定義するので void* で持つ
    void*           mtp = nullptr;
    void          (*mtp_free)(void*) = nullptr;
    bool            mtp_prefill_on = true;
    // DFlash2 ドラフト専用軽量出力ヘッド (FlashHead, Q4H_G64)
    void*           d_flash_head_w   = nullptr;
    int32_t*        d_flash_head_ids = nullptr;
    int             n_flash_vocab    = 0;

    // 8並列独立スロットモード用状態 & CUDA Graph
    int n_par_slots = 0;
    int par_slot_ctx = 0;
    float*         d_p_conv_states = nullptr; // [S, n_gdn, 8192, 3]
    float*         d_p_ssm_states  = nullptr; // [S, n_gdn, 32, 128, 128]
    float*         d_p_ple_conv_st = nullptr; // [S, 8192, 9]
    BlockQ4H64*    d_p_k_cache     = nullptr; // [S, n_attn, slot_ctx, 2, 4] (RotG4 4-bit 回転 KV!)
    BlockQ4H64*    d_p_v_cache     = nullptr; // [S, n_attn, slot_ctx, 2, 4] (RotG4 4-bit 回転 KV!)
    float*         d_p_logits      = nullptr; // [S, n_vocab]
    int32_t*       d_p_argmax      = nullptr; // [S]
    int32_t*       h_p_argmax      = nullptr; // Pinned [S]
    int32_t*       d_p_pos         = nullptr; // [S]
    int32_t*       h_p_pos         = nullptr; // Pinned [S]
    std::vector<std::vector<int32_t>> par_tok_history;
    cudaGraph_t     par_graph      = nullptr;
    cudaGraphExec_t par_graph_exec = nullptr;

    // 履歴トークン（PLE n-gram ハッシュ & Repeat Penalty 用）
    std::vector<int32_t> tok_history;

    // GPU サンプリングパラメータ（CUDA Graph 互換）
    SampleParams  sample_cfg{};
    SampleParams* d_sample_params = nullptr;
    SampleParams* h_sample_params = nullptr;
    int32_t*      d_recent_toks   = nullptr;
    int32_t*      h_recent_toks   = nullptr;

    void fill_host_sample_params() {
        sample_cfg.seed = sample_cfg.seed * 6364136223846793005ULL + 1442695040888963407ULL;
        int nr = 0;
        if (sample_cfg.repeat_penalty > 1.0f && !tok_history.empty()) {
            nr = (int)std::min<size_t>(tok_history.size(), 64);
            size_t start = tok_history.size() - (size_t)nr;
            for (int i = 0; i < nr; ++i) h_recent_toks[i] = tok_history[start + (size_t)i];
        }
        sample_cfg.n_recent = nr;
        *h_sample_params = sample_cfg;
    }

    // Opt-in diagnostic for the 40-layer model. Stable destination for graph replay.
    int32_t* routes = nullptr;
    FILE* route_file = nullptr;
    void record_ids(unsigned il, const int32_t* ids, int rows, cudaStream_t st) {
        if (!routes) return;
        CUDA_CHECK_VOID(cudaMemcpyAsync(routes + il*rows*8, ids, rows*8*sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    }
    void write_ids(int phase, int rows, cudaStream_t st) {
        if (!routes) return;
        CUDA_CHECK_VOID(cudaStreamSynchronize(st));
        int32_t head[] = {phase, rows};
        size_t n = 40*rows*8;
        if (fwrite(head,sizeof(head),1,route_file)!=1 ||
            fwrite(routes,sizeof(int32_t),n,route_file)!=n || fflush(route_file)) std::abort();
    }
    ~Impl() {
        if (routes) cudaFreeHost(routes);
        if (route_file) fclose(route_file);
        if (mtp && mtp_free) { cudaDeviceSynchronize(); mtp_free(mtp); mtp = nullptr; }
        if (bridge_exec) cudaGraphExecDestroy(bridge_exec);
        if (bridge_graph) cudaGraphDestroy(bridge_graph);
        for (auto ev : verify_marks) cudaEventDestroy(ev);
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (graph_qsa_exec) cudaGraphExecDestroy(graph_qsa_exec);
        if (graph_qsa) cudaGraphDestroy(graph_qsa);
        qsa_dec_destroy(qdec);
        for (int i = 0; i < 9; ++i) {
            if (df2_graph_exec[i]) cudaGraphExecDestroy(df2_graph_exec[i]);
            if (df2_graph[i]) cudaGraphDestroy(df2_graph[i]);
            for (int k=0;k<6;++k) {
                if (verify_graph_exec[k][i]) cudaGraphExecDestroy(verify_graph_exec[k][i]);
                if (verify_graph[k][i]) cudaGraphDestroy(verify_graph[k][i]);
            }
            if (rb_inj_graph_exec[i]) cudaGraphExecDestroy(rb_inj_graph_exec[i]);
            if (rb_inj_graph[i]) cudaGraphDestroy(rb_inj_graph[i]);
            if (inj_only_graph_exec[i]) cudaGraphExecDestroy(inj_only_graph_exec[i]);
            if (inj_only_graph[i]) cudaGraphDestroy(inj_only_graph[i]);
            for (int v = 0; v < 2; ++v) { if (qv_graph_exec[v][i]) cudaGraphExecDestroy(qv_graph_exec[v][i]); if (qv_graph[v][i]) cudaGraphDestroy(qv_graph[v][i]); }
            for (int n = 0; n < 9; ++n) { if (qc_graph_exec[i][n]) cudaGraphExecDestroy(qc_graph_exec[i][n]); if (qc_graph[i][n]) cudaGraphDestroy(qc_graph[i][n]); }
        }
        for (auto& e : qv_ev) if (e) cudaEventDestroy(e);
        cudaFree(d_flash_head_w);
        cudaFree(d_flash_head_ids);
        cudaFree(d_sample_params);
        cudaFreeHost(h_sample_params);
        cudaFree(d_recent_toks);
        cudaFreeHost(h_recent_toks);
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_weights);
        cudaFreeHost(h_tok_embd);
        cudaFreeHost(h_ple4);
        cudaFree(d_conv_states);
        cudaFree(d_ssm_states);
        cudaFree(d_ple_conv_st);
        if(!lru || !lru->adaptive) { cudaFree(d_k_cache); cudaFree(d_v_cache); }
        cudaFreeHost(h_emb_pinned);
        cudaFreeHost(h_ple_pinned);
        cudaFree(d_res_hc);
        cudaFree(d_xn);
        cudaFree(d_xn_h);
        cudaFree(d_lo_inj);
        cudaFree(d_lo_h);
        cudaFree(d_gate_hc);
        cudaFree(d_cur);
        cudaFree(d_cur_h);
        cudaFree(d_qkvz);
        cudaFree(d_qkv_conv);
        cudaFree(d_ba);
        cudaFree(d_attn_mid);
        cudaFree(d_attn_mid_h);
        cudaFree(d_q_full);
        cudaFree(d_k_cur);
        cudaFree(d_v_cur);
        cudaFree(d_attn_gate);
        cudaFree(d_block_out);
        cudaFree(d_ple_emb);
        cudaFree(d_ple_emb_h);
        cudaFree(d_ple_key);
        cudaFree(d_ple_val);
        cudaFree(d_router_log);
        cudaFree(d_top_ids);
        cudaFree(d_top_w);
        cudaFree(d_moe_inter);
        cudaFree(d_moe_inter_h);
        cudaFree(d_sh_gate);
        cudaFree(d_sh_up);
        cudaFree(d_sh_inter_h);
        cudaFree(d_sh_out);
        cudaFree(d_sh_scalar);
        cudaFree(d_logits);
        cudaFree(d_argmax);
        cudaFreeHost(h_argmax);
        cudaFree(d_pos);
        cudaFreeHost(h_pos);
        cudaFreeHost(h_b_emb); cudaFreeHost(h_b_ple);
        cudaFree(d_b_res_hc);
        cudaFree(d_b_lo_inj);
        if(!shared_rows) {
            cudaFree(d_b_lo_h);
            cudaFree(d_b_cur); cudaFree(d_b_cur_h);
        }
        if(!shared_output) cudaFree(d_b_block_out);
        if (d_b_tap_feats != d_b_ple_emb) cudaFree(d_b_tap_feats);
        cudaFree(d_b_ple_emb);
        moe_part.reset([](void* q) { cudaFree(q); });   // union の中を指すときは解放しない
        cudaFree(d_b_union);
        if (!df2_borrowed) cudaFree(d_b_logits); cudaFree(d_b_argmax); cudaFreeHost(h_b_argmax);
        cudaFree(d_df2_inp_emb); cudaFreeHost(h_df2_inp_emb);
        if (!df2_borrowed) {
            cudaFree(d_conv_bak); cudaFree(d_ssm_bak); cudaFree(d_ple_conv_bak);
            cudaFree(d_gdn_qkvz_sav); cudaFree(d_gdn_ba_sav);
            cudaFree(d_ple_key_sav); cudaFree(d_ple_val_sav); cudaFree(d_ple_res_sav);
        }
        cudaFree(d_b_moe_dedup);
        cudaFree(d_w_fp16_scratch);
        if(!shared_rows) cudaFree(d_w_fp16_scratch_aux);
        if (cublas_h)   cublasDestroy(cublas_h);
        if (cublas_aux) cublasDestroy(cublas_aux);
        if (ev_ffn_start)  cudaEventDestroy(ev_ffn_start);
        if (ev_shexp_done) cudaEventDestroy(ev_shexp_done);
        if (aux_stream)    cudaStreamDestroy(aux_stream);
        if (par_graph_exec) cudaGraphExecDestroy(par_graph_exec);
        if (par_graph) cudaGraphDestroy(par_graph);
        cudaFree(d_p_conv_states); cudaFree(d_p_ssm_states); cudaFree(d_p_ple_conv_st);
        cudaFree(d_p_k_cache); cudaFree(d_p_v_cache);
        cudaFree(d_p_logits); cudaFree(d_p_argmax); cudaFreeHost(h_p_argmax);
        cudaFree(d_p_pos); cudaFreeHost(h_p_pos);
    }
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) { u = sign; }
        else {
            float f = ldexpf((float)mant, -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

Pipe2Engine::Pipe2Engine() : impl_(new Impl()) {}
Pipe2Engine::~Pipe2Engine() { delete impl_; }

// 診断用 (PIPE2_MEMLOG_LOAD=1): 読み込みの段階ごとに GPU の使用量 (cudaMemGetInfo) を出す。前の段階からの増分も
static void memck(const char* tag) {
    static const bool on = std::getenv("PIPE2_MEMLOG_LOAD") != nullptr; if (!on) return;
    static long long prev = -1; size_t fr = 0, tot = 0; cudaDeviceSynchronize(); cudaMemGetInfo(&fr, &tot);
    long long used = (long long)(tot - fr);
    printf("[MEM] %-28s 使用 %8.1f MiB (増分 %+8.1f MiB)、空き %7.1f MiB\n", tag, used / 1048576.0, prev < 0 ? 0.0 : (used - prev) / 1048576.0, fr / 1048576.0); fflush(stdout);
    prev = used;
}

bool Pipe2Engine::load(const std::string& pipe2_path, const std::string& ple4_path, int max_ctx) {
    memck("読み込み開始 (CUDA 初期化後)");
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
    impl_->kv_rows = max_ctx;
    impl_->max_ctx = max_ctx;

    std::ifstream f(pipe2_path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "[Pipe2] cannot open %s\n", pipe2_path.c_str());
        return false;
    }

    f.read(reinterpret_cast<char*>(&hdr_), sizeof(hdr_));
    if (hdr_.magic != PIPE2_MAGIC || hdr_.version != PIPE2_VERSION) {
        fprintf(stderr, "[Pipe2] invalid header magic=0x%x ver=%u\n", hdr_.magic, hdr_.version);
        return false;
    }

    std::vector<Pipe2TensorEntry> entries(hdr_.n_tensors);
    f.read(reinterpret_cast<char*>(entries.data()), sizeof(Pipe2TensorEntry) * hdr_.n_tensors);

    const size_t align = 256;
    const size_t data_start = ((sizeof(Pipe2Header) + sizeof(Pipe2TensorEntry) * hdr_.n_tensors + align - 1) / align) * align;

    // NVFP4 サイドカー (PIPE2_NVF4=ファイル, 5060 Ti 専用): 通常行列をこちらに置き換え、元の Q4 は VRAM に載せない
    std::unordered_map<std::string, std::pair<const void*, float>> nvf4_tensors;
    memck("NVF4 の前");
    if (const char* nvp = std::getenv("PIPE2_NVF4")) {
        FILE* nf = fopen(nvp, "rb");
        if (nf) {
            char mg[4]; uint32_t cnt = 0; fread(mg, 1, 4, nf); fread(&cnt, 4, 1, nf);
            struct E { char name[64]; uint32_t N, K; float gs; uint64_t off, nb; };
            std::vector<E> es(cnt);
            for (auto& e : es) { fread(e.name, 1, 64, nf); fread(&e.N, 4, 1, nf); fread(&e.K, 4, 1, nf); fread(&e.gs, 4, 1, nf); fread(&e.off, 8, 1, nf); fread(&e.nb, 8, 1, nf); }
            size_t tot = 0; for (auto& e : es) tot += (e.nb + 255) / 256 * 256;
            uint8_t* dbuf = nullptr; CUDA_CHECK(cudaMalloc(&dbuf, tot));
            std::vector<uint8_t> hb; size_t pos = 0;
            for (auto& e : es) {
                hb.resize(e.nb); _fseeki64(nf, (long long)e.off, SEEK_SET); fread(hb.data(), 1, e.nb, nf);
                CUDA_CHECK(cudaMemcpy(dbuf + pos, hb.data(), e.nb, cudaMemcpyHostToDevice));
                nvf4_tensors[std::string(e.name, strnlen(e.name, 64))] = {dbuf + pos, e.gs};
                register_nvf4_weight(dbuf + pos, dbuf + pos, e.gs);
                pos += (e.nb + 255) / 256 * 256;
            }
            fclose(nf);
            printf("[Pipe2] NVFP4 sidecar: %u tensors, %.2f GiB (Q4 の同名行列は載せない)\n", cnt, tot / (1024.0 * 1024.0 * 1024.0));
        }
    }

    memck("NVF4 サイドカー");
    // Q3-FP4 F64 gate/up サイドカー (PIPE2_FP4GU=ファイル, 試作・既定オフ): routed expert の gate/up を K3 タイルに置き換え、元の Q3 は VRAM に載せない
    bool fp4gu = false;
    std::vector<char> f64_layer(hdr_.n_layer, 0);   // 層ごとに gate/up が F64 か (PIPE2_FP4GU_KEEP_Q3 で指定した層は Q3 のまま)
    if (const char* fp = std::getenv("PIPE2_FP4GU")) {
        std::vector<char> keep(hdr_.n_layer, 0);
        if (const char* kq = std::getenv("PIPE2_FP4GU_KEEP_Q3")) {   // 例 "11-13,17,21-23"、"all"、"" (なし)
            std::string v = kq; size_t p0 = 0;
            auto bad = [&](const std::string& w) { fprintf(stderr, "[Pipe2] PIPE2_FP4GU_KEEP_Q3 の指定が不正: \"%s\" (例 11-13,17、層は 0〜%u)\n", w.c_str(), hdr_.n_layer - 1); exit(1); };
            if (v == "all") std::fill(keep.begin(), keep.end(), 1);
            else while (p0 < v.size()) {
                size_t q = v.find(',', p0); if (q == std::string::npos) q = v.size();
                std::string w = v.substr(p0, q - p0); p0 = q + 1; if (w.empty()) continue;
                size_t dash = w.find('-'); char* e1 = nullptr; char* e2 = nullptr;
                long a = strtol(w.c_str(), &e1, 10), b = a;
                if (dash != std::string::npos) { if (e1 != w.c_str() + dash) bad(w); b = strtol(w.c_str() + dash + 1, &e2, 10); if (*e2) bad(w); }
                else if (*e1) bad(w);
                if (e1 == w.c_str() || a < 0 || b < a || b >= (long)hdr_.n_layer) bad(w);
                for (long i = a; i <= b; ++i) keep[i] = 1;
            }
        }
        for (uint32_t il = 0; il < hdr_.n_layer; ++il) f64_layer[il] = !keep[il];
        FILE* ff = fopen(fp, "rb");
        if (!ff) { fprintf(stderr, "[Pipe2] PIPE2_FP4GU を開けない: %s\n", fp); exit(1); }
        char mg[8]; uint32_t h[6]; fread(mg, 1, 8, ff); fread(h, 4, 6, ff);
        if (memcmp(mg, "PIPE2F64", 8) != 0 || h[0] != 1 || h[1] != hdr_.n_layer || h[3] != 512 || h[4] != hdr_.n_embd || h[5] != 100) {
            fprintf(stderr, "[Pipe2] PIPE2_FP4GU の形式が違う (識別子 PIPE2F64 / 版 1 / %u 層を期待)\n", hdr_.n_layer); exit(1); }
        const size_t ne = h[2], gsb = ne * 2 * 4, tb = ne * 2 * 32 * 32 * 100 * 4, lb = gsb + tb;
        const int n_f64 = (int)std::count(f64_layer.begin(), f64_layer.end(), 1);
        uint8_t* dbuf = nullptr; if (n_f64) CUDA_CHECK(cudaMalloc(&dbuf, lb * n_f64));
        std::vector<uint8_t> hb(lb); int slot = 0;
        for (uint32_t il = 0; il < h[1]; ++il) {
            if (fread(hb.data(), 1, lb, ff) != lb) { fprintf(stderr, "[Pipe2] PIPE2_FP4GU が途中で切れている (層 %u)\n", il); exit(1); }
            if (!f64_layer[il]) continue;   // この層は Q3 のまま (F64 は VRAM に載せない)
            uint8_t* d = dbuf + lb * slot++;
            CUDA_CHECK(cudaMemcpy(d, hb.data() + gsb, tb, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d + tb, hb.data(), gsb, cudaMemcpyHostToDevice));
            const std::string p = "blk." + std::to_string(il) + ".";
            nvf4_tensors[p + "ffn_gate_exps.weight"] = {d, 0.f};
            nvf4_tensors[p + "ffn_up_exps.weight"] = {d + tb, 0.f};
        }
        fclose(ff); fp4gu = n_f64 > 0; if (fp4gu) set_fp4gu_mode(true);
        std::string sq, sf; for (uint32_t il = 0; il < h[1]; ++il) (f64_layer[il] ? sf : sq) += (f64_layer[il] ? sf : sq).empty() ? std::to_string(il) : "," + std::to_string(il);
        printf("[Pipe2] FP4GU サイドカー: F64 %d 層、%.2f GiB (その層の gate/up の Q3 は載せない)\n", n_f64, lb * (double)n_f64 / (1024.0 * 1024.0 * 1024.0));
        printf("[Pipe2] FP4GU 層の割り当て: F64 = [%s] / Q3 = [%s]\n", sf.c_str(), sq.c_str());
    }

    memck("F64 サイドカー");
    // GPU 重み総サイズ計算
    size_t gpu_total = 0;
    std::vector<void*> cached(hdr_.n_tensors,nullptr);
    if (const char* opt=getenv("PIPE2_MOE_LRU"); opt && !strcmp(opt,"1")) {
        if(hdr_.n_layer!=40 || hdr_.n_embd!=2048 || !nvf4_tensors.empty() || getenv("PIPE2_MOE_DUMP")) return false;
        impl_->lru=std::make_unique<LruStore>();
        const char* fusion=getenv("PIPE2_LRU_FUSED");
        impl_->lru->fast=fusion && !strcmp(fusion,"1");
        if(!impl_->lru->init(getenv("PIPE2_LRU_POLICY"))) return false;
        if(const char* mode=getenv("PIPE2_STEP_PICK"); mode && impl_->lru->fast) {
            impl_->step_pick=!strcmp(mode,"pack")?1:!strcmp(mode,"inline")?2:!strcmp(mode,"burst")?3:0;
            fprintf(stderr,"[LRU] step_pick=%d\n",impl_->step_pick);
        }
        size_t total=0;
        for(uint32_t i=0;i<hdr_.n_tensors;++i) {
            const auto& e=entries[i];
            int l=-1;
            if(sscanf(e.name,"blk.%d.",&l)!=1 || l<0 || l>=40) continue;
            const char* names[]={"gate","up","down"};
            for(int k=0;k<3;++k) {
                if("blk."+std::to_string(l)+".ffn_"+names[k]+"_exps.weight"!=e.name) continue;
                bool q4=k==2 && (e.dtype==DTYPE_Q4H_LM64 || e.dtype==DTYPE_Q4H_G64);
                if(e.is_host || (!q4 && e.dtype!=DTYPE_Q3H_LM128 && e.dtype!=DTYPE_Q3H_G128) ||
                   e.nbytes!=(q4?136ull:100ull)*1048576 || !impl_->lru->allocate(l,k,e.nbytes)) return false;
                cached[i]=impl_->lru->t[l][k].host;
                total+=e.nbytes;
            }
        }
        for(auto& layer:impl_->lru->t) for(auto& x:layer) if(!x.host) return false;
        if(!impl_->lru->layout()) return false;
        fprintf(stderr,"[LRU] pinned=%zu MiB capacities",total>>20);
        for(int n:impl_->lru->capacity) fprintf(stderr," %d",n);
        fprintf(stderr,"\n");
    }
    std::vector<size_t> gpu_offsets(hdr_.n_tensors, 0);
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i) {
        if (!cached[i] && !entries[i].is_host && !nvf4_tensors.count(entries[i].name)) {
            gpu_offsets[i] = gpu_total;
            size_t padded = ((entries[i].nbytes + align - 1) / align) * align;
            gpu_total += padded;
        }
    }

    impl_->gpu_w_bytes = gpu_total;
    printf("[Pipe2] loading %u layers (%u tensors), GPU weights=%.2f GiB ...\n",
           hdr_.n_layer, hdr_.n_tensors, (double)gpu_total / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);

    CUDA_CHECK(cudaMalloc(&impl_->d_weights, gpu_total));
    memck("重み 1: d_weights 確保");   // 2026-12-14: 重みの段の未説明 133 MiB の切り分け (PIPE2_MEMLOG_LOAD のときだけ)

    // 一時ステージングバッファ（256 MiB）で高速ロード
    const size_t stage_cap = 256u << 20;
    std::vector<uint8_t> stage(stage_cap);

    std::unordered_map<std::string, const void*> ptr_map;
    std::unordered_map<std::string, uint32_t> dtype_map;
    for (uint32_t i = 0; i < hdr_.n_tensors; ++i) {
        const auto& e = entries[i];
        dtype_map[e.name] = e.dtype;
        if (auto nv = nvf4_tensors.find(e.name); nv != nvf4_tensors.end()) { ptr_map[e.name] = nv->second.first; continue; }
        f.seekg((std::streamoff)(data_start + e.offset), std::ios::beg);
        if(cached[i]) {
            if(!f.read(static_cast<char*>(cached[i]),e.nbytes)) return false;
            for(auto& layer:impl_->lru->t) for(auto& x:layer)
                if(x.host==cached[i]) ptr_map[e.name]=reinterpret_cast<void*>(x.base);
            continue;
        }
        if (e.is_host) {
            if (strcmp(e.name, "token_embd.weight") == 0) {
                CUDA_CHECK(cudaHostAlloc(&impl_->h_tok_embd, e.nbytes, cudaHostAllocDefault));
                f.read(reinterpret_cast<char*>(impl_->h_tok_embd), (std::streamsize)e.nbytes);
                ptr_map[e.name] = impl_->h_tok_embd;
            }
        } else {
            uint8_t* dst = impl_->d_weights + gpu_offsets[i];
            size_t rem = e.nbytes;
            size_t off = 0;
            while (rem > 0) {
                size_t chunk = std::min(rem, stage_cap);
                f.read(reinterpret_cast<char*>(stage.data()), (std::streamsize)chunk);
                CUDA_CHECK(cudaMemcpy(dst + off, stage.data(), chunk, cudaMemcpyHostToDevice));
                off += chunk;
                rem -= chunk;
            }
            ptr_map[e.name] = dst;
        }
    }

    // PLE .ple4 ロード（任意）
    if (!ple4_path.empty()) {
        std::ifstream fp(ple4_path, std::ios::binary | std::ios::ate);
        if (fp) {
            impl_->ple4_bytes = (size_t)fp.tellg();
            fp.seekg(0, std::ios::beg);
            printf("[Pipe2] loading PLE4 %.2f GiB into pinned RAM ...\n", (double)impl_->ple4_bytes / (1024.0*1024.0*1024.0));
            fflush(stdout);
            CUDA_CHECK(cudaHostAlloc(&impl_->h_ple4, impl_->ple4_bytes, cudaHostAllocDefault));
            fp.read(reinterpret_cast<char*>(impl_->h_ple4), (std::streamsize)impl_->ple4_bytes);
        }
    }

    // テンソルポインタを各層構造体にバインド
    auto getp = [&](const std::string& name) -> const void* {
        auto it = ptr_map.find(name);
        return (it != ptr_map.end()) ? it->second : nullptr;
    };

    impl_->hc_head_norm = (const float*)getp("output_hc_norm.weight");
    impl_->hc_head_down = getp("output_hc_down.weight");
    impl_->hc_head_up   = getp("output_hc_up.weight");
    impl_->output_w     = getp("output.weight");

    layers_.resize(hdr_.n_layer);
    impl_->layer_to_gdn.assign(hdr_.n_layer, -1);
    impl_->layer_to_attn.assign(hdr_.n_layer, -1);
    impl_->n_gdn = 0;
    impl_->n_attn = 0;

    for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
        auto& L = layers_[il];
        std::string p = "blk." + std::to_string(il) + ".";
        L.hc_attn_norm        = (const float*)getp(p + "hc_attn_norm.weight");
        L.hc_attn_down_inject = getp(p + "hc_attn_down_inject.weight");
        L.hc_attn_up          = getp(p + "hc_attn_up.weight");
        L.hc_ffn_norm         = (const float*)getp(p + "hc_ffn_norm.weight");
        L.hc_ffn_down_inject  = getp(p + "hc_ffn_down_inject.weight");
        L.hc_ffn_up           = getp(p + "hc_ffn_up.weight");

        L.is_recr = ((il + 1) % 4 != 0);
        if (L.is_recr) {
            impl_->layer_to_gdn[il] = impl_->n_gdn++;
            L.attn_qkv_gate  = getp(p + "attn_qkv_gate.weight");
            L.ssm_beta_alpha = getp(p + "ssm_beta_alpha.weight");
            L.ssm_conv1d     = (const float*)getp(p + "ssm_conv1d.weight");
            L.ssm_dt         = (const float*)getp(p + "ssm_dt.bias");
            L.ssm_a          = (const float*)getp(p + "ssm_a");
            L.ssm_norm       = (const float*)getp(p + "ssm_norm.weight");
            L.ssm_out        = getp(p + "ssm_out.weight");
        } else {
            impl_->layer_to_attn[il] = impl_->n_attn++;
            L.attn_q      = getp(p + "attn_q.weight");
            L.attn_k      = getp(p + "attn_k.weight");
            L.attn_v      = getp(p + "attn_v.weight");
            L.attn_output = getp(p + "attn_output.weight");
            L.attn_q_norm = (const float*)getp(p + "attn_q_norm.weight");
            L.ix_q  = getp(p + "indexer.q_proj.weight");
            L.ix_k  = getp(p + "indexer.k_proj.weight");
            L.ix_qn = (const float*)getp(p + "indexer.q_norm.weight");
            L.ix_kn = (const float*)getp(p + "indexer.k_norm.weight");
            L.attn_k_norm = (const float*)getp(p + "attn_k_norm.weight");
        }

        if (il == hdr_.ple_layer) {
            L.has_ple        = true;
            L.ple_key        = getp(p + "ple_key.weight");
            L.ple_value      = getp(p + "ple_value.weight");
            L.ple_norm_key   = (const float*)getp(p + "ple_norm_key.weight");
            L.ple_norm_query = (const float*)getp(p + "ple_norm_query.weight");
            L.ple_norm_conv  = (const float*)getp(p + "ple_norm_conv.weight");
            L.ple_conv1d     = getp(p + "ple_conv1d.weight");
        }

        L.ffn_gate_inp       = (const float*)getp(p + "ffn_gate_inp.weight");
        L.ffn_gate_exps      = getp(p + "ffn_gate_exps.weight");
        L.ffn_up_exps        = getp(p + "ffn_up_exps.weight");
        L.ffn_down_exps      = getp(p + "ffn_down_exps.weight");
        L.moe_gu_is_q2h      = (dtype_map[p + "ffn_gate_exps.weight"] == DTYPE_Q2H_G128);
        if (f64_layer[il]) fp4gu_register_layer(L.ffn_gate_exps);   // この gate を渡された MoE 呼び出しは F64 経路
        L.moe_dn_is_q2h      = (dtype_map[p + "ffn_down_exps.weight"] == DTYPE_Q2H_G128);
        {
            uint32_t dt_dn = dtype_map[p + "ffn_down_exps.weight"];
            L.moe_dn_is_q4h  = (dt_dn == DTYPE_Q4H_G64 || dt_dn == DTYPE_Q4H_LM64);
        }
        L.ffn_gate_inp_shexp = (const float*)getp(p + "ffn_gate_inp_shexp.weight");
        L.ffn_gate_shexp     = getp(p + "ffn_gate_shexp.weight");
        L.ffn_up_shexp       = getp(p + "ffn_up_shexp.weight");
        L.ffn_down_shexp     = getp(p + "ffn_down_shexp.weight");
    }

    { const char* e = std::getenv("CUBLAS_WORKSPACE_CONFIG"); printf("[Pipe2] CUBLAS_WORKSPACE_CONFIG = %s\n", e ? e : "none"); fflush(stdout); }   // 測定で子プロセスに届いたことを確かめる (表示だけ)

    // MoE 部分和の領域 (2026-12-14)。既定は union の中。PIPE2_MOE_DNPART_UNION=0 で OWN (以前の静的配列と同じ時期・大きさで別に確保)
    const bool dnpart_union = [] { const char* e = std::getenv("PIPE2_MOE_DNPART_UNION"); return !(e && std::strcmp(e, "0") == 0); }();
    const bool dnpart_poison = [] { const char* e = std::getenv("PIPE2_MOE_DNPART_POISON"); return e && atoi(e) == 1; }();
    impl_->moe_part.reset([](void* q) { cudaFree(q); });
    if (!dnpart_union) {
        if (!impl_->moe_part.init_own([](size_t n) -> void* { void* q = nullptr; return cudaMalloc(&q, n) == cudaSuccess ? q : nullptr; }, [](void* q) { cudaFree(q); })) {
            fprintf(stderr, "[Pipe2] ★ MoE 部分和 %zu バイトの確保に失敗\n", kDnPartBytes); return false; }
        impl_->moe_part.part.poison = dnpart_poison;
    }

    // ロード時 GPU Repack: 全 Q3H128 MoE 重みを 16行×128要素 16B アライン SoA タイル (TileQ3H128_16) にインプレース変換!
    // (追加 VRAM = 0 B, 実行時間 ~50 ms, Prefill WMMA の重み帯域利用率 18% -> 100%!)
    {
        const int n_exp = 256;
        const int D_emb = (int)hdr_.n_embd; // 2048
        const int n_ff  = 512;
        size_t tmp_bytes = (size_t)n_exp * n_ff * (D_emb >> 7) * sizeof(BlockQ3H128);
        void* d_repack_tmp = nullptr;
        memck("重み 2: 転送後 (並べ替え前)");
        CUDA_CHECK(cudaMalloc(&d_repack_tmp, tmp_bytes));
        memck("重み 3: 並べ替え作業領域");
        for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            auto& L = layers_[il];
            if(impl_->lru && !impl_->lru->transfer(il,true,impl_->stream)) return false;
            if (!L.moe_gu_is_q2h && !f64_layer[il]) {
                launch_repack_q3h128_to_tile16(const_cast<void*>(L.ffn_gate_exps), d_repack_tmp, n_exp, n_ff, D_emb >> 7, impl_->stream);
                launch_repack_q3h128_to_tile16(const_cast<void*>(L.ffn_up_exps),   d_repack_tmp, n_exp, n_ff, D_emb >> 7, impl_->stream);
            }
            if (!L.moe_dn_is_q2h && !L.moe_dn_is_q4h) {
                launch_repack_q3h128_to_tile16(const_cast<void*>(L.ffn_down_exps), d_repack_tmp, n_exp, D_emb, n_ff >> 7, impl_->stream);
            }
            if (L.moe_dn_is_q4h) {
                // Q4H Down も TileQ4H64_16 (16 行タイル) へ。1 層 142 MB で作業領域 (104 MB) に入らないので expert を半分ずつ
                const size_t half_bytes = (size_t)(n_exp / 2) * D_emb * (n_ff >> 6) * sizeof(BlockQ4H64);
                for (int hh = 0; hh < 2; ++hh)
                    launch_repack_q4h64_to_tile16(const_cast<char*>(reinterpret_cast<const char*>(L.ffn_down_exps)) + hh * half_bytes,
                                                  d_repack_tmp, n_exp / 2, D_emb, n_ff >> 6, impl_->stream);
            }
            if(impl_->lru && !impl_->lru->transfer(il,false,impl_->stream)) return false;
            // 主要 Dense Q4H 行列を TileQ4H64_16 (16B アライン uint4 コアレス) にインプレース変換!
            if (L.is_recr) {
                launch_repack_q4h64_to_tile16(const_cast<void*>(L.attn_qkv_gate), d_repack_tmp, 1, 12288, D_emb >> 6, impl_->stream);
                launch_repack_q4h64_to_tile16(const_cast<void*>(L.ssm_out),       d_repack_tmp, 1, D_emb, 4096 >> 6,  impl_->stream);
            } else {
                launch_repack_q4h64_to_tile16(const_cast<void*>(L.attn_q),      d_repack_tmp, 1, 8192,  D_emb >> 6, impl_->stream);
                launch_repack_q4h64_to_tile16(const_cast<void*>(L.attn_k),      d_repack_tmp, 1, 512,   D_emb >> 6, impl_->stream);
                launch_repack_q4h64_to_tile16(const_cast<void*>(L.attn_v),      d_repack_tmp, 1, 512,   D_emb >> 6, impl_->stream);
                launch_repack_q4h64_to_tile16(const_cast<void*>(L.attn_output), d_repack_tmp, 1, D_emb, 4096 >> 6,  impl_->stream);
            }
            launch_repack_q4h64_to_tile16(const_cast<void*>(L.ffn_gate_shexp), d_repack_tmp, 1, 512,   D_emb >> 6, impl_->stream);
            launch_repack_q4h64_to_tile16(const_cast<void*>(L.ffn_up_shexp),   d_repack_tmp, 1, 512,   D_emb >> 6, impl_->stream);
            launch_repack_q4h64_to_tile16(const_cast<void*>(L.ffn_down_shexp), d_repack_tmp, 1, D_emb, 512 >> 6,   impl_->stream);
            if (il == 0) memck("重み 4: 最初の層 (モジュール読み込み)");
        }
        // LM Head (output_w: 248320 x 2048) を 65536 行チャンク単位で TileQ4H64_16 へインプレース変換 (追加 VRAM 0B!)
        if (impl_->output_w) {
            int nv = (int)hdr_.n_vocab;
            int n_blks_out = D_emb >> 6;
            size_t row_bytes = (size_t)n_blks_out * sizeof(BlockQ4H64);
            for (int r0 = 0; r0 < nv; r0 += 65536) {
                int nr = std::min(65536, nv - r0);
                uint8_t* ptr = reinterpret_cast<uint8_t*>(const_cast<void*>(impl_->output_w)) + (size_t)r0 * row_bytes;
                launch_repack_q4h64_to_tile16(ptr, d_repack_tmp, 1, nr, n_blks_out, impl_->stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        memck("重み 5: 全層の後");
        if(impl_->lru) CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        cudaFree(d_repack_tmp);
    }

    memck("重み (並べ替え後)");
    // 状態・ワークスペース確保 (KV Cache は FP8 E4M3 で 32K 時 320 MiB 節約!)
    CUDA_CHECK(cudaMalloc(&impl_->d_conv_states, (size_t)impl_->n_gdn * 8192 * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ssm_states,  (size_t)impl_->n_gdn * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ple_conv_st, 8192 * 9 * sizeof(float)));
    memck("GDN + PLE state");
    if(impl_->lru && impl_->lru->adaptive) {
        if(max_ctx!=32768 || impl_->n_attn!=10) return false;
        impl_->kv_rows=impl_->lru->initial_rows;
        impl_->d_k_cache=reinterpret_cast<BlockQ4H64*>(impl_->lru->arrange(impl_->kv_rows));
        if(!impl_->d_k_cache) return false;
        impl_->d_v_cache=impl_->d_k_cache+impl_->kv_rows*80;
        fprintf(stderr,"[KV-MOE] rows=%d extra=%d\n",impl_->kv_rows,impl_->lru->extra_slots(impl_->kv_rows));
    } else {
        CUDA_CHECK(cudaMalloc(&impl_->d_k_cache,     (size_t)impl_->n_attn * max_ctx * 2 * 4 * sizeof(BlockQ4H64)));
        memck("KV keys");
        CUDA_CHECK(cudaMalloc(&impl_->d_v_cache,     (size_t)impl_->n_attn * max_ctx * 2 * 4 * sizeof(BlockQ4H64)));

    }
    memck("GDN 状態・KV キャッシュ");
    const char* step_env = std::getenv("PIPE2_MAPPED_STEP");
    impl_->q4_cost_profile = false;
    const char* cost_profile = std::getenv("PIPE2_DF2_COST");
    const bool wide_requested = cost_profile && std::strcmp(cost_profile,"5060ti-wide")==0;
    impl_->wide_cost = false;
    if (cost_profile && (std::strcmp(cost_profile,"5060ti-q4")==0 || wide_requested) && nvf4_tensors.empty()
            && !std::getenv("PIPE2_NVF4") && !std::getenv("PIPE2_FP4GU")
            && !std::getenv("PIPE2_DF2_C0") && !std::getenv("PIPE2_DF2_C1")) {
        int dev = 0;
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&props, dev));
        impl_->q4_cost_profile = std::strcmp(props.name,"NVIDIA GeForce RTX 5060 Ti") == 0
            && props.totalGlobalMem > (15ULL << 30) && props.totalGlobalMem <= (16ULL << 30);
    }
    impl_->wide_cost = impl_->q4_cost_profile && wide_requested;
    impl_->mapped_step = false;
    if (step_env && std::strcmp(step_env, "1") == 0 && hdr_.n_embd == 2048 && hdr_.hc_mult == 4) {
        int device = 0, can_map = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device));
        impl_->mapped_step = can_map != 0;
        if (!can_map) fprintf(stderr, "PIPE2_MAPPED_STEP unavailable, using standard copies\n");
    }
    const unsigned input_flags = impl_->mapped_step ? cudaHostAllocMapped : cudaHostAllocDefault;
    CUDA_CHECK(cudaHostAlloc(&impl_->h_emb_pinned, 2048 * sizeof(float), input_flags));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_ple_pinned, 2048 * sizeof(float), input_flags));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_argmax, sizeof(int32_t), cudaHostAllocDefault));
    if (const char* path = getenv("PIPE2_ROUTE_LOG"); path && *path) {
        if (hdr_.n_layer != 40 || !(impl_->route_file = fopen(path,"wb"))) return false;
        CUDA_CHECK(cudaHostAlloc(&impl_->routes, 40*Impl::MAX_M*8*sizeof(int32_t), cudaHostAllocDefault));
    }
    CUDA_CHECK(cudaHostAlloc(&impl_->h_pos, sizeof(int32_t), input_flags));
    CUDA_CHECK(cudaMalloc(&impl_->d_sample_params, sizeof(SampleParams)));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_sample_params, sizeof(SampleParams), input_flags));
    CUDA_CHECK(cudaMalloc(&impl_->d_recent_toks, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_recent_toks, 64 * sizeof(int32_t), input_flags));
    if (impl_->mapped_step) {
        memset(impl_->h_recent_toks, 0, 64 * sizeof(int32_t));
        CUDA_CHECK(cudaHostGetDevicePointer(&impl_->step_emb, impl_->h_emb_pinned, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&impl_->step_ple, impl_->h_ple_pinned, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&impl_->step_pos, impl_->h_pos, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&impl_->step_cfg, impl_->h_sample_params, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&impl_->step_recent, impl_->h_recent_toks, 0));
        fprintf(stderr, "PIPE2_MAPPED_STEP ready\n");
    }
    *impl_->h_sample_params = impl_->sample_cfg;
    CUDA_CHECK(cudaMemcpy(impl_->d_sample_params, impl_->h_sample_params, sizeof(SampleParams), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&impl_->d_res_hc,      8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_xn,          8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_xn_h,        8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_lo_inj,      260 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_lo_h,        256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_gate_hc,     8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cur,         2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cur_h,       2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_qkvz,        12288 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_qkv_conv,    8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ba,          64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_attn_mid,    4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_attn_mid_h,  4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_q_full,      8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_k_cur,       512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_v_cur,       512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_attn_gate,   4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_block_out,   2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ple_emb,     2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ple_emb_h,   2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ple_key,     8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ple_val,     2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_router_log,  256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_top_ids,     8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_top_w,       8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_moe_inter,   8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_moe_inter_h, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_sh_gate,     512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_sh_up,       512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_sh_inter_h,  512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_sh_out,      2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_sh_scalar,   1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_logits,      hdr_.n_vocab * sizeof(float)));
    if (probe_pos() >= 0 && !g_probe) { CUDA_CHECK(cudaMalloc(&g_probe, (size_t)(hdr_.n_layer + 1) * 8 * PROBE_STRIDE * sizeof(float))); CUDA_CHECK(cudaMemset(g_probe, 0, (size_t)(hdr_.n_layer + 1) * 8 * PROBE_STRIDE * sizeof(float))); }
    CUDA_CHECK(cudaMalloc(&impl_->d_argmax,      sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_pos,         sizeof(int32_t)));

    // Batched ワークスペース確保 (MAX_M=512, h_b_emb/ple はダブルバッファ 2x!)
    constexpr size_t BM = Impl::MAX_M;
    CUDA_CHECK(cudaHostAlloc(&impl_->h_b_emb, 2 * BM * 2048 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_b_ple, 2 * BM * 2048 * sizeof(float), cudaHostAllocDefault));
    memck("decode workspace");
    CUDA_CHECK(cudaMalloc(&impl_->d_b_res_hc,    BM * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_b_lo_inj,    BM * 260  * sizeof(float)));
    const char* single_blas=std::getenv("PIPE2_SINGLE_BLAS");
    impl_->single_blas=impl_->lru && impl_->lru->share_ple_taps && single_blas && !strcmp(single_blas,"1");
    const char* reuse_rows=std::getenv("PIPE2_SHARE_ROWS");
    impl_->shared_rows=impl_->single_blas && reuse_rows && !strcmp(reuse_rows,"1");
    if(!impl_->shared_rows) {
        CUDA_CHECK(cudaMalloc(&impl_->d_b_lo_h, BM * 256 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&impl_->d_b_cur, BM * 2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&impl_->d_b_cur_h, BM * 2048 * sizeof(__half)));
    }
    const char* reuse_out=std::getenv("PIPE2_SHARE_OUTPUT");
    impl_->shared_output=impl_->shared_rows && impl_->lru && impl_->lru->adaptive &&
                         reuse_out && !strcmp(reuse_out,"1");
    if(!impl_->shared_output) CUDA_CHECK(cudaMalloc(&impl_->d_b_block_out, BM * 2048 * sizeof(float)));
    // Own the combined arena here so captured input addresses never change.
    const size_t ple_width = impl_->lru && impl_->lru->share_ple_taps ? 5 : 1;
    CUDA_CHECK(cudaMalloc(&impl_->d_b_ple_emb, BM * ple_width * 2048 * sizeof(float)));
    memck("prefill row buffers");
    CUDA_CHECK(cudaMalloc(&impl_->d_b_union,     kUnionFloats * sizeof(float)));
    static_assert(Impl::MAX_M == kMoeMaxM, "部分和の定数は MAX_M が前提");
    if (dnpart_union) { impl_->moe_part.init_union(impl_->d_b_union, [](void* q) { cudaFree(q); }); impl_->moe_part.part.poison = dnpart_poison; }
    printf("[Pipe2] MoE 部分和: %s、%zu MiB%s\n", dnpart_union ? "union 内 (80 MiB から)" : "別確保 (OWN)", impl_->moe_part.part.cap >> 20, dnpart_poison ? "、NaN 埋め診断あり" : ""); fflush(stdout);

    // 排他フェーズ共用エイリアス (HC / PLE / GDN / FullAttn / MoE+ShExp)
    float* ub = impl_->d_b_union;
    // HC consumes lo_h before attention or MoE. Attention consumes cur and
    // cur_h before producing mid and mid_h. MoE keeps both above spill.
    constexpr size_t row_begin=BM*23872; // 186.5 MiB
    static_assert(BM*20480+BM*128<=row_begin);
    static_assert(row_begin+BM*3072<=kUnionFloats);
    // Projection reads mid_h after mid is dead. Verify (<=8 rows) never spills.
    // Prefill MoE must use a different output while Down backup is live.
    if(impl_->shared_output) {
        constexpr size_t out_begin=BM*21504;
        static_assert(out_begin>=BM*20544 && out_begin+BM*2048<=row_begin);
        impl_->d_b_block_out=ub+out_begin;
        fprintf(stderr,"[LRU] shared output -16 MiB\n");
    }
    if(impl_->shared_rows) {
        impl_->d_b_lo_h=reinterpret_cast<__half*>(ub+BM*20480);
        impl_->d_b_cur=ub+row_begin;
        impl_->d_b_cur_h=reinterpret_cast<__half*>(ub+row_begin+BM*2048);
        const char* blocks=std::getenv("PIPE2_VERIFY_COPY");
        if(blocks && !strcmp(blocks,"8")) impl_->verify_copy_blocks=8;
        if(blocks && !strcmp(blocks,"16")) impl_->verify_copy_blocks=16;
        if(blocks && !strcmp(blocks,"25")) impl_->verify_copy_blocks=25;
        if(blocks && !strcmp(blocks,"wide25")) {
            impl_->verify_copy_blocks=16;
            impl_->verify_wide_blocks=25;
            fprintf(stderr,"[LRU] Verify M>=6 GU blocks=25\n");
        }
        if(blocks && !strcmp(blocks,"32")) impl_->verify_copy_blocks=32;
        impl_->verify_down_blocks=impl_->verify_copy_blocks;
        if(impl_->verify_copy_blocks) {
            const char* down=std::getenv("PIPE2_VERIFY_COPY_DOWN");
            if(down && !strcmp(down,"4")) impl_->verify_down_blocks=4;
            if(down && !strcmp(down,"8")) impl_->verify_down_blocks=8;
            if(down && !strcmp(down,"12")) impl_->verify_down_blocks=12;
            if(down && !strcmp(down,"16")) impl_->verify_down_blocks=16;
        }
        fprintf(stderr,"[LRU] shared rows, verify copy=%d down=%d\n",
                impl_->verify_copy_blocks,impl_->verify_down_blocks);
    }
    // View 1: HC Pre-Mix (非重複: xn[0..8192], xn_h[8192..12288], gate_hc[12288..20480])
    impl_->d_b_xn         = ub + 0;
    impl_->d_b_xn_h       = reinterpret_cast<__half*>(ub + BM * 8192);
    impl_->d_b_gate_hc    = ub + BM * 12288;
    // View 2: PLE Layer 0
    impl_->d_b_ple_key    = ub + 0;
    impl_->d_b_ple_val    = ub + BM * 8192;
    impl_->d_b_ple_emb_h  = reinterpret_cast<__half*>(ub + BM * 10240);
    // View 3: GDN Layer
    impl_->d_b_qkvz       = ub + 0;
    impl_->d_b_qkv_conv   = ub + BM * 12288;
    impl_->d_b_ba         = ub + BM * 20480;
    impl_->d_b_attn_mid   = ub + BM * 20544;
    impl_->d_b_attn_mid_h = reinterpret_cast<__half*>(ub + BM * 24640);
    // View 4: Full-Attn Layer
    impl_->d_b_q_full     = ub + 0;
    impl_->d_b_k_cur      = ub + BM * 8192;
    impl_->d_b_v_cur      = ub + BM * 8704;
    impl_->d_b_attn_gate  = ub + BM * 9216;
    // View 5: MoE + ShExp (補助ストリーム同時実行のため内部非重複!)
    impl_->d_b_router_log = ub + 0;
    impl_->d_b_top_ids    = reinterpret_cast<int32_t*>(ub + BM * 256);
    impl_->d_b_top_w      = ub + BM * 264;
    impl_->d_b_moe_inter  = ub + BM * 512;
    impl_->d_b_moe_inter_h= reinterpret_cast<__half*>(ub + BM * 4608);
    impl_->d_b_sh_gate    = ub + BM * 6656;
    impl_->d_b_sh_up      = ub + BM * 7168;
    impl_->d_b_sh_inter_h = reinterpret_cast<__half*>(ub + BM * 7680);
    impl_->d_b_sh_out     = ub + BM * 7936;
    impl_->d_b_sh_scalar  = ub + BM * 9984;
    CUDA_CHECK(cudaMalloc(&impl_->d_b_moe_dedup,  72000 * sizeof(int32_t)));
    memck("1 トークン用・まとめ用の作業領域");
    CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->aux_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->ev_ffn_start, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->ev_shexp_done, cudaEventDisableTiming));
    if (cublasCreate(&impl_->cublas_h) == CUBLAS_STATUS_SUCCESS) {
        cublasSetMathMode(impl_->cublas_h, CUBLAS_DEFAULT_MATH);
        // 容量の一元化 (2026-12-13): FP16 展開の最大 (12288×2048 FP16 = 48 MiB) と GDN WY の MAX_M 分 (M=2048 で 68 MiB+8 KiB) の大きい方
        const size_t need_gemm = (size_t)12288 * 2048 * sizeof(__half), need_wy = gdn_wy_scratch_bytes(Impl::MAX_M);
        impl_->w_fp16_scratch_bytes = std::max(need_gemm, need_wy);
        static const bool wy_guard = [] { const char* e = std::getenv("PIPE2_WY_GUARD"); return e && atoi(e) == 1; }();
        const size_t guard = wy_guard ? ((size_t)4 << 20) : 0;
        if (cudaMalloc(&impl_->d_w_fp16_scratch, impl_->w_fp16_scratch_bytes + guard) != cudaSuccess) {
            fprintf(stderr, "[Pipe2] ★ 共用スクラッチ %zu バイトの確保に失敗\n", impl_->w_fp16_scratch_bytes + guard); impl_->d_w_fp16_scratch = nullptr; impl_->w_fp16_scratch_bytes = 0;
        } else if (guard) {
            impl_->d_wy_guard = reinterpret_cast<uint8_t*>(impl_->d_w_fp16_scratch) + impl_->w_fp16_scratch_bytes;
            cudaMemset(impl_->d_wy_guard, 0xA5, guard);
        }
        gdn_wy_set_scratch_capacity(impl_->w_fp16_scratch_bytes);
        printf("[Pipe2] 共用スクラッチ: %zu バイト (FP16 展開 %zu、GDN WY M=%d %zu)%s\n", impl_->w_fp16_scratch_bytes, need_gemm, Impl::MAX_M, need_wy, guard ? "、ガード 4 MiB つき" : "");
    }

    if (impl_->single_blas) {
        if(!impl_->cublas_h) return false;
        // Keep the same math and FP16 projection branches. Only the host
        // handle and stream change. No global cuBLAS workspace override.
        // In single-handle mode all expansion runs on st before MoE spill.
        if(impl_->shared_rows) impl_->d_w_fp16_scratch_aux=impl_->d_w_fp16_scratch;
        else CUDA_CHECK(cudaMalloc(&impl_->d_w_fp16_scratch_aux, (size_t)512 * 2048 * sizeof(__half)));
        fprintf(stderr,"[LRU] single cuBLAS handle\n");
    } else if (cublasCreate(&impl_->cublas_aux) == CUBLAS_STATUS_SUCCESS) {
        cublasSetMathMode(impl_->cublas_aux, CUBLAS_DEFAULT_MATH);
        cudaMalloc(&impl_->d_w_fp16_scratch_aux, (size_t)512 * 2048 * sizeof(__half));
    }

    if(impl_->lru && impl_->lru->reused_slots) {
        // cache_ids -> expert kernels -> restore_lru are ordered on st.
        // The parallel shared expert uses its own aux scratch below 80 MiB
        // in the union. FP16 partials end at 144 MiB even for M=2048.
        constexpr size_t limit=64ull<<20;
        constexpr size_t offset=kDnPartOffsetFloats*sizeof(float)+limit;
        static_assert(offset<kUnionFloats*sizeof(float));
        if(!dnpart_union || dnpart_poison || !impl_->d_w_fp16_scratch_aux) return false;
        for(const auto& L:layers_) {
            if(!moe_dn_part_h16(L.moe_gu_is_q2h,L.moe_dn_is_q2h,L.moe_dn_is_q4h)) return false;
        }
        impl_->moe_part.part.cap=limit;
        if(!impl_->lru->bind_spill(impl_->d_w_fp16_scratch,impl_->w_fp16_scratch_bytes,
            reinterpret_cast<unsigned char*>(impl_->d_b_union)+offset,
            (impl_->shared_rows ? row_begin : kUnionFloats)*sizeof(float)-offset)) return false;
    }
    bool q3_is_lm = false, q4_is_lm = false;
    for (const auto& kv : dtype_map) {
        if (kv.second == DTYPE_Q3H_LM128) q3_is_lm = true;
        if (kv.second == DTYPE_Q4H_LM64)  q4_is_lm = true;
    }
    set_quant_luts(q3_is_lm, q4_is_lm);
    // Opt-in startup test, before graph capture. Reuse the prefill workspace.
    if(const char* check=getenv("PIPE2_TILE16_SINGLE_CHECK"); check && !strcmp(check,"1")) {
        if(hdr_.n_embd!=2048 || !impl_->d_w_fp16_scratch || !nvf4_tensors.empty()) return false;
        auto st=impl_->stream;
        auto* x=impl_->d_w_fp16_scratch;
        auto* y=reinterpret_cast<float*>(x+4096);
        size_t checked=0;
        auto test=[&](const void* w,int n,int k)->bool {
            if(!w || n%16 || 8192+size_t(n)*8>impl_->w_fp16_scratch_bytes) return false;
            std::vector<uint16_t> input(k);
            std::vector<uint32_t> out(2*n);
            for(int p=0;p<3;p++) {
                for(int j=0;j<k;j++) input[j]=p==0?0:p==1?0x3c00:
                    uint16_t(0x2800+((j*7919u)%5120u)+((j&1)<<15));
                CUDA_CHECK(cudaMemcpyAsync(x,input.data(),k*2,cudaMemcpyHostToDevice,st));
                // Reference launch is implemented in the CUDA translation unit.
                float scale=p==2?0.75f:1.f;
                tile16_single_reference(w,x,y,n,k,scale,st);
                launch_gemm_q4h64_tile16_h16(w,x,y+n,1,n,k,scale,st);
                CUDA_CHECK(cudaMemcpyAsync(out.data(),y,n*8,cudaMemcpyDeviceToHost,st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                if(memcmp(out.data(),out.data()+n,n*4)) {
                    fprintf(stderr,"[M1] mismatch N=%d K=%d pattern=%d\n",n,k,p);
                    return false;
                }
                checked+=n;
            }
            return true;
        };
        auto test_pair=[&](const void* a,const void* b)->bool {
            if(!a || !b) return false;
            std::vector<uint16_t> input(2048);
            for(int j=0;j<2048;++j) input[j]=uint16_t(0x3000+((j*103u)%3072u)+((j&1)<<15));
            CUDA_CHECK(cudaMemcpyAsync(x,input.data(),4096,cudaMemcpyHostToDevice,st));
            std::vector<uint32_t> out(2048);
            tile16_single_reference(a,x,y,512,2048,1.f,st);
            tile16_single_reference(b,x,y+512,512,2048,1.f,st);
            launch_tile16_pair512(a,b,x,y+1024,y+1536,1,2048,st);
            CUDA_CHECK(cudaMemcpyAsync(out.data(),y,8192,cudaMemcpyDeviceToHost,st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if(memcmp(out.data(),out.data()+1024,4096)) {
                fprintf(stderr,"[M1] paired output mismatch\n"); return false;
            }
            checked+=1024;
            return true;
        };
        bool q=false,g=false;
        for(const auto& L:layers_) {
            if(L.is_recr && !g) {
                if(!test(L.attn_qkv_gate,12288,2048) || !test(L.ssm_out,2048,4096)) return false;
                g=true;
            }
            if(!L.is_recr && !q) {
                if(!test(L.attn_q,8192,2048) || !test(L.attn_k,512,2048) ||
                   !test(L.ffn_down_shexp,2048,512) ||
                   !test_pair(L.attn_k,L.attn_v) ||
                   !test_pair(L.ffn_gate_shexp,L.ffn_up_shexp)) return false;
                q=true;
            }
        }
        if(!q || !g || !test(impl_->output_w,hdr_.n_vocab,2048)) return false;
        fprintf(stderr,"[M1] bitwise OK %zu outputs\n",checked);
    }
    printf("[Pipe2] Quant LUT: Q3=%s Q4=%s\n", q3_is_lm ? "LM8" : "LIN8", q4_is_lm ? "LM16" : "LIN16");

    memck("cuBLAS・FP16 展開領域");
    if (const char* asw = std::getenv("PIPE2_ATTN_SPLIT")) {   // KV 長方向に分割する Attention (decode と verify、M <= 8)。既定オフ
        if (const char* sh = std::getenv("PIPE2_ATTN_SHARE")) pipe2_attn_set_share(atoi(sh));
        if (std::getenv("PIPE2_ATTN_SPLIT_ALLOC_ONLY")) { pipe2_attn_set_alloc_only(1); printf("[Pipe2] 分割 Attention: 作業領域だけ確保し、計算は旧カーネル\n"); }   // 第 2 段階の候補 (0=A, 1=B, 2=C, 3=D)
        size_t b = attn_split_configure(atoi(asw), max_ctx, 8);
        { int na = 0; for (uint32_t il = 0; il < hdr_.n_layer; ++il) if (!layers_[il].is_recr) ++na; printf("[Pipe2] 全 Attention 層: %d / %u\n", na, hdr_.n_layer); }
        if (b) printf("[Pipe2] 分割 Attention: 幅 %d、区間 %d、作業領域 %.2f MiB (全層共有)、共有方式 %d\n", attn_split_width(), (max_ctx + attn_split_width() - 1) / attn_split_width(), b / 1048576.0, attn_split_share());
        // PIPE2_ATTN_BAL54 (既定オン、=0 で従来方式): 通常の decode (M=1)・B4・幅 512 だけ、長さ 27648 超で分割幅を広げて 54 分割に収める。
        // 加算順が変わるので、長文では生成 ID が従来と分岐する。グローバルなので、対象外のときは 0 に戻す
        { const char* e = std::getenv("PIPE2_ATTN_BAL54"); const bool off = e && std::strcmp(e, "0") == 0;
          const bool fits = b && attn_split_width() == 512 && attn_split_share() == 4 && (max_ctx + 511) / 512 >= 54;
          pipe2_attn_set_bal(fits && !off ? 54 : 0);
          if (fits) printf("[Pipe2] PIPE2_ATTN_BAL54: %s\n", off ? "無効 (指定)" : "有効 (M=1・B4、27648 超で 54 分割)"); }
        memck("分割 Attention の作業領域");
    }
    {   // 生成の QSA。条件が揃わなければ読み込みを失敗させる (黙って密にも、IX を勝手に有効にもしない)
        if (impl_->graph_qsa_exec) { cudaGraphExecDestroy(impl_->graph_qsa_exec); impl_->graph_qsa_exec = nullptr; }
        if (impl_->graph_qsa) { cudaGraphDestroy(impl_->graph_qsa); impl_->graph_qsa = nullptr; }
        qsa_dec_destroy(impl_->qdec); impl_->qdec = nullptr;
        const char* e = std::getenv("PIPE2_QSA_DECODE");
        if (e && std::strcmp(e, "0") != 0) {
            if (std::strcmp(e, "1") != 0) { fprintf(stderr, "[Pipe2] PIPE2_QSA_DECODE は 0 か 1 (指定 %s)\n", e); return false; }
            if (!qsa_ix_on()) { fprintf(stderr, "[Pipe2] PIPE2_QSA_DECODE=1 には PIPE2_QSA_IX=1 が必要\n"); return false; }
            for (uint32_t il = 0; il < hdr_.n_layer; ++il) { const auto& L = layers_[il];
                if (!L.is_recr && !(L.ix_q && L.ix_k && L.ix_qn && L.ix_kn)) { fprintf(stderr, "[Pipe2] PIPE2_QSA_DECODE=1: 層 %u にインデクサーの重みが無い\n", il); return false; } }
            impl_->qdec = qsa_dec_create(impl_->n_attn, max_ctx, hdr_.rope_freq_base);
            if (!impl_->qdec) return false;
            printf("[Pipe2] PIPE2_QSA_DECODE: 有効 (幅 %d、直列、長さ 2052 以上で選んだ KV だけを読む)\n", kQsaDecodeWidth);
        }
        impl_->qv_on = false; impl_->qv_extra_bytes = 0;
        const char* ev = std::getenv("PIPE2_QSA_VERIFY");   // 共通 QSA verify (M=2〜8 の教師強制)。既定オフ。DFlash2・MTP とは接続しない
        if (ev && std::strcmp(ev, "0") != 0) {
            if (std::strcmp(ev, "1") != 0) { fprintf(stderr, "[Pipe2] PIPE2_QSA_VERIFY は 0 か 1 (指定 %s)\n", ev); return false; }
            if (!impl_->qdec) { fprintf(stderr, "[Pipe2] PIPE2_QSA_VERIFY=1 には PIPE2_QSA_DECODE=1 が必要\n"); return false; }
            if (!qsa_verify_enable()) return false;
        }
    }
    reset_state();
    memck("load の終わり");
    printf("[Pipe2] READY! n_gdn=%d n_attn=%d max_ctx=%d\n", impl_->n_gdn, impl_->n_attn, max_ctx);
    return true;
}

bool Pipe2Engine::load_dflash2(const std::string& df2_path) {
    if (impl_->qdec) { fprintf(stderr, "[Pipe2] PIPE2_QSA_DECODE=1 は投機生成に未対応 → DFlash2 を読み込まない\n"); return false; }
    if (!impl_->df2.load(df2_path, impl_->max_ctx)) return false;
    memck("DFlash2 weights + ring + work");
    if (impl_->lru && impl_->lru->share_ple_taps) {
        // PLE consumes the input on st before the first tap. Verify writes
        // <=8 input rows, below the 1 MiB rollback reservation boundary.
        const auto& h=impl_->df2.header();
        if (h.n_taps!=5 || df2_tap_shift()!=0) return false;
        for (unsigned i=0;i<h.n_taps;++i)
            if (h.target_layers[i]<=hdr_.ple_layer || h.target_layers[i]>=hdr_.n_layer) return false;
        impl_->d_b_tap_feats=impl_->d_b_ple_emb;
        fprintf(stderr,"[DF2] shared PLE input and taps, saved 16 MiB\n");
    } else {
        CUDA_CHECK(cudaMalloc(&impl_->d_b_tap_feats, (size_t)Impl::MAX_M * 5 * 2048 * sizeof(float)));
    }
    memck("DF2 tap (prefill)");
    // Only short Verify (<=8 rows) uses logits and rollback state. Prefill
    // may overwrite both tails; Verify rebuilds all state before consuming it.
    constexpr size_t reserve = 256*1024; // floats, 1 MiB per arena
    static_assert(reserve >= 8*5*2048 && reserve >= 8*8192, "Verify headroom");
    const size_t gdn = impl_->n_gdn;
    const size_t sizes[] = {gdn*8192*3, gdn*32*128*128, 8192*9, gdn*8*12288,
                            gdn*8*64, 8*8192, 8*2048, 8*8192};
    float** slots[] = {&impl_->d_conv_bak, &impl_->d_ssm_bak, &impl_->d_ple_conv_bak,
                       &impl_->d_gdn_qkvz_sav, &impl_->d_gdn_ba_sav, &impl_->d_ple_key_sav,
                       &impl_->d_ple_val_sav, &impl_->d_ple_res_sav};
    static_assert(sizeof(sizes)/sizeof(*sizes)==sizeof(slots)/sizeof(*slots), "DF2 slots");
    size_t need=reserve;
    for (auto count:sizes) need+=count;
    const char* reuse=std::getenv("PIPE2_DF2_BORROW");
    impl_->df2_borrowed = reuse && !std::strcmp(reuse,"1") && gdn==30 &&
        need <= (size_t)Impl::MAX_M*5*2048 &&
        reserve + 8*(size_t)hdr_.n_vocab <= (size_t)Impl::MAX_M*8192;
    if (impl_->df2_borrowed) {
        impl_->d_b_logits=impl_->d_b_res_hc+reserve;
        size_t off=reserve;
        for (size_t i=0;i<sizeof(sizes)/sizeof(*sizes);++i) {
            *slots[i]=impl_->d_b_tap_feats+off;
            off+=sizes[i];
        }
        memck("DF2 borrowed rollback+logits");
    } else {
        CUDA_CHECK(cudaMalloc(&impl_->d_b_logits, 8*(size_t)hdr_.n_vocab*sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&impl_->d_b_argmax,     16 * sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_b_argmax,  16 * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&impl_->d_df2_inp_emb,  8 * 2048 * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_df2_inp_emb, 8 * 2048 * sizeof(float), cudaHostAllocDefault));

    memck("DF2 logits + staging");
    if (!impl_->df2_borrowed) {
        for (size_t i=0;i<sizeof(sizes)/sizeof(*sizes);++i) {
            CUDA_CHECK(cudaMalloc(slots[i],sizes[i]*sizeof(float)));
        }
    }
    memck("DFlash2 (draft 重みと保存領域)");
    return true;
}

bool Pipe2Engine::set_draft_vocab(const int32_t* ids, int n_ids) {
    for (int i = 0; i < 9; ++i) {
        if (impl_->df2_graph_exec[i]) { cudaGraphExecDestroy(impl_->df2_graph_exec[i]); impl_->df2_graph_exec[i] = nullptr; }
        if (impl_->df2_graph[i])      { cudaGraphDestroy(impl_->df2_graph[i]);          impl_->df2_graph[i] = nullptr; }
    }
    if (impl_->d_flash_head_w)   { cudaFree(impl_->d_flash_head_w);   impl_->d_flash_head_w = nullptr; }
    if (impl_->d_flash_head_ids) { cudaFree(impl_->d_flash_head_ids); impl_->d_flash_head_ids = nullptr; }
    impl_->n_flash_vocab = 0;

    if (!ids || n_ids <= 0 || !impl_->output_w) return true;
    int nv = (int)hdr_.n_vocab;
    if (n_ids > nv) n_ids = nv;
    const int D = (int)hdr_.n_embd; // 2048
    size_t row_bytes = (size_t)(D >> 6) * 34; // BlockQ4H64 = 34 bytes
    size_t w_bytes = (size_t)n_ids * row_bytes;

    if (cudaMalloc(&impl_->d_flash_head_w, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&impl_->d_flash_head_ids, (size_t)n_ids * sizeof(int32_t)) != cudaSuccess) {
        cudaFree(impl_->d_flash_head_w); impl_->d_flash_head_w = nullptr;
        return false;
    }
    CUDA_CHECK(cudaMemcpy(impl_->d_flash_head_ids, ids, (size_t)n_ids * sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_gather_q4h64_tile16_rows(impl_->output_w, impl_->d_flash_head_ids, impl_->d_flash_head_w, n_ids, D, impl_->stream);
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    impl_->n_flash_vocab = n_ids;
    printf("[DF2] FlashHead built: %d / %d vocab (%.1f MiB, 100%% lossless)\n",
           n_ids, nv, (double)w_bytes / (1024.0 * 1024.0));
    fflush(stdout);
    return true;
}

void Pipe2Engine::reset_state() {
    CUDA_CHECK_VOID(cudaMemsetAsync(impl_->d_conv_states, 0, (size_t)impl_->n_gdn * 8192 * 3 * sizeof(float), impl_->stream));
    CUDA_CHECK_VOID(cudaMemsetAsync(impl_->d_ssm_states,  0, (size_t)impl_->n_gdn * 32 * 128 * 128 * sizeof(float), impl_->stream));
    CUDA_CHECK_VOID(cudaMemsetAsync(impl_->d_ple_conv_st, 0, 8192 * 9 * sizeof(float), impl_->stream));
    CUDA_CHECK_VOID(cudaStreamSynchronize(impl_->stream));
    impl_->tok_history.clear();
    impl_->qsa_len = 0;
    impl_->qv_M = 0;   // 確定待ちの verify 窓は捨てる
}

bool Pipe2Engine::fit_kv(long long end,bool fresh) {
    auto& p=*impl_;
    if(!p.lru || !p.lru->adaptive) return true;
    auto& a=*p.lru;
    if(a.broken) return false;
    int rows=end>a.initial_rows?32768:fresh?a.initial_rows:p.kv_rows;
    if(rows==p.kv_rows) return true;
    a.broken=true; // never replay a partially migrated layout
    if(cudaStreamSynchronize(p.stream)!=cudaSuccess || cudaStreamSynchronize(a.copy)!=cudaSuccess) return false;
    auto drop=[](cudaGraphExec_t& e,cudaGraph_t& g) {
        if(e) cudaGraphExecDestroy(e);
        if(g) cudaGraphDestroy(g);
        e=nullptr; g=nullptr;
    };
    drop(p.graph_exec,p.graph);
    drop(p.bridge_exec,p.bridge_graph);
    drop(p.graph_qsa_exec,p.graph_qsa);
    p.graph_ready=false;
    for(int k=0;k<6;k++) for(int m=0;m<9;m++) drop(p.verify_graph_exec[k][m],p.verify_graph[k][m]);
    // Only growth with a live prefix requires staging. Never allocate a second GPU KV.
    size_t pitch=size_t(p.kv_rows)*272;
    std::vector<unsigned char> saved;
    if(!fresh) {
        saved.resize(20*pitch);
        if(cudaMemcpy(saved.data(),p.d_k_cache,saved.size(),cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
    }
    auto kv=a.arrange(rows);
    if(!kv) return false;
    if(!fresh && cudaMemcpy2D(kv,size_t(rows)*272,saved.data(),pitch,pitch,20,cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    p.d_k_cache=reinterpret_cast<BlockQ4H64*>(kv);
    p.d_v_cache=p.d_k_cache+rows*80;
    p.kv_rows=rows;
    LruState init[4]{};
    for(int l=36;l<40;l++) {
        auto& L=layers_[l];
        L.ffn_gate_exps=a.t[l][0].base;
        L.ffn_up_exps=a.t[l][1].base;
        L.ffn_down_exps=a.t[l][2].base;
        auto& state=init[l-36];
        state.capacity=a.capacity[l];
        for(int j=0;j<256;j++) {
            state.slot[j]=j<state.capacity?j:-1;
            if(j<state.capacity) state.order[j]=j;
        }
        for(auto& x:a.t[l]) if(cudaMemcpy(x.base,x.host,x.prefix,cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    }
    if(cudaMemcpy(a.states+36,init,sizeof(init),cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaStreamSynchronize(nullptr)!=cudaSuccess) return false;
    fprintf(stderr,"[KV-MOE] rows=%d extra=%d preserved=%zu\n",rows,a.extra_slots(rows),saved.size());
    a.broken=false;
    return true;
}

int32_t Pipe2Engine::step(int32_t token_id, int pos) {
    if(!fit_kv(1LL+pos,pos==0)) return -1;
    cudaStream_t st = impl_->stream;
    const int D = (int)hdr_.n_embd; // 2048
    const int hc = (int)hdr_.hc_mult; // 4
    const float eps = hdr_.rms_eps;

    const bool qd = impl_->qdec != nullptr;
    if (qd && !impl_->qsa_can_start(pos, 1)) return -1;   // 履歴が欠けたままでは生成しない (何も書かずに戻る)
    const bool use_qsa = qd && !qsa_is_dense(pos) && !impl_->qsa_force_dense;
    const bool eager = (qd && impl_->cap_on) || g_probe_on;   // 診断の採取中は層ごとに保存するので Graph を使わない
    if (qd) { impl_->qsa_len = -1; (use_qsa ? impl_->qsa_n_sparse : impl_->qsa_n_dense)++; }   // 成功するまで欠落扱い

    // 1. Host tok_embd (BF16 -> F32)
    if (impl_->h_tok_embd) {
        const uint16_t* row = impl_->h_tok_embd + (size_t)token_id * D;
        for (int i = 0; i < D; ++i) impl_->h_emb_pinned[i] = bf16_to_f32(row[i]);
    } else {
        memset(impl_->h_emb_pinned, 0, D * sizeof(float));
    }

    // 2. Host PLE Q4_0 gather (16 heads * 128 = 2048 floats)
    if (impl_->h_ple4) {
        int32_t ctx_tok[3];
        ctx_tok[0] = token_id;
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int idx_h = (int)impl_->tok_history.size() - s;
            int32_t t = (cut || idx_h < 0) ? (int32_t)hdr_.ple_eos_id : impl_->tok_history[idx_h];
            if (t == (int32_t)hdr_.ple_eos_id) cut = true;
            ctx_tok[s] = cut ? (int32_t)hdr_.ple_eos_id : t;
        }
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)ctx_tok[0] * hdr_.ple_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx_tok[j] * hdr_.ple_multipliers[j];
            int base = (n - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                int h_i = base + g;
                uint64_t row_idx = (mixed % hdr_.ple_head_vocab_sizes[h_i]) + hdr_.ple_head_offsets[h_i];
                // Q4_0: 128 elems = 4 blocks * 18 bytes = 72 bytes/row
                const uint8_t* rp = impl_->h_ple4 + row_idx * 72;
                float* dst = impl_->h_ple_pinned + h_i * 128;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t* bp = rp + b * 18;
                    uint16_t d16;
                    memcpy(&d16, bp, 2);
                    float d = fp16_to_f32(d16);
                    for (int k = 0; k < 16; ++k) {
                        uint8_t v = bp[2 + k];
                        dst[b * 32 + k]      = (float)((int)(v & 0x0F) - 8) * d;
                        dst[b * 32 + k + 16] = (float)((int)(v >> 4)   - 8) * d;
                    }
                }
            }
        }
    } else {
        memset(impl_->h_ple_pinned, 0, D * sizeof(float));
    }
    impl_->tok_history.push_back(token_id);
    impl_->h_pos[0] = pos;
    impl_->fill_host_sample_params();

    // 3. 単一 CUDA Graph 実行（初回のみキャプチャ）
    const bool bridge = impl_->bridge_step;
    cudaGraph_t& g_graph = bridge ? impl_->bridge_graph : use_qsa ? impl_->graph_qsa : impl_->graph;
    cudaGraphExec_t& g_exec = bridge ? impl_->bridge_exec : use_qsa ? impl_->graph_qsa_exec : impl_->graph_exec;
    if (!eager && ((bridge || use_qsa) ? g_exec != nullptr : impl_->graph_ready)) {
        CUDA_CHECK_VOID(cudaGraphLaunch(g_exec, st));
        CUDA_CHECK_VOID(cudaStreamSynchronize(st));
        if (qd) impl_->qsa_len = pos + 1;
        if (probe_pos() >= 0 && pos + 1 == probe_pos()) probe_dump(1, (int)hdr_.n_layer, 1, pos, &token_id);
        impl_->write_ids(1, 1, st);
        return impl_->h_argmax[0];
    }

    if (!eager) CUDA_CHECK_VOID(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));

    if (impl_->mapped_step) {
        launch_step_input(impl_->d_res_hc, impl_->d_ple_emb, impl_->d_pos,
                          impl_->d_sample_params, impl_->d_recent_toks,
                          impl_->step_emb, impl_->step_ple, impl_->step_pos,
                          impl_->step_cfg, impl_->step_recent, st);
        CUDA_CHECK_VOID(cudaGetLastError());
    } else {
        for (int c = 0; c < hc; ++c) {
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_res_hc + c * D, impl_->h_emb_pinned, D * sizeof(float), cudaMemcpyHostToDevice, st));
        }
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ple_emb, impl_->h_ple_pinned, D * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_sample_params, impl_->h_sample_params, sizeof(SampleParams), cudaMemcpyHostToDevice, st));
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_recent_toks, impl_->h_recent_toks, 64 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    }

    // 全層フォワードループ
    bool m1_attn_norm_done = false; // 前の層の末尾で次の RMSNorm まで済ませたか
    static const bool m1_hc_fuse = !(std::getenv("PIPE2_HC_FUSE") && atoi(std::getenv("PIPE2_HC_FUSE")) == 0);
    static const bool m1_par = !(std::getenv("PIPE2_M1_PAR") && atoi(std::getenv("PIPE2_M1_PAR")) == 0); // 小さい GEMV を補助ストリームで並行
    for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
        const auto& L = layers_[il];
        probe_copy(il, 0, impl_->d_res_hc, hc * D, 1, st);
        if (bridge && !df2_tap_block_input()) {
            const auto& h = impl_->df2.header();
            for (uint32_t i=0; i<h.n_taps; ++i)
                if (il==h.target_layers[i])
                    launch_hc_stream_mean_batched(impl_->d_res_hc, impl_->d_b_tap_feats, 1, hc, D, (int)i, (int)h.n_taps, st);
        }

        // (a) PLE (Layer 1)
        if (L.has_ple && L.ple_key) {
            launch_fwht_256(impl_->d_ple_emb, impl_->d_ple_emb_h, 1, D, st);
            launch_gemv_q4h64(L.ple_key,   impl_->d_ple_emb_h, impl_->d_ple_key, 8192, D, 1.0f, st);
            launch_gemv_q4h64(L.ple_value, impl_->d_ple_emb_h, impl_->d_ple_val, D,    D, 1.0f, st);
            launch_ple_fused_step(impl_->d_ple_key, impl_->d_ple_val,
                                  L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                                  (const __nv_bfloat16*)L.ple_conv1d, impl_->d_ple_conv_st, impl_->d_res_hc, eps, st);
            probe_x(il, 18201, impl_->d_res_hc, hc * D, 1, st);
        }

        // (b) HC Attn Pre-Mix (融合 RMSNorm+WHT128 + HC Up+PreMix: 7カーネル -> 4カーネル!)
        //     前の層の末尾で Post-Combine と融合済みなら RMSNorm は省く
        if (!m1_attn_norm_done)
            launch_grouped_rms_norm_wht128_batched(impl_->d_res_hc, L.hc_attn_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, eps, st);
        m1_attn_norm_done = false;
        if (m1_hc_fuse && hc_m1_fused_ok()) { // HC down → SiLU+WHT → up+pre-mix → WHT を 1 カーネルで
            launch_hc_m1_fused(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_lo_inj, 260, 8192, 0.25f, L.hc_attn_up, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, D, st);
        } else {
            launch_hc_down_silu_fwht_m1(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_lo_inj, impl_->d_b_lo_h, 260, 8192, 0.25f, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
        }
        if (mix_diag()) probe_copy(il, 16152, impl_->d_b_cur_h, D / 2, 1, st);
        probe_copy(il, 8192, impl_->d_cur, D, 1, st);
        if (bridge && df2_tap_block_input()) {
            const auto& h = impl_->df2.header();
            for (uint32_t i=0; i<h.n_taps; ++i)
                if ((int)il==(int)h.target_layers[i]+df2_tap_shift())
                    launch_tap_copy_batched(impl_->d_cur, impl_->d_b_tap_feats, 1, D, (int)i, (int)h.n_taps, st);
        }
        probe_x(il, 15632, impl_->d_lo_inj, 260, 1, st);

        // (c) Token Mixer: GDN or Full Attn (TileQ4H64_16 uint4 コアレス!)
        if (L.is_recr) {
            int gi = impl_->layer_to_gdn[il];
            if (m1_par) {
                // beta/alpha の GEMV は cur だけに依存するので補助ストリームで qkvz と並行させる
                cudaEventRecord(impl_->ev_ffn_start, st);
                cudaStreamWaitEvent(impl_->aux_stream, impl_->ev_ffn_start, 0);
                launch_gemv_bf16((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_cur, impl_->d_ba, 64, D, impl_->aux_stream);
                cudaEventRecord(impl_->ev_shexp_done, impl_->aux_stream);
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, impl_->d_qkvz, 1, 12288, D, 1.0f, st);
                cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
            } else {
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, impl_->d_qkvz, 1, 12288, D, 1.0f, st);
                launch_gemv_bf16((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_cur, impl_->d_ba, 64, D, st);
            }
            if (g_probe_on || mix_diag()) probe_copy(il, 26393, impl_->d_qkvz, 12288, 1, st); if (g_probe_on || mix_diag()) probe_copy(il, 38681, impl_->d_ba, 64, 1, st);
            launch_gdn_fused_step(
                impl_->d_qkvz, impl_->d_ba, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                impl_->d_conv_states + (size_t)gi * 8192 * 3,
                impl_->d_ssm_states  + (size_t)gi * 32 * 128 * 128,
                impl_->d_qkv_conv,
                impl_->d_attn_mid, eps, st);
            if (g_probe_on || mix_diag()) probe_copy(il, 39705, impl_->d_attn_mid, 4096, 1, st);
            launch_fwht_128_h16(impl_->d_attn_mid, impl_->d_b_attn_mid_h, 1, 4096, st);
            launch_gemm_q4h64_tile16_h16(L.ssm_out, impl_->d_b_attn_mid_h, impl_->d_block_out, 1, D, 4096, 1.0f, st);
        } else {
            int ai = impl_->layer_to_attn[il];
            if (m1_par) {
                // k / v (N=512) は補助ストリームで q (N=8192) と並行させる
                cudaEventRecord(impl_->ev_ffn_start, st);
                cudaStreamWaitEvent(impl_->aux_stream, impl_->ev_ffn_start, 0);
                launch_tile16_pair512(L.attn_k, L.attn_v, impl_->d_b_cur_h, impl_->d_k_cur, impl_->d_v_cur, 1, D, impl_->aux_stream);
                cudaEventRecord(impl_->ev_shexp_done, impl_->aux_stream);
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_q_full, 1, 8192, D, 1.0f, st);
                cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
            } else {
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_q_full, 1, 8192, D, 1.0f, st);
                launch_tile16_pair512(L.attn_k, L.attn_v, impl_->d_b_cur_h, impl_->d_k_cur, impl_->d_v_cur, 1, D, st);
            }
            if (g_probe_on || mix_diag()) probe_copy(il, 26393, impl_->d_q_full, 8192, 1, st); if (g_probe_on || mix_diag()) probe_copy(il, 38681, impl_->d_k_cur, 512, 1, st); if (g_probe_on || mix_diag()) probe_copy(il, 39193, impl_->d_v_cur, 512, 1, st);
            launch_qk_norm_rope(impl_->d_q_full, impl_->d_k_cur, impl_->d_attn_gate,
                                L.attn_q_norm, L.attn_k_norm, 16, 2, 256, 64, impl_->d_pos, hdr_.rope_freq_base, eps, st);
            size_t kv_layer_stride = (size_t)impl_->kv_rows * 2 * 4;
            if (use_qsa) {
                launch_kv_write_rotg4(impl_->d_k_cur, impl_->d_v_cur, impl_->d_k_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_v_cache + (size_t)ai * kv_layer_stride, impl_->d_pos, st);
                qsa_dec_attn_step(impl_->qdec, ai, impl_->d_cur, L.ix_q, L.ix_k, L.ix_qn, L.ix_kn, impl_->d_q_full,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride, impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_attn_mid, impl_->d_pos, eps, 1.0f / 16.0f, st);
            } else {
                if (qd) qsa_dec_history_step(impl_->qdec, ai, impl_->d_cur, L.ix_k, L.ix_kn, impl_->d_pos, eps, st);
                launch_gqa_decode_step(
                    impl_->d_q_full, impl_->d_k_cur, impl_->d_v_cur,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_attn_mid, impl_->d_pos, impl_->kv_rows, 1.0f / 16.0f, st);
            }
            if (eager) {
                const float *ck, *cq, *cs; const uint16_t* cl; qsa_dec_buffers(impl_->qdec, ai, &ck, &cq, &cs, &cl);
                impl_->cap_rows(ai, "x", impl_->d_cur, D * 4, pos, 1, impl_->cap_wide, st);
                impl_->cap_rows(ai, "kraw", ck, 128 * 4, pos, 1, impl_->cap_wide, st);
                if (use_qsa) { impl_->cap_rows(ai, "qi", cq, 512 * 4, pos, 1, impl_->cap_wide, st); impl_->cap_rows(ai, "sel", cl, 2051 * 2, pos, 1, impl_->cap_wide, st);
                               impl_->cap_rows(ai, "S", cs, (size_t)(impl_->max_ctx / 4) * 4, pos, 1, impl_->cap_narrow, st); }
                impl_->cap_rows(ai, "q", impl_->d_q_full, 8192 * 4, pos, 1, impl_->cap_narrow, st);
                impl_->cap_rows(ai, "attn", impl_->d_attn_mid, 4096 * 4, pos, 1, impl_->cap_narrow, st);
            }
            if (g_probe_on || mix_diag()) probe_copy(il, 39705, impl_->d_attn_mid, 4096, 1, st);
            launch_mul_sigmoid_fwht_128_h16(impl_->d_attn_mid, impl_->d_attn_gate, impl_->d_b_attn_mid_h, 4096, st);
            launch_gemm_q4h64_tile16_h16(L.attn_output, impl_->d_b_attn_mid_h, impl_->d_block_out, 1, D, 4096, 1.0f, st);
        }

        // (d)+(e) HC Attn Post-Combine + FFN 側 RMSNorm+WHT128 を 1 カーネルで
        probe_copy(il, 10240, impl_->d_block_out, D, 1, st);
        launch_hc_post_combine_rms_norm_wht128_f32(impl_->d_res_hc, impl_->d_block_out, nullptr, nullptr,
            impl_->d_lo_inj, L.hc_ffn_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, 260, eps, st);
        if (m1_hc_fuse && hc_m1_fused_ok()) { // HC down → SiLU+WHT → up+pre-mix → WHT を 1 カーネルで
            launch_hc_m1_fused(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_lo_inj, 260, 8192, 0.25f, L.hc_ffn_up, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, D, st);
        } else {
            launch_hc_down_silu_fwht_m1(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_lo_inj, impl_->d_b_lo_h, 260, 8192, 0.25f, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
        }

        probe_x(il, 15892, impl_->d_lo_inj, 260, 1, st);

        // (f) MoE + Shared Expert (補助 CUDA ストリームで同時並列実行 — CUDA Graph 内自動並列!)
        cudaEventRecord(impl_->ev_ffn_start, st);
        cudaStreamWaitEvent(impl_->aux_stream, impl_->ev_ffn_start, 0);

        // 補助ストリーム: Shared Expert (TileQ4H64_16!)
        launch_tile16_pair512(L.ffn_gate_shexp, L.ffn_up_shexp, impl_->d_b_cur_h, impl_->d_sh_gate, impl_->d_sh_up, 1, D, impl_->aux_stream);
        launch_silu_mul_fwht_128_h16(impl_->d_sh_gate, impl_->d_sh_up, impl_->d_b_sh_inter_h, 512, impl_->aux_stream);
        launch_gemm_q4h64_tile16_h16(L.ffn_down_shexp, impl_->d_b_sh_inter_h, impl_->d_sh_out, 1, D, 512, 1.0f, impl_->aux_stream);
        launch_gemv_f32(L.ffn_gate_inp_shexp, impl_->d_cur, impl_->d_sh_scalar, 1, D, impl_->aux_stream);
        cudaEventRecord(impl_->ev_shexp_done, impl_->aux_stream);

        // メインストリーム: Router + MoE (FP16 マジック定数 MoE!)
        launch_gemv_f32(L.ffn_gate_inp, impl_->d_cur, impl_->d_router_log, 256, D, st);
        if(impl_->step_pick && !impl_->routes) {
            auto& c=*impl_->lru;
            auto* state=c.resident(il)?nullptr:c.states+il;
            packed_step_router(impl_->d_router_log,impl_->d_top_ids,impl_->d_top_w,state,c.weights[il],impl_->step_pick==2,st,c.lite);
            if(state && impl_->step_pick==3) copy_step_lru(state,c.weights[il],st);
            else if(state && impl_->step_pick==1)
                fast_lru(state,c.weights[il],impl_->d_top_ids,8,true,st,nullptr,nullptr,nullptr);
        } else if(impl_->lru && impl_->lru->fast && !impl_->lru->resident(il) && !impl_->routes) {
            auto& c=*impl_->lru;
            fused_step_router(impl_->d_router_log,impl_->d_top_ids,impl_->d_top_w,c.states+il,st);
            fast_lru(c.states+il,c.weights[il],impl_->d_top_ids,8,true,st,nullptr,nullptr,nullptr);
        } else {
            launch_router_topk8(impl_->d_router_log, impl_->d_top_ids, impl_->d_top_w, 256, st);
            impl_->record_ids(il, impl_->d_top_ids, 1, st);
            impl_->cache_ids(il, impl_->d_top_ids, 1, st);
        }
        launch_moe_mixed_batched(
            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
            impl_->d_b_cur_h, impl_->d_top_ids, impl_->d_top_w,
            impl_->d_moe_inter, impl_->d_b_moe_inter_h, impl_->d_block_out, nullptr,
            L.moe_gu_is_q2h, L.moe_dn_is_q2h, 1, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);

        probe_copy(il, 12288, impl_->d_router_log, 256, 1, st); probe_copy(il, 12544, impl_->d_top_ids, 8, 1, st); probe_copy(il, 12552, impl_->d_block_out, D, 1, st); probe_copy(il, 14600, impl_->d_b_cur_h, D / 2, 1, st); probe_copy(il, 15624, impl_->d_top_w, 8, 1, st);
        cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
        probe_x(il, 16152, impl_->d_sh_out, D, 1, st); probe_x(il, 18200, impl_->d_sh_scalar, 1, 1, st);

        // (g) Shared Expert ゲート加算 + HC FFN Post-Combine + 次の層 (最終層の後は Head) の RMSNorm+WHT128 を 1 カーネルで。
        //     次の層に PLE がある時は PLE が残差を書き換えるので融合しない
        const bool last = (il + 1 == hdr_.n_layer);
        const bool next_has_ple = !last && layers_[il + 1].has_ple && layers_[il + 1].ple_key;
        if (!next_has_ple) {
            const float* next_norm = last ? impl_->hc_head_norm : layers_[il + 1].hc_attn_norm;
            launch_hc_post_combine_rms_norm_wht128_f32(impl_->d_res_hc, impl_->d_block_out, impl_->d_sh_out, impl_->d_sh_scalar,
                impl_->d_lo_inj, next_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, 260, eps, st);
            m1_attn_norm_done = true;
        } else {
            launch_shexp_gate_add(impl_->d_block_out, impl_->d_sh_out, impl_->d_sh_scalar, D, st);
            launch_hc_post_combine(impl_->d_res_hc, impl_->d_block_out, impl_->d_lo_inj + 256, hc, D, st);
        }
    }

    // 4. 最終 HC Head Mix + LM Head + GPU Sample (融合 WHT-128 + h16 パス!)
    if (!m1_attn_norm_done)
        launch_grouped_rms_norm_wht128_batched(impl_->d_res_hc, impl_->hc_head_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, eps, st);
    if (m1_hc_fuse && hc_m1_fused_ok()) { // HC down → SiLU+WHT → up+pre-mix → WHT を 1 カーネルで
        launch_hc_m1_fused(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_lo_inj, 256, 8192, 0.25f, impl_->hc_head_up, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, D, st);
    } else {
        launch_hc_down_silu_fwht_m1(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_lo_inj, impl_->d_b_lo_h, 256, 8192, 0.25f, st);
        launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
    }
    probe_copy((int)hdr_.n_layer, 0, impl_->d_cur, D, 1, st);
    probe_x((int)hdr_.n_layer, 2048, impl_->d_res_hc, hc * D, 1, st); probe_x((int)hdr_.n_layer, 10240, impl_->d_xn, hc * D, 1, st);
    launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_logits, 1, (int)hdr_.n_vocab, D, 1.0f, st);
    launch_sample_batched(impl_->d_logits, impl_->d_sample_params, impl_->d_recent_toks, impl_->d_argmax, 1, (int)hdr_.n_vocab, st);
    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->h_argmax, impl_->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, st));

    if (bridge) impl_->df2.inject_context_dpos(impl_->d_b_tap_feats, 1, impl_->d_pos, st);
    if (!eager) {
        CUDA_CHECK_VOID(cudaStreamEndCapture(st, &g_graph));
        CUDA_CHECK_VOID(cudaGraphInstantiate(&g_exec, g_graph, nullptr, nullptr, 0));
        if (!use_qsa && !bridge) impl_->graph_ready = true;
        CUDA_CHECK_VOID(cudaGraphLaunch(g_exec, st));
    }
    CUDA_CHECK_VOID(cudaStreamSynchronize(st));
    if (qd) impl_->qsa_len = pos + 1;
    impl_->write_ids(1, 1, st);
    return impl_->h_argmax[0];
}

void Pipe2Engine::set_sampling(float temp, float top_p, int top_k, float repeat_penalty, uint64_t seed) {
    impl_->sample_cfg.temp = temp;
    impl_->sample_cfg.top_p = top_p;
    impl_->sample_cfg.top_k = top_k;
    impl_->sample_cfg.repeat_penalty = repeat_penalty;
    if (seed == 0) {
        seed = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
    }
    impl_->sample_cfg.seed = seed ? seed : 1ULL;
}

void set_gdn_out_h16(__half* p);
extern bool g_moe_test_nofuse, g_moe_test_nodedup; extern int g_moe_test_gu, g_moe_test_dn;
void set_gu_dbg_normal(float* p); void set_gu_dbg_grouped(float* p);
int Pipe2Engine::moe_layer_info(int layer, int* flags) {
    if (layer < 0 || layer >= (int)hdr_.n_layer) return -1;
    const auto& L = layers_[layer];
    flags[0] = L.moe_gu_is_q2h; flags[1] = L.moe_dn_is_q2h; flags[2] = L.moe_dn_is_q4h;
    return 0;
}
int Pipe2Engine::moe_path_test(int layer, int M, const uint16_t* x_h16, const int32_t* ids, const float* w, int mode, float* inter, uint16_t* inter_h, float* out, float* gu) {
    if(impl_->lru) return -1;
    if (layer < 0 || layer >= (int)hdr_.n_layer || M < 1 || M > 8 || mode < 0 || mode > 8 || (mode >= 4 && M < 2)) return -1;
    const auto& L = layers_[layer];
    const int D = (int)hdr_.n_embd;
    cudaStream_t st = impl_->stream;
    cudaDeviceSynchronize();
    __half* dx; int32_t* did; float* dw; float* dint; __half* dinth; float* dout; int32_t* dscr;
    cudaMalloc(&dx, (size_t)M * D * 2); cudaMalloc(&did, M * 8 * 4); cudaMalloc(&dw, M * 8 * 4);
    cudaMalloc(&dint, (size_t)M * 8 * 512 * 4); cudaMalloc(&dinth, (size_t)M * 8 * 512 * 2); cudaMalloc(&dout, (size_t)M * D * 4); cudaMalloc(&dscr, 72000 * 4);
    cudaMemcpy(dx, x_h16, (size_t)M * D * 2, cudaMemcpyHostToDevice); cudaMemcpy(did, ids, M * 8 * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, w, M * 8 * 4, cudaMemcpyHostToDevice);
    cudaMemset(dint, 0, (size_t)M * 8 * 512 * 4); cudaMemset(dinth, 0, (size_t)M * 8 * 512 * 2); cudaMemset(dout, 0, (size_t)M * D * 4);
    auto run = [&](int m0, int mm, bool dedup) {
        launch_moe_mixed_batched(L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, dx + (size_t)m0 * D, did + m0 * 8, dw + m0 * 8,
            dint + (size_t)m0 * 8 * 512, dinth + (size_t)m0 * 8 * 512, dout + (size_t)m0 * D, dedup ? dscr : nullptr,
            L.moe_gu_is_q2h, L.moe_dn_is_q2h, mm, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h); };
    float* dgu = nullptr;
    if (gu) { cudaMalloc(&dgu, (size_t)M * 8 * 512 * 2 * 4); cudaMemset(dgu, 0, (size_t)M * 8 * 512 * 2 * 4); set_gu_dbg_normal(dgu); set_gu_dbg_grouped(dgu); }
    g_moe_test_nofuse = (mode == 1); g_moe_test_nodedup = (mode == 3);
    static const int GU[9] = {0, 0, 0, 0, 1, 0, 0, 1, 2}, DN[9] = {0, 0, 0, 0, 1, 0, 1, 0, 0};
    g_moe_test_gu = GU[mode]; g_moe_test_dn = DN[mode];
    if (mode <= 1) for (int m = 0; m < M; ++m) run(m, 1, false);
    else run(0, M, true);
    cudaStreamSynchronize(st);
    g_moe_test_nofuse = false; g_moe_test_nodedup = false; g_moe_test_gu = 0; g_moe_test_dn = 0;
    if (gu) { set_gu_dbg_normal(nullptr); set_gu_dbg_grouped(nullptr); cudaMemcpy(gu, dgu, (size_t)M * 8 * 512 * 2 * 4, cudaMemcpyDeviceToHost); cudaFree(dgu); }
    int err = cudaGetLastError() != cudaSuccess;
    if (inter) cudaMemcpy(inter, dint, (size_t)M * 8 * 512 * 4, cudaMemcpyDeviceToHost);
    if (inter_h) cudaMemcpy(inter_h, dinth, (size_t)M * 8 * 512 * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(out, dout, (size_t)M * D * 4, cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(did); cudaFree(dw); cudaFree(dint); cudaFree(dinth); cudaFree(dout); cudaFree(dscr);
    return err ? -2 : 0;
}

// 診断: 層ごとの中間値の採取 (on=1 で確保・消去して有効化、0 で無効)。戻り値 = 1 行 1 層あたりの float 数
int Pipe2Engine::probe_set(int on) {
    if (!on) { g_probe_on = false; return PROBE_STRIDE; }
    const size_t n = (size_t)(hdr_.n_layer + 1) * 8 * PROBE_STRIDE * sizeof(float);
    if (!g_probe && cudaMalloc(&g_probe, n) != cudaSuccess) { g_probe = nullptr; return -1; }
    if (cudaMemset(g_probe, 0, n) != cudaSuccess) return -1;
    g_probe_on = true; return PROBE_STRIDE;
}
// 診断: 採取値の行 row を [n_layer+1][PROBE_STRIDE] で読む
int Pipe2Engine::probe_read(int row, float* out) {
    if (!g_probe || row < 0 || row >= 8 || !out) return -1;
    cudaStreamSynchronize(impl_->stream);
    for (uint32_t il = 0; il <= hdr_.n_layer; ++il)
        if (cudaMemcpy(out + (size_t)il * PROBE_STRIDE, g_probe + ((size_t)il * 8 + row) * PROBE_STRIDE, (size_t)PROBE_STRIDE * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    return (int)hdr_.n_layer + 1;
}
// 診断: 逐次の状態を読む。what 0 = GDN conv、1 = GDN SSM、2 = PLE conv、3 = K キャッシュ、4 = V キャッシュ。戻り値 = バイト数 (cap が足りなければ読まない)
// Diagnostic only: replace the committed prefix of one attention layer.
int Pipe2Engine::diag_kv(int value, int layer, int count, const void* data, long long bytes) {
    const char* enable = std::getenv("PIPE2_DIAG_KV");
    if (!enable || std::strcmp(enable,"1") || !data || !impl_ || probe_pos() < 0 ||
        !g_probe || (value != 0 && value != 1) || layer < 0 || layer >= (int)impl_->n_attn ||
        count <= 0 || count > impl_->kv_rows || count != (int)impl_->tok_history.size() ||
        bytes != (long long)count * 8 * sizeof(BlockQ4H64)) return -1;
    auto* dst = value ? impl_->d_v_cache : impl_->d_k_cache;
    if (!dst || cudaStreamSynchronize(impl_->stream) != cudaSuccess) return -2;
    return cudaMemcpy(dst + (size_t)layer * impl_->kv_rows * 8, data, (size_t)bytes,
                      cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -3;
}

long long Pipe2Engine::probe_state(int what, void* out, long long cap) {
    const void* src = nullptr; size_t n = 0;
    if (what == 0) { src = impl_->d_conv_states; n = (size_t)impl_->n_gdn * 8192 * 3 * 4; }
    if (what == 1) { src = impl_->d_ssm_states; n = (size_t)impl_->n_gdn * 32 * 128 * 128 * 4; }
    if (what == 2) { src = impl_->d_ple_conv_st; n = 8192 * 9 * 4; }
    if (what == 3 || what == 4) { src = what == 3 ? (const void*)impl_->d_k_cache : (const void*)impl_->d_v_cache; n = (size_t)impl_->n_attn * impl_->kv_rows * 2 * 4 * sizeof(BlockQ4H64); }
    if (!src) return -1;
    if (!out || cap < (long long)n) return (long long)n;
    cudaStreamSynchronize(impl_->stream);
    return cudaMemcpy(out, src, n, cudaMemcpyDeviceToHost) == cudaSuccess ? (long long)n : -1;
}

void Pipe2Engine::copy_logits(float* dst, int n) {
    CUDA_CHECK_VOID(cudaMemcpy(dst, impl_->d_logits, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
}


static bool hc_fuseup_side(int side) { // PIPE2_HC_FUSEUP=1: 両方, 2: attn 側だけ, 3: ffn 側だけ (切り分け用)
    static const int v = std::getenv("PIPE2_HC_FUSEUP") ? atoi(std::getenv("PIPE2_HC_FUSEUP")) : 0;
    return v == 1 || (v == 2 && side == 0) || (v == 3 && side == 1);
}
int32_t Pipe2Engine::prefill(const int32_t* token_ids, int n_tokens, int start_pos) {
    if (n_tokens <= 0) return 0;
    if(!fit_kv((long long)start_pos+n_tokens,start_pos==0)) return -1;
    if (n_tokens == 1 && !impl_->df2.is_loaded()) return step(token_ids[0], start_pos);
    if (impl_->qdec) {
        if (!impl_->qsa_can_start(start_pos, n_tokens)) return -1;
        impl_->qsa_len = -1;   // 全部の行の更新が終わるまで欠落扱い
        cudaGetLastError();
    }

    cudaStream_t st = impl_->stream;
    const int D = (int)hdr_.n_embd; // 2048
    const int hc = (int)hdr_.hc_mult; // 4
    const float eps = hdr_.rms_eps;

    int max_chunk = Impl::MAX_M;
    if (const char* mc_env = getenv("PIPE2_MAX_CHUNK")) {
        int v = atoi(mc_env);
        if (v >= 16 && v <= Impl::MAX_M) max_chunk = v;
    }
    const bool pf_prof = (getenv("PIPE2_PF_PROF") != nullptr);
    bool pf_printed = false;

    // 履歴を先に確定させておき、チャンク k+1 の CPU PLE4 gather をバックグラウンドスレッドで完全並列化!
    const int hist_base0 = (int)impl_->tok_history.size();
    impl_->tok_history.reserve(hist_base0 + n_tokens);
    for (int i = 0; i < n_tokens; ++i) impl_->tok_history.push_back(token_ids[i]);

    constexpr size_t BM = Impl::MAX_M;
    auto prepare_chunk = [&](int c_off, int c_M, int buf_idx) {
        float* emb_base = impl_->h_b_emb + (size_t)buf_idx * BM * D;
        float* ple_base = impl_->h_b_ple + (size_t)buf_idx * BM * D;
        #pragma omp parallel for schedule(static) if(c_M >= 8)
        for (int m = 0; m < c_M; ++m) {
            int32_t tid = token_ids[c_off + m];
            float* emb_dst = emb_base + (size_t)m * D;
            if (impl_->h_tok_embd) {
                const uint16_t* row = impl_->h_tok_embd + (size_t)tid * D;
                for (int i = 0; i < D; ++i) emb_dst[i] = bf16_to_f32(row[i]);
            } else {
                memset(emb_dst, 0, D * sizeof(float));
            }
            float* ple_dst = ple_base + (size_t)m * D;
            if (impl_->h_ple4) {
                int32_t ctx_tok[3];
                ctx_tok[0] = tid;
                bool cut = false;
                for (int s = 1; s < 3; ++s) {
                    int idx_h = hist_base0 + c_off + m - s;
                    int32_t t = (cut || idx_h < 0) ? (int32_t)hdr_.ple_eos_id : impl_->tok_history[idx_h];
                    if (t == (int32_t)hdr_.ple_eos_id) cut = true;
                    ctx_tok[s] = cut ? (int32_t)hdr_.ple_eos_id : t;
                }
                for (int n = 2; n <= 3; ++n) {
                    uint64_t mixed = (uint64_t)(int64_t)ctx_tok[0] * hdr_.ple_multipliers[0];
                    for (int j = 1; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx_tok[j] * hdr_.ple_multipliers[j];
                    int base = (n - 2) * 8;
                    for (int g = 0; g < 8; ++g) {
                        int h_i = base + g;
                        uint64_t row_idx = (mixed % hdr_.ple_head_vocab_sizes[h_i]) + hdr_.ple_head_offsets[h_i];
                        const uint8_t* rp = impl_->h_ple4 + row_idx * 72;
                        float* dst = ple_dst + h_i * 128;
                        for (int b = 0; b < 4; ++b) {
                            const uint8_t* bp = rp + b * 18;
                            uint16_t d16; memcpy(&d16, bp, 2);
                            float d = fp16_to_f32(d16);
                            for (int k = 0; k < 16; ++k) {
                                uint8_t v = bp[2 + k];
                                dst[b * 32 + k]      = (float)((int)(v & 0x0F) - 8) * d;
                                dst[b * 32 + k + 16] = (float)((int)(v >> 4)   - 8) * d;
                            }
                        }
                    }
                }
            } else {
                memset(ple_dst, 0, D * sizeof(float));
            }
        }
    };

    cudaEvent_t ev_h2d[2];
    cudaEventCreateWithFlags(&ev_h2d[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_h2d[1], cudaEventDisableTiming);
    bool ev_recorded[2] = {false, false};

    int offset = 0;
    int cur_buf = 0;
    prepare_chunk(0, std::min(max_chunk, n_tokens), 0);

    while (offset < n_tokens) {
        int M = std::min(max_chunk, n_tokens - offset);
        int cur_start = start_pos + offset;
        const bool do_p = pf_prof && !pf_printed && (M >= 64) && (offset > 0 || (n_tokens - offset) <= max_chunk);
        double t_host = 0, t_hc = 0, t_gdn_p = 0, t_gdn_c = 0, t_attn = 0, t_moe = 0, t_sh = 0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        };
        if (do_p) cudaStreamSynchronize(st);
        double t0_h = do_p ? now_ms() : 0.0;

        // H2D: 1 回コピー + GPU 内 4-stream ブロードキャスト
        const float* emb_src = impl_->h_b_emb + (size_t)cur_buf * BM * D;
        const float* ple_src = impl_->h_b_ple + (size_t)cur_buf * BM * D;
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_cur, emb_src, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice, st));
        launch_broadcast_emb_to_hc(impl_->d_b_cur, impl_->d_b_res_hc, M, hc, D, st);
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_ple_emb, ple_src, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice, st));
        cudaEventRecord(ev_h2d[cur_buf], st);
        ev_recorded[cur_buf] = true;
        if (do_p) { cudaStreamSynchronize(st); t_host = now_ms() - t0_h; }

        // 次チャンクがあれば、GPU 40層実行の裏でバックグラウンドスレッドが次チャンクの PLE4 を先読み!
        int next_off = offset + M;
        int next_buf = 1 - cur_buf;
        std::thread next_thr;
        if (next_off < n_tokens) {
            int next_M = std::min(max_chunk, n_tokens - next_off);
            next_thr = std::thread([&, next_off, next_M, next_buf]() {
                if (ev_recorded[next_buf]) cudaEventSynchronize(ev_h2d[next_buf]);
                prepare_chunk(next_off, next_M, next_buf);
            });
        }

        // 2. 全層 Batched フォワード (DFlash2 の 2048 リングバッファに残る末尾 2048 トークンだけ tap 抽出!)
        const bool want_df2 = impl_->df2.is_loaded() && ((offset + M) > (n_tokens - 2048));
        const auto& df2_hdr = impl_->df2.header();
        auto is_tap_layer = [&](uint32_t layer_idx) -> bool {
            if (!want_df2) return false;
            for (uint32_t ti = 0; ti < df2_hdr.n_taps; ++ti) {
                if (layer_idx == df2_hdr.target_layers[ti]) return true;
            }
            return false;
        };
        // 診断用チェックサム (PIPE2_DBG_CHK)
        static const bool dbg_chk2 = (std::getenv("PIPE2_DBG_CHK") != nullptr);
        // PIPE2_DBG_CHK: 各段のトークン(行)ごとのハッシュを pipe2_dbg_rows.bin に追記 (実行間の比較用)
        auto dbg_sum = [&](const char* tag, uint32_t layer, const void* p, size_t n, bool h16) {
            if (!dbg_chk2) return;
            cudaStreamSynchronize(st);
            cudaDeviceSynchronize();
            size_t bytes = n * (h16 ? 2 : 4), row = bytes / (size_t)M;
            std::vector<uint8_t> h(bytes); cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
            std::vector<uint64_t> hs(M);
            for (int m = 0; m < (int)M; ++m) { uint64_t x = 1469598103934665603ull; const uint8_t* q = h.data() + m * row; for (size_t i = 0; i < row; ++i) x = (x ^ q[i]) * 1099511628211ull; hs[m] = x; }
            static FILE* fr = fopen("pipe2_dbg_rows.bin", "wb");
            char t[16] = {0}; strncpy(t, tag, 15); int32_t hd[2] = {(int32_t)layer, (int32_t)M};
            fwrite(hd, 4, 2, fr); fwrite(t, 1, 16, fr); fwrite(hs.data(), 8, M, fr); fflush(fr);
        };
        // 診断用 (PIPE2_LTRACE=ファイル): 各チャンクの最後の行 (= 一括 prefill の最後のトークン) だけを層ごとに保存する。
        // 記録: int32 層, int32 offset, int32 M, int32 要素数, char tag[16], float 値[要素数]。同期が入るので速度測定には付けない。
        static FILE* ltr = std::getenv("PIPE2_LTRACE") ? fopen(std::getenv("PIPE2_LTRACE"), "wb") : nullptr;
        auto ltrace = [&](const char* tag, uint32_t layer, const void* p, size_t row_elems, int kind) {   // kind: 0 float, 1 half, 2 int32
            if (!ltr) return;
            cudaStreamSynchronize(st); cudaDeviceSynchronize();
            const size_t es = kind == 1 ? 2 : 4; std::vector<uint8_t> h(row_elems * es);
            cudaMemcpy(h.data(), (const uint8_t*)p + (size_t)(M - 1) * row_elems * es, h.size(), cudaMemcpyDeviceToHost);
            std::vector<float> v(row_elems);
            for (size_t i = 0; i < row_elems; ++i)
                v[i] = kind == 0 ? ((const float*)h.data())[i] : kind == 1 ? __half2float(((const __half*)h.data())[i]) : (float)((const int32_t*)h.data())[i];
            char t[16] = {0}; strncpy(t, tag, 15); int32_t hd[4] = {(int32_t)layer, (int32_t)offset, (int32_t)M, (int32_t)row_elems};
            fwrite(hd, 4, 4, ltr); fwrite(t, 1, 16, ltr); fwrite(v.data(), 4, row_elems, ltr); fflush(ltr);
        };
        bool attn_rms_done = false;
        static const bool hc16 = (std::getenv("PIPE2_HC_FP32") == nullptr);
        for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            const auto& L = layers_[il];

            if (want_df2) {
                for (uint32_t ti = 0; ti < df2_hdr.n_taps; ++ti) {
                    if (il == df2_hdr.target_layers[ti]) {
                        if (!df2_tap_block_input()) launch_hc_stream_mean_batched(impl_->d_b_res_hc, impl_->d_b_tap_feats, M, hc, D, (int)ti, (int)df2_hdr.n_taps, st);
                    }
                }
            }

            if (L.has_ple && L.ple_key) {
                launch_fwht_128_h16(impl_->d_b_ple_emb, impl_->d_b_ple_emb_h, M, D, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.ple_key,   impl_->d_w_fp16_scratch, impl_->d_b_ple_emb_h, impl_->d_b_ple_key, M, 8192, D, 1.0f, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.ple_value, impl_->d_w_fp16_scratch, impl_->d_b_ple_emb_h, impl_->d_b_ple_val, M, D,    D, 1.0f, st);
                static const bool ple_batch = !(std::getenv("PIPE2_PLE_BATCH") && atoi(std::getenv("PIPE2_PLE_BATCH")) == 0);
                if (ple_batch && launch_ple_batched(impl_->d_b_ple_key, impl_->d_b_ple_val, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                        (const __nv_bfloat16*)L.ple_conv1d, impl_->d_ple_conv_st, impl_->d_b_res_hc, M, eps, st)) {
                } else for (int m = 0; m < M; ++m) {
                    launch_ple_fused_step(
                        impl_->d_b_ple_key + (size_t)m * 8192, impl_->d_b_ple_val + (size_t)m * D,
                        L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                        (const __nv_bfloat16*)L.ple_conv1d, impl_->d_ple_conv_st,
                        impl_->d_b_res_hc + (size_t)m * 8192, eps, st);
                }
            }

            // HC Attn Pre-Mix (M>=32 は FP16 xn/gate + 融合 PreMix+WHT128! M>=64 は down/up とも CUBLAS_COMPUTE_16F!)
            double ts = do_p ? now_ms() : 0.0;
            const bool proj_h16 = (M >= 64 && hc16);
            const bool nowht = proj_h16 && hc_nowht_on() && !hc_noxn_on(); // PIPE2_HC_NOWHT: WHT を down_inject の重み側へ
            if (M >= 32 && hc16) {
                if (!attn_rms_done) {
                    launch_grouped_rms_norm_wht128_h16_batched(impl_->d_b_res_hc, L.hc_attn_norm, reinterpret_cast<__half*>(impl_->d_b_xn), nowht ? nullptr : impl_->d_b_xn_h, M, hc, D, eps, st);
                }
                attn_rms_done = false;
                if (nowht) {
                    launch_gemm_q4h64_tc_h16_kwht(impl_->cublas_h, L.hc_attn_down_inject, impl_->d_w_fp16_scratch, reinterpret_cast<const __half*>(impl_->d_b_xn), reinterpret_cast<__half*>(impl_->d_b_lo_inj), M, 260, 8192, 0.25f, st);
                } else if (proj_h16) {
                    launch_gemm_q4h64_tc_h16(impl_->cublas_h, L.hc_attn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, reinterpret_cast<__half*>(impl_->d_b_lo_inj), M, 260, 8192, 0.25f, st);
                } else {
                    launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_attn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
                }
                launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st, proj_h16);
                if (std::getenv("PIPE2_HC_FUSECHK") && M == atoi(std::getenv("PIPE2_HC_FUSECHK")) && proj_h16) { // 試験: 元の版と融合版の出力を直接比べる (1 回だけ)
                    static bool done = false;
                    if (!done) { done = true;
                        const size_t n = (size_t)M * D;
                        float* f2; __half* h2; cudaMalloc(&f2, n * 4); cudaMalloc(&h2, n * 2);
                        launch_gemm_q4h64_tc_h16(impl_->cublas_h, L.hc_attn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, reinterpret_cast<__half*>(impl_->d_b_gate_hc), M, 8192, 256, 1.0f, st);
                        launch_hc_pre_mix_wht128_h16_batched(reinterpret_cast<const __half*>(impl_->d_b_xn), reinterpret_cast<const __half*>(impl_->d_b_gate_hc), impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st);
                        launch_hc_up_pre_mix_fused(L.hc_attn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, reinterpret_cast<const __half*>(impl_->d_b_xn), f2, h2, M, D, st);
                        std::vector<float> a(n), b(n); cudaStreamSynchronize(st);
                        cudaMemcpy(a.data(), impl_->d_b_cur, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), f2, n * 4, cudaMemcpyDeviceToHost);
                        double se = 0, sr = 0, mx = 0; size_t imx = 0;
                        for (size_t i = 0; i < n; ++i) { double d = (double)b[i] - a[i]; se += d * d; sr += (double)a[i] * a[i]; if (std::fabs(d) > mx) { mx = std::fabs(d); imx = i; } }
                        fprintf(stderr, "[FUSECHK] layer %d mixed rel-RMS %.5f max %.4g at m=%zu d=%zu (old %.4g new %.4g)\n", il, std::sqrt(se / sr), mx, imx / D, imx % D, a[imx], b[imx]);
                        // gate 単体: cuBLAS の gate と、FP32 で計算した参照 (CPU、先頭 4 トークン) を比べる
                        std::vector<__half> gh((size_t)M * 8192), wf((size_t)8192 * 256), lo((size_t)M * 256);
                        cudaMemcpy(gh.data(), impl_->d_b_gate_hc, gh.size() * 2, cudaMemcpyDeviceToHost);
                        cudaMemcpy(wf.data(), impl_->d_w_fp16_scratch, wf.size() * 2, cudaMemcpyDeviceToHost);
                        cudaMemcpy(lo.data(), impl_->d_b_lo_h, lo.size() * 2, cudaMemcpyDeviceToHost);
                        double ge = 0, gr = 0;
                        for (int m = 0; m < std::min(M, 4); ++m) for (int nn = 0; nn < 8192; ++nn) { double r = 0; for (int k = 0; k < 256; ++k) r += (double)__half2float(wf[(size_t)nn * 256 + k]) * __half2float(lo[(size_t)m * 256 + k]);
                            double d = __half2float(gh[(size_t)m * 8192 + nn]) - r; ge += d * d; gr += r * r; }
                        fprintf(stderr, "[FUSECHK] cuBLAS gate vs fp64 ref rel-RMS %.5f\n", std::sqrt(ge / gr));
                        cudaFree(f2); cudaFree(h2);
                    }
                }
                if (hc_fuseup_on() && hc_fuseup_side(0) && proj_h16 && !hc_noxn_on())
                    launch_hc_up_pre_mix_fused(L.hc_attn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, reinterpret_cast<const __half*>(impl_->d_b_xn), impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
                else {
                launch_gemm_q4h64_tc_h16(impl_->cublas_h, L.hc_attn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, reinterpret_cast<__half*>(impl_->d_b_gate_hc), M, 8192, 256, 1.0f, st);
                if (hc_noxn_on() && proj_h16) launch_hc_pre_mix_wht128_h16_from_wht(impl_->d_b_xn_h, reinterpret_cast<const __half*>(impl_->d_b_gate_hc), impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st);
                else launch_hc_pre_mix_wht128_h16_batched(reinterpret_cast<const __half*>(impl_->d_b_xn), reinterpret_cast<const __half*>(impl_->d_b_gate_hc), impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st); }
            } else if (M >= 32) {
                launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_attn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_attn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
                launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_attn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, impl_->d_b_gate_hc, M, 8192, 256, 1.0f, st);
                launch_hc_pre_mix_wht128_batched(impl_->d_b_xn, impl_->d_b_gate_hc, impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st);
            } else {
                launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_attn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_attn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
                launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
                launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
            }
            if (do_p) { cudaStreamSynchronize(st); t_hc += now_ms() - ts; ts = now_ms(); }
            if (want_df2 && df2_tap_block_input()) {
                const auto& dh = impl_->df2.header();
                for (uint32_t ti = 0; ti < dh.n_taps; ++ti)
                    if ((int)il == (int)dh.target_layers[ti] + df2_tap_shift()) launch_tap_copy_batched(impl_->d_b_cur, impl_->d_b_tap_feats, M, D, (int)ti, (int)dh.n_taps, st);
            }

            // Token Mixer (M>=32 は aux_stream で小 GEMM を並行実行! M>=64 は主要射影も FP16 出力+CUBLAS_COMPUTE_16F!)
            cudaStream_t aux = impl_->single_blas ? st : impl_->aux_stream;
            cublasHandle_t projection_blas = impl_->single_blas ? impl_->cublas_h : impl_->cublas_aux;
            static const bool no_par = (std::getenv("PIPE2_NO_PAR") != nullptr); // 診断用: 2 本目のストリームを使わない
            const bool use_par = (!no_par && M >= 32 && aux && projection_blas && impl_->d_w_fp16_scratch_aux);
            dbg_sum("mix_in_h", il, impl_->d_b_cur_h, (size_t)M * D, true);
            dbg_sum("res_beg", il, impl_->d_b_res_hc, (size_t)M * hc * D, false);
            ltrace("res_in", il, impl_->d_b_res_hc, (size_t)hc * D, 0);
            if (L.is_recr) {
                int gi = impl_->layer_to_gdn[il];
                if (use_par) {
                    cudaEventRecord(impl_->ev_ffn_start, st);
                    cudaStreamWaitEvent(aux, impl_->ev_ffn_start, 0);
                    launch_gemm_bf16_batched((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_b_cur, impl_->d_b_ba, M, 64, D, aux);
                    cudaEventRecord(impl_->ev_shexp_done, aux);
                    if (proj_h16) {
                        launch_gemm_q4h64_tile16_tc_h16(impl_->cublas_h, L.attn_qkv_gate, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, reinterpret_cast<__half*>(impl_->d_b_qkvz), M, 12288, D, 1.0f, st);
                    } else {
                        launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_qkv_gate, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_qkvz, M, 12288, D, 1.0f, st);
                    }
                    cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
                } else {
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_qkv_gate, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_qkvz, M, 12288, D, 1.0f, st);
                    launch_gemm_bf16_batched((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_b_cur, impl_->d_b_ba, M, 64, D, st);
                }
                if (do_p) { cudaStreamSynchronize(st); t_gdn_p += now_ms() - ts; ts = now_ms(); }
                static const bool gdn_fuse_out = [] { const char* e = std::getenv("PIPE2_GDN_FUSE_OUT"); return e && atoi(e) == 1; }();   // 試作 (2026-12-13、既定オフ)
                static const bool gdn_old_env = (std::getenv("PIPE2_GDN_OLD") != nullptr);
                const bool fo = gdn_fuse_out && M >= 32 && !gdn_old_env;   // 旧経路 (PIPE2_GDN_OLD) は融合しない
                if (fo) set_gdn_out_h16(impl_->d_b_attn_mid_h);
                launch_gdn_batched_step(
                    impl_->d_b_qkvz, impl_->d_b_ba, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_conv_states + (size_t)gi * 8192 * 3,
                    impl_->d_ssm_states  + (size_t)gi * 32 * 128 * 128,
                    impl_->d_b_qkv_conv, impl_->d_b_attn_mid, M, eps, st, impl_->d_w_fp16_scratch, use_par && proj_h16);
                if (fo) set_gdn_out_h16(nullptr);
                if (impl_->d_wy_guard) {   // PIPE2_WY_GUARD=1: ガードが書き換わっていないか (同期するので遅い。確認用)。CUDA エラーは合格にしない
                    static std::vector<uint8_t> gh((size_t)4 << 20);
                    static long long ncheck = 0, nbad = 0, nerr = 0;
                    cudaError_t e1 = cudaStreamSynchronize(st);
                    cudaError_t e2 = (e1 == cudaSuccess) ? cudaMemcpy(gh.data(), impl_->d_wy_guard, gh.size(), cudaMemcpyDeviceToHost) : e1;
                    ++ncheck;
                    if (e2 != cudaSuccess) { ++nerr; fprintf(stderr, "[Pipe2] ★ WY ガード検査エラー: 層 %u M=%d %s\n", il, M, cudaGetErrorString(e2)); }
                    else {
                        size_t bad = 0; for (uint8_t v : gh) bad += (v != 0xA5);
                        if (bad) { ++nbad; fprintf(stderr, "[Pipe2] ★ WY ガード破壊: 層 %u M=%d で %zu バイト\n", il, M, bad); cudaMemset(impl_->d_wy_guard, 0xA5, gh.size()); }
                    }
                    if (ncheck % 30 == 0) { printf("[Pipe2] WY ガード確認 %lld 回、破壊 %lld 回、検査エラー %lld 回 (最後 M=%d)\n", ncheck, nbad, nerr, M); fflush(stdout); }
                }
                dbg_sum("qkvz", il, impl_->d_b_qkvz, (size_t)M * 12288, use_par && proj_h16);
                dbg_sum("ba", il, impl_->d_b_ba, (size_t)M * 64, false);
                dbg_sum("gdn_mid", il, impl_->d_b_attn_mid, (size_t)M * 4096, false);
                if (do_p) { cudaStreamSynchronize(st); t_gdn_c += now_ms() - ts; ts = now_ms(); }
                if (!fo) launch_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_mid_h, M, 4096, st);
                if (proj_h16) {
                    launch_gemm_q4h64_tile16_tc_h16(impl_->cublas_h, L.ssm_out, impl_->d_w_fp16_scratch, impl_->d_b_attn_mid_h, reinterpret_cast<__half*>(impl_->d_b_block_out), M, D, 4096, 1.0f, st);
                } else {
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.ssm_out, impl_->d_w_fp16_scratch, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
                }
                if (do_p) { cudaStreamSynchronize(st); t_gdn_p += now_ms() - ts; ts = now_ms(); }
            } else {
                int ai = impl_->layer_to_attn[il];
                const bool shared = try_nvf4_qkv(L.attn_q, L.attn_k, L.attn_v, impl_->d_b_cur_h,
                    impl_->d_b_q_full, impl_->d_b_k_cur, impl_->d_b_v_cur, M, D,
                    impl_->d_w_fp16_scratch, impl_->w_fp16_scratch_bytes,
                    st, aux, use_par, impl_->ev_ffn_start, impl_->ev_shexp_done);
                if (!shared && use_par) {
                    cudaEventRecord(impl_->ev_ffn_start, st);
                    cudaStreamWaitEvent(aux, impl_->ev_ffn_start, 0);
                    launch_gemm_q4h64_tile16_tc(projection_blas, L.attn_k, impl_->d_w_fp16_scratch_aux, impl_->d_b_cur_h, impl_->d_b_k_cur, M, 512, D, 1.0f, aux);
                    launch_gemm_q4h64_tile16_tc(projection_blas, L.attn_v, impl_->d_w_fp16_scratch_aux, impl_->d_b_cur_h, impl_->d_b_v_cur, M, 512, D, 1.0f, aux);
                    cudaEventRecord(impl_->ev_shexp_done, aux);
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_q, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_q_full, M, 8192, D, 1.0f, st);
                    cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
                } else if (!shared) {
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_q, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_q_full, M, 8192, D, 1.0f, st);
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_k, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_k_cur,  M,  512, D, 1.0f, st);
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_v, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_v_cur,  M,  512, D, 1.0f, st);
                }
                if (qsa_ix_on()) qsa_indexer_prefill(impl_->cublas_h, ai, L.ix_q, L.ix_k, L.ix_qn, L.ix_kn, impl_->d_b_cur, M, cur_start, impl_->max_ctx, hdr_.rope_freq_base, eps, st, qsa_union_on() ? impl_->d_b_union : nullptr, impl_->qdec);
                if (impl_->cap_on) {   // 次の起動で作業領域が上書きされる前に保存する
                    const float *ck, *cq; const uint16_t* cl; bool ready; qsa_ix_buffers(&ck, &cq, &cl, &ready);
                    impl_->cap_rows(ai, "x", impl_->d_b_cur, D * 4, cur_start, M, impl_->cap_wide, st);
                    impl_->cap_rows(ai, "kraw", ck, 128 * 4, cur_start, M, impl_->cap_wide, st);
                    if (ready) { impl_->cap_rows(ai, "qi", cq, 512 * 4, cur_start, M, impl_->cap_wide, st); impl_->cap_rows(ai, "sel", cl, 2051 * 2, cur_start, M, impl_->cap_wide, st); }
                }
                size_t kv_layer_stride = (size_t)impl_->kv_rows * 2 * 4;
                launch_full_attn_prefill_tc(
                    impl_->cublas_h, impl_->d_w_fp16_scratch,
                    impl_->d_b_q_full, impl_->d_b_k_cur, impl_->d_b_v_cur, impl_->d_b_attn_gate,
                    L.attn_q_norm, L.attn_k_norm,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_b_attn_mid, M, cur_start, hdr_.rope_freq_base, eps, st);
                if (impl_->cap_on) {
                    impl_->cap_rows(ai, "q", impl_->d_b_q_full, 8192 * 4, cur_start, M, impl_->cap_narrow, st);
                    impl_->cap_rows(ai, "attn", impl_->d_b_attn_mid, 4096 * 4, cur_start, M, impl_->cap_narrow, st);
                }
                launch_mul_sigmoid_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_gate, impl_->d_b_attn_mid_h, M * 4096, st);
                if (proj_h16) {
                    launch_gemm_q4h64_tile16_tc_h16(impl_->cublas_h, L.attn_output, impl_->d_w_fp16_scratch, impl_->d_b_attn_mid_h, reinterpret_cast<__half*>(impl_->d_b_block_out), M, D, 4096, 1.0f, st);
                } else {
                    launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.attn_output, impl_->d_w_fp16_scratch, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
                }
                if (do_p) { cudaStreamSynchronize(st); t_attn += now_ms() - ts; ts = now_ms(); }
                dbg_sum("q", il, impl_->d_b_q_full, (size_t)M * 8192, false);
                dbg_sum("k", il, impl_->d_b_k_cur, (size_t)M * 512, false);
                dbg_sum("v", il, impl_->d_b_v_cur, (size_t)M * 512, false);
                dbg_sum("attn_mid", il, impl_->d_b_attn_mid, (size_t)M * 4096, false);
                dbg_sum("attn_mid_h", il, impl_->d_b_attn_mid_h, (size_t)M * 4096, true);
                dbg_sum("blk_attn", il, impl_->d_b_block_out, (size_t)M * D, proj_h16);
            }
            ltrace("mix_out", il, impl_->d_b_block_out, D, proj_h16 ? 1 : 0);   // Attention / GDN の出力 (M >= 64 は FP16)

            // HC Post-Combine + FFN Pre-Mix (M>=32 は Post-Combine + RMSNorm + WHT128 を超融合!)
            if (M >= 32 && hc16) {
                launch_hc_post_combine_rms_norm_wht128_h16_batched(
                    impl_->d_b_res_hc, impl_->d_b_block_out, proj_h16, impl_->d_b_lo_inj, proj_h16, L.hc_ffn_norm,
                    reinterpret_cast<__half*>(impl_->d_b_xn), nowht ? nullptr : impl_->d_b_xn_h, M, hc, D, 260, eps, st);
                if (nowht) {
                    launch_gemm_q4h64_tc_h16_kwht(impl_->cublas_h, L.hc_ffn_down_inject, impl_->d_w_fp16_scratch, reinterpret_cast<const __half*>(impl_->d_b_xn), reinterpret_cast<__half*>(impl_->d_b_lo_inj), M, 260, 8192, 0.25f, st);
                } else if (proj_h16) {
                    launch_gemm_q4h64_tc_h16(impl_->cublas_h, L.hc_ffn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, reinterpret_cast<__half*>(impl_->d_b_lo_inj), M, 260, 8192, 0.25f, st);
                } else {
                    launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_ffn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
                }
                launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st, proj_h16);
                if (hc_fuseup_on() && hc_fuseup_side(1) && proj_h16 && !hc_noxn_on())
                    launch_hc_up_pre_mix_fused(L.hc_ffn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, reinterpret_cast<const __half*>(impl_->d_b_xn), impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
                else {
                launch_gemm_q4h64_tc_h16(impl_->cublas_h, L.hc_ffn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, reinterpret_cast<__half*>(impl_->d_b_gate_hc), M, 8192, 256, 1.0f, st);
                if (hc_noxn_on() && proj_h16) launch_hc_pre_mix_wht128_h16_from_wht(impl_->d_b_xn_h, reinterpret_cast<const __half*>(impl_->d_b_gate_hc), impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st);
                else launch_hc_pre_mix_wht128_h16_batched(reinterpret_cast<const __half*>(impl_->d_b_xn), reinterpret_cast<const __half*>(impl_->d_b_gate_hc), impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st); }
            } else if (M >= 32) {
                launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
                launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_ffn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_ffn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
                launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_ffn_up, impl_->d_w_fp16_scratch, impl_->d_b_lo_h, impl_->d_b_gate_hc, M, 8192, 256, 1.0f, st);
                launch_hc_pre_mix_wht128_batched(impl_->d_b_xn, impl_->d_b_gate_hc, impl_->d_b_cur, impl_->d_b_cur_h, M, hc, D, st);
            } else {
                launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
                launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_ffn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
                launch_gemm_q4h64_tc(impl_->cublas_h, L.hc_ffn_down_inject, impl_->d_w_fp16_scratch, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
                launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
                launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
            }
            if (do_p) { cudaStreamSynchronize(st); t_hc += now_ms() - ts; ts = now_ms(); }

            // MoE (並列 Batched) || Shared Expert (aux_stream で MoE の裏に完全隠蔽! M>=64 は ShExp も CUBLAS_COMPUTE_16F!)
            if (use_par) {
                cudaEventRecord(impl_->ev_ffn_start, st);
                cudaStreamWaitEvent(aux, impl_->ev_ffn_start, 0);
                if (proj_h16) {
                    launch_gemm_q4h64_tile16_tc_h16(projection_blas, L.ffn_gate_shexp, impl_->d_w_fp16_scratch_aux, impl_->d_b_cur_h, reinterpret_cast<__half*>(impl_->d_b_sh_gate), M, 512, D, 1.0f, aux);
                    launch_gemm_q4h64_tile16_tc_h16(projection_blas, L.ffn_up_shexp,   impl_->d_w_fp16_scratch_aux, impl_->d_b_cur_h, reinterpret_cast<__half*>(impl_->d_b_sh_up),   M, 512, D, 1.0f, aux);
                    launch_silu_mul_fwht_128_h16_in(reinterpret_cast<const __half*>(impl_->d_b_sh_gate), reinterpret_cast<const __half*>(impl_->d_b_sh_up), impl_->d_b_sh_inter_h, M * 512, aux);
                    launch_gemm_q4h64_tile16_tc_h16(projection_blas, L.ffn_down_shexp, impl_->d_w_fp16_scratch_aux, impl_->d_b_sh_inter_h, reinterpret_cast<__half*>(impl_->d_b_sh_out), M, D, 512, 1.0f, aux);
                } else {
                    launch_gemm_q4h64_tile16_tc(projection_blas, L.ffn_gate_shexp, impl_->d_w_fp16_scratch_aux, impl_->d_b_cur_h, impl_->d_b_sh_gate, M, 512, D, 1.0f, aux);
                    launch_gemm_q4h64_tile16_tc(projection_blas, L.ffn_up_shexp,   impl_->d_w_fp16_scratch_aux, impl_->d_b_cur_h, impl_->d_b_sh_up,   M, 512, D, 1.0f, aux);
                    launch_silu_mul_fwht_128_h16(impl_->d_b_sh_gate, impl_->d_b_sh_up, impl_->d_b_sh_inter_h, M * 512, aux);
                    launch_gemm_q4h64_tile16_tc(projection_blas, L.ffn_down_shexp, impl_->d_w_fp16_scratch_aux, impl_->d_b_sh_inter_h, impl_->d_b_sh_out, M, D, 512, 1.0f, aux);
                }
                launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, M, 1, D, aux);
                cudaEventRecord(impl_->ev_shexp_done, aux);
            }
            if (M >= 32 && impl_->cublas_h) {
                cublasSetStream(impl_->cublas_h, st);
                float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(impl_->cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                             256, M, D, &alpha,
                             L.ffn_gate_inp, CUDA_R_32F, D,
                             impl_->d_b_cur, CUDA_R_32F, D,
                             &beta,
                             impl_->d_b_router_log, CUDA_R_32F, 256,
                             CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                launch_gemm_f32_batched(L.ffn_gate_inp, impl_->d_b_cur, impl_->d_b_router_log, M, 256, D, st);
            }
            launch_router_topk8_batched(impl_->d_b_router_log, impl_->d_b_top_ids, impl_->d_b_top_w, M, 256, st);
            impl_->record_ids(il, impl_->d_b_top_ids, M, st);
            // Single stream: finish the last FP32 cur read before reusing it.
            // Routed and shared projections still read the separate cur_h.
            float* moe_out=impl_->shared_output ? impl_->d_b_cur : impl_->d_b_block_out;
            if(impl_->shared_output && !use_par)
                launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, M, 1, D, st);
            impl_->cache_ids(il, impl_->d_b_top_ids, M, st);
            dbg_sum("cur_h", il, impl_->d_b_cur_h, (size_t)M * D, true);
            dbg_sum("cur", il, impl_->d_b_cur, (size_t)M * D, false);
            dbg_sum("router_log", il, impl_->d_b_router_log, (size_t)M * 256, false);
            dbg_sum("top_w", il, impl_->d_b_top_w, (size_t)M * 8, false);
            ltrace("moe_in", il, impl_->d_b_cur_h, D, 1);
            ltrace("top_ids", il, impl_->d_b_top_ids, 8, 2);
            ltrace("top_w", il, impl_->d_b_top_w, 8, 0);
            g_moe_defer_reduce = moe_fuse_sh_on(); g_moe_deferred = false;
            launch_moe_mixed_batched(
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                impl_->d_b_cur_h, impl_->d_b_top_ids, impl_->d_b_top_w,
                impl_->d_b_moe_inter, impl_->d_b_moe_inter_h, moe_out, impl_->d_b_moe_dedup,
                L.moe_gu_is_q2h, L.moe_dn_is_q2h, M, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
            if(impl_->lru && M>impl_->lru->capacity[il]/8) CUDA_CHECK_VOID(impl_->lru->preserve(il,false,st));
            g_moe_defer_reduce = false;
            // PIPE2_MOE_DUMP=dir: MoE の実入力 (cur_h = WHT 後 FP16 [M][D])、expert ID [M][8]、重み [M][8] を保存する (CPU 評価用)。
            // 対象の層は PIPE2_MOE_DUMPL (既定 "0,20,39")、M=2048 のチャンクのうち PIPE2_MOE_DUMPCALL 番目 (既定 1、0 始まり)。
            if (const char* dd = std::getenv("PIPE2_MOE_DUMP")) {
                static std::vector<int> dl; static std::vector<int> seen; static bool init = false;
                if (!init) { init = true; const char* s = std::getenv("PIPE2_MOE_DUMPL"); std::string v = s ? s : "0,20,39";
                    size_t p = 0; while (p < v.size()) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); dl.push_back(atoi(v.substr(p, q - p).c_str())); p = q + 1; }
                    seen.assign(dl.size(), 0); }
                static const int want = std::getenv("PIPE2_MOE_DUMPCALL") ? atoi(std::getenv("PIPE2_MOE_DUMPCALL")) : 1;
                static const int wantM = std::getenv("PIPE2_MOE_DUMPM") ? atoi(std::getenv("PIPE2_MOE_DUMPM")) : 2048; // 端数チャンクは 1802 など
                for (size_t k = 0; k < dl.size(); ++k) if (dl[k] == (int)il && M == wantM) {
                    if (seen[k]++ != want) continue;
                    cudaStreamSynchronize(st);
                    std::vector<__half> hx((size_t)M * D); std::vector<int32_t> hid((size_t)M * 8); std::vector<float> hw((size_t)M * 8);
                    cudaMemcpy(hx.data(), impl_->d_b_cur_h, hx.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hid.data(), impl_->d_b_top_ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hw.data(), impl_->d_b_top_w, hw.size() * 4, cudaMemcpyDeviceToHost);
                    char fn[512]; snprintf(fn, sizeof fn, wantM == 2048 ? "%s\\moe_L%02d.bin" : "%s\\moe_L%02d_M%d.bin", dd, (int)il, M);
                    if (FILE* f = fopen(fn, "wb")) { int32_t hd[4] = {M, D, 8, (int)il}; fwrite(hd, 4, 4, f);
                        fwrite(hx.data(), 2, hx.size(), f); fwrite(hid.data(), 4, hid.size(), f); fwrite(hw.data(), 4, hw.size(), f); fclose(f);
                        fprintf(stderr, "[MOE-DUMP] %s\n", fn); }
                }
            }
            // 試験 (PIPE2_MOE2C=層番号、PIPE2_DN_H16=1 必須): 連続する 2 チャンク (各 2048) の実際の入力と expert ID で、
            // 「2048 件 x 2 回」と「4096 件まとめて 1 回」の MoE 全体 (並べ替え〜gu〜down〜合計) を比べる。結果は stderr。
            {
                static const int t_layer = std::getenv("PIPE2_MOE2C") ? atoi(std::getenv("PIPE2_MOE2C")) : -1;
                static int t_stage = 0;
                static __half* sX = nullptr; static int32_t* sId = nullptr; static float* sW = nullptr;
                if (il == t_layer && M == 2048 && t_stage < 2 && impl_->moe_part.part.cap < moe_part_bytes(4096, D, moe_dn_part_h16(L.moe_gu_is_q2h, L.moe_dn_is_q2h, L.moe_dn_is_q4h))) {
                    fprintf(stderr, "[MOE2C] 中止: 4096 件の部分和が領域に収まらない (実際の部分和が FP32)\n"); t_stage = 2;
                }
                if (il == t_layer && M == 2048 && t_stage < 2) {
                    const size_t nx = (size_t)4096 * D;
                    if (t_stage == 0) {
                        size_t f0, tt; cudaMemGetInfo(&f0, &tt);
                        cudaMalloc(&sX, nx * sizeof(__half)); cudaMalloc(&sId, 4096 * 8 * sizeof(int32_t)); cudaMalloc(&sW, 4096 * 8 * sizeof(float));
                        cudaMemcpyAsync(sX, impl_->d_b_cur_h, (size_t)M * D * sizeof(__half), cudaMemcpyDeviceToDevice, st);
                        cudaMemcpyAsync(sId, impl_->d_b_top_ids, (size_t)M * 8 * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
                        cudaMemcpyAsync(sW, impl_->d_b_top_w, (size_t)M * 8 * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        cudaStreamSynchronize(st);
                        fprintf(stderr, "[MOE2C] layer %d chunk0 saved (free %.0f MiB)\n", il, f0 / 1048576.0);
                        t_stage = 1;
                    } else {
                        cudaMemcpyAsync(sX + (size_t)M * D, impl_->d_b_cur_h, (size_t)M * D * sizeof(__half), cudaMemcpyDeviceToDevice, st);
                        cudaMemcpyAsync(sId + M * 8, impl_->d_b_top_ids, (size_t)M * 8 * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
                        cudaMemcpyAsync(sW + M * 8, impl_->d_b_top_w, (size_t)M * 8 * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        float *inter4 = nullptr, *outA = nullptr, *out4 = nullptr; __half* interh4 = nullptr; int32_t* scr = nullptr;
                        cudaMalloc(&inter4, (size_t)4096 * 8 * 512 * sizeof(float)); cudaMalloc(&interh4, (size_t)4096 * 8 * 512 * sizeof(__half));
                        cudaMalloc(&outA, nx * sizeof(float)); cudaMalloc(&out4, nx * sizeof(float)); cudaMalloc(&scr, 72000 * sizeof(int32_t));
                        size_t f1, tt; cudaMemGetInfo(&f1, &tt);
                        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                        auto run2 = [&]() {
                            for (int h = 0; h < 2; ++h)
                                launch_moe_mixed_batched(L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                                    sX + (size_t)h * 2048 * D, sId + h * 2048 * 8, sW + h * 2048 * 8,
                                    inter4, interh4, outA + (size_t)h * 2048 * D, scr,
                                    L.moe_gu_is_q2h, L.moe_dn_is_q2h, 2048, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
                        };
                        auto run4 = [&]() {
                            launch_moe_mixed_batched(L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                                sX, sId, sW, inter4, interh4, out4, scr,
                                L.moe_gu_is_q2h, L.moe_dn_is_q2h, 4096, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
                        };
                        run2(); run4(); cudaStreamSynchronize(st); // 暖機
                        float t2 = 0, t4 = 0; const int R = 20;
                        for (int r = 0; r < R; ++r) {
                            float ms;
                            if (r & 1) { cudaEventRecord(e0, st); run4(); cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); t4 += ms;
                                         cudaEventRecord(e0, st); run2(); cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); t2 += ms; }
                            else       { cudaEventRecord(e0, st); run2(); cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); t2 += ms;
                                         cudaEventRecord(e0, st); run4(); cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); t4 += ms; }
                        }
                        std::vector<float> ha(nx), hb(nx);
                        cudaMemcpy(ha.data(), outA, nx * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(hb.data(), out4, nx * sizeof(float), cudaMemcpyDeviceToHost);
                        double md = 0, ma = 0; size_t ndiff = 0;
                        for (size_t i = 0; i < nx; ++i) { double d = std::fabs((double)ha[i] - hb[i]); if (d > 0) ++ndiff; if (d > md) md = d; if (std::fabs(ha[i]) > ma) ma = std::fabs(ha[i]); }
                        // expert ごとのトークン数 (4096 件時)
                        std::vector<int32_t> ids(4096 * 8); cudaMemcpy(ids.data(), sId, ids.size() * 4, cudaMemcpyDeviceToHost);
                        std::vector<int> cnt(256, 0); for (int v : ids) cnt[v]++;
                        int mn = 1 << 30, mx = 0, ch32_2 = 0, ch32_4 = 0; std::vector<int> c0(256, 0), c1(256, 0);
                        for (int i = 0; i < 2048 * 8; ++i) c0[ids[i]]++;
                        for (int i = 2048 * 8; i < 4096 * 8; ++i) c1[ids[i]]++;
                        for (int e = 0; e < 256; ++e) { mn = std::min(mn, cnt[e]); mx = std::max(mx, cnt[e]); ch32_2 += (c0[e] + 31) / 32 + (c1[e] + 31) / 32; ch32_4 += (cnt[e] + 31) / 32; }
                        fprintf(stderr, "[MOE2C] layer %d q4dn=%d: 2048x2 %.3f ms, 4096x1 %.3f ms (%.1f%%)  diff: max %.3g (max|out| %.3g) n_diff %zu/%zu\n",
                            il, (int)L.moe_dn_is_q4h, t2 / R, t4 / R, 100.0 * (t4 - t2) / t2, md, ma, ndiff, nx);
                        fprintf(stderr, "[MOE2C] tokens/expert (4096): min %d max %d avg %.0f; 32-token chunks: 2048x2 %d, 4096x1 %d; extra VRAM %.0f MiB (free %.0f MiB)\n",
                            mn, mx, 4096 * 8 / 256.0, ch32_2, ch32_4, 0.0 + (double)((size_t)4096 * 8 * 512 * 6 + nx * 8 + nx * 2) / 1048576.0, f1 / 1048576.0);
                        cudaFree(inter4); cudaFree(interh4); cudaFree(outA); cudaFree(out4); cudaFree(scr); cudaFree(sX); cudaFree(sId); cudaFree(sW);
                        cudaEventDestroy(e0); cudaEventDestroy(e1);
                        t_stage = 2;
                    }
                }
            }
            { // 試験 (PIPE2_MOE_I8T=層番号、PIPE2_DN_H16=1 必須): Q3 gate/up を INT8 計算にした版と比べる (最初の 2048 チャンクで 1 回)
                static const int i8_layer = std::getenv("PIPE2_MOE_I8T") ? atoi(std::getenv("PIPE2_MOE_I8T")) : -1;
                static bool i8_done = false;
                if (il == i8_layer && M == 2048 && !i8_done && !L.moe_gu_is_q2h) {
                    i8_done = true;
                    moe_i8_gu_test(L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, L.moe_dn_is_q4h, impl_->d_b_cur_h,
                                   impl_->d_b_top_ids, impl_->d_b_top_w, moe_out, M, D, 512, il, st, impl_->moe_part.part);
                }
            }
            dbg_sum("moe_inter_h", il, impl_->d_b_moe_inter_h, (size_t)M * 8 * 512, true);
            dbg_sum("moe_out", il, moe_out, (size_t)M * D, false);
            if (!g_moe_deferred) ltrace("moe_out", il, moe_out, D, 0);   // routed 8 expert の合算 (shared expert の前)
            if (use_par) {
                cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
                dbg_sum("sh_out", il, impl_->d_b_sh_out, (size_t)M * D, proj_h16);
                if (do_p) { cudaStreamSynchronize(st); t_moe += now_ms() - ts; ts = now_ms(); }
            } else {
                if (do_p) { cudaStreamSynchronize(st); t_moe += now_ms() - ts; ts = now_ms(); }
                launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.ffn_gate_shexp, impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_sh_gate, M, 512, D, 1.0f, st);
                launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.ffn_up_shexp,   impl_->d_w_fp16_scratch, impl_->d_b_cur_h, impl_->d_b_sh_up,   M, 512, D, 1.0f, st);
                launch_silu_mul_fwht_128_h16(impl_->d_b_sh_gate, impl_->d_b_sh_up, impl_->d_b_sh_inter_h, M * 512, st);
                launch_gemm_q4h64_tile16_tc(impl_->cublas_h, L.ffn_down_shexp, impl_->d_w_fp16_scratch, impl_->d_b_sh_inter_h, impl_->d_b_sh_out, M, D, 512, 1.0f, st);
                if(!impl_->shared_output) launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, M, 1, D, st);
            }
            if (g_moe_deferred) { launch_moe_reduce_shexp(moe_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, M, D, st, use_par && proj_h16, impl_->moe_part.part); g_moe_deferred = false; }
            else launch_shexp_gate_add_batched(moe_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, M, D, st, use_par && proj_h16);
            ltrace("ffn_out", il, moe_out, D, 0);   // routed + shared expert

            if (M >= 32 && hc16 && (il + 1) < hdr_.n_layer && !(layers_[il + 1].has_ple && layers_[il + 1].ple_key) && !is_tap_layer(il + 1)) {
                launch_hc_post_combine_rms_norm_wht128_h16_batched(
                    impl_->d_b_res_hc, moe_out, false, impl_->d_b_lo_inj, proj_h16, layers_[il + 1].hc_attn_norm,
                    reinterpret_cast<__half*>(impl_->d_b_xn), nowht ? nullptr : impl_->d_b_xn_h, M, hc, D, 260, eps, st);
                attn_rms_done = true;
            } else {
                launch_hc_post_combine_batched(impl_->d_b_res_hc, moe_out, impl_->d_b_lo_inj, M, hc, D, 260, st, proj_h16);
            }
            dbg_sum("res_end", il, impl_->d_b_res_hc, (size_t)M * hc * D, false);
            ltrace("res_out", il, impl_->d_b_res_hc, (size_t)hc * D, 0);
            if (do_p) { cudaStreamSynchronize(st); t_sh += now_ms() - ts; }
            // 診断用: PIPE2_DBG_CHK を付けると各層の残差ストリームのチェックサムを出す (再現性の確認用)
            static const bool dbg_chk = (std::getenv("PIPE2_DBG_CHK") != nullptr);
            if (dbg_chk) {
                std::vector<float> hres((size_t)M * hc * D), hblk((size_t)M * D);
                cudaMemcpyAsync(hres.data(), impl_->d_b_res_hc, hres.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(hblk.data(), moe_out, hblk.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                double sr = 0, sb = 0;
                for (float v : hres) sr += v;
                for (float v : hblk) sb += v;
                printf("[DBG-CHK] off=%d M=%d layer=%u res=%.9g blk=%.9g\n", offset, M, il, sr, sb);
            }
        }
        if (do_p) {
            double tot = t_host + t_hc + t_gdn_p + t_gdn_c + t_attn + t_moe + t_sh;
            printf("[PREFILL-PROF M=%d] total=%.1f ms (%.0f tok/s) | Host=%.1f HC=%.1f GDN_p=%.1f GDN_c=%.1f Attn=%.1f MoE=%.1f ShExp=%.1f\n",
                   M, tot, M * 1000.0 / tot, t_host, t_hc, t_gdn_p, t_gdn_c, t_attn, t_moe, t_sh);
            fflush(stdout);
            pf_printed = true;
        }

        impl_->write_ids(0, M, st);
        if (want_df2) {
            impl_->df2.inject_context(impl_->d_b_tap_feats, M, cur_start, st);
        }

        if (next_thr.joinable()) next_thr.join();
        if (impl_->mtp) mtp_prefill_chunk(token_ids + offset, M, start_pos + offset, emb_src);   // MTP の KV の追いつき (既定オフ)
        cur_buf = next_buf;
        offset += M;
        // 最後のチャンクの最終トークンのみ LM Head + Argmax を計算！
        if (offset == n_tokens) {
            const float* last_res = impl_->d_b_res_hc + (size_t)(M - 1) * 8192;
            launch_grouped_rms_norm_wht128_batched(last_res, impl_->hc_head_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_lo_inj, 1, 256, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_lo_inj, impl_->d_b_lo_h, 1, 256, st);
            launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
            launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_logits, 1, (int)hdr_.n_vocab, D, 1.0f, st);
            impl_->fill_host_sample_params();
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_sample_params, impl_->h_sample_params, sizeof(SampleParams), cudaMemcpyHostToDevice, st));
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_recent_toks, impl_->h_recent_toks, 64 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            launch_sample_batched(impl_->d_logits, impl_->d_sample_params, impl_->d_recent_toks, impl_->d_argmax, 1, (int)hdr_.n_vocab, st);
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->h_argmax, impl_->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        }
    }
    CUDA_CHECK_VOID(cudaStreamSynchronize(st));
    cudaEventDestroy(ev_h2d[0]);
    cudaEventDestroy(ev_h2d[1]);
    if (impl_->qdec) {
        const cudaError_t e = cudaGetLastError();
        const bool gemm_ng = qsa_dec_take_error(impl_->qdec);
        if (e != cudaSuccess || gemm_ng) { fprintf(stderr, "[Pipe2] 生成の QSA: prefill の履歴の更新に失敗 (%s%s)\n", cudaGetErrorString(e), gemm_ng ? "、cuBLAS" : ""); return -1; }
        impl_->qsa_len = start_pos + n_tokens;
    }
    return impl_->h_argmax[0];
}

int Pipe2Engine::generate_dflash2(
    int32_t first_token, int start_pos, int max_tokens,
    const int32_t* eos_ids, int n_eos,
    int32_t* out_tokens, int draft_len,
    int* stats_drafted, int* stats_accepted)
{
    if(!fit_kv((long long)start_pos+max_tokens+8,false)) return -1;
    auto is_eos = [&](int32_t t) -> bool {
        for (int i = 0; i < n_eos; ++i) if (eos_ids[i] == t) return true;
        return false;
    };

    if (!impl_->df2.is_loaded() || draft_len <= 0) {
        int n_gen = 0;
        int32_t cur = first_token;
        int pos = start_pos;
        while (n_gen < max_tokens && !is_eos(cur)) {
            out_tokens[n_gen++] = cur;
            if (n_gen >= max_tokens) break;
            cur = step(cur, pos++);
            if (cur < 0) return -1;
        }
        return n_gen;
    }

    cudaStream_t st = impl_->stream;
    const int D  = (int)hdr_.n_embd; // 2048
    const int hc = (int)hdr_.hc_mult; // 4
    const float eps = hdr_.rms_eps;
    const auto& df2_hdr = impl_->df2.header();
    const int32_t mask_id = (int32_t)df2_hdr.mask_tok_id;
    // Only row zero changes. The draft graph reads this dedicated buffer as const.
    // Track the initialized prefix per generation, including narrow-to-wide windows.
    const char* cache_env = std::getenv("PIPE2_DF2_MASK_CACHE");
    const bool cache_masks = cache_env && std::atoi(cache_env) == 1;
    int initialized_rows = 1;
    const int B = std::min(draft_len + 1, (int)df2_hdr.block_size); // 例: draft_len=4 -> B=5
    // draft 長の自動調整 (PIPE2_DF2_ADAPT=0 で無効)。検証時間のモデル: c0 + c1 * (検証トークン数) [ms]
    static const bool adapt = !(std::getenv("PIPE2_DF2_ADAPT") && atoi(std::getenv("PIPE2_DF2_ADAPT")) == 0);
    static const double ad_c0  = std::getenv("PIPE2_DF2_C0")  ? atof(std::getenv("PIPE2_DF2_C0"))  : 8.0;
    static const double ad_c1  = std::getenv("PIPE2_DF2_C1")  ? atof(std::getenv("PIPE2_DF2_C1"))  : 0.8;
    static const double ad_cal = std::getenv("PIPE2_DF2_CAL") ? atof(std::getenv("PIPE2_DF2_CAL")) : 1.0;

    int n_gen = 0;
    int pos = start_pos;
    int32_t anchor = first_token;
    int tot_drafted = 0, tot_accepted = 0;
    int cost_calls = 0;
    // Optional pre-draft limit, independent of the post-draft confidence filter.
    const char* window_env = std::getenv("PIPE2_DF2_WINDOW");
    const int window_mode = window_env ? std::atoi(window_env) : 0;
    const bool use_window = adapt && B > 4 && (window_mode == 1 || window_mode == 2);
    pipe2::DraftWindow draft_window(window_mode == 2);
    int shortened = 0, proposals = 0;
    static const int width_mode = [] {
        const char* v = std::getenv("PIPE2_DF2_WIDTH");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0]-'0' : 0;
    }();
    static const bool width_log = std::getenv("PIPE2_DF2_WIDTH_LOG") != nullptr;
    // Offline diagnostic for contiguous prefix-96, greedy and no selector.
    const char* t2prefix = std::getenv("PIPE2_DF2_PREFIX");
    const bool t2log = std::getenv("PIPE2_DF2_RANK_LOG") && t2prefix &&
        !std::strcmp(t2prefix,"96") && !impl_->d_flash_head_w && hdr_.n_vocab > 98304 &&
        (!std::getenv("PIPE2_DF2_SEL") || !std::atoi(std::getenv("PIPE2_DF2_SEL")));
    std::vector<float> draft_scores;
    // Deferred Top-2 branch. Only candidate IDs are reused. Never commit
    // hidden states or predictions from the rejected path.
    const char* branch_env=std::getenv("PIPE2_DF2_BRANCH");
    const int branch=branch_env && !t2log && !width_log && !use_window && adapt &&
        B==8 && !impl_->d_flash_head_w && hdr_.n_vocab>98304 && t2prefix &&
        !std::strcmp(t2prefix,"96") && !std::getenv("PIPE2_DF2_GPUT") &&
        (!std::getenv("PIPE2_DF2_SEL") || !std::atoi(std::getenv("PIPE2_DF2_SEL"))) ?
        (!std::strcmp(branch_env,"all") ? 1 : !std::strcmp(branch_env,"select") ? 2 : 0) : 0;
    int32_t pending_ids[7]={};
    int pending=0, branch_tries=0, branch_hits=0, branch_count=0, branch_acc=0;
    int n_iters = 0, n_rollbacks = 0;
    const char* fb = std::getenv("PIPE2_DF2_FALLBACK");
    const char* wait = std::getenv("PIPE2_DF2_RESUME");
    const int threshold = fb && std::strcmp(fb,"0")==0 ? 0 : fb && std::strcmp(fb,"16")==0 ? 16 : fb && std::strcmp(fb,"4")==0 ? 4 : 8;
    const int pause = wait && std::strcmp(wait,"32")==0 ? 32 : wait && std::strcmp(wait,"64")==0 ? 64 : 0;
    const bool dynamic_fb = fb && std::strcmp(fb,"dynamic48")==0;
    pipe2::DraftFallback fallback(threshold,pause,dynamic_fb);
    int plain = 0, switches = 0, resumes = 0, after_resume = 0;
    // Diagnostic replay only: stop at an exact commit boundary on the second pass.
    // Keep the same generation budget so the draft block shapes remain unchanged.
    const char* cut = probe_pos() >= 0 && g_probe_seq >= 2 ? std::getenv("PIPE2_PROBE_BREAK_POS") : nullptr;
    const int replay_end = cut ? std::atoi(cut) : -1;
    double ms_draft = 0, ms_verify = 0, ms_rb = 0, ms_inj = 0;
    bool do_prof = (std::getenv("PIPE2_PROFILE_DF2") != nullptr);
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count();
    };
    // 区間ごとの集計 (PIPE2_DF2_SECTION=N): 生成 N トークンごとに サイクル数・1 サイクルの時間・確定数・受理率 を出す。
    // 区間の境目で 1 回だけ同期する (PIPE2_PROFILE_DF2 のような処理ごとの同期は入れない)。draft なしへの切り替えも記録する
    static const int sec_n = std::getenv("PIPE2_DF2_SECTION") ? std::max(1, atoi(std::getenv("PIPE2_DF2_SECTION"))) : 0;
    int fb_at = -1;   // draft なしに切り替えた生成位置 (-1: 切り替えなし)
    double sec_t0 = 0; int sec_it = 0, sec_acc = 0, sec_dr = 0, sec_g0 = n_gen, sec_next = sec_n, sec_idx = 0;
    if (sec_n) { cudaStreamSynchronize(st); sec_t0 = now_ms(); }
    // GPU 時間の内訳 (PIPE2_DF2_GPUT=1、区間集計と一緒に使う): draft・verify・巻き戻し/注入の各 Graph の前後に event を置き、
    // 既にある同期のあとで読む (計測のための同期は足さない)。残り = 実時間 − GPU 時間 (CPU の照合・転送・同期・Graph 起動の待ち)
    static const bool gput = sec_n && std::getenv("PIPE2_DF2_GPUT") != nullptr;
    static cudaEvent_t gev[6]; static bool gev_init = false;
    if (gput && !gev_init) { for (auto& e : gev) cudaEventCreate(&e); gev_init = true; }
    double g_dr = 0, g_ver = 0, g_rb = 0; bool rb_pending = false;
    double gm_ver[9] = {0}; int gm_n[9] = {0}, gm_com[9] = {0}, cur_M = 0;   // verify の M 別: 時間・回数・確定数
    auto take_rb = [&]() { if (rb_pending) { float ms = 0; cudaEventSynchronize(gev[5]); cudaEventElapsedTime(&ms, gev[4], gev[5]); g_rb += ms; rb_pending = false; } };
    auto sec_print = [&](const char* why) {
        cudaStreamSynchronize(st); double t = now_ms(); int g = n_gen - sec_g0;
        if (gput && sec_it) {
            take_rb();
            double wall = (t - sec_t0) / sec_it;
            printf("[DF2-GPU] 区間 %d: 1 サイクル 実時間 %.2f ms = GPU draft %.2f + verify %.2f + 巻き戻し/注入 %.2f + 残り %.2f (CPU・転送・同期・起動)\n", sec_idx, wall,
                   g_dr / sec_it, g_ver / sec_it, g_rb / sec_it, wall - (g_dr + g_ver + g_rb) / sec_it);
            printf("[DF2-GPU] 区間 %d の verify M 別:", sec_idx);
            for (int mm = 1; mm <= 8; ++mm) if (gm_n[mm]) printf(" M%d %d 回 %.2f ms 確定 %.2f", mm, gm_n[mm], gm_ver[mm] / gm_n[mm], (double)gm_com[mm] / gm_n[mm]);
            printf("\n");
            g_dr = g_ver = g_rb = 0; for (int mm = 0; mm < 9; ++mm) { gm_ver[mm] = 0; gm_n[mm] = gm_com[mm] = 0; }
        }
        if (sec_it == 0) {   // draft なしの decode の区間: 実トークン数・時間・ms/トークン・tok/s
            printf("[DF2-SEC] 区間 %d (%s) 位置 %d〜%d: %d トークン、%.1f ms → %.2f ms/トークン、%.1f tok/s\n", sec_idx, why, sec_g0, n_gen, g, t - sec_t0,
                   g > 0 ? (t - sec_t0) / g : 0.0, g > 0 ? g * 1000.0 / (t - sec_t0) : 0.0);
            fflush(stdout); sec_t0 = t; sec_g0 = n_gen; ++sec_idx; return;
        }
        printf("[DF2-SEC] 区間 %d (%s) 位置 %d〜%d: サイクル %d、確定 %d トークン (%.2f/サイクル)、受理 %d/%d (%.1f%%)、%.1f ms → %.2f ms/サイクル、%.1f tok/s\n",
               sec_idx, why, sec_g0, n_gen, sec_it, g, sec_it ? (double)g / sec_it : 0.0, sec_acc, sec_dr, sec_dr ? 100.0 * sec_acc / sec_dr : 0.0,
               t - sec_t0, sec_it ? (t - sec_t0) / sec_it : 0.0, g > 0 ? g * 1000.0 / (t - sec_t0) : 0.0);
        fflush(stdout); sec_t0 = t; sec_it = sec_acc = sec_dr = 0; sec_g0 = n_gen; ++sec_idx;
    };

    auto fill_emb_row = [&](float* dst, int32_t tid) {
        if (impl_->h_tok_embd) {
            const uint16_t* row = impl_->h_tok_embd + (size_t)tid * D;
            for (int i = 0; i < D; ++i) dst[i] = bf16_to_f32(row[i]);
        } else {
            memset(dst, 0, D * sizeof(float));
        }
    };

    while (n_gen < max_tokens && !is_eos(anchor)) {
        int rem = max_tokens - n_gen;
        const int proposal_B = use_window ? 1 + draft_window.width(B - 1) : B;
        int cur_B = std::min(proposal_B, rem + 1);
        if (cur_B <= 1) {
            out_tokens[n_gen++] = anchor;
            break;
        }
        int cur_draft = cur_B - 1;
        if (use_window) {
            shortened += cur_B < std::min(B, rem + 1);
            proposals += cur_draft;
        }

        // 1. DFlash2 ドラフト入力埋め込み [anchor, mask, ..., mask] (cur_B 個) + CUDA Graph 実行
        double tp0 = do_prof ? now_ms() : 0.0;
        static float* h_conf = nullptr;
        double tp1=0.0;
        const bool on_branch=pending>0;
        if (on_branch) {
            // Preserve stream ordering with the previous rollback/KV injection.
            impl_->h_pos[0]=pos;
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_pos,impl_->h_pos,sizeof(int32_t),cudaMemcpyHostToDevice,st));
            CUDA_CHECK_VOID(cudaStreamSynchronize(st));
            cur_draft=pending; cur_B=pending+1;
            for(int j=0;j<pending;++j) impl_->h_b_argmax[j+1]=pending_ids[j];
            pending=0;
            ++branch_count;
            tp1=do_prof ? now_ms() : 0.0;
        } else {
            fill_emb_row(impl_->h_df2_inp_emb, anchor);
            const int upload_rows = cache_masks && initialized_rows >= cur_B ? 1 : cur_B;
            if (cache_masks) initialized_rows = std::max(initialized_rows, cur_B);
            for (int j = 1; j < upload_rows; ++j) fill_emb_row(impl_->h_df2_inp_emb + (size_t)j * D, mask_id);
            impl_->h_pos[0] = pos;
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_df2_inp_emb, impl_->h_df2_inp_emb, (size_t)upload_rows * D * sizeof(float), cudaMemcpyHostToDevice, st));
            impl_->h_b_argmax[0] = anchor; // selector の最初の pred
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_argmax, impl_->h_b_argmax, sizeof(int32_t), cudaMemcpyHostToDevice, st));

            if (!impl_->df2_graph_exec[cur_B]) {
                const void* head_w = impl_->d_flash_head_w ? impl_->d_flash_head_w : impl_->output_w;
                int head_nv = impl_->d_flash_head_w ? impl_->n_flash_vocab : (int)hdr_.n_vocab;
                const int32_t* head_map = impl_->d_flash_head_w ? impl_->d_flash_head_ids : nullptr;
                // Optional draft-only prefix: use the first complete 16-row tiles in place.
                // No repacking, no ID remapping. Verification still uses the full target head.
                if (!head_map && !impl_->d_flash_head_w) {
                    const char* prefix = std::getenv("PIPE2_DF2_PREFIX");
                    const int limit = !prefix ? 0 :
                        !std::strcmp(prefix,"64") ? 65536 :
                        !std::strcmp(prefix,"80") ? 81920 :
                        !std::strcmp(prefix,"96") ? 98304 :
                        !std::strcmp(prefix,"128") ? 131072 :
                        !std::strcmp(prefix,"192") ? 196608 : 0;
                    if (limit && limit < head_nv) {
                        head_nv = limit;
                        fprintf(stderr,"[DF2Prefix] rows=%d target=%d B=%d\n",head_nv,(int)hdr_.n_vocab,cur_B);
                    }
                }
                CUDA_CHECK_VOID(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                impl_->df2.draft_block_dpos(impl_->d_df2_inp_emb, cur_B, impl_->d_pos, head_w, head_nv, impl_->d_b_logits, impl_->d_b_argmax, st, head_map);
                if (branch) df2_runner_up(impl_->d_b_logits,head_nv,cur_B-1,impl_->d_b_argmax,st);
                CUDA_CHECK_VOID(cudaStreamEndCapture(st, &impl_->df2_graph[cur_B]));
                CUDA_CHECK_VOID(cudaGraphInstantiate(&impl_->df2_graph_exec[cur_B], impl_->df2_graph[cur_B], nullptr, nullptr, 0));
            }
            take_rb();   // 前のサイクルの巻き戻し/注入は、この時点で終わっている
            if (gput) cudaEventRecord(gev[0], st);
            CUDA_CHECK_VOID(cudaGraphLaunch(impl_->df2_graph_exec[cur_B], st));
            if (gput) cudaEventRecord(gev[1], st);
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->h_b_argmax, impl_->d_b_argmax, (size_t)(branch ? 7+cur_B : cur_B) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            if (!h_conf) cudaHostAlloc(&h_conf, 8 * sizeof(float), cudaHostAllocDefault);
            if (adapt && df2_conf_device()) CUDA_CHECK_VOID(cudaMemcpyAsync(h_conf, df2_conf_device(), (size_t)cur_B * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK_VOID(cudaStreamSynchronize(st));
            tp1 = do_prof ? now_ms() : 0.0;
            if (gput) { float ms = 0; cudaEventElapsedTime(&ms, gev[0], gev[1]); g_dr += ms; }
            // draft 長の自動調整: 1 位の確率の積で「k 個目まで当たる確率」を見積もり、時間あたりの期待トークン数が最大の k で検証する
            if (adapt && df2_conf_device() && cur_draft > 1) {
                if (impl_->q4_cost_profile && B == 8 && proposal_B == 8) ++cost_calls;
                const int best_k = impl_->wide_cost && B == 8 && proposal_B == 8
                    ? draft_choice_wide(h_conf, cur_draft)
                    : draft_choice(h_conf, cur_draft, ad_cal, ad_c0, ad_c1,
                                                impl_->q4_cost_profile && B == 8 && proposal_B == 8);
                cur_draft = adjust_width(h_conf, cur_draft, best_k, rem, width_mode);
                cur_B = cur_draft + 1;
            }
        }
        if (do_prof) ms_draft += (tp1 - tp0);

        // 検証ブロック: verify_toks[0] = anchor, verify_toks[1..cur_draft] = draft_ids[0..cur_draft-1]
        // (DFlash2 の position 1..cur_draft の出力が次のトークン予測！)
        int32_t verify_toks[8];
        verify_toks[0] = anchor;
        for (int j = 1; j < cur_B; ++j) verify_toks[j] = impl_->h_b_argmax[j];
        // Save draft scores before target overwrites the shared logits buffer.
        const int proposed = std::min(proposal_B, rem+1)-1;
        int32_t proposed_ids[8];
        if (branch && !on_branch)
            for(int j=0;j<proposed;++j) proposed_ids[j]=impl_->h_b_argmax[j+1];
        if (t2log) {
            for (int j=0;j<proposed;++j) proposed_ids[j]=impl_->h_b_argmax[j+1];
            draft_scores.resize((size_t)cur_draft*98304);
            CUDA_CHECK_VOID(cudaMemcpy(draft_scores.data(),impl_->d_b_logits,
                draft_scores.size()*sizeof(float),cudaMemcpyDeviceToHost));
        }
        const int skipped = width_log && cur_B < std::min(proposal_B, rem+1) ? impl_->h_b_argmax[cur_B] : -1;
        tot_drafted += cur_draft;

        // 2. GDN / PLE 状態スナップショット用サイズ準備 & 履歴バックアップ
        size_t conv_bytes = (size_t)impl_->n_gdn * 8192 * 3 * sizeof(float);
        size_t ssm_bytes  = (size_t)impl_->n_gdn * 32 * 128 * 128 * sizeof(float);
        size_t hist_bak_len = impl_->tok_history.size();

        // 3. ターゲット 40 層で cur_B トークンを一括検証 (M = cur_B, CUDA Graph 化！)
        int M = cur_B;
        for (int m = 0; m < M; ++m) {
            int32_t tid = verify_toks[m];
            fill_emb_row(impl_->h_b_emb + (size_t)m * D, tid);
            float* ple_dst = impl_->h_b_ple + (size_t)m * D;
            if (impl_->h_ple4) {
                int32_t ctx_tok[3];
                ctx_tok[0] = tid;
                bool cut = false;
                for (int s = 1; s < 3; ++s) {
                    int idx_h = (int)impl_->tok_history.size() - s;
                    int32_t t = (cut || idx_h < 0) ? (int32_t)hdr_.ple_eos_id : impl_->tok_history[idx_h];
                    if (t == (int32_t)hdr_.ple_eos_id) cut = true;
                    ctx_tok[s] = cut ? (int32_t)hdr_.ple_eos_id : t;
                }
                for (int n = 2; n <= 3; ++n) {
                    uint64_t mixed = (uint64_t)(int64_t)ctx_tok[0] * hdr_.ple_multipliers[0];
                    for (int j = 1; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx_tok[j] * hdr_.ple_multipliers[j];
                    int base = (n - 2) * 8;
                    for (int g = 0; g < 8; ++g) {
                        int h_i = base + g;
                        uint64_t row_idx = (mixed % hdr_.ple_head_vocab_sizes[h_i]) + hdr_.ple_head_offsets[h_i];
                        const uint8_t* rp = impl_->h_ple4 + row_idx * 72;
                        float* dst = ple_dst + h_i * 128;
                        for (int b = 0; b < 4; ++b) {
                            const uint8_t* bp = rp + b * 18;
                            uint16_t d16; memcpy(&d16, bp, 2);
                            float d = fp16_to_f32(d16);
                            for (int k = 0; k < 16; ++k) {
                                uint8_t v = bp[2 + k];
                                dst[b * 32 + k]      = (float)((int)(v & 0x0F) - 8) * d;
                                dst[b * 32 + k + 16] = (float)((int)(v >> 4)   - 8) * d;
                            }
                        }
                    }
                }
            } else {
                memset(ple_dst, 0, D * sizeof(float));
            }
            impl_->tok_history.push_back(tid);
        }

        static const int graph_mode=[] {
            const char* p=std::getenv("PIPE2_VERIFY_GRAPH");
            return !p ? 0 : !std::strcmp(p,"input") ? 1 : !std::strcmp(p,"live") ? 2 : !std::strcmp(p,"mix") ? 3 : 0;
        }();
        static const bool graph_stats=std::getenv("PIPE2_VERIFY_BUILD_LOG")!=nullptr;
        const bool graph_input=(graph_mode&1)!=0;
        // The pinned allocations belong to Impl and remain valid through
        // replay. Verify synchronizes before any of these rows are reused.
        auto upload_verify=[&]() {
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_cur, impl_->h_b_emb, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice, st));
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_ple_emb, impl_->h_b_ple, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice, st));
            if(!graph_input) impl_->fill_host_sample_params();
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_sample_params, impl_->h_sample_params, sizeof(SampleParams), cudaMemcpyHostToDevice, st));
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_recent_toks, impl_->h_recent_toks, 64 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        };
        if(graph_input) impl_->fill_host_sample_params();
        if(!graph_input) upload_verify();

        static const int vf = [] {
            const char* v = std::getenv("PIPE2_VERIFY_OPT");
            return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0]-'0' : 0;
        }();
        static const bool vp = std::getenv("PIPE2_VERIFY_BREAKDOWN") != nullptr;
        static const bool warp_pick=std::getenv("PIPE2_VERIFY_WARP_PICK") != nullptr;
        static const int split_router=vp && std::getenv("PIPE2_VERIFY_SPLIT_ROUTER") ? 1 : 0;
        const int stride = 7+split_router;
        auto& events = impl_->verify_marks;
        if (vp && events.empty()) {
            events.resize(stride*hdr_.n_layer + 2);
            for (auto& ev : events) CUDA_CHECK_VOID(cudaEventCreate(&ev));
        }
        auto mark = [&](int idx) {
            if (vp) CUDA_CHECK_VOID(cudaEventRecordWithFlags(events[idx], st, cudaEventRecordExternal));
        };
        static const int kv_mode=[] {
            const char* e=std::getenv("PIPE2_DF2_KV_DYNAMIC");
            return e && !std::strcmp(e,"tight") ? 1 : e && !std::strcmp(e,"wide") ? 2 : e && !std::strcmp(e,"four") ? 3 : 0;
        }();
        const bool live=(graph_mode&2) && kv_mode==1 && M>=2 && pos+M<=1024;
        const int kv_bucket=live ? 3 : pipe2_kv_bucket(pos+M,kv_mode);
        if (!impl_->verify_graph_exec[kv_bucket][M]) {
            const double build_start=graph_stats ? now_ms() : 0;
            CUDA_CHECK_VOID(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            if(graph_input) upload_verify();
            launch_broadcast_emb_to_hc(impl_->d_b_cur, impl_->d_b_res_hc, M, hc, D, st);
            CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ple_conv_bak, impl_->d_ple_conv_st, 8192 * 9 * sizeof(float), cudaMemcpyDeviceToDevice, st));

            for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            const auto& L = layers_[il];
            const int off = il * stride;
            mark(off);
            probe_copy(il, 0, impl_->d_b_res_hc, hc * D, M, st);
            for (uint32_t ti = 0; ti < df2_hdr.n_taps; ++ti) {
                if (il == df2_hdr.target_layers[ti]) {
                    if (!df2_tap_block_input()) launch_hc_stream_mean_batched(impl_->d_b_res_hc, impl_->d_b_tap_feats, M, hc, D, (int)ti, (int)df2_hdr.n_taps, st);
                }
            }
            if (L.has_ple && L.ple_key) {
                launch_fwht_128_h16(impl_->d_b_ple_emb, impl_->d_b_ple_emb_h, M, D, st);
                launch_gemm_q4h64_batched_h16(L.ple_key,   impl_->d_b_ple_emb_h, impl_->d_b_ple_key, M, 8192, D, 1.0f, st);
                launch_gemm_q4h64_batched_h16(L.ple_value, impl_->d_b_ple_emb_h, impl_->d_b_ple_val, M, D,    D, 1.0f, st);
                CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ple_key_sav, impl_->d_b_ple_key, (size_t)M * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ple_val_sav, impl_->d_b_ple_val, (size_t)M * D    * sizeof(float), cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ple_res_sav, impl_->d_b_res_hc,  (size_t)M * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                for (int m = 0; m < M; ++m) {
                    launch_ple_fused_step(
                        impl_->d_b_ple_key + (size_t)m * 8192, impl_->d_b_ple_val + (size_t)m * D,
                        L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                        (const __nv_bfloat16*)L.ple_conv1d, impl_->d_ple_conv_st,
                        impl_->d_b_res_hc + (size_t)m * 8192, eps, st);
                }
            }
            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_attn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
            if (mix_diag()) {
                mix_row(il,8192,impl_->d_b_cur,D,M,2,st);
                mix_row(il,16152,impl_->d_b_cur_h,D/2,M,2,st);
            }
            probe_copy(il, 8192, impl_->d_b_cur, D, M, st);
            if (df2_tap_block_input())
                for (uint32_t ti = 0; ti < df2_hdr.n_taps; ++ti)
                    if ((int)il == (int)df2_hdr.target_layers[ti] + df2_tap_shift()) launch_tap_copy_batched(impl_->d_b_cur, impl_->d_b_tap_feats, M, D, (int)ti, (int)df2_hdr.n_taps, st);

            mark(off+1);
            if (L.is_recr) {
                int gi = impl_->layer_to_gdn[il];
                // Graph replay keeps the per-layer inputs alive for partial commits.
                static const bool direct = std::getenv("PIPE2_DF2_DIRECT") != nullptr;
                static const bool fuse_requested = std::getenv("PIPE2_DF2_FWHT") != nullptr;
                const bool fuse = fuse_requested && !mix_diag() && M >= 2 && M <= 8;
                float* vq = direct ? impl_->d_gdn_qkvz_sav + (size_t)gi * 8 * 12288 : impl_->d_b_qkvz;
                float* vb = direct ? impl_->d_gdn_ba_sav + (size_t)gi * 8 * 64 : impl_->d_b_ba;
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, vq, M, 12288, D, 1.0f, st);
                launch_gemm_bf16_batched((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_b_cur, vb, M, 64, D, st);
                mix_row(il,26393,vq,12288,M,3,st);
                mix_row(il,38681,vb,64,M,3,st);
                if (!direct) CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_gdn_qkvz_sav + (size_t)gi * 8 * 12288, vq, (size_t)M * 12288 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                if (!direct) CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_gdn_ba_sav   + (size_t)gi * 8 * 64,    vb,   (size_t)M * 64    * sizeof(float), cudaMemcpyDeviceToDevice, st));
                launch_gdn_batched_step(
                    vq, vb, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_conv_states + (size_t)gi * 8192 * 3,
                    impl_->d_ssm_states  + (size_t)gi * 32 * 128 * 128,
                    impl_->d_b_qkv_conv, impl_->d_b_attn_mid, M, eps, st, impl_->d_w_fp16_scratch, false,
                    impl_->d_conv_bak + (size_t)gi * 8192 * 3,
                    impl_->d_ssm_bak  + (size_t)gi * 32 * 128 * 128, true, fuse ? impl_->d_b_attn_mid_h : nullptr);
                if (!fuse) mix_row(il,39705,impl_->d_b_attn_mid,4096,M,4,st);
                if (!fuse) launch_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_mid_h, M, 4096, st);
                launch_gemm_q4h64_tile16_h16(L.ssm_out, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
            } else {
                int ai = impl_->layer_to_attn[il];
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_b_q_full, M, 8192, D, 1.0f, st);
                launch_tile16_pair512(L.attn_k, L.attn_v, impl_->d_b_cur_h, impl_->d_b_k_cur, impl_->d_b_v_cur, M, D, st);
                size_t kv_layer_stride = (size_t)impl_->kv_rows * 2 * 4;
                mix_row(il,26393,impl_->d_b_q_full,8192,M,3,st);
                mix_row(il,38681,impl_->d_b_k_cur,512,M,3,st);
                mix_row(il,39193,impl_->d_b_v_cur,512,M,3,st);
                launch_full_attn_batched_step_dpos(
                    impl_->d_b_q_full, impl_->d_b_k_cur, impl_->d_b_v_cur, impl_->d_b_attn_gate,
                    L.attn_q_norm, L.attn_k_norm,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_b_attn_mid, M, impl_->d_pos, hdr_.rope_freq_base, eps, st, live ? kVerifyLiveBucket : kv_bucket);
                mix_row(il,39705,impl_->d_b_attn_mid,4096,M,4,st);
                launch_mul_sigmoid_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_gate, impl_->d_b_attn_mid_h, M * 4096, st);
                launch_gemm_q4h64_tile16_h16(L.attn_output, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
            }
            mark(off+2);
            probe_copy(il, 10240, impl_->d_b_block_out, D, M, st);
            static const int verify_ffn=[] {
                const char* e=std::getenv("PIPE2_VERIFY_FFN");
                return !e ? 0 : !std::strcmp(e,"pre") ? 1 : !std::strcmp(e,"router") ? 2 : !std::strcmp(e,"both") ? 3 : 0;
            }();
            const int fusion=(D==2048 && hc==4 && M>=1 && M<=8 && probe_pos()<0 && !g_probe_on) ? verify_ffn : 0;
            if(fusion && il==0) fprintf(stderr,"[Verify] FFN fusion=%d M=%d\n",fusion,M);
            if(fusion&1) {
                launch_hc_post_combine_rms_norm_wht128_f32(impl_->d_b_res_hc,impl_->d_b_block_out,nullptr,nullptr,
                    impl_->d_b_lo_inj,L.hc_ffn_norm,impl_->d_b_xn,impl_->d_b_xn_h,M,hc,D,260,eps,st);
            } else {
                launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
                launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_ffn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
            }
            launch_gemm_q4h64_batched_h16(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);

            cudaEventRecord(impl_->ev_ffn_start, st);
            cudaStreamWaitEvent(impl_->aux_stream, impl_->ev_ffn_start, 0);
            launch_tile16_pair512(L.ffn_gate_shexp, L.ffn_up_shexp, impl_->d_b_cur_h, impl_->d_b_sh_gate, impl_->d_b_sh_up, M, D, impl_->aux_stream);
            launch_silu_mul_fwht_128_h16(impl_->d_b_sh_gate, impl_->d_b_sh_up, impl_->d_b_sh_inter_h, M * 512, impl_->aux_stream);
            launch_gemm_q4h64_tile16_h16(L.ffn_down_shexp, impl_->d_b_sh_inter_h, impl_->d_b_sh_out, M, D, 512, 1.0f, impl_->aux_stream);
            if(!(fusion&2)) launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, M, 1, D, impl_->aux_stream);
            cudaEventRecord(impl_->ev_shexp_done, impl_->aux_stream);

            // The scalar is consumed on st after the auxiliary expert joins.
            if(fusion&2)
                launch_verify_router_gate(L.ffn_gate_inp,L.ffn_gate_inp_shexp,impl_->d_b_cur,
                                          impl_->d_b_router_log,impl_->d_b_sh_scalar,M,st);
            else launch_gemm_f32_batched(L.ffn_gate_inp, impl_->d_b_cur, impl_->d_b_router_log, M, 256, D, st);
            if (split_router) mark(off+3);
            cudaEvent_t down_ready=nullptr, gu_ready=nullptr;
            const LruState* pending=nullptr;
            if(impl_->lru && impl_->lru->fast && !impl_->lru->resident(il) && !impl_->routes && warp_pick && M>=2 && M<=8) {
                auto& c=*impl_->lru;
                fused_verify_router(impl_->d_b_router_log,impl_->d_b_top_ids,impl_->d_b_top_w,M,c.states+il,st,c.lite);
                if(c.joined) {
                    fast_lru(c.states+il,c.weights[il],impl_->d_b_top_ids,8*M,true,st,nullptr,nullptr,nullptr);
                } else if((c.early || c.group_blocks) && vf==3) {
                    // Grouping reads only IDs and weights from the router. A null
                    // pending state keeps GU unsplit and joins gu_ready before it.
                    if(c.early) pending=c.states+il;
                    gu_ready=c.gu;
                    prefetch_lru(c.states+il,c.weights[il],st,c.copy,c.start,c.gu,c.done,
                                 c.group_blocks ? c.group_blocks : 32,
                                 (M>=6 && impl_->verify_wide_blocks) ? impl_->verify_wide_blocks : impl_->verify_copy_blocks,
                                 impl_->verify_down_blocks);
                } else
                    fast_lru(c.states+il,c.weights[il],impl_->d_b_top_ids,8*M,true,st,c.copy,c.start,c.done);
                if(!c.joined) down_ready=c.done;
            } else {
                if (warp_pick) launch_router_verify256(impl_->d_b_router_log,impl_->d_b_top_ids,impl_->d_b_top_w,M,st);
                else launch_router_topk8_batched(impl_->d_b_router_log, impl_->d_b_top_ids, impl_->d_b_top_w, M, 256, st);
                impl_->record_ids(il, impl_->d_b_top_ids, M, st);
                impl_->cache_ids(il, impl_->d_b_top_ids, M, st);
            }
            mark(off+3+split_router);
            bool defer_fp32=false;
            const VerifyMoeOptions opts{vf, vp ? &events[off+4+split_router] : nullptr, down_ready, gu_ready, pending,
                                        (probe_pos()<0 && !g_probe_on) ? &defer_fp32 : nullptr};
            launch_moe_mixed_batched(
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                impl_->d_b_cur_h, impl_->d_b_top_ids, impl_->d_b_top_w,
                impl_->d_b_moe_inter, impl_->d_b_moe_inter_h, impl_->d_b_block_out, impl_->d_b_moe_dedup,
                L.moe_gu_is_q2h, L.moe_dn_is_q2h, M, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h, &opts);
            if(impl_->lru && M>impl_->lru->capacity[il]/8) CUDA_CHECK_VOID(impl_->lru->preserve(il,false,st));
            cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
            probe_copy(il, 12288, impl_->d_b_router_log, 256, M, st); probe_copy(il, 12544, impl_->d_b_top_ids, 8, M, st); probe_copy(il, 12552, impl_->d_b_block_out, D, M, st);
            probe_copy(il, 14600, impl_->d_b_cur_h, D / 2, M, st); probe_copy(il, 15624, impl_->d_b_top_w, 8, M, st);
            // Shared output is ready after ev_shexp_done on this stream.
            if (defer_fp32)
                launch_verify_dn_add(impl_->moe_part.part, impl_->d_b_block_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, M, D, st);
            else launch_shexp_gate_add_batched(impl_->d_b_block_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, M, D, st);
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
        }

        mark(stride*hdr_.n_layer);
        // 最終 HC Head + Batched LM Head + Batched Argmax (全 M トークン分)
        launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, impl_->hc_head_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
        launch_gemm_q4h64_batched_h16(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 256, 8192, 0.25f, st);
        launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 256, st);
        launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
        probe_copy((int)hdr_.n_layer, 0, impl_->d_b_cur, D, M, st);
        launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_b_logits, M, (int)hdr_.n_vocab, D, 1.0f, st);
        launch_sample_batched(impl_->d_b_logits, impl_->d_sample_params, impl_->d_recent_toks, impl_->d_b_argmax, M, (int)hdr_.n_vocab, st);
            mark(stride*hdr_.n_layer+1);
            CUDA_CHECK_VOID(cudaStreamEndCapture(st, &impl_->verify_graph[kv_bucket][M]));
            const double captured=graph_stats ? now_ms() : 0;
            CUDA_CHECK_VOID(cudaGraphInstantiate(&impl_->verify_graph_exec[kv_bucket][M], impl_->verify_graph[kv_bucket][M], nullptr, nullptr, 0));
            if(graph_stats) fprintf(stderr,"[VBuild] mode=%d M=%d bucket=%d live=%d capture=%.6f instantiate=%.6f\n",
                graph_mode,M,kv_bucket,int(live),captured-build_start,now_ms()-captured);
        }
        if (gput) cudaEventRecord(gev[2], st);
        CUDA_CHECK_VOID(cudaGraphLaunch(impl_->verify_graph_exec[kv_bucket][M], st));
        if (gput) cudaEventRecord(gev[3], st);
        CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->h_b_argmax, impl_->d_b_argmax, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK_VOID(cudaStreamSynchronize(st));
        impl_->write_ids(2, M, st);
        if (vp) {
            double ms[9]{};
            double attention_ms=0;
            for (size_t i=0; i+1<events.size(); ++i) {
                float elapsed = 0;
                if (cudaEventElapsedTime(&elapsed,events[i],events[i+1]) != cudaSuccess) {
                    fprintf(stderr, "[VBreak] incomplete layer markers\n");
                    break;
                }
                if (i/stride<hdr_.n_layer && i%stride==1 && !layers_[i/stride].is_recr) attention_ms+=elapsed;
                ms[i+2==events.size()?stride:i%stride] += elapsed;
            }
            if (std::getenv("PIPE2_VERIFY_LAYER_SPLIT"))
                fprintf(stderr,"[VLayer] %.6f %.6f\n",ms[1]-attention_ms,attention_ms);
            fprintf(stderr,"[VBreak] M=%d opt=%d",M,vf);
            for (int z=0;z<=stride;++z) fprintf(stderr," %.6f",ms[z]);
            fprintf(stderr,"\n");
        }
        if (probe_pos() >= 0 && pos <= probe_pos() - 1 && probe_pos() - 1 < pos + M) probe_dump(2, (int)hdr_.n_layer, M, pos, verify_toks);
        if (gput) { float ms = 0; cudaEventElapsedTime(&ms, gev[2], gev[3]); g_ver += ms; cur_M = std::min(M, 8); gm_ver[cur_M] += ms; gm_n[cur_M]++; }
        double tp2 = do_prof ? now_ms() : 0.0;
        if (do_prof) ms_verify += (tp2 - tp1);
        static FILE* trf = std::getenv("PIPE2_DF2_TRACE") ? fopen(std::getenv("PIPE2_DF2_TRACE"), "w") : nullptr;
        if (trf) {   // 照合用: 検証の各行の上位 2 件 (行 m は verify_toks[0..m] の次を予測する)
            const int V = (int)hdr_.n_vocab; static std::vector<float> lg; lg.resize((size_t)M * V);
            CUDA_CHECK_VOID(cudaMemcpy(lg.data(), impl_->d_b_logits, (size_t)M * V * sizeof(float), cudaMemcpyDeviceToHost));
            fprintf(trf, "V gen=%d pos=%d M=%d toks", n_gen, pos, M);
            for (int m = 0; m < M; ++m) fprintf(trf, " %d", verify_toks[m]);
            fprintf(trf, "\n");
            for (int m = 0; m < M; ++m) {
                const float* r = lg.data() + (size_t)m * V; int i1 = 0, i2 = -1;
                for (int v = 1; v < V; ++v) { if (r[v] > r[i1]) { i2 = i1; i1 = v; } else if (i2 < 0 || r[v] > r[i2]) i2 = v; }
                fprintf(trf, "  row %d pos %d argmax %d top1 %d %.5f top2 %d %.5f gap %.5f\n", m, pos + m + 1, impl_->h_b_argmax[m], i1, r[i1], i2, r[i2], r[i1] - r[i2]);
            }
            fflush(trf);
        }

        // 4. 照合: verify_toks[0] (=anchor) の予測は h_b_argmax[0]
        //          h_b_argmax[0] == verify_toks[1] なら採用!
        out_tokens[n_gen++] = anchor;
        int n_acc = 0;
        for (int j = 0; j < cur_draft; ++j) {
            int32_t pred = impl_->h_b_argmax[j];
            if (is_eos(pred)) {
                anchor = pred;
                goto commit_and_check_eos;
            }
            if (pred == verify_toks[j + 1] && n_gen < max_tokens) {
                out_tokens[n_gen++] = pred;
                n_acc++;
            } else {
                anchor = pred;
                goto commit_and_check_eos;
            }
        }
        // 全ドラフト採用！ボーナストークンは h_b_argmax[cur_draft]
        anchor = impl_->h_b_argmax[cur_draft];

    commit_and_check_eos:
        if (t2log) {
            const bool rejected = n_gen < max_tokens && n_acc < cur_draft && anchor != proposed_ids[n_acc];
            int second=-1, tied=0;
            if (rejected) {
                const float* scores=draft_scores.data()+(size_t)n_acc*98304;
                const int first=proposed_ids[n_acc];
                // Same strictly-greater reduction order as argmax_batched_kernel.
                int idx[256];
                for(int t=0;t<256;++t) {
                    idx[t]=-1;
                    for(int v=t;v<98304;v+=256)
                        if(v!=first && (idx[t]<0 || scores[v]>scores[idx[t]])) idx[t]=v;
                }
                for(int step=128;step;step>>=1)
                    for(int t=0;t<step;++t)
                        if(scores[idx[t+step]]>scores[idx[t]]) idx[t]=idx[t+step];
                second=idx[0];
                if (first<0 || first>=98304 || !(scores[first]>=scores[second])) second=-2;
                else for(int v=0;v<98304;++v)
                    if(v!=first && v!=second && scores[v]==scores[second]) ++tied;
            }
            fprintf(stderr,"[Rank2] %d %d %d %d %d %d %d",n_gen,cur_draft,n_acc,anchor,
                    int(is_eos(anchor)),second,tied);
            for(int j=0;j<proposed;++j) fprintf(stderr," %d",proposed_ids[j]);
            fprintf(stderr,"\n");
        }
        if (width_log && adapt && df2_conf_device()) {
            const int available = std::min(proposal_B, rem+1)-1;
            fprintf(stderr, "[Width] %d %d %d %d %.5f %.5f %d\n",
                n_iters, n_gen-1-n_acc, cur_draft, n_acc,
                n_acc < available ? h_conf[n_acc+1] : -1.f,
                cur_draft < available ? h_conf[cur_draft+1] : -1.f,
                n_acc == cur_draft && skipped >= 0 && n_gen < max_tokens ? skipped == anchor : -1);
        }
        tot_accepted += n_acc;
        int n_committed = n_acc + 1; // anchor + n_acc 個のドラフトがターゲットを通過確定！
        if (gput && cur_M) gm_com[cur_M] += n_committed;
        if (trf) { fprintf(trf, "C acc=%d committed=%d next_anchor=%d\n", n_acc, n_committed, anchor); fflush(trf); }

        // 5 & 6. Rollback + DFlash2 KV 注入を 1 本の CUDA Graph で一括実行！(100カーネル起動 -> 1 GraphLaunch!)
        double tp3 = do_prof ? now_ms() : 0.0;
        if (n_committed < M) {
            n_rollbacks++;
            impl_->tok_history.resize(hist_bak_len + n_committed);
            if (!impl_->rb_inj_graph_exec[n_committed]) {
                CUDA_CHECK_VOID(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                // d_conv_states / d_ssm_states は out-of-place Verify により無傷のため復元コピー不要！
                CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ple_conv_st, impl_->d_ple_conv_bak, 8192 * 9 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                if (hdr_.ple_layer < hdr_.n_layer && layers_[hdr_.ple_layer].ple_key) {
                    const auto& Lp = layers_[hdr_.ple_layer];
                    for (int m = 0; m < n_committed; ++m) {
                        launch_ple_fused_step(
                            impl_->d_ple_key_sav + (size_t)m * 8192, impl_->d_ple_val_sav + (size_t)m * D,
                            Lp.ple_norm_key, Lp.ple_norm_query, Lp.ple_norm_conv,
                            (const __nv_bfloat16*)Lp.ple_conv1d, impl_->d_ple_conv_st,
                            impl_->d_ple_res_sav + (size_t)m * 8192, eps, st);
                    }
                }
                for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
                    if (!layers_[il].is_recr) continue;
                    int gi = impl_->layer_to_gdn[il];
                    const auto& L = layers_[il];
                    launch_gdn_batched_step(
                        impl_->d_gdn_qkvz_sav + (size_t)gi * 8 * 12288,
                        impl_->d_gdn_ba_sav   + (size_t)gi * 8 * 64,
                        L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                        impl_->d_conv_states + (size_t)gi * 8192 * 3,
                        impl_->d_ssm_states  + (size_t)gi * 32 * 128 * 128,
                        impl_->d_b_qkv_conv, impl_->d_b_attn_mid, n_committed, eps, st);
                }
                impl_->df2.inject_context_dpos(impl_->d_b_tap_feats, n_committed, impl_->d_pos, st);
                CUDA_CHECK_VOID(cudaStreamEndCapture(st, &impl_->rb_inj_graph[n_committed]));
                CUDA_CHECK_VOID(cudaGraphInstantiate(&impl_->rb_inj_graph_exec[n_committed], impl_->rb_inj_graph[n_committed], nullptr, nullptr, 0));
            }
            if (gput) cudaEventRecord(gev[4], st);
            CUDA_CHECK_VOID(cudaGraphLaunch(impl_->rb_inj_graph_exec[n_committed], st));
            if (gput) { cudaEventRecord(gev[5], st); rb_pending = true; }
            if (do_prof) { CUDA_CHECK_VOID(cudaStreamSynchronize(st)); ms_rb += (now_ms() - tp3); }
        } else {
            if (!impl_->inj_only_graph_exec[n_committed]) {
                CUDA_CHECK_VOID(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                // 全ドラフト採用時のみ Verify 結果の GDN 状態を d_conv_bak / d_ssm_bak からコミット
                CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_conv_states, impl_->d_conv_bak, conv_bytes, cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_ssm_states,  impl_->d_ssm_bak,  ssm_bytes,  cudaMemcpyDeviceToDevice, st));
                impl_->df2.inject_context_dpos(impl_->d_b_tap_feats, n_committed, impl_->d_pos, st);
                CUDA_CHECK_VOID(cudaStreamEndCapture(st, &impl_->inj_only_graph[n_committed]));
                CUDA_CHECK_VOID(cudaGraphInstantiate(&impl_->inj_only_graph_exec[n_committed], impl_->inj_only_graph[n_committed], nullptr, nullptr, 0));
            }
            if (gput) cudaEventRecord(gev[4], st);
            CUDA_CHECK_VOID(cudaGraphLaunch(impl_->inj_only_graph_exec[n_committed], st));
            if (gput) { cudaEventRecord(gev[5], st); rb_pending = true; }
            if (do_prof) { CUDA_CHECK_VOID(cudaStreamSynchronize(st)); ms_inj += (now_ms() - tp3); }
        }
        pos += n_committed;
        if (pos == replay_end) {
            CUDA_CHECK_VOID(cudaStreamSynchronize(st));
            break;
        }
        n_iters++;
        if (sec_n) { ++sec_it; sec_acc += n_acc; sec_dr += cur_draft; if (n_gen >= sec_next) { sec_print("draft"); while (sec_next <= n_gen) sec_next += sec_n; } }

        // 適応ドラフト制御: 指定回数連続で採用 0 なら高速 M=1 CUDA Graph へ自動切替
        if (use_window) draft_window.observe(cur_draft, n_acc);
        if (resumes) after_resume += n_acc;
        const int left = max_tokens - n_gen;
        const int span = fallback.span(n_acc, left, cur_draft);
        if (on_branch) branch_acc+=n_acc;
        if (branch && !on_branch && n_acc<cur_draft && left>0 && !is_eos(anchor)) {
            ++branch_tries;
            if (impl_->h_b_argmax[8+n_acc]==anchor) {
                ++branch_hits;
                if (!span && left>1 && df2_conf_device()) {
                    const int count=std::min(proposed-n_acc-1,left-1);
                    int k=0;
                    for(;k<count;++k) {
                        const int j=n_acc+1+k;
                        if (branch==2 && !(h_conf[j+1]>=0.70f)) break;
                        pending_ids[k]=proposed_ids[j];
                    }
                    if (k>=(branch==2 ? 3 : 1)) pending=k;
                }
            }
        }
        if (span && !is_eos(anchor)) {
            if (sec_n && sec_it) sec_print("draft");
            ++switches;
            fb_at = n_gen;
            const bool resume = span < left;
            for (int i=0; i<span && !is_eos(anchor); ++i) {
                out_tokens[n_gen++] = anchor;
                ++plain;
                if (n_gen >= max_tokens) break;
                // step consumes exactly this anchor. The next anchor is uncommitted.
                impl_->bridge_step = resume;
                anchor = step(anchor,pos++);
                impl_->bridge_step = false;
                if (anchor < 0) return -1;
            }
            if (sec_n && n_gen > sec_g0) sec_print("plain");
            if (!resume || is_eos(anchor) || n_gen >= max_tokens) break;
            ++resumes;
            fb_at = -1;
            draft_window = pipe2::DraftWindow(window_mode == 2);
        }
    }

    if (t2log) {
        fprintf(stderr,"[RankEnd] %d %d %d",n_gen,tot_drafted,tot_accepted);
        for(int j=0;j<n_gen;++j) fprintf(stderr," %d",out_tokens[j]);
        fprintf(stderr,"\n");
    }
    if (branch) fprintf(stderr,"[Branch] %d %d %d %d\n",branch_tries,branch_hits,branch_count,branch_acc);
    // Finish any pending rollback/injection before returning even in quiet comparisons.
    const bool quiet_sync = std::getenv("PIPE2_DF2_QUIET_SYNC") != nullptr;
    if (quiet_sync) CUDA_CHECK_VOID(cudaStreamSynchronize(st));
    if (sec_n && n_gen > sec_g0) sec_print(fb_at >= 0 ? "plain-end" : "draft-end");
    if (sec_n) { printf("[DF2-SEC] 要求全体: 生成 %d トークン、DFlash2 で %d、draft なしの decode で %d\n", n_gen, n_gen - plain, plain); fflush(stdout); }
    if (!quiet_sync && std::getenv("PIPE2_DF2_COST")) fprintf(stderr, "[DF2Cost] measured=%d calls=%d drafted=%d accepted=%d\n", int(impl_->q4_cost_profile), cost_calls, tot_drafted, tot_accepted);
    if (sec_n || (fb && !quiet_sync)) fprintf(stderr, "[DF2Fallback] threshold=%d pause=%d generated=%d plain=%d switches=%d resumes=%d accepted_after=%d cycles=%d\n",
                              fallback.limit(),pause,n_gen,plain,switches,resumes,after_resume,n_iters);
    if (do_prof && n_iters > 0) {
        double tot_ms = ms_draft + ms_verify + ms_rb + ms_inj;
        double avg_tok = (double)(tot_accepted + n_iters) / (double)n_iters;
        printf("[DF2-PROF] B=%d iters=%d rb=%d acc=%d/%d (%.2f tok/iter) | draft=%.2f verify=%.2f rb=%.2f inj=%.2f | tot=%.2f ms/iter (%.1f tok/s)\n",
               B, n_iters, n_rollbacks, tot_accepted, tot_drafted, avg_tok,
               ms_draft / n_iters, ms_verify / n_iters, ms_rb / n_iters, ms_inj / n_iters,
               tot_ms / n_iters, (tot_accepted + n_iters) * 1000.0 / tot_ms);
        fflush(stdout);
    }

    if (use_window) fprintf(stderr, "[DF2Window] mode=%d cycles=%d shortened=%d proposals=%d verified=%d accepted=%d\n",
                            window_mode, n_iters, shortened, proposals, tot_drafted, tot_accepted);
    if (stats_drafted)  *stats_drafted  = tot_drafted;
    if (stats_accepted) *stats_accepted = tot_accepted;
    return n_gen;
}

void Pipe2Engine::profile_step(int32_t token_id, int pos) {
    if(impl_->lru && impl_->lru->adaptive) return;
    (void)token_id;
    impl_->qsa_len = -1;   // KV を書くが履歴は更新しない
    cudaStream_t st = impl_->stream;
    const int D = (int)hdr_.n_embd;
    const int hc = (int)hdr_.hc_mult;
    const float eps = hdr_.rms_eps;
    impl_->h_pos[0] = pos;
    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto timed = [&](auto fn) -> float {
        cudaEventRecord(e0, st);
        fn();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms;
    };

    float t_hc = 0, t_gdn_proj = 0, t_gdn_core = 0, t_attn = 0, t_moe_gu = 0, t_moe_dn = 0, t_shexp = 0, t_lm = 0;
    for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
        const auto& L = layers_[il];
        t_hc += timed([&]{
            launch_grouped_rms_norm_wht128_batched(impl_->d_res_hc, L.hc_attn_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_lo_inj, 1, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_lo_inj, impl_->d_b_lo_h, 1, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
        });
        if (L.is_recr) {
            int gi = impl_->layer_to_gdn[il];
            t_gdn_proj += timed([&]{
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, impl_->d_qkvz, 1, 12288, D, 1.0f, st);
                launch_gemv_bf16((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_cur, impl_->d_ba, 64, D, st);
            });
            t_gdn_core += timed([&]{
                launch_gdn_fused_step(impl_->d_qkvz, impl_->d_ba, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_conv_states + (size_t)gi * 8192 * 3,
                    impl_->d_ssm_states  + (size_t)gi * 32 * 128 * 128,
                    impl_->d_qkv_conv, impl_->d_attn_mid, eps, st);
            });
            t_gdn_proj += timed([&]{
                launch_fwht_128_h16(impl_->d_attn_mid, impl_->d_b_attn_mid_h, 1, 4096, st);
                launch_gemm_q4h64_tile16_h16(L.ssm_out, impl_->d_b_attn_mid_h, impl_->d_block_out, 1, D, 4096, 1.0f, st);
            });
        } else {
            int ai = impl_->layer_to_attn[il];
            t_attn += timed([&]{
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_q_full, 1, 8192, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_k, impl_->d_b_cur_h, impl_->d_k_cur,  1,  512, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_v, impl_->d_b_cur_h, impl_->d_v_cur,  1,  512, D, 1.0f, st);
                launch_qk_norm_rope(impl_->d_q_full, impl_->d_k_cur, impl_->d_attn_gate,
                    L.attn_q_norm, L.attn_k_norm, 16, 2, 256, 64, impl_->d_pos, hdr_.rope_freq_base, eps, st);
                size_t kv_layer_stride = (size_t)impl_->kv_rows * 2 * 4;
                launch_gqa_decode_step(impl_->d_q_full, impl_->d_k_cur, impl_->d_v_cur,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride, impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_attn_mid, impl_->d_pos, impl_->kv_rows, 1.0f / 16.0f, st);
                launch_mul_sigmoid_fwht_128_h16(impl_->d_attn_mid, impl_->d_attn_gate, impl_->d_b_attn_mid_h, 4096, st);
                launch_gemm_q4h64_tile16_h16(L.attn_output, impl_->d_b_attn_mid_h, impl_->d_block_out, 1, D, 4096, 1.0f, st);
            });
        }
        t_hc += timed([&]{
            launch_hc_post_combine(impl_->d_res_hc, impl_->d_block_out, impl_->d_lo_inj + 256, hc, D, st);
            launch_grouped_rms_norm_wht128_batched(impl_->d_res_hc, L.hc_ffn_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_lo_inj, 1, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_lo_inj, impl_->d_b_lo_h, 1, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
            launch_gemv_f32(L.ffn_gate_inp, impl_->d_cur, impl_->d_router_log, 256, D, st);
            launch_router_topk8(impl_->d_router_log, impl_->d_top_ids, impl_->d_top_w, 256, st);
            impl_->cache_ids(il, impl_->d_top_ids, 1, st);
        });
        t_moe_gu += timed([&]{
            launch_moe_mixed_batched(
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                impl_->d_b_cur_h, impl_->d_top_ids, impl_->d_top_w,
                impl_->d_moe_inter, impl_->d_b_moe_inter_h, impl_->d_block_out, nullptr,
                L.moe_gu_is_q2h, L.moe_dn_is_q2h, 1, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
        });
        t_shexp += timed([&]{
            launch_gemm_q4h64_tile16_h16(L.ffn_gate_shexp, impl_->d_b_cur_h, impl_->d_sh_gate, 1, 512, D, 1.0f, st);
            launch_gemm_q4h64_tile16_h16(L.ffn_up_shexp,   impl_->d_b_cur_h, impl_->d_sh_up,   1, 512, D, 1.0f, st);
            launch_silu_mul_fwht_128_h16(impl_->d_sh_gate, impl_->d_sh_up, impl_->d_b_sh_inter_h, 512, st);
            launch_gemm_q4h64_tile16_h16(L.ffn_down_shexp, impl_->d_b_sh_inter_h, impl_->d_sh_out, 1, D, 512, 1.0f, st);
            launch_gemv_f32(L.ffn_gate_inp_shexp, impl_->d_cur, impl_->d_sh_scalar, 1, D, st);
            launch_shexp_gate_add(impl_->d_block_out, impl_->d_sh_out, impl_->d_sh_scalar, D, st);
            launch_hc_post_combine(impl_->d_res_hc, impl_->d_block_out, impl_->d_lo_inj + 256, hc, D, st);
        });
    }
    t_lm = timed([&]{
        launch_grouped_rms_norm_wht128_batched(impl_->d_res_hc, impl_->hc_head_norm, impl_->d_xn, impl_->d_b_xn_h, 1, hc, D, eps, st);
        launch_gemm_q4h64_batched_h16(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_lo_inj, 1, 256, 8192, 0.25f, st);
        launch_hc_lo_silu_fwht_batched(impl_->d_lo_inj, impl_->d_b_lo_h, 1, 256, st);
        launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_xn, impl_->d_cur, impl_->d_b_cur_h, 1, D, st);
        launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_logits, 1, (int)hdr_.n_vocab, D, 1.0f, st);
        launch_argmax(impl_->d_logits, impl_->d_argmax, (int)hdr_.n_vocab, st);
    });
    float tot = t_hc + t_gdn_proj + t_gdn_core + t_attn + t_moe_gu + t_moe_dn + t_shexp + t_lm;
    printf("[PROFILE M=1] total=%.2f ms | HC+Router=%.2f GDN_proj=%.2f GDN_core=%.2f Attn=%.2f MoE_GU=%.2f MoE_DN=%.2f ShExp=%.2f LM_Head=%.2f\n",
           tot, t_hc, t_gdn_proj, t_gdn_core, t_attn, t_moe_gu, t_moe_dn, t_shexp, t_lm);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

void Pipe2Engine::profile_verify(int M, int pos) {
    if(impl_->lru && impl_->lru->adaptive) return;
    cudaStream_t st = impl_->stream;
    const int D = (int)hdr_.n_embd;
    const int hc = (int)hdr_.hc_mult;
    const float eps = hdr_.rms_eps;
    impl_->h_pos[0] = pos;
    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto timed = [&](auto fn) -> float {
        cudaEventRecord(e0, st);
        fn();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms;
    };

    float t_hc = 0, t_gdn_proj = 0, t_gdn_core = 0, t_attn = 0, t_moe_gu = 0, t_moe_dn = 0, t_shexp = 0, t_lm = 0;
    for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
        const auto& L = layers_[il];
        t_hc += timed([&]{
            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_attn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
        });
        if (L.is_recr) {
            int gi = impl_->layer_to_gdn[il];
            t_gdn_proj += timed([&]{
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, impl_->d_b_qkvz, M, 12288, D, 1.0f, st);
                launch_gemm_bf16_batched((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_b_cur, impl_->d_b_ba, M, 64, D, st);
            });
            t_gdn_core += timed([&]{
                launch_gdn_batched_step(
                    impl_->d_b_qkvz, impl_->d_b_ba, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_conv_states + (size_t)gi * 8192 * 3,
                    impl_->d_ssm_states  + (size_t)gi * 32 * 128 * 128,
                    impl_->d_b_qkv_conv, impl_->d_b_attn_mid, M, eps, st, impl_->d_w_fp16_scratch, false,
                    impl_->d_conv_bak + (size_t)gi * 8192 * 3,
                    impl_->d_ssm_bak  + (size_t)gi * 32 * 128 * 128);
            });
            t_gdn_proj += timed([&]{
                launch_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_mid_h, M, 4096, st);
                launch_gemm_q4h64_tile16_h16(L.ssm_out, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
            });
        } else {
            int ai = impl_->layer_to_attn[il];
            t_attn += timed([&]{
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_b_q_full, M, 8192, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_k, impl_->d_b_cur_h, impl_->d_b_k_cur,  M,  512, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_v, impl_->d_b_cur_h, impl_->d_b_v_cur,  M,  512, D, 1.0f, st);
                size_t kv_layer_stride = (size_t)impl_->kv_rows * 2 * 4;
                launch_full_attn_batched_step_dpos(
                    impl_->d_b_q_full, impl_->d_b_k_cur, impl_->d_b_v_cur, impl_->d_b_attn_gate,
                    L.attn_q_norm, L.attn_k_norm,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_b_attn_mid, M, impl_->d_pos, hdr_.rope_freq_base, eps, st);
                launch_mul_sigmoid_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_gate, impl_->d_b_attn_mid_h, M * 4096, st);
                launch_gemm_q4h64_tile16_h16(L.attn_output, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
            });
        }
        t_hc += timed([&]{
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_ffn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
            launch_gemm_f32_batched(L.ffn_gate_inp, impl_->d_b_cur, impl_->d_b_router_log, M, 256, D, st);
            launch_router_topk8_batched(impl_->d_b_router_log, impl_->d_b_top_ids, impl_->d_b_top_w, M, 256, st);
            impl_->cache_ids(il, impl_->d_b_top_ids, M, st);
        });
        t_moe_gu += timed([&]{
            launch_moe_mixed_batched(
                L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                impl_->d_b_cur_h, impl_->d_b_top_ids, impl_->d_b_top_w,
                impl_->d_b_moe_inter, impl_->d_b_moe_inter_h, impl_->d_b_block_out, impl_->d_b_moe_dedup,
                L.moe_gu_is_q2h, L.moe_dn_is_q2h, M, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
            if(impl_->lru && M>impl_->lru->capacity[il]/8) CUDA_CHECK_VOID(impl_->lru->preserve(il,false,st));
        });
        t_shexp += timed([&]{
            launch_gemm_q4h64_tile16_h16(L.ffn_gate_shexp, impl_->d_b_cur_h, impl_->d_b_sh_gate, M, 512, D, 1.0f, st);
            launch_gemm_q4h64_tile16_h16(L.ffn_up_shexp,   impl_->d_b_cur_h, impl_->d_b_sh_up,   M, 512, D, 1.0f, st);
            launch_silu_mul_fwht_128_h16(impl_->d_b_sh_gate, impl_->d_b_sh_up, impl_->d_b_sh_inter_h, M * 512, st);
            launch_gemm_q4h64_tile16_h16(L.ffn_down_shexp, impl_->d_b_sh_inter_h, impl_->d_b_sh_out, M, D, 512, 1.0f, st);
            launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, M, 1, D, st);
            launch_shexp_gate_add_batched(impl_->d_b_block_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, M, D, st);
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
        });
    }
    t_lm = timed([&]{
        launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, impl_->hc_head_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
        launch_gemm_q4h64_batched_h16(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 256, 8192, 0.25f, st);
        launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 256, st);
        launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
        launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_b_logits, M, (int)hdr_.n_vocab, D, 1.0f, st);
        launch_argmax_batched(impl_->d_b_logits, impl_->d_b_argmax, M, (int)hdr_.n_vocab, st);
    });
    float tot = t_hc + t_gdn_proj + t_gdn_core + t_attn + t_moe_gu + t_moe_dn + t_shexp + t_lm;
    printf("[PROFILE M=%d] total=%.2f ms | HC+Router=%.2f GDN_proj=%.2f GDN_core=%.2f Attn=%.2f MoE_All=%.2f ShExp=%.2f LM_Head=%.2f\n",
           M, tot, t_hc, t_gdn_proj, t_gdn_core, t_attn, t_moe_gu, t_shexp, t_lm);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// ---- 共通 QSA verify (M=2〜8、PIPE2_QSA_VERIFY=1、既定オフ。2026-12-15 段 1) ----
// DFlash2 の verify と同じ 40 層の一括処理だが、DFlash2 のタップ・ドラフト・注入は無い。入力は呼び出し側が与える教師強制のトークン列。
// verify: Attention の履歴は pooled の確定長より先だけを書き、輪は書かない。GDN は out-of-place (d_conv_bak / d_ssm_bak)、PLE は d_ple_conv_bak に退避。
// commit(n): n == M は GDN の状態を bak からコピー、n < M は PLE を戻して先頭 n 行を保存した入力から再計算。輪へは先頭 n 行の生キーだけを書く。
bool Pipe2Engine::qsa_verify_enable() {
    if(impl_->lru && impl_->lru->adaptive) return false;
    if (!impl_->qdec) return false;
    if (!qsa_verify_alloc(impl_->qdec)) return false;
    size_t before = 0, tot = 0, after = 0; cudaMemGetInfo(&before, &tot);
    auto al = [&](void** p, size_t bytes) { if (*p) return true; return cudaMalloc(p, bytes) == cudaSuccess && cudaMemset(*p, 0, bytes) == cudaSuccess; };
    bool ok = true;
    ok = ok && al((void**)&impl_->d_conv_bak, (size_t)impl_->n_gdn * 8192 * 3 * sizeof(float)) && al((void**)&impl_->d_ssm_bak, (size_t)impl_->n_gdn * 32 * 128 * 128 * sizeof(float))
        && al((void**)&impl_->d_ple_conv_bak, 8192 * 9 * sizeof(float)) && al((void**)&impl_->d_gdn_qkvz_sav, (size_t)impl_->n_gdn * 8 * 12288 * sizeof(float))
        && al((void**)&impl_->d_gdn_ba_sav, (size_t)impl_->n_gdn * 8 * 64 * sizeof(float)) && al((void**)&impl_->d_ple_key_sav, 8 * 8192 * sizeof(float))
        && al((void**)&impl_->d_ple_val_sav, 8 * 2048 * sizeof(float)) && al((void**)&impl_->d_ple_res_sav, 8 * 8192 * sizeof(float))
        && al((void**)&impl_->d_b_logits, 8 * (size_t)hdr_.n_vocab * sizeof(float)) && al((void**)&impl_->d_b_argmax, 16 * sizeof(int32_t));
    if (ok && !impl_->h_b_argmax) ok = cudaHostAlloc(&impl_->h_b_argmax, 16 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess;
    for (auto& e : impl_->qv_ev) if (ok && !e) ok = cudaEventCreate(&e) == cudaSuccess;
    if (!ok) { fprintf(stderr, "[Pipe2] QSA verify: 作業領域の確保に失敗 (%s)\n", cudaGetErrorString(cudaGetLastError())); return false; }
    cudaMemGetInfo(&after, &tot);
    impl_->qv_extra_bytes = before > after ? before - after : 0;
    impl_->qv_on = true;
    printf("[Pipe2] PIPE2_QSA_VERIFY: 有効 (M=2〜%d の教師強制 verify、追加 VRAM 約 %.1f MiB + 履歴用 %.1f MiB。DFlash2・MTP とは未接続)\n",
           kQsaVerifyMaxM, impl_->qv_extra_bytes / 1048576.0, qsa_verify_bytes(impl_->qdec) / 1048576.0);
    return true;
}

// toks[0..M) を位置 pos から検証する (行 m は位置 pos+m の入力)。argmax_out[m] = 行 m の予測 (位置 pos+m+1 のトークン)。確定 (qsa_verify_commit) まで状態は確定しない
int Pipe2Engine::qsa_verify_forced(const int32_t* toks, int M, int pos, int32_t* argmax_out) {
    if (!impl_->qv_on) { fprintf(stderr, "[Pipe2] QSA verify: 無効 (PIPE2_QSA_VERIFY=1)\n"); return -1; }
    if (impl_->qv_M != 0) { fprintf(stderr, "[Pipe2] QSA verify: 前の窓 (位置 %d、%d 行) が確定していない\n", impl_->qv_pos, impl_->qv_M); return -2; }
    if (!toks || !argmax_out || !qsa_verify_window_ok(impl_->qsa_len, pos, M, impl_->max_ctx)) {
        fprintf(stderr, "[Pipe2] QSA verify: 窓が不正または履歴が揃っていない (位置 %d、M=%d、履歴 %d、上限 %d)\n", pos, M, impl_->qsa_len, impl_->max_ctx); return -3;
    }
    cudaStream_t st = impl_->stream;
    const int D = (int)hdr_.n_embd, hc = (int)hdr_.hc_mult; const float eps = hdr_.rms_eps;
    impl_->h_pos[0] = pos;
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    // 入力の埋め込みと PLE のメモ (generate_dflash2 の verify と同じ手順。履歴は確定で戻す)
    const size_t hist_bak_len = impl_->tok_history.size();
    for (int m = 0; m < M; ++m) {
        const int32_t tid = toks[m];
        float* emb_dst = impl_->h_b_emb + (size_t)m * D;
        if (impl_->h_tok_embd) { const uint16_t* row = impl_->h_tok_embd + (size_t)tid * D; for (int i = 0; i < D; ++i) emb_dst[i] = bf16_to_f32(row[i]); }
        else memset(emb_dst, 0, D * sizeof(float));
        float* ple_dst = impl_->h_b_ple + (size_t)m * D;
        if (impl_->h_ple4) {
            int32_t ctx_tok[3]; ctx_tok[0] = tid; bool cut = false;
            for (int s2 = 1; s2 < 3; ++s2) {
                int idx_h = (int)impl_->tok_history.size() - s2;
                int32_t t = (cut || idx_h < 0) ? (int32_t)hdr_.ple_eos_id : impl_->tok_history[idx_h];
                if (t == (int32_t)hdr_.ple_eos_id) cut = true;
                ctx_tok[s2] = cut ? (int32_t)hdr_.ple_eos_id : t;
            }
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)(int64_t)ctx_tok[0] * hdr_.ple_multipliers[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx_tok[j] * hdr_.ple_multipliers[j];
                int base = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    int h_i = base + g;
                    uint64_t row_idx = (mixed % hdr_.ple_head_vocab_sizes[h_i]) + hdr_.ple_head_offsets[h_i];
                    const uint8_t* rp = impl_->h_ple4 + row_idx * 72; float* dst = ple_dst + h_i * 128;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t* bp = rp + b * 18; uint16_t d16; memcpy(&d16, bp, 2); float d = fp16_to_f32(d16);
                        for (int k = 0; k < 16; ++k) { uint8_t v = bp[2 + k]; dst[b * 32 + k] = (float)((int)(v & 0x0F) - 8) * d; dst[b * 32 + k + 16] = (float)((int)(v >> 4) - 8) * d; }
                    }
                }
            }
        } else memset(ple_dst, 0, D * sizeof(float));
        impl_->tok_history.push_back(tid);
    }
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_b_cur, impl_->h_b_emb, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_b_ple_emb, impl_->h_b_ple, (size_t)M * D * sizeof(float), cudaMemcpyHostToDevice, st));
    const bool dense_win = qsa_verify_all_dense(pos, M);
    const int var = dense_win ? 0 : 1;
    if (g_probe_on || !impl_->qv_graph_exec[var][M]) {   // 診断の採取中は Graph を使わず同じカーネルを順に起動する
        if (!g_probe_on) CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_broadcast_emb_to_hc(impl_->d_b_cur, impl_->d_b_res_hc, M, hc, D, st);
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_ple_conv_bak, impl_->d_ple_conv_st, 8192 * 9 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            const auto& L = layers_[il];
            probe_x(il, 0, impl_->d_b_res_hc, hc * D, M, st);
            if (L.has_ple && L.ple_key) {
                launch_fwht_128_h16(impl_->d_b_ple_emb, impl_->d_b_ple_emb_h, M, D, st);
                launch_gemm_q4h64_batched_h16(L.ple_key,   impl_->d_b_ple_emb_h, impl_->d_b_ple_key, M, 8192, D, 1.0f, st);
                launch_gemm_q4h64_batched_h16(L.ple_value, impl_->d_b_ple_emb_h, impl_->d_b_ple_val, M, D,    D, 1.0f, st);
                CUDA_CHECK(cudaMemcpyAsync(impl_->d_ple_key_sav, impl_->d_b_ple_key, (size_t)M * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(impl_->d_ple_val_sav, impl_->d_b_ple_val, (size_t)M * D    * sizeof(float), cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(impl_->d_ple_res_sav, impl_->d_b_res_hc,  (size_t)M * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                for (int m = 0; m < M; ++m)
                    launch_ple_fused_step(impl_->d_b_ple_key + (size_t)m * 8192, impl_->d_b_ple_val + (size_t)m * D, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                        (const __nv_bfloat16*)L.ple_conv1d, impl_->d_ple_conv_st, impl_->d_b_res_hc + (size_t)m * 8192, eps, st);
            }
            if (L.has_ple && L.ple_key) probe_x(il, 18201, impl_->d_b_res_hc, hc * D, M, st);
            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_attn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
            probe_x(il, 8192, impl_->d_b_cur, D, M, st); probe_x(il, 15632, impl_->d_b_lo_inj, 260, M, st);
            if (L.is_recr) {
                int gi = impl_->layer_to_gdn[il];
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, impl_->d_b_qkvz, M, 12288, D, 1.0f, st);
                launch_gemm_bf16_batched((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_b_cur, impl_->d_b_ba, M, 64, D, st);
                CUDA_CHECK(cudaMemcpyAsync(impl_->d_gdn_qkvz_sav + (size_t)gi * 8 * 12288, impl_->d_b_qkvz, (size_t)M * 12288 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(impl_->d_gdn_ba_sav   + (size_t)gi * 8 * 64,    impl_->d_b_ba,   (size_t)M * 64    * sizeof(float), cudaMemcpyDeviceToDevice, st));
                probe_x(il, 26393, impl_->d_b_qkvz, 12288, M, st); probe_x(il, 38681, impl_->d_b_ba, 64, M, st);
                launch_gdn_batched_step(impl_->d_b_qkvz, impl_->d_b_ba, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_conv_states + (size_t)gi * 8192 * 3, impl_->d_ssm_states + (size_t)gi * 32 * 128 * 128,
                    impl_->d_b_qkv_conv, impl_->d_b_attn_mid, M, eps, st, impl_->d_w_fp16_scratch, false,
                    impl_->d_conv_bak + (size_t)gi * 8192 * 3, impl_->d_ssm_bak + (size_t)gi * 32 * 128 * 128);
                probe_x(il, 39705, impl_->d_b_attn_mid, 4096, M, st);
                launch_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_mid_h, M, 4096, st);
                launch_gemm_q4h64_tile16_h16(L.ssm_out, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
            } else {
                int ai = impl_->layer_to_attn[il];
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_b_q_full, M, 8192, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_k, impl_->d_b_cur_h, impl_->d_b_k_cur,  M,  512, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_v, impl_->d_b_cur_h, impl_->d_b_v_cur,  M,  512, D, 1.0f, st);
                size_t kv_layer_stride = (size_t)impl_->kv_rows * 2 * 4;
                probe_x(il, 26393, impl_->d_b_q_full, 8192, M, st); probe_x(il, 38681, impl_->d_b_k_cur, 512, M, st); probe_x(il, 39193, impl_->d_b_v_cur, 512, M, st);
                launch_full_attn_qsa_verify_dpos(impl_->qdec, ai, impl_->d_b_cur, L.ix_q, L.ix_k, L.ix_qn, L.ix_kn,
                    impl_->d_b_q_full, impl_->d_b_k_cur, impl_->d_b_v_cur, impl_->d_b_attn_gate, L.attn_q_norm, L.attn_k_norm,
                    impl_->d_k_cache + (size_t)ai * kv_layer_stride, impl_->d_v_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_b_attn_mid, M, impl_->d_pos, hdr_.rope_freq_base, eps, dense_win, st);
                probe_x(il, 39705, impl_->d_b_attn_mid, 4096, M, st);
                launch_mul_sigmoid_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_gate, impl_->d_b_attn_mid_h, M * 4096, st);
                launch_gemm_q4h64_tile16_h16(L.attn_output, impl_->d_b_attn_mid_h, impl_->d_b_block_out, M, D, 4096, 1.0f, st);
            }
            probe_x(il, 10240, impl_->d_b_block_out, D, M, st);
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_ffn_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
            probe_x(il, 15892, impl_->d_b_lo_inj, 260, M, st); probe_x(il, 14600, impl_->d_b_cur_h, D / 2, M, st);
            cudaEventRecord(impl_->ev_ffn_start, st);
            cudaStreamWaitEvent(impl_->aux_stream, impl_->ev_ffn_start, 0);
            launch_gemm_q4h64_tile16_h16(L.ffn_gate_shexp, impl_->d_b_cur_h, impl_->d_b_sh_gate, M, 512, D, 1.0f, impl_->aux_stream);
            launch_gemm_q4h64_tile16_h16(L.ffn_up_shexp,   impl_->d_b_cur_h, impl_->d_b_sh_up,   M, 512, D, 1.0f, impl_->aux_stream);
            launch_silu_mul_fwht_128_h16(impl_->d_b_sh_gate, impl_->d_b_sh_up, impl_->d_b_sh_inter_h, M * 512, impl_->aux_stream);
            launch_gemm_q4h64_tile16_h16(L.ffn_down_shexp, impl_->d_b_sh_inter_h, impl_->d_b_sh_out, M, D, 512, 1.0f, impl_->aux_stream);
            launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, M, 1, D, impl_->aux_stream);
            cudaEventRecord(impl_->ev_shexp_done, impl_->aux_stream);
            launch_gemm_f32_batched(L.ffn_gate_inp, impl_->d_b_cur, impl_->d_b_router_log, M, 256, D, st);
            launch_router_topk8_batched(impl_->d_b_router_log, impl_->d_b_top_ids, impl_->d_b_top_w, M, 256, st);
            impl_->cache_ids(il, impl_->d_b_top_ids, M, st);
            launch_moe_mixed_batched(L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, impl_->d_b_cur_h, impl_->d_b_top_ids, impl_->d_b_top_w,
                impl_->d_b_moe_inter, impl_->d_b_moe_inter_h, impl_->d_b_block_out, impl_->d_b_moe_dedup, L.moe_gu_is_q2h, L.moe_dn_is_q2h, M, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
            if(impl_->lru && M>impl_->lru->capacity[il]/8) CUDA_CHECK_VOID(impl_->lru->preserve(il,false,st));
            probe_x(il, 12288, impl_->d_b_router_log, 256, M, st); probe_x(il, 12544, impl_->d_b_top_ids, 8, M, st); probe_x(il, 15624, impl_->d_b_top_w, 8, M, st); probe_x(il, 12552, impl_->d_b_block_out, D, M, st);
            cudaStreamWaitEvent(st, impl_->ev_shexp_done, 0);
            probe_x(il, 16152, impl_->d_b_sh_out, D, M, st); probe_x(il, 18200, impl_->d_b_sh_scalar, 1, M, st);
            launch_shexp_gate_add_batched(impl_->d_b_block_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, M, D, st);
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, M, hc, D, 260, st);
        }
        launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, impl_->hc_head_norm, impl_->d_b_xn, impl_->d_b_xn_h, M, hc, D, eps, st);
        probe_x((int)hdr_.n_layer, 2048, impl_->d_b_res_hc, hc * D, M, st); probe_x((int)hdr_.n_layer, 10240, impl_->d_b_xn, hc * D, M, st);
        launch_gemm_q4h64_batched_h16(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_b_lo_inj, M, 256, 8192, 0.25f, st);
        launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, M, 256, st);
        launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, M, D, st);
        probe_x((int)hdr_.n_layer, 0, impl_->d_b_cur, D, M, st);
        launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_b_logits, M, (int)hdr_.n_vocab, D, 1.0f, st);
        launch_argmax_batched(impl_->d_b_logits, impl_->d_b_argmax, M, (int)hdr_.n_vocab, st);
        if (!g_probe_on) {
            CUDA_CHECK(cudaStreamEndCapture(st, &impl_->qv_graph[var][M]));
            CUDA_CHECK(cudaGraphInstantiate(&impl_->qv_graph_exec[var][M], impl_->qv_graph[var][M], nullptr, nullptr, 0));
        }
    }
    impl_->qsa_len = -1;   // 確定するまで履歴は欠落扱い
    cudaEventRecord(impl_->qv_ev[0], st);
    if (!g_probe_on) CUDA_CHECK(cudaGraphLaunch(impl_->qv_graph_exec[var][M], st));
    cudaEventRecord(impl_->qv_ev[1], st);
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_b_argmax, impl_->d_b_argmax, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaEventElapsedTime(&impl_->qv_ms_verify, impl_->qv_ev[0], impl_->qv_ev[1]);
    impl_->qv_sum_verify[M] += impl_->qv_ms_verify; impl_->qv_cnt_verify[M]++;
    for (int m = 0; m < M; ++m) argmax_out[m] = impl_->h_b_argmax[m];
    impl_->qv_pos = pos; impl_->qv_M = M; impl_->qv_hist = (int)hist_bak_len; impl_->qv_dense_win = dense_win;
    return 0;
}

// 先頭 n 行 (1〜M) を確定する。n == M は全採用、n < M は部分却下 (ロールバック)。戻り値 0 = 成功
int Pipe2Engine::qsa_verify_commit(int n) {
    if (!impl_->qv_on || impl_->qv_M == 0) { fprintf(stderr, "[Pipe2] QSA verify: 確定する窓が無い\n"); return -1; }
    const int M = impl_->qv_M, pos = impl_->qv_pos;
    if (!qsa_verify_commit_ok(n, M)) { fprintf(stderr, "[Pipe2] QSA verify: 確定行数 %d が不正 (M=%d)\n", n, M); return -2; }
    cudaStream_t st = impl_->stream;
    const int D = (int)hdr_.n_embd; const float eps = hdr_.rms_eps;
    impl_->h_pos[0] = pos;
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    if (!impl_->qc_graph_exec[M][n]) {
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int ai = 0; ai < impl_->n_attn; ++ai) qsa_dec_verify_commit(impl_->qdec, ai, n, impl_->d_pos, st);
        if (n == M) {   // 全採用: verify の GDN の結果をそのまま確定
            CUDA_CHECK(cudaMemcpyAsync(impl_->d_conv_states, impl_->d_conv_bak, (size_t)impl_->n_gdn * 8192 * 3 * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(impl_->d_ssm_states,  impl_->d_ssm_bak,  (size_t)impl_->n_gdn * 32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        } else {        // 部分却下: PLE を戻し、保存した入力から先頭 n 行だけで GDN / PLE を再計算 (d_conv_states / d_ssm_states は verify で無傷)
            CUDA_CHECK(cudaMemcpyAsync(impl_->d_ple_conv_st, impl_->d_ple_conv_bak, 8192 * 9 * sizeof(float), cudaMemcpyDeviceToDevice, st));
            if (hdr_.ple_layer < hdr_.n_layer && layers_[hdr_.ple_layer].ple_key) {
                const auto& Lp = layers_[hdr_.ple_layer];
                for (int m = 0; m < n; ++m)
                    launch_ple_fused_step(impl_->d_ple_key_sav + (size_t)m * 8192, impl_->d_ple_val_sav + (size_t)m * D, Lp.ple_norm_key, Lp.ple_norm_query, Lp.ple_norm_conv,
                        (const __nv_bfloat16*)Lp.ple_conv1d, impl_->d_ple_conv_st, impl_->d_ple_res_sav + (size_t)m * 8192, eps, st);
            }
            for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
                if (!layers_[il].is_recr) continue;
                int gi = impl_->layer_to_gdn[il]; const auto& L = layers_[il];
                launch_gdn_batched_step(impl_->d_gdn_qkvz_sav + (size_t)gi * 8 * 12288, impl_->d_gdn_ba_sav + (size_t)gi * 8 * 64, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_conv_states + (size_t)gi * 8192 * 3, impl_->d_ssm_states + (size_t)gi * 32 * 128 * 128, impl_->d_b_qkv_conv, impl_->d_b_attn_mid, n, eps, st);
            }
        }
        CUDA_CHECK(cudaStreamEndCapture(st, &impl_->qc_graph[M][n]));
        CUDA_CHECK(cudaGraphInstantiate(&impl_->qc_graph_exec[M][n], impl_->qc_graph[M][n], nullptr, nullptr, 0));
    }
    cudaEventRecord(impl_->qv_ev[2], st);
    CUDA_CHECK(cudaGraphLaunch(impl_->qc_graph_exec[M][n], st));
    cudaEventRecord(impl_->qv_ev[3], st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaEventElapsedTime(&impl_->qv_ms_commit, impl_->qv_ev[2], impl_->qv_ev[3]);
    if (n == M) { impl_->qv_sum_commit_full[M] += impl_->qv_ms_commit; impl_->qv_cnt_full[M]++; } else { impl_->qv_sum_commit_part[M] += impl_->qv_ms_commit; impl_->qv_cnt_part[M]++; }
    impl_->tok_history.resize(impl_->qv_hist + n);
    impl_->qsa_len = qsa_verify_len_after(pos, n);
    impl_->qv_last_n = n; impl_->qv_last_M = M; impl_->qv_M = 0;
    return 0;
}

// 照合・測定用。what 0 = 有効か、1 = 追加 VRAM (バイト)、2 = 直近の [verify ms, commit ms, M, n]、3 = M ごとの [verify 平均 ms, 回数, 全採用の commit 平均 ms, 回数, 部分却下の commit 平均 ms, 回数] (out[(M-2)*6..])、
//  4 = 確定待ちの窓の行数、5 = 行 n の logits (out に n_vocab 個)、6 = NaN で履歴・輪を埋める
int Pipe2Engine::qsa_verify_info(int what, int arg, double* out) {
    if (what == 0) return impl_->qv_on ? 1 : 0;
    if (!impl_->qv_on) return 0;
    if (what == 1) { if (out) out[0] = (double)impl_->qv_extra_bytes; return 1; }
    if (what == 2) { if (out) { out[0] = impl_->qv_ms_verify; out[1] = impl_->qv_ms_commit; out[2] = impl_->qv_last_M; out[3] = impl_->qv_last_n; } return 4; }
    if (what == 3) {
        if (!out) return 0;
        for (int M = 2; M <= 8; ++M) {
            double* o = out + (M - 2) * 6;
            o[0] = impl_->qv_cnt_verify[M] ? impl_->qv_sum_verify[M] / impl_->qv_cnt_verify[M] : 0; o[1] = impl_->qv_cnt_verify[M];
            o[2] = impl_->qv_cnt_full[M] ? impl_->qv_sum_commit_full[M] / impl_->qv_cnt_full[M] : 0; o[3] = impl_->qv_cnt_full[M];
            o[4] = impl_->qv_cnt_part[M] ? impl_->qv_sum_commit_part[M] / impl_->qv_cnt_part[M] : 0; o[5] = impl_->qv_cnt_part[M];
        }
        return 42;
    }
    if (what == 4) return impl_->qv_M;
    if (what == 6) return qsa_dec_poison(impl_->qdec) ? 1 : 0;
    if (what == 7) return qsa_verify_poison(impl_->qdec, 0, 0) ? 1 : 0;      // verify の前: 仮置き領域を全部 NaN
    if (what == 8) return qsa_verify_poison(impl_->qdec, 1, arg) ? 1 : 0;    // verify の後・commit の前: 却下行 (行 arg 以降) の生キーを NaN
    return 0;
}
int Pipe2Engine::qsa_verify_logits(int row, float* out) {
    if (!impl_->qv_on || !out || row < 0 || row >= 8) return 0;
    return cudaMemcpy(out, impl_->d_b_logits + (size_t)row * hdr_.n_vocab, (size_t)hdr_.n_vocab * 4, cudaMemcpyDeviceToHost) == cudaSuccess ? (int)hdr_.n_vocab : 0;
}
int Pipe2Engine::qsa_verify_read(int what, int layer, void* out, int n) { return qsa_dec_read_verify(impl_->qdec, what, layer, out, n); }

bool Pipe2Engine::init_parallel(int n_slots, int slot_ctx) {
    if(impl_->lru && impl_->lru->adaptive) return false;
    if (impl_->qdec) { fprintf(stderr, "[Pipe2] PIPE2_QSA_DECODE=1 は並列経路に未対応\n"); return false; }
    if (n_slots < 1 || n_slots > 16) return false;
    impl_->n_par_slots  = n_slots;
    impl_->par_slot_ctx = slot_ctx;
    size_t conv_slot = (size_t)impl_->n_gdn * 8192 * 3;
    size_t ssm_slot  = (size_t)impl_->n_gdn * 32 * 128 * 128;
    size_t kv_slot   = (size_t)impl_->n_attn * slot_ctx * 2 * 4;
    CUDA_CHECK(cudaMalloc(&impl_->d_p_conv_states, (size_t)n_slots * conv_slot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_ssm_states,  (size_t)n_slots * ssm_slot  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_ple_conv_st, (size_t)n_slots * 8192 * 9  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_k_cache,     (size_t)n_slots * kv_slot   * sizeof(BlockQ4H64)));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_v_cache,     (size_t)n_slots * kv_slot   * sizeof(BlockQ4H64)));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_logits,      (size_t)n_slots * hdr_.n_vocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_argmax,      (size_t)n_slots * sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_p_argmax,   (size_t)n_slots * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&impl_->d_p_pos,         (size_t)n_slots * sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&impl_->h_p_pos,      (size_t)n_slots * sizeof(int32_t), cudaHostAllocDefault));
    impl_->par_tok_history.assign(n_slots, {});
    reset_parallel();
    printf("[Pipe2-PAR] initialized %d parallel slots x %d ctx (RotG4 4-bit KV + GDN states = %.1f MiB)\n",
           n_slots, slot_ctx,
           ((double)n_slots * (conv_slot * 4 + ssm_slot * 4 + 8192 * 9 * 4 + kv_slot * 2 * sizeof(BlockQ4H64) + hdr_.n_vocab * 4)) / (1024.0 * 1024.0));
    return true;
}

void Pipe2Engine::reset_parallel() {
    if (impl_->n_par_slots <= 0) return;
    int S = impl_->n_par_slots;
    CUDA_CHECK_VOID(cudaMemset(impl_->d_p_conv_states, 0, (size_t)S * impl_->n_gdn * 8192 * 3 * sizeof(float)));
    CUDA_CHECK_VOID(cudaMemset(impl_->d_p_ssm_states,  0, (size_t)S * impl_->n_gdn * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK_VOID(cudaMemset(impl_->d_p_ple_conv_st, 0, (size_t)S * 8192 * 9 * sizeof(float)));
    for (int s = 0; s < S; ++s) impl_->par_tok_history[s].clear();
}

void Pipe2Engine::reset_parallel_slot(int slot) {
    if (slot < 0 || slot >= impl_->n_par_slots) return;
    size_t conv_slot = (size_t)impl_->n_gdn * 8192 * 3;
    size_t ssm_slot  = (size_t)impl_->n_gdn * 32 * 128 * 128;
    CUDA_CHECK_VOID(cudaMemsetAsync(impl_->d_p_conv_states + (size_t)slot * conv_slot, 0, conv_slot * sizeof(float), impl_->stream));
    CUDA_CHECK_VOID(cudaMemsetAsync(impl_->d_p_ssm_states  + (size_t)slot * ssm_slot,  0, ssm_slot  * sizeof(float), impl_->stream));
    CUDA_CHECK_VOID(cudaMemsetAsync(impl_->d_p_ple_conv_st + (size_t)slot * 8192 * 9,  0, 8192 * 9  * sizeof(float), impl_->stream));
    impl_->par_tok_history[slot].clear();
}

void Pipe2Engine::step_parallel(const int32_t* token_ids, const int32_t* pos_ids, int32_t* out_ids) {
    cudaStream_t st = impl_->stream;
    const int S  = impl_->n_par_slots;
    const int D  = (int)hdr_.n_embd;
    const int hc = (int)hdr_.hc_mult;
    const float eps = hdr_.rms_eps;

    for (int s = 0; s < S; ++s) {
        int32_t tid = token_ids[s];
        impl_->h_p_pos[s] = pos_ids[s];
        float* emb_dst = impl_->h_b_emb + (size_t)s * D;
        if (impl_->h_tok_embd) {
            const uint16_t* row = impl_->h_tok_embd + (size_t)tid * D;
            for (int i = 0; i < D; ++i) emb_dst[i] = bf16_to_f32(row[i]);
        } else {
            memset(emb_dst, 0, D * sizeof(float));
        }
        float* ple_dst = impl_->h_b_ple + (size_t)s * D;
        if (impl_->h_ple4) {
            auto& hist = impl_->par_tok_history[s];
            int32_t ctx_tok[3];
            ctx_tok[0] = tid;
            bool cut = false;
            for (int k = 1; k < 3; ++k) {
                int idx_h = (int)hist.size() - k;
                int32_t t = (cut || idx_h < 0) ? (int32_t)hdr_.ple_eos_id : hist[idx_h];
                if (t == (int32_t)hdr_.ple_eos_id) cut = true;
                ctx_tok[k] = cut ? (int32_t)hdr_.ple_eos_id : t;
            }
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)(int64_t)ctx_tok[0] * hdr_.ple_multipliers[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx_tok[j] * hdr_.ple_multipliers[j];
                int base = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    int h_i = base + g;
                    uint64_t row_idx = (mixed % hdr_.ple_head_vocab_sizes[h_i]) + hdr_.ple_head_offsets[h_i];
                    const uint8_t* rp = impl_->h_ple4 + row_idx * 72;
                    float* dst = ple_dst + h_i * 128;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t* bp = rp + b * 18;
                        uint16_t d16; memcpy(&d16, bp, 2);
                        float d = fp16_to_f32(d16);
                        for (int k = 0; k < 16; ++k) {
                            uint8_t v = bp[2 + k];
                            dst[b * 32 + k]      = (float)((int)(v & 0x0F) - 8) * d;
                            dst[b * 32 + k + 16] = (float)((int)(v >> 4)   - 8) * d;
                        }
                    }
                }
            }
            hist.push_back(tid);
        } else {
            memset(ple_dst, 0, D * sizeof(float));
        }
    }

    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_p_pos, impl_->h_p_pos, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_cur, impl_->h_b_emb, (size_t)S * D * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->d_b_ple_emb, impl_->h_b_ple, (size_t)S * D * sizeof(float), cudaMemcpyHostToDevice, st));

    if (!impl_->par_graph_exec) {
        const size_t conv_slot_stride = (size_t)impl_->n_gdn * 8192 * 3;
        const size_t ssm_slot_stride  = (size_t)impl_->n_gdn * 32 * 128 * 128;
        const size_t kv_layer_stride  = (size_t)impl_->par_slot_ctx * 2 * 4;
        const size_t kv_slot_stride   = (size_t)impl_->n_attn * kv_layer_stride;

        CUDA_CHECK_VOID(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_broadcast_emb_to_hc(impl_->d_b_cur, impl_->d_b_res_hc, S, hc, D, st);
        for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            const auto& L = layers_[il];
            if (L.has_ple && L.ple_key) {
                launch_fwht_128_h16(impl_->d_b_ple_emb, impl_->d_b_ple_emb_h, S, D, st);
                launch_gemm_q4h64_batched_h16(L.ple_key,   impl_->d_b_ple_emb_h, impl_->d_b_ple_key, S, 8192, D, 1.0f, st);
                launch_gemm_q4h64_batched_h16(L.ple_value, impl_->d_b_ple_emb_h, impl_->d_b_ple_val, S, D,    D, 1.0f, st);
                for (int s = 0; s < S; ++s) {
                    launch_ple_fused_step(
                        impl_->d_b_ple_key + (size_t)s * 8192, impl_->d_b_ple_val + (size_t)s * D,
                        L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                        (const __nv_bfloat16*)L.ple_conv1d, impl_->d_p_ple_conv_st + (size_t)s * 8192 * 9,
                        impl_->d_b_res_hc + (size_t)s * 8192, eps, st);
                }
            }
            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_attn_norm, impl_->d_b_xn, impl_->d_b_xn_h, S, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_attn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, S, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, S, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_attn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, S, D, st);

            if (L.is_recr) {
                int gi = impl_->layer_to_gdn[il];
                launch_gemm_q4h64_tile16_h16(L.attn_qkv_gate, impl_->d_b_cur_h, impl_->d_b_qkvz, S, 12288, D, 1.0f, st);
                launch_gemm_bf16_batched((const __nv_bfloat16*)L.ssm_beta_alpha, impl_->d_b_cur, impl_->d_b_ba, S, 64, D, st);
                launch_gdn_parallel_step(
                    impl_->d_b_qkvz, impl_->d_b_ba, L.ssm_conv1d, L.ssm_dt, L.ssm_a, L.ssm_norm,
                    impl_->d_p_conv_states + (size_t)gi * 8192 * 3, conv_slot_stride,
                    impl_->d_p_ssm_states  + (size_t)gi * 32 * 128 * 128, ssm_slot_stride,
                    impl_->d_b_qkv_conv, impl_->d_b_attn_mid, S, eps, st);
                launch_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_mid_h, S, 4096, st);
                launch_gemm_q4h64_tile16_h16(L.ssm_out, impl_->d_b_attn_mid_h, impl_->d_b_block_out, S, D, 4096, 1.0f, st);
            } else {
                int ai = impl_->layer_to_attn[il];
                launch_gemm_q4h64_tile16_h16(L.attn_q, impl_->d_b_cur_h, impl_->d_b_q_full, S, 8192, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_k, impl_->d_b_cur_h, impl_->d_b_k_cur,  S,  512, D, 1.0f, st);
                launch_gemm_q4h64_tile16_h16(L.attn_v, impl_->d_b_cur_h, impl_->d_b_v_cur,  S,  512, D, 1.0f, st);
                launch_full_attn_parallel_step(
                    impl_->d_b_q_full, impl_->d_b_k_cur, impl_->d_b_v_cur, impl_->d_b_attn_gate,
                    L.attn_q_norm, L.attn_k_norm,
                    impl_->d_p_k_cache + (size_t)ai * kv_layer_stride,
                    impl_->d_p_v_cache + (size_t)ai * kv_layer_stride,
                    kv_slot_stride, impl_->d_b_attn_mid, S, impl_->d_p_pos, hdr_.rope_freq_base, eps, st);
                launch_mul_sigmoid_fwht_128_h16(impl_->d_b_attn_mid, impl_->d_b_attn_gate, impl_->d_b_attn_mid_h, S * 4096, st);
                launch_gemm_q4h64_tile16_h16(L.attn_output, impl_->d_b_attn_mid_h, impl_->d_b_block_out, S, D, 4096, 1.0f, st);
            }
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, S, hc, D, 260, st);

            launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, L.hc_ffn_norm, impl_->d_b_xn, impl_->d_b_xn_h, S, hc, D, eps, st);
            launch_gemm_q4h64_batched_h16(L.hc_ffn_down_inject, impl_->d_b_xn_h, impl_->d_b_lo_inj, S, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, S, 260, st);
            launch_hc_up_pre_mix_batched_h16(L.hc_ffn_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, S, D, st);

            launch_gemm_f32_batched(L.ffn_gate_inp, impl_->d_b_cur, impl_->d_b_router_log, S, 256, D, st);
            launch_router_topk8_batched(impl_->d_b_router_log, impl_->d_b_top_ids, impl_->d_b_top_w, S, 256, st);
            impl_->cache_ids(il, impl_->d_b_top_ids, S, st);
            launch_moe_mixed_batched(L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                impl_->d_b_cur_h, impl_->d_b_top_ids, impl_->d_b_top_w,
                impl_->d_b_moe_inter, impl_->d_b_moe_inter_h, impl_->d_b_block_out, impl_->d_b_moe_dedup,
                L.moe_gu_is_q2h, L.moe_dn_is_q2h, S, D, 512, st, impl_->moe_part.part, L.moe_dn_is_q4h);
            if(impl_->lru && S>impl_->lru->capacity[il]/8) CUDA_CHECK_VOID(impl_->lru->preserve(il,false,st));
            launch_gemm_q4h64_tile16_h16(L.ffn_gate_shexp, impl_->d_b_cur_h, impl_->d_b_sh_gate, S, 512, D, 1.0f, st);
            launch_gemm_q4h64_tile16_h16(L.ffn_up_shexp,   impl_->d_b_cur_h, impl_->d_b_sh_up,   S, 512, D, 1.0f, st);
            launch_silu_mul_fwht_128_h16(impl_->d_b_sh_gate, impl_->d_b_sh_up, impl_->d_b_sh_inter_h, S * 512, st);
            launch_gemm_q4h64_tile16_h16(L.ffn_down_shexp, impl_->d_b_sh_inter_h, impl_->d_b_sh_out, S, D, 512, 1.0f, st);
            launch_gemm_f32_batched(L.ffn_gate_inp_shexp, impl_->d_b_cur, impl_->d_b_sh_scalar, S, 1, D, st);
            launch_shexp_gate_add_batched(impl_->d_b_block_out, impl_->d_b_sh_out, impl_->d_b_sh_scalar, S, D, st);
            launch_hc_post_combine_batched(impl_->d_b_res_hc, impl_->d_b_block_out, impl_->d_b_lo_inj, S, hc, D, 260, st);
        }

        launch_grouped_rms_norm_wht128_batched(impl_->d_b_res_hc, impl_->hc_head_norm, impl_->d_b_xn, impl_->d_b_xn_h, S, hc, D, eps, st);
        launch_gemm_q4h64_batched_h16(impl_->hc_head_down, impl_->d_b_xn_h, impl_->d_b_lo_inj, S, 256, 8192, 0.25f, st);
        launch_hc_lo_silu_fwht_batched(impl_->d_b_lo_inj, impl_->d_b_lo_h, S, 256, st);
        launch_hc_up_pre_mix_batched_h16(impl_->hc_head_up, impl_->d_b_lo_h, impl_->d_b_xn, impl_->d_b_cur, impl_->d_b_cur_h, S, D, st);
        launch_gemm_q4h64_tile16_h16(impl_->output_w, impl_->d_b_cur_h, impl_->d_p_logits, S, (int)hdr_.n_vocab, D, 1.0f, st);
        launch_argmax_batched(impl_->d_p_logits, impl_->d_p_argmax, S, (int)hdr_.n_vocab, st);

        CUDA_CHECK_VOID(cudaStreamEndCapture(st, &impl_->par_graph));
        CUDA_CHECK_VOID(cudaGraphInstantiate(&impl_->par_graph_exec, impl_->par_graph, nullptr, nullptr, 0));
    }

    CUDA_CHECK_VOID(cudaGraphLaunch(impl_->par_graph_exec, st));
    CUDA_CHECK_VOID(cudaMemcpyAsync(impl_->h_p_argmax, impl_->d_p_argmax, (size_t)S * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK_VOID(cudaStreamSynchronize(st));
    for (int s = 0; s < S; ++s) out_ids[s] = impl_->h_p_argmax[s];
}

#include "pipe2_mtp.inl"   // MTP ドラフト器 (既定オフ)
} // namespace pipe2

namespace pipe2 {
// 照合用: what 0 = 有効か、1 = 履歴の長さ、2 = 層 layer の pooled (float)、3 = 層 layer の直近の選択 (uint16)、4 = 選んだ KV で生成した回数、5 = 密で生成した回数、6 = 履歴を NaN で埋める
int Pipe2Engine::qsa_decode_state(int what, int layer, void* out, int n) {
    if (what == 0) return impl_->qdec ? 1 : 0;
    if (what == 1) return impl_->qsa_len;
    if (what == 4) return impl_->qsa_n_sparse;
    if (what == 5) return impl_->qsa_n_dense;
    if (what == 6) return qsa_dec_poison(impl_->qdec) ? 1 : 0;
    // 診断: 7 = 密の decode に固定 (layer = 0/1)、8 / 9 = 採取する範囲 [layer, n) を広い組 / 狭い組へ追加 (n <= layer で両方消す)、
    //        10 = 採取の開始 (layer = タグ番号) と停止 (layer < 0、戻り値 = 失敗なしなら 1)、11 = 位置 n までの履歴 (layer != 0 なら KV も) と重みを保存
    // 8〜10 (範囲と開始・停止) は QSA_DECODE=0 の prefill の採取にも使う
    if (what == 8 || what == 9) {
        if (n <= layer) { impl_->cap_wide.clear(); impl_->cap_narrow.clear(); }
        else (what == 8 ? impl_->cap_wide : impl_->cap_narrow).push_back({layer, n});
        return 1;
    }
    if (what == 10) {
        if (layer < 0) { impl_->cap_on = false; const bool ok = !impl_->cap_error; impl_->cap_error = false; return ok ? 1 : 0; }
        const char* dir = std::getenv("PIPE2_QSA_CAPTURE");
        if (!dir) return 0;
        impl_->cap_dir = dir; impl_->cap_tag = layer; impl_->cap_on = true; impl_->cap_error = false;
        return 1;
    }
    if (!impl_->qdec) return 0;
    if (what == 7) { impl_->qsa_force_dense = layer != 0; return 1; }
    if (what == 11) {
        if (!impl_->cap_on || n < 4 || n > impl_->max_ctx) return 0;
        auto put = [&](const std::string& path, const void* src, size_t bytes) {
            FILE* f = fopen(path.c_str(), "wb"); const bool ok = impl_->cap_dev(src, bytes, f); if (f) fclose(f);
            if (!ok) impl_->cap_error = true;
        };
        if (cudaDeviceSynchronize() != cudaSuccess) return 0;
        for (uint32_t il = 0; il < hdr_.n_layer; ++il) {
            const auto& L = layers_[il];
            if (L.is_recr) continue;
            const int ai = impl_->layer_to_attn[il];
            std::vector<float> p((size_t)(n / 4) * 128);
            if (qsa_dec_read(impl_->qdec, 2, ai, p.data(), (int)p.size()) != (int)p.size()) return 0;
            { FILE* f = fopen(impl_->cap_path(ai, "pooled").c_str(), "wb"); if (!f || fwrite(p.data(), 4, p.size(), f) != p.size()) impl_->cap_error = true; if (f) fclose(f); }
            if (layer) {
                const size_t off = (size_t)ai * impl_->kv_rows * 2 * 4;
                put(impl_->cap_path(ai, "k"), impl_->d_k_cache + off, (size_t)n * 2 * 4 * sizeof(BlockQ4H64));
                put(impl_->cap_path(ai, "v"), impl_->d_v_cache + off, (size_t)n * 2 * 4 * sizeof(BlockQ4H64));
                const std::string w = impl_->cap_dir + "/w_L" + std::to_string(ai) + "_";
                put(w + "wq.bin", L.ix_q, (size_t)512 * 2048 * 2); put(w + "wk.bin", L.ix_k, (size_t)128 * 2048 * 2);
                put(w + "qn.bin", L.ix_qn, 128 * 4); put(w + "kn.bin", L.ix_kn, 128 * 4);
            }
        }
        return impl_->cap_error ? 0 : 1;
    }
    return qsa_dec_read(impl_->qdec, what, layer, out, n);
}
}  // namespace pipe2

extern "C" {
PIPE2_API int   pipe2_qsa_decode_state(void* h, int what, int layer, void* out, int n) { return static_cast<pipe2::Pipe2Engine*>(h)->qsa_decode_state(what, layer, out, n); }
PIPE2_API void* pipe2_create() { return new pipe2::Pipe2Engine(); }
PIPE2_API void  pipe2_destroy(void* h) { delete static_cast<pipe2::Pipe2Engine*>(h); }
PIPE2_API int   pipe2_load(void* h, const char* pipe2_path, const char* ple4_path, int max_ctx) {
    return static_cast<pipe2::Pipe2Engine*>(h)->load(pipe2_path ? pipe2_path : "", ple4_path ? ple4_path : "", max_ctx) ? 1 : 0;
}
PIPE2_API void  pipe2_reset(void* h) { static_cast<pipe2::Pipe2Engine*>(h)->reset_state(); }
PIPE2_API int   pipe2_qsa_verify_forced(void* h, const int* toks, int M, int pos, int* argmax_out) { return static_cast<pipe2::Pipe2Engine*>(h)->qsa_verify_forced(toks, M, pos, argmax_out); }
PIPE2_API int   pipe2_qsa_verify_commit(void* h, int n) { return static_cast<pipe2::Pipe2Engine*>(h)->qsa_verify_commit(n); }
PIPE2_API int   pipe2_qsa_verify_info(void* h, int what, int arg, double* out) { return static_cast<pipe2::Pipe2Engine*>(h)->qsa_verify_info(what, arg, out); }
PIPE2_API int   pipe2_qsa_verify_logits(void* h, int row, float* out) { return static_cast<pipe2::Pipe2Engine*>(h)->qsa_verify_logits(row, out); }
PIPE2_API int   pipe2_qsa_verify_read(void* h, int what, int layer, void* out, int n) { return static_cast<pipe2::Pipe2Engine*>(h)->qsa_verify_read(what, layer, out, n); }
PIPE2_API int   pipe2_step(void* h, int token_id, int pos) {
    return static_cast<pipe2::Pipe2Engine*>(h)->step(token_id, pos);
}
PIPE2_API int   pipe2_load_dflash2(void* h, const char* df2_path) {
    return static_cast<pipe2::Pipe2Engine*>(h)->load_dflash2(df2_path ? df2_path : "") ? 1 : 0;
}
PIPE2_API int   pipe2_set_draft_vocab(void* h, const int* ids, int n_ids) {
    return static_cast<pipe2::Pipe2Engine*>(h)->set_draft_vocab(ids, n_ids) ? 1 : 0;
}
PIPE2_API void  pipe2_set_sampling(void* h, float temp, float top_p, int top_k, float repeat_penalty, uint64_t seed) {
    static_cast<pipe2::Pipe2Engine*>(h)->set_sampling(temp, top_p, top_k, repeat_penalty, seed);
}
PIPE2_API int   pipe2_prefill(void* h, const int* token_ids, int n_tokens, int start_pos) {
    return static_cast<pipe2::Pipe2Engine*>(h)->prefill(token_ids, n_tokens, start_pos);
}
PIPE2_API int   pipe2_generate_dflash2(void* h, int first_tok, int start_pos, int max_toks,
                                       const int* eos_ids, int n_eos, int* out_toks, int draft_len,
                                       int* drafted, int* accepted) {
    return static_cast<pipe2::Pipe2Engine*>(h)->generate_dflash2(
        first_tok, start_pos, max_toks, eos_ids, n_eos, out_toks, draft_len, drafted, accepted);
}
PIPE2_API int   pipe2_moe_path_test(void* h, int layer, int M, const uint16_t* x, const int32_t* ids, const float* w, int mode, float* inter, uint16_t* inter_h, float* out) {
    return static_cast<pipe2::Pipe2Engine*>(h)->moe_path_test(layer, M, x, ids, w, mode, inter, inter_h, out);
}
PIPE2_API int   pipe2_moe_path_test2(void* h, int layer, int M, const uint16_t* x, const int32_t* ids, const float* w, int mode, float* inter, uint16_t* inter_h, float* out, float* gu) {
    return static_cast<pipe2::Pipe2Engine*>(h)->moe_path_test(layer, M, x, ids, w, mode, inter, inter_h, out, gu);
}
PIPE2_API int   pipe2_moe_layer_info(void* h, int layer, int* flags) { return static_cast<pipe2::Pipe2Engine*>(h)->moe_layer_info(layer, flags); }
PIPE2_API int   pipe2_probe_set(void* h, int on) { return static_cast<pipe2::Pipe2Engine*>(h)->probe_set(on); }
PIPE2_API int   pipe2_probe_read(void* h, int row, float* out) { return static_cast<pipe2::Pipe2Engine*>(h)->probe_read(row, out); }
PIPE2_API int pipe2_diag_kv(void* h, int value, int layer, int count, const void* data, long long bytes) {
    return h ? static_cast<pipe2::Pipe2Engine*>(h)->diag_kv(value, layer, count, data, bytes) : -1;
}
PIPE2_API long long pipe2_probe_state(void* h, int what, void* out, long long cap) { return static_cast<pipe2::Pipe2Engine*>(h)->probe_state(what, out, cap); }
PIPE2_API void  pipe2_copy_logits(void* h, float* dst, int n) {
    static_cast<pipe2::Pipe2Engine*>(h)->copy_logits(dst, n);
}
PIPE2_API int   pipe2_init_parallel(void* h, int n_slots, int slot_ctx) {
    return static_cast<pipe2::Pipe2Engine*>(h)->init_parallel(n_slots, slot_ctx) ? 1 : 0;
}
PIPE2_API void  pipe2_reset_parallel(void* h) {
    static_cast<pipe2::Pipe2Engine*>(h)->reset_parallel();
}
PIPE2_API void  pipe2_reset_parallel_slot(void* h, int slot) {
    static_cast<pipe2::Pipe2Engine*>(h)->reset_parallel_slot(slot);
}
PIPE2_API int   pipe2_mtp_load(void* h, const char* path, int use_draft_vocab) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_load(path ? path : "", use_draft_vocab) ? 1 : 0; }
PIPE2_API void  pipe2_mtp_unload(void* h) { static_cast<pipe2::Pipe2Engine*>(h)->mtp_unload(); }
PIPE2_API int   pipe2_mtp_step(void* h, int tok, int pos, int h_src, int h_row, int kv_only, int* out_tok) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_step(tok, pos, h_src, h_row, kv_only, out_tok); }
PIPE2_API int   pipe2_mtp_draft(void* h, int tok, int pos, int h_src, int h_row, int k, int* out_toks) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_draft(tok, pos, h_src, h_row, k, out_toks); }
PIPE2_API int   pipe2_mtp_commit_and_draft(void* h, const int* toks, int pos0, int n, int bonus, int k, int* out_toks) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_commit_and_draft(toks, pos0, n, bonus, k, out_toks); }
PIPE2_API int   pipe2_mtp_save_h(void* h, int h_src, int h_row) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_save_h(h_src, h_row); }
PIPE2_API int   pipe2_mtp_config(void* h, int what, int value) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_config(what, value); }
PIPE2_API int   pipe2_mtp_read_kv(void* h, int which, int p0, int n, void* out, int cap) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_read_kv(which, p0, n, out, cap); }
PIPE2_API int   pipe2_mtp_info(void* h, int what, double* out) { return static_cast<pipe2::Pipe2Engine*>(h)->mtp_info(what, out); }
PIPE2_API void  pipe2_step_parallel(void* h, const int* token_ids, const int* pos_ids, int* out_ids) {
    static_cast<pipe2::Pipe2Engine*>(h)->step_parallel(token_ids, pos_ids, out_ids);
}
}
