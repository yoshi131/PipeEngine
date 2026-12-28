// 生成 (M=1) の QSA のエンジン側 (PIPE2_QSA_DECODE=1、既定オフ、2026-12-14 実装 2)。幅 128・直列。
// K の履歴 (ブロックごとの FP32) と末尾の輪はこの状態が持つ (エンジンの実体ごと。static にしない)。中身は src/qsa_engine.inl
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace pipe2 {
struct BlockQ4H64;
struct QsaDecodeState;
constexpr int kQsaDecodeWidth = 128;

// 確保に失敗したら nullptr (密への切り替えはしない。呼び出し側は読み込みを失敗させる)
QsaDecodeState* qsa_dec_create(int n_attn, int max_ctx, float rope_base);
void qsa_dec_destroy(QsaDecodeState* s);
// prefill の射影 (cuBLAS) の失敗を覚える / 読んで消す
void qsa_dec_set_error(QsaDecodeState* s);
bool qsa_dec_take_error(QsaDecodeState* s);
// 1 層の履歴を kraw [M][128] で更新する (p0 = 先頭の行の位置)。K3a → K3b の順
void qsa_dec_history_prefill(QsaDecodeState* s, int ai, const float* kraw, const float* kn, int M, int p0, float eps, cudaStream_t st);
// 生成: 密の長さ (全部を選ぶ長さ) で履歴だけを更新する。d_pos から位置を読むので CUDA Graph に取り込める
void qsa_dec_history_step(QsaDecodeState* s, int ai, const float* x, const void* wk, const float* kn, const int32_t* d_pos, float eps, cudaStream_t st);
// 生成: 履歴の更新 → 点数 → 選択 → 選んだ KV の Attention。KV への書き込みは呼び出し側が先に済ませる
void qsa_dec_attn_step(QsaDecodeState* s, int ai, const float* x, const void* wq, const void* wk, const float* qn, const float* kn,
                       const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out,
                       const int32_t* d_pos, float eps, float kq_scale, cudaStream_t st);
// 共通 QSA verify (M=2〜8、既定オフ。設計 §9、位置の式は qsa_verify.h)。確保は PIPE2_QSA_VERIFY=1 のときだけ (約 2.9 MiB)
bool qsa_verify_alloc(QsaDecodeState* s);
size_t qsa_verify_bytes(const QsaDecodeState* s);
// 1 層の verify: x = M 行の入力 [M][2048] (F32)、q_full [M][8192]、attn_out [M][4096]。KV は呼び出し側が先に M 行を書く。
// 履歴は pooled だけ更新し、輪は書かない (確定 = qsa_dec_verify_commit)。窓の全行が密のとき dense_only = true (点数・選択を飛ばして履歴だけ更新し、Attention は呼び出し側)
void qsa_dec_verify_attn(QsaDecodeState* s, int ai, const float* x, const void* wq, const void* wk, const float* qn, const float* kn,
                         const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out,
                         int M, const int32_t* d_pos, float eps, float kq_scale, bool dense_only, cudaStream_t st);
void launch_full_attn_qsa_verify_dpos(QsaDecodeState* s, int ai, const float* x, const void* ix_q, const void* ix_k, const float* ix_qn, const float* ix_kn,
        float* q_full, float* k_cur, const float* v_cur, float* gate_out, const float* q_norm_w, const float* k_norm_w,
        BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out, int M, const int32_t* d_pos, float rope_base, float eps, bool dense_only, cudaStream_t st);
// 確定 n 行 (1〜M): 層 ai の輪へ先頭 n 行の生キーを書く。d_pos = 窓の先頭の位置
void qsa_dec_verify_commit(QsaDecodeState* s, int ai, int n, const int32_t* d_pos, cudaStream_t st);
// 照合用の読み出し: what 4 = 層 ai の verify 行の生キー [8][128]、5 = 層 ai の輪 [16][128]
bool qsa_verify_poison(QsaDecodeState* s, int mode, int n);
int qsa_dec_read_verify(QsaDecodeState* s, int what, int ai, void* out, int n);
// 照合用: 履歴と輪を NaN で埋める (前の回の値が残っていると更新漏れを見逃す)
bool qsa_dec_poison(QsaDecodeState* s);
// 照合用の読み出し: what 2 = 層 ai の pooled (float)、3 = 層 ai の直近の選択 (uint16)。書いた要素数を返す
int qsa_dec_read(QsaDecodeState* s, int what, int ai, void* out, int n);
// 診断の採取用: 直近に起動した prefill のインデクサーの作業領域 (ready = 選択が有効) と、生成の作業領域
void qsa_ix_buffers(const float** kraw, const float** qi, const uint16_t** sel, bool* ready);
void qsa_dec_buffers(QsaDecodeState* s, int ai, const float** kraw, const float** qi, const float** S, const uint16_t** sel);
// kernels_attn.cu
void launch_kv_write_rotg4(const float* k_cur, const float* v_cur, BlockQ4H64* k_cache, BlockQ4H64* v_cache, const int32_t* d_pos, cudaStream_t st);
}
