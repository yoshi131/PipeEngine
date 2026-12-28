// 共通 QSA verify (M=2〜8 行) の位置の計算 (2026-12-15、段 1、既定オフ)。CPU の境界試験 (tools/qsa_verify_bounds.cpp) と GPU カーネルが同じ式を使う。
// 設計: tools/e2e/spec_qsa_mtp_design_20261215.md §9。
//   行 m (位置 p0+m) は、位置 ≤ p0+m のキーで完成したブロック (qsa_complete_blocks(p0+m) 個) だけを点数にし、未完成の末尾は全部読む。
//   verify 中は輪 (ring) を書かない。この窓で完成するブロックの pooled だけを履歴に書く (確定長より先の位置なので、確定前は誰も読まない)。
//   確定 (commit) で、確定した n 行の生キーだけを輪へ書く。却下された行のキーは輪にも pooled の「確定済み」にも入らない。
#pragma once
#include "qsa_decode.h"
namespace pipe2 {
constexpr int kQsaVerifyMaxM = 8;
constexpr int kQsaSelWidth = 2051;   // 選択の 1 行の幅 = 512 ブロック × 4 + 末尾 3
static_assert(kQsaSelWidth == kQsaTopBlocks * kQsaBlock + kQsaBlock - 1, "selection width");
static_assert(kQsaVerifyMaxM <= kQsaRing, "ring holds every verify row (commit writes at most M rows)");
// 窓 [p0, p0+M) を検証してよいか。have = 履歴が覆っている長さ (-1 = 欠落)。M は 2〜8、上限は max_ctx
PIPE2_QHD bool qsa_verify_window_ok(int have, int p0, int M, int max_ctx) { return M >= 2 && M <= kQsaVerifyMaxM && qsa_history_ok(have, p0, M, max_ctx); }
// 窓の全行が密 (全部を選ぶ長さ) なら、既存の密 Attention + 履歴の更新だけでよい
PIPE2_QHD bool qsa_verify_all_dense(int p0, int M) { return qsa_is_dense(p0 + M - 1); }
// 行 m の選択数と、点数を付ける完成ブロックの数 (密の行は点数を使わない)
PIPE2_QHD int qsa_verify_row_selected(int p0, int m) { return qsa_selected_count(p0 + m); }
PIPE2_QHD int qsa_verify_row_blocks(int p0, int m) { return qsa_complete_blocks(p0 + m); }
// この窓で完成して pooled に書くブロック [first, first+count)。確定する行の数とは無関係 (確定長より先のものは確定時に読まれない)
PIPE2_QHD int qsa_verify_pool_first(int p0) { return qsa_update_first_block(p0); }
PIPE2_QHD int qsa_verify_pool_count(int p0, int M) { return qsa_update_block_count(p0, M); }
PIPE2_QHD int qsa_verify_pool_grid_max(int M) { return (M + kQsaBlock - 1) / kQsaBlock; }   // どの p0 でも count はこれ以下 (グラフの固定グリッド用)
// 確定 n 行 (1〜M) で輪へ書く行: 0..n-1。確定後の履歴の長さ
PIPE2_QHD bool qsa_verify_commit_ok(int n, int M) { return n >= 1 && n <= M; }
PIPE2_QHD int qsa_verify_len_after(int p0, int n) { return p0 + n; }
// 確定後に「完成ブロックとして読まれる」数と、窓で書いた pooled のうち確定長を超えて残るブロック数 (読まれない)
PIPE2_QHD int qsa_verify_blocks_after(int p0, int n) { return qsa_complete_blocks(p0 + n - 1); }
PIPE2_QHD int qsa_verify_stale_blocks(int p0, int M, int n) { return qsa_verify_blocks_after(p0, M) - qsa_verify_blocks_after(p0, n); }
}
