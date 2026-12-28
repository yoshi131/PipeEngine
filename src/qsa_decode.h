// 生成 (M=1) の QSA の位置の計算 (準備段階)。CPU の境界試験 (tools/qsa_decode_bounds.cpp) と、後で作る GPU カーネルが同じ式を使う。
// 参照の規則: 4 トークン = 1 ブロック。query の位置 p (0 始まり) では、完成ブロックから min(512, 完成数) 個 + 未完成の末尾を読む。
#pragma once
#ifdef __CUDACC__
#define PIPE2_QHD __host__ __device__ __forceinline__
#else
#define PIPE2_QHD inline
#endif
namespace pipe2 {
constexpr int kQsaBlock = 4;       // 圧縮率
constexpr int kQsaTopBlocks = 512; // top_k 2048 トークン
constexpr int kQsaRing = 16;       // 生のキーの輪 (位置 % 16)。verify の最大 8 行 + 未完成 3 トークン以上
// 位置 p0 から n 行を書いてよいか (have = 履歴が覆っている長さ、-1 = 欠落)。0 は最初から書き直すので常によい
PIPE2_QHD bool qsa_history_ok(int have, int p0, int n, int max_ctx) { return p0 >= 0 && n >= 1 && p0 <= max_ctx - n && (p0 == 0 || p0 == have); }
PIPE2_QHD int qsa_complete_blocks(int p) { return (p + 1) / kQsaBlock; }
PIPE2_QHD bool qsa_block_done(int p) { return (p + 1) % kQsaBlock == 0; }              // 位置 p のキーでブロックが完成する
PIPE2_QHD bool qsa_is_dense(int p) { return qsa_complete_blocks(p) <= kQsaTopBlocks; } // 全部を選ぶ = 密と同じ (長さ 2051 まで)
PIPE2_QHD int qsa_selected_count(int p) { return qsa_is_dense(p) ? p + 1 : kQsaTopBlocks * kQsaBlock + (p + 1) % kQsaBlock; }
PIPE2_QHD int qsa_ring_slot(int p) { return p % kQsaRing; }
// K 履歴の更新 (prefill・生成・verify で共通)。位置 p0 から M 個の生キーが来たとき:
//   1) この呼び出しで完成するブロック [first, first + count) をプールする。p0 より前の位置は輪から、p0 以降は今の入力から読む
//   2) その後で、入力の末尾 (最大 kQsaRing 個) を輪へ書く。順序を逆にすると、M が大きいときに輪の古い値を読む前に上書きする
PIPE2_QHD int qsa_update_first_block(int p0) { return p0 / kQsaBlock; }
PIPE2_QHD int qsa_update_block_count(int p0, int M) { return (p0 + M) / kQsaBlock - p0 / kQsaBlock; }
PIPE2_QHD bool qsa_pos_from_ring(int pos, int p0) { return pos < p0; }
PIPE2_QHD int qsa_ring_write_begin(int M) { return M > kQsaRing ? M - kQsaRing : 0; }   // 入力の何行目から輪へ書くか
}
