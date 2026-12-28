#pragma once
// QSA インデクサーの一時領域を d_b_union の中に置く割り当て (2026-12-14。既定オン、PIPE2_QSA_UNION=0 で従来の別確保)。GPU に依存しない (単体試験 tools/test_qsa_union.cpp)
// 使う範囲は Full-Attn の段の空き 104〜160.5 MiB: q_full・k_cur・v_cur・attn_gate (0〜104 MiB) と attn_mid (160.5 MiB〜) の間。
// 寿命: 同じ層の attention の段で、主ストリーム上で書いて読み終える (decode はインデクサーを呼ばない)。
// MoE の部分和 (80〜208 MiB) は同じ層の後の MoE の段だけで、主ストリームの順序で後になる。層をまたいで残るもの (ix_pooled) は入れない。
#include <cstddef>
#include "moe_dnpart.h"

namespace pipe2 {

constexpr size_t kQsaUnionBegin = (size_t)kMoeMaxM * (9216 + 4096);   // attn_gate の末尾
constexpr size_t kQsaUnionEnd   = (size_t)kMoeMaxM * 20544;           // attn_mid の先頭
constexpr size_t kQsaUnionCap   = (kQsaUnionEnd - kQsaUnionBegin) * sizeof(float);   // 56.5 MiB
static_assert(kQsaUnionBegin < kQsaUnionEnd && kQsaUnionEnd <= kUnionFloats, "qsa range inside union");
static_assert(kQsaUnionBegin * sizeof(float) % 256 == 0, "256 B alignment");

struct QsaLayout { size_t S, sel, xb, qraw, qi, kraw, total; bool fits; };   // 各値は範囲の先頭からのバイト位置

// rows = 点数表の行数 (PIPE2_QSA_IXROWS)、gmax = max_ctx/4、w = 選択の列数
inline QsaLayout qsa_union_layout(int rows, int gmax, int w) {
    QsaLayout l{}; size_t at = 0;
    auto take = [&at](size_t bytes) { const size_t here = at; at += (bytes + 255) / 256 * 256; return here; };
    const size_t M = kMoeMaxM;
    l.S    = take((size_t)rows * (size_t)gmax * 4);
    l.sel  = take(M * (size_t)w * 2);
    l.xb   = take(M * 2048 * 2);
    l.qraw = take(M * 512 * 4);
    l.qi   = take(M * 512 * 4);
    l.kraw = take(M * 128 * 4);
    l.total = at;
    l.fits = rows > 0 && gmax > 0 && w > 0 && at <= kQsaUnionCap;
    return l;
}

} // namespace pipe2
