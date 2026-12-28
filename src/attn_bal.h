// PIPE2_ATTN_BAL54: 分割 Attention (B4, M=1) の分割幅を有効長から決める。CPU の境界試験 (tools/attn_bal_bounds.cpp) と GPU カーネルが同じ式を使う。
#pragma once
#ifdef __CUDACC__
#define PIPE2_HD __host__ __device__ __forceinline__
#else
#define PIPE2_HD inline
#endif
// seq_len: 有効な KV の長さ。base: 通常の分割幅。target: 収めたい分割数 (0 = 通常のまま)。
// seq_len <= base * target では base のまま (短い入力は変えない)。超えたら ceil(seq_len / target)
PIPE2_HD int pipe2_attn_bal_width(int seq_len, int base, int target) {
    if (target <= 0 || seq_len <= base * target) return base;
    return (seq_len + target - 1) / target;
}

// Bucket index is part of the Verify graph key. Width is readjusted
// on every replay using the live device position (including the last row).
PIPE2_HD int pipe2_kv_bucket(int end, int mode) {
    if (mode==0) return 0;
    if (mode==3 && end<=128) return 5;
    if (mode==1 || mode==3) return end<=128 ? 1 : end<=256 ? 2 : end<=1024 ? 3 : 4;
    return end<=128 ? 2 : end<=512 ? 3 : 4;
}
PIPE2_HD int pipe2_kv_splits(int bucket,int capacity) {
    int requested=bucket==5 ? 4 : (4<<bucket);
    return requested<capacity ? requested : capacity;
}
// A negative launch bucket is never an array index. Use the tight
// partition at replay time within a graph covering ends 1..1024.
constexpr int kVerifyLiveBucket = -3;
PIPE2_HD int pipe2_live_splits(int end,int capacity) {
    return pipe2_kv_splits(pipe2_kv_bucket(end,1),capacity);
}
PIPE2_HD int pipe2_kv_width(int end,int splits) {
    return 8*(1+(end-1)/(8*splits));
}
