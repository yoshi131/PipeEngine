#pragma once
#include <cstdint>
#include <cstddef>

namespace pipe2 {

static constexpr uint32_t PIPE2_MAGIC   = 0x32504950; // "PIP2"
static constexpr uint32_t PIPE2_VERSION = 1;

// テンソル量子化フォーマット
enum TensorDType : uint32_t {
    DTYPE_F32      = 0,
    DTYPE_BF16     = 1,
    DTYPE_F16      = 2,
    DTYPE_Q4H_G64  = 3, // Hadamard(256)回転済み 4-bit 対称量子化 (64要素ごと FP16 scale + 32B nibbles = 34B/64)
    DTYPE_Q3H_G128 = 4, // Hadamard(128)回転済み 3-bit 対称量子化 (128要素ごと FP16 scale + 48B packed = 50B/128)
    DTYPE_Q4_0_PLE = 5, // PLE Host テーブル用 Q4_0 (32要素ごと FP16 scale + 16B = 18B/32)
    DTYPE_Q2H_G128 = 6, // Hadamard(128)回転済み 2-bit Lloyd-Max 量子化 (128要素ごと FP16×2 + 32B = 36B/128, 2.25 bpw)
    DTYPE_Q3H_LM128 = 7, // Hadamard(128)回転済み 3-bit Gaussian Lloyd-Max 8-level (BlockQ3H128 と同一 50B/128, 3.125 bpw)
    DTYPE_Q4H_LM64  = 8, // Hadamard(128)回転済み 4-bit Gaussian Lloyd-Max 16-level (BlockQ4H64 と同一 34B/64, 4.25 bpw)
};

// Qwen4-35B-A3B 固定ハイパーパラメータヘッダ
struct Pipe2Header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layer;          // 40
    uint32_t n_embd;           // 2048
    uint32_t n_vocab;          // 248320
    uint32_t hc_mult;          // 4
    uint32_t hc_low_rank;      // 256
    uint32_t n_head;           // 16
    uint32_t n_head_kv;        // 2
    uint32_t head_dim;         // 256
    uint32_t rope_dim;         // 64
    float    rope_freq_base;   // 1e7
    float    rms_eps;          // 1e-6
    uint32_t n_expert;         // 256
    uint32_t n_expert_used;    // 8
    uint32_t n_ff_exp;         // 512
    uint32_t n_ff_shexp;       // 512
    uint32_t ssm_d_conv;       // 4
    uint32_t ssm_d_state;      // 128
    uint32_t ssm_n_group;      // 16 (k_heads)
    uint32_t ssm_dt_rank;      // 32 (v_heads)
    uint32_t ssm_d_inner;      // 4096
    uint32_t ple_layer;        // 1
    uint32_t ple_ngram;        // 3
    uint32_t ple_heads_per_ng; // 8
    uint32_t ple_head_dim;     // 128
    uint32_t ple_conv_kernel;  // 4
    uint32_t ple_eos_id;       // EOS token id
    uint32_t n_tensors;        // テンソルエントリ数
    uint32_t reserved[3];
    uint64_t ple_multipliers[4];
    uint32_t ple_head_offsets[16];
    uint32_t ple_head_vocab_sizes[16];
};

// テンソルインデックスエントリ（64バイト固定アライン）
struct Pipe2TensorEntry {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];   // [ne0 (contiguous), ne1, ne2, ne3]
    uint64_t offset;     // データ開始位置からのバイトオフセット（256B アライン）
    uint64_t nbytes;
    uint32_t is_host;    // 1 = Host Pinned RAM (token_embd / per_layer_token_embd), 0 = GPU VRAM
    uint32_t reserved;
};

// Q4H_G64 ブロック（64要素 = 34バイト）
// 推論時は入力 x に H256 FWHT を掛けてから内積（val = (q - 8) * scale）
#pragma pack(push, 1)
struct BlockQ4H64 {
    uint16_t d_fp16;     // FP16 scale
    uint8_t  qs[32];     // 2要素/byte (low nibble = even, high nibble = odd, signed offset +8 -> [0..15] maps to [-8..+7])
};

// Q3H_G128 ブロック（128要素 = 50バイト、3.125 bpw）
// ビットプレーン分離配置（Warp コアレス読み込み & 分岐ゼロ展開）:
//   lo2[32]: 128要素の下位 2 bit（1 byte に 4要素: bits [1:0], [3:2], [5:4], [7:6]）
//   hi1[16]: 128要素の上位 1 bit（1 byte に 8要素: bit 0..7）
//   q = lo | (hi << 2) in [0..7], signed value = (q - 4) * d_fp16
struct BlockQ3H128 {
    uint16_t d_fp16;     // FP16 scale
    uint8_t  lo2[32];    // lower 2 bits (4 elems/byte)
    uint8_t  hi1[16];    // upper 1 bit  (8 elems/byte)
};

// Q2H_G128 ブロック（128要素 = 36バイト、2.25 bpw、4バイト完全アライン！）
// H128 回転後の正規分布に対する Lloyd-Max 最適 4 レベル {-1.5, -0.5, +0.5, +1.5} * d
// d0_fp16: 要素 0..63 用、d1_fp16: 要素 64..127 用 (グループ 64 精度)
struct BlockQ2H128 {
    uint16_t d0_fp16;    // FP16 scale for elems 0..63
    uint16_t d1_fp16;    // FP16 scale for elems 64..127
    uint8_t  qs[32];     // 4 elems/byte (bits [1:0], [3:2], [5:4], [7:6]), val = (q - 1.5f) * d
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4H64) == 34, "BlockQ4H64 must be 34 bytes");
static_assert(sizeof(BlockQ3H128) == 50, "BlockQ3H128 must be 50 bytes");
static_assert(sizeof(BlockQ2H128) == 36, "BlockQ2H128 must be 36 bytes");

} // namespace pipe2
