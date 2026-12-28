#pragma once
// MoE Down の部分和領域 [M*8, n_embd] の定数・容量検査・所有権 (2026-12-14)。GPU に依存しない (単体試験 tools/test_dnpart.cpp)
#include <cstddef>
#include <cstdio>
#include <stdexcept>

namespace pipe2 {

constexpr int    kMoeMaxM = 2048;                 // = Pipe2Engine::Impl::MAX_M
constexpr int    kMoeTopK = 8;
constexpr int    kMoeEmbd = 2048;
constexpr size_t kUnionFloatsPerM = 27000;        // d_b_union = BM * これ
constexpr size_t kUnionFloats = (size_t)kMoeMaxM * kUnionFloatsPerM;
// MoE 段で union を使うのは d_b_sh_scalar の末尾 (BM*9984 + BM) まで。部分和はその後ろの 80 MiB から
constexpr size_t kMoeStageUsedFloats = (size_t)kMoeMaxM * 9984 + kMoeMaxM;
constexpr size_t kDnPartOffsetFloats = (size_t)kMoeMaxM * 10240;
constexpr size_t kDnPartFloats = (size_t)kMoeMaxM * kMoeTopK * kMoeEmbd;   // FP32 の最大
constexpr size_t kDnPartBytes = kDnPartFloats * sizeof(float);
static_assert(kDnPartBytes == ((size_t)128 << 20), "dnpart max is 128 MiB");
static_assert(kDnPartOffsetFloats >= kMoeStageUsedFloats, "overlaps union range used by MoE stage");
static_assert(kDnPartOffsetFloats + kDnPartFloats <= kUnionFloats, "exceeds end of union");
static_assert(kDnPartOffsetFloats * sizeof(float) % 256 == 0, "256 B alignment");

// MoE の呼び出しに渡す部分和領域。所有しない (所有は MoePartOwner)
struct MoePart {
    float* ptr = nullptr;
    size_t cap = 0;        // バイト
    bool poison = false;   // PIPE2_MOE_DNPART_POISON=1: 書き込み前に全体を NaN で埋める (診断)
};

inline size_t moe_part_bytes(int M, int n_embd, bool h16) { return (size_t)M * kMoeTopK * (size_t)n_embd * (h16 ? 2 : 4); }

// 書き込みの前に呼ぶ。収まらないなら書かずに例外
inline void moe_part_require(const MoePart& p, int M, int n_embd, bool h16) {
    const size_t need = moe_part_bytes(M, n_embd, h16);
    if (p.ptr && M > 0 && need <= p.cap) return;
    char msg[200];
    std::snprintf(msg, sizeof msg, "[Pipe2] MoE 部分和の領域が足りない: M=%d %s 必要 %zu バイト / 容量 %zu バイト%s",
                  M, h16 ? "FP16" : "FP32", need, p.cap, p.ptr ? "" : " (未設定)");
    std::fprintf(stderr, "%s\n", msg); std::fflush(stderr);
    throw std::runtime_error(msg);
}

// エンジンごとの所有権。own = 自分で確保した領域 (解放する)。union の中を指すときは own = nullptr (解放しない)
class MoePartOwner {
public:
    MoePart part;
    MoePartOwner() = default;
    MoePartOwner(const MoePartOwner&) = delete;
    MoePartOwner& operator=(const MoePartOwner&) = delete;
    bool owns() const { return own_ != nullptr; }
    template <class Free> void reset(Free fr) { if (own_) fr(own_); own_ = nullptr; part = MoePart{}; }
    // alloc(bytes) は失敗で nullptr を返す
    template <class Alloc, class Free> bool init_own(Alloc alloc, Free fr) {
        reset(fr);
        own_ = static_cast<float*>(alloc(kDnPartBytes));
        if (!own_) return false;
        part.ptr = own_; part.cap = kDnPartBytes; return true;
    }
    template <class Free> void init_union(float* union_base, Free fr) {
        reset(fr);
        if (union_base) { part.ptr = union_base + kDnPartOffsetFloats; part.cap = kDnPartBytes; }
    }
private:
    float* own_ = nullptr;
};

}  // namespace pipe2
