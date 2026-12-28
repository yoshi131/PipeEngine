// Q3-FP4 F64 の単層試作 (既定では使われない。tools/fp4_moe_bench から呼ぶ)
// 重み: ±{0.5,2,4,6} x UE4M3 (64 要素ごと) x テンソル係数。入力: FP4 2 項 (16 要素ごとの UE4M3、トークンごとの係数、項ごとに独立したスケール)
// K1 = 事前展開 FP4 タイル + 入力 1 項、K2 = 事前展開 + 2 項、K3 = 3 bit タイルを実行時に FP4 へ戻す + 2 項
// MMA は gemm_nvf4x2_kernel と同じ m16n8k64 (A = 重み 16 行、B = トークン 8)。gate と up を同じブロックで計算し、SwiGLU まで行う。
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdlib>

namespace pipe2 {

__device__ __forceinline__ uint32_t f4_code(float v) {
    float a = fabsf(v);
    uint32_t i = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.f);
    return i | (v < 0.f ? 8u : 0u);
}
__device__ __forceinline__ float f4_val(uint32_t c) {
    const uint32_t i = c & 7u;
    float x = i < 4 ? 0.5f * (float)i : (i == 7 ? 6.f : (float)(i - 2));
    return (c & 8) ? -x : x;
}

// T1: 入力 [M][2048] FP16 -> トークンごとの行 Xd[m][kb][term][8 語]、Xs[m][kb][term] (スケール語)、xs[m] (係数)
// 1 block = 1 トークン、256 スレッド、スレッド i が列 8i..8i+7 (kb = i/8、c8 = i%8)
__global__ void __launch_bounds__(256) fp4x2_quant_rows_kernel(const __half* __restrict__ X, uint32_t* __restrict__ Xd,
                                                               uint32_t* __restrict__ Xs, float* __restrict__ xs, int K, int terms) {
    const int m = blockIdx.x, i = threadIdx.x, lane = i & 31, kb = i >> 3, c8 = i & 7, nb = K >> 6;
    uint4 u = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K) + i);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { float2 f = __half22float2(h[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
    float mx = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    __shared__ float red[8];
    float r = mx;
    for (int o = 16; o > 0; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffff, r, o));
    if (lane == 0) red[i >> 5] = r;
    __syncthreads();
    float tm = red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) tm = fmaxf(tm, red[w]);
    const float gs = tm > 0.f ? tm / (448.f * 6.f) : 1.f;
    if (i == 0) xs[m] = gs;
    const int widx = c8 < 4 ? c8 * 2 : (c8 - 4) * 2 + 1;
    for (int st = 0; st < terms; ++st) {
        float a = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(v[j]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));            // 16 要素 = c8 の対
        __nv_fp8_storage_t sc = __nv_cvt_float_to_fp8(a / 6.f / gs, __NV_SATFINITE, __NV_E4M3);
        __half_raw hr = __nv_cvt_fp8_to_halfraw(sc, __NV_E4M3);
        const float sv = __half2float(*reinterpret_cast<__half*>(&hr)) * gs;
        const float inv = sv > 0.f ? 1.f / sv : 0.f;                 // 残りが 0 のブロックは符号 0
        uint32_t w = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { uint32_t c = f4_code(v[j] * inv); w |= c << (4 * j); v[j] -= f4_val(c) * sv; }
        const size_t base = ((size_t)m * nb + kb) * 2 + st;
        Xd[base * 8 + widx] = w;
        // スケール語: バイト (c8>>1) = 列 16*(c8>>1).. のスケール。対の偶数側が 4 つ集めて書く
        uint32_t b = (uint32_t)sc << (8 * (c8 >> 1));
        b |= __shfl_xor_sync(0xffffffff, b, 2); b |= __shfl_xor_sync(0xffffffff, b, 4);
        if (c8 == 0) Xs[base] = b;
    }
}

__device__ __forceinline__ void f4_mma(float* c, uint4 a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// 3 bit -> E2M1 (8 ニブル): x = 各ニブル bit[1:0] の番号 i、sg = 各ニブル bit0 の符号
// 大きさ {0.5,2,4,6} = 符号 {1,4,6,7}: e1 = b1|b0, e0 = b1, m0 = ~(b1^b0)
__device__ __forceinline__ uint32_t q3_to_f4(uint32_t x, uint32_t sg) {
    const uint32_t b0 = x & 0x11111111u, b1 = (x >> 1) & 0x11111111u;
    const uint32_t m0 = ~(b1 ^ b0) & 0x11111111u;
    return ((b1 | b0) << 2) | (b1 << 1) | m0 | (sg << 3);
}
__device__ __forceinline__ uint4 q3_tile_frag(const uint32_t* __restrict__ T, int lane) {
    const uint32_t p0 = __ldg(T + lane), p1 = __ldg(T + 32 + lane), S = __ldg(T + 64 + lane);
    uint4 a;
    a.x = q3_to_f4(p0 & 0x33333333u, S & 0x11111111u);
    a.y = q3_to_f4((p0 >> 2) & 0x33333333u, (S >> 1) & 0x11111111u);
    a.z = q3_to_f4(p1 & 0x33333333u, (S >> 2) & 0x11111111u);
    a.w = q3_to_f4((p1 >> 2) & 0x33333333u, (S >> 3) & 0x11111111u);
    return a;
}

// moe_group_experts_wmma_kernel の配置 (kernels_batched.cu の WMMA_OFF_* と同じ)
constexpr int F4_OFF_EXP = 16, F4_OFF_CNT = 16 + 1536, F4_OFF_OFF = 16 + 1536 * 2, F4_OFF_ME = 16 + 1536 * 3;

// 作業 1 件 = (expert, その expert の並べ替え済みトークン列のうち先頭 off から最大 64 件)
struct Fp4Work { int e, off, n, slot0; };

// 1 block = 出力 128 行 (8 warp x 16 行、gate と up の同じ行) x トークン 64 (8 タイル)
// W: [n_exp][2][32 行タイル][32 kb][TW 語]、TW = 144 (K3=false) / 100 (K3=true)
template <bool K3, int TERMS, bool OPT = false, bool ENG = false>
__global__ void __launch_bounds__(256) fp4_moe_gu_kernel(
    const uint32_t* __restrict__ W, const float* __restrict__ gsW, const Fp4Work* __restrict__ work,
    const int32_t* __restrict__ tok_of_slot, const uint32_t* __restrict__ Xd, const uint32_t* __restrict__ Xs,
    const float* __restrict__ xs, __half* __restrict__ Hout, int n_ff) {
    constexpr int TW = K3 ? 100 : 144, NB = 32, NRT = 32;
    __shared__ __align__(16) uint32_t sD[2][8][TERMS][64];   // [buf][トークンタイル][項][8 トークン x 8 語]
    __shared__ uint32_t sS[2][8][TERMS][8];                  // [buf][タイル][項][トークン]
    __shared__ int sTok[64];
    Fp4Work wk;
    if constexpr (ENG) {   // エンジン: moe_group_experts_wmma_kernel<32> のまとまり 2 つ (同じ expert) を 1 作業に
        const int32_t* sc = reinterpret_cast<const int32_t*>(work);
        const int c = blockIdx.x, nch = sc[0];
        if (c >= nch) return;
        const int e = sc[F4_OFF_EXP + c];
        int k = 0; while (c - k - 1 >= 0 && sc[F4_OFF_EXP + c - k - 1] == e) ++k;
        if (k & 1) return;
        wk.e = e; wk.off = 0; wk.slot0 = sc[F4_OFF_OFF + c];
        wk.n = sc[F4_OFF_CNT + c] + ((c + 1 < nch && sc[F4_OFF_EXP + c + 1] == e) ? sc[F4_OFF_CNT + c + 1] : 0);
    } else wk = work[blockIdx.x];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int rt = blockIdx.y * 8 + warp;
    if (tid < 64) sTok[tid] = tid < wk.n ? tok_of_slot[wk.slot0 + wk.off + tid] : -1;   // ENG: 割り当て番号 (= トークン x 8 + k)
    __syncthreads();
    // 入力の読み込み: 64 トークン x 項 x (8 語 + 1)。スレッド i: トークン i>>2、語 2*(i&3).. (uint2)
    auto load_x = [&](int kb, int buf) {
        const int tk = tid >> 2, q = tid & 3, tok = ENG ? (sTok[tk] >= 0 ? sTok[tk] >> 3 : -1) : sTok[tk];
        if constexpr (OPT) { // cp.async で非同期に (トークン無しは 0 埋め)
            #pragma unroll
            for (int st = 0; st < TERMS; ++st) {
                const size_t base = ((size_t)(tok >= 0 ? tok : 0) * NB + kb) * 2 + st;
                const unsigned sz = tok >= 0 ? 8u : 0u;
                const unsigned d = (unsigned)__cvta_generic_to_shared(&sD[buf][tk >> 3][st][(tk & 7) * 8 + q * 2]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(d), "l"(Xd + base * 8 + q * 2), "r"(sz));
                if (q == 0) { const unsigned ds = (unsigned)__cvta_generic_to_shared(&sS[buf][tk >> 3][st][tk & 7]);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(ds), "l"(Xs + base), "r"(tok >= 0 ? 4u : 0u)); }
            }
            asm volatile("cp.async.commit_group;\n" ::);
            return;
        }
        #pragma unroll
        for (int st = 0; st < TERMS; ++st) {
            uint2 v = make_uint2(0, 0); uint32_t s = 0;
            if (tok >= 0) {
                const size_t base = ((size_t)tok * NB + kb) * 2 + st;
                v = __ldg(reinterpret_cast<const uint2*>(Xd + base * 8) + q);
                if (q == 0) s = __ldg(Xs + base);
            }
            *reinterpret_cast<uint2*>(&sD[buf][tk >> 3][st][(tk & 7) * 8 + q * 2]) = v;
            if (q == 0) sS[buf][tk >> 3][st][tk & 7] = s;
        }
    };
    const uint32_t* Wg = W + ((size_t)(wk.e * 2 + 0) * NRT + rt) * NB * TW;
    const uint32_t* Wu = W + ((size_t)(wk.e * 2 + 1) * NRT + rt) * NB * TW;
    auto frag = [&](const uint32_t* T, uint4& a, uint32_t& sa) {
        const int row = t == 1 ? g + 8 : g;
        if constexpr (K3) { a = q3_tile_frag(T, lane); sa = (uint32_t)reinterpret_cast<const uint8_t*>(T + 96)[row] * 0x01010101u; }
        else { a = __ldg(reinterpret_cast<const uint4*>(T) + lane); sa = __ldg(T + 128 + row); }
    };
    float acc[2][8][4];
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[f][j][0] = acc[f][j][1] = acc[f][j][2] = acc[f][j][3] = 0.f;
    const int ntile = (wk.n + 7) >> 3;
    load_x(0, 0);
    if constexpr (OPT) asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    uint4 ng, nu; uint32_t nsg = 0, nsu = 0;
    if constexpr (OPT) { frag(Wg, ng, nsg); frag(Wu, nu, nsu); }
    for (int kb = 0; kb < NB; ++kb) {
        const int buf = kb & 1;
        if (kb + 1 < NB) load_x(kb + 1, buf ^ 1);
        uint4 ag, au; uint32_t sg_, su_;
        if constexpr (OPT) {
            ag = ng; au = nu; sg_ = nsg; su_ = nsu;
            if (kb + 1 < NB) { frag(Wg + (size_t)(kb + 1) * TW, ng, nsg); frag(Wu + (size_t)(kb + 1) * TW, nu, nsu); }
        } else {
            frag(Wg + (size_t)kb * TW, ag, sg_);
            frag(Wu + (size_t)kb * TW, au, su_);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < ntile) {
                #pragma unroll
                for (int st = 0; st < TERMS; ++st) {
                    const uint2 bb = *reinterpret_cast<const uint2*>(&sD[buf][j][st][g * 8 + t * 2]);
                    const uint32_t sb = sS[buf][j][st][g];
                    f4_mma(acc[0][j], ag, bb.x, bb.y, sg_, sb);
                    f4_mma(acc[1][j], au, bb.x, bb.y, su_, sb);
                }
            }
        }
        if constexpr (OPT) asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
    }
    const float gG = gsW[wk.e * 2], gU = gsW[wk.e * 2 + 1];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tk = j * 8 + 2 * t + (e & 1);
            if (tk < wk.n) {
                const int tok = ENG ? (sTok[tk] >> 3) : sTok[tk]; const float sx = __ldg(&xs[tok]);
                const float gv = acc[0][j][e] * gG * sx, uv = acc[1][j][e] * gU * sx;
                const int n = rt * 16 + g + ((e >> 1) << 3);
                if constexpr (ENG) reinterpret_cast<float*>(Hout)[(size_t)sTok[tk] * n_ff + n] = gv / (1.f + __expf(-gv)) * uv;
                else Hout[(size_t)(wk.slot0 + wk.off + tk) * n_ff + n] = __float2half(gv / (1.f + __expf(-gv)) * uv);
            }
        }
}

__declspec(dllexport) void fp4x2_quant_rows(const __half* X, uint32_t* Xd, uint32_t* Xs, float* xs, int M, int K, int terms, cudaStream_t st) {
    fp4x2_quant_rows_kernel<<<M, 256, 0, st>>>(X, Xd, Xs, xs, K, terms);
}
// kind: 1 = K1 (事前展開・1 項), 2 = K2 (事前展開・2 項), 3 = K3 (3 bit・2 項)
__declspec(dllexport) void fp4_moe_gu(int kind, const uint32_t* W, const float* gsW, const void* work, int n_work,
                                      const int32_t* tok_of_slot, const uint32_t* Xd, const uint32_t* Xs, const float* xs,
                                      __half* H, int n_ff, cudaStream_t st) {
    dim3 grid(n_work, n_ff / 128);
    const Fp4Work* w = reinterpret_cast<const Fp4Work*>(work);
    if (kind == 1) fp4_moe_gu_kernel<false, 1><<<grid, 256, 0, st>>>(W, gsW, w, tok_of_slot, Xd, Xs, xs, H, n_ff);
    else if (kind == 2) fp4_moe_gu_kernel<false, 2><<<grid, 256, 0, st>>>(W, gsW, w, tok_of_slot, Xd, Xs, xs, H, n_ff);
    else if (kind == 3) fp4_moe_gu_kernel<true, 2><<<grid, 256, 0, st>>>(W, gsW, w, tok_of_slot, Xd, Xs, xs, H, n_ff);
    else if (kind == 4) fp4_moe_gu_kernel<false, 2, true><<<grid, 256, 0, st>>>(W, gsW, w, tok_of_slot, Xd, Xs, xs, H, n_ff);
    else fp4_moe_gu_kernel<true, 2, true><<<grid, 256, 0, st>>>(W, gsW, w, tok_of_slot, Xd, Xs, xs, H, n_ff);
}
// 占有率 (SM あたりの常駐ブロック数)
__declspec(dllexport) int fp4_moe_gu_occupancy(int kind) {
    int n = 0;
    if (kind == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fp4_moe_gu_kernel<false, 1>, 256, 0);
    else if (kind == 2) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fp4_moe_gu_kernel<false, 2>, 256, 0);
    else if (kind == 3) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fp4_moe_gu_kernel<true, 2>, 256, 0);
    else if (kind == 4) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fp4_moe_gu_kernel<false, 2, true>, 256, 0);
    else cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fp4_moe_gu_kernel<true, 2, true>, 256, 0);
    return n;
}

} // namespace pipe2

namespace pipe2 {
// 小さい M (decode・DFlash2 検証) 用: 入力は FP16 のまま (量子化しない)、同じ K3 タイルをレジスタで値に戻して内積
// 1 block = まとまり 1 つ (1 expert、最大 32 割り当て) x 出力 128 行。warp = 16 行タイル、レーン (g,t) は行 g と g+8 の 16 列ずつ
__device__ __forceinline__ float f4_dot8(uint32_t w, const __half2* x) {   // 8 ニブル x 8 要素
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const float2 xf = __half22float2(x[j]);
        s += f4_val((w >> (8 * j)) & 15) * xf.x + f4_val((w >> (8 * j + 4)) & 15) * xf.y; }
    return s;
}
__device__ __forceinline__ float ue4m3_f(uint32_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? m * (1.f / 512.f) : __int_as_float(((e + 120) << 23) | (m << 20));
}
__global__ void __launch_bounds__(256) fp4_gu_small_kernel(const uint32_t* __restrict__ W, const float* __restrict__ gsW,
        const int32_t* __restrict__ sc, const __half* __restrict__ X, float* __restrict__ out, int n_ff) {
    constexpr int NB = 32, NRT = 32, TW = 100, K = 2048;
    __shared__ __align__(16) __half sx[K];
    const int c = blockIdx.x; if (c >= sc[0]) return;
    const int e = sc[F4_OFF_EXP + c], n = sc[F4_OFF_CNT + c], s0 = sc[F4_OFF_OFF + c];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rt = blockIdx.y * 8 + warp;
    const uint32_t* Wg = W + ((size_t)(e * 2 + 0) * NRT + rt) * NB * TW;
    const uint32_t* Wu = W + ((size_t)(e * 2 + 1) * NRT + rt) * NB * TW;
    const float gG = gsW[e * 2], gU = gsW[e * 2 + 1];
    for (int i = 0; i < n; ++i) {
        const int pr = sc[F4_OFF_ME + s0 + i], tok = pr >> 3;
        __syncthreads();
        reinterpret_cast<uint4*>(sx)[tid] = __ldg(reinterpret_cast<const uint4*>(X + (size_t)tok * K) + tid);
        __syncthreads();
        float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
        for (int kb = 0; kb < NB; ++kb) {
            const __half2* x0 = reinterpret_cast<const __half2*>(sx + kb * 64 + 8 * t);
            const __half2* x1 = reinterpret_cast<const __half2*>(sx + kb * 64 + 32 + 8 * t);
            const uint32_t* Tg = Wg + (size_t)kb * TW; const uint32_t* Tu = Wu + (size_t)kb * TW;
            const uint4 a = q3_tile_frag(Tg, lane), b = q3_tile_frag(Tu, lane);
            const uint8_t* sg = reinterpret_cast<const uint8_t*>(Tg + 96); const uint8_t* su = reinterpret_cast<const uint8_t*>(Tu + 96);
            ag0 += (f4_dot8(a.x, x0) + f4_dot8(a.z, x1)) * ue4m3_f(sg[g]);
            ag1 += (f4_dot8(a.y, x0) + f4_dot8(a.w, x1)) * ue4m3_f(sg[g + 8]);
            au0 += (f4_dot8(b.x, x0) + f4_dot8(b.z, x1)) * ue4m3_f(su[g]);
            au1 += (f4_dot8(b.y, x0) + f4_dot8(b.w, x1)) * ue4m3_f(su[g + 8]);
        }
        #pragma unroll
        for (int o = 1; o < 4; o <<= 1) { ag0 += __shfl_xor_sync(0xffffffff, ag0, o); ag1 += __shfl_xor_sync(0xffffffff, ag1, o);
            au0 += __shfl_xor_sync(0xffffffff, au0, o); au1 += __shfl_xor_sync(0xffffffff, au1, o); }
        if (t == 0) {
            const float g0 = ag0 * gG, g1 = ag1 * gG, u0 = au0 * gU, u1 = au1 * gU;
            out[(size_t)pr * n_ff + rt * 16 + g] = g0 / (1.f + __expf(-g0)) * u0;
            out[(size_t)pr * n_ff + rt * 16 + g + 8] = g1 / (1.f + __expf(-g1)) * u1;
        }
    }
}

// エンジンから: 並べ替え (scratch) は済んでいる前提。W = 層の K3 タイル [n_exp][2][32][32][100]、gs = [n_exp][2]
// M < small_m は FP16 入力の展開経路、それ以外は T1 (入力 2 項) + K3opt。戻り値 = 使った経路 (1 = 展開、2 = K3opt)
static uint32_t* g_f4_xd = nullptr; static uint32_t* g_f4_xs = nullptr; static float* g_f4_xx = nullptr; static int g_f4_cap = 0;
// 入力 2 項の作業バッファ (M=2048 で約 4.5 MiB)。全層で 1 つを使い回し、大きい M が来た時だけ取り直す
__declspec(dllexport) void fp4gu_prealloc(int M, int n_embd) {
    if (M <= g_f4_cap) return;
    cudaFree(g_f4_xd); cudaFree(g_f4_xs); cudaFree(g_f4_xx);
    cudaMalloc(&g_f4_xd, (size_t)M * (n_embd / 64) * 2 * 8 * 4); cudaMalloc(&g_f4_xs, (size_t)M * (n_embd / 64) * 2 * 4); cudaMalloc(&g_f4_xx, (size_t)M * 4);
    g_f4_cap = M;
}
static int g_f4_force = 0;   // ベンチ用: 1 = 展開経路、2 = K3opt に固定
__declspec(dllexport) void fp4gu_force_path(int p) { g_f4_force = p; }
__declspec(dllexport) int fp4gu_engine_run(const void* W, const void* gs, const __half* X, const int32_t* sc, float* out,
                                           int M, int n_ff, int n_embd, int max_ch, cudaStream_t st) {
    static const int small_m = std::getenv("PIPE2_FP4GU_SMALLM") ? atoi(std::getenv("PIPE2_FP4GU_SMALLM")) : 32;
    if (g_f4_force == 1 || (g_f4_force == 0 && M < small_m)) { fp4_gu_small_kernel<<<dim3(max_ch, n_ff / 128), 256, 0, st>>>(reinterpret_cast<const uint32_t*>(W), reinterpret_cast<const float*>(gs), sc, X, out, n_ff); return 1; }
    const uint32_t* Wt = reinterpret_cast<const uint32_t*>(W); const float* g = reinterpret_cast<const float*>(gs);
    if (M > g_f4_cap) fp4gu_prealloc(M, n_embd);
    fp4x2_quant_rows_kernel<<<M, 256, 0, st>>>(X, g_f4_xd, g_f4_xs, g_f4_xx, n_embd, 2);
    fp4_moe_gu_kernel<true, 2, true, true><<<dim3(max_ch, n_ff / 128), 256, 0, st>>>(Wt, g, reinterpret_cast<const Fp4Work*>(sc),
        sc + F4_OFF_ME, g_f4_xd, g_f4_xs, g_f4_xx, reinterpret_cast<__half*>(out), n_ff);
    return 2;
}
} // namespace pipe2
