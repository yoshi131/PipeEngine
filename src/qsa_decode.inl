// 生成 (M=1) の QSA の単体カーネル (実装 1、2026-12-14)。kernels_batched.cu の末尾で取り込む。エンジンには組み込んでいない。
#include <functional>
// K1 射影 (入力を BF16 に丸めて既存の BF16 GEMV)、K2 ix_q_prep_kernel、K3a プール、K3b 輪へ書く、K4 点数、K5 ix_topk_kernel、
// K6 attn_share_part_kernel<4,1,0,true>、K7 attn_split_combine_kernel。位置の式は qsa_decode.h。
#include <algorithm>
#include <cmath>
#include <vector>

namespace pipe2 {

__global__ void ix_round_bf16_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {   // prefill の速い版と同じ入力の丸め
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(__float2bfloat16(x[i]));
}

// K3a: この呼び出しで完成するブロックを作る (ブロック 1 個 = 128 スレッド)。p0 より前は輪、p0 以降は今の入力。式と加算順は ix_k_pool_kernel と同じ
__global__ void __launch_bounds__(128) ix_hist_pool_kernel(const float* __restrict__ ring, const float* __restrict__ kraw, const float* __restrict__ kn, float* __restrict__ pooled,
        int p0_host, const int32_t* __restrict__ d_pos, int M, float base, float eps) {
    const int b = blockIdx.x, d = threadIdx.x, p0 = d_pos ? d_pos[0] : p0_host;
    if (b >= qsa_update_block_count(p0, M)) return;
    const int g = qsa_update_first_block(p0) + b;
    __shared__ float red[4], sv[128];
    float v = 0.f;
    #pragma unroll
    for (int j = 0; j < kQsaBlock; ++j) {
        const int q = g * kQsaBlock + j;
        v += qsa_pos_from_ring(q, p0) ? ring[(size_t)qsa_ring_slot(q) * 128 + d] : kraw[(size_t)(q - p0) * 128 + d];
    }
    v *= (1.0f / kQsaBlock);
    const float inv = rsqrtf(ix_block_sum128(v * v, red) / 128.0f + eps);
    sv[d] = v * inv * kn[d];
    __syncthreads();
    pooled[(size_t)g * 128 + d] = ix_rope(sv, d, g * kQsaBlock, base);
}
// K3b: 末尾 (最大 16 行) を輪へ。K3a の後に起動すること
__global__ void __launch_bounds__(128) ix_hist_ring_kernel(const float* __restrict__ kraw, float* __restrict__ ring, int p0_host, const int32_t* __restrict__ d_pos, int M) {
    const int m = qsa_ring_write_begin(M) + blockIdx.x, d = threadIdx.x, p0 = d_pos ? d_pos[0] : p0_host;
    if (m < M) ring[(size_t)qsa_ring_slot(p0 + m) * 128 + d] = kraw[(size_t)m * 128 + d];
}
// K4: 1 warp が 1 ブロックのキーを受け持ち、4 head の内積をとる。q と k は prefill の点数 (テンソルコア版) と同じく FP16 に丸めて FP32 で足す
__global__ void __launch_bounds__(256) ix_score_m1_kernel(const float* __restrict__ qi, const float* __restrict__ pooled, float* __restrict__ S, const int32_t* __restrict__ d_pos) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, p = d_pos[0];
    if (qsa_is_dense(p)) return;                       // 全部を選ぶ長さでは点数は使わない
    const int cg = qsa_complete_blocks(p), step = gridDim.x * 8;
    float q[IX_H][4];
    #pragma unroll
    for (int h = 0; h < IX_H; ++h)
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[h][i] = __half2float(__float2half_rn(qi[h * 128 + lane * 4 + i]));
    for (int g = blockIdx.x * 8 + w; g < cg; g += step) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(pooled + (size_t)g * 128) + lane);
        const float k0 = __half2float(__float2half_rn(kv.x)), k1 = __half2float(__float2half_rn(kv.y)), k2 = __half2float(__float2half_rn(kv.z)), k3 = __half2float(__float2half_rn(kv.w));
        float tot = 0.f;
        #pragma unroll
        for (int h = 0; h < IX_H; ++h) {
            float a = q[h][0] * k0 + q[h][1] * k1 + q[h][2] * k2 + q[h][3] * k3;
            #pragma unroll
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            tot += fmaxf(a, 0.f);
        }
        if (lane == 0) S[g] = tot * rsqrtf(128.0f);
    }
}

namespace qsad {
constexpr int kLayers = 10, kCtx = 32768, kGmax = kCtx / 4, kScoreGrid = 144, kKvTok = kCtx;
constexpr float kBase = 10000000.0f, kEps = 1e-6f;
constexpr double kTolProj = 1e-6, kTolScore = 5e-4, kTolAttn = 2e-6;   // 実測の前に決めた許容値 (相対 RMS)

struct Layer {
    __nv_bfloat16 *wq = nullptr, *wk = nullptr; void* wa = nullptr;   // wa: q/k/v の GEMV と重ねる試験の相手 (Q4H64 [9216][2048])
    float *ring = nullptr, *pooled = nullptr; BlockQ4H64 *kc = nullptr, *vc = nullptr;
};
struct Work {
    float *cur = nullptr, *xr = nullptr, *qraw = nullptr, *kraw = nullptr, *qi = nullptr, *S = nullptr, *qn = nullptr, *kn = nullptr;
    uint16_t* sel = nullptr; float *q_full = nullptr, *qrot = nullptr, *po = nullptr, *pml = nullptr, *out = nullptr, *gemv = nullptr; __half* cur_h = nullptr; int32_t* d_pos = nullptr;
};

static double rel_rms(const std::vector<double>& ref, const std::vector<float>& got) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) { if (!std::isfinite(got[i])) return 1e30; se += (got[i] - ref[i]) * (got[i] - ref[i]); sr += ref[i] * ref[i]; }
    return sr > 0 ? std::sqrt(se / sr) : 1e30;   // 参照が全部 0 なら試験になっていない
}
template <class T> static bool down(std::vector<T>& h, const void* d) { return cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess; }
static bool random_to(void* d, size_t n, unsigned seed, float scale, bool bf16) {   // [-scale, scale) の乱数
    std::vector<float> f(n); std::vector<__nv_bfloat16> b(bf16 ? n : 0);
    unsigned r = seed; for (size_t i = 0; i < n; ++i) { r = r * 1664525u + 1013904223u; f[i] = ((r >> 8) / 8388608.0f - 1.0f) * scale; if (bf16) b[i] = __float2bfloat16(f[i]); }
    return cudaMemcpy(d, bf16 ? (const void*)b.data() : (const void*)f.data(), n * (bf16 ? 2 : 4), cudaMemcpyHostToDevice) == cudaSuccess;
}
}  // namespace qsad

// 戻り値: 0 = 合格、1 = 照合の不一致、3 = CUDA のエラー。時間の良し悪しは csv を読む側 (qsad_report.py) が判定する
static int qsa_decode_diag_impl(int n, const char* csv) {
    using namespace qsad;
    if (n < 10) return 3;
    FILE* f = fopen(csv, "w"); if (!f) return 3;
    auto die = [&](int code, const char* what) { fprintf(f, "# FAIL %s (%s)\n# end rc=%d\n", what, cudaGetErrorString(cudaGetLastError()), code); fclose(f); return code; };
#define QD_CK(x) do { if ((x) != cudaSuccess) return die(3, #x); } while (0)
#define QD_KERR() do { if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return die(3, "kernel error"); } while (0)
    set_quant_luts(true, true);
    static double invf[32]; for (int i = 0; i < 32; ++i) invf[i] = pow((double)kBase, -(double)(2 * i) / 64.0);
    QD_CK(cudaMemcpyToSymbol(c_ix_invf, invf, sizeof(invf)));
    int rc = 0;
    auto check = [&](const char* name, int pos, int width, double v, double tol) {
        const bool ok = std::isfinite(v) && v <= tol;
        fprintf(f, "# check,%s,pos=%d,width=%d,value=%.3e,tol=%.1e,%s\n", name, pos, width, v, tol, ok ? "OK" : "NG"); fflush(f);
        if (!ok) rc = 1;
    };
    Work w; std::vector<Layer> L(kLayers);
    const size_t kvb = (size_t)kKvTok * 2 * 4 * sizeof(BlockQ4H64), wab = (size_t)9216 * (2048 / 64) * sizeof(BlockQ4H64);
    QD_CK(cudaMalloc(&w.cur, 2048 * 4)); QD_CK(cudaMalloc(&w.xr, 2048 * 4)); QD_CK(cudaMalloc(&w.cur_h, 2048 * 2)); QD_CK(cudaMalloc(&w.qraw, 512 * 4)); QD_CK(cudaMalloc(&w.kraw, 2048 * 128 * 4));
    QD_CK(cudaMalloc(&w.qi, 512 * 4)); QD_CK(cudaMalloc(&w.S, kGmax * 4)); QD_CK(cudaMalloc(&w.qn, 128 * 4)); QD_CK(cudaMalloc(&w.kn, 128 * 4)); QD_CK(cudaMalloc(&w.sel, 2051 * 2));
    QD_CK(cudaMalloc(&w.q_full, 8192 * 4)); QD_CK(cudaMalloc(&w.qrot, 16 * 256 * 4)); QD_CK(cudaMalloc(&w.po, (size_t)16 * 256 * 256 * 4)); QD_CK(cudaMalloc(&w.pml, 16 * 256 * 2 * 4));
    QD_CK(cudaMalloc(&w.out, 4096 * 4)); QD_CK(cudaMalloc(&w.gemv, 9216 * 4)); QD_CK(cudaMalloc(&w.d_pos, 4));
    bool up = random_to(w.cur, 2048, 1u, 2.0f, false) && random_to(w.qn, 128, 2u, 1.5f, false) && random_to(w.kn, 128, 3u, 1.5f, false) && random_to(w.q_full, 8192, 4u, 4.0f, false);
    for (int i = 0; i < kLayers; ++i) {
        Layer& a = L[i];
        QD_CK(cudaMalloc(&a.wq, (size_t)512 * 2048 * 2)); QD_CK(cudaMalloc(&a.wk, (size_t)128 * 2048 * 2)); QD_CK(cudaMalloc(&a.wa, wab));
        QD_CK(cudaMalloc(&a.ring, kQsaRing * 128 * 4)); QD_CK(cudaMalloc(&a.pooled, (size_t)kGmax * 128 * 4)); QD_CK(cudaMalloc(&a.kc, kvb)); QD_CK(cudaMalloc(&a.vc, kvb));
        up = up && random_to(a.wq, (size_t)512 * 2048, 10u + i, 0.05f, true) && random_to(a.wk, (size_t)128 * 2048, 30u + i, 0.05f, true)
                && random_to(a.pooled, (size_t)kGmax * 128, 50u + i, 1.0f, false) && random_to(a.ring, kQsaRing * 128, 70u + i, 1.0f, false);
        QD_CK(cudaMemset(a.wa, 0x35, wab));   // 相手の重みは固定の値 (時間だけを見る)
        attn_selftest_fill_kernel<<<dim3(kKvTok, 2), 256>>>(a.kc, kKvTok, 100u + i); attn_selftest_fill_kernel<<<dim3(kKvTok, 2), 256>>>(a.vc, kKvTok, 200u + i);
    }
    if (!up) return die(3, "upload");
    QD_KERR();
    ix_round_bf16_kernel<<<8, 256>>>(w.cur, w.xr, 2048);
    cudaStream_t st, aux; QD_CK(cudaStreamCreate(&st)); QD_CK(cudaStreamCreate(&aux));
    auto set_pos = [&](int p) { return cudaMemcpy(w.d_pos, &p, 4, cudaMemcpyHostToDevice) == cudaSuccess; };
    auto proj_q = [&](Layer& a, cudaStream_t s) { launch_gemm_bf16_batched(a.wq, w.xr, w.qraw, 1, 512, 2048, s); };
    auto proj_k = [&](Layer& a, cudaStream_t s) { launch_gemm_bf16_batched(a.wk, w.xr, w.kraw, 1, 128, 2048, s); };
    auto k2 = [&](cudaStream_t s) { ix_q_prep_kernel<<<dim3(IX_H, 1), 128, 0, s>>>(w.qraw, w.qn, w.qi, 0, kBase, kEps, w.d_pos); };
    auto k3a = [&](Layer& a, cudaStream_t s) { ix_hist_pool_kernel<<<1, 128, 0, s>>>(a.ring, w.kraw, w.kn, a.pooled, 0, w.d_pos, 1, kBase, kEps); };
    auto k3b = [&](Layer& a, cudaStream_t s) { ix_hist_ring_kernel<<<1, 128, 0, s>>>(w.kraw, a.ring, 0, w.d_pos, 1); };
    auto k4 = [&](Layer& a, cudaStream_t s) { ix_score_m1_kernel<<<kScoreGrid, 256, 0, s>>>(w.qi, a.pooled, w.S, w.d_pos); };
    auto k5 = [&](cudaStream_t s) { ix_topk_kernel<<<1, 256, 0, s>>>(w.S, kGmax, w.sel, 0, w.d_pos); };
    auto qrot = [&](cudaStream_t s) { attn_split_qrot_kernel<<<dim3(16, 1), 256, 0, s>>>(w.q_full, w.qrot, 1.0f / 16.0f); };
    auto nsp = [](int width) { return (2051 + width - 1) / width; };
    auto k6 = [&](Layer& a, int width, cudaStream_t s) { attn_share_part_kernel<4, 1, 0, true><<<dim3(4, nsp(width), 1), 256, 0, s>>>(w.qrot, a.kc, a.vc, w.po, w.pml, w.d_pos, width, nsp(width), 1, w.sel); };
    auto k7 = [&](int ns, cudaStream_t s) { attn_split_combine_kernel<<<dim3(16, 1), 256, 0, s>>>(w.po, w.pml, w.out, ns); };
    // 今の密な経路 (B4・幅 512、27,648 超は BAL54)
    auto dense = [&](Layer& a, int pos, cudaStream_t s) {
        const int ns = kCtx / 512;
        if (pos + 1 > 512 * 54) attn_share_part_kernel<4, 1, 54><<<dim3(4, ns, 1), 256, 0, s>>>(w.qrot, a.kc, a.vc, w.po, w.pml, w.d_pos, 512, ns, 1, nullptr);
        else attn_share_part_kernel<4, 1><<<dim3(4, ns, 1), 256, 0, s>>>(w.qrot, a.kc, a.vc, w.po, w.pml, w.d_pos, 512, ns, 1, nullptr);
        attn_split_combine_kernel<<<dim3(16, 1), 256, 0, s>>>(w.po, w.pml, w.out, ns);
    };

    // ---- 照合 1: 射影。丸めた入力の倍精度参照との差 (加算順)、丸めない入力との差 (入力の丸め、参考)
    {
        std::vector<float> hx(2048), hxr(2048), got(512); std::vector<__nv_bfloat16> hw((size_t)512 * 2048);
        if (!down(hx, w.cur) || !down(hxr, w.xr) || !down(hw, L[0].wq)) return die(3, "download");
        proj_q(L[0], st); QD_KERR(); if (!down(got, w.qraw)) return die(3, "download");
        std::vector<double> ref(512), ref32(512);
        for (int i = 0; i < 512; ++i) { double a = 0, b = 0; for (int k = 0; k < 2048; ++k) { const double ww = (double)__bfloat162float(hw[(size_t)i * 2048 + k]); a += ww * hxr[k]; b += ww * hx[k]; } ref[i] = a; ref32[i] = b; }
        check("k1_order", 0, 0, rel_rms(ref, got), kTolProj);
        double se = 0, sr = 0; for (int i = 0; i < 512; ++i) { se += (ref32[i] - ref[i]) * (ref32[i] - ref[i]); sr += ref32[i] * ref32[i]; }
        fprintf(f, "# info,input_rounding_rel_rms=%.3e\n", std::sqrt(se / std::max(sr, 1e-30)));
    }
    // ---- 照合 2: 履歴の更新 (大小・半端な開始位置・M=1) が、全部まとめてプールした結果とビット一致
    {
        const int total = 4200;
        float *all = nullptr, *p_ref = nullptr, *p_inc = nullptr, *ring = nullptr;
        QD_CK(cudaMalloc(&all, (size_t)total * 128 * 4)); QD_CK(cudaMalloc(&p_ref, (size_t)kGmax * 128 * 4)); QD_CK(cudaMalloc(&p_inc, (size_t)kGmax * 128 * 4)); QD_CK(cudaMalloc(&ring, kQsaRing * 128 * 4));
        if (!random_to(all, (size_t)total * 128, 900u, 1.0f, false)) return die(3, "upload");
        QD_CK(cudaMemset(p_ref, 0, (size_t)kGmax * 128 * 4)); QD_CK(cudaMemset(p_inc, 0, (size_t)kGmax * 128 * 4)); QD_CK(cudaMemset(ring, 0xFF, kQsaRing * 128 * 4));
        ix_k_pool_kernel<<<total / 4, 128, 0, st>>>(all, w.kn, p_ref, 0, kBase, kEps);
        const int sizes[] = {2048, 3, 1, 1, 1, 14, 40, 1, 2, 13, 1, 1000, 7, 1, 1, 1};
        int p0 = 0, i = 0;
        while (p0 < total) {
            const int M = std::min(total - p0, sizes[i++ % 16]);
            const int cnt = qsa_update_block_count(p0, M);
            const float* in = all + (size_t)p0 * 128;
            if (cnt > 0) ix_hist_pool_kernel<<<cnt, 128, 0, st>>>(ring, in, w.kn, p_inc, p0, nullptr, M, kBase, kEps);
            ix_hist_ring_kernel<<<M - qsa_ring_write_begin(M), 128, 0, st>>>(in, ring, p0, nullptr, M);
            p0 += M;
        }
        QD_KERR();
        std::vector<float> a((size_t)(total / 4) * 128), b(a.size()); if (!down(a, p_ref) || !down(b, p_inc)) return die(3, "download");
        double diff = 0; for (size_t j = 0; j < a.size(); ++j) if (memcmp(&a[j], &b[j], 4)) diff += 1;
        check("k3_history_bits", total, 0, diff, 0.0);
        cudaFree(all); cudaFree(p_ref); cudaFree(p_inc); cudaFree(ring);
    }
    // ---- 照合 3: Q の準備 (ビット一致)、点数 (FP32 の参照)、top-k (CPU の並べ替えと一致)
    for (int pos : {2051, 8000, 28000, 28001, 28002, 28003, 32766, 32767}) {   // 28000〜28003 = 末尾 1,2,3,0 件、32767 = 上限
        Layer& a = L[0]; if (!set_pos(pos)) return die(3, "pos");
        proj_q(a, st); k2(st); QD_KERR();
        std::vector<float> q1(512), q2(512); if (!down(q1, w.qi)) return die(3, "download");
        ix_q_prep_kernel<<<dim3(IX_H, 1), 128, 0, st>>>(w.qraw, w.qn, w.qi, pos, kBase, kEps, nullptr); QD_KERR(); if (!down(q2, w.qi)) return die(3, "download");
        check("k2_bits", pos, 0, memcmp(q1.data(), q2.data(), 2048) ? 1.0 : 0.0, 0.0);
        const int cg = qsa_complete_blocks(pos);
        k4(a, st); QD_KERR();
        std::vector<float> s1(cg), hp((size_t)cg * 128); if (!down(s1, w.S) || !down(hp, a.pooled)) return die(3, "download");
        std::vector<double> sref(cg);
        for (int g = 0; g < cg; ++g) { double t = 0; for (int h = 0; h < IX_H; ++h) { double d = 0; for (int k = 0; k < 128; ++k) d += (double)q2[h * 128 + k] * hp[(size_t)g * 128 + k]; t += std::max(d, 0.0); } sref[g] = t / std::sqrt(128.0); }
        check("k4_score", pos, 0, rel_rms(sref, s1), kTolScore);
        k5(st); QD_KERR();
        const int cnt = qsa_selected_count(pos);
        std::vector<uint16_t> sel(cnt); if (!down(sel, w.sel)) return die(3, "download");
        std::vector<int> ord(cg); for (int g = 0; g < cg; ++g) ord[g] = g;
        std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return s1[x] > s1[y]; });
        ord.resize(std::min(cg, kQsaTopBlocks)); std::sort(ord.begin(), ord.end());
        std::vector<uint16_t> want; for (int g : ord) for (int j = 0; j < 4; ++j) want.push_back((uint16_t)(g * 4 + j));
        for (int q = cg * 4; q <= pos; ++q) want.push_back((uint16_t)q);
        check("k5_select", pos, 0, want == sel ? 0.0 : 1.0, 0.0);
    }
    // 同点は小さい番号から: 点数を固定値で与える。(0) 全部同点 (1) 上位の群の後、切れ目が同点の群の途中にくる
    for (int kind = 0; kind < 2; ++kind) {
        const int pos = 28002, cg = qsa_complete_blocks(pos);
        std::vector<float> s(kGmax, 0.0f); for (int g = 0; g < cg; ++g) s[g] = (kind == 1 && g % 23 == 5) ? 2.0f : 1.0f;
        if (!set_pos(pos)) return die(3, "pos");
        QD_CK(cudaMemcpy(w.S, s.data(), (size_t)kGmax * 4, cudaMemcpyHostToDevice));
        k5(st); QD_KERR();
        std::vector<int> ord; for (int g = 0; g < cg && kind == 1; ++g) if (s[g] == 2.0f) ord.push_back(g);
        for (int g = 0; g < cg && (int)ord.size() < kQsaTopBlocks; ++g) if (s[g] == 1.0f) ord.push_back(g);
        std::sort(ord.begin(), ord.end());
        std::vector<uint16_t> want, sel(qsa_selected_count(pos)); for (int g : ord) for (int j = 0; j < 4; ++j) want.push_back((uint16_t)(g * 4 + j));
        for (int q = cg * 4; q <= pos; ++q) want.push_back((uint16_t)q);
        if (!down(sel, w.sel)) return die(3, "download");
        check("k5_tie", pos, kind, want == sel ? 0.0 : 1.0, 0.0);
    }
    // ---- 照合 4: 選択 KV の Attention。長さ 2,051 以下は密 (幅 512) とビット一致。幅 512/256/128 は倍精度の参照と比較
    for (int pos : {700, 2050, 2051, 28000, 28001, 28002, 28003, 32766, 32767}) {   // 選択数の最大 2,051 は末尾 3 件の位置
        Layer& a = L[0]; if (!set_pos(pos)) return die(3, "pos");
        proj_q(a, st); k2(st); k4(a, st); k5(st); qrot(st); QD_KERR();
        const int cnt = qsa_selected_count(pos);
        std::vector<uint16_t> sel(cnt); std::vector<float> hq(8192); std::vector<BlockQ4H64> hk((size_t)(pos + 1) * 8), hv((size_t)(pos + 1) * 8);
        if (!down(sel, w.sel) || !down(hq, w.q_full) || !down(hk, a.kc) || !down(hv, a.vc)) return die(3, "download");
        auto deq = [](const BlockQ4H64* h4, int i) { const BlockQ4H64& bl = h4[i >> 6]; const int sub = i & 63; const uint8_t by = bl.qs[sub >> 1]; const int q = (sub & 1) ? (by >> 4) : (by & 15);
            __half_raw hr; hr.x = bl.d_fp16; return (double)(q - 8) * (double)__half2float(__half(hr)); };
        auto wht = [](std::vector<double>& v) { for (int s = 1; s < 256; s <<= 1) for (int i = 0; i < 256; ++i) if (!(i & s)) { const double x = v[i], y = v[i | s]; v[i] = x + y; v[i | s] = x - y; } for (auto& x : v) x *= 0.0625; };
        std::vector<double> ref(4096);
        for (int qh = 0; qh < 16; ++qh) {
            const int kh = qh >> 3;
            std::vector<double> qv(256), acc(256, 0.0), sc(cnt); for (int i = 0; i < 256; ++i) qv[i] = (double)hq[qh * 512 + i] / 16.0; wht(qv);
            double mx = -1e300;
            for (int t = 0; t < cnt; ++t) { double d = 0; const BlockQ4H64* h4 = &hk[((size_t)sel[t] * 2 + kh) * 4]; for (int i = 0; i < 256; ++i) d += qv[i] * deq(h4, i); sc[t] = d; mx = std::max(mx, d); }
            double l = 0; for (int t = 0; t < cnt; ++t) { const double p = std::exp(sc[t] - mx); l += p; const BlockQ4H64* h4 = &hv[((size_t)sel[t] * 2 + kh) * 4]; for (int i = 0; i < 256; ++i) acc[i] += p * deq(h4, i); }
            for (auto& x : acc) x /= l;
            wht(acc);
            for (int i = 0; i < 256; ++i) ref[qh * 256 + i] = acc[i];
        }
        std::vector<float> got(4096), dn(4096);
        for (int width : {512, 256, 128}) {
            QD_CK(cudaMemset(w.out, 0xFF, 4096 * 4));
            k6(a, width, st); k7(nsp(width), st); QD_KERR(); if (!down(got, w.out)) return die(3, "download");
            check("k6_attn_ref", pos, width, rel_rms(ref, got), kTolAttn);
            if (width == 512 && qsa_is_dense(pos)) {
                QD_CK(cudaMemset(w.out, 0xFF, 4096 * 4)); dense(a, pos, st); QD_KERR(); if (!down(dn, w.out)) return die(3, "download");
                check("k6_dense_bits", pos, width, memcmp(dn.data(), got.data(), 4096 * 4) ? 1.0 : 0.0, 0.0);
            }
        }
    }
    // ---- 時間。個別 (分析用) と、10 層を続けて流した全体 (合否用)
    cudaEvent_t ea, eb; QD_CK(cudaEventCreate(&ea)); QD_CK(cudaEventCreate(&eb));
    fprintf(f, "kind,name,pos,width,n,median_us,p10_us,p90_us\n");
    bool tok = true;
    auto measure = [&](const char* kind, const char* name, int pos, int width, const std::function<void()>& body) {
        std::vector<float> t;
        for (int i = -10; i < n; ++i) {
            tok &= cudaEventRecord(ea, st) == cudaSuccess; body(); tok &= cudaEventRecord(eb, st) == cudaSuccess && cudaEventSynchronize(eb) == cudaSuccess && cudaStreamSynchronize(aux) == cudaSuccess;
            float ms = 0; tok &= cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess && std::isfinite(ms) && ms > 0;
            if (i >= 0) t.push_back(ms * 1000.0f);
        }
        std::sort(t.begin(), t.end());
        fprintf(f, "%s,%s,%d,%d,%d,%.2f,%.2f,%.2f\n", kind, name, pos, width, n, t[n / 2], t[n / 10], t[n * 9 / 10]); fflush(f);
    };
    cudaEvent_t ev_in, ev_proj; QD_CK(cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming)); QD_CK(cudaEventCreateWithFlags(&ev_proj, cudaEventDisableTiming));
    auto other = [&](Layer& a) { launch_gemm_q4h64_tile16_h16(a.wa, w.cur_h, w.gemv, 1, 9216, 2048, 1.0f, st); };   // attn q (8192) + k/v (1024) 相当の相手
    QD_CK(cudaMemset(w.cur_h, 0x3C, 2048 * 2));
    for (int pos : {8000, 28000}) {
        if (!set_pos(pos)) return die(3, "pos");
        // 個別
        Layer& a = L[0];
        proj_q(a, st); proj_k(a, st); k2(st); k4(a, st); k5(st); qrot(st);
        measure("stage", "k1_q", pos, 0, [&] { ix_round_bf16_kernel<<<8, 256, 0, st>>>(w.cur, w.xr, 2048); proj_q(a, st); });
        measure("stage", "k1_k", pos, 0, [&] { proj_k(a, st); });
        measure("stage", "k2_qprep", pos, 0, [&] { k2(st); });
        measure("stage", "k3a_pool", pos, 0, [&] { k3a(a, st); });   // pos % 4 == 0 では完成しない
        if (!set_pos(pos + 3)) return die(3, "pos");
        measure("stage", "k3a_pool_done", pos + 3, 0, [&] { k3a(a, st); });
        if (!set_pos(pos)) return die(3, "pos");
        measure("stage", "k3b_ring", pos, 0, [&] { k3b(a, st); });
        measure("stage", "k4_score", pos, 0, [&] { k4(a, st); });
        measure("stage", "k5_topk", pos, 0, [&] { k5(st); });
        measure("stage", "qrot", pos, 0, [&] { qrot(st); });
        for (int width : {512, 256, 128}) {
            measure("stage", "k6_attn", pos, width, [&] { k6(a, width, st); });
            measure("stage", "k7_combine", pos, width, [&] { k7(nsp(width), st); });
        }
        // 全体: 10 層を続けて。位置の余り 4 通り (pos + 0〜3。pos + 3 でブロックが完成する) を同じ段で測り、集計側で平均する
        measure("chain", "other", pos, 0, [&] { for (auto& x : L) other(x); });
        for (int off = 0; off < 4; ++off) {
            const int at = pos + off; if (!set_pos(at)) return die(3, "pos");
            auto qsa_rest = [&](Layer& x, int width) { k2(st); k3a(x, st); k3b(x, st); k4(x, st); k5(st); qrot(st); k6(x, width, st); k7(nsp(width), st); };
            measure("chain", "dense", at, 512, [&] { for (auto& x : L) { qrot(st); dense(x, at, st); } });
            measure("chain", "other_dense", at, 512, [&] { for (auto& x : L) { other(x); qrot(st); dense(x, at, st); } });
            for (int width : {512, 256, 128}) {
                measure("chain", "qsa", at, width, [&] { for (auto& x : L) { ix_round_bf16_kernel<<<8, 256, 0, st>>>(w.cur, w.xr, 2048); proj_q(x, st); proj_k(x, st); qsa_rest(x, width); } });
                measure("chain", "other_qsa_serial", at, width, [&] { for (auto& x : L) { other(x); ix_round_bf16_kernel<<<8, 256, 0, st>>>(w.cur, w.xr, 2048); proj_q(x, st); proj_k(x, st); qsa_rest(x, width); } });
                measure("chain", "other_qsa_overlap", at, width, [&] {
                    for (auto& x : L) {   // 射影は補助ストリームで相手の GEMV と重ねる
                        tok &= cudaEventRecord(ev_in, st) == cudaSuccess && cudaStreamWaitEvent(aux, ev_in, 0) == cudaSuccess;
                        ix_round_bf16_kernel<<<8, 256, 0, aux>>>(w.cur, w.xr, 2048); proj_q(x, aux); proj_k(x, aux);
                        tok &= cudaEventRecord(ev_proj, aux) == cudaSuccess;
                        other(x);
                        tok &= cudaStreamWaitEvent(st, ev_proj, 0) == cudaSuccess;
                        qsa_rest(x, width);
                    }
                });
            }
        }
        if (!tok || cudaGetLastError() != cudaSuccess) return die(3, "cuda error or bad time");
    }
    fprintf(f, "# end rc=%d\n", rc); fclose(f);
    // GPU の資源はプロセスの終了で返る
    return rc;
#undef QD_CK
#undef QD_KERR
}
}  // namespace pipe2
