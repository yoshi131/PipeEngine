// 診断版の本体は hc_m1_fused_kernel (V1) の写しに打ち切り位置 (STAGE) を足したもの (2026-12-14 に一度生成)。V1 を変えたら写し直すこと。
// HC 単体診断 (hcdiag1、2026-12-14)。kernels_batched.cu の末尾で取り込む (同じ補助関数と量子化表を使う)。
__device__ unsigned int g_hc_diag_arrive;
__device__ unsigned int g_hc_diag_done;
__device__ unsigned int g_hc_diag_err;
__device__ unsigned int g_hc_diag_sink[256 * 64];

namespace pipe2 {

template <int STAGE>
__global__ void __launch_bounds__(256, 4) hc_m1_diag_kernel(
    const BlockQ4H64* __restrict__ W_dn, const __half* __restrict__ X_h16, float* __restrict__ Y, int N, int K, float scale_out,
    const BlockQ4H64* __restrict__ W_up, const float* __restrict__ xn, float* __restrict__ mixed, __half* __restrict__ mixed_h16, int n_embd) {
    const int G = gridDim.x;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, grp = lane >> 3, sub = lane & 7;
    __shared__ float smem[8];
    __shared__ __align__(16) __half s_lo[256];

    // ---- A: down (gemm_q4h64_batched_h16_wide_k_kernel<1,true> と同じ) ----
    {
        int n_blocks = K >> 6;
        const uint4* X8 = reinterpret_cast<const uint4*>(X_h16);
        uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);
        for (int row = blockIdx.x; row < N; row += G) {
            const BlockQ4H64* row_ptr = W_dn + (size_t)row * n_blocks;
            float acc = 0.0f;
            #pragma unroll 2
            for (int b = warp_id * 4 + grp; b < n_blocks; b += 32) {
                const BlockQ4H64* blk = row_ptr + b;
                float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
                const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
                uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
                __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
                __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
                __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
                __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);
                uint4 raw = __ldg(X8 + (b << 3) + sub);
                const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
                __half2 sv = __hmul2(h01, x2[0]);
                sv = __hfma2(h23, x2[1], sv);
                sv = __hfma2(h45, x2[2], sv);
                sv = __hfma2(h67, x2[3], sv);
                acc += d * (__half2float(sv.x) + __half2float(sv.y));
            }
            float v = acc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) smem[warp_id] = v;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += smem[w];
                Y[row] = tot * scale_out;
            }
            __syncthreads();
        }
    }
    if constexpr (STAGE >= 2) {
    // ---- 待ち合わせ ----
    if (tid == 0) {
        __threadfence();
        atomicAdd(&g_hc_diag_arrive, 1u);
        // 診断版は無限待ちにしない: 約 0.1 秒で諦めて異常の印を立てる
        const long long t0 = clock64();
        while (atomicAdd(&g_hc_diag_arrive, 0u) < (unsigned)G) { __nanosleep(32); if (clock64() - t0 > 250000000LL) { g_hc_diag_err = 1u; break; } }
        __threadfence();
    }
    __syncthreads();
    }
    if constexpr (STAGE >= 3) {
    // ---- B: lo = WHT(SiLU(Y[0..255])) を各ブロックの共有メモリへ (FUSE_SILU と同じ) ----
    if (tid < 64) {
        int w = tid >> 5, ln = tid & 31;
        float4 av = __ldcg(reinterpret_cast<const float4*>(Y + w * 128) + ln);
        float v0 = av.x / (1.0f + expf(-av.x));
        float v1 = av.y / (1.0f + expf(-av.y));
        float v2 = av.z / (1.0f + expf(-av.z));
        float v3 = av.w / (1.0f + expf(-av.w));
        wht128_warp_b(v0, v1, v2, v3, ln);
        reinterpret_cast<uint2*>(s_lo + w * 128)[ln] = pack_f4_to_h4(v0, v1, v2, v3);
    }
    __syncthreads();
    // STAGE 3 では s_lo を後で使わないので、計算が消されないように少しだけ書き出す
    if constexpr (STAGE == 3) { if (tid < 64) g_hc_diag_sink[(blockIdx.x & 255) * 64 + tid] = reinterpret_cast<const uint2*>(s_lo + (tid >> 5) * 128)[tid & 31].x; }
    }
    if constexpr (STAGE >= 4) {
    // ---- C: up + pre-mix (hc_up_pre_mix_batched_h16_kernel<1,true> と同じ) ----
    {
        int k8 = (grp << 3) + sub;
        uint4 x_reg = reinterpret_cast<const uint4*>(s_lo)[k8];
        uint32_t lut4_h = __ldg(&g_q4_t_h[lane & 15]);
        for (int it = blockIdx.x; it < (n_embd >> 3); it += G) {
            int i = it * 8 + warp_id;
            float mix_acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int row = c * n_embd + i;
                const BlockQ4H64* blk = W_up + (size_t)row * 4 + grp;
                float d = __half2float(__ushort_as_half(__ldg(&blk->d_fp16)));
                const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
                uint32_t q4 = (uint32_t)__ldg(qp16) | ((uint32_t)__ldg(qp16 + 1) << 16);
                __half2 h01 = q4_byte_to_h2_shfl((q4      ) & 0xFFu, lut4_h);
                __half2 h23 = q4_byte_to_h2_shfl((q4 >>  8) & 0xFFu, lut4_h);
                __half2 h45 = q4_byte_to_h2_shfl((q4 >> 16) & 0xFFu, lut4_h);
                __half2 h67 = q4_byte_to_h2_shfl((q4 >> 24),         lut4_h);
                const __half2* x2 = reinterpret_cast<const __half2*>(&x_reg);
                __half2 sv = __hmul2(h01, x2[0]);
                sv = __hfma2(h23, x2[1], sv);
                sv = __hfma2(h45, x2[2], sv);
                sv = __hfma2(h67, x2[3], sv);
                float g = d * (__half2float(sv.x) + __half2float(sv.y));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) g += __shfl_down_sync(0xffffffff, g, off);
                if (lane == 0) {
                    float xv = xn[(size_t)c * n_embd + i];
                    mix_acc += xv / (1.0f + expf(-g));
                }
            }
            if (lane == 0) mixed[i] = mix_acc * 0.25f;
        }
    }
    }
    if constexpr (STAGE >= 5) {
    // ---- D: 最後に終わったブロックが mixed に WHT-128 → FP16 (fwht_128_warp_h16_kernel と同じ) ----
    __shared__ bool s_last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        unsigned prev = atomicAdd(&g_hc_diag_done, 1u);
        s_last = (prev == (unsigned)G - 1);
    }
    __syncthreads();
    if (s_last) {
        __threadfence();
        for (int ch = warp_id; ch < (n_embd >> 7); ch += 8) {
            int idx4 = (ch << 5) + lane;
            float4 xv = __ldcg(reinterpret_cast<const float4*>(mixed) + idx4);
            wht128_warp_b(xv.x, xv.y, xv.z, xv.w, lane);
            reinterpret_cast<uint2*>(mixed_h16)[idx4] = pack_f4_to_h4(xv.x, xv.y, xv.z, xv.w);
        }
        if (tid == 0) { g_hc_diag_arrive = 0; g_hc_diag_done = 0; }
    }
    } else {
        // 打ち切った版 (STAGE 2〜4) は、待ち合わせのカウンタをここで戻す (最後に終わったブロックだけ)
        if constexpr (STAGE >= 2) {
            __syncthreads();
            if (tid == 0) { __threadfence(); if (atomicAdd(&g_hc_diag_done, 1u) == (unsigned)G - 1) { g_hc_diag_arrive = 0; g_hc_diag_done = 0; } }
        }
    }
}

// 重みの先読み / 追い出し: 32 B (L2 の 1 区画) ごとに 16 B 読む。L1 には残さない
__device__ unsigned int g_hc_diag_touch;
__global__ void hc_diag_touch_kernel(const char* __restrict__ p, long long bytes) {
    unsigned acc = 0;
    for (long long i = (long long)(blockIdx.x * blockDim.x + threadIdx.x) * 32; i + 16 <= bytes; i += (long long)gridDim.x * blockDim.x * 32) {
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p + i)); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x5A5A1234u) g_hc_diag_touch = acc;   // 読み込みを消させない
}
static void hc_diag_touch(const void* p, size_t bytes, cudaStream_t s) { hc_diag_touch_kernel<<<256, 256, 0, s>>>((const char*)p, (long long)bytes); }
// SM クロックの実測: 約 20 us の間の clock64 と globaltimer の進みの比 (MHz)
__global__ void hc_diag_clock_kernel(float* out) {
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const long long c0 = clock64();
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < 20000ULL);
    out[0] = (float)((double)(clock64() - c0) / (double)(t1 - t0) * 1000.0);
}

struct HcDiagSet { BlockQ4H64 *dn, *up; };
struct HcDiagOut { float* Y; float* mixed; __half* h16; };

// 復号表の照合: デバイス上の表を読み戻し、実モデル (Q3=LM8、Q4=LM16) の代表値と比べて csv に残す。戻り値 false = 読めないか違う
static bool hc_diag_lut_ok(FILE* f) {
    uint32_t h[16] = {}; float t[16] = {};
    if (cudaMemcpyFromSymbol(h, g_q4_t_h, sizeof(h)) != cudaSuccess || cudaMemcpyFromSymbol(t, g_q4_t_f, sizeof(t)) != cudaSuccess) { fprintf(f, "# FAIL cannot read the decode tables\n"); return false; }
    static const int kI[4] = {0, 7, 8, 15};
    static const float kWant[4] = {-2.732596f, -0.128397f, 0.128397f, 2.732596f};
    bool ok = true;
    for (int k = 0; k < 4; ++k) { const int i = kI[k]; ok &= t[i] == kWant[k] && (uint16_t)h[i] == __half_as_ushort(__float2half(kWant[k])); }
    fprintf(f, "# lut,%s,q4[0]=%.6f,q4[7]=%.6f,q4[8]=%.6f,q4[15]=%.6f,h16=%04x/%04x/%04x/%04x\n", ok ? "ok" : "MISMATCH", t[0], t[7], t[8], t[15], h[0], h[7], h[8], h[15]);
    return ok;
}

// csv に結果を書く。戻り値: 0 = 全部測れて一致、1 = 出力の不一致や不正な値、2 = 待ち合わせの時間切れ、3 = CUDA のエラーや確保の失敗、4 = 起動できない形
int hc_diag_impl(int n, int rotate, const char* csv) {
    const int N = 260, K = 8192, D = 2048, nbk = K >> 6;
    const size_t wdn = (size_t)N * nbk * sizeof(BlockQ4H64), wup = (size_t)4 * D * 4 * sizeof(BlockQ4H64), evict_b = 64u << 20;
    const size_t pn = 12288, pk = 2048, wpart = pn * (pk >> 6) * sizeof(BlockQ4H64);
    if (n < 10 || rotate < 2) return 4;
    FILE* f = fopen(csv, "w"); if (!f) return 3;
    // 失敗は最初の 1 件を記録して打ち切る (GPU の資源はプロセスの終了で返る)
    auto die = [&](int code, const char* what) { fprintf(f, "# FAIL %s (%s)\n# end rc=%d\n", what, cudaGetErrorString(cudaGetLastError()), code); fclose(f); return code; };
#define HC_CK(x) do { if ((x) != cudaSuccess) return die(3, #x); } while (0)
    set_quant_luts(true, true);   // 実モデルと同じ Q3=LM8・Q4=LM16 (表を入れないと重みの復号がすべて 0 になる)
    HC_CK(cudaGetLastError());
    if (!hc_diag_lut_ok(f)) return die(3, "decode table mismatch");
    // どのカーネルも起動する前に、常駐できるブロック数を確かめる。V1 の待ち合わせには時間切れが無いので、144 が常駐できなければ何も起動しない
    int dev = 0, sm = 0; HC_CK(cudaGetDevice(&dev)); HC_CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
    static const char* kName[6] = {"v1", "down", "barrier", "silu_wht", "up", "full"};
    auto fn_of = [&](int v) -> const void* {
        return v == 0 ? (const void*)hc_m1_fused_kernel : v == 1 ? (const void*)hc_m1_diag_kernel<1> : v == 2 ? (const void*)hc_m1_diag_kernel<2>
             : v == 3 ? (const void*)hc_m1_diag_kernel<3> : v == 4 ? (const void*)hc_m1_diag_kernel<4> : (const void*)hc_m1_diag_kernel<5>; };
    int occ[6] = {};
    for (int v = 0; v < 6; ++v) {
        cudaFuncAttributes fa{}; HC_CK(cudaFuncGetAttributes(&fa, fn_of(v))); HC_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[v], fn_of(v), 256, 0));
        fprintf(f, "# info,%s,regs=%d,local=%zu,shared=%zu,blocks_per_sm=%d,sm=%d,resident=%d\n", kName[v], fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes, occ[v], sm, occ[v] * sm);
    }
    if (occ[0] * sm < 144 || hc_m1_fused_grid() != 144) return die(4, "V1 cannot keep 144 blocks resident");
    uint32_t r = 7919u; auto rnd = [&]() { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
    std::vector<BlockQ4H64> h((std::max)(wpart, wup) / sizeof(BlockQ4H64));
    auto fill = [&](void* d, size_t bytes) {
        const size_t c = bytes / sizeof(BlockQ4H64);
        for (size_t i = 0; i < c; ++i) { h[i].d_fp16 = __half_as_ushort(__float2half(0.002f + (rnd() & 1023) * 1e-5f)); for (auto& q : h[i].qs) q = (uint8_t)rnd(); }
        return cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice);
    };
    std::vector<HcDiagSet> set((size_t)rotate);
    for (auto& s : set) { HC_CK(cudaMalloc(&s.dn, wdn)); HC_CK(cudaMalloc(&s.up, wup)); HC_CK(fill(s.dn, wdn)); HC_CK(fill(s.up, wup)); }
    __half *d_x = nullptr, *d_px = nullptr; float *d_xn = nullptr, *d_py = nullptr, *d_clk = nullptr; char* d_evict = nullptr; TileQ4H64_16* d_pw = nullptr;
    HcDiagOut ref{}, o{};
    HC_CK(cudaMalloc(&d_x, K * 2)); HC_CK(cudaMalloc(&d_xn, 4 * D * 4)); HC_CK(cudaMalloc(&d_evict, evict_b)); HC_CK(cudaMalloc(&d_pw, wpart)); HC_CK(cudaMalloc(&d_px, pk * 2)); HC_CK(cudaMalloc(&d_py, pn * 4)); HC_CK(cudaMalloc(&d_clk, 4));
    for (HcDiagOut* p : {&ref, &o}) { HC_CK(cudaMalloc(&p->Y, N * 4)); HC_CK(cudaMalloc(&p->mixed, D * 4)); HC_CK(cudaMalloc(&p->h16, D * 2)); }
    HC_CK(fill(d_pw, wpart)); HC_CK(cudaMemset(d_evict, 1, evict_b));
    { std::vector<__half> hx(K), hp(pk); std::vector<float> hxn(4 * D);
      for (auto& x : hx) x = __float2half((float)((int)(rnd() & 4095) - 2048) / 1024.0f);
      for (auto& x : hp) x = __float2half((float)((int)(rnd() & 4095) - 2048) / 1024.0f);
      for (auto& x : hxn) x = (float)((int)(rnd() & 4095) - 2048) / 700.0f;
      HC_CK(cudaMemcpy(d_x, hx.data(), K * 2, cudaMemcpyHostToDevice)); HC_CK(cudaMemcpy(d_px, hp.data(), pk * 2, cudaMemcpyHostToDevice)); HC_CK(cudaMemcpy(d_xn, hxn.data(), 4 * D * 4, cudaMemcpyHostToDevice)); }
    HC_CK(cudaGetLastError());
    cudaStream_t st, st2; HC_CK(cudaStreamCreate(&st)); HC_CK(cudaStreamCreate(&st2));
    cudaEvent_t ea, eb, ec; HC_CK(cudaEventCreate(&ea)); HC_CK(cudaEventCreate(&eb)); HC_CK(cudaEventCreate(&ec));

    { cudaDeviceProp pr{}; HC_CK(cudaGetDeviceProperties(&pr, dev)); fprintf(f, "# device,%s\n", pr.name); }
    auto launch = [&](int v, int G, const HcDiagSet& s, const HcDiagOut& d, cudaStream_t q) {
#define HC_ARGS s.dn, d_x, d.Y, N, K, 0.25f, s.up, d_xn, d.mixed, d.h16, D
        switch (v) {
        case 0: hc_m1_fused_kernel<<<G, 256, 0, q>>>(HC_ARGS); break;
        case 1: hc_m1_diag_kernel<1><<<G, 256, 0, q>>>(HC_ARGS); break;
        case 2: hc_m1_diag_kernel<2><<<G, 256, 0, q>>>(HC_ARGS); break;
        case 3: hc_m1_diag_kernel<3><<<G, 256, 0, q>>>(HC_ARGS); break;
        case 4: hc_m1_diag_kernel<4><<<G, 256, 0, q>>>(HC_ARGS); break;
        default: hc_m1_diag_kernel<5><<<G, 256, 0, q>>>(HC_ARGS); break;
        }
#undef HC_ARGS
    };
    int rc = 0;
    bool api_ok = true;   // 補助の読み出しが 1 度でも失敗したら false
    auto diag_err = [&]() { unsigned e = 0; if (cudaMemcpyFromSymbol(&e, g_hc_diag_err, 4) != cudaSuccess) { api_ok = false; return true; } return e != 0; };
    auto clock_mhz = [&]() { float m = 0; hc_diag_clock_kernel<<<1, 1, 0, st>>>(d_clk);
        if (cudaMemcpyAsync(&m, d_clk, 4, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess || !(m > 0)) api_ok = false; return m; };
    // 出力の比較: parts のビット 1 = Y、2 = mixed、4 = mixed_h16
    std::vector<float> ry(N), rm(D), y(N), m(D); std::vector<uint16_t> rh(D), hh(D);
    auto get = [&](const HcDiagOut& d, std::vector<float>& a, std::vector<float>& b, std::vector<uint16_t>& c) {
        return cudaStreamSynchronize(st) == cudaSuccess && cudaMemcpy(a.data(), d.Y, N * 4, cudaMemcpyDeviceToHost) == cudaSuccess
            && cudaMemcpy(b.data(), d.mixed, D * 4, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(c.data(), d.h16, D * 2, cudaMemcpyDeviceToHost) == cudaSuccess; };
    const int Gs[5] = {130, 132, 136, 140, 144};
    HC_CK(cudaMemset(ref.Y, 0, N * 4)); HC_CK(cudaMemset(ref.mixed, 0, D * 4)); HC_CK(cudaMemset(ref.h16, 0, D * 2));
    launch(0, 144, set[0], ref, st); HC_CK(cudaGetLastError());
    if (!get(ref, ry, rm, rh)) return die(3, "cannot read the reference output");
    // 基準の Y・mixed・mixed_h16 は、すべて有限で、0 でない値を持つこと (そうでなければ試験になっていない)
    { auto good = [](const std::vector<float>& v) { bool nz = false; for (float x : v) { if (!std::isfinite(x)) return false; nz |= x != 0.0f; } return nz; };
      bool hz = false, hf = true; for (uint16_t u : rh) { hz |= (u & 0x7FFF) != 0; hf &= (u & 0x7C00) != 0x7C00; }
      if (!good(ry) || !good(rm) || !hz || !hf) return die(1, "reference output is zero or not finite");
      fprintf(f, "# ref,ok\n"); }
    struct Run { int v, G; };
    std::vector<Run> runs;
    for (int G : Gs) runs.push_back({0, G});
    for (int G : {130, 144}) for (int v = 1; v <= 5; ++v) runs.push_back({v, G});
    for (int G : {132, 136, 140}) runs.push_back({5, G});
    // 起動できるかの確認 (全体の待ち合わせがある版は、全ブロックが同時に常駐できること)
    std::vector<Run> ok_runs;
    for (auto& x : runs) {
        if ((x.v == 0 || x.v >= 2) && x.G > occ[x.v] * sm) { fprintf(f, "# SKIP %s G=%d: resident %d\n", kName[x.v], x.G, occ[x.v] * sm); if (x.G == 130 || x.v == 0) rc = (std::max)(rc, 4); continue; }
        ok_runs.push_back(x);
    }
    // 一致の確認
    for (auto& x : ok_runs) {
        if (rc == 2 || rc == 3) break;
        HC_CK(cudaMemset(o.Y, 0, N * 4)); HC_CK(cudaMemset(o.mixed, 0, D * 4)); HC_CK(cudaMemset(o.h16, 0, D * 2));
        launch(x.v, x.G, set[0], o, st);
        if (!get(o, y, m, hh)) return die(3, "cannot read an output");
        const int parts = x.v == 0 || x.v == 5 ? 7 : x.v == 4 ? 3 : 1;
        const bool same = (!(parts & 1) || !memcmp(y.data(), ry.data(), N * 4)) && (!(parts & 2) || !memcmp(m.data(), rm.data(), D * 4)) && (!(parts & 4) || !memcmp(hh.data(), rh.data(), D * 2));
        fprintf(f, "# check,%s,%d,parts=%d,%s\n", kName[x.v], x.G, parts, same ? "match" : "MISMATCH");
        if (!same) rc = (std::max)(rc, 1);
        if (diag_err()) { fprintf(f, "# FAIL barrier timeout %s G=%d\n", kName[x.v], x.G); rc = 2; }
        if (cudaGetLastError() != cudaSuccess) { fprintf(f, "# FAIL cuda error %s G=%d\n", kName[x.v], x.G); rc = 3; }
    }
    fprintf(f, "pass,variant,grid,cond,n,median_us,p10_us,p90_us,min_us,max_us,mhz_before,mhz_after\n");
    auto row = [&](int pass, const char* v, int G, const char* cond, std::vector<float>& t, float m0, float m1) {
        std::sort(t.begin(), t.end()); const size_t c = t.size();
        fprintf(f, "%d,%s,%d,%s,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.0f\n", pass, v, G, cond, c, t[c / 2] * 1000.f, t[c / 10] * 1000.f, t[c * 9 / 10] * 1000.f, t[0] * 1000.f, t[c - 1] * 1000.f, m0, m1);
    };
    auto el = [&](cudaEvent_t a, cudaEvent_t b) { float ms = 0; if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) api_ok = false; else if (!(std::isfinite(ms) && ms > 0)) api_ok = false; return ms; };
    auto rec = [&](cudaEvent_t e, cudaStream_t q) { if (cudaEventRecord(e, q) != cudaSuccess) api_ok = false; };
    auto wait = [&](cudaStream_t q, cudaEvent_t e) { if (cudaStreamWaitEvent(q, e, 0) != cudaSuccess) api_ok = false; };
    auto sync = [&](cudaEvent_t e) { if (cudaEventSynchronize(e) != cudaSuccess) api_ok = false; };
    static const char* kCond[3] = {"hot", "cold", "rotate"};
    for (int pass = 0; pass < 2 && rc < 2; ++pass) {
        for (size_t k = 0; k < ok_runs.size() && rc < 2; ++k) {
            const Run x = ok_runs[pass ? ok_runs.size() - 1 - k : k];
            for (int cond = 0; cond < 3 && rc < 2; ++cond) {
                std::vector<float> t; const float m0 = clock_mhz();
                for (int i = -3; i < n; ++i) {
                    const HcDiagSet& s = set[cond == 2 ? (size_t)(i + 3) % set.size() : 0];
                    if (cond == 0) launch(x.v, x.G, s, o, st);               // 直前に同じ重みで 1 回 (計時の外)
                    if (cond == 1) hc_diag_touch(d_evict, evict_b, st);      // L2 の追い出し (計時の外)
                    rec(ea, st); launch(x.v, x.G, s, o, st); rec(eb, st);
                    sync(eb);
                    if (i >= 0) t.push_back(el(ea, eb));
                    if (!api_ok || cudaGetLastError() != cudaSuccess) { fprintf(f, "# FAIL cuda error or bad time %s G=%d %s\n", kName[x.v], x.G, kCond[cond]); rc = 3; break; }
                }
                if (diag_err()) { fprintf(f, "# FAIL barrier timeout %s G=%d\n", kName[x.v], x.G); rc = 2; }
                if (rc < 2 && (int)t.size() == n) row(pass, kName[x.v], x.G, kCond[cond], t, m0, clock_mhz());
                fflush(f);
            }
        }
        // 先読みの比較 (V1、G=144)。相手 = 12288×2048 の大きい行列。先読みと HC は同時に走らせない (HC の前に先読みの完了を待つ)
        std::vector<float> tp, th, tg, tg2, tp2, tot0, tot1;
        const int G = hc_m1_fused_grid(); const float m0 = clock_mhz();
        auto partner = [&]() { launch_gemm_q4h64_tile16_h16(d_pw, d_px, d_py, 1, (int)pn, (int)pk, 1.0f, st); };
        auto touch_hc = [&](cudaStream_t q) { hc_diag_touch(set[0].dn, wdn, q); hc_diag_touch(set[0].up, wup, q); };
        for (int i = -3; i < n && rc < 2; ++i) {
            // 先読み単体
            hc_diag_touch(d_evict, evict_b, st); rec(ea, st); touch_hc(st); rec(eb, st); sync(eb); if (i >= 0) tp.push_back(el(ea, eb));
            // 先読みした直後の HC
            hc_diag_touch(d_evict, evict_b, st); touch_hc(st); rec(ea, st); launch(0, G, set[0], o, st); rec(eb, st); sync(eb); if (i >= 0) th.push_back(el(ea, eb));
            // 相手だけ
            hc_diag_touch(d_evict, evict_b, st); rec(ea, st); partner(); rec(eb, st); sync(eb); if (i >= 0) tg.push_back(el(ea, eb));
            // 相手と先読みを同時に (相手の時間と、先読みの時間)
            hc_diag_touch(d_evict, evict_b, st); rec(ea, st); wait(st2, ea); touch_hc(st2); rec(ec, st2); partner(); rec(eb, st);
            sync(eb); sync(ec); if (i >= 0) { tg2.push_back(el(ea, eb)); tp2.push_back(el(ea, ec)); }
            // 全体: 相手 → HC (先読みなし)
            hc_diag_touch(d_evict, evict_b, st); rec(ea, st); partner(); launch(0, G, set[0], o, st); rec(eb, st); sync(eb); if (i >= 0) tot0.push_back(el(ea, eb));
            // 全体: 相手と先読みを同時 → 両方の完了を待って HC
            hc_diag_touch(d_evict, evict_b, st); rec(ea, st); wait(st2, ea); touch_hc(st2); rec(ec, st2); partner(); wait(st, ec); launch(0, G, set[0], o, st); rec(eb, st);
            sync(eb); if (i >= 0) tot1.push_back(el(ea, eb));
            if (!api_ok || cudaGetLastError() != cudaSuccess) { fprintf(f, "# FAIL cuda error or bad time in the prefetch comparison\n"); rc = 3; }
        }
        if (rc < 2 && (int)tot1.size() == n) {
            const float m1 = clock_mhz();
            row(pass, "prefetch_alone", G, "cold", tp, m0, m1); row(pass, "v1_after_prefetch", G, "cold", th, m0, m1);
            row(pass, "partner_alone", G, "cold", tg, m0, m1); row(pass, "partner_with_prefetch", G, "cold", tg2, m0, m1); row(pass, "prefetch_with_partner", G, "cold", tp2, m0, m1);
            row(pass, "total_partner_hc", G, "cold", tot0, m0, m1); row(pass, "total_partner_prefetch_hc", G, "cold", tot1, m0, m1);
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess || !api_ok) rc = (std::max)(rc, 3);
    fprintf(f, "# end rc=%d\n", rc); fclose(f);
    for (auto& s : set) { cudaFree(s.dn); cudaFree(s.up); }
    for (void* p : {(void*)d_x, (void*)d_xn, (void*)d_evict, (void*)d_pw, (void*)d_px, (void*)d_py, (void*)d_clk, (void*)ref.Y, (void*)ref.mixed, (void*)ref.h16, (void*)o.Y, (void*)o.mixed, (void*)o.h16}) cudaFree(p);
    cudaEventDestroy(ea); cudaEventDestroy(eb); cudaEventDestroy(ec); cudaStreamDestroy(st); cudaStreamDestroy(st2);
    return rc;
#undef HC_CK
}
}  // namespace pipe2
