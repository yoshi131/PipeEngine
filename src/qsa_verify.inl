// 共通 QSA verify (M=2〜8 行) の GPU 側 (2026-12-15、段 1、既定オフ)。kernels_batched.cu の末尾 (qsa_engine.inl の後) で取り込む。
// 位置の式は qsa_verify.h (CPU 境界試験 tools/qsa_verify_bounds.cpp と共通)。設計: tools/e2e/spec_qsa_mtp_design_20261215.md §9。
//  verify : 行ごとの生キーは層ごとの vkraw に置き、輪 (ring) は書かない。この窓で完成するブロックだけを pooled の確定長より先へ書く。
//  commit : 確定した先頭 n 行の生キーだけを輪へ書く。却下行は輪にも確定済みの pooled にも入らない。
#include "qsa_verify.h"
namespace pipe2 {
constexpr int kQsaScoreGrid = 144;   // ix_score_m1_kernel と同じ (行ごとに 144 ブロック)

// K4 の M 行版: 行 m は位置 d_pos+m。S は行ごとに gmax 要素。M=1 のときは ix_score_m1_kernel と同じ式 (加算順も同じ)
__global__ void __launch_bounds__(256) ix_score_rows_kernel(const float* __restrict__ qi, const float* __restrict__ pooled, float* __restrict__ S, const int32_t* __restrict__ d_pos, int Gs) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, m = blockIdx.y, p = d_pos[0] + m;
    if (qsa_is_dense(p)) return;                       // 全部を選ぶ行では点数は使わない
    const int cg = qsa_complete_blocks(p), step = gridDim.x * 8;
    float q[IX_H][4];
    #pragma unroll
    for (int h = 0; h < IX_H; ++h)
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[h][i] = __half2float(__float2half_rn(qi[(size_t)m * 512 + h * 128 + lane * 4 + i]));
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
        if (lane == 0) S[(size_t)m * Gs + g] = tot * rsqrtf(128.0f);
    }
}

static size_t qsa_verify_bytes_for(int n_attn, int gmax, int nsplit) {
    const int M = kQsaVerifyMaxM;
    return ((size_t)n_attn * M * 128 + (size_t)M * 2048 + (size_t)M * 512 * 2 + (size_t)M * gmax + (size_t)M * 16 * 256 + (size_t)M * 16 * nsplit * 256 + (size_t)M * 16 * nsplit * 2) * 4
         + (size_t)M * kQsaSelW * 2;
}
size_t qsa_verify_bytes(const QsaDecodeState* s) { return s ? qsa_verify_bytes_for(s->n_attn, s->gmax, s->nsplit) : 0; }
bool qsa_verify_alloc(QsaDecodeState* s) {
    if (!s) return false;
    if (s->verify_ready) return true;
    const int M = kQsaVerifyMaxM;
    bool ok = true;
    auto al = [&](auto** p, size_t bytes) { ok = ok && cudaMalloc(p, bytes) == cudaSuccess && cudaMemset(*p, 0, bytes) == cudaSuccess; };
    al(&s->vkraw, (size_t)s->n_attn * M * 128 * 4); al(&s->vxr, (size_t)M * 2048 * 4); al(&s->vqraw, (size_t)M * 512 * 4); al(&s->vqi, (size_t)M * 512 * 4);
    al(&s->vS, (size_t)M * s->gmax * 4); al(&s->vqrot, (size_t)M * 16 * 256 * 4); al(&s->vpo, (size_t)M * 16 * s->nsplit * 256 * 4); al(&s->vpml, (size_t)M * 16 * s->nsplit * 2 * 4);
    al(&s->vsel, (size_t)M * kQsaSelW * 2);
    if (!ok || cudaDeviceSynchronize() != cudaSuccess) { fprintf(stderr, "[Pipe2] QSA verify: buffer allocation failed (%s)\n", cudaGetErrorString(cudaGetLastError())); return false; }
    s->verify_ready = true;
    return true;
}

void qsa_dec_verify_attn(QsaDecodeState* s, int ai, const float* x, const void* wq, const void* wk, const float* qn, const float* kn,
                         const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out,
                         int M, const int32_t* d_pos, float eps, float kq_scale, bool dense_only, cudaStream_t st) {
    float* vk = s->vkraw + (size_t)ai * kQsaVerifyMaxM * 128;
    ix_round_bf16_kernel<<<(M * 2048 + 255) / 256, 256, 0, st>>>(x, s->vxr, M * 2048);
    launch_gemm_bf16_batched((const __nv_bfloat16*)wk, s->vxr, vk, M, 128, 2048, st);
    // この窓で完成するブロックを pooled の確定長より先へ書く (輪は読むだけ)。固定グリッド、個数は d_pos からカーネル内で決める
    ix_hist_pool_kernel<<<qsa_verify_pool_grid_max(M), 128, 0, st>>>(qsa_dec_ring(s, ai), vk, kn, qsa_dec_pooled(s, ai), 0, d_pos, M, 10000000.0f, eps);
    if (dense_only) return;
    launch_gemm_bf16_batched((const __nv_bfloat16*)wq, s->vxr, s->vqraw, M, 512, 2048, st);
    ix_q_prep_kernel<<<dim3(IX_H, M), 128, 0, st>>>(s->vqraw, qn, s->vqi, 0, 10000000.0f, eps, d_pos);
    ix_score_rows_kernel<<<dim3(kQsaScoreGrid, M), 256, 0, st>>>(s->vqi, qsa_dec_pooled(s, ai), s->vS, d_pos, s->gmax);
    ix_topk_kernel<<<M, 256, 0, st>>>(s->vS, s->gmax, s->vsel, 0, d_pos);
    attn_split_qrot_kernel<<<dim3(16, M), 256, 0, st>>>(q_full, s->vqrot, kq_scale);
    attn_share_part_kernel<4, 1, 0, true><<<dim3(4, s->nsplit, M), 256, 0, st>>>(s->vqrot, k_cache, v_cache, s->vpo, s->vpml, d_pos, kQsaDecodeWidth, s->nsplit, M, s->vsel);
    attn_split_combine_kernel<<<dim3(16, M), 256, 0, st>>>(s->vpo, s->vpml, attn_out, s->nsplit);
}
void qsa_dec_verify_commit(QsaDecodeState* s, int ai, int n, const int32_t* d_pos, cudaStream_t st) {
    ix_hist_ring_kernel<<<n, 128, 0, st>>>(s->vkraw + (size_t)ai * kQsaVerifyMaxM * 128, qsa_dec_ring(s, ai), 0, d_pos, n);
}
int qsa_dec_read_verify(QsaDecodeState* s, int what, int ai, void* out, int n) {
    if (!s || !s->verify_ready || ai < 0 || ai >= s->n_attn || !out || n <= 0) return 0;
    if (what == 6) {   // 直近の verify の最後の層の選択 [8][2051] (uint16)。M=1 の step の選択 (qsa_decode_state what 3) と照合する
        const int c = n < kQsaVerifyMaxM * kQsaSelW ? n : kQsaVerifyMaxM * kQsaSelW;
        return cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(out, s->vsel, (size_t)c * 2, cudaMemcpyDeviceToHost) == cudaSuccess ? c : 0;
    }
    const void* src = what == 4 ? (const void*)(s->vkraw + (size_t)ai * kQsaVerifyMaxM * 128) : what == 5 ? (const void*)qsa_dec_ring(s, ai) : nullptr;
    const int max_n = what == 4 ? kQsaVerifyMaxM * 128 : what == 5 ? kQsaRing * 128 : 0, c = n < max_n ? n : max_n;
    if (!src || c <= 0) return 0;
    return cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(out, src, (size_t)c * 4, cudaMemcpyDeviceToHost) == cudaSuccess ? c : 0;
}

// 1 層分: RoPE → KV 書き込み (M 行) → Attention。密の窓 (dense_only) は既存の密 Attention + 履歴の更新、それ以外は選んだ KV だけを読む。
// x = 層の入力 [M][2048]、ix_* = インデクサーの重み。位置は d_pos (窓の先頭)。
void launch_full_attn_qsa_verify_dpos(QsaDecodeState* s, int ai, const float* x, const void* ix_q, const void* ix_k, const float* ix_qn, const float* ix_kn,
        float* q_full, float* k_cur, const float* v_cur, float* gate_out, const float* q_norm_w, const float* k_norm_w,
        BlockQ4H64* k_cache, BlockQ4H64* v_cache, float* attn_out, int M, const int32_t* d_pos, float rope_base, float eps, bool dense_only, cudaStream_t st) {
    qk_norm_rope_batched_kernel<<<dim3(18, M), 256, 0, st>>>(q_full, k_cur, gate_out, q_norm_w, k_norm_w, M, 0, d_pos, rope_base, eps);
    kv_write_batched_kernel<<<dim3(2, M), 256, 0, st>>>(k_cur, v_cur, k_cache, v_cache, M, 0, d_pos);
    qsa_dec_verify_attn(s, ai, x, ix_q, ix_k, ix_qn, ix_kn, q_full, k_cache, v_cache, attn_out, M, d_pos, eps, 1.0f / 16.0f, dense_only, st);
    if (dense_only && !launch_attn_split(q_full, k_cache, v_cache, attn_out, M, d_pos, 1.0f / 16.0f, st))
        gqa_batched_kernel<<<dim3(16, M), 256, 0, st>>>(q_full, k_cache, v_cache, attn_out, M, 0, d_pos, 1.0f / 16.0f);
}
// 照合用 (確定済みの領域は触らない): mode 0 = verify の仮置き領域 (vkraw・vxr・vqraw・vqi・vS・vqrot・vpo・vpml・vsel) を全部 NaN / 0xFF で埋める (verify の前)、
// mode 1 = 確定待ちの窓の却下行 (行 n 以降) の生キー vkraw を NaN で埋める (commit は先頭 n 行しか読まないので結果は変わらないはず)
bool qsa_verify_poison(QsaDecodeState* s, int mode, int n) {
    if (!s || !s->verify_ready || cudaDeviceSynchronize() != cudaSuccess) return false;
    const int M = kQsaVerifyMaxM; bool ok = true;
    if (mode == 0) {
        ok = ok && cudaMemset(s->vkraw, 0xFF, (size_t)s->n_attn * M * 128 * 4) == cudaSuccess && cudaMemset(s->vxr, 0xFF, (size_t)M * 2048 * 4) == cudaSuccess
            && cudaMemset(s->vqraw, 0xFF, (size_t)M * 512 * 4) == cudaSuccess && cudaMemset(s->vqi, 0xFF, (size_t)M * 512 * 4) == cudaSuccess
            && cudaMemset(s->vS, 0xFF, (size_t)M * s->gmax * 4) == cudaSuccess && cudaMemset(s->vqrot, 0xFF, (size_t)M * 16 * 256 * 4) == cudaSuccess
            && cudaMemset(s->vpo, 0xFF, (size_t)M * 16 * s->nsplit * 256 * 4) == cudaSuccess && cudaMemset(s->vpml, 0xFF, (size_t)M * 16 * s->nsplit * 2 * 4) == cudaSuccess
            && cudaMemset(s->vsel, 0xFF, (size_t)M * kQsaSelW * 2) == cudaSuccess;
    } else if (mode == 1 && n >= 1 && n < M) {
        for (int ai = 0; ai < s->n_attn && ok; ++ai) ok = cudaMemset(s->vkraw + ((size_t)ai * M + n) * 128, 0xFF, (size_t)(M - n) * 128 * 4) == cudaSuccess;
    } else return false;
    return ok && cudaDeviceSynchronize() == cudaSuccess;
}
}  // namespace pipe2
