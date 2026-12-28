// qsa_engine.h の実装。kernels_batched.cu の末尾 (qsa_decode.inl の後) で取り込む。起動する関数は CUDA Graph に取り込めるように何も確保しない
namespace pipe2 {

struct QsaDecodeState {
    int n_attn = 0, gmax = 0, nsplit = 0;
    bool error = false;
    float *pooled = nullptr, *ring = nullptr;                 // [n_attn][gmax][128]、[n_attn][16][128]
    uint16_t* sel = nullptr;                                  // [n_attn][2051]
    float *xr = nullptr, *qraw = nullptr, *kraw = nullptr, *qi = nullptr, *S = nullptr, *qrot = nullptr, *po = nullptr, *pml = nullptr;
    // 共通 QSA verify (M=2〜8 行、PIPE2_QSA_VERIFY=1、既定オフ) の作業領域。qsa_verify_alloc で初めて確保する (オフなら VRAM は増えない)
    float *vkraw = nullptr;                                   // [n_attn][8][128] 層ごとの verify 行の生キー (確定時に輪へ書く元)
    float *vxr = nullptr, *vqraw = nullptr, *vqi = nullptr, *vS = nullptr, *vqrot = nullptr, *vpo = nullptr, *vpml = nullptr;
    uint16_t* vsel = nullptr;                                 // [8][2051]
    bool verify_ready = false;
};
constexpr int kQsaSelW = 2051;

void qsa_dec_set_error(QsaDecodeState* s) { if (s) s->error = true; }
bool qsa_dec_take_error(QsaDecodeState* s) { const bool e = s && s->error; if (s) s->error = false; return e; }
void qsa_dec_destroy(QsaDecodeState* s) {
    if (!s) return;
    for (void* p : {(void*)s->pooled, (void*)s->ring, (void*)s->sel, (void*)s->xr, (void*)s->qraw, (void*)s->kraw, (void*)s->qi, (void*)s->S, (void*)s->qrot, (void*)s->po, (void*)s->pml,
                    (void*)s->vkraw, (void*)s->vxr, (void*)s->vqraw, (void*)s->vqi, (void*)s->vS, (void*)s->vqrot, (void*)s->vpo, (void*)s->vpml, (void*)s->vsel})
        if (p) cudaFree(p);
    delete s;
}
QsaDecodeState* qsa_dec_create(int n_attn, int max_ctx, float rope_base) {
    static_assert(kQsaSelW == 2048 + kQsaBlock - 1, "selection width");
    if (n_attn <= 0 || max_ctx < 4 || max_ctx > 65536) return nullptr;   // 選択は uint16
    QsaDecodeState* s = new QsaDecodeState();
    s->n_attn = n_attn; s->gmax = max_ctx / kQsaBlock; s->nsplit = (kQsaSelW + kQsaDecodeWidth - 1) / kQsaDecodeWidth;
    bool ok = true;
    auto al = [&](auto** p, size_t bytes) { ok = ok && cudaMalloc(p, bytes) == cudaSuccess && cudaMemset(*p, 0, bytes) == cudaSuccess; };
    al(&s->pooled, (size_t)n_attn * s->gmax * 128 * 4); al(&s->ring, (size_t)n_attn * kQsaRing * 128 * 4); al(&s->sel, (size_t)n_attn * kQsaSelW * 2);
    al(&s->xr, 2048 * 4); al(&s->qraw, 512 * 4); al(&s->kraw, 128 * 4); al(&s->qi, 512 * 4); al(&s->S, (size_t)s->gmax * 4); al(&s->qrot, 16 * 256 * 4);
    al(&s->po, (size_t)16 * s->nsplit * 256 * 4); al(&s->pml, (size_t)16 * s->nsplit * 2 * 4);
    double invf[32]; for (int i = 0; i < 32; ++i) invf[i] = pow((double)rope_base, -(double)(2 * i) / 64.0);
    ok = ok && cudaMemcpyToSymbol(c_ix_invf, invf, sizeof(invf)) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) { fprintf(stderr, "[Pipe2] QSA decode: buffer allocation failed (%s)\n", cudaGetErrorString(cudaGetLastError())); qsa_dec_destroy(s); return nullptr; }
    return s;
}
static inline float* qsa_dec_pooled(QsaDecodeState* s, int ai) { return s->pooled + (size_t)ai * s->gmax * 128; }
static float* qsa_dec_pooled_ptr(QsaDecodeState* s, int ai) { return qsa_dec_pooled(s, ai); }
static inline float* qsa_dec_ring(QsaDecodeState* s, int ai) { return s->ring + (size_t)ai * kQsaRing * 128; }

void qsa_dec_history_prefill(QsaDecodeState* s, int ai, const float* kraw, const float* kn, int M, int p0, float eps, cudaStream_t st) {
    const float base = 10000000.0f;   // c_ix_invf は作成時に base で作ってある (ここの base は使われない)
    const int cnt = qsa_update_block_count(p0, M);
    if (cnt > 0) ix_hist_pool_kernel<<<cnt, 128, 0, st>>>(qsa_dec_ring(s, ai), kraw, kn, qsa_dec_pooled(s, ai), p0, nullptr, M, base, eps);
    ix_hist_ring_kernel<<<M - qsa_ring_write_begin(M), 128, 0, st>>>(kraw, qsa_dec_ring(s, ai), p0, nullptr, M);
}
static void qsa_dec_history_from_kraw1(QsaDecodeState* s, int ai, const float* kn, const int32_t* d_pos, float eps, cudaStream_t st) {
    ix_hist_pool_kernel<<<1, 128, 0, st>>>(qsa_dec_ring(s, ai), s->kraw, kn, qsa_dec_pooled(s, ai), 0, d_pos, 1, 10000000.0f, eps);
    ix_hist_ring_kernel<<<1, 128, 0, st>>>(s->kraw, qsa_dec_ring(s, ai), 0, d_pos, 1);
}
void qsa_dec_history_step(QsaDecodeState* s, int ai, const float* x, const void* wk, const float* kn, const int32_t* d_pos, float eps, cudaStream_t st) {
    ix_round_bf16_kernel<<<8, 256, 0, st>>>(x, s->xr, 2048);
    launch_gemm_bf16_batched((const __nv_bfloat16*)wk, s->xr, s->kraw, 1, 128, 2048, st);
    qsa_dec_history_from_kraw1(s, ai, kn, d_pos, eps, st);
}
void qsa_dec_attn_step(QsaDecodeState* s, int ai, const float* x, const void* wq, const void* wk, const float* qn, const float* kn,
                       const float* q_full, const BlockQ4H64* k_cache, const BlockQ4H64* v_cache, float* attn_out,
                       const int32_t* d_pos, float eps, float kq_scale, cudaStream_t st) {
    uint16_t* sel = s->sel + (size_t)ai * kQsaSelW;
    qsa_dec_history_step(s, ai, x, wk, kn, d_pos, eps, st);
    launch_gemm_bf16_batched((const __nv_bfloat16*)wq, s->xr, s->qraw, 1, 512, 2048, st);
    ix_q_prep_kernel<<<dim3(IX_H, 1), 128, 0, st>>>(s->qraw, qn, s->qi, 0, 10000000.0f, eps, d_pos);
    ix_score_m1_kernel<<<144, 256, 0, st>>>(s->qi, qsa_dec_pooled(s, ai), s->S, d_pos);
    ix_topk_kernel<<<1, 256, 0, st>>>(s->S, s->gmax, sel, 0, d_pos);
    attn_split_qrot_kernel<<<dim3(16, 1), 256, 0, st>>>(q_full, s->qrot, kq_scale);
    attn_share_part_kernel<4, 1, 0, true><<<dim3(4, s->nsplit, 1), 256, 0, st>>>(s->qrot, k_cache, v_cache, s->po, s->pml, d_pos, kQsaDecodeWidth, s->nsplit, 1, sel);
    attn_split_combine_kernel<<<dim3(16, 1), 256, 0, st>>>(s->po, s->pml, attn_out, s->nsplit);
}
bool qsa_dec_poison(QsaDecodeState* s) {
    return s && cudaDeviceSynchronize() == cudaSuccess && cudaMemset(s->pooled, 0xFF, (size_t)s->n_attn * s->gmax * 128 * 4) == cudaSuccess
        && cudaMemset(s->ring, 0xFF, (size_t)s->n_attn * kQsaRing * 128 * 4) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}
void qsa_ix_buffers(const float** kraw, const float** qi, const uint16_t** sel, bool* ready) { *kraw = g_ix_kraw; *qi = g_ix_qi; *sel = g_ix_sel; *ready = g_ix_ready; }
void qsa_dec_buffers(QsaDecodeState* s, int ai, const float** kraw, const float** qi, const float** S, const uint16_t** sel) {
    *kraw = s->kraw; *qi = s->qi; *S = s->S; *sel = s->sel + (size_t)ai * kQsaSelW;
}
int qsa_dec_read(QsaDecodeState* s, int what, int ai, void* out, int n) {
    if (!s || ai < 0 || ai >= s->n_attn || !out || n <= 0) return 0;
    const int max_n = what == 2 ? s->gmax * 128 : what == 3 ? kQsaSelW : 0, c = n < max_n ? n : max_n;
    if (c <= 0) return 0;
    const void* src = what == 2 ? (const void*)qsa_dec_pooled(s, ai) : (const void*)(s->sel + (size_t)ai * kQsaSelW);
    return cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(out, src, (size_t)c * (what == 2 ? 4 : 2), cudaMemcpyDeviceToHost) == cudaSuccess ? c : 0;
}
}  // namespace pipe2
