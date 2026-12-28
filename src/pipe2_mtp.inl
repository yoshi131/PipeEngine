// MTP (nextn) ドラフト器 (2026-12-16)。pipe2_engine.cpp の末尾付近から include される (namespace pipe2 の中)。
// 設計: tools/e2e/spec_qsa_mtp_design_20261215.md §14。既定オフ (環境変数 PIPE2_MTP=1 と mtp_load の呼び出しが両方ないと何もしない)。
//  - 重みは別ファイル (tools/mtp/pack_mtp.py の出力)。blk.40.* の 1 層 (QSA 付き Attention + MoE) と nextn の入出力部分、24,000 語彙のドラフト用ヘッド。
//  - 入力と出力ヘッドは本体と共有: トークン埋め込み (host の BF16 表)・full 語彙の出力 (impl_->output_w。NVFP4 サイドカーも経由)。
//  - 専用の KV (1 層) と QSA 履歴 (qsa_dec_create(1,...))、作業用の残差 d_res。作業バッファ (d_xn、d_cur、MoE 用など) は本体の step と同じものを
//    使う (同じストリームで順番に動くので衝突しない。本体の d_res_hc と KV には書かない)。
//  - 1 ステップ = 1 位置: (トークン x_q, 本体の最終残差 h_{q-1} または MTP 自身の前の出力) → MTP の KV を位置 q に書く → (full の時) 次トークンの argmax。
//  - 巻き戻し: 位置 q を書き直すだけでよい (KV・輪・pooled は先頭から順に上書きする限り整合する)。確定した行 i=1..n-1 を KV だけ更新 (kv_only) して、
//    次の full ステップから連鎖させる。
//  - SAM などの別のドラフト源は、ホスト側で mtp_draft の結果と並べて verify に渡す形を想定 (ここでは実装しない)。
// GPU での数値検証は未実施 (この版はオフライン実装・ビルドまで)。
#include <chrono>

static constexpr int kMtpMaxBatch = 256;
struct MtpState {
    // 重み
    void* d_w = nullptr; size_t w_bytes = 0;
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *ix_qn = nullptr, *ix_kn = nullptr;
    const float *router = nullptr, *shexp_gate = nullptr, *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
    const void *hc_attn_down = nullptr, *hc_attn_up = nullptr, *hc_ffn_down = nullptr, *hc_ffn_up = nullptr, *head_down = nullptr, *head_up = nullptr;
    const void *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_o = nullptr, *ix_q = nullptr, *ix_k = nullptr;
    const void *gate_exps = nullptr, *up_exps = nullptr, *down_exps = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr;
    const void *eh_proj = nullptr, *draft_w = nullptr; int32_t* d_draft_ids = nullptr; int n_draft = 0;
    bool gu_q2h = false, dn_q2h = false, dn_q4h = true;
    // 状態
    BlockQ4H64 *k_cache = nullptr, *v_cache = nullptr; QsaDecodeState* qdec = nullptr; int max_ctx = 0;
    float *d_res = nullptr, *d_prev_h = nullptr, *d_zero_h = nullptr, *d_emb = nullptr, *d_hn = nullptr, *d_en = nullptr, *d_cat = nullptr, *d_logits = nullptr;
    __half* d_cat_h = nullptr; int32_t *d_pos = nullptr, *d_argmax = nullptr, *h_argmax = nullptr;
    float* h_emb_ring = nullptr; int32_t* h_pos_ring = nullptr; int ring_i = 0;
    // prefill の追いつき (バッチ)。prefill_batch = 0 で 1 行ずつの旧方式に戻る
    int prefill_batch = 256;
    float *d_bres = nullptr, *d_bsh = nullptr, *d_bhn = nullptr, *d_ben = nullptr, *d_bemb = nullptr, *d_bcat = nullptr, *d_bkraw = nullptr; __half* d_bcat_h = nullptr;
    double ms_prefill_hook = 0; long n_prefill_rows = 0;
    int use_draft_vocab = 1;      // 1 = 24,000 語彙、0 = full 語彙
    int mtp_len = 0;              // MTP の KV が連続して覆っている長さ (位置 0 から)。-1 = 欠落
    // 統計
    double ms_full = 0, ms_kv = 0, ms_draft_calls = 0; long n_full = 0, n_kv = 0, n_draft_calls = 0, n_drafted = 0;
    size_t vram_bytes = 0;
    ~MtpState() {
        cudaFree(d_w); cudaFree(d_draft_ids); cudaFree(k_cache); cudaFree(v_cache); qsa_dec_destroy(qdec);
        cudaFree(d_res); cudaFree(d_prev_h); cudaFree(d_zero_h); cudaFree(d_emb); cudaFree(d_hn); cudaFree(d_en); cudaFree(d_cat); cudaFree(d_logits);
        cudaFree(d_bres); cudaFree(d_bsh); cudaFree(d_bhn); cudaFree(d_ben); cudaFree(d_bemb); cudaFree(d_bcat); cudaFree(d_bkraw); cudaFree(d_bcat_h);
        cudaFree(d_cat_h); cudaFree(d_pos); cudaFree(d_argmax);
        if (h_argmax) cudaFreeHost(h_argmax); if (h_emb_ring) cudaFreeHost(h_emb_ring); if (h_pos_ring) cudaFreeHost(h_pos_ring);
    }
};
static void mtp_free_state(void* p) { delete static_cast<MtpState*>(p); }
#define MTP() (static_cast<MtpState*>(impl_->mtp))

bool Pipe2Engine::mtp_load(const std::string& path, int use_draft_vocab) {
    const char* e = std::getenv("PIPE2_MTP");
    if (!(e && atoi(e) == 1)) { fprintf(stderr, "[MTP] PIPE2_MTP=1 でないので読み込まない (既定オフ)\n"); return false; }
    if (!impl_ || !impl_->output_w || !impl_->h_tok_embd) { fprintf(stderr, "[MTP] 本体が読み込まれていない\n"); return false; }
    if (impl_->mtp) { fprintf(stderr, "[MTP] すでに読み込み済み\n"); return false; }
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[MTP] 開けない: %s\n", path.c_str()); return false; }
    Pipe2Header h{}; f.read((char*)&h, sizeof(h));
    if (!f || h.magic != PIPE2_MAGIC) { fprintf(stderr, "[MTP] ヘッダが不正\n"); return false; }
    std::vector<Pipe2TensorEntry> ents(h.n_tensors);
    f.read((char*)ents.data(), sizeof(Pipe2TensorEntry) * ents.size());
    const size_t data_start = ((sizeof(Pipe2Header) + sizeof(Pipe2TensorEntry) * ents.size() + 255) / 256) * 256;
    size_t total = 0; for (auto& t : ents) total = std::max<size_t>(total, t.offset + t.nbytes);
    auto m = std::make_unique<MtpState>(); MtpState* S = m.get();
    const int D = (int)hdr_.n_embd, hc = (int)hdr_.hc_mult; cudaStream_t st = impl_->stream;
    if (h.n_embd != (uint32_t)D) { fprintf(stderr, "[MTP] n_embd が本体と違う\n"); return false; }
    CUDA_CHECK(cudaMalloc(&S->d_w, total)); S->w_bytes = total; S->vram_bytes += total;
    { std::vector<char> buf(64u << 20); f.seekg((std::streamoff)data_start);
      for (size_t off = 0; off < total; off += buf.size()) {
          const size_t n = std::min(buf.size(), total - off); f.read(buf.data(), (std::streamsize)n);
          if (!f) { fprintf(stderr, "[MTP] 読み込み失敗\n"); return false; }
          CUDA_CHECK(cudaMemcpy((char*)S->d_w + off, buf.data(), n, cudaMemcpyHostToDevice)); } }
    std::unordered_map<std::string, const Pipe2TensorEntry*> idx; for (auto& t : ents) idx[t.name] = &t;
    auto getp = [&](const char* n) -> const void* { auto it = idx.find(n); return it == idx.end() ? nullptr : (const void*)((char*)S->d_w + it->second->offset); };
    auto dtype = [&](const char* n) -> uint32_t { auto it = idx.find(n); return it == idx.end() ? 999u : it->second->dtype; };
    S->hc_attn_norm = (const float*)getp("blk.40.hc_attn_norm.weight"); S->hc_attn_down = getp("blk.40.hc_attn_down_inject.weight"); S->hc_attn_up = getp("blk.40.hc_attn_up.weight");
    S->hc_ffn_norm = (const float*)getp("blk.40.hc_ffn_norm.weight"); S->hc_ffn_down = getp("blk.40.hc_ffn_down_inject.weight"); S->hc_ffn_up = getp("blk.40.hc_ffn_up.weight");
    S->attn_q = getp("blk.40.attn_q.weight"); S->attn_k = getp("blk.40.attn_k.weight"); S->attn_v = getp("blk.40.attn_v.weight"); S->attn_o = getp("blk.40.attn_output.weight");
    S->q_norm = (const float*)getp("blk.40.attn_q_norm.weight"); S->k_norm = (const float*)getp("blk.40.attn_k_norm.weight");
    S->ix_q = getp("blk.40.indexer.q_proj.weight"); S->ix_k = getp("blk.40.indexer.k_proj.weight");
    S->ix_qn = (const float*)getp("blk.40.indexer.q_norm.weight"); S->ix_kn = (const float*)getp("blk.40.indexer.k_norm.weight");
    S->router = (const float*)getp("blk.40.ffn_gate_inp.weight"); S->shexp_gate = (const float*)getp("blk.40.ffn_gate_inp_shexp.weight");
    S->gate_exps = getp("blk.40.ffn_gate_exps.weight"); S->up_exps = getp("blk.40.ffn_up_exps.weight"); S->down_exps = getp("blk.40.ffn_down_exps.weight");
    S->sh_gate = getp("blk.40.ffn_gate_shexp.weight"); S->sh_up = getp("blk.40.ffn_up_shexp.weight"); S->sh_down = getp("blk.40.ffn_down_shexp.weight");
    S->eh_proj = getp("blk.40.nextn.eh_proj.weight"); S->enorm = (const float*)getp("blk.40.nextn.enorm.weight"); S->hnorm = (const float*)getp("blk.40.nextn.hnorm.weight");
    S->head_norm = (const float*)getp("blk.40.nextn.hc_head_norm.weight"); S->head_down = getp("blk.40.nextn.hc_head_down.weight"); S->head_up = getp("blk.40.nextn.hc_head_up.weight");
    S->draft_w = getp("mtp.output_draft.weight");
    const void* ids_f = getp("mtp.draft_ids.weight");
    const void* must[] = {S->hc_attn_norm, S->hc_attn_down, S->hc_attn_up, S->hc_ffn_norm, S->hc_ffn_down, S->hc_ffn_up, S->attn_q, S->attn_k, S->attn_v, S->attn_o, S->q_norm,
        S->k_norm, S->ix_q, S->ix_k, S->ix_qn, S->ix_kn, S->router, S->shexp_gate, S->gate_exps, S->up_exps, S->down_exps, S->sh_gate, S->sh_up, S->sh_down, S->eh_proj,
        S->enorm, S->hnorm, S->head_norm, S->head_down, S->head_up, S->draft_w, ids_f};
    for (size_t i = 0; i < sizeof(must) / sizeof(must[0]); ++i) if (!must[i]) { fprintf(stderr, "[MTP] 必要なテンソルがない (番号 %zu)\n", i); return false; }
    S->gu_q2h = dtype("blk.40.ffn_gate_exps.weight") == DTYPE_Q2H_G128; S->dn_q2h = dtype("blk.40.ffn_down_exps.weight") == DTYPE_Q2H_G128;
    S->dn_q4h = dtype("blk.40.ffn_down_exps.weight") == DTYPE_Q4H_G64;
    if (S->gu_q2h || S->dn_q2h || dtype("blk.40.ffn_gate_exps.weight") != DTYPE_Q3H_G128) { fprintf(stderr, "[MTP] expert の形式が想定外 (gate/up は Q3H_G128 のみ)\n"); return false; }
    S->n_draft = (int)idx["mtp.output_draft.weight"]->shape[1];
    { // ドラフト語彙の ID (F32 で保存) → int32
        std::vector<float> idf(S->n_draft); CUDA_CHECK(cudaMemcpy(idf.data(), ids_f, S->n_draft * 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> idi(S->n_draft); for (int i = 0; i < S->n_draft; ++i) idi[i] = (int32_t)idf[i];
        CUDA_CHECK(cudaMalloc(&S->d_draft_ids, S->n_draft * 4)); S->vram_bytes += S->n_draft * 4;
        CUDA_CHECK(cudaMemcpy(S->d_draft_ids, idi.data(), S->n_draft * 4, cudaMemcpyHostToDevice)); }
    { // 並べ替え (本体と同じ: 密な Q4H → 16 行タイル、Q3H expert → 16 行タイル、Q4H down は半分ずつ)
        const int n_exp = 256, n_ff = 512;
        size_t tmp_bytes = (size_t)n_exp * n_ff * (D >> 7) * sizeof(BlockQ3H128); void* tmp = nullptr; CUDA_CHECK(cudaMalloc(&tmp, tmp_bytes));
        auto rp4 = [&](const void* w, int rows, int k) { launch_repack_q4h64_to_tile16(const_cast<void*>(w), tmp, 1, rows, k >> 6, st); };
        launch_repack_q3h128_to_tile16(const_cast<void*>(S->gate_exps), tmp, n_exp, n_ff, D >> 7, st);
        launch_repack_q3h128_to_tile16(const_cast<void*>(S->up_exps), tmp, n_exp, n_ff, D >> 7, st);
        if (S->dn_q4h) { const size_t half = (size_t)(n_exp / 2) * D * (n_ff >> 6) * sizeof(BlockQ4H64);
            for (int hh = 0; hh < 2; ++hh) launch_repack_q4h64_to_tile16((char*)const_cast<void*>(S->down_exps) + hh * half, tmp, n_exp / 2, D, n_ff >> 6, st); }
        else launch_repack_q3h128_to_tile16(const_cast<void*>(S->down_exps), tmp, n_exp, D, n_ff >> 7, st);
        rp4(S->attn_q, 8192, D); rp4(S->attn_k, 512, D); rp4(S->attn_v, 512, D); rp4(S->attn_o, D, 4096);
        rp4(S->sh_gate, 512, D); rp4(S->sh_up, 512, D); rp4(S->sh_down, D, 512); rp4(S->eh_proj, D, 4096); rp4(S->draft_w, S->n_draft, D);
        CUDA_CHECK(cudaStreamSynchronize(st)); cudaFree(tmp); }
    S->max_ctx = impl_->max_ctx; const size_t kv = (size_t)S->max_ctx * 2 * 4 * sizeof(BlockQ4H64);
    CUDA_CHECK(cudaMalloc(&S->k_cache, kv)); CUDA_CHECK(cudaMalloc(&S->v_cache, kv)); S->vram_bytes += 2 * kv;
    if (impl_->qdec) { S->qdec = qsa_dec_create(1, S->max_ctx, hdr_.rope_freq_base); if (!S->qdec) { fprintf(stderr, "[MTP] QSA 履歴の確保に失敗\n"); return false; } }
    auto fa = [&](float** p, size_t n) { CUDA_CHECK(cudaMalloc((void**)p, n * 4)); S->vram_bytes += n * 4; return true; };
    fa(&S->d_res, 8192); fa(&S->d_prev_h, 8192); fa(&S->d_zero_h, 8192); fa(&S->d_emb, 2048); fa(&S->d_hn, 8192); fa(&S->d_en, 2048); fa(&S->d_cat, 4 * 4096);
    fa(&S->d_logits, (size_t)hdr_.n_vocab);
    CUDA_CHECK(cudaMemset(S->d_zero_h, 0, 8192 * 4)); CUDA_CHECK(cudaMemset(S->d_prev_h, 0, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&S->d_cat_h, 4 * 4096 * 2)); CUDA_CHECK(cudaMalloc(&S->d_pos, 4)); CUDA_CHECK(cudaMalloc(&S->d_argmax, 4));
    CUDA_CHECK(cudaHostAlloc(&S->h_argmax, 4, cudaHostAllocDefault)); CUDA_CHECK(cudaHostAlloc(&S->h_emb_ring, 16 * 2048 * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&S->h_pos_ring, 16 * 4, cudaHostAllocDefault));
    { const size_t B = kMtpMaxBatch; const char* eb = std::getenv("PIPE2_MTP_PREFILL_BATCH");
      if (eb) S->prefill_batch = std::max(0, std::min((int)kMtpMaxBatch, atoi(eb)));
      fa(&S->d_bres, B * 8192); fa(&S->d_bsh, B * 8192); fa(&S->d_bhn, B * 8192); fa(&S->d_ben, B * 2048); fa(&S->d_bemb, B * 2048); fa(&S->d_bcat, B * 4 * 4096); fa(&S->d_bkraw, B * 128);
      CUDA_CHECK(cudaMalloc(&S->d_bcat_h, B * 4 * 4096 * 2)); S->vram_bytes += B * 4 * 4096 * 2; }
    S->use_draft_vocab = use_draft_vocab ? 1 : 0; S->mtp_len = 0;
    printf("[MTP] 読み込み完了: 重み %.1f MiB、KV 計 %.1f MiB、VRAM 計 %.1f MiB、ドラフト語彙 %d (既定 %s)、QSA 履歴 %s\n", total / 1048576.0, 2 * kv / 1048576.0,
           S->vram_bytes / 1048576.0, S->n_draft, S->use_draft_vocab ? "24K" : "full", S->qdec ? "あり" : "なし(密のみ)"); fflush(stdout);
    impl_->mtp = m.release(); impl_->mtp_free = &mtp_free_state; (void)hc;
    return true;
}

void Pipe2Engine::mtp_unload() { if (impl_ && impl_->mtp) { cudaDeviceSynchronize(); impl_->mtp_free(impl_->mtp); impl_->mtp = nullptr; impl_->mtp_free = nullptr; } }

// 1 位置のステップ。h_src: 0 = 本体の最終残差 (step の直後の d_res_hc)、1 = 本体のバッチ (verify・prefill) の行 h_row、2 = MTP 自身の前の出力、3 = 保存した h (d_prev_h)、4 = 0。
// kv_only = 1 なら KV と履歴だけ更新 (FFN・ヘッド・argmax を飛ばす)。戻り値: 0 = 成功、<0 = 失敗。out_tok (full の時) = ドラフトのトークン。
int Pipe2Engine::mtp_step(int32_t token, int pos, int h_src, int h_row, int kv_only, int32_t* out_tok) {
    MtpState* S = MTP(); if (!S) return -1;
    if (pos < 0 || pos >= S->max_ctx) return -2;
    if (!kv_only && !out_tok) return -3;
    if (token < 0 || token >= (int)hdr_.n_vocab) return -4;
    cudaStream_t st = impl_->stream; const int D = (int)hdr_.n_embd, hc = (int)hdr_.hc_mult; const float eps = hdr_.rms_eps;
    const auto t0 = std::chrono::steady_clock::now();
    const float* hs = h_src == 0 ? impl_->d_res_hc : h_src == 1 ? impl_->d_b_res_hc + (size_t)h_row * 8192 : h_src == 2 ? S->d_res : h_src == 3 ? S->d_prev_h : S->d_zero_h;
    // 位置が連続していなければ履歴が欠ける (巻き戻しは pos <= mtp_len の書き直しで行う)
    if ((S->mtp_len < 0 && pos != 0) || pos > S->mtp_len) { fprintf(stderr, "[MTP] 位置 %d は MTP の履歴 (%d) の先: 欠落\n", pos, S->mtp_len); return -5; }
    const int slot = S->ring_i++ & 15;
    { float* dst = S->h_emb_ring + (size_t)slot * 2048; const uint16_t* row = impl_->h_tok_embd + (size_t)token * D;
      for (int i = 0; i < D; ++i) dst[i] = bf16_to_f32(row[i]);
      S->h_pos_ring[slot] = pos;
      CUDA_CHECK(cudaMemcpyAsync(S->d_emb, dst, D * 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(S->d_pos, S->h_pos_ring + slot, 4, cudaMemcpyHostToDevice, st)); }
    // 入力: h_norm = RMS(h[8192], hnorm)、e_norm = RMS(emb, enorm)、各 HC ストリームに [e_norm, h_norm_s] → eh_proj → 残差 d_res [4][2048]
    launch_grouped_rms_norm_batched(hs, S->hnorm, S->d_hn, 1, 1, 8192, eps, st);
    launch_grouped_rms_norm_batched(S->d_emb, S->enorm, S->d_en, 1, 1, D, eps, st);
    for (int s = 0; s < hc; ++s) CUDA_CHECK(cudaMemcpyAsync(S->d_cat + (size_t)s * 4096, S->d_en, D * 4, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpy2DAsync(S->d_cat + D, 4096 * 4, S->d_hn, D * 4, D * 4, hc, cudaMemcpyDeviceToDevice, st));
    launch_fwht_128_h16(S->d_cat, S->d_cat_h, hc, 4096, st);
    launch_gemm_q4h64_tile16_h16(S->eh_proj, S->d_cat_h, S->d_res, hc, D, 4096, 1.0f, st);
    auto* I = impl_;
    static const bool m1_hc_fuse = !(std::getenv("PIPE2_HC_FUSE") && atoi(std::getenv("PIPE2_HC_FUSE")) == 0);
    const bool fused = m1_hc_fuse && hc_m1_fused_ok();
    auto hc_mix = [&](const void* down, const void* up, int n_lo) {
        if (fused) launch_hc_m1_fused(down, I->d_b_xn_h, I->d_lo_inj, n_lo, 8192, 0.25f, up, I->d_xn, I->d_cur, I->d_b_cur_h, D, st);
        else { launch_hc_down_silu_fwht_m1(down, I->d_b_xn_h, I->d_lo_inj, I->d_b_lo_h, n_lo, 8192, 0.25f, st);
               launch_hc_up_pre_mix_batched_h16(up, I->d_b_lo_h, I->d_xn, I->d_cur, I->d_b_cur_h, 1, D, st); } };
    // Attention 層 (QSA つき)
    launch_grouped_rms_norm_wht128_batched(S->d_res, S->hc_attn_norm, I->d_xn, I->d_b_xn_h, 1, hc, D, eps, st);
    hc_mix(S->hc_attn_down, S->hc_attn_up, 260);
    launch_gemm_q4h64_tile16_h16(S->attn_q, I->d_b_cur_h, I->d_q_full, 1, 8192, D, 1.0f, st);   // kv_only でも q・gate を作る (qk_norm_rope が q と k を一緒に処理)
    launch_gemm_q4h64_tile16_h16(S->attn_k, I->d_b_cur_h, I->d_k_cur, 1, 512, D, 1.0f, st);
    launch_gemm_q4h64_tile16_h16(S->attn_v, I->d_b_cur_h, I->d_v_cur, 1, 512, D, 1.0f, st);
    launch_qk_norm_rope(I->d_q_full, I->d_k_cur, I->d_attn_gate, S->q_norm, S->k_norm, 16, 2, 256, 64, S->d_pos, hdr_.rope_freq_base, eps, st);
    launch_kv_write_rotg4(I->d_k_cur, I->d_v_cur, S->k_cache, S->v_cache, S->d_pos, st);
    const bool sparse = S->qdec && !qsa_is_dense(pos) && !I->qsa_force_dense;
    if (kv_only) {
        if (S->qdec) qsa_dec_history_step(S->qdec, 0, I->d_cur, S->ix_k, S->ix_kn, S->d_pos, eps, st);
    } else {
        if (sparse) qsa_dec_attn_step(S->qdec, 0, I->d_cur, S->ix_q, S->ix_k, S->ix_qn, S->ix_kn, I->d_q_full, S->k_cache, S->v_cache, I->d_attn_mid, S->d_pos, eps, 1.0f / 16.0f, st);
        else {
            if (S->qdec) qsa_dec_history_step(S->qdec, 0, I->d_cur, S->ix_k, S->ix_kn, S->d_pos, eps, st);
            launch_gqa_decode_step(I->d_q_full, I->d_k_cur, I->d_v_cur, S->k_cache, S->v_cache, I->d_attn_mid, S->d_pos, S->max_ctx, 1.0f / 16.0f, st);
        }
        launch_mul_sigmoid_fwht_128_h16(I->d_attn_mid, I->d_attn_gate, I->d_b_attn_mid_h, 4096, st);
        launch_gemm_q4h64_tile16_h16(S->attn_o, I->d_b_attn_mid_h, I->d_block_out, 1, D, 4096, 1.0f, st);
        launch_hc_post_combine_rms_norm_wht128_f32(S->d_res, I->d_block_out, nullptr, nullptr, I->d_lo_inj, S->hc_ffn_norm, I->d_xn, I->d_b_xn_h, 1, hc, D, 260, eps, st);
        hc_mix(S->hc_ffn_down, S->hc_ffn_up, 260);
        // MoE + 共有 expert (直列。補助ストリームは使わない)
        launch_gemm_q4h64_tile16_h16(S->sh_gate, I->d_b_cur_h, I->d_sh_gate, 1, 512, D, 1.0f, st);
        launch_gemm_q4h64_tile16_h16(S->sh_up, I->d_b_cur_h, I->d_sh_up, 1, 512, D, 1.0f, st);
        launch_silu_mul_fwht_128_h16(I->d_sh_gate, I->d_sh_up, I->d_b_sh_inter_h, 512, st);
        launch_gemm_q4h64_tile16_h16(S->sh_down, I->d_b_sh_inter_h, I->d_sh_out, 1, D, 512, 1.0f, st);
        launch_gemv_f32(S->shexp_gate, I->d_cur, I->d_sh_scalar, 1, D, st);
        launch_gemv_f32(S->router, I->d_cur, I->d_router_log, 256, D, st);
        launch_router_topk8(I->d_router_log, I->d_top_ids, I->d_top_w, 256, st);
        launch_moe_mixed_batched(S->gate_exps, S->up_exps, S->down_exps, I->d_b_cur_h, I->d_top_ids, I->d_top_w, I->d_moe_inter, I->d_b_moe_inter_h, I->d_block_out, nullptr,
                                 S->gu_q2h, S->dn_q2h, 1, D, 512, st, I->moe_part.part, S->dn_q4h);
        launch_shexp_gate_add(I->d_block_out, I->d_sh_out, I->d_sh_scalar, D, st);
        launch_hc_post_combine(S->d_res, I->d_block_out, I->d_lo_inj + 256, hc, D, st);
        // ヘッド: nextn の HC ヘッド混合 → 出力 (24K 語彙 or full 語彙)
        launch_grouped_rms_norm_wht128_batched(S->d_res, S->head_norm, I->d_xn, I->d_b_xn_h, 1, hc, D, eps, st);
        hc_mix(S->head_down, S->head_up, 256);
        if (S->use_draft_vocab) {
            launch_gemm_q4h64_tile16_h16(S->draft_w, I->d_b_cur_h, S->d_logits, 1, S->n_draft, D, 1.0f, st);
            launch_argmax_batched_mapped(S->d_logits, S->d_draft_ids, S->d_argmax, 1, S->n_draft, st);
        } else {
            launch_gemm_q4h64_tile16_h16(I->output_w, I->d_b_cur_h, S->d_logits, 1, (int)hdr_.n_vocab, D, 1.0f, st);
            launch_argmax(S->d_logits, S->d_argmax, (int)hdr_.n_vocab, st);
        }
        CUDA_CHECK(cudaMemcpyAsync(S->h_argmax, S->d_argmax, 4, cudaMemcpyDeviceToHost, st));
    }
    if (!kv_only || (slot & 7) == 7) CUDA_CHECK(cudaStreamSynchronize(st));   // 埋め込みの輪 (16 個) を上書きする前に必ず同期する
    S->mtp_len = pos + 1;   // 書き直しなら短くなりうる (巻き戻し)。書き直した位置の先は無効
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (kv_only) { S->ms_kv += ms; ++S->n_kv; } else { S->ms_full += ms; ++S->n_full; *out_tok = S->h_argmax[0]; }
    return 0;
}

// 連鎖のドラフト: 1 本目は (token, h_src/h_row)、2 本目以降は前のドラフトと MTP 自身の出力。out_toks[0..k-1]。戻り値: 作れた本数 (<0 = 失敗)
int Pipe2Engine::mtp_draft(int32_t token, int pos, int h_src, int h_row, int k, int32_t* out_toks) {
    MtpState* S = MTP(); if (!S || k < 1 || k > 8 || !out_toks) return -1;
    const auto t0 = std::chrono::steady_clock::now(); int32_t tok = token;
    for (int i = 0; i < k; ++i) {
        const int rc = mtp_step(tok, pos + i, i == 0 ? h_src : 2, i == 0 ? h_row : 0, 0, &out_toks[i]);
        if (rc < 0) return rc;
        tok = out_toks[i];
    }
    S->ms_draft_calls += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++S->n_draft_calls; S->n_drafted += k;
    return k;
}

// 確定した行の KV 更新 + 次のドラフト (verify の後の 1 回の呼び出し)。toks[i] (i=1..n-1) は確定した入力、h は verify の行 i-1。
// pos0 = 窓の先頭位置 (L)、n = 確定した行数、bonus = 新しいボーナス (argmax の行 n-1)。KV は位置 pos0+1..pos0+n-1 を書き直し、
// pos0+n で full ステップ (h は verify の行 n-1) → k 本のドラフト。巻き戻しはここで起きる (mtp_len が pos0+1 に戻って順に伸びる)。
int Pipe2Engine::mtp_commit_and_draft(const int32_t* toks, int pos0, int n, int32_t bonus, int k, int32_t* out_toks) {
    MtpState* S = MTP(); if (!S || n < 1 || n > 8) return -1;
    S->mtp_len = std::min(S->mtp_len, pos0 + 1);   // 位置 pos0 までは前回の full ステップが真の h で書いている (それより先は投機の書き込みなので捨てる)
    for (int i = 1; i < n; ++i) { const int rc = mtp_step(toks[i], pos0 + i, 1, i - 1, 1, nullptr); if (rc < 0) return rc; }
    return mtp_draft(bonus, pos0 + n, 1, n - 1, k, out_toks);
}

// prefill のチャンクごとの追いつき (prefill の中から呼ぶ): 位置 p0+r の KV を (トークン r、h_{p0+r-1}) で書く。h_{-1} は 0。チャンクの最後の行の h を保存する。
// emb_host = このチャンクの本体のトークン埋め込み (F32 [M][2048]、pinned)。出力層・ドラフトの計算はしない。
// バッチ版 (既定、最大 256 行ずつ): 本体と同じバッチ用カーネルで 入力段 → HC → K/V 射影 → RoPE + KV 書き込み → QSA 履歴。旧方式 (1 行ずつ) は prefill_batch = 0。
void Pipe2Engine::mtp_prefill_chunk(const int32_t* toks, int M, int p0, const float* emb_host) {
    MtpState* S = MTP(); if (!S || !impl_->mtp_prefill_on) return;
    const auto t0 = std::chrono::steady_clock::now();
    cudaStream_t st = impl_->stream; const int D = (int)hdr_.n_embd, hc = (int)hdr_.hc_mult; const float eps = hdr_.rms_eps;
    if (p0 == 0) S->mtp_len = 0;
    if (S->mtp_len != p0 || p0 + M > S->max_ctx) { S->mtp_len = -1; return; }   // 欠落: 追いつけない (以後の full ステップは拒否される)
    if (S->prefill_batch <= 0) {                                               // 旧方式
        for (int r = 0; r < M; ++r) {
            const int q = p0 + r; const int src = (q == 0) ? 4 : (r == 0 ? 3 : 1);
            if (mtp_step(toks[r], q, src, r - 1, 1, nullptr) < 0) { S->mtp_len = -1; return; }
        }
    } else {
        auto* I = impl_;
        for (int off = 0; off < M; off += S->prefill_batch) {
            const int m = std::min(S->prefill_batch, M - off), q = p0 + off;
            // h_{q-1}: 先頭は保存した h (位置 0 は 0)、残りは本体の結果の 1 行前
            const float* h0 = (q == 0) ? S->d_zero_h : (off == 0 ? S->d_prev_h : I->d_b_res_hc + (size_t)(off - 1) * 8192);
            cudaMemcpyAsync(S->d_bsh, h0, 8192 * 4, cudaMemcpyDeviceToDevice, st);
            if (m > 1) cudaMemcpyAsync(S->d_bsh + 8192, I->d_b_res_hc + (size_t)off * 8192, (size_t)(m - 1) * 8192 * 4, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(S->d_bemb, emb_host + (size_t)off * D, (size_t)m * D * 4, cudaMemcpyHostToDevice, st);
            launch_grouped_rms_norm_batched(S->d_bsh, S->hnorm, S->d_bhn, m, 1, 8192, eps, st);
            launch_grouped_rms_norm_batched(S->d_bemb, S->enorm, S->d_ben, m, 1, D, eps, st);
            launch_mtp_cat(S->d_ben, S->d_bhn, S->d_bcat, m, st);
            launch_fwht_128_h16(S->d_bcat, S->d_bcat_h, m * hc, 4096, st);
            launch_gemm_q4h64_tile16_tc(I->cublas_h, S->eh_proj, I->d_w_fp16_scratch, S->d_bcat_h, S->d_bres, m * hc, D, 4096, 1.0f, st);
            launch_grouped_rms_norm_wht128_batched(S->d_bres, S->hc_attn_norm, I->d_b_xn, I->d_b_xn_h, m, hc, D, eps, st);
            launch_gemm_q4h64_tc(I->cublas_h, S->hc_attn_down, I->d_w_fp16_scratch, I->d_b_xn_h, I->d_b_lo_inj, m, 260, 8192, 0.25f, st);
            launch_hc_lo_silu_fwht_batched(I->d_b_lo_inj, I->d_b_lo_h, m, 260, st);
            launch_hc_up_pre_mix_batched_h16(S->hc_attn_up, I->d_b_lo_h, I->d_b_xn, I->d_b_cur, I->d_b_cur_h, m, D, st);
            launch_gemm_q4h64_tile16_tc(I->cublas_h, S->attn_k, I->d_w_fp16_scratch, I->d_b_cur_h, I->d_b_k_cur, m, 512, D, 1.0f, st);
            launch_gemm_q4h64_tile16_tc(I->cublas_h, S->attn_v, I->d_w_fp16_scratch, I->d_b_cur_h, I->d_b_v_cur, m, 512, D, 1.0f, st);
            launch_mtp_rope_kv_write(I->d_b_q_full, I->d_b_k_cur, I->d_b_v_cur, I->d_b_attn_gate, S->q_norm, S->k_norm, S->k_cache, S->v_cache, m, q, hdr_.rope_freq_base, eps, st);
            if (S->qdec) { launch_gemm_bf16_batched((const __nv_bfloat16*)S->ix_k, I->d_b_cur, S->d_bkraw, m, 128, D, st);
                           qsa_dec_history_prefill(S->qdec, 0, S->d_bkraw, S->ix_kn, m, q, eps, st); }
            S->mtp_len = q + m;
        }
    }
    cudaMemcpyAsync(S->d_prev_h, impl_->d_b_res_hc + (size_t)(M - 1) * 8192, 8192 * 4, cudaMemcpyDeviceToDevice, st);
    cudaStreamSynchronize(st);   // 埋め込みの host バッファは次のチャンクの準備が上書きする
    if (cudaGetLastError() != cudaSuccess || (S->qdec && qsa_dec_take_error(S->qdec))) { fprintf(stderr, "[MTP] prefill の追いつきに失敗\n"); S->mtp_len = -1; }
    S->ms_prefill_hook += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); S->n_prefill_rows += M;
}

// KV の生バイトを読む (新旧の追いつきの照合用)。which 0 = K、1 = V。1 位置 = 8 ブロック (BlockQ4H64)。戻り値 = 書いたバイト数
int Pipe2Engine::mtp_read_kv(int which, int p0, int n, void* out, int cap) {
    MtpState* S = MTP(); if (!S || which < 0 || which > 1 || p0 < 0 || n < 1 || p0 + n > S->max_ctx) return -1;
    const size_t per = 8 * sizeof(BlockQ4H64), bytes = per * n; if ((size_t)cap < bytes || !out) return (int)bytes;
    cudaStreamSynchronize(impl_->stream);
    return cudaMemcpy(out, (const char*)(which ? S->v_cache : S->k_cache) + (size_t)p0 * per, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? (int)bytes : -1;
}

int Pipe2Engine::mtp_save_h(int h_src, int h_row) {   // 本体の h を d_prev_h へ保存 (prefill の途中から再開する時など)
    MtpState* S = MTP(); if (!S) return -1;
    const float* hs = h_src == 0 ? impl_->d_res_hc : h_src == 1 ? impl_->d_b_res_hc + (size_t)h_row * 8192 : S->d_res;
    return cudaMemcpyAsync(S->d_prev_h, hs, 8192 * 4, cudaMemcpyDeviceToDevice, impl_->stream) == cudaSuccess ? 0 : -1;
}

int Pipe2Engine::mtp_config(int what, int value) {
    MtpState* S = MTP(); if (!S) return -1;
    if (what == 0) { S->use_draft_vocab = value ? 1 : 0; return 0; }          // 0 = full 語彙、1 = 24K 語彙
    if (what == 1) { impl_->mtp_prefill_on = value != 0; return 0; }          // prefill の追いつきの切り替え
    if (what == 2) { S->mtp_len = value; return 0; }                          // 履歴の長さを手で設定 (巻き戻しの試験用。-1 = 欠落)
    if (what == 4) { S->prefill_batch = std::max(0, std::min((int)kMtpMaxBatch, value)); return 0; }   // prefill のバッチ (0 = 旧方式)
    if (what == 3) { S->ms_prefill_hook = 0; S->n_prefill_rows = 0; S->ms_full = S->ms_kv = S->ms_draft_calls = 0; S->n_full = S->n_kv = S->n_draft_calls = S->n_drafted = 0; return 0; }
    return -2;
}

// 情報: 0 = 有効か、1 = [n_full, n_kv, ms_full, ms_kv, n_draft_calls, ms_draft_calls, n_drafted]、2 = [MTP の VRAM バイト、重みバイト]、3 = [mtp_len, 語彙の方式, n_draft]
int Pipe2Engine::mtp_info(int what, double* out) {
    MtpState* S = MTP(); if (what == 0) return S ? 1 : 0; if (!S || !out) return -1;
    if (what == 1) { out[0] = S->n_full; out[1] = S->n_kv; out[2] = S->ms_full; out[3] = S->ms_kv; out[4] = S->n_draft_calls; out[5] = S->ms_draft_calls; out[6] = S->n_drafted; return 7; }
    if (what == 2) { out[0] = (double)S->vram_bytes; out[1] = (double)S->w_bytes; return 2; }
    if (what == 3) { out[0] = S->mtp_len; out[1] = S->use_draft_vocab; out[2] = S->n_draft; return 3; }
    if (what == 4) { out[0] = S->ms_prefill_hook; out[1] = (double)S->n_prefill_rows; out[2] = S->prefill_batch; return 3; }
    return -2;
}
#undef MTP
