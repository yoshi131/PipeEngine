#include "pipe2_engine.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: pipe2_bench <model.pipe2> [ple4_path] [n_steps] [dflash2.pipe2df] [draft_len]\n");
        return 1;
    }
    std::string model_path = argv[1];
    std::string ple_path   = (argc >= 3 && argv[2][0] != '-') ? argv[2] : "";
    int n_steps            = (argc >= 4) ? std::atoi(argv[3]) : 128;
    std::string df2_path   = (argc >= 5 && argv[4][0] != '-') ? argv[4] : "";
    int draft_len          = (argc >= 6) ? std::atoi(argv[5]) : 4;

    pipe2::Pipe2Engine eng;
    if (!eng.load(model_path, ple_path, 4096)) {
        fprintf(stderr, "Failed to load model!\n");
        return 1;
    }

    // Baseline No-Draft
    int32_t prompt[4] = {151644, 872, 198, 9707}; // <|im_start|>user\nHello
    // Warmup
    int32_t tok = 9707;
    for (int i = 0; i < 4; ++i) tok = eng.step(tok, i);
    eng.reset_state();

    std::vector<int32_t> base_out;
    base_out.reserve(n_steps);
    int32_t first = eng.prefill(prompt, 4, 0);
    auto t0 = std::chrono::high_resolution_clock::now();
    int32_t cur = first;
    for (int i = 0; i < n_steps; ++i) {
        base_out.push_back(cur);
        if (i + 1 < n_steps) cur = eng.step(cur, 4 + i);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double tps = (double)n_steps / sec;

    std::vector<float> l16(16);
    eng.copy_logits(l16.data(), 16);
    int n_bad = 0;
    for (float v : l16) if (!std::isfinite(v)) n_bad++;

    printf("[BENCH-BASE] layers=%u steps=%d elapsed=%.3fs -> %.2f tok/s (%.2f ms/tok) bad_logits=%d\n",
           eng.header().n_layer, n_steps, sec, tps, 1000.0 * sec / n_steps, n_bad);

    if (draft_len == -8) {
        if (!eng.init_parallel(8, 8192)) {
            fprintf(stderr, "Failed to init_parallel(8, 8192)!\n");
            return 1;
        }
        // Warmup 2 steps (CUDA Graph capture)
        int32_t wtok[8] = {9707, 9707, 9707, 9707, 9707, 9707, 9707, 9707};
        int32_t wpos[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t wout[8] = {};
        eng.step_parallel(wtok, wpos, wout);
        eng.reset_parallel();

        // 8 slots: slot 0 runs exact same prompt as BENCH-BASE to verify parity; slots 1..7 run distinct seeds
        int32_t cur8[8] = {151644, 151644, 151644, 151644, 151644, 151644, 151644, 151644};
        int32_t pos8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t nxt8[8] = {};
        int32_t p_seeds[8][4] = {
            {151644, 872, 198, 9707},
            {151644, 872, 198, 2679},
            {151644, 872, 198, 12802},
            {151644, 872, 198, 4438},
            {151644, 872, 198, 785},
            {151644, 872, 198, 3838},
            {151644, 872, 198, 11889},
            {151644, 872, 198, 641},
        };
        for (int p = 0; p < 4; ++p) {
            for (int s = 0; s < 8; ++s) { cur8[s] = p_seeds[s][p]; pos8[s] = p; }
            eng.step_parallel(cur8, pos8, nxt8);
        }
        for (int s = 0; s < 8; ++s) cur8[s] = nxt8[s];

        std::vector<int32_t> slot0_out;
        slot0_out.reserve(n_steps);
        auto tp0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < n_steps; ++i) {
            slot0_out.push_back(cur8[0]);
            if (i + 1 < n_steps) {
                for (int s = 0; s < 8; ++s) pos8[s] = 4 + i;
                eng.step_parallel(cur8, pos8, nxt8);
                for (int s = 0; s < 8; ++s) cur8[s] = nxt8[s];
            }
        }
        auto tp1 = std::chrono::high_resolution_clock::now();
        double psec = std::chrono::duration<double>(tp1 - tp0).count();
        int tot_toks = n_steps * 8;
        int n_match = 0;
        for (int i = 0; i < n_steps && i < (int)base_out.size(); ++i) {
            if (slot0_out[i] == base_out[i]) n_match++;
        }
        printf("[BENCH-PAR8] slots=8 steps=%d total_toks=%d elapsed=%.3fs -> TOTAL %.2f tok/s (%.2f tok/s/slot, %.2f ms/step) | slot0_match=%d/%d\n",
               n_steps, tot_toks, psec, tot_toks / psec, (tot_toks / psec) / 8.0, 1000.0 * psec / (n_steps - 1), n_match, n_steps);
        return 0;
    }

    if (!df2_path.empty()) {
        if (!eng.load_dflash2(df2_path)) {
            fprintf(stderr, "Failed to load DFlash2: %s\n", df2_path.c_str());
            return 1;
        }
        // Test draft_len (1回ウォームアップして CUDA Graph キャプチャ後を計測)
        int32_t eos[2] = {248044, 248046};
        for (int dl : {draft_len}) {
            eng.reset_state();
            int32_t w_first = eng.prefill(prompt, 4, 0);
            std::vector<int32_t> w_out(16, 0);
            eng.generate_dflash2(w_first, 4, dl + 2, eos, 2, w_out.data(), dl, nullptr, nullptr);

            eng.reset_state();
            int32_t df_first = eng.prefill(prompt, 4, 0);
            std::vector<int32_t> df_out(n_steps, 0);
            int drafted = 0, accepted = 0;
            auto td0 = std::chrono::high_resolution_clock::now();
            int n_gen = eng.generate_dflash2(df_first, 4, n_steps, eos, 2, df_out.data(), dl, &drafted, &accepted);
            auto td1 = std::chrono::high_resolution_clock::now();
            double dsec = std::chrono::duration<double>(td1 - td0).count();
            int n_match = 0;
            int first_diff = -1;
            for (int i = 0; i < n_gen && i < (int)base_out.size(); ++i) {
                if (df_out[i] == base_out[i]) n_match++;
                else if (first_diff < 0) first_diff = i;
            }
            double acc_rate = drafted > 0 ? 100.0 * accepted / drafted : 0.0;
            printf("[BENCH-DF2 dl=%d] gen=%d/%d elapsed=%.3fs -> %.2f tok/s | drafted=%d accepted=%d (%.1f%%) | exact_match=%d/%d (first_diff=%d)\n",
                   dl, n_gen, n_steps, dsec, n_gen / dsec, drafted, accepted, acc_rate, n_match, n_gen, first_diff);
            if (first_diff >= 0) {
                printf("  diff at %d: base=%d vs df2=%d\n", first_diff, base_out[first_diff], df_out[first_diff]);
            }
        }
        eng.profile_step(9707, 64);
        eng.profile_verify(draft_len + 1, 64);
    }
    return 0;
}
