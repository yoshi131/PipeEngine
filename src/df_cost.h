#pragma once
#include <cmath>
namespace pipe2 {
// Opt-in, RTX 5060 Ti Q4 with VERIFY_OPT=3 and VERIFY_DN=2.
// vdown1 pooled M2..8 measurements, plus draft, rollback and host overhead.
// Relax later confidence products only for choosing width. Target still verifies every token.
inline int draft_choice_wide(const float* conf, int count) {
    constexpr double ms[] = {0,0,7.841,8.749,9.628,10.434,12.055,13.259,13.434};
    double prefix = 1.0, expected = 1.0, best = -1.0;
    int width = 1;
    for (int k=1; k<=count && k<=7; ++k) {
        double p = conf[k];
        if (!(p > 0.0)) break;
        if (p > 1.0) p = 1.0;
        prefix *= k == 1 ? p : std::pow(p, 0.6);
        expected += prefix;
        const double rate = expected / (ms[k+1]+2.9);
        if (rate > best) { best = rate; width = k; }
    }
    return width;
}
// dfmask1_20261220_192825: 2677 cycles. 2.849 ms includes draft, restore and host.
// Only valid for the Q4 baseline, max draft 7. Not a throughput prediction.
inline int draft_choice(const float* confidence, int count, double cal, double c0, double c1, bool measured) {
    constexpr double verify[] = {0, 0, 8.29, 9.42, 10.31, 11.34, 13.07, 14.18, 14.47};
    double best = -1.0, cum = 1.0, expv = 1.0;
    int best_k = 1;
    for (int k = 1; k <= count; ++k) {
        double p = static_cast<double>(confidence[k]) * cal;
        if (p > 1.0) p = 1.0;
        cum *= p;
        expv += cum;
        const double cost = measured && count <= 7 ? verify[k+1] + 2.849 : c0 + c1*(k+1);
        const double rate = expv / cost;
        if (rate > best) { best = rate; best_k = k; }
    }
    return best_k;
}
// Only modify the number of rows submitted to the full verifier.
// conf[0] is the anchor, conf[count] the final available prediction.
inline int adjust_width(const float* conf, int count, int width, int remaining, int mode) {
    if (!mode || count < 2 || count > 7 || width < 1 || width > count || remaining < 2)
        return width;
    if (mode & 1) {
        for (int j=2; j<=width; ++j)
            if (conf[j-1] >= 0.70f && conf[j] < 0.40f) return j-1;
    }
    if ((mode & 2) && width < count && width+1 < remaining && conf[width+1] >= 0.70f)
        return width+1;
    return width;
}
}
