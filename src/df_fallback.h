#pragma once
namespace pipe2 {
// Per-generation fallback state. Zero threshold disables fallback.
// A zero pause retains the original permanent fallback.
class DraftFallback {
    int threshold_, pause_, misses_ = 0;
    bool adaptive_;
    int accepted_[8]{}, drafted_[8]{}, cursor_ = 0;
    int hits_ = 0, proposals_ = 0;
    void observe(int accepted, int drafted) {
        // Freeze the limit before counting the first miss of each streak.
        if (!misses_ && !accepted) {
            const int k = proposals_ ? 16 * hits_ / proposals_ : 4;
            threshold_ = k < 4 ? 4 : (k > 8 ? 8 : k);
        }
        hits_ += accepted - accepted_[cursor_];
        proposals_ += drafted - drafted_[cursor_];
        accepted_[cursor_] = accepted;
        drafted_[cursor_] = drafted;
        cursor_ = (cursor_ + 1) % 8;
    }
public:
    DraftFallback(int threshold, int pause, bool adaptive = false)
        : threshold_(threshold), pause_(pause), adaptive_(adaptive && threshold != 0) {}
    int limit() const { return threshold_; }
    int span(int accepted, int left, int drafted = 0) {
        if (adaptive_ && left > 0) observe(accepted, drafted);
        if (!threshold_ || accepted || left <= 0) { misses_ = 0; return 0; }
        if (++misses_ < threshold_) return 0;
        misses_ = 0;
        return pause_ > 0 && pause_ < left ? pause_ : left;
    }
};
}
