#pragma once

namespace pipe2 {
// One instance per generation. Counts exclude the anchor token.
class DraftWindow {
    int threshold_;
    int streak_ = 0;
    int remaining_ = 0;
public:
    explicit DraftWindow(bool fast=false) : threshold_(fast ? 4 : 8) {}
    int width(int requested) const {
        return remaining_ && requested > 3 ? 3 : requested;
    }
    void observe(int verified, int accepted) {
        if (remaining_) {
            if (accepted >= 3) remaining_ = 0;
            else --remaining_;
            return;
        }
        if (verified > 3 || accepted >= 3) {
            streak_ = 0;
        } else if (++streak_ == threshold_) {
            remaining_ = 8;
            streak_ = 0;
        }
    }
};
}
