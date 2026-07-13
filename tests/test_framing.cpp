#include <gtest/gtest.h>

#include "fbank/framing.h"

TEST(Framing, NumFrames) {
    // 100 samples, frame_len=30, frame_shift=10
    EXPECT_EQ(fbank::num_frames(100, 30, 10, true), 8);
    EXPECT_EQ(fbank::num_frames(100, 30, 10, false), 8);
}

TEST(Framing, ShortSignal) {
    // Signal shorter than one frame
    EXPECT_EQ(fbank::num_frames(5, 30, 10, true), 1);
    EXPECT_EQ(fbank::num_frames(5, 30, 10, false), 0);
}

TEST(Framing, FrameSignal) {
    std::vector<float> signal = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto frames = fbank::frame_signal(signal.data(), 10, 1000, 3, 2, true);
    // frame_len = 3ms * 1000Hz = 3 samples at 1000Hz
    // frame_shift = 2ms * 1000Hz = 2 samples
    // num_frames = (10-3)/2 + 1 = 4
    EXPECT_EQ(frames.size(), 4u * 3);
}
