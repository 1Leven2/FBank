// =============================================================================
// Framing 单元测试 — 帧数计算 + 信号切分
// =============================================================================
// 验证帧数公式: N = ceil((L - W) / stride) + 1 (pad模式)
//                             或 floor((L - W) / stride) + 1 (drop模式)

#include <gtest/gtest.h>

#include "fbank/framing.h"

TEST(Framing, NumFrames) {
    // 100个采样, 帧长30, 帧移10 → (100-30)/10 + 1 = 8帧
    EXPECT_EQ(fbank::num_frames(100, 30, 10, true), 8);
    EXPECT_EQ(fbank::num_frames(100, 30, 10, false), 8);
}

TEST(Framing, ShortSignal) {
    // 信号比单帧还短: pad模式仍产生1帧(补零), drop模式无帧
    EXPECT_EQ(fbank::num_frames(5, 30, 10, true), 1);
    EXPECT_EQ(fbank::num_frames(5, 30, 10, false), 0);
}

TEST(Framing, FrameSignal) {
    // 10个采样, 1000Hz采样率, 3ms帧长=3采样, 2ms帧移=2采样
    // 帧数 = (10-3)/2 + 1 = 4帧, 总大小 = 4×3 = 12
    std::vector<float> signal = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto frames = fbank::frame_signal(signal.data(), 10, 1000, 3, 2, true);
    EXPECT_EQ(frames.size(), 4u * 3);
}
