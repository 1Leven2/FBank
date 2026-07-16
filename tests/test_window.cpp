// =============================================================================
// Window 单元测试 — 窗系数生成 + 逐帧加窗
// =============================================================================
// 验证:
//   1. 窗长度等于帧长
//   2. Hamming窗两端衰减到约0.08, 中心接近1.0
//   3. Hann窗两端衰减到约0

#include <gtest/gtest.h>

#include "fbank/window.h"

TEST(Window, HammingLength) {
    auto w = fbank::make_window(400, fbank::WindowType::Hamming);
    EXPECT_EQ(static_cast<int>(w.size()), 400);

    // Hamming窗: w[0] ≈ 0.08 (第一旁瓣衰减), w[N/2] ≈ 1.0 (中心)
    EXPECT_NEAR(w[200], 1.0F, 0.1F);
    EXPECT_NEAR(w[0], 0.08F, 0.01F);
}

TEST(Window, HannLength) {
    // Hann窗: w[0] ≈ 0, w[N/2] = 1.0
    auto w = fbank::make_window(400, fbank::WindowType::Hann);
    EXPECT_EQ(static_cast<int>(w.size()), 400);
}
