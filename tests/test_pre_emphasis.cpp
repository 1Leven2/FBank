// =============================================================================
// Pre-Emphasis 单元测试
// =============================================================================
// 验证公式: y[n] = x[n] - alpha*x[n-1], x[0] *= (1-alpha)

#include <gtest/gtest.h>

#include "fbank/pre_emphasis.h"

// 空信号: 不应崩溃, 返回仍为空
TEST(PreEmphasis, EmptySignal) {
    std::vector<float> signal;
    fbank::pre_emphasis(signal, 0.97F);
    EXPECT_TRUE(signal.empty());
}

// 单采样: x[0] *= (1 - 0.97) = 0.03
TEST(PreEmphasis, SingleSample) {
    std::vector<float> signal = {1.0F};
    fbank::pre_emphasis(signal, 0.97F);
    EXPECT_NEAR(signal[0], 0.03F, 1e-6F);
}

// 两个相同采样, alpha=1: [1, 1-1*1]=[0, 0], x[0]*=0 → 0
TEST(PreEmphasis, TwoSamples) {
    std::vector<float> signal = {1.0F, 1.0F};
    fbank::pre_emphasis(signal, 1.0F);
    EXPECT_NEAR(signal[0], 0.0F, 1e-6F);
    EXPECT_NEAR(signal[1], 0.0F, 1e-6F);
}
