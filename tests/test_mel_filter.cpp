// =============================================================================
// Mel滤波器组 单元测试 — 矩阵维度 + 非零验证
// =============================================================================
// 验证:
//   1. 滤波器组矩阵维度正确 (num_mel_bins × num_fft_bins)
//   2. 每个Mel频带的权重和>0 (有实际滤波效果)
//   3. 应用滤波器后输出维度正确

#include <gtest/gtest.h>

#include "fbank/mel_filter.h"

TEST(MelFilter, Dimensions) {
    // 80个Mel频带, 257个FFT频点 → 矩阵应为 80×257
    auto mat = fbank::mel_filterbank(80, 257, 16000, 20.0F, 0.0F);
    EXPECT_EQ(mat.size(), 80u * 257);
}

TEST(MelFilter, RowsSumPositive) {
    // 每个Mel频带的三角滤波器应对某些频点有非零权重
    // 如果某行全零则说明参数配置有问题
    auto mat = fbank::mel_filterbank(80, 257, 16000, 20.0F, 0.0F);
    for (int m = 0; m < 80; ++m) {
        float sum = 0.0F;
        for (int k = 0; k < 257; ++k) {
            sum += mat[m * 257 + k];
        }
        EXPECT_GT(sum, 0.0F);
    }
}

TEST(MelFilter, ApplyDimensions) {
    // 10帧 × 257频点 → 应用80个Mel滤波器 → 输出 10×80
    auto mat = fbank::mel_filterbank(80, 257, 16000, 20.0F, 0.0F);
    std::vector<float> power_spec(10 * 257, 1.0F);
    auto feat = fbank::apply_mel_filterbank(power_spec.data(), 10, 257, mat.data(), 80);
    EXPECT_EQ(feat.size(), 10u * 80);
}
