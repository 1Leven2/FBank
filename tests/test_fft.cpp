// =============================================================================
// FFT 单元测试 — next_pow2 + 功率谱计算
// =============================================================================
// 验证:
//   1. next_pow2 返回≥输入的最小2的幂
//   2. 功率谱维度 = n_fft/2 + 1
//   3. 单位冲激的FFT功率谱在所有频点均为1

#include <gtest/gtest.h>

#include "fbank/fft.h"

TEST(FFT, NextPow2) {
    EXPECT_EQ(fbank::next_pow2(1), 1);
    EXPECT_EQ(fbank::next_pow2(400), 512);   // 2^9=512 ≥ 400
    EXPECT_EQ(fbank::next_pow2(512), 512);   // 已是2的幂
    EXPECT_EQ(fbank::next_pow2(513), 1024);  // 2^10=1024
}

TEST(FFT, PowerSpectrumDimensions) {
    // 1帧, 400采样, 512点FFT → 输出应该为 512/2+1 = 257 个频点
    std::vector<float> frame(400, 0.0F);
    frame[0] = 1.0F;   // DC冲激
    auto spec = fbank::compute_power_spectrum(frame.data(), 1, 400, 512);
    EXPECT_EQ(static_cast<int>(spec.size()), 257);
}

TEST(FFT, ImpulseSpectrum) {
    // 在时域中只有DC分量非零 → FFT所有频点均为1
    // 对kiss_fftr: x=[1,0,0,...] → X[k]=(1,1,...,1), |X|^2=1
    std::vector<float> frame(512, 0.0F);
    frame[0] = 1.0F;
    auto spec = fbank::compute_power_spectrum(frame.data(), 1, 512, 512);
    for (auto v : spec) {
        EXPECT_NEAR(v, 1.0F, 1e-3F);
    }
}
