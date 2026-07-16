// =============================================================================
// 端到端测试 — 完整FBank流水线
// =============================================================================
// 验证:
//   1. 正弦波输入 → 流水线全部通过, 输出非空且维度正确
//   2. 空输入 → 安全返回空, 不崩溃

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "fbank/fbank.h"

TEST(EndToEnd, SineWave) {
    // 生成1秒440Hz纯音 @ 16kHz (A4音符)
    constexpr int sr = 16000;
    constexpr float duration = 1.0F;
    constexpr float freq = 440.0F;
    constexpr int n = static_cast<int>(sr * duration);

    std::vector<float> audio(n);
    for (int i = 0; i < n; ++i) {
        audio[i] = std::sin(2.0F * M_PI * freq * i / sr);
    }

    fbank::FbankOptions opts;
    opts.sample_rate = sr;

    auto features = fbank::compute_fbank(audio.data(), audio.size(), opts);

    // 不应返回空
    EXPECT_FALSE(features.empty());

    // 帧长25ms@16kHz=400采样, 帧移10ms=160采样
    // 帧数 = ceil((16000-400)/160) + 1 = 99帧 (pad模式)
    // 输出: 99帧 × 80 Mel频带
    int32_t n_frames = fbank::fbank_num_frames(n, opts);
    EXPECT_EQ(static_cast<size_t>(n_frames * 80), features.size());
}

TEST(EndToEnd, EmptyInput) {
    // 空指针和零长度应安全返回空向量, 不能崩溃
    auto features = fbank::compute_fbank(nullptr, 0);
    EXPECT_TRUE(features.empty());
}
