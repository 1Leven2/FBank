#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "fbank/fbank.h"

TEST(EndToEnd, SineWave) {
    // Generate a 440Hz sine wave, 1 second @ 16kHz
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

    // Should produce non-empty output
    EXPECT_FALSE(features.empty());

    // Check dimensions
    int32_t n_frames = fbank::fbank_num_frames(n, opts);
    EXPECT_EQ(static_cast<size_t>(n_frames * 80), features.size());
}

TEST(EndToEnd, EmptyInput) {
    auto features = fbank::compute_fbank(nullptr, 0);
    EXPECT_TRUE(features.empty());
}
