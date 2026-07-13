#include <gtest/gtest.h>

#include "fbank/fft.h"

TEST(FFT, NextPow2) {
    EXPECT_EQ(fbank::next_pow2(1), 1);
    EXPECT_EQ(fbank::next_pow2(400), 512);
    EXPECT_EQ(fbank::next_pow2(512), 512);
    EXPECT_EQ(fbank::next_pow2(513), 1024);
}

TEST(FFT, PowerSpectrumDimensions) {
    // Single frame with 400 samples, n_fft=512
    std::vector<float> frame(400, 0.0F);
    frame[0] = 1.0F;  // DC impulse
    auto spec = fbank::compute_power_spectrum(frame.data(), 1, 400, 512);
    EXPECT_EQ(static_cast<int>(spec.size()), 257);  // n_fft/2 + 1
}

TEST(FFT, ImpulseSpectrum) {
    // Single sample = 1, rest zeros -> flat spectrum (impulse)
    std::vector<float> frame(512, 0.0F);
    frame[0] = 1.0F;
    auto spec = fbank::compute_power_spectrum(frame.data(), 1, 512, 512);
    // |1|^2 = 1 for all bins
    for (auto v : spec) {
        EXPECT_NEAR(v, 1.0F, 1e-3F);
    }
}
