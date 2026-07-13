#include <gtest/gtest.h>

#include "fbank/mel_filter.h"

TEST(MelFilter, Dimensions) {
    auto mat = fbank::mel_filterbank(80, 257, 16000, 20.0F, 0.0F);
    EXPECT_EQ(mat.size(), 80u * 257);
}

TEST(MelFilter, RowsSumPositive) {
    auto mat = fbank::mel_filterbank(80, 257, 16000, 20.0F, 0.0F);
    // Each Mel bin should have some non-zero weights
    for (int m = 0; m < 80; ++m) {
        float sum = 0.0F;
        for (int k = 0; k < 257; ++k) {
            sum += mat[m * 257 + k];
        }
        EXPECT_GT(sum, 0.0F);
    }
}

TEST(MelFilter, ApplyDimensions) {
    auto mat = fbank::mel_filterbank(80, 257, 16000, 20.0F, 0.0F);
    std::vector<float> power_spec(10 * 257, 1.0F);  // 10 frames
    auto feat = fbank::apply_mel_filterbank(power_spec.data(), 10, 257, mat.data(), 80);
    EXPECT_EQ(feat.size(), 10u * 80);
}
