#include <gtest/gtest.h>

#include "fbank/pre_emphasis.h"

TEST(PreEmphasis, EmptySignal) {
    std::vector<float> signal;
    fbank::pre_emphasis(signal, 0.97F);
    EXPECT_TRUE(signal.empty());
}

TEST(PreEmphasis, SingleSample) {
    std::vector<float> signal = {1.0F};
    fbank::pre_emphasis(signal, 0.97F);
    EXPECT_NEAR(signal[0], 0.03F, 1e-6F);
}

TEST(PreEmphasis, TwoSamples) {
    std::vector<float> signal = {1.0F, 1.0F};
    fbank::pre_emphasis(signal, 1.0F);
    EXPECT_NEAR(signal[0], 0.0F, 1e-6F);
    EXPECT_NEAR(signal[1], 0.0F, 1e-6F);
}
