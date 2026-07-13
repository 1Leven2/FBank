#include <gtest/gtest.h>

#include "fbank/window.h"

TEST(Window, HammingLength) {
    auto w = fbank::make_window(400, fbank::WindowType::Hamming);
    EXPECT_EQ(static_cast<int>(w.size()), 400);
    // Center should be close to 1
    EXPECT_NEAR(w[200], 1.0F, 0.1F);
    // Edges should be small
    EXPECT_NEAR(w[0], 0.08F, 0.01F);
}

TEST(Window, HannLength) {
    auto w = fbank::make_window(400, fbank::WindowType::Hann);
    EXPECT_EQ(static_cast<int>(w.size()), 400);
}
