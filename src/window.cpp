#include "fbank/window.h"

#include <cmath>

namespace fbank {

std::vector<float> make_window(int32_t length, WindowType type) {
    std::vector<float> w(length);
    const int32_t n = length;

    const float two_pi_n1 = 2.0F * M_PI / static_cast<float>(n - 1);

    switch (type) {
        case WindowType::Hamming: {
            constexpr float a0 = 0.53836F;
            constexpr float a1 = 0.46164F;
            for (int32_t i = 0; i < n; ++i) {
                w[i] = a0 - a1 * std::cos(two_pi_n1 * i);
            }
            break;
        }
        case WindowType::Hann: {
            for (int32_t i = 0; i < n; ++i) {
                w[i] = 0.5F * (1.0F - std::cos(two_pi_n1 * i));
            }
            break;
        }
        case WindowType::Povey: {
            // Hann window raised to power 0.85 (per Kaldi convention)
            for (int32_t i = 0; i < n; ++i) {
                w[i] = std::pow(0.5F - 0.5F * std::cos(two_pi_n1 * i), 0.85F);
            }
            break;
        }
    }

    return w;
}

void apply_window(std::vector<float>& frames, int32_t frame_length,
                  const std::vector<float>& window) {
    int32_t n_frames = static_cast<int32_t>(frames.size()) / frame_length;
    for (int32_t f = 0; f < n_frames; ++f) {
        float* frame = frames.data() + static_cast<size_t>(f) * frame_length;
        for (int32_t i = 0; i < frame_length; ++i) {
            frame[i] *= window[i];
        }
    }
}

}  // namespace fbank
