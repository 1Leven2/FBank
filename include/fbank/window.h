#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

enum class WindowType { Hamming, Hann, Povey };

// Generate window coefficients of given length.
std::vector<float> make_window(int32_t length, WindowType type);

// Apply window in-place to each frame.
// frames: flat [num_frames * frame_length]
void apply_window(std::vector<float>& frames, int32_t frame_length, const std::vector<float>& window);

}  // namespace fbank
