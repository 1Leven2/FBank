#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

// Compute power spectrum for each frame via real FFT.
// frames: flat [num_frames * frame_length], windowed
// Returns flat [num_frames * (n_fft/2 + 1)] power values.
std::vector<float> compute_power_spectrum(const float* frames, int32_t num_frames,
                                          int32_t frame_length, int32_t n_fft);

// Returns recommended n_fft for given frame_length (next power of 2).
int32_t next_pow2(int32_t n);

}  // namespace fbank
