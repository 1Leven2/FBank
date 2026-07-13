#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

// Build Mel-scale triangular filterbank matrix.
// Returns [num_mel_bins × num_fft_bins] row-major.
// num_fft_bins = n_fft / 2 + 1
std::vector<float> mel_filterbank(int32_t num_mel_bins, int32_t num_fft_bins,
                                  int32_t sample_rate, float low_freq, float high_freq);

// Apply filterbank: output = mel_matrix * power_spectrum (per frame)
// power_spectrum: flat [num_frames * num_fft_bins]
// mel_matrix:      [num_mel_bins * num_fft_bins] row-major
// Returns flat [num_frames * num_mel_bins]
std::vector<float> apply_mel_filterbank(const float* power_spectrum, int32_t num_frames,
                                        int32_t num_fft_bins, const float* mel_matrix,
                                        int32_t num_mel_bins);

}  // namespace fbank
