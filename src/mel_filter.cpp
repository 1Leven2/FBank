#include "fbank/mel_filter.h"

#include <algorithm>
#include <cmath>

namespace fbank {

namespace {

float hz_to_mel(float hz) {
    return 1127.0F * std::log1p(hz / 700.0F);
}

float mel_to_hz(float mel) {
    return 700.0F * std::expm1(mel / 1127.0F);
}

}  // namespace

std::vector<float> mel_filterbank(int32_t num_mel_bins, int32_t num_fft_bins,
                                  int32_t sample_rate, float low_freq, float high_freq) {
    if (high_freq <= 0.0F) {
        high_freq = sample_rate / 2.0F;
    }

    float low_mel = hz_to_mel(low_freq);
    float high_mel = hz_to_mel(high_freq);

    // Uniformly spaced points on Mel scale
    std::vector<float> mel_points(num_mel_bins + 2);
    float step = (high_mel - low_mel) / (num_mel_bins + 1);
    for (int32_t i = 0; i < num_mel_bins + 2; ++i) {
        mel_points[i] = mel_to_hz(low_mel + step * i);
    }

    // Convert to FFT bin indices
    std::vector<float> bin(num_mel_bins + 2);
    float freq_res = sample_rate / 2.0F / (num_fft_bins - 1);
    for (int32_t i = 0; i < num_mel_bins + 2; ++i) {
        bin[i] = mel_points[i] / freq_res;
    }

    // Build triangular filters
    std::vector<float> filterbank(static_cast<size_t>(num_mel_bins) * num_fft_bins, 0.0F);

    for (int32_t m = 0; m < num_mel_bins; ++m) {
        float left = bin[m];
        float center = bin[m + 1];
        float right = bin[m + 2];

        int32_t left_idx = static_cast<int32_t>(std::ceil(left));
        int32_t right_idx = static_cast<int32_t>(std::floor(right));

        float* row = filterbank.data() + static_cast<size_t>(m) * num_fft_bins;

        for (int32_t k = left_idx; k <= right_idx; ++k) {
            if (k < num_fft_bins) {
                float val = 0.0F;
                if (k <= center) {
                    // Rising edge
                    float denom = center - left;
                    val = (denom > 0.0F) ? (k - left) / denom : 1.0F;
                } else {
                    // Falling edge
                    float denom = right - center;
                    val = (denom > 0.0F) ? (right - k) / denom : 1.0F;
                }
                row[k] = std::max(0.0F, val);
            }
        }
    }

    return filterbank;
}

std::vector<float> apply_mel_filterbank(const float* power_spectrum, int32_t num_frames,
                                        int32_t num_fft_bins, const float* mel_matrix,
                                        int32_t num_mel_bins) {
    std::vector<float> features(static_cast<size_t>(num_frames) * num_mel_bins);

    for (int32_t f = 0; f < num_frames; ++f) {
        const float* spec = power_spectrum + static_cast<size_t>(f) * num_fft_bins;
        float* feat = features.data() + static_cast<size_t>(f) * num_mel_bins;

        for (int32_t m = 0; m < num_mel_bins; ++m) {
            const float* row = mel_matrix + static_cast<size_t>(m) * num_fft_bins;
            float sum = 0.0F;
            for (int32_t k = 0; k < num_fft_bins; ++k) {
                sum += row[k] * spec[k];
            }
            feat[m] = sum;
        }
    }

    return features;
}

}  // namespace fbank
