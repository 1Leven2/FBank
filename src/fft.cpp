#include "fbank/fft.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

extern "C" {
#include "kiss_fftr.h"
}

namespace fbank {

int32_t next_pow2(int32_t n) {
    int32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

std::vector<float> compute_power_spectrum(const float* frames, int32_t num_frames,
                                          int32_t frame_length, int32_t n_fft) {
    int32_t num_bins = n_fft / 2 + 1;
    std::vector<float> power_spec(static_cast<size_t>(num_frames) * num_bins);

    kiss_fftr_cfg cfg = kiss_fftr_alloc(n_fft, 0, nullptr, nullptr);
    std::vector<kiss_fft_cpx> freq(n_fft);

    for (int32_t f = 0; f < num_frames; ++f) {
        const float* frame = frames + static_cast<size_t>(f) * frame_length;

        // Zero-pad: copy frame_length samples, rest is zero
        std::vector<float> padded(n_fft, 0.0F);
        std::memcpy(padded.data(), frame, std::min(frame_length, n_fft) * sizeof(float));

        kiss_fftr(cfg, padded.data(), freq.data());

        float* dst = power_spec.data() + static_cast<size_t>(f) * num_bins;
        for (int32_t k = 0; k < num_bins; ++k) {
            float real = freq[k].r;
            float imag = freq[k].i;
            dst[k] = real * real + imag * imag;
        }
    }

    free(cfg);
    return power_spec;
}

}  // namespace fbank
