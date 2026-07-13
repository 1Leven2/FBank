#include "fbank/framing.h"

#include <algorithm>
#include <cstring>

namespace fbank {

int32_t num_frames(size_t num_samples, int32_t frame_length, int32_t frame_shift, bool pad_end) {
    if (num_samples < static_cast<size_t>(frame_length)) {
        return pad_end ? 1 : 0;
    }
    auto n = static_cast<int32_t>(num_samples);
    if (pad_end) {
        return (n - frame_length) / frame_shift + 1;
    }
    return (n - frame_length) / frame_shift + 1;
}

std::vector<float> frame_signal(const float* signal, size_t num_samples, int32_t sample_rate,
                                float frame_length_ms, float frame_shift_ms, bool pad_end) {
    int32_t frame_length = static_cast<int32_t>(frame_length_ms / 1000.0F * sample_rate);
    int32_t frame_shift = static_cast<int32_t>(frame_shift_ms / 1000.0F * sample_rate);

    int32_t n_frames = num_frames(num_samples, frame_length, frame_shift, pad_end);
    if (n_frames == 0) return {};

    std::vector<float> frames(static_cast<size_t>(n_frames) * frame_length, 0.0F);

    for (int32_t f = 0; f < n_frames; ++f) {
        int32_t start = f * frame_shift;
        float* dst = frames.data() + static_cast<size_t>(f) * frame_length;

        if (start + frame_length <= static_cast<int32_t>(num_samples)) {
            std::memcpy(dst, signal + start, frame_length * sizeof(float));
        } else {
            // Partial frame: copy what we have, pad rest with zeros
            int32_t available = static_cast<int32_t>(num_samples) - start;
            if (available > 0) {
                std::memcpy(dst, signal + start, available * sizeof(float));
            }
            // rest is already zero-initialized
        }
    }

    return frames;
}

}  // namespace fbank
