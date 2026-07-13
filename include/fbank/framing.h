#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fbank {

// Splits signal into overlapping frames.
// Returns a flat vector of [num_frames * frame_length].
// If pad_end=false, incomplete final frame is dropped.
std::vector<float> frame_signal(const float* signal, size_t num_samples,
                                int32_t sample_rate, float frame_length_ms,
                                float frame_shift_ms, bool pad_end);

// Returns number of frames that framing will produce.
int32_t num_frames(size_t num_samples, int32_t frame_length, int32_t frame_shift, bool pad_end);

}  // namespace fbank
