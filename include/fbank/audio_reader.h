#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

// Reads audio file, returns normalized float samples in [-1, 1].
// Returns empty vector on failure.
std::vector<float> read_audio(const char* path);

// Returns the sample rate of the file, or 0 on failure.
int32_t read_audio(const char* path, std::vector<float>& samples);

}  // namespace fbank
