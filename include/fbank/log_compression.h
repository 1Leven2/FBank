#pragma once

#include <cstddef>
#include <vector>

namespace fbank {

// Apply log(max(x, floor)) in-place.
void log_compression(std::vector<float>& features, float floor);

}  // namespace fbank
