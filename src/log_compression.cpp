#include "fbank/log_compression.h"

#include <algorithm>
#include <cmath>

namespace fbank {

void log_compression(std::vector<float>& features, float floor) {
    for (auto& x : features) {
        x = std::log(std::max(x, floor));
    }
}

}  // namespace fbank
