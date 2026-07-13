#include "fbank/pre_emphasis.h"

#include <cstddef>

namespace fbank {

void pre_emphasis(std::vector<float>& signal, float alpha) {
    if (signal.empty()) return;
    for (size_t i = signal.size() - 1; i > 0; --i) {
        signal[i] -= alpha * signal[i - 1];
    }
    signal[0] *= (1.0F - alpha);
}

}  // namespace fbank
