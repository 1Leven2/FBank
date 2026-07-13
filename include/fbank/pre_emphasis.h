#pragma once

#include <cstddef>
#include <vector>

namespace fbank {

// y[n] = x[n] - alpha * x[n-1],  in-place
void pre_emphasis(std::vector<float>& signal, float alpha);

}  // namespace fbank
