// =============================================================================
// Log压缩 — 对Mel频带能量取对数, 模拟人耳对数响度特性
// =============================================================================
// 公式: y = ln(max(x, floor))
// 使用自然对数ln (与log10只差常数倍, 在后续归一化中无影响)
// floor=1e-10 作为静音段地板, 避免log(0)=-inf
// =============================================================================

#include "fbank/log_compression.h"

#include <algorithm>
#include <cmath>

namespace fbank {

void log_compression(std::vector<float>& features, float floor) {
    // 逐元素独立运算 — OpenMP并行+自动SIMD
#pragma omp parallel for if(features.size() > 40000)
    for (size_t i = 0; i < features.size(); ++i) {
        features[i] = std::log(std::max(features[i], floor));
    }
}

}  // namespace fbank
