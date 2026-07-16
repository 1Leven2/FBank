// =============================================================================
// 预加重实现 — 一阶高通FIR滤波器 y[n] = x[n] - alpha*x[n-1]
// =============================================================================
// 从后往前遍历是为了避免原地计算时覆盖还未使用的x[n-1]值
// x[0]特殊处理: 乘以(1-alpha)而非直接用x[0]-alpha*0 = x[0]
// 这样避免DC电平突变
// =============================================================================

#include "fbank/pre_emphasis.h"

#include <cstddef>

namespace fbank {

void pre_emphasis(std::vector<float>& signal, float alpha) {
    if (signal.empty()) { return; }
    // 从后往前: 保证 signal[i-1] 是原始值, 未被修改
    for (size_t i = signal.size() - 1; i > 0; --i) {
        signal[i] -= alpha * signal[i - 1];
    }
    // 首个采样没有"前一个值", 乘以缩放因子保持幅值范围一致
    signal[0] *= (1.0F - alpha);
}

}  // namespace fbank
