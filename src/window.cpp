// =============================================================================
// 窗函数实现 — 生成窗系数 + 逐帧加窗
// =============================================================================
//
// Hamming窗: w[n] = 0.53836 - 0.46164*cos(2πn/(N-1))
//   - 最大旁瓣约-43dB, 语音信号处理经典选择
//   - 系数0.53836是Hamming本人精确值 (非0.54近似)
//
// Hann窗:    w[n] = 0.5 - 0.5*cos(2πn/(N-1))
//   - 最大旁瓣约-31dB, 频率分辨率优于Hamming
//
// Povey窗:   w[n] = (0.5 - 0.5*cos(2πn/(N-1)))^0.85
//   - Kaldi语音工具包默认窗
//   - 本质是Hann窗的幂次变形, 主瓣稍宽但旁瓣衰减更快
// =============================================================================

#include "fbank/window.h"

#include <cmath>

namespace fbank {

std::vector<float> make_window(int32_t length, WindowType type) {
    std::vector<float> w(length);
    const int32_t n = length;

    // 提前计算 cos 参数中的常量部分: 2π/(N-1), 避免每次循环重复计算
    const float two_pi_n1 = 2.0F * M_PI / static_cast<float>(n - 1);

    switch (type) {
        case WindowType::Hamming: {
            constexpr float a0 = 0.53836F;   // Hamming精确系数
            constexpr float a1 = 0.46164F;   // = 1 - a0
            for (int32_t i = 0; i < n; ++i) {
                w[i] = a0 - a1 * std::cos(two_pi_n1 * i);
            }
            break;
        }
        case WindowType::Hann: {
            for (int32_t i = 0; i < n; ++i) {
                w[i] = 0.5F * (1.0F - std::cos(two_pi_n1 * i));
            }
            break;
        }
        case WindowType::Povey: {
            // Hann窗的0.85次幂: 在时域两端更窄, 频域旁瓣更低
            for (int32_t i = 0; i < n; ++i) {
                w[i] = std::pow(0.5F - 0.5F * std::cos(two_pi_n1 * i), 0.85F);
            }
            break;
        }
    }

    return w;
}

void apply_window(std::vector<float>& frames, int32_t frame_length,
                  const std::vector<float>& window) {
    int32_t n_frames = static_cast<int32_t>(frames.size()) / frame_length;
    // 逐帧乘以相同的窗系数 — 帧间独立, OpenMP并行
    // 窗系数与帧长相同, 预计算一次复用于所有帧
    // Only parallelize when enough frames to justify thread overhead
#pragma omp parallel for if(n_frames > 500)
    for (int32_t f = 0; f < n_frames; ++f) {
        float* frame = frames.data() + static_cast<size_t>(f) * frame_length;
        for (int32_t i = 0; i < frame_length; ++i) {
            frame[i] *= window[i];
        }
    }
}

}  // namespace fbank
