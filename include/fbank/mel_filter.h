// =============================================================================
// Mel滤波器组 — 将线性频谱映射到人耳感知尺度
// =============================================================================
//
// 核心思想: 人耳对不同频率的分辨能力是非线性的——低频段分辨率高, 高频段低
// Mel刻度近似于这种感知特性:
//   mel = 1127 * ln(1 + f/700)    (Slaney公式, 最常用)
//   mel = 2595 * log10(1 + f/700) (O'Shaughnessy公式, 等价)
//
// 实现: 在Mel刻度上均匀放置num_mel_bins个中心点
//       → 映射回Hz → 对每个Mel频带构造三角滤波器
//       → 滤波器组维度: [num_mel_bins × num_fft_bins]
//
// 三角滤波器形状:
//   上升沿 (k ≤ center):  (k - left)  / (center - left)
//   下降沿 (k > center):  (right - k) / (right - center)
// =============================================================================

#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

// 构造Mel三角滤波器组矩阵（可在处理多段音频前预计算一次）
// 返回 [num_mel_bins × num_fft_bins] 行优先矩阵
std::vector<float> mel_filterbank(int32_t num_mel_bins, int32_t num_fft_bins,
                                  int32_t sample_rate, float low_freq, float high_freq);

// 将滤波器组应用到每一帧的功率谱: features = mel_matrix × power_spectrum^T
// 这是整个流水线中计算量最大的步骤 (密集矩阵乘法)
std::vector<float> apply_mel_filterbank(const float* power_spectrum, int32_t num_frames,
                                        int32_t num_fft_bins, const float* mel_matrix,
                                        int32_t num_mel_bins);

}  // namespace fbank
