// =============================================================================
// FFT 频谱计算 — 时域→频域转换，输出功率谱
// =============================================================================
//
// 使用 kiss_fftr (实数FFT) 将加窗后的时域帧转换到频域
// 输出功率谱: |X[k]|^2 = Re[k]^2 + Im[k]^2 （丢弃相位信息）
//
// 实信号的FFT具有共轭对称性, 只需保留前半部分频点:
//   num_bins = n_fft / 2 + 1, 例如512点FFT → 257个有效频点
//
// 频率分辨率: delta_f = sample_rate / n_fft, 例如16000/512 = 31.25 Hz/bin
// 零填充到n_fft可提高频域插值精度（虽然不增加信息量）
// =============================================================================

#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

// 输入: frames — 已加窗的帧, [num_frames * frame_length]
// 输出: power_spec — 功率谱, [num_frames * (n_fft/2+1)]
// n_fft通常≥frame_length, 不足的部分零填充
std::vector<float> compute_power_spectrum(const float* frames, int32_t num_frames,
                                          int32_t frame_length, int32_t n_fft);

// 返回≥n的最小2的幂（通过左移位实现，O(log n)）
int32_t next_pow2(int32_t n);

}  // namespace fbank
