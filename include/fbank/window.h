// =============================================================================
// 窗函数 (Windowing) — 减轻频谱泄漏
// =============================================================================
//
// 直接对截断帧做FFT等效于加矩形窗，会产生严重的频谱泄漏（旁瓣仅-13dB衰减）
// 加窗使帧两端逐渐衰减到0，改善频谱估计质量
//
// 窗函数对比:
//   Hamming — 最大旁瓣-43dB, 主瓣宽, 常用
//   Hann    — 最大旁瓣-31dB, 主瓣窄, 频率分辨率好
//   Povey   — Hann^0.85, Kaldi默认, 主瓣/旁瓣折中, 语音领域常用
// =============================================================================

#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

enum class WindowType { Hamming, Hann, Povey };

// 生成指定长度的窗系数（预先计算一次，复用于所有帧）
std::vector<float> make_window(int32_t length, WindowType type);

// 逐帧加窗，原地修改:
//   frames[i] *= window[i % frame_length]
void apply_window(std::vector<float>& frames, int32_t frame_length, const std::vector<float>& window);

}  // namespace fbank
