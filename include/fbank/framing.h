// =============================================================================
// 分帧 (Framing) — 将长序列切分为重叠短帧
// =============================================================================
//
// 语音信号是非平稳信号，但在 20~30ms 尺度上近似平稳（准稳态假设）
// 因此将长音频切分为短帧逐帧分析，帧间重叠保证特征在时间上平滑
//
// 帧数公式: N = ceil((num_samples - frame_len) / frame_shift) + 1 (pad模式)
//            N = floor((num_samples - frame_len) / frame_shift) + 1 (drop模式)
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fbank {

// 从原始信号切分重叠帧，返回 [num_frames * frame_length] 一维数组
// pad_end=true: 末帧不足时补零；false: 丢弃不完整末帧
std::vector<float> frame_signal(const float* signal, size_t num_samples,
                                int32_t sample_rate, float frame_length_ms,
                                float frame_shift_ms, bool pad_end);

// 预计算帧数，调用方可用于提前分配后续buffer
int32_t num_frames(size_t num_samples, int32_t frame_length, int32_t frame_shift, bool pad_end);

}  // namespace fbank
