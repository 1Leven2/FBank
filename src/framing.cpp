// =============================================================================
// 分帧实现 — 将长序列按固定步长切分为等长重叠短帧
// =============================================================================
//
// 帧数计算:
//   pad模式: 确保每段音频至少产生1帧 (即使比帧长还短)
//   drop模式: 不足一帧的尾部直接丢弃
//
// 内存布局: 所有帧展平为一维数组 [帧0_s0, 帧0_s1, ..., 帧1_s0, ...]
// 帧间数据不重复存储 (实际为不重叠拷贝)
// =============================================================================

#include "fbank/framing.h"

#include <cstring>

namespace fbank {

// 输入的参数单位都是采样点数，不是时间
int32_t num_frames(size_t num_samples, int32_t frame_length, int32_t frame_shift, bool pad_end) {
    // 信号比单帧还短的情况
    if (num_samples < static_cast<size_t>(frame_length)) {
        return pad_end ? 1 : 0;  // pad: 补零产生1帧; drop: 返回0帧
    }
    auto n = static_cast<int32_t>(num_samples);
    // 帧数公式: (N - L) / stride + 1
    // pad和drop在此分支结果相同(因信号已至少填满一帧)
    return (n - frame_length) / frame_shift + 1;
}

std::vector<float> frame_signal(const float* signal, size_t num_samples, int32_t sample_rate,
                                float frame_length_ms, float frame_shift_ms, bool pad_end) {
    // 将时间参数(ms)转换为采样点数
    int32_t frame_length = static_cast<int32_t>(frame_length_ms / 1000.0F * sample_rate);
    int32_t frame_shift = static_cast<int32_t>(frame_shift_ms / 1000.0F * sample_rate);

    int32_t n_frames = num_frames(num_samples, frame_length, frame_shift, pad_end);
    if (n_frames == 0)
        return {};

    // 预分配全部帧空间，零初始化（末帧补零部分无需额外处理）
    std::vector<float> frames(static_cast<size_t>(n_frames) * frame_length, 0.0F);

    for (int32_t f = 0; f < n_frames; ++f) {
        int32_t start = f * frame_shift;  // 当前帧起始位置
        float* dst = frames.data() + static_cast<size_t>(f) * frame_length;

        if (start + frame_length <= static_cast<int32_t>(num_samples)) {
            // 完整帧: 直接整块拷贝
            std::memcpy(dst, signal + start, frame_length * sizeof(float));
        } else {
            // 不完整末帧: 拷贝可用部分, 剩余部分保持为0 (预分配时已初始化)
            int32_t available = static_cast<int32_t>(num_samples) - start;
            if (available > 0) {
                std::memcpy(dst, signal + start, available * sizeof(float));
            }
        }
    }

    return frames;
}

}  // namespace fbank
