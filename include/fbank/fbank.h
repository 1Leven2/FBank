// =============================================================================
// FBank 公共 API — FilterBank 特征提取器的统一入口
// =============================================================================
//
// 完整流水线:
//   音频采样 → 预加重 → 分帧 → 加窗 → FFT → Mel滤波器组 → Log压缩 → 特征矩阵
//
// 特征矩阵布局: [num_frames × num_mel_bins] 行优先一维数组
// 典型用途:
//   - 语音识别 (ASR) 的声学特征
//   - 说话人识别 (Speaker ID) 的输入
//   - 关键词唤醒 (KWS) 的前端处理
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fbank {

// 可配置参数集，全部有合理默认值（16kHz 语音标准配置）
struct FbankOptions {
    // ---- 音频 ----
    int32_t sample_rate = 16000;

    // ---- 分帧 ----
    float frame_length_ms = 25.0F;  // 帧长，25ms 是语音信号准稳态假设的经验值
    float frame_shift_ms = 10.0F;   // 帧移，10ms 保证相邻帧足够重叠以平滑特征
    bool pad_end = true;            // 末帧不足时是否补零（保留尾部信息 vs 丢弃）

    // ---- 窗函数 ----
    // Povey窗: Hann^0.85, Kaldi工具包默认窗, 主瓣/旁瓣折中较好
    enum class WindowType { Hamming, Hann, Povey };
    WindowType window_type = WindowType::Povey;

    // ---- 预加重 ----
    // 高通滤波: y[n] = x[n] - alpha*x[n-1], 补偿高频衰减, 典型值0.9~1.0
    float pre_emphasis_alpha = 0.97F;

    // ---- Mel滤波器组 ----
    int32_t num_mel_bins = 80;  // Mel频带数, 80是ASR领域事实标准
    float low_freq = 20.0F;     // 最低分析频率(Hz), 滤除直流和极低频噪声
    float high_freq = 0.0F;     // 最高频率, 0表示自动取Nyquist频率(sr/2)，即8000

    // ---- 输出 ----
    bool use_log = true;       // 是否对能量取对数 (模拟人耳对数感知特性)
    float log_floor = 1.1920928955078125e-07F;  // matches Kaldi epsilon, floor before log

    // ---- FFT ----
    int32_t n_fft = 0;  // FFT点数, 0=自动取≥frame_len的下一个2的幂
};

// 预计算输出帧数，用于提前分配内存
int32_t fbank_num_frames(size_t num_samples, const FbankOptions& opts);

// 核心API: 从原始音频采样直接提取FBank特征
// 返回一维数组，布局为逐帧排列: [帧0_bin0, 帧0_bin1, ..., 帧1_bin0, ...]
std::vector<float> compute_fbank(const float* audio, size_t num_samples,
                                 const FbankOptions& opts = {});

}  // namespace fbank
