// =============================================================================
// FBank 核心流水线编排 — 按序调用各DSP模块完成特征提取
// =============================================================================
//
// 流水线 (6步):
//   1. 预加重   — 补偿高频衰减
//   2. 分帧     — 切分重叠短帧
//   3. 加窗     — 减轻频谱泄漏
//   4. FFT      — 时域→频域，计算功率谱
//   5. Mel滤波  — 映射到人耳感知尺度
//   6. Log压缩  — 模拟对数响度感知
//
// 全程使用 std::vector<float> 管理内存，自动释放，无泄漏风险
// =============================================================================

#include "fbank/fbank.h"

#include "fbank/fft.h"
#include "fbank/framing.h"
#include "fbank/log_compression.h"
#include "fbank/mel_filter.h"
#include "fbank/pre_emphasis.h"
#include "fbank/window.h"

namespace fbank {

int32_t fbank_num_frames(size_t num_samples, const FbankOptions& opts) {
    // 将毫秒参数转换为采样点数
    int32_t frame_length = static_cast<int32_t>(opts.frame_length_ms / 1000.0F * opts.sample_rate);
    int32_t frame_shift = static_cast<int32_t>(opts.frame_shift_ms / 1000.0F * opts.sample_rate);
    return num_frames(num_samples, frame_length, frame_shift, opts.pad_end);
}

std::vector<float> compute_fbank(const float* audio, size_t num_samples, const FbankOptions& opts) {
    if (num_samples == 0 || audio == nullptr)
        return {};

    // === 步骤1: 预加重 — 高通滤波，抑制低频噪声，补偿高频 ===
    std::vector<float> signal(audio, audio + num_samples);  // 构建初始音频PCM
    pre_emphasis(signal, opts.pre_emphasis_alpha);

    // === 步骤2: 分帧 — 将长信号切分为重叠短帧 ===
    // 帧长/帧移从 ms 换算为采样点数
    int32_t frame_length = static_cast<int32_t>(opts.frame_length_ms / 1000.0F * opts.sample_rate);
    int32_t frame_shift = static_cast<int32_t>(opts.frame_shift_ms / 1000.0F * opts.sample_rate);
    auto frames = frame_signal(signal.data(), signal.size(), opts.sample_rate, opts.frame_length_ms,
                               opts.frame_shift_ms, opts.pad_end);
    int32_t n_frames = num_frames(signal.size(), frame_length, frame_shift, opts.pad_end);
    if (n_frames == 0)
        return {};

    // === 步骤3: 加窗 — 帧两端渐变到零，减少频谱泄漏 ===
    auto window = make_window(frame_length, static_cast<WindowType>(opts.window_type));
    apply_window(frames, frame_length, window);

    // === 步骤4: FFT — 时域→频域，计算功率谱 ===
    // n_fft 通常取≥frame_length的最小2的幂 (如400→512)
    int32_t n_fft = opts.n_fft > 0 ? opts.n_fft : next_pow2(frame_length);
    auto power_spec = compute_power_spectrum(frames.data(), n_frames, frame_length, n_fft);

    // === 步骤5: Mel滤波 — 功率谱 × Mel滤波器组 → Mel频带能量 ===
    int32_t num_fft_bins = n_fft / 2 + 1;
    auto mel_mat = mel_filterbank(opts.num_mel_bins, num_fft_bins, opts.sample_rate, opts.low_freq,
                                  opts.high_freq);
    auto features = apply_mel_filterbank(power_spec.data(), n_frames, num_fft_bins, mel_mat.data(),
                                         opts.num_mel_bins);

    // === 步骤6: Log压缩 — 取自然对数，模拟人耳感知特性 ===
    if (opts.use_log) {
        log_compression(features, opts.log_floor);
    }

    return features;
}

}  // namespace fbank
