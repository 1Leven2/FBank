#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fbank {

struct FbankOptions {
    // Audio
    int32_t sample_rate = 16000;

    // Framing
    float frame_length_ms = 25.0F;   // 帧长 (ms)
    float frame_shift_ms = 10.0F;    // 帧移 (ms)
    bool pad_end = true;             // 末帧不足时补零

    // Window
    enum class WindowType { Hamming, Hann, Povey };
    WindowType window_type = WindowType::Povey;

    // Pre-emphasis
    float pre_emphasis_alpha = 0.97F;

    // Mel filterbank
    int32_t num_mel_bins = 80;
    float low_freq = 20.0F;
    float high_freq = 0.0F;          // 0 = Nyquist (sample_rate / 2)

    // Output
    bool use_log = true;             // 是否取 log
    float log_floor = 1e-10F;        // log 下限

    // FFT
    int32_t n_fft = 0;               // 0 = 自动 (2^ceil(log2(frame_len)))
};

// Returns number of output frames.
int32_t fbank_num_frames(size_t num_samples, const FbankOptions& opts);

// Compute FBank features. Returns flat [num_frames × num_mel_bins].
std::vector<float> compute_fbank(const float* audio, size_t num_samples,
                                 const FbankOptions& opts = {});

}  // namespace fbank
