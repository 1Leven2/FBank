#include "fbank/fbank.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "fbank/audio_reader.h"
#include "fbank/fft.h"
#include "fbank/framing.h"
#include "fbank/log_compression.h"
#include "fbank/mel_filter.h"
#include "fbank/pre_emphasis.h"
#include "fbank/window.h"

namespace fbank {

int32_t fbank_num_frames(size_t num_samples, const FbankOptions& opts) {
    int32_t frame_length = static_cast<int32_t>(opts.frame_length_ms / 1000.0F * opts.sample_rate);
    int32_t frame_shift = static_cast<int32_t>(opts.frame_shift_ms / 1000.0F * opts.sample_rate);
    return num_frames(num_samples, frame_length, frame_shift, opts.pad_end);
}

std::vector<float> compute_fbank(const float* audio, size_t num_samples,
                                 const FbankOptions& opts) {
    if (num_samples == 0 || audio == nullptr) return {};

    // 1. Pre-emphasis
    std::vector<float> signal(audio, audio + num_samples);
    pre_emphasis(signal, opts.pre_emphasis_alpha);

    // 2. Framing
    int32_t frame_length = static_cast<int32_t>(opts.frame_length_ms / 1000.0F * opts.sample_rate);
    int32_t frame_shift = static_cast<int32_t>(opts.frame_shift_ms / 1000.0F * opts.sample_rate);
    auto frames = frame_signal(signal.data(), signal.size(), opts.sample_rate,
                                opts.frame_length_ms, opts.frame_shift_ms, opts.pad_end);
    int32_t n_frames = num_frames(signal.size(), frame_length, frame_shift, opts.pad_end);
    if (n_frames == 0) return {};

    // 3. Window
    auto window = make_window(frame_length, static_cast<WindowType>(opts.window_type));
    apply_window(frames, frame_length, window);

    // 4. FFT -> power spectrum
    int32_t n_fft = opts.n_fft > 0 ? opts.n_fft : next_pow2(frame_length);
    auto power_spec = compute_power_spectrum(frames.data(), n_frames, frame_length, n_fft);

    // 5. Mel filterbank
    int32_t num_fft_bins = n_fft / 2 + 1;
    auto mel_mat = mel_filterbank(opts.num_mel_bins, num_fft_bins, opts.sample_rate,
                                   opts.low_freq, opts.high_freq);
    auto features = apply_mel_filterbank(power_spec.data(), n_frames, num_fft_bins,
                                          mel_mat.data(), opts.num_mel_bins);

    // 6. Log compression
    if (opts.use_log) {
        log_compression(features, opts.log_floor);
    }

    return features;
}

}  // namespace fbank
