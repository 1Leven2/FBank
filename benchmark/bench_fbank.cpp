// =============================================================================
// FBank 逐模块 Benchmark — 测量各DSP模块吞吐量 + E2E的RTF
// =============================================================================
//
// 测试规模: 1s / 10s / 60s 合成音频 (440Hz正弦波)
// 指标:
//   PreEmphasis      — samples/s
//   Framing          — samples/s
//   Windowing        — frames/s
//   FFT              — frames/s
//   MelFilterbank    — frames/s (构造+应用)
//   LogCompression   — elements/s
//   FbankE2E         — RTF = processing_time / audio_duration
// =============================================================================

#include <benchmark/benchmark.h>

#include <chrono>
#include <cmath>
#include <vector>

#include "fbank/fbank.h"
#include "fbank/fft.h"
#include "fbank/framing.h"
#include "fbank/log_compression.h"
#include "fbank/mel_filter.h"
#include "fbank/pre_emphasis.h"
#include "fbank/window.h"

namespace {

constexpr int kSampleRate = 16000;
constexpr int kFrameLengthMs = 25;
constexpr int kFrameShiftMs = 10;
constexpr int kNumMelBins = 80;
constexpr float kLowFreq = 20.0F;
constexpr float kPreEmphasisAlpha = 0.97F;
constexpr float kLogFloor = 1e-10F;

// 各阶段中间结果，由 setup_pipeline 一次性计算
struct PipelineState {
    int sample_rate = kSampleRate;
    int frame_length = 0;
    int frame_shift = 0;
    int n_fft = 0;
    int num_bins = 0;
    int n_frames = 0;

    std::vector<float> audio;            // 原始音频
    std::vector<float> pre_emphasized;   // 预加重后
    std::vector<float> frames;           // 分帧后 [n_frames * frame_length]
    std::vector<float> window;           // 窗系数 [frame_length]
    std::vector<float> windowed_frames;  // 加窗后 [n_frames * frame_length]
    std::vector<float> power_spec;       // 功率谱 [n_frames * num_bins]
    std::vector<float> mel_matrix;       // Mel滤波器组 [num_mel_bins * num_bins]
    std::vector<float> mel_energies;     // Mel能量 [n_frames * num_mel_bins]
    std::vector<float> log_features;     // Log压缩后 [n_frames * num_mel_bins]

    fbank::FbankOptions opts;
};

// 生成440Hz正弦波
std::vector<float> generate_sine(float duration_sec, int sample_rate) {
    size_t n = static_cast<size_t>(duration_sec * sample_rate);
    std::vector<float> audio(n);
    for (size_t i = 0; i < n; ++i) {
        audio[i] = std::sin(2.0F * M_PI * 440.0F * static_cast<float>(i) / sample_rate);
    }
    return audio;
}

// 跑完整流水线，返回所有中间状态供各benchmark复用
PipelineState setup_pipeline(float duration_sec) {
    PipelineState s;
    s.frame_length = s.sample_rate * kFrameLengthMs / 1000;  // 400
    s.frame_shift = s.sample_rate * kFrameShiftMs / 1000;    // 160
    s.n_fft = fbank::next_pow2(s.frame_length);              // 512
    s.num_bins = s.n_fft / 2 + 1;                            // 257

    s.audio = generate_sine(duration_sec, s.sample_rate);
    s.n_frames = fbank::num_frames(s.audio.size(), s.frame_length, s.frame_shift, true);

    // 预加重 (原地修改)
    s.pre_emphasized = s.audio;
    fbank::pre_emphasis(s.pre_emphasized, kPreEmphasisAlpha);

    // 分帧
    s.frames = fbank::frame_signal(s.pre_emphasized.data(), s.pre_emphasized.size(), s.sample_rate,
                                   kFrameLengthMs, kFrameShiftMs, true);

    // 窗系数 + 加窗 (原地修改)
    s.window = fbank::make_window(s.frame_length, fbank::WindowType::Povey);
    s.windowed_frames = s.frames;
    fbank::apply_window(s.windowed_frames, s.frame_length, s.window);

    // FFT → 功率谱
    s.power_spec = fbank::compute_power_spectrum(s.windowed_frames.data(), s.n_frames,
                                                 s.frame_length, s.n_fft);

    // Mel滤波器组构造 + 应用
    float high_freq = s.sample_rate / 2.0F;
    s.mel_matrix =
        fbank::mel_filterbank(kNumMelBins, s.num_bins, s.sample_rate, kLowFreq, high_freq);
    s.mel_energies = fbank::apply_mel_filterbank(s.power_spec.data(), s.n_frames, s.num_bins,
                                                 s.mel_matrix.data(), kNumMelBins);

    // Log压缩 (原地修改)
    s.log_features = s.mel_energies;
    fbank::log_compression(s.log_features, kLogFloor);

    // E2E配置
    s.opts.sample_rate = kSampleRate;
    s.opts.frame_length_ms = kFrameLengthMs;
    s.opts.frame_shift_ms = kFrameShiftMs;
    s.opts.num_mel_bins = kNumMelBins;
    s.opts.low_freq = kLowFreq;
    s.opts.high_freq = 0.0F;  // 8000
    s.opts.pre_emphasis_alpha = kPreEmphasisAlpha;
    s.opts.window_type = fbank::FbankOptions::WindowType::Povey;
    s.opts.use_log = true;
    s.opts.log_floor = kLogFloor;
    s.opts.n_fft = 0;

    return s;
}

}  // namespace

// ============================================================================
// BM_PreEmphasis — 吞吐量 (samples/s)
// ============================================================================
static void BM_PreEmphasis(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto s = setup_pipeline(duration);

    for (auto _ : state) {
        auto signal = s.audio;  // 拷贝 — pre_emphasis是原地操作
        fbank::pre_emphasis(signal, kPreEmphasisAlpha);
        benchmark::DoNotOptimize(signal.data());
    }

    state.SetItemsProcessed(state.iterations() * s.audio.size());
}
BENCHMARK(BM_PreEmphasis)
    ->Arg(1)   // 1s  = 16k samples
    ->Arg(10)  // 10s = 160k samples
    ->Arg(60)  // 60s = 960k samples
    ->Unit(benchmark::kMillisecond);

// ============================================================================
// BM_Framing — 吞吐量 (samples/s)
// ============================================================================
static void BM_Framing(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto s = setup_pipeline(duration);

    for (auto _ : state) {
        auto frames = fbank::frame_signal(s.pre_emphasized.data(), s.pre_emphasized.size(),
                                          s.sample_rate, kFrameLengthMs, kFrameShiftMs, true);
        benchmark::DoNotOptimize(frames.data());
    }

    state.SetItemsProcessed(state.iterations() * s.pre_emphasized.size());
}
BENCHMARK(BM_Framing)->Arg(1)->Arg(10)->Arg(60)->Unit(benchmark::kMillisecond);

// ============================================================================
// BM_Windowing — 吞吐量 (frames/s)
// ============================================================================
static void BM_Windowing(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto s = setup_pipeline(duration);

    for (auto _ : state) {
        auto wf = s.frames;  // 拷贝 — apply_window是原地操作
        fbank::apply_window(wf, s.frame_length, s.window);
        benchmark::DoNotOptimize(wf.data());
    }

    state.SetItemsProcessed(state.iterations() * s.n_frames);
}
BENCHMARK(BM_Windowing)->Arg(1)->Arg(10)->Arg(60)->Unit(benchmark::kMillisecond);

// ============================================================================
// BM_FFT — 吞吐量 (frames/s)
// ============================================================================
static void BM_FFT(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto s = setup_pipeline(duration);

    for (auto _ : state) {
        auto spec = fbank::compute_power_spectrum(s.windowed_frames.data(), s.n_frames,
                                                  s.frame_length, s.n_fft);
        benchmark::DoNotOptimize(spec.data());
    }

    state.SetItemsProcessed(state.iterations() * s.n_frames);
}
BENCHMARK(BM_FFT)->Arg(1)->Arg(10)->Arg(60)->Unit(benchmark::kMillisecond);

// ============================================================================
// BM_MelFilterbank — 吞吐量 (frames/s), 含滤波器构造+矩阵乘法
// ============================================================================
static void BM_MelFilterbank(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto s = setup_pipeline(duration);

    for (auto _ : state) {
        auto mel_mat = fbank::mel_filterbank(kNumMelBins, s.num_bins, s.sample_rate, kLowFreq,
                                             s.sample_rate / 2.0F);
        auto mel_energy = fbank::apply_mel_filterbank(s.power_spec.data(), s.n_frames, s.num_bins,
                                                      mel_mat.data(), kNumMelBins);
        benchmark::DoNotOptimize(mel_energy.data());
    }

    state.SetItemsProcessed(state.iterations() * s.n_frames);
}
BENCHMARK(BM_MelFilterbank)->Arg(1)->Arg(10)->Arg(60)->Unit(benchmark::kMillisecond);

// ============================================================================
// BM_LogCompression — 吞吐量 (elements/s)
// ============================================================================
static void BM_LogCompression(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto s = setup_pipeline(duration);

    for (auto _ : state) {
        auto feats = s.mel_energies;  // 拷贝 — log_compression是原地操作
        fbank::log_compression(feats, kLogFloor);
        benchmark::DoNotOptimize(feats.data());
    }

    state.SetItemsProcessed(state.iterations() * s.mel_energies.size());
}
BENCHMARK(BM_LogCompression)->Arg(1)->Arg(10)->Arg(60)->Unit(benchmark::kMillisecond);

// ============================================================================
// BM_FbankE2E — 端到端, RTF = Time / Audio_s (见benchmark输出的Time列)
// ============================================================================
static void BM_FbankE2E(benchmark::State& state) {
    float duration = static_cast<float>(state.range(0));
    auto audio = generate_sine(duration, kSampleRate);

    fbank::FbankOptions opts;
    opts.sample_rate = kSampleRate;
    opts.frame_length_ms = kFrameLengthMs;
    opts.frame_shift_ms = kFrameShiftMs;
    opts.num_mel_bins = kNumMelBins;
    opts.low_freq = kLowFreq;
    opts.high_freq = 0.0F;
    opts.pre_emphasis_alpha = kPreEmphasisAlpha;
    opts.window_type = fbank::FbankOptions::WindowType::Povey;
    opts.use_log = true;
    opts.log_floor = kLogFloor;
    opts.n_fft = 0;

    for (auto _ : state) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto features = fbank::compute_fbank(audio.data(), audio.size(), opts);
        auto t1 = std::chrono::high_resolution_clock::now();
        benchmark::DoNotOptimize(features.data());
        state.SetIterationTime(std::chrono::duration<double>(t1 - t0).count());
    }

    state.SetItemsProcessed(state.iterations());
    state.SetBytesProcessed(state.iterations() * audio.size() * sizeof(float));
    state.counters["Audio_s"] = duration;
}
BENCHMARK(BM_FbankE2E)->Arg(1)->Arg(10)->Arg(60)->Unit(benchmark::kMillisecond);
