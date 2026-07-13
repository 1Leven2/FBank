#include <benchmark/benchmark.h>

#include <cmath>
#include <vector>

#include "fbank/fbank.h"

static void BM_ComputeFbank(benchmark::State& state) {
    constexpr int sr = 16000;
    std::vector<float> audio(sr, 0.0F);
    for (int i = 0; i < sr; ++i) {
        audio[i] = std::sin(2.0F * M_PI * 440.0F * i / sr);
    }

    fbank::FbankOptions opts;
    opts.sample_rate = sr;

    for (auto _ : state) {
        auto features = fbank::compute_fbank(audio.data(), audio.size(), opts);
        benchmark::DoNotOptimize(features.data());
    }

    state.SetItemsProcessed(state.iterations());
    state.SetBytesProcessed(state.iterations() * sr * sizeof(float));
}
BENCHMARK(BM_ComputeFbank);
