// =============================================================================
// FFT频谱计算 — 封装kiss_fftr实数FFT, 输出功率谱
// =============================================================================

#include "fbank/fft.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
#include "kiss_fftr.h"
}

namespace fbank {

int32_t next_pow2(int32_t n) {
    int32_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

namespace {

// Thread-local kiss_fftr_cfg cache: keyed by n_fft, one cfg per thread.
// kiss_fftr modifies internal tmpbuf during execution, so cfg is NOT
// shareable across threads.
struct CfgCache {
    int32_t n_fft = 0;
    std::vector<kiss_fftr_cfg> cfgs;  // indexed by thread id

    ~CfgCache() {
        for (auto c : cfgs) {
            if (c) free(c);
        }
    }
};

static std::mutex g_cache_mutex;
static CfgCache g_cfg_cache;

// Min frames to enable OpenMP parallelism. Below this threshold,
// thread overhead exceeds benefit.
static constexpr int32_t kOmpFrameThreshold = 500;

void ensure_cfgs(int32_t n_fft, int num_threads) {
    if (g_cfg_cache.n_fft == n_fft && static_cast<int>(g_cfg_cache.cfgs.size()) >= num_threads)
        return;

    std::lock_guard<std::mutex> lock(g_cache_mutex);
    if (g_cfg_cache.n_fft == n_fft && static_cast<int>(g_cfg_cache.cfgs.size()) >= num_threads)
        return;

    for (auto c : g_cfg_cache.cfgs) {
        if (c) free(c);
    }
    g_cfg_cache.cfgs.resize(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        g_cfg_cache.cfgs[t] = kiss_fftr_alloc(n_fft, 0, nullptr, nullptr);
    }
    g_cfg_cache.n_fft = n_fft;
}

}  // namespace

std::vector<float> compute_power_spectrum(const float* frames, int32_t num_frames,
                                          int32_t frame_length, int32_t n_fft) {
    int32_t num_bins = n_fft / 2 + 1;
    std::vector<float> power_spec(static_cast<size_t>(num_frames) * num_bins);

    bool use_parallel = false;
#ifdef _OPENMP
    if (num_frames >= kOmpFrameThreshold) {
        use_parallel = true;
        int max_threads = omp_get_max_threads();
        ensure_cfgs(n_fft, max_threads);
    }
#endif

    if (use_parallel) {
#pragma omp parallel for
        for (int32_t f = 0; f < num_frames; ++f) {
            int tid = omp_get_thread_num();
            const float* frame = frames + static_cast<size_t>(f) * frame_length;

            std::vector<float> padded(n_fft, 0.0F);
            std::memcpy(padded.data(), frame, std::min(frame_length, n_fft) * sizeof(float));
            std::vector<kiss_fft_cpx> freq(n_fft);

            kiss_fftr(g_cfg_cache.cfgs[tid], padded.data(), freq.data());

            float* dst = power_spec.data() + static_cast<size_t>(f) * num_bins;
            for (int32_t k = 0; k < num_bins; ++k) {
                float real = freq[k].r;
                float imag = freq[k].i;
                dst[k] = real * real + imag * imag;
            }
        }
    } else {
        // Single-threaded path: one cfg, reused across frames
        kiss_fftr_cfg cfg = kiss_fftr_alloc(n_fft, 0, nullptr, nullptr);

        for (int32_t f = 0; f < num_frames; ++f) {
            const float* frame = frames + static_cast<size_t>(f) * frame_length;

            std::vector<float> padded(n_fft, 0.0F);
            std::memcpy(padded.data(), frame, std::min(frame_length, n_fft) * sizeof(float));
            std::vector<kiss_fft_cpx> freq(n_fft);

            kiss_fftr(cfg, padded.data(), freq.data());

            float* dst = power_spec.data() + static_cast<size_t>(f) * num_bins;
            for (int32_t k = 0; k < num_bins; ++k) {
                float real = freq[k].r;
                float imag = freq[k].i;
                dst[k] = real * real + imag * imag;
            }
        }

        free(cfg);
    }

    return power_spec;
}

}  // namespace fbank
