// =============================================================================
// Mel滤波器组 — 构造三角滤波器 + 应用到功率谱
// =============================================================================
//
// Hz ↔ Mel 互转使用 Slaney(1998)公式:
//   mel = 1127 * ln(1 + f/700)       (自然对数版)
//   f   = 700 * (e^(mel/1127) - 1)
//
// 三角滤波器构造步骤:
//   1. 在Mel域均匀取 num_mel_bins+2 个点，因为 80 个三角形，82 个点
//   2. 映射回Hz → FFT bin索引
//   3. 为每个Mel频带生成三角权重 (上升沿+下降沿)
//
// 稀疏性: 滤波器组矩阵大部分为零, 此处用稠密方式实现
//         Phase 4可将矩阵乘法向量化加速
// =============================================================================

#include "fbank/mel_filter.h"

#include <algorithm>
#include <cmath>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace fbank {

namespace {

// Hz → Mel (Slaney公式, 使用 std::log1p 提高小值精度)
inline float hz_to_mel(float hz) {
    return 1127.0F * std::log1p(hz / 700.0F);
}

// Mel → Hz (使用 std::expm1 提高小值精度)
inline float mel_to_hz(float mel) {
    return 700.0F * std::expm1(mel / 1127.0F);
}

}  // namespace

std::vector<float> mel_filterbank(int32_t num_mel_bins, int32_t num_fft_bins, int32_t sample_rate,
                                  float low_freq, float high_freq) {
    // 高频默认取Nyquist频率 (采样定理: 可分辨的最高频率为sr/2)
    if (high_freq <= 0.0F) {
        high_freq = sample_rate / 2.0F;
    }

    float low_mel = hz_to_mel(low_freq);
    float high_mel = hz_to_mel(high_freq);

    // 在Mel域等间距取 num_mel_bins+2 个参考点
    // 多取2个: 第一个和最后一个作为三角滤波器的 "脚", 不直接对应输出频带
    std::vector<float> mel_points(num_mel_bins + 2);
    // 把mel分成 81 个区间，step 就是区间大小
    float step = (high_mel - low_mel) / (num_mel_bins + 1);
    for (int32_t i = 0; i < num_mel_bins + 2; ++i) {
        // mel_points[i] 对应的是第 i 个mel点上的频率（Hz）
        // mel_points[i] - mel_points[i-1] = step
        mel_points[i] = mel_to_hz(low_mel + step * i);
    }

    // Hz → FFT bin索引: bin = f / (sr/2) * (num_fft_bins - 1)
    // 其中 (sr/2) / (num_fft_bins-1) = 频率分辨率
    std::vector<float> bin(num_mel_bins + 2);
    float freq_res = sample_rate / 2.0F / (num_fft_bins - 1);
    for (int32_t i = 0; i < num_mel_bins + 2; ++i) {
        bin[i] = mel_points[i] / freq_res;
        // 保证 bin 是递增的
        if (bin[i] <= bin[i - 1]) {
            bin[i] = bin[i - 1] + 1;
        }
        // 限制下 bin，防止超出范围 [0~256]
        bin[i] = std::max(0.0F, std::min(bin[i], static_cast<float>(num_fft_bins - 1)));
    }

    // 构造三角滤波器矩阵 [num_mel_bins × num_fft_bins], 初值全零
    std::vector<float> filterbank(static_cast<size_t>(num_mel_bins) * num_fft_bins, 0.0F);

    for (int32_t m = 0; m < num_mel_bins; ++m) {
        // 第m个三角滤波器由三个参考点定义: left, center, right
        float left = bin[m];
        float center = bin[m + 1];
        float right = bin[m + 2];

        // 滤波器只在 [ceil(left), floor(right)] 区间有非零值
        int32_t left_idx = static_cast<int32_t>(std::ceil(left));
        int32_t right_idx = static_cast<int32_t>(std::floor(right));

        float* row = filterbank.data() + static_cast<size_t>(m) * num_fft_bins;

        for (int32_t k = left_idx; k <= right_idx; ++k) {
            if (k < num_fft_bins) {
                float val = 0.0F;
                if (k <= center) {
                    // 上升沿: (k - left) / (center - left)
                    float denom = center - left;
                    val = (denom > 0.0F) ? (k - left) / denom : 1.0F;
                } else {
                    // 下降沿: (right - k) / (right - center)
                    float denom = right - center;
                    val = (denom > 0.0F) ? (right - k) / denom : 1.0F;
                }
                // 构建每一个滤波器
                row[k] = std::max(0.0F, val);
            }
        }
    }

    return filterbank;
}

std::vector<float> apply_mel_filterbank(const float* power_spectrum, int32_t num_frames,
                                        int32_t num_fft_bins, const float* mel_matrix,
                                        int32_t num_mel_bins) {
    std::vector<float> features(static_cast<size_t>(num_frames) * num_mel_bins);

    // 帧间独立 — OpenMP并行化
    // Only parallelize when enough frames to justify thread overhead
#pragma omp parallel for if(num_frames > 500)
    for (int32_t f = 0; f < num_frames; ++f) {
        const float* spec = power_spectrum + static_cast<size_t>(f) * num_fft_bins;
        // 把指针移到某一帧上，接下来就是 257 个采样点
        float* feat = features.data() + static_cast<size_t>(f) * num_mel_bins;

        // 对这一帧（257 个采样点应用Mel滤波器）
        for (int32_t m = 0; m < num_mel_bins; ++m) {
            // 第 m 个mel滤波器
            const float* row = mel_matrix + static_cast<size_t>(m) * num_fft_bins;

#ifdef __AVX2__
            // AVX2+FMA: 每次处理8个float, num_fft_bins=257 → 32轮+1标量尾
            // 每次并行处理 8 个 float。算法没有变化，变化的只是利用 CPU 的
            // SIMD（单指令多数据）能力，让 8 个乘加操作同时进行
            // __m256 是 CPU 的 YMM 寄存器（位宽 256）
            __m256 sum8 = _mm256_setzero_ps();  // 把寄存器全设置为 0 即：[0 0 0 0 0 0 0 0]
            int32_t k = 0;
            for (; k <= num_fft_bins - 8; k += 8) {
                // r_offset = m*257
                // s_offset = f*257
                __m256 r = _mm256_loadu_ps(
                    row + k);  // r 的数据是：[ row[r_o] row[r_o+1] row[r_o+2] ... row[r_o+7] ]
                __m256 s = _mm256_loadu_ps(
                    spec + k);  // s 的数据是：[ spec[s_o] spec[s_o+1] spec[s_o+2] ... spec[s_o+7] ]
                sum8 = _mm256_fmadd_ps(r, s, sum8);  // sum8 = r × s + sum8
            }
            // 水平求和: 将8个float归约为标量
            float tmp[8];
            _mm256_storeu_ps(tmp, sum8);  // 从寄存器把数值放回到内存
            float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            // 标量尾: k ∈ [256, 257)
            for (; k < num_fft_bins; ++k) {
                sum += row[k] * spec[k];
            }
            feat[m] = sum;
#else
            float sum = 0.0F;
            for (int32_t k = 0; k < num_fft_bins; ++k) {
                sum += row[k] * spec[k];
            }
            feat[m] = sum;
#endif
        }
    }

    return features;
}

}  // namespace fbank
