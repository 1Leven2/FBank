// =============================================================================
// 音频I/O — libsndfile封装, 自动处理格式转换和多声道混音
// =============================================================================

#include "fbank/audio_reader.h"

#include <cstdio>

#ifdef FBANK_HAS_AUDIO_READER
#include <sndfile.h>
#endif

namespace fbank {

std::vector<float> read_audio(const char* path) {
    std::vector<float> samples;
    read_audio(path, samples);
    return samples;
}

int32_t read_audio(const char* path, std::vector<float>& samples) {
#ifdef FBANK_HAS_AUDIO_READER
    SF_INFO info{};
    // sf_open 自动检测格式(通过文件扩展名), 请求float类型输出
    SNDFILE* sf = sf_open(path, SFM_READ, &info);
    if (!sf) return 0;

    // libsndfile 内部已做整型→浮点归一化, 范围 [-1, 1]
    samples.resize(info.frames * info.channels);
    sf_readf_float(sf, samples.data(), info.frames);
    sf_close(sf);

    // 多声道 → 单声道 (简单平均混音, 不做加权)
    if (info.channels > 1) {
        std::vector<float> mono(info.frames);
        for (int64_t i = 0; i < info.frames; ++i) {
            float sum = 0.0F;
            for (int c = 0; c < info.channels; ++c) {
                sum += samples[i * info.channels + c];
            }
            mono[i] = sum / info.channels;
        }
        samples = std::move(mono);
    }

    return info.samplerate;
#else
    // libsndfile 不可用时静默失败, 调用方检查返回值为0
    (void)path;
    (void)samples;
    return 0;
#endif
}

}  // namespace fbank
