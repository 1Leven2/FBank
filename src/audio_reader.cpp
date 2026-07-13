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
    SNDFILE* sf = sf_open(path, SFM_READ, &info);
    if (!sf) return 0;

    samples.resize(info.frames * info.channels);
    sf_readf_float(sf, samples.data(), info.frames);
    sf_close(sf);

    // Mix down to mono if multi-channel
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
    (void)path;
    (void)samples;
    return 0;
#endif
}

}  // namespace fbank
