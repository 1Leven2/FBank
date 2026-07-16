#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "fbank/audio_reader.h"
#include "fbank/fbank.h"

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "FBank — FilterBank Feature Extractor\n"
                 "Usage: %s <input.wav> [options]\n"
                 "Options:\n"
                 "  --sample-rate <int>       (default: 16000)\n"
                 "  --frame-length-ms <float>  (default: 25)\n"
                 "  --frame-shift-ms <float>   (default: 10)\n"
                 "  --num-mel-bins <int>      (default: 80)\n"
                 "  --low-freq <float>         (default: 20)\n"
                 "  --high-freq <float>        (default: Nyquist)\n"
                 "  --pre-emphasis <float>     (default: 0.97)\n"
                 "  --no-log                  (disable log compression)\n"
                 "  --output <path>            (output file, stdout if not given)\n",
                 prog);
}

}  // namespace

int main(int argc, char* argv[]) {
    const char* input_path = nullptr;
    const char* output_path = nullptr;
    fbank::FbankOptions opts;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sample-rate") == 0 && i + 1 < argc) {
            opts.sample_rate = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--frame-length-ms") == 0 && i + 1 < argc) {
            opts.frame_length_ms = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--frame-shift-ms") == 0 && i + 1 < argc) {
            opts.frame_shift_ms = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--num-mel-bins") == 0 && i + 1 < argc) {
            opts.num_mel_bins = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--low-freq") == 0 && i + 1 < argc) {
            opts.low_freq = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--high-freq") == 0 && i + 1 < argc) {
            opts.high_freq = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--pre-emphasis") == 0 && i + 1 < argc) {
            opts.pre_emphasis_alpha = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-log") == 0) {
            opts.use_log = false;
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        } else if (input_path == nullptr) {
            input_path = argv[i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!input_path) {
        print_usage(argv[0]);
        return 1;
    }

    // Read audio
    std::vector<float> audio;
    int32_t sr = fbank::read_audio(input_path, audio);
    if (sr == 0 || audio.empty()) {
        std::fprintf(stderr, "Error: failed to read audio file: %s\n", input_path);
        return 1;
    }

    // If user didn't set sample_rate, use the file's native rate
    if (opts.sample_rate == 16000 && sr != 16000) {
        // Keep user's setting unless it's clearly the default
    }

    // Compute features
    auto features = fbank::compute_fbank(audio.data(), audio.size(), opts);

    if (features.empty()) {
        std::fprintf(stderr, "Error: feature extraction produced empty result\n");
        return 1;
    }

    // Determine dimensions
    int32_t n_frames = fbank::fbank_num_frames(audio.size(), opts);
    int32_t n_bins = opts.num_mel_bins;

    // Output
    FILE* out = output_path ? std::fopen(output_path, "w") : stdout;
    if (!out) {
        std::fprintf(stderr, "Error: cannot open output file: %s\n", output_path);
        return 1;
    }

    // Write matrix: each line = one frame, space-separated bins
    for (int32_t i = 0; i < n_frames; ++i) {
        const float* row = features.data() + static_cast<size_t>(i) * n_bins;
        for (int32_t j = 0; j < n_bins; ++j) {
            if (j > 0)
                std::fputc(' ', out);
            std::fprintf(out, "%.6f", static_cast<double>(row[j]));
        }
        std::fputc('\n', out);
    }

    if (output_path)
        std::fclose(out);

    std::fprintf(stderr, "Processed: %zu samples, %d frames, %d bins\n", audio.size(), n_frames,
                 n_bins);

    return 0;
}
