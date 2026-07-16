// =============================================================================
// Python 绑定 — pybind11 导出 compute() 和 FbankOptions
// =============================================================================

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <string>

#include "fbank/fbank.h"
#include "fbank/mel_filter.h"

namespace py = pybind11;

// 便捷函数: 接受关键字参数，内部转换为 FbankOptions 后调用 compute_fbank
py::array_t<float> compute(py::array_t<float, py::array::c_style | py::array::forcecast> audio,
                           int sample_rate, float frame_length_ms, float frame_shift_ms,
                           int num_mel_bins, float low_freq, float high_freq,
                           float pre_emphasis_alpha, const std::string& window_type_str,
                           bool use_log, float log_floor, int n_fft, bool pad_end) {
    auto buf = audio.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("audio must be a 1-D array");
    }

    fbank::FbankOptions opts;
    opts.sample_rate = sample_rate;
    opts.frame_length_ms = frame_length_ms;
    opts.frame_shift_ms = frame_shift_ms;
    opts.num_mel_bins = num_mel_bins;
    opts.low_freq = low_freq;
    opts.high_freq = high_freq;
    opts.pre_emphasis_alpha = pre_emphasis_alpha;
    opts.use_log = use_log;
    opts.log_floor = log_floor;
    opts.n_fft = n_fft;
    opts.pad_end = pad_end;

    if (window_type_str == "hamming") {
        opts.window_type = fbank::FbankOptions::WindowType::Hamming;
    } else if (window_type_str == "hann") {
        opts.window_type = fbank::FbankOptions::WindowType::Hann;
    } else if (window_type_str == "povey") {
        opts.window_type = fbank::FbankOptions::WindowType::Povey;
    } else {
        throw std::runtime_error("window_type must be 'hamming', 'hann', or 'povey'");
    }

    const float* ptr = static_cast<const float*>(buf.ptr);
    auto features = fbank::compute_fbank(ptr, buf.size, opts);

    int32_t n_frames = fbank::fbank_num_frames(buf.size, opts);
    py::array_t<float> result(std::vector<py::ssize_t>{n_frames, num_mel_bins});
    std::memcpy(result.mutable_data(), features.data(), features.size() * sizeof(float));
    return result;
}

// 结构化调用: 先构造 FbankOptions 再传入
py::array_t<float> compute_with_opts(py::array_t<float> audio, const fbank::FbankOptions& opts) {
    auto buf = audio.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("audio must be a 1-D array");
    }
    const float* ptr = static_cast<const float*>(buf.ptr);
    auto features = fbank::compute_fbank(ptr, buf.size, opts);

    int32_t n_frames = fbank::fbank_num_frames(buf.size, opts);
    py::array_t<float> result(std::vector<py::ssize_t>{n_frames, opts.num_mel_bins});
    std::memcpy(result.mutable_data(), features.data(), features.size() * sizeof(float));
    return result;
}

PYBIND11_MODULE(_fbank, m) {
    m.doc() = "FBank — High-performance FilterBank feature extractor";

    // ---- 便捷函数 (推荐) ----
    m.def("compute", &compute, py::arg("audio"), py::arg("sample_rate") = 16000,
          py::arg("frame_length_ms") = 25.0F, py::arg("frame_shift_ms") = 10.0F,
          py::arg("num_mel_bins") = 80, py::arg("low_freq") = 20.0F,
          py::arg("high_freq") = 0.0F, py::arg("pre_emphasis_alpha") = 0.97F,
          py::arg("window_type") = "povey", py::arg("use_log") = true,
          py::arg("log_floor") = 1e-10F, py::arg("n_fft") = 0, py::arg("pad_end") = true,
          "Compute FBank features from raw audio samples.\n\n"
          "Args:\n"
          "  audio: 1-D numpy float32 array of audio samples\n"
          "  sample_rate: Sample rate in Hz (default: 16000)\n"
          "  frame_length_ms: Frame length in ms (default: 25)\n"
          "  frame_shift_ms: Frame shift in ms (default: 10)\n"
          "  num_mel_bins: Number of Mel bins (default: 80)\n"
          "  low_freq: Low cutoff in Hz (default: 20)\n"
          "  high_freq: High cutoff in Hz, 0=Nyquist (default: 0)\n"
          "  pre_emphasis_alpha: Pre-emphasis coefficient (default: 0.97)\n"
          "  window_type: 'hamming', 'hann', or 'povey' (default: 'povey')\n"
          "  use_log: Apply log compression (default: True)\n"
          "  log_floor: Floor value for log (default: 1e-10)\n"
          "  n_fft: FFT size, 0=auto (default: 0)\n"
          "  pad_end: Pad incomplete last frame (default: True)\n\n"
          "Returns:\n"
          "  numpy array of shape (n_frames, n_mel_bins), dtype=float32");

    // ---- 结构化调用 ----
    m.def("compute_with_opts", &compute_with_opts, py::arg("audio"), py::arg("opts"),
          "Compute FBank features with an FbankOptions object");

    // ---- FbankOptions 结构体 ----
    py::class_<fbank::FbankOptions>(m, "FbankOptions")
        .def(py::init<>())
        .def_readwrite("sample_rate", &fbank::FbankOptions::sample_rate)
        .def_readwrite("frame_length_ms", &fbank::FbankOptions::frame_length_ms)
        .def_readwrite("frame_shift_ms", &fbank::FbankOptions::frame_shift_ms)
        .def_readwrite("num_mel_bins", &fbank::FbankOptions::num_mel_bins)
        .def_readwrite("low_freq", &fbank::FbankOptions::low_freq)
        .def_readwrite("high_freq", &fbank::FbankOptions::high_freq)
        .def_readwrite("pre_emphasis_alpha", &fbank::FbankOptions::pre_emphasis_alpha)
        .def_readwrite("window_type", &fbank::FbankOptions::window_type)
        .def_readwrite("use_log", &fbank::FbankOptions::use_log)
        .def_readwrite("log_floor", &fbank::FbankOptions::log_floor)
        .def_readwrite("n_fft", &fbank::FbankOptions::n_fft)
        .def_readwrite("pad_end", &fbank::FbankOptions::pad_end)
        .def("__repr__", [](const fbank::FbankOptions& o) {
            return "<FbankOptions sr=" + std::to_string(o.sample_rate) +
                   " mel=" + std::to_string(o.num_mel_bins) + ">";
        });

    // WindowType 常量 (FbankOptions 内嵌枚举，以模块级 int 常量导出)
    m.attr("HAMMING") = static_cast<int>(fbank::FbankOptions::WindowType::Hamming);
    m.attr("HANN") = static_cast<int>(fbank::FbankOptions::WindowType::Hann);
    m.attr("POVEY") = static_cast<int>(fbank::FbankOptions::WindowType::Povey);

    // ---- Mel滤波器矩阵导出 (调试/分析用) ----
    m.def(
        "mel_filterbank",
        [](int num_mel_bins, int num_fft_bins, int sample_rate, float low_freq, float high_freq) {
            auto mat = fbank::mel_filterbank(num_mel_bins, num_fft_bins, sample_rate,
                                              low_freq, high_freq);
            py::array_t<float> result(std::vector<py::ssize_t>{num_mel_bins, num_fft_bins});
            std::memcpy(result.mutable_data(), mat.data(), mat.size() * sizeof(float));
            return result;
        },
        py::arg("num_mel_bins"), py::arg("num_fft_bins"), py::arg("sample_rate"),
        py::arg("low_freq"), py::arg("high_freq"),
        "Construct Mel triangular filterbank matrix [num_mel_bins x num_fft_bins]");
}
