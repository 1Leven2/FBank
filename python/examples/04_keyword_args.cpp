// =============================================================================
//  示例4: 关键字参数 + 默认值 — Python 风格的 C++ 函数
// =============================================================================
// 核心概念:
//   py::arg("name") = default_value  — 给参数加名字 + 默认值
//   Lambda 封装                   — 用 lambda 做参数校验/类型转换
//   py::arg().none(true)          — 允许 None 作为参数
// =============================================================================

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// 函数1: 所有参数都有默认值 (类似 compute() 的设计)
std::vector<float> generate_sine(float duration_sec, int sample_rate, float freq, float amplitude) {
    size_t n = static_cast<size_t>(duration_sec * sample_rate);
    std::vector<float> audio(n);
    for (size_t i = 0; i < n; ++i) {
        audio[i] = amplitude * std::sin(2.0F * M_PI * freq * i / sample_rate);
    }
    return audio;
}

// 函数2: 用 lambda 包装，实现更好的 Python 错误提示
//        （原始 C++ 函数如果参数不对，错误信息很难读）
py::array_t<float> generate_sine_numpy(float duration, int sample_rate, float freq, float amplitude) {
    size_t n = static_cast<size_t>(duration * sample_rate);
    auto result = py::array_t<float>(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n)});
    float* ptr = result.mutable_data();
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = amplitude * std::sin(2.0F * M_PI * freq * i / sample_rate);
    }
    return result;
}

PYBIND11_MODULE(ex4_kwargs, m) {
    m.doc() = "示例4: 关键字参数与默认值";

    // ---- 方式1: 返回 list，所有参数带默认值 ----
    m.def("generate_sine", &generate_sine,
          py::arg("duration_sec") = 1.0,   // Python: generate_sine(1.0)
          py::arg("sample_rate") = 16000,   //         generate_sine(2.0, 44100)
          py::arg("freq") = 440.0,          //         generate_sine(freq=880)
          py::arg("amplitude") = 1.0,       //         generate_sine(2, freq=880, amplitude=0.5)
          "Generate a sine wave.\n\n"
          "Args:\n"
          "  duration_sec: Length in seconds\n"
          "  sample_rate: Sample rate in Hz\n"
          "  freq: Frequency in Hz\n"
          "  amplitude: Peak amplitude\n\n"
          "Returns:\n"
          "  list of float samples");

    // ---- 方式2: 返回 NumPy 数组 (lambda 封装) ----
    m.def("generate_sine_numpy", [](
        float duration, int sample_rate, float freq, float amplitude
    ) {
        if (duration <= 0) throw std::runtime_error("duration must be > 0");
        if (sample_rate <= 0) throw std::runtime_error("sample_rate must be > 0");
        return generate_sine_numpy(duration, sample_rate, freq, amplitude);
    },
          py::arg("duration_sec") = 1.0,
          py::arg("sample_rate") = 16000,
          py::arg("freq") = 440.0,
          py::arg("amplitude") = 1.0,
          "Like generate_sine, but returns a numpy array with input validation");

    // ---- 方式3: 字符串枚举参数 (类似 window_type="povey") ----
    // 用 lambda 把字符串转换为 C++ 枚举/整数
    m.def("make_window", [](
        int length, const std::string& window_type
    ) {
        // 将 Python 友好的字符串转为内部值
        std::vector<float> win(length);
        const float two_pi_n1 = 2.0F * M_PI / (length - 1);

        if (window_type == "hamming") {
            for (int i = 0; i < length; ++i)
                win[i] = 0.53836F - 0.46164F * std::cos(two_pi_n1 * i);
        } else if (window_type == "hann") {
            for (int i = 0; i < length; ++i)
                win[i] = 0.5F * (1.0F - std::cos(two_pi_n1 * i));
        } else {
            throw std::runtime_error("window_type must be 'hamming' or 'hann'");
        }
        return py::array_t<float>(std::vector<py::ssize_t>{length}, win.data());
    },
          py::arg("length"),
          py::arg("window_type") = "hamming",
          "Generate window coefficients.\n"
          "  window_type: 'hamming' or 'hann'");
}
