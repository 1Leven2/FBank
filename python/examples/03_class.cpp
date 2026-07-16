// =============================================================================
//  示例3: 结构体/类绑定 — C++ struct 变成 Python class
// =============================================================================
// 核心概念:
//   py::class_<T>        — 绑定一个 C++ 类型
//   .def(py::init<>())   — 暴露默认构造函数
//   .def_readwrite()     — 暴露成员变量 (可读可写)
//   .def_readonly()      — 暴露成员变量 (只读)
//   .def("method", ...)  — 暴露成员函数
//   .def("__repr__", ..) — 自定义 Python 打印格式
// =============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // STL 容器自动转换
namespace py = pybind11;

#include <string>
#include <vector>

// ---- 一个简单的配置结构体 (类似 FbankOptions) ----
struct AudioConfig {
    int sample_rate = 16000;
    float gain_db = 0.0F;
    std::string device = "default";

    // 可以有方法
    float gain_linear() const { return std::pow(10.0F, gain_db / 20.0F); }
};

// ---- 一个使用该配置的处理函数 ----
std::vector<float> process_audio(const std::vector<float>& audio, const AudioConfig& cfg) {
    float gain = cfg.gain_linear();
    std::vector<float> out(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        out[i] = audio[i] * gain;
    }
    return out;
}

PYBIND11_MODULE(ex3_class, m) {
    m.doc() = "示例3: 类/结构体绑定";

    // 绑定结构体: 参数分别是 (模块, 类名, 文档)
    py::class_<AudioConfig>(m, "AudioConfig")
        .def(py::init<>())  // 默认构造函数 → Python: cfg = AudioConfig()
        .def_readwrite("sample_rate", &AudioConfig::sample_rate, "Hz")
        .def_readwrite("gain_db", &AudioConfig::gain_db, "Gain in dB")
        .def_readwrite("device", &AudioConfig::device, "Device name")
        .def("gain_linear", &AudioConfig::gain_linear, "Convert dB gain to linear")
        // __repr__ 使得 print(cfg) 输出友好信息
        .def("__repr__", [](const AudioConfig& c) {
            return "<AudioConfig sr=" + std::to_string(c.sample_rate) +
                   " gain=" + std::to_string(c.gain_db) + "dB>";
        });

    // 绑定使用该结构体的函数
    m.def("process_audio", &process_audio, py::arg("audio"), py::arg("cfg"),
          "Apply gain from AudioConfig to audio samples");
}
