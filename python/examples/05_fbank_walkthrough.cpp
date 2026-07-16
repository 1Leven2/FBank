// =============================================================================
//  示例5: 逐行解释 bindings.cpp 的关键设计
// =============================================================================
// 这个文件不是真正编译的，而是对 bindings.cpp 中每个设计决策的注解。
// 对照 python/bindings.cpp 阅读。
//
// == 设计1: 为什么同时提供 compute() 和 compute_with_opts()? ==
//
//   compute()       — 便捷函数，参数扁平化，用关键字参数调用。
//                      适合 Jupyter notebook / 交互式分析。
//   compute_with_opts() — 接受 FbankOptions 对象。
//                       适合批量处理：构建一次 opts，传入多段音频。
//
// == 设计2: 为什么用 lambda 包装 compute()? ==
//
//   原始 C++ 签名是:
//     vector<float> compute_fbank(const float* audio, size_t num_samples,
//                                  const FbankOptions& opts);
//
//   直接绑定: 参数是(指针, size_t, struct) → Python 用户不知道怎么传。
//   Lambda 包装: 参数是(np.ndarray, int, float, ...) → 符合 Python 习惯。
//
//   Lambda 还做了:
//     - 输入校验 (buf.ndim != 1)
//     - 字符串→枚举转换 (window_type)
//     - 从 numpy 提取数据指针 (buf.ptr)
//
// == 设计3: py::array_t<float, py::array::c_style | py::array::forcecast> ==
//
//   c_style:       要求 C-contiguous 内存 (行优先)，与 C++ std::vector 兼容
//   forcecast:     如果传入 float64 数组，自动 cast 为 float32
//                   代价是一次隐式拷贝，但避免了类型错误
//
// == 设计4: 状态校验模式 (if/throw) ==
//
//   auto buf = audio.request();
//   if (buf.ndim != 1) {
//       throw std::runtime_error("audio must be a 1-D array");
//   }
//
//   Python 侧捕获: try: fbank.compute(audio) except RuntimeError as e: print(e)
//
// == 设计5: py::arg() = 默认值 ==
//
//   m.def("compute", ..., py::arg("sample_rate") = 16000, ...)
//
//   Python 调用时:
//     fbank.compute(audio)                           # 全部默认
//     fbank.compute(audio, num_mel_bins=40)          # 部分覆盖
//     fbank.compute(audio, 44100, 20, 10, 40)        # 位置参数
//
// == 设计6: .def_readwrite vs .def_readonly ==
//
//   .def_readwrite("sample_rate", &FbankOptions::sample_rate)
//     → opts.sample_rate = 44100    # 可写
//     → print(opts.sample_rate)     # 可读
//
//   .def_readonly() 则只可读 (我们没有用，适合常量配置)
//
// == 设计7: .def("__repr__", ...) — 打印友好输出 ==
//
//   没有 __repr__:  print(opts) → <fbank._fbank.FbankOptions object at 0x7f...>
//   有 __repr__:    print(opts) → <FbankOptions sr=16000 mel=80>
//
// == 常见陷阱 ==
//
//   1. py::array_t<T> 参数不要加 const& — 它是轻量 handle (类似 shared_ptr)，
//      传值才是 pybind11 惯用手法。
//
//   2. Lambda 中捕获的 C++ 对象要小心生命周期。
//      正例: 在 lambda 函数体内创建，函数结束时数据被 numpy 持有。
//      反例: 返回悬空指针。
//
//   3. mutable_data() vs data() — 前者可写，后者只读。需要写入数组内容时
//      必须用 mutable_data()。
//
//   4. 多线程注意 GIL:
//      py::gil_scoped_release release;  // 释放 GIL，允许其他 Python 线程执行
//      // ... 纯 C++ 计算 ...
//      // release 析构时自动重新获取 GIL
//
// == 总结: 最小可行绑定模式 ==
//
//   1. PYBIND11_MODULE(module_name, m) { ... }   — 定义模块入口
//   2. m.def("func", &cpp_func, py::arg("n")=0)  — 绑定函数 + 默认值
//   3. py::class_<T>(m, "Name").def(py::init<>()) — 绑定类
//   4. py::array_t<float> 输入输出               — NumPy 零拷贝交互
//   5. Lambda 包装                                — Python 化接口 + 输入校验
// =============================================================================

// 一个可以实际编译的最小示例，展示上述所有模式的组合
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

#include <cmath>
#include <cstring>
#include <string>

struct MyOptions {
    int n = 16;
    float alpha = 0.5F;
};

// "计算"函数：简单的滑动窗口平均
py::array_t<float> smooth(py::array_t<float> signal, float alpha) {
    auto buf = signal.request();
    if (buf.ndim != 1) throw std::runtime_error("signal must be 1-D");

    const float* src = static_cast<const float*>(buf.ptr);
    auto result = py::array_t<float>(buf.shape);
    float* dst = result.mutable_data();

    dst[0] = src[0];
    for (py::ssize_t i = 1; i < buf.size; ++i) {
        dst[i] = alpha * src[i] + (1 - alpha) * src[i - 1];
    }
    return result;
}

int total_frames(int num_samples, int frame_length, int frame_shift) {
    if (num_samples < frame_length) return 0;
    return (num_samples - frame_length) / frame_shift + 1;
}

PYBIND11_MODULE(ex5_walkthrough, m) {
    m.doc() = "示例5: 完整模式 — 类似 FBank bindings 的微型版本";

    // 便捷函数
    m.def("smooth", &smooth,
          py::arg("signal"),
          py::arg("alpha") = 0.5F,
          "Apply exponential moving average smoothing");

    // 工具函数
    m.def("total_frames", &total_frames,
          py::arg("num_samples"), py::arg("frame_length"), py::arg("frame_shift"),
          "Calculate number of frames");

    // 配置类
    py::class_<MyOptions>(m, "MyOptions")
        .def(py::init<>())
        .def_readwrite("n", &MyOptions::n)
        .def_readwrite("alpha", &MyOptions::alpha)
        .def("__repr__", [](const MyOptions& o) {
            return "<MyOptions n=" + std::to_string(o.n) +
                   " alpha=" + std::to_string(o.alpha) + ">";
        });
}
