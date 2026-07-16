// =============================================================================
//  示例2: NumPy 数组交互 — 零拷贝传递数据
// =============================================================================
// 核心概念: py::array_t<T> 直接读取/写入 NumPy 数组
//           buf.request() 获取内存描述符
//           .mutable_data() 获取可写指针
// =============================================================================

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

// 2.1 接收 NumPy 数组，返回标量: 计算数组元素之和
float sum_array(py::array_t<float> arr) {
    auto buf = arr.request();    // 获取数组元信息 (shape, strides, ptr)
    const float* ptr = static_cast<const float*>(buf.ptr);

    float total = 0.0F;
    for (py::ssize_t i = 0; i < buf.size; ++i) {
        total += ptr[i];
    }
    return total;
}

// 2.2 返回 NumPy 数组: 手动分配 + memcpy
py::array_t<float> double_array(py::array_t<float> arr) {
    auto buf = arr.request();
    const float* src = static_cast<const float*>(buf.ptr);

    // 创建同shape的新数组
    py::array_t<float> result(buf.shape);
    float* dst = result.mutable_data();
    for (py::ssize_t i = 0; i < buf.size; ++i) {
        dst[i] = src[i] * 2.0F;
    }
    return result;
}

// 2.3 接收1-D数组 + 返回2-D数组: 类似 FBank compute() 的模式
py::array_t<float> reshape_to_2d(py::array_t<float> arr, int cols) {
    auto buf = arr.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("Must be 1-D array");
    }

    py::ssize_t rows = buf.size / cols;
    auto result = py::array_t<float>(std::vector<py::ssize_t>{rows, cols});
    float* dst = result.mutable_data();
    const float* src = static_cast<const float*>(buf.ptr);
    for (py::ssize_t i = 0; i < buf.size; ++i) {
        dst[i] = src[i];
    }
    return result;
}

PYBIND11_MODULE(ex2_numpy, m) {
    m.doc() = "示例2: NumPy 数组交互";

    // 注意: py::arg() 可以给参数命名，但数组类型不需要
    m.def("sum_array", &sum_array, "Sum all elements of a float32 array");

    m.def("double_array", &double_array, "Return a new array with each element doubled");

    m.def("reshape_to_2d", &reshape_to_2d,
          py::arg("arr"),   // 参数名 (出现在 help() 中)
          py::arg("cols"),  // Python 侧可写为 reshape_to_2d(arr, cols=8)
          "Reshape 1-D array to [rows, cols]");
}
