// =============================================================================
//  示例1: 最基础的 pybind11 — 绑定自由函数
// =============================================================================
// 编译: cd python/examples && mkdir -p build && cd build
//       cmake .. && cmake --build .
// 运行: PYTHONPATH=build python3 -c "import ex1_basic; ..."
//
// 核心概念: PYBIND11_MODULE 定义模块, m.def() 绑定函数
// =============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;

// 1.1 最简单的: C++ 函数直接用
int add(int a, int b) { return a + b; }

// 1.2 重载函数: 需要显式指定签名
int add3(int a, int b, int c) { return a + b + c; }

// 1.3 返回 STL 容器: pybind11 自动转换 list <-> vector
#include <vector>
std::vector<int> range(int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) v[i] = i;
    return v;
}

// 1.4 接收字符串: 自动转换 str <-> std::string
#include <string>
std::string greet(const std::string& name) {
    return "Hello, " + name + "!";
}

PYBIND11_MODULE(ex1_basic, m) {
    m.doc() = "示例1: 基础函数绑定";

    // def("Python中的名字", &C++函数, "文档字符串")
    m.def("add", &add, "Return a + b");

    // 重载函数需要 cast 到具体的函数指针类型
    m.def("add3", &add3, "Return a + b + c");

    m.def("range", &range, "Return list [0, 1, ..., n-1]");

    m.def("greet", &greet, "Return a greeting string");
}
