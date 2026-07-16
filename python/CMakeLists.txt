# pybind11 — 从 Python 调用 C++ FBank 流水线

# 查找/下载 pybind11
include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.11.1
)
FetchContent_MakeAvailable(pybind11)

pybind11_add_module(_fbank bindings.cpp)
target_link_libraries(_fbank PRIVATE fbank)
target_compile_definitions(_fbank PRIVATE VERSION_INFO="0.1.0")
