# pybind11 学习示例的构建配置
# 用法:
#   cd python/examples && mkdir -p build && cd build
#   cmake .. -Dpybind11_DIR=<fbank_build>/_deps/pybind11-build/cmake
#   cmake --build .
#
# 或者如果已在 FBank 项目中配置了 pybind11:
#   在根 CMakeLists.txt 中 FBANK_BUILD_PYTHON=ON 时自动构建

cmake_minimum_required(VERSION 3.16)
project(fbank_examples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 pybind11 (使用父项目已下载的，或独立下载)
if(NOT TARGET pybind11::module)
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.11.1
    )
    FetchContent_MakeAvailable(pybind11)
endif()

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# ---- 每个示例编译为独立的 .so 模块 ----
pybind11_add_module(ex1_basic 01_basic.cpp)
pybind11_add_module(ex2_numpy 02_numpy.cpp)
pybind11_add_module(ex3_class 03_class.cpp)
pybind11_add_module(ex4_kwargs 04_keyword_args.cpp)
pybind11_add_module(ex5_walkthrough 05_fbank_walkthrough.cpp)
