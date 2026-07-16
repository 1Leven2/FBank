cmake_minimum_required(VERSION 3.16)
project(FBank VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FBANK_BUILD_TESTS "Build unit tests" ON)
option(FBANK_BUILD_BENCHMARKS "Build benchmarks" ON)
option(FBANK_BUILD_CLI "Build CLI tool" ON)
option(FBANK_BUILD_PYTHON "Build Python bindings" OFF)
option(FBANK_USE_OPENMP "Enable OpenMP parallelism" ON)

# ---- Dependencies ----
include(FetchContent)

# libsndfile
find_package(SndFile QUIET)
if(NOT SndFile_FOUND)
  find_library(SNDFILE_LIBRARY sndfile)
  find_path(SNDFILE_INCLUDE_DIR sndfile.h)
  if(SNDFILE_LIBRARY AND SNDFILE_INCLUDE_DIR)
    add_library(sndfile::sndfile UNKNOWN IMPORTED)
    set_target_properties(sndfile::sndfile PROPERTIES
      IMPORTED_LOCATION "${SNDFILE_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${SNDFILE_INCLUDE_DIR}")
    set(SndFile_FOUND TRUE)
  endif()
endif()

if(NOT SndFile_FOUND)
  message(WARNING "libsndfile not found — AudioReader disabled. Install: apt install libsndfile1-dev")
endif()

# ---- Core Library ----
add_library(fbank STATIC
  src/fbank.cpp
  src/audio_reader.cpp
  src/pre_emphasis.cpp
  src/framing.cpp
  src/window.cpp
  src/fft.cpp
  src/mel_filter.cpp
  src/log_compression.cpp
  third_party/kiss_fft.c
  third_party/kiss_fftr.c
)

target_include_directories(fbank
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

if(SndFile_FOUND)
  target_link_libraries(fbank PRIVATE sndfile::sndfile)
  target_compile_definitions(fbank PUBLIC FBANK_HAS_AUDIO_READER=1)
endif()

if(FBANK_USE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(fbank PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

# AVX2 + FMA support
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
check_cxx_compiler_flag("-mfma" COMPILER_SUPPORTS_FMA)
if(COMPILER_SUPPORTS_AVX2 AND COMPILER_SUPPORTS_FMA)
  target_compile_options(fbank PRIVATE -mavx2 -mfma)
endif()

# ---- CLI ----
if(FBANK_BUILD_CLI)
  add_subdirectory(cli)
endif()

# ---- Tests ----
if(FBANK_BUILD_TESTS)
  enable_testing()
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
  )
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)
  add_subdirectory(tests)
endif()

# ---- Benchmarks ----
if(FBANK_BUILD_BENCHMARKS)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.8.3
  )
  FetchContent_MakeAvailable(benchmark)
  add_subdirectory(benchmark)
endif()

# ---- Python bindings ----
if(FBANK_BUILD_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
  add_subdirectory(python)
endif()

# ---- Install ----
include(GNUInstallDirs)
install(TARGETS fbank
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/fbank DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
