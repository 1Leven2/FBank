add_executable(bench_fbank bench_fbank.cpp)
target_link_libraries(bench_fbank PRIVATE fbank benchmark::benchmark_main)
