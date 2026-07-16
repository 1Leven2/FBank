// =============================================================================
// 音频文件I/O — 基于libsndfile的统一音频读取接口
// =============================================================================
//
// 支持格式: WAV, FLAC, OGG 等（取决于编译时libsndfile的可用性）
// 自动处理:
//   - 多声道→单声道混音 (取平均值)
//   - 整型采样→浮点归一化 ([-1, 1]区间)
// =============================================================================

#pragma once

#include <cstdint>
#include <vector>

namespace fbank {

// 便捷版: 返回归一化浮点采样，失败返回空数组
std::vector<float> read_audio(const char* path);

// 完整版: 同时返回采样率，失败返回0
int32_t read_audio(const char* path, std::vector<float>& samples);

}  // namespace fbank
