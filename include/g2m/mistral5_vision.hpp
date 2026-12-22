// SPDX-License-Identifier: Apache-2.0
// Layer 3b: Backwards-compatible aliases forwarding to Layer-2 g2m_vision (vision_encoder.hpp).
#pragma once

#include "g2m/vision_encoder.hpp"

namespace g2m {

using M5ImageGridPlan = VisionImageGridPlan;
using M5DecodedImage = VisionDecodedImage;
using M5PreprocessedImage = VisionPreprocessedImage;
using M5VisionEncodeOutput = VisionEncodeOutput;
using Mistral5HpuVision = HpuVisionEncoder;

inline void m5_sha256(const void* data, size_t len, uint8_t out[32]) noexcept {
    vision_sha256(data, len, out);
}

inline std::string m5_sha256_hex(const uint8_t digest[32]) {
    return vision_sha256_hex(digest);
}

inline M5ImageGridPlan m5_plan_pixtral_grid(int width, int height, int max_n_token = 1024) {
    return plan_pixtral_grid(width, height, max_n_token);
}

inline bool m5_decode_image_data_uri(const std::string& url, std::vector<uint8_t>& raw_bytes,
                                     std::string& err, int& out_http_status, size_t max_bytes = 32u << 20) {
    return decode_image_data_uri(url, raw_bytes, err, out_http_status, max_bytes);
}

inline bool m5_decode_image_bytes(const uint8_t* data, size_t len, M5DecodedImage& out,
                                  std::string& err, int& out_http_status, bool* out_unsupported_format = nullptr) {
    return decode_image_bytes(data, len, out, err, out_http_status, out_unsupported_format);
}

inline bool m5_preprocess_pixtral_rgb(const M5DecodedImage& img, const uint8_t input_sha256[32],
                                      int max_n_token, M5PreprocessedImage& out,
                                      std::string& err, int& out_http_status) {
    return preprocess_pixtral_rgb(img, input_sha256, max_n_token, out, err, out_http_status);
}

}  // namespace g2m
