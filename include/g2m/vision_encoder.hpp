// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic dual-backend Vision Encoder & Pipeline (Direct-SCAL HPU ViT + CPU Sidecar fallback + SHA-256 LRU).
#pragma once

#include "g2m/vision_client.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace g2m {

class Device;
class Stream;
class DirectRuntime;

struct VisionImageGridPlan {
    int n_llm_h = 0;
    int n_llm_w = 0;
    int best_height = 0;
    int best_width = 0;
    int n_vit_h = 0;
    int n_vit_w = 0;
    int n_tokens = 0;  // n_llm_h * (n_llm_w + 1)
};

struct VisionDecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // width * height * 3
};

struct VisionPreprocessedImage {
    VisionImageGridPlan plan{};
    int n_vit = 0;        // n_vit_h * n_vit_w
    int n_pad = 0;        // 128 if n_vit<=128 else ceil(n_vit/256)*256
    std::vector<uint16_t> patches_bf16;  // [n_pad, 640] BF16 (cols 588..639 & rows >= n_vit zero-padded)
    std::vector<float> cos_f32;          // [n_pad, 64] F32
    std::vector<float> sin_f32;          // [n_pad, 64] F32
    uint8_t input_sha256[32]{};
};

struct VisionEncodeOutput {
    VisionImageGridPlan plan{};
    std::vector<uint16_t> span_bf16;  // [plan.n_tokens * 3072] BF16
    uint8_t span_sha256[32]{};
    std::string span_sha256_hex;
    bool cache_hit = false;
    double hpu_ms = 0.0;
};

// Pure-C++ FIPS 180-4 SHA-256 + lowercase hex formatting.
void vision_sha256(const void* data, size_t len, uint8_t out[32]) noexcept;
std::string vision_sha256_hex(const uint8_t digest[32]);

// Exact Pixtral grid planner.
VisionImageGridPlan plan_pixtral_grid(int width, int height, int max_n_token = 1024);

// Decode data:image/...;base64,... URI (rejects file://, ftp://, http(s):// SSRF with http_status=400).
bool decode_image_data_uri(const std::string& url, std::vector<uint8_t>& raw_bytes,
                           std::string& err, int& out_http_status, size_t max_bytes = 32u << 20);

// Pure-C++ image decoder: PNG (zlib), baseline JPEG (SOF0), uncompressed 24/32-bit BMP, PPM/PGM (P6/P5).
// Enforces 32,000,000-pixel decompression-bomb guard from header BEFORE pixel decode.
bool decode_image_bytes(const uint8_t* data, size_t len, VisionDecodedImage& out,
                        std::string& err, int& out_http_status, bool* out_unsupported_format = nullptr);

// Separable PIL-compatible BICUBIC resize + CLIP normalize + 14x14 patchify (K=640) + axial 2D RoPE.
// Rejects n_vit > 4096 (out_http_status=400).
bool preprocess_pixtral_rgb(const VisionDecodedImage& img, const uint8_t input_sha256[32],
                            int max_n_token, VisionPreprocessedImage& out,
                            std::string& err, int& out_http_status);

// Parse "hpu" or "hpu:///path/to/bundle.bin" vision endpoint syntax.
bool parse_hpu_vision_arg(const std::string& ep, const std::string& default_bundle_path, std::string& out_bundle);

// Check if URL starts with http:// or https:// (case-insensitive).
bool is_http_vision_url(const std::string& url);

class HpuVisionEncoder {
public:
    static constexpr uint32_t kNumLayers = 30;
    static constexpr uint32_t kDim = 2048;
    static constexpr uint32_t kHeads = 16;
    static constexpr uint32_t kHeadDim = 128;
    static constexpr uint32_t kInterDim = 6144;
    static constexpr uint32_t kLlmDim = 3072;
    static constexpr uint32_t kMaxVitTokens = 4096;
    static constexpr uint32_t kMaxLlmTokens = 1024;

    HpuVisionEncoder(Device& dev, Stream& stream, DirectRuntime& rt,
                     const std::string& bundle_path,
                     const std::string& mme_desc_dir,
                     const std::string& tpc_obj_dir = "",
                     size_t lru_cache_bytes = 1024ull << 20);
    ~HpuVisionEncoder();
    HpuVisionEncoder(const HpuVisionEncoder&) = delete;
    HpuVisionEncoder& operator=(const HpuVisionEncoder&) = delete;

    // Thread-safe host SHA-256 LRU cache lookup/insert (safe on HTTP worker threads).
    bool lookup_cache(const uint8_t input_sha256[32], int max_n_token, VisionEncodeOutput& out);
    void insert_cache(const uint8_t input_sha256[32], int max_n_token, const VisionEncodeOutput& val);

    // MUST be called ONLY on the single owner thread of DirectRuntime.
    void encode_preprocessed_hpu(const VisionPreprocessedImage& prep, VisionEncodeOutput& out);

    // Single-threaded convenience helper (decode + preprocess + cache + HPU).
    bool encode_image_bytes(const uint8_t* data, size_t len, int max_n_token,
                            VisionEncodeOutput& out, std::string& err, int& out_http_status);

    uint64_t weights_bytes() const noexcept;
    uint64_t scratch_bytes() const noexcept;
    uint64_t encode_count() const noexcept;
    uint64_t cache_hits() const noexcept;
    uint64_t cache_misses() const noexcept;
    double last_encode_ms() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Layer-2 dual-backend VisionService/Pipeline unifying Direct-SCAL HPU ViT (primary)
// with optional remote VisionSidecarClient fallback + thread-safe SHA-256 LRU cache.
// Lock discipline: vis_mu_ ONLY guards vis_q_ and shutting_down_; on_job_enqueued_() is
// invoked strictly AFTER releasing vis_mu_.
class VisionPipeline {
public:
    VisionPipeline() = default;
    ~VisionPipeline();
    VisionPipeline(const VisionPipeline&) = delete;
    VisionPipeline& operator=(const VisionPipeline&) = delete;

    void init_hpu(Device& dev, Stream& stream, DirectRuntime& rt,
                  const std::string& bundle_path,
                  const std::string& mme_desc_dir,
                  const std::string& tpc_obj_dir,
                  const std::string& fallback_endpoint,
                  int timeout_ms,
                  uint64_t hidden_dim,
                  std::function<void()> on_job_enqueued,
                  size_t lru_cache_bytes = 1024ull << 20);

    void init_sidecar(const std::string& primary_endpoint,
                      const std::string& fallback_endpoint,
                      int timeout_ms,
                      uint64_t hidden_dim);

    // Install a custom local encoder callback (used e.g. by DP router delegating over Unix socket).
    void init_local_hook(const std::string& fallback_endpoint,
                         int timeout_ms,
                         uint64_t hidden_dim,
                         VisionSidecarClient::LocalImageEncoderFn fn,
                         const std::string& backend_label,
                         const std::string& endpoint_label = "hpu-direct-scal");

    // Thread-safe image encoding entrypoint (runs decode/preprocess/LRU on HTTP thread,
    // dispatches HPU forward to owner thread via vis_q_ + promise/future).
    bool encode_images(const std::vector<VisionImageReqSpec>& specs,
                       std::vector<VisionEncodedSpan>& out_spans,
                       std::string& err, int& out_http_status,
                       std::string& used_endpoint, bool& allow_sidecar_fallback);

    // MUST be called ONLY on the single owner thread of DirectRuntime.
    void drain_hpu_jobs();

    // Abort all queued HPU vision jobs and prevent new enqueues (safe on shutdown).
    void begin_shutdown();

    std::shared_ptr<VisionSidecarClient> client() const noexcept { return client_; }
    const std::string& backend_name() const noexcept { return backend_name_; }
    bool hpu_enabled() const noexcept { return hpu_ != nullptr; }
    uint64_t weights_bytes() const noexcept { return hpu_ ? hpu_->weights_bytes() : 0ull; }
    uint64_t scratch_bytes() const noexcept { return hpu_ ? hpu_->scratch_bytes() : 0ull; }
    uint64_t encode_count() const noexcept { return hpu_ ? hpu_->encode_count() : 0ull; }
    uint64_t cache_hits() const noexcept { return hpu_ ? hpu_->cache_hits() : 0ull; }
    uint64_t cache_misses() const noexcept { return hpu_ ? hpu_->cache_misses() : 0ull; }
    double last_encode_ms() const noexcept { return hpu_ ? hpu_->last_encode_ms() : 0.0; }

private:
    struct HpuJob {
        VisionPreprocessedImage prep;
        std::promise<VisionEncodeOutput> prom;
        std::atomic<bool> cancelled{false};
    };

    std::unique_ptr<HpuVisionEncoder> hpu_;
    std::shared_ptr<VisionSidecarClient> client_;
    std::string backend_name_ = "none";
    std::string fallback_endpoint_;
    int timeout_ms_ = 180000;
    std::function<void()> on_job_enqueued_;

    std::mutex vis_mu_;
    std::deque<std::shared_ptr<HpuJob>> vis_q_;
    bool shutting_down_ = false;
};

}  // namespace g2m
