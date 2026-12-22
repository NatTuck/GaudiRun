// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic dual-backend VisionPipeline (Direct-SCAL HPU ViT + CPU Sidecar fallback + SHA-256 LRU).
#include "g2m/vision_encoder.hpp"

#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace g2m {

bool parse_hpu_vision_arg(const std::string& ep, const std::string& default_bundle_path, std::string& out_bundle) {
    std::string lo = ep;
    for (char& c : lo) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "hpu") {
        out_bundle = default_bundle_path;
        return true;
    }
    if (lo.rfind("hpu://", 0) == 0) {
        out_bundle = ep.substr(6);
        if (out_bundle.empty()) {
            out_bundle = default_bundle_path;
        }
        return true;
    }
    return false;
}

bool is_http_vision_url(const std::string& url) {
    std::string lo;
    lo.reserve(8);
    for (size_t i = 0; i < url.size() && i < 8; ++i) {
        lo.push_back(char(std::tolower(static_cast<unsigned char>(url[i]))));
    }
    return lo.rfind("http://", 0) == 0 || lo.rfind("https://", 0) == 0;
}

VisionPipeline::~VisionPipeline() {
    begin_shutdown();
}

void VisionPipeline::init_hpu(Device& dev, Stream& stream, DirectRuntime& rt,
                              const std::string& bundle_path,
                              const std::string& mme_desc_dir,
                              const std::string& tpc_obj_dir,
                              const std::string& fallback_endpoint,
                              int timeout_ms,
                              uint64_t hidden_dim,
                              std::function<void()> on_job_enqueued,
                              size_t lru_cache_bytes) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(bundle_path, ec)) {
        throw std::runtime_error("g2m_vision: HPU vision bundle not found: '" + bundle_path + "'");
    }
    hpu_ = std::make_unique<HpuVisionEncoder>(dev, stream, rt, bundle_path, mme_desc_dir, tpc_obj_dir, lru_cache_bytes);
    fallback_endpoint_ = fallback_endpoint;
    timeout_ms_ = (timeout_ms > 0) ? timeout_ms : 180000;
    on_job_enqueued_ = std::move(on_job_enqueued);
    client_ = std::make_shared<VisionSidecarClient>(std::string{}, fallback_endpoint, timeout_ms, hidden_dim);
    client_->set_local_image_encoder(
        [this](const std::vector<VisionImageReqSpec>& specs,
               std::vector<VisionEncodedSpan>& out_spans,
               std::string& err, int& out_http_status,
               std::string& used_endpoint, bool& allow_sidecar_fallback) {
            return encode_images(specs, out_spans, err, out_http_status, used_endpoint, allow_sidecar_fallback);
        },
        "hpu-direct-scal");
    backend_name_ = "hpu";
}

void VisionPipeline::init_sidecar(const std::string& primary_endpoint,
                                  const std::string& fallback_endpoint,
                                  int timeout_ms,
                                  uint64_t hidden_dim) {
    hpu_.reset();
    fallback_endpoint_ = fallback_endpoint;
    on_job_enqueued_ = nullptr;
    client_ = std::make_shared<VisionSidecarClient>(primary_endpoint, fallback_endpoint, timeout_ms, hidden_dim);
    backend_name_ = client_->enabled() ? "sidecar" : "none";
}

void VisionPipeline::init_local_hook(const std::string& fallback_endpoint,
                                     int timeout_ms,
                                     uint64_t hidden_dim,
                                     VisionSidecarClient::LocalImageEncoderFn fn,
                                     const std::string& backend_label,
                                     const std::string& endpoint_label) {
    hpu_.reset();
    fallback_endpoint_ = fallback_endpoint;
    on_job_enqueued_ = nullptr;
    client_ = std::make_shared<VisionSidecarClient>(std::string{}, fallback_endpoint, timeout_ms, hidden_dim);
    client_->set_local_image_encoder(std::move(fn), endpoint_label);
    backend_name_ = backend_label;
}

bool VisionPipeline::encode_images(const std::vector<VisionImageReqSpec>& specs,
                                   std::vector<VisionEncodedSpan>& out_spans,
                                   std::string& err, int& out_http_status,
                                   std::string& used_endpoint, bool& allow_sidecar_fallback) {
    out_spans.clear();
    allow_sidecar_fallback = false;
    used_endpoint = "hpu-direct-scal";
    if (!hpu_ || !client_) {
        err = "HPU vision encoder is not initialized";
        out_http_status = 500;
        return false;
    }
    const bool has_fb = !fallback_endpoint_.empty();
    std::vector<std::string> created_paths;
    auto cleanup_partial = [&]() {
        if (!created_paths.empty()) client_->release_spans("", created_paths);
        out_spans.clear();
    };
    out_spans.reserve(specs.size());
    for (const auto& spec : specs) {
        if (is_http_vision_url(spec.url)) {
            cleanup_partial();
            if (has_fb) {
                allow_sidecar_fallback = true;
                err = "remote URL routed to fallback vision sidecar";
                out_http_status = 502;
            } else {
                err = "SSRF/URL policy: HPU vision accepts base64 data:image/ URIs; configure --vision-fallback-endpoint for remote URLs";
                out_http_status = 400;
            }
            return false;
        }
        std::vector<uint8_t> raw_bytes;
        if (!decode_image_data_uri(spec.url, raw_bytes, err, out_http_status)) {
            cleanup_partial();
            return false;
        }
        uint8_t in_sha[32]{};
        vision_sha256(raw_bytes.data(), raw_bytes.size(), in_sha);
        const int max_tok = (spec.max_n_token > 0) ? spec.max_n_token : 1024;
        VisionEncodeOutput out;
        if (!hpu_->lookup_cache(in_sha, max_tok, out)) {
            VisionDecodedImage dec;
            bool unsupported_fmt = false;
            if (!decode_image_bytes(raw_bytes.data(), raw_bytes.size(), dec, err, out_http_status, &unsupported_fmt)) {
                cleanup_partial();
                if (unsupported_fmt && has_fb) allow_sidecar_fallback = true;
                return false;
            }
            VisionPreprocessedImage prep;
            if (!preprocess_pixtral_rgb(dec, in_sha, max_tok, prep, err, out_http_status)) {
                cleanup_partial();
                if (has_fb && err.find("4096") != std::string::npos) allow_sidecar_fallback = true;
                return false;
            }
            auto job = std::make_shared<HpuJob>();
            job->prep = std::move(prep);
            std::future<VisionEncodeOutput> fut = job->prom.get_future();
            {
                std::lock_guard<std::mutex> lk(vis_mu_);
                if (shutting_down_) {
                    cleanup_partial();
                    err = "Server is shutting down";
                    out_http_status = 503;
                    return false;
                }
                vis_q_.push_back(job);
            }
            // Invoke wakeup callback strictly outside vis_mu_ (acyclic lock order).
            if (on_job_enqueued_) on_job_enqueued_();
            if (fut.wait_for(std::chrono::milliseconds(timeout_ms_)) != std::future_status::ready) {
                job->cancelled.store(true, std::memory_order_release);
                cleanup_partial();
                err = "HPU vision encode timed out after " + std::to_string(timeout_ms_) + " ms";
                out_http_status = 504;
                if (has_fb) allow_sidecar_fallback = true;
                return false;
            }
            try {
                out = fut.get();
            } catch (const std::exception& e) {
                cleanup_partial();
                err = std::string("HPU vision encode failed: ") + e.what();
                out_http_status = 500;
                return false;
            }
            hpu_->insert_cache(in_sha, max_tok, out);
        }
        const size_t n_bytes = out.span_bf16.size() * 2u;
        std::string shm_path;
        if (!client_->materialize_raw_span(out.span_bf16.data(), n_bytes, shm_path, err)) {
            cleanup_partial();
            out_http_status = 500;
            return false;
        }
        created_paths.push_back(shm_path);
        VisionEncodedSpan sp;
        sp.n_tokens = int32_t(out.plan.n_tokens);
        sp.n_bytes = uint64_t(n_bytes);
        std::memcpy(sp.sha256, out.span_sha256, 32u);
        sp.sha256_hex = out.span_sha256_hex;
        sp.shm_path = std::move(shm_path);
        sp.cache_hit = out.cache_hit;
        out_spans.push_back(std::move(sp));
    }
    return true;
}

void VisionPipeline::drain_hpu_jobs() {
    if (!hpu_) return;
    for (;;) {
        std::shared_ptr<HpuJob> vj;
        {
            std::lock_guard<std::mutex> lk(vis_mu_);
            if (vis_q_.empty()) break;
            vj = std::move(vis_q_.front());
            vis_q_.pop_front();
        }
        if (vj->cancelled.load(std::memory_order_acquire)) {
            vj->prom.set_exception(std::make_exception_ptr(std::runtime_error("vision job cancelled")));
            continue;
        }
        try {
            VisionEncodeOutput vout;
            hpu_->encode_preprocessed_hpu(vj->prep, vout);
            vj->prom.set_value(std::move(vout));
        } catch (...) {
            vj->prom.set_exception(std::current_exception());
        }
    }
}

void VisionPipeline::begin_shutdown() {
    std::deque<std::shared_ptr<HpuJob>> local_vis;
    {
        std::lock_guard<std::mutex> lk(vis_mu_);
        shutting_down_ = true;
        local_vis.swap(vis_q_);
    }
    for (auto& vj : local_vis) {
        vj->cancelled.store(true, std::memory_order_release);
        try {
            vj->prom.set_exception(std::make_exception_ptr(std::runtime_error("Server is shutting down")));
        } catch (...) {
        }
    }
}

}  // namespace g2m
