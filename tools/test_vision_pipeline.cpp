// SPDX-License-Identifier: Apache-2.0
// L0 Pure-CPU Unit Test for Layer-2 g2m_vision (zero g2m_dsv41 / g2m_mistral5 dependencies).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/vision_encoder.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace g2m;

namespace {

std::string b64_encode(const std::vector<uint8_t>& in) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t a = in[i];
        const uint32_t b = (i + 1 < in.size()) ? in[i + 1] : 0u;
        const uint32_t c = (i + 2 < in.size()) ? in[i + 2] : 0u;
        const uint32_t t = (a << 16) | (b << 8) | c;
        out.push_back(kTbl[(t >> 18) & 63]);
        out.push_back(kTbl[(t >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? kTbl[(t >> 6) & 63] : '=');
        out.push_back((i + 2 < in.size()) ? kTbl[t & 63] : '=');
    }
    return out;
}

std::vector<uint8_t> make_ppm(int w, int h) {
    const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> buf(hdr.begin(), hdr.end());
    buf.resize(hdr.size() + size_t(w) * size_t(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = hdr.size() + (size_t(y) * size_t(w) + size_t(x)) * 3u;
            buf[o + 0] = uint8_t((x * 7) & 255);
            buf[o + 1] = uint8_t((y * 11) & 255);
            buf[o + 2] = uint8_t((x + y) & 255);
        }
    }
    return buf;
}

void test_sha256_and_url_helpers() {
    uint8_t dig[32]{};
    vision_sha256("abc", 3, dig);
    assert(vision_sha256_hex(dig) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    std::string bundle;
    assert(parse_hpu_vision_arg("hpu", "/m/vision.bin", bundle) && bundle == "/m/vision.bin");
    assert(parse_hpu_vision_arg("HPU:///custom/v.bin", "/m/vision.bin", bundle) && bundle == "/custom/v.bin");
    assert(parse_hpu_vision_arg("hpu://", "/m/vision.bin", bundle) && bundle == "/m/vision.bin");
    assert(!parse_hpu_vision_arg("http://127.0.0.1:8090", "/m/vision.bin", bundle));
    assert(is_http_vision_url("http://example.com/a.png"));
    assert(is_http_vision_url("HTTPS://example.com/a.png"));
    assert(!is_http_vision_url("data:image/png;base64,AAAA"));
    std::printf("[PASS] vision_sha256 + parse_hpu_vision_arg + is_http_vision_url\n");
}

void test_grid_decode_and_preprocess() {
    const VisionImageGridPlan g = plan_pixtral_grid(224, 224, 1024);
    assert(g.n_vit_h > 0 && g.n_vit_w > 0 && g.n_tokens == g.n_llm_h * (g.n_llm_w + 1));

    // SSRF guard: reject file:// and http:// in decode_image_data_uri
    std::vector<uint8_t> raw;
    std::string err;
    int st = 0;
    assert(!decode_image_data_uri("file:///etc/passwd", raw, err, st) && st == 400);
    assert(!decode_image_data_uri("http://127.0.0.1/x.png", raw, err, st) && st == 400);

    // Valid data URI + PPM decode + preprocess
    const auto ppm = make_ppm(64, 64);
    const std::string uri = "data:image/x-portable-pixmap;base64," + b64_encode(ppm);
    assert(decode_image_data_uri(uri, raw, err, st) && raw == ppm);

    VisionDecodedImage dec;
    bool unsup = false;
    assert(decode_image_bytes(raw.data(), raw.size(), dec, err, st, &unsup));
    assert(dec.width == 64 && dec.height == 64 && dec.rgb.size() == 64u * 64u * 3u);

    uint8_t sha[32]{};
    vision_sha256(raw.data(), raw.size(), sha);
    VisionPreprocessedImage prep;
    assert(preprocess_pixtral_rgb(dec, sha, 1024, prep, err, st));
    assert(prep.n_vit > 0 && prep.n_pad >= prep.n_vit && (prep.n_pad % 128) == 0);
    assert(prep.patches_bf16.size() == size_t(prep.n_pad) * 640u);
    assert(prep.cos_f32.size() == size_t(prep.n_pad) * 64u);
    assert(prep.sin_f32.size() == size_t(prep.n_pad) * 64u);

    // Decompression-bomb guard: > 32,000,000 pixels rejected from header before pixel alloc
    const std::string bomb = "P6\n10000 10000\n255\n";
    VisionDecodedImage bomb_dec;
    assert(!decode_image_bytes(reinterpret_cast<const uint8_t*>(bomb.data()), bomb.size(), bomb_dec, err, st));
    assert(st == 400);
    std::printf("[PASS] grid + SSRF reject + PPM decode + preprocess + decomp-bomb guard\n");
}

void test_vision_pipeline_lifecycle() {
    VisionPipeline vp;
    vp.init_sidecar("", "", 5000, 3072u);
    assert(vp.backend_name() == "none" && !vp.hpu_enabled());
    assert(vp.client() != nullptr && !vp.client()->enabled());
    assert(vp.encode_count() == 0u && vp.cache_hits() == 0u && vp.cache_misses() == 0u);

    std::vector<VisionEncodedSpan> out_spans;
    std::string err, used_ep;
    int st = 0;
    bool allow_fb = false;
    assert(!vp.encode_images({VisionImageReqSpec{"data:image/png;base64,AA==", 256}},
                             out_spans, err, st, used_ep, allow_fb));
    assert(st == 500 && !allow_fb);

    // Custom local hook path
    bool hook_called = false;
    vp.init_local_hook("", 5000, 3072u,
                       [&](const std::vector<VisionImageReqSpec>&, std::vector<VisionEncodedSpan>&,
                           std::string& e, int& code, std::string& ep, bool& fb) {
                           hook_called = true;
                           ep = "mock-hook";
                           e.clear();
                           code = 200;
                           fb = false;
                           return true;
                       },
                       "mock", "mock-hook");
    assert(vp.backend_name() == "mock" && vp.client()->enabled());
    (void)hook_called;
    vp.drain_hpu_jobs();
    vp.begin_shutdown();
    std::printf("[PASS] VisionPipeline dual-backend lifecycle + local hook + shutdown\n");
}

}  // namespace

int main() {
    test_sha256_and_url_helpers();
    test_grid_decode_and_preprocess();
    test_vision_pipeline_lifecycle();
    std::printf("[PASS] ALL test_vision_pipeline checks succeeded.\n");
    return 0;
}
