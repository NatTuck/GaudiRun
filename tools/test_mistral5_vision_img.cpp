// SPDX-License-Identifier: Apache-2.0
// L0 offline unit test for Mistral 5 Pixtral SHA-256, grid planner, SSRF URI guard,
// pure-C++ PNG/BMP/PPM decode, decompression-bomb rejection, and PIL-compatible BICUBIC preprocess.
#include "g2m/mistral5_vision.hpp"

#include <zlib.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace g2m;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void push_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t((x >> 24) & 0xffu));
    v.push_back(uint8_t((x >> 16) & 0xffu));
    v.push_back(uint8_t((x >> 8) & 0xffu));
    v.push_back(uint8_t(x & 0xffu));
}

void push_le32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t(x & 0xffu));
    v.push_back(uint8_t((x >> 8) & 0xffu));
    v.push_back(uint8_t((x >> 16) & 0xffu));
    v.push_back(uint8_t((x >> 24) & 0xffu));
}

void push_le16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(uint8_t(x & 0xffu));
    v.push_back(uint8_t((x >> 8) & 0xffu));
}

void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    push_be32(out, uint32_t(len));
    const size_t crc_start = out.size();
    out.insert(out.end(), reinterpret_cast<const uint8_t*>(type), reinterpret_cast<const uint8_t*>(type) + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    const uLong c = ::crc32(0L, out.data() + crc_start, uInt(4 + len));
    push_be32(out, uint32_t(c));
}

std::vector<uint8_t> make_test_png(uint32_t w, uint32_t h, uint8_t color_type, const std::vector<uint8_t>& pixels) {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, w);
    push_be32(ihdr, h);
    ihdr.push_back(8);           // bit depth
    ihdr.push_back(color_type);  // 2=RGB, 6=RGBA
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    if (!pixels.empty()) {
        const size_t bpp = (color_type == 6) ? 4u : 3u;
        std::vector<uint8_t> raw;
        raw.reserve(size_t(h) * (1u + size_t(w) * bpp));
        for (uint32_t y = 0; y < h; ++y) {
            raw.push_back(0);  // filter None
            raw.insert(raw.end(), pixels.begin() + ptrdiff_t(y * w * bpp),
                       pixels.begin() + ptrdiff_t((y + 1) * w * bpp));
        }
        uLongf zlen = ::compressBound(uLong(raw.size()));
        std::vector<uint8_t> zbuf(zlen);
        const int rc = ::compress(zbuf.data(), &zlen, raw.data(), uLong(raw.size()));
        check(rc == Z_OK, "zlib compress test PNG");
        zbuf.resize(zlen);
        append_png_chunk(png, "IDAT", zbuf.data(), zbuf.size());
    }
    append_png_chunk(png, "IEND", nullptr, 0);
    return png;
}

std::string b64_encode(const std::vector<uint8_t>& in) {
    static constexpr char kT[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t b0 = in[i];
        const uint32_t b1 = (i + 1 < in.size()) ? in[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < in.size()) ? in[i + 2] : 0u;
        const uint32_t n = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kT[(n >> 18) & 63]);
        out.push_back(kT[(n >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? kT[(n >> 6) & 63] : '=');
        out.push_back((i + 2 < in.size()) ? kT[n & 63] : '=');
    }
    return out;
}

}  // namespace

int main() {
    // 1. FIPS 180-4 SHA-256 known vectors
    {
        uint8_t d[32]{};
        m5_sha256("", 0, d);
        check(m5_sha256_hex(d) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "SHA-256 empty vector");
        m5_sha256("abc", 3, d);
        check(m5_sha256_hex(d) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "SHA-256 'abc' vector");
    }

    // 2. Pixtral grid planner (10 shapes / limits)
    {
        auto p1 = m5_plan_pixtral_grid(224, 224, 1024);
        check(p1.n_llm_h == 8 && p1.n_llm_w == 8 && p1.n_tokens == 72, "grid 224x224");
        auto p2 = m5_plan_pixtral_grid(546, 294, 1024);
        check(p2.n_llm_h == 11 && p2.n_llm_w == 20 && p2.n_tokens == 231, "grid 546x294");
        auto p3 = m5_plan_pixtral_grid(672, 336, 1024);
        check(p3.n_llm_h == 12 && p3.n_llm_w == 24 && p3.n_tokens == 300, "grid 672x336");
        auto p4 = m5_plan_pixtral_grid(896, 896, 1024);
        check(p4.n_llm_h == 31 && p4.n_llm_w == 31 && p4.n_tokens == 992, "grid 896x896 capped <= 1024");
        auto p5 = m5_plan_pixtral_grid(4000, 3000, 1024);
        check(p5.n_tokens <= 1024 && p5.n_llm_h <= 55 && p5.n_llm_w <= 55, "grid 4000x3000 capped");
        auto p6 = m5_plan_pixtral_grid(1, 1, 1024);
        check(p6.n_llm_h == 1 && p6.n_llm_w == 1 && p6.n_tokens == 2, "grid 1x1 min");
        auto p7 = m5_plan_pixtral_grid(1540, 1540, 3080);
        check(p7.n_llm_h == 55 && p7.n_llm_w == 55 && p7.n_tokens == 3080, "grid 1540x1540 full");
        auto p8 = m5_plan_pixtral_grid(1920, 1080, 512);
        check(p8.n_tokens <= 512 && p8.n_llm_w > p8.n_llm_h, "grid 1920x1080 cap 512");
        auto p9 = m5_plan_pixtral_grid(28, 1540, 1024);
        check(p9.n_tokens <= 1024 && p9.n_llm_w == 1 && p9.n_llm_h == 55, "grid tall strip");
        auto p10 = m5_plan_pixtral_grid(1540, 28, 1024);
        check(p10.n_tokens <= 1024 && p10.n_llm_h == 1 && p10.n_llm_w == 55, "grid wide strip");
    }

    // 3. SSRF URI guards
    {
        std::vector<uint8_t> raw;
        std::string err;
        int st = 0;
        check(!m5_decode_image_data_uri("file:///etc/passwd", raw, err, st) && st == 400, "reject file://");
        check(!m5_decode_image_data_uri("http://169.254.169.254/latest/meta-data", raw, err, st) && st == 400,
              "reject metadata http://");
        check(!m5_decode_image_data_uri("ftp://example.com/a.png", raw, err, st) && st == 400, "reject ftp://");
        check(!m5_decode_image_data_uri("data:text/html;base64,AAAA", raw, err, st) && st == 400, "reject non-image MIME");
        check(!m5_decode_image_data_uri("data:image/png,rawdata", raw, err, st) && st == 400, "reject non-base64");
        check(!m5_decode_image_data_uri("data:image/png;base64,***BAD***", raw, err, st) && st == 400, "reject bad b64");
    }

    // 4. PNG RGB & RGBA round-trip + data URI
    {
        std::vector<uint8_t> rgb = {255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30};
        auto png = make_test_png(2, 2, 2, rgb);
        std::string uri = "data:image/png;base64," + b64_encode(png);
        std::vector<uint8_t> raw;
        std::string err;
        int st = 0;
        check(m5_decode_image_data_uri(uri, raw, err, st), "valid data:image/png URI");
        M5DecodedImage img;
        check(m5_decode_image_bytes(raw.data(), raw.size(), img, err, st), "decode PNG RGB");
        check(img.width == 2 && img.height == 2 && img.rgb == rgb, "PNG RGB pixel exact");

        std::vector<uint8_t> rgba = {11, 22, 33, 128, 44, 55, 66, 255, 77, 88, 99, 0, 100, 110, 120, 200};
        auto png_a = make_test_png(2, 2, 6, rgba);
        M5DecodedImage img_a;
        check(m5_decode_image_bytes(png_a.data(), png_a.size(), img_a, err, st), "decode PNG RGBA");
        check(img_a.width == 2 && img_a.height == 2 && img_a.rgb.size() == 12 &&
                  img_a.rgb[0] == 11 && img_a.rgb[1] == 22 && img_a.rgb[2] == 33 &&
                  img_a.rgb[9] == 100 && img_a.rgb[10] == 110 && img_a.rgb[11] == 120,
              "PNG RGBA drops alpha matching PIL convert(RGB)");
    }

    // 5. Decompression-bomb PNG header rejection (8000 x 8000 = 64M > 32M)
    {
        auto bomb = make_test_png(8000, 8000, 2, {});
        M5DecodedImage img;
        std::string err;
        int st = 0;
        check(!m5_decode_image_bytes(bomb.data(), bomb.size(), img, err, st) && st == 400,
              "reject 64M-pixel PNG bomb before decode");
    }

    // 6. BMP 24-bit round-trip (bottom-up)
    {
        std::vector<uint8_t> bmp;
        const uint32_t row_stride = 8;  // 2*3=6 padded to 4B=8
        const uint32_t data_sz = row_stride * 2;
        bmp.push_back('B');
        bmp.push_back('M');
        push_le32(bmp, 54 + data_sz);
        push_le32(bmp, 0);
        push_le32(bmp, 54);
        push_le32(bmp, 40);
        push_le32(bmp, 2);
        push_le32(bmp, 2);
        push_le16(bmp, 1);
        push_le16(bmp, 24);
        push_le32(bmp, 0);
        push_le32(bmp, data_sz);
        push_le32(bmp, 0);
        push_le32(bmp, 0);
        push_le32(bmp, 0);
        push_le32(bmp, 0);
        // Bottom row (y=1): (1,2,3), (4,5,6) in BGR
        bmp.insert(bmp.end(), {3, 2, 1, 6, 5, 4, 0, 0});
        // Top row (y=0): (10,20,30), (40,50,60) in BGR
        bmp.insert(bmp.end(), {30, 20, 10, 60, 50, 40, 0, 0});
        M5DecodedImage img;
        std::string err;
        int st = 0;
        check(m5_decode_image_bytes(bmp.data(), bmp.size(), img, err, st), "decode BMP 24-bit");
        check(img.width == 2 && img.height == 2 &&
                  img.rgb[0] == 10 && img.rgb[1] == 20 && img.rgb[2] == 30 &&
                  img.rgb[6] == 1 && img.rgb[7] == 2 && img.rgb[8] == 3,
              "BMP 24-bit pixel exact");
    }

    // 7. PPM P6 round-trip
    {
        const std::string hdr = "P6\n2 1\n255\n";
        std::vector<uint8_t> ppm(hdr.begin(), hdr.end());
        ppm.insert(ppm.end(), {12, 34, 56, 78, 90, 123});
        M5DecodedImage img;
        std::string err;
        int st = 0;
        check(m5_decode_image_bytes(ppm.data(), ppm.size(), img, err, st), "decode PPM P6");
        check(img.width == 2 && img.height == 1 && img.rgb[0] == 12 && img.rgb[5] == 123, "PPM P6 pixel exact");
    }

    // 8. Preprocess shapes + RoPE sanity
    {
        M5DecodedImage img;
        img.width = 56;
        img.height = 56;
        img.rgb.resize(56 * 56 * 3, 128);
        uint8_t sha[32]{};
        m5_sha256(img.rgb.data(), img.rgb.size(), sha);
        M5PreprocessedImage prep;
        std::string err;
        int st = 0;
        check(m5_preprocess_pixtral_rgb(img, sha, 1024, prep, err, st), "preprocess 56x56");
        check(prep.n_vit == 16 && prep.n_pad == 128, "preprocess n_vit=16 n_pad=128");
        check(prep.patches_bf16.size() == 128u * 640u, "patches_bf16 size");
        check(prep.cos_f32.size() == 128u * 64u && prep.sin_f32.size() == 128u * 64u, "cos/sin size");
        // Row 0 is (h=0, w=0): cos=1, sin=0 everywhere
        bool r0_ok = true;
        for (int k = 0; k < 64; ++k) {
            if (std::fabs(prep.cos_f32[k] - 1.0f) > 1e-6f || std::fabs(prep.sin_f32[k]) > 1e-6f) r0_ok = false;
        }
        check(r0_ok, "RoPE row 0 cos=1 sin=0");
        // Cols 588..639 of row 0 must be zero-padded
        bool pad_ok = true;
        for (int k = 588; k < 640; ++k) {
            if (prep.patches_bf16[k] != 0u) pad_ok = false;
        }
        check(pad_ok, "patchify K=588..639 zero pad");
    }

    if (g_fail) {
        std::fprintf(stderr, "[test_mistral5_vision_img] %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_mistral5_vision_img: all checks passed.\n");
    return 0;
}
