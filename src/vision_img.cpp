// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic image decoding, Pixtral grid planning, BICUBIC preprocess & SHA-256.
// PIL-compatible separable BICUBIC resize, CLIP normalize, K=640 patchify & 2D axial RoPE.
#include "g2m/vision_encoder.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace g2m {
namespace {

constexpr uint64_t kMaxImagePixels = 32000000ull;
constexpr int kPixtralPatch = 14;
constexpr int kPixtralMerge = 2;
constexpr int kPixtralCell = kPixtralPatch * kPixtralMerge;  // 28
constexpr int kPixtralMaxSize = 1540;
constexpr int kPixtralMaxCells = kPixtralMaxSize / kPixtralCell;  // 55
constexpr int kPixtralPatchK = 3 * kPixtralPatch * kPixtralPatch;  // 588
constexpr int kPixtralPatchKPad = 640;
constexpr int kPixtralHeadDim = 128;
constexpr int kPixtralRopeHalf = kPixtralHeadDim / 2;  // 64
constexpr double kPixtralRopeTheta = 10000.0;
constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline uint16_t read_be16(const uint8_t* p) noexcept {
    return uint16_t((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline uint16_t read_le16(const uint8_t* p) noexcept {
    return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint8_t clamp_u8_i(int v) noexcept {
    return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline uint8_t clamp_u8_f(float v) noexcept {
    const int iv = int(std::lrintf(v));
    return clamp_u8_i(iv);
}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

void sha256_compress(uint32_t h[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = read_be32(block + i * 4);
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

// ---------------------------------------------------------------------------
// PNG decoder (zlib inflate, 8/16-bit, color types 0/2/3/4/6, filters 0-4, Adam7)
// ---------------------------------------------------------------------------

inline uint8_t paeth_pred(int a, int b, int c) noexcept {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return uint8_t(a);
    if (pb <= pc) return uint8_t(b);
    return uint8_t(c);
}

bool png_unfilter_pass(uint8_t* raw, size_t pass_w, size_t pass_h, size_t bpp, std::vector<uint8_t>& out_rows) {
    if (pass_w == 0 || pass_h == 0) {
        out_rows.clear();
        return true;
    }
    const size_t stride = pass_w * bpp;
    out_rows.assign(pass_h * stride, 0);
    for (size_t y = 0; y < pass_h; ++y) {
        const uint8_t ft = raw[y * (1 + stride)];
        const uint8_t* src = raw + y * (1 + stride) + 1;
        uint8_t* dst = out_rows.data() + y * stride;
        const uint8_t* prev = (y > 0) ? (out_rows.data() + (y - 1) * stride) : nullptr;
        switch (ft) {
            case 0:
                std::memcpy(dst, src, stride);
                break;
            case 1:
                for (size_t i = 0; i < stride; ++i) {
                    const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0;
                    dst[i] = uint8_t(src[i] + a);
                }
                break;
            case 2:
                for (size_t i = 0; i < stride; ++i) {
                    const uint8_t b = prev ? prev[i] : 0;
                    dst[i] = uint8_t(src[i] + b);
                }
                break;
            case 3:
                for (size_t i = 0; i < stride; ++i) {
                    const int a = (i >= bpp) ? int(dst[i - bpp]) : 0;
                    const int b = prev ? int(prev[i]) : 0;
                    dst[i] = uint8_t(int(src[i]) + ((a + b) >> 1));
                }
                break;
            case 4:
                for (size_t i = 0; i < stride; ++i) {
                    const int a = (i >= bpp) ? int(dst[i - bpp]) : 0;
                    const int b = prev ? int(prev[i]) : 0;
                    const int c = (prev && i >= bpp) ? int(prev[i - bpp]) : 0;
                    dst[i] = uint8_t(int(src[i]) + int(paeth_pred(a, b, c)));
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool decode_png(const uint8_t* data, size_t len, VisionDecodedImage& out, std::string& err, int& http_status) {
    if (len < 33) {
        err = "PNG truncated";
        http_status = 400;
        return false;
    }
    size_t pos = 8;
    bool got_ihdr = false;
    bool got_iend = false;
    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, compression = 0, filter_m = 0, interlace = 0;
    std::vector<uint8_t> plte;
    std::vector<uint8_t> idat;

    while (pos + 12 <= len) {
        const uint32_t clen = read_be32(data + pos);
        const uint8_t* ctype = data + pos + 4;
        if (pos + 12 + size_t(clen) > len) {
            err = "PNG chunk exceeds buffer";
            http_status = 400;
            return false;
        }
        const uint8_t* cdata = data + pos + 8;
        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (clen != 13 || got_ihdr) {
                err = "invalid PNG IHDR";
                http_status = 400;
                return false;
            }
            w = read_be32(cdata);
            h = read_be32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            compression = cdata[10];
            filter_m = cdata[11];
            interlace = cdata[12];
            got_ihdr = true;
            if (w == 0 || h == 0 || uint64_t(w) * uint64_t(h) > kMaxImagePixels) {
                err = "PNG dimensions invalid or exceed 32M pixel limit";
                http_status = 400;
                return false;
            }
            if (compression != 0 || filter_m != 0 || interlace > 1) {
                err = "unsupported PNG compression/filter/interlace mode";
                http_status = 400;
                return false;
            }
            if ((bit_depth != 8 && bit_depth != 16) ||
                (color_type != 0 && color_type != 2 && color_type != 3 && color_type != 4 && color_type != 6)) {
                err = "unsupported PNG bit depth or color type";
                http_status = 400;
                return false;
            }
            if (color_type == 3 && bit_depth != 8) {
                err = "unsupported paletted PNG bit depth";
                http_status = 400;
                return false;
            }
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            if (clen == 0 || (clen % 3) != 0 || clen > 768) {
                err = "invalid PNG PLTE";
                http_status = 400;
                return false;
            }
            plte.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            if (idat.size() + size_t(clen) > (128u << 20)) {
                err = "PNG IDAT exceeds safety cap";
                http_status = 400;
                return false;
            }
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            got_iend = true;
            break;
        }
        pos += 12 + size_t(clen);
    }

    if (!got_ihdr || !got_iend || idat.empty()) {
        err = "PNG missing IHDR/IDAT/IEND";
        http_status = 400;
        return false;
    }
    if (color_type == 3 && plte.empty()) {
        err = "paletted PNG missing PLTE";
        http_status = 400;
        return false;
    }

    size_t channels = 0;
    if (color_type == 0) channels = 1;
    else if (color_type == 2) channels = 3;
    else if (color_type == 3) channels = 1;
    else if (color_type == 4) channels = 2;
    else if (color_type == 6) channels = 4;
    const size_t bps = (bit_depth == 16) ? 2u : 1u;
    const size_t bpp = channels * bps;

    constexpr int kA7X0[7] = {0, 4, 0, 2, 0, 1, 0};
    constexpr int kA7Y0[7] = {0, 0, 4, 0, 2, 0, 1};
    constexpr int kA7DX[7] = {8, 8, 4, 4, 2, 2, 1};
    constexpr int kA7DY[7] = {8, 8, 8, 4, 4, 2, 2};

    size_t expected_raw = 0;
    if (interlace == 0) {
        expected_raw = size_t(h) * (1u + size_t(w) * bpp);
    } else {
        for (int p = 0; p < 7; ++p) {
            const size_t pw = (int(w) > kA7X0[p]) ? (size_t(w - 1 - kA7X0[p]) / size_t(kA7DX[p]) + 1u) : 0u;
            const size_t ph = (int(h) > kA7Y0[p]) ? (size_t(h - 1 - kA7Y0[p]) / size_t(kA7DY[p]) + 1u) : 0u;
            if (pw > 0 && ph > 0) expected_raw += ph * (1u + pw * bpp);
        }
    }
    if (expected_raw > (256u << 20)) {
        err = "PNG decoded buffer exceeds 256 MiB safety cap";
        http_status = 400;
        return false;
    }

    std::vector<uint8_t> raw(expected_raw);
    z_stream zs{};
    if (::inflateInit(&zs) != Z_OK) {
        err = "PNG inflateInit failed";
        http_status = 500;
        return false;
    }
    zs.next_in = const_cast<Bytef*>(idat.data());
    zs.avail_in = uInt(idat.size());
    zs.next_out = raw.data();
    zs.avail_out = uInt(raw.size());
    const int irc = ::inflate(&zs, Z_FINISH);
    ::inflateEnd(&zs);
    if (irc != Z_STREAM_END || zs.total_out != expected_raw) {
        err = "PNG inflate failed or size mismatch";
        http_status = 400;
        return false;
    }

    out.width = int(w);
    out.height = int(h);
    out.rgb.assign(size_t(w) * size_t(h) * 3u, 0);

    auto write_px = [&](uint32_t x, uint32_t y, const uint8_t* p) {
        uint8_t* d = out.rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3u;
        if (color_type == 0) {
            const uint8_t g = p[0];  // high byte for 16-bit big-endian
            d[0] = g; d[1] = g; d[2] = g;
        } else if (color_type == 2) {
            d[0] = p[0]; d[1] = p[bps]; d[2] = p[2 * bps];
        } else if (color_type == 3) {
            const size_t idx = size_t(p[0]) * 3u;
            if (idx + 2 < plte.size()) {
                d[0] = plte[idx]; d[1] = plte[idx + 1]; d[2] = plte[idx + 2];
            }
        } else if (color_type == 4) {
            const uint8_t g = p[0];
            d[0] = g; d[1] = g; d[2] = g;
        } else if (color_type == 6) {
            d[0] = p[0]; d[1] = p[bps]; d[2] = p[2 * bps];
        }
    };

    if (interlace == 0) {
        std::vector<uint8_t> rows;
        if (!png_unfilter_pass(raw.data(), w, h, bpp, rows)) {
            err = "PNG invalid filter byte";
            http_status = 400;
            return false;
        }
        const size_t stride = size_t(w) * bpp;
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* row = rows.data() + size_t(y) * stride;
            for (uint32_t x = 0; x < w; ++x) write_px(x, y, row + size_t(x) * bpp);
        }
    } else {
        size_t off = 0;
        std::vector<uint8_t> rows;
        for (int p = 0; p < 7; ++p) {
            const size_t pw = (int(w) > kA7X0[p]) ? (size_t(w - 1 - kA7X0[p]) / size_t(kA7DX[p]) + 1u) : 0u;
            const size_t ph = (int(h) > kA7Y0[p]) ? (size_t(h - 1 - kA7Y0[p]) / size_t(kA7DY[p]) + 1u) : 0u;
            if (pw == 0 || ph == 0) continue;
            if (!png_unfilter_pass(raw.data() + off, pw, ph, bpp, rows)) {
                err = "PNG Adam7 invalid filter byte";
                http_status = 400;
                return false;
            }
            const size_t stride = pw * bpp;
            for (size_t py = 0; py < ph; ++py) {
                const uint8_t* row = rows.data() + py * stride;
                const uint32_t y = uint32_t(kA7Y0[p] + int(py) * kA7DY[p]);
                for (size_t px = 0; px < pw; ++px) {
                    const uint32_t x = uint32_t(kA7X0[p] + int(px) * kA7DX[p]);
                    write_px(x, y, row + px * bpp);
                }
            }
            off += ph * (1u + stride);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Baseline sequential JPEG (SOF0, ITU-T T.81) decoder
// ---------------------------------------------------------------------------

struct JpegHuff {
    bool valid = false;
    uint16_t mincode[17]{};
    uint16_t maxcode[17]{};
    int valptr[17]{};
    uint8_t vals[256]{};
};

struct JpegComp {
    uint8_t id = 0;
    uint8_t h = 1;
    uint8_t v = 1;
    uint8_t qid = 0;
    uint8_t dc_id = 0;
    uint8_t ac_id = 0;
    int dc_pred = 0;
    int w_blocks = 0;
    int h_blocks = 0;
    std::vector<uint8_t> pixels;
};

constexpr uint8_t kJpegZigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

struct JpegBitReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;
    uint32_t buf = 0;
    int bits = 0;
    bool hit_marker = false;

    void reset_stream() noexcept {
        buf = 0;
        bits = 0;
        hit_marker = false;
    }

    bool fill(int need) noexcept {
        while (bits < need) {
            if (pos >= len) {
                // Zero-pad trailing bits cleanly near EOF
                buf <<= 8;
                bits += 8;
                continue;
            }
            uint8_t b = data[pos++];
            if (b == 0xffu) {
                if (pos >= len) {
                    hit_marker = true;
                    return false;
                }
                const uint8_t nb = data[pos++];
                if (nb == 0x00u) {
                    // Byte-stuffed literal 0xFF
                } else {
                    pos -= 2;
                    hit_marker = true;
                    buf <<= 8;
                    bits += 8;
                    continue;
                }
            }
            buf = (buf << 8) | uint32_t(b);
            bits += 8;
        }
        return true;
    }

    int get_bits(int n) noexcept {
        if (n <= 0 || n > 16) return 0;
        if (!fill(n) || bits < n) {
            bits = 0;
            return 0;
        }
        bits -= n;
        return int((buf >> bits) & ((1u << n) - 1u));
    }

    int decode_huff(const JpegHuff& ht) noexcept {
        int code = 0;
        for (int len_b = 1; len_b <= 16; ++len_b) {
            if (!fill(1) || bits <= 0) return -1;
            bits -= 1;
            code = (code << 1) | int((buf >> bits) & 1u);
            if (ht.maxcode[len_b] != 0xffffu && code <= int(ht.maxcode[len_b])) {
                const int idx = ht.valptr[len_b] + (code - int(ht.mincode[len_b]));
                if (idx >= 0 && idx < 256) return int(ht.vals[idx]);
                return -1;
            }
        }
        return -1;
    }
};

void jpeg_idct_8x8(const float coeff[64], uint8_t* dst, int stride) noexcept {
    static const auto cos_tbl = []() {
        std::array<std::array<float, 8>, 8> tbl{};
        constexpr double kPi = 3.14159265358979323846;
        for (int u = 0; u < 8; ++u) {
            const double alpha = (u == 0) ? (1.0 / std::sqrt(2.0)) : 1.0;
            for (int x = 0; x < 8; ++x) {
                tbl[size_t(u)][size_t(x)] = float(0.5 * alpha * std::cos(((2.0 * x + 1.0) * u * kPi) / 16.0));
            }
        }
        return tbl;
    }();
    float tmp[64];
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            for (int u = 0; u < 8; ++u) s += coeff[y * 8 + u] * cos_tbl[u][x];
            tmp[y * 8 + x] = s;
        }
    }
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            for (int v = 0; v < 8; ++v) s += tmp[v * 8 + x] * cos_tbl[v][y];
            dst[y * stride + x] = clamp_u8_f(s + 128.0f);
        }
    }
}

bool decode_jpeg(const uint8_t* data, size_t len, VisionDecodedImage& out,
                 std::string& err, int& http_status, bool* out_unsupported) {
    if (len < 4 || data[0] != 0xff || data[1] != 0xd8) {
        err = "JPEG invalid SOI";
        http_status = 400;
        return false;
    }
    float qtbl[4][64]{};
    bool qvalid[4]{};
    JpegHuff dc_ht[4]{}, ac_ht[4]{};
    int w = 0, h = 0, ncomp = 0;
    int max_h = 1, max_v = 1;
    int restart_interval = 0;
    JpegComp comps[4]{};
    bool got_sof = false;

    size_t pos = 2;
    while (pos < len) {
        if (data[pos] != 0xff) {
            ++pos;
            continue;
        }
        while (pos < len && data[pos] == 0xff) ++pos;
        if (pos >= len) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xd9) break;  // EOI
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (pos + 2 > len) {
            err = "JPEG truncated marker";
            http_status = 400;
            return false;
        }
        const uint16_t mlen = read_be16(data + pos);
        if (mlen < 2 || pos + mlen > len) {
            err = "JPEG invalid marker length";
            http_status = 400;
            return false;
        }
        const uint8_t* mdata = data + pos + 2;
        const size_t dlen = size_t(mlen - 2);
        pos += mlen;

        if (marker == 0xdb) {  // DQT
            size_t off = 0;
            while (off < dlen) {
                const uint8_t pq_tq = mdata[off++];
                const int pq = (pq_tq >> 4) & 0xf;
                const int tq = pq_tq & 0xf;
                if (tq >= 4 || (pq != 0 && pq != 1)) {
                    err = "JPEG invalid DQT";
                    http_status = 400;
                    return false;
                }
                const size_t need = (pq == 0) ? 64u : 128u;
                if (off + need > dlen) {
                    err = "JPEG truncated DQT";
                    http_status = 400;
                    return false;
                }
                for (int i = 0; i < 64; ++i) {
                    qtbl[tq][i] = (pq == 0) ? float(mdata[off + i]) : float(read_be16(mdata + off + i * 2));
                }
                qvalid[tq] = true;
                off += need;
            }
        } else if (marker == 0xc4) {  // DHT
            size_t off = 0;
            while (off < dlen) {
                if (off + 17 > dlen) {
                    err = "JPEG truncated DHT";
                    http_status = 400;
                    return false;
                }
                const uint8_t tc_th = mdata[off++];
                const int tc = (tc_th >> 4) & 0xf;
                const int th = tc_th & 0xf;
                if (th >= 4 || (tc != 0 && tc != 1)) {
                    err = "JPEG invalid DHT";
                    http_status = 400;
                    return false;
                }
                JpegHuff& ht = (tc == 0) ? dc_ht[th] : ac_ht[th];
                uint8_t counts[17]{};
                int total = 0;
                for (int i = 1; i <= 16; ++i) {
                    counts[i] = mdata[off++];
                    total += counts[i];
                }
                if (total > 256 || off + size_t(total) > dlen) {
                    err = "JPEG invalid DHT counts";
                    http_status = 400;
                    return false;
                }
                std::memcpy(ht.vals, mdata + off, size_t(total));
                off += size_t(total);
                int code = 0;
                int vp = 0;
                for (int i = 1; i <= 16; ++i) {
                    if (counts[i] == 0) {
                        ht.maxcode[i] = 0xffffu;
                    } else {
                        ht.valptr[i] = vp;
                        ht.mincode[i] = uint16_t(code);
                        ht.maxcode[i] = uint16_t(code + counts[i] - 1);
                        vp += counts[i];
                        code += counts[i];
                    }
                    code <<= 1;
                }
                ht.valid = true;
            }
        } else if (marker == 0xdd) {  // DRI
            if (dlen == 2) restart_interval = int(read_be16(mdata));
        } else if (marker == 0xc0) {  // SOF0 baseline
            if (dlen < 6) {
                err = "JPEG truncated SOF0";
                http_status = 400;
                return false;
            }
            const int prec = mdata[0];
            h = int(read_be16(mdata + 1));
            w = int(read_be16(mdata + 3));
            ncomp = mdata[5];
            if (w <= 0 || h <= 0 || uint64_t(w) * uint64_t(h) > kMaxImagePixels) {
                err = "JPEG dimensions invalid or exceed 32M pixel limit";
                http_status = 400;
                return false;
            }
            if (prec != 8 || (ncomp != 1 && ncomp != 3)) {
                if (out_unsupported) *out_unsupported = true;
                err = "JPEG unsupported precision/components (only 8-bit gray/YCbCr supported)";
                http_status = 400;
                return false;
            }
            if (dlen < size_t(6 + ncomp * 3)) {
                err = "JPEG truncated SOF0 components";
                http_status = 400;
                return false;
            }
            max_h = 1;
            max_v = 1;
            for (int c = 0; c < ncomp; ++c) {
                comps[c].id = mdata[6 + c * 3];
                const uint8_t hv = mdata[7 + c * 3];
                comps[c].h = uint8_t((hv >> 4) & 0xf);
                comps[c].v = uint8_t(hv & 0xf);
                comps[c].qid = mdata[8 + c * 3];
                if (comps[c].h == 0 || comps[c].v == 0 || comps[c].h > 4 || comps[c].v > 4 || comps[c].qid >= 4) {
                    err = "JPEG invalid SOF0 sampling factor";
                    http_status = 400;
                    return false;
                }
                max_h = std::max(max_h, int(comps[c].h));
                max_v = std::max(max_v, int(comps[c].v));
            }
            got_sof = true;
        } else if (marker == 0xc1 || marker == 0xc2 || marker == 0xc3 || (marker >= 0xc5 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc)) {
            if (out_unsupported) *out_unsupported = true;
            err = "JPEG progressive/extended/arithmetic mode not supported by pure-C++ decoder";
            http_status = 400;
            return false;
        } else if (marker == 0xda) {  // SOS
            if (!got_sof || dlen < 1) {
                err = "JPEG SOS before SOF0";
                http_status = 400;
                return false;
            }
            const int ns = mdata[0];
            if (ns != ncomp || dlen < size_t(1 + ns * 2 + 3)) {
                if (out_unsupported) *out_unsupported = true;
                err = "JPEG multi-scan SOS unsupported";
                http_status = 400;
                return false;
            }
            bool seen_comp[4]{};
            for (int i = 0; i < ns; ++i) {
                const uint8_t cid = mdata[1 + i * 2];
                const uint8_t td_ta = mdata[2 + i * 2];
                int ci = -1;
                for (int c = 0; c < ncomp; ++c) {
                    if (comps[c].id == cid) { ci = c; break; }
                }
                if (ci < 0) {
                    err = "JPEG SOS unknown component id";
                    http_status = 400;
                    return false;
                }
                if (seen_comp[ci]) {
                    err = "JPEG SOS duplicate component id";
                    http_status = 400;
                    return false;
                }
                seen_comp[ci] = true;
                comps[ci].dc_id = uint8_t((td_ta >> 4) & 0xf);
                comps[ci].ac_id = uint8_t(td_ta & 0xf);
                if (comps[ci].dc_id >= 4 || comps[ci].ac_id >= 4 ||
                    !dc_ht[comps[ci].dc_id].valid || !ac_ht[comps[ci].ac_id].valid || !qvalid[comps[ci].qid]) {
                    err = "JPEG missing Huffman/quantization table";
                    http_status = 400;
                    return false;
                }
            }
            const int mcu_w = max_h * 8;
            const int mcu_h = max_v * 8;
            const int mcus_x = (w + mcu_w - 1) / mcu_w;
            const int mcus_y = (h + mcu_h - 1) / mcu_h;
            for (int c = 0; c < ncomp; ++c) {
                comps[c].w_blocks = mcus_x * int(comps[c].h);
                comps[c].h_blocks = mcus_y * int(comps[c].v);
                comps[c].pixels.assign(size_t(comps[c].w_blocks * 8) * size_t(comps[c].h_blocks * 8), 0);
                comps[c].dc_pred = 0;
            }

            JpegBitReader br{data, len, pos};
            int mcu_count = 0;
            for (int my = 0; my < mcus_y; ++my) {
                for (int mx = 0; mx < mcus_x; ++mx) {
                    if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                        for (int c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
                        // Skip RSTm marker
                        while (br.pos + 1 < br.len && !(br.data[br.pos] == 0xff && br.data[br.pos + 1] >= 0xd0 && br.data[br.pos + 1] <= 0xd7)) {
                            ++br.pos;
                        }
                        if (br.pos + 1 < br.len) br.pos += 2;
                        br.reset_stream();
                    }
                    for (int c = 0; c < ncomp; ++c) {
                        auto& cp = comps[c];
                        const auto& dht_dc = dc_ht[cp.dc_id];
                        const auto& dht_ac = ac_ht[cp.ac_id];
                        const float* qt = qtbl[cp.qid];
                        const int stride = cp.w_blocks * 8;
                        for (int bv = 0; bv < int(cp.v); ++bv) {
                            for (int bh = 0; bh < int(cp.h); ++bh) {
                                float coeff[64]{};
                                const int s_dc = br.decode_huff(dht_dc);
                                if (s_dc < 0 || s_dc > 11) {
                                    err = "JPEG invalid DC Huffman symbol";
                                    http_status = 400;
                                    return false;
                                }
                                int dc_diff = 0;
                                if (s_dc > 0) {
                                    const int bits_v = br.get_bits(s_dc);
                                    dc_diff = (bits_v < (1 << (s_dc - 1))) ? (bits_v - (1 << s_dc) + 1) : bits_v;
                                }
                                cp.dc_pred += dc_diff;
                                coeff[0] = float(cp.dc_pred) * qt[0];
                                int k = 1;
                                while (k < 64) {
                                    const int rs = br.decode_huff(dht_ac);
                                    if (rs < 0) {
                                        err = "JPEG invalid AC Huffman symbol";
                                        http_status = 400;
                                        return false;
                                    }
                                    if (rs == 0x00) break;  // EOB
                                    const int run = (rs >> 4) & 0xf;
                                    const int sz = rs & 0xf;
                                    if (rs == 0xf0) {
                                        k += 16;
                                        continue;
                                    }
                                    k += run;
                                    if (k >= 64) break;
                                    int ac_v = 0;
                                    if (sz > 0) {
                                        const int bits_v = br.get_bits(sz);
                                        ac_v = (bits_v < (1 << (sz - 1))) ? (bits_v - (1 << sz) + 1) : bits_v;
                                    }
                                    coeff[kJpegZigzag[k]] = float(ac_v) * qt[k];
                                    ++k;
                                }
                                uint8_t* dst = cp.pixels.data() +
                                               size_t((my * int(cp.v) + bv) * 8) * size_t(stride) +
                                               size_t((mx * int(cp.h) + bh) * 8);
                                jpeg_idct_8x8(coeff, dst, stride);
                            }
                        }
                    }
                    ++mcu_count;
                }
            }

            out.width = w;
            out.height = h;
            out.rgb.assign(size_t(w) * size_t(h) * 3u, 0);
            if (ncomp == 1) {
                const int sw = comps[0].w_blocks * 8;
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const uint8_t g = comps[0].pixels[size_t(y) * size_t(sw) + size_t(x)];
                        uint8_t* d = out.rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3u;
                        d[0] = g; d[1] = g; d[2] = g;
                    }
                }
            } else {
                const int sy = comps[0].w_blocks * 8;
                const int scb = comps[1].w_blocks * 8;
                const int scr = comps[2].w_blocks * 8;
                const bool y_full_res = (int(comps[0].h) == max_h && int(comps[0].v) == max_v);
                const float hx0 = float(comps[0].h) / float(max_h);
                const float vy0 = float(comps[0].v) / float(max_v);
                const float hx1 = float(comps[1].h) / float(max_h);
                const float vy1 = float(comps[1].v) / float(max_v);
                const float hx2 = float(comps[2].h) / float(max_h);
                const float vy2 = float(comps[2].v) / float(max_v);
                const int c0w = comps[0].w_blocks * 8;
                const int c0h = comps[0].h_blocks * 8;
                const int c1w = comps[1].w_blocks * 8;
                const int c1h = comps[1].h_blocks * 8;
                const int c2w = comps[2].w_blocks * 8;
                const int c2h = comps[2].h_blocks * 8;
                auto sample_bilin = [](const uint8_t* plane, int pw, int ph, int stride, float fx, float fy) -> float {
                    fx = std::clamp(fx, 0.0f, float(pw - 1));
                    fy = std::clamp(fy, 0.0f, float(ph - 1));
                    const int x0 = int(fx);
                    const int y0 = int(fy);
                    const int x1 = std::min(x0 + 1, pw - 1);
                    const int y1 = std::min(y0 + 1, ph - 1);
                    const float dx = fx - float(x0);
                    const float dy = fy - float(y0);
                    const float v00 = plane[size_t(y0) * size_t(stride) + size_t(x0)];
                    const float v01 = plane[size_t(y0) * size_t(stride) + size_t(x1)];
                    const float v10 = plane[size_t(y1) * size_t(stride) + size_t(x0)];
                    const float v11 = plane[size_t(y1) * size_t(stride) + size_t(x1)];
                    return (v00 * (1.0f - dx) + v01 * dx) * (1.0f - dy) +
                           (v10 * (1.0f - dx) + v11 * dx) * dy;
                };
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const float Y = y_full_res
                            ? float(comps[0].pixels[size_t(y) * size_t(sy) + size_t(x)])
                            : sample_bilin(comps[0].pixels.data(), c0w, c0h, sy,
                                           (float(x) + 0.5f) * hx0 - 0.5f,
                                           (float(y) + 0.5f) * vy0 - 0.5f);
                        const float Cb = sample_bilin(comps[1].pixels.data(), c1w, c1h, scb,
                                                      (float(x) + 0.5f) * hx1 - 0.5f,
                                                      (float(y) + 0.5f) * vy1 - 0.5f) - 128.0f;
                        const float Cr = sample_bilin(comps[2].pixels.data(), c2w, c2h, scr,
                                                      (float(x) + 0.5f) * hx2 - 0.5f,
                                                      (float(y) + 0.5f) * vy2 - 0.5f) - 128.0f;
                        uint8_t* d = out.rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3u;
                        d[0] = clamp_u8_f(Y + 1.402f * Cr);
                        d[1] = clamp_u8_f(Y - 0.344136f * Cb - 0.714136f * Cr);
                        d[2] = clamp_u8_f(Y + 1.772f * Cb);
                    }
                }
            }
            return true;
        }
    }
    err = "JPEG missing SOS scan";
    http_status = 400;
    return false;
}

// ---------------------------------------------------------------------------
// BMP (uncompressed 24/32-bit BI_RGB) & PPM/PGM (P6/P5) decoders
// ---------------------------------------------------------------------------

bool decode_bmp(const uint8_t* data, size_t len, VisionDecodedImage& out, std::string& err, int& http_status) {
    if (len < 54) {
        err = "BMP truncated";
        http_status = 400;
        return false;
    }
    const uint32_t pix_off = read_le32(data + 10);
    const uint32_t dib_sz = read_le32(data + 14);
    if (dib_sz < 40) {
        err = "unsupported BMP header";
        http_status = 400;
        return false;
    }
    const int32_t w = int32_t(read_le32(data + 18));
    const int32_t h_raw = int32_t(read_le32(data + 22));
    if (h_raw == std::numeric_limits<int32_t>::min()) {
        err = "BMP dimensions invalid";
        http_status = 400;
        return false;
    }
    const uint16_t bpp = read_le16(data + 28);
    const uint32_t comp = read_le32(data + 30);
    const bool top_down = (h_raw < 0);
    const int32_t h = top_down ? -h_raw : h_raw;
    if (w <= 0 || h <= 0 || uint64_t(w) * uint64_t(h) > kMaxImagePixels) {
        err = "BMP dimensions invalid or exceed 32M pixel limit";
        http_status = 400;
        return false;
    }
    if ((bpp != 24 && bpp != 32) || comp != 0) {
        err = "BMP only supports uncompressed 24/32-bit BI_RGB";
        http_status = 400;
        return false;
    }
    const size_t bytes_px = size_t(bpp / 8);
    const size_t row_stride = ((size_t(w) * bytes_px + 3u) / 4u) * 4u;
    if (size_t(pix_off) + row_stride * size_t(h) > len) {
        err = "BMP pixel data truncated";
        http_status = 400;
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.assign(size_t(w) * size_t(h) * 3u, 0);
    for (int y = 0; y < h; ++y) {
        const int sy = top_down ? y : (h - 1 - y);
        const uint8_t* src = data + size_t(pix_off) + size_t(sy) * row_stride;
        uint8_t* dst = out.rgb.data() + size_t(y) * size_t(w) * 3u;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[size_t(x) * bytes_px + 2];
            dst[x * 3 + 1] = src[size_t(x) * bytes_px + 1];
            dst[x * 3 + 2] = src[size_t(x) * bytes_px + 0];
        }
    }
    return true;
}

bool decode_pnm(const uint8_t* data, size_t len, VisionDecodedImage& out, std::string& err, int& http_status) {
    if (len < 9 || data[0] != 'P' || (data[1] != '5' && data[1] != '6')) {
        err = "invalid PNM magic";
        http_status = 400;
        return false;
    }
    const bool is_rgb = (data[1] == '6');
    size_t pos = 2;
    auto next_tok = [&](std::string& tok) -> bool {
        tok.clear();
        while (pos < len) {
            const uint8_t c = data[pos];
            if (c == '#') {
                while (pos < len && data[pos] != '\n') ++pos;
                continue;
            }
            if (std::isspace(c)) { ++pos; continue; }
            break;
        }
        while (pos < len && !std::isspace(data[pos]) && data[pos] != '#') {
            tok.push_back(char(data[pos++]));
        }
        return !tok.empty();
    };
    std::string tw, th, tm;
    if (!next_tok(tw) || !next_tok(th) || !next_tok(tm)) {
        err = "PNM truncated header";
        http_status = 400;
        return false;
    }
    if (pos < len && std::isspace(data[pos])) ++pos;
    const int w = std::atoi(tw.c_str());
    const int h = std::atoi(th.c_str());
    const int maxv = std::atoi(tm.c_str());
    if (w <= 0 || h <= 0 || maxv != 255 || uint64_t(w) * uint64_t(h) > kMaxImagePixels) {
        err = "PNM invalid header or exceeds 32M pixel limit";
        http_status = 400;
        return false;
    }
    const size_t need = size_t(w) * size_t(h) * (is_rgb ? 3u : 1u);
    if (pos + need > len) {
        err = "PNM pixel data truncated";
        http_status = 400;
        return false;
    }
    out.width = w;
    out.height = h;
    if (is_rgb) {
        out.rgb.assign(data + pos, data + pos + need);
    } else {
        out.rgb.resize(size_t(w) * size_t(h) * 3u);
        for (size_t i = 0; i < need; ++i) {
            const uint8_t g = data[pos + i];
            out.rgb[i * 3 + 0] = g;
            out.rgb[i * 3 + 1] = g;
            out.rgb[i * 3 + 2] = g;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// PIL-compatible separable BICUBIC resize (Keys a=-0.5 + downscale antialias)
// ---------------------------------------------------------------------------

inline double bicubic_kernel(double x) noexcept {
    if (x < 0.0) x = -x;
    if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

struct ResampleTap {
    int start = 0;
    std::vector<float> weights;
};

std::vector<ResampleTap> build_bicubic_taps(int in_size, int out_size) {
    const double scale = double(in_size) / double(out_size);
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    std::vector<ResampleTap> taps;
    taps.resize(size_t(out_size));
    for (int ox = 0; ox < out_size; ++ox) {
        const double center = (double(ox) + 0.5) * scale;
        int xmin = std::max(0, int(std::floor(center - support + 0.5)));
        int xmax = std::min(in_size, int(std::floor(center + support + 0.5)));
        if (xmax <= xmin) {
            xmin = std::clamp(int(std::floor(center)), 0, in_size - 1);
            xmax = xmin + 1;
        }
        ResampleTap t;
        t.start = xmin;
        t.weights.resize(size_t(xmax - xmin));
        double sum = 0.0;
        for (int ix = xmin; ix < xmax; ++ix) {
            const double w = bicubic_kernel((double(ix) + 0.5 - center) / fscale);
            t.weights[size_t(ix - xmin)] = float(w);
            sum += w;
        }
        if (sum != 0.0) {
            const float inv = float(1.0 / sum);
            for (float& w : t.weights) w *= inv;
        }
        taps[size_t(ox)] = std::move(t);
    }
    return taps;
}

std::vector<uint8_t> resize_rgb_bicubic_pil(const VisionDecodedImage& src, int dst_w, int dst_h) {
    if (src.width == dst_w && src.height == dst_h) return src.rgb;
    const auto xtaps = build_bicubic_taps(src.width, dst_w);
    const auto ytaps = build_bicubic_taps(src.height, dst_h);

    // Horizontal pass (uint8 -> float32 [src.height, dst_w, 3])
    std::vector<float> tmp(size_t(src.height) * size_t(dst_w) * 3u);
    for (int y = 0; y < src.height; ++y) {
        const uint8_t* sr = src.rgb.data() + size_t(y) * size_t(src.width) * 3u;
        float* dr = tmp.data() + size_t(y) * size_t(dst_w) * 3u;
        for (int x = 0; x < dst_w; ++x) {
            const auto& tp = xtaps[size_t(x)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (size_t k = 0; k < tp.weights.size(); ++k) {
                const uint8_t* px = sr + size_t(tp.start + int(k)) * 3u;
                const float w = tp.weights[k];
                r += w * float(px[0]);
                g += w * float(px[1]);
                b += w * float(px[2]);
            }
            dr[x * 3 + 0] = r;
            dr[x * 3 + 1] = g;
            dr[x * 3 + 2] = b;
        }
    }
    // Vertical pass (float32 -> clamped uint8 [dst_h, dst_w, 3])
    std::vector<uint8_t> dst(size_t(dst_h) * size_t(dst_w) * 3u);
    for (int y = 0; y < dst_h; ++y) {
        const auto& tp = ytaps[size_t(y)];
        uint8_t* dr = dst.data() + size_t(y) * size_t(dst_w) * 3u;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (size_t k = 0; k < tp.weights.size(); ++k) {
                const float* px = tmp.data() + (size_t(tp.start + int(k)) * size_t(dst_w) + size_t(x)) * 3u;
                const float w = tp.weights[k];
                r += w * px[0];
                g += w * px[1];
                b += w * px[2];
            }
            dr[x * 3 + 0] = clamp_u8_f(r);
            dr[x * 3 + 1] = clamp_u8_f(g);
            dr[x * 3 + 2] = clamp_u8_f(b);
        }
    }
    return dst;
}

}  // namespace

void vision_sha256(const void* data, size_t len, uint8_t out[32]) noexcept {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem >= 64) {
        sha256_compress(h, p);
        p += 64;
        rem -= 64;
    }
    uint8_t tail[128]{};
    if (rem > 0) std::memcpy(tail, p, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64u : 128u;
    const uint64_t bit_len = uint64_t(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1 - size_t(i)] = uint8_t((bit_len >> (i * 8)) & 0xffu);
    }
    sha256_compress(h, tail);
    if (pad_len == 128u) sha256_compress(h, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = uint8_t((h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = uint8_t((h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = uint8_t((h[i] >> 8) & 0xffu);
        out[i * 4 + 3] = uint8_t(h[i] & 0xffu);
    }
}

std::string vision_sha256_hex(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[i * 2 + 0] = kHex[(digest[i] >> 4) & 0xf];
        s[i * 2 + 1] = kHex[digest[i] & 0xf];
    }
    return s;
}

VisionImageGridPlan plan_pixtral_grid(int width, int height, int max_n_token) {
    VisionImageGridPlan p{};
    if (max_n_token < 2 || width <= 0 || height <= 0) return p;
    int w = width;
    int h = height;
    const int longest = std::max(w, h);
    if (longest > kPixtralMaxSize) {
        const double scale = double(kPixtralMaxSize) / double(longest);
        w = std::max(1, int(std::floor(double(w) * scale)));
        h = std::max(1, int(std::floor(double(h) * scale)));
    }
    int n_llm_h = std::max(1, std::min(kPixtralMaxCells, int(std::ceil(double(h) / double(kPixtralCell)))));
    int n_llm_w = std::max(1, std::min(kPixtralMaxCells, int(std::ceil(double(w) / double(kPixtralCell)))));
    if (n_llm_h * (n_llm_w + 1) > max_n_token) {
        double lo = 0.0, hi = 1.0;
        int best_h = 1, best_w = 1;
        for (int it = 0; it < 64; ++it) {
            const double mid = 0.5 * (lo + hi);
            const int ch = std::max(1, std::min(kPixtralMaxCells, int(std::ceil(double(h) * mid / double(kPixtralCell)))));
            const int cw = std::max(1, std::min(kPixtralMaxCells, int(std::ceil(double(w) * mid / double(kPixtralCell)))));
            if (ch * (cw + 1) <= max_n_token) {
                best_h = ch;
                best_w = cw;
                lo = mid;
            } else {
                hi = mid;
            }
        }
        n_llm_h = best_h;
        n_llm_w = best_w;
    }
    p.n_llm_h = n_llm_h;
    p.n_llm_w = n_llm_w;
    p.best_height = n_llm_h * kPixtralCell;
    p.best_width = n_llm_w * kPixtralCell;
    p.n_vit_h = n_llm_h * kPixtralMerge;
    p.n_vit_w = n_llm_w * kPixtralMerge;
    p.n_tokens = n_llm_h * (n_llm_w + 1);
    return p;
}

bool decode_image_data_uri(const std::string& url, std::vector<uint8_t>& raw_bytes,
                              std::string& err, int& out_http_status, size_t max_bytes) {
    raw_bytes.clear();
    // Trim leading/trailing whitespace
    size_t s0 = 0, s1 = url.size();
    while (s0 < s1 && std::isspace(static_cast<unsigned char>(url[s0]))) ++s0;
    while (s1 > s0 && std::isspace(static_cast<unsigned char>(url[s1 - 1]))) --s1;
    if (s0 == s1) {
        err = "empty image URL";
        out_http_status = 400;
        return false;
    }
    const std::string_view sv(url.data() + s0, s1 - s0);
    if (sv.size() < 5 || sv.substr(0, 5) != "data:") {
        err = "SSRF/URL policy: only base64 data:image/ URIs are allowed on HPU vision";
        out_http_status = 400;
        return false;
    }
    const size_t comma = sv.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data URI (missing comma)";
        out_http_status = 400;
        return false;
    }
    std::string hdr(sv.substr(0, comma));
    for (char& c : hdr) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (hdr.find(";base64") == std::string::npos) {
        err = "only base64 data URIs are supported";
        out_http_status = 400;
        return false;
    }
    if (hdr.rfind("data:image/", 0) != 0 && hdr.rfind("data:application/octet-stream", 0) != 0) {
        err = "unsupported data URI MIME type for image";
        out_http_status = 400;
        return false;
    }

    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    const std::string_view payload = sv.substr(comma + 1);
    raw_bytes.reserve(std::min<size_t>(max_bytes, (payload.size() * 3) / 4 + 4));
    uint32_t acc = 0;
    int bits = 0;
    int pad_seen = 0;
    for (unsigned char ch : payload) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') {
            ++pad_seen;
            if (pad_seen > 2) {
                err = "invalid base64 padding";
                out_http_status = 400;
                raw_bytes.clear();
                return false;
            }
            continue;
        }
        if (pad_seen > 0) {
            err = "invalid base64 data after padding";
            out_http_status = 400;
            raw_bytes.clear();
            return false;
        }
        const int8_t v = kDec[ch];
        if (v < 0) {
            err = "invalid base64 character";
            out_http_status = 400;
            raw_bytes.clear();
            return false;
        }
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (raw_bytes.size() >= max_bytes) {
                err = "decoded image exceeds maximum allowed byte size";
                out_http_status = 400;
                raw_bytes.clear();
                return false;
            }
            raw_bytes.push_back(uint8_t((acc >> bits) & 0xffu));
        }
    }
    if (raw_bytes.empty()) {
        err = "empty decoded image payload";
        out_http_status = 400;
        return false;
    }
    return true;
}

bool decode_image_bytes(const uint8_t* data, size_t len, VisionDecodedImage& out,
                           std::string& err, int& out_http_status, bool* out_unsupported_format) {
    if (out_unsupported_format) *out_unsupported_format = false;
    out = VisionDecodedImage{};
    if (!data || len < 4) {
        err = "empty or truncated image bytes";
        out_http_status = 400;
        return false;
    }
    static constexpr uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    if (len >= 8 && std::memcmp(data, kPngSig, 8) == 0) {
        return decode_png(data, len, out, err, out_http_status);
    }
    if (data[0] == 0xff && data[1] == 0xd8) {
        return decode_jpeg(data, len, out, err, out_http_status, out_unsupported_format);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp(data, len, out, err, out_http_status);
    }
    if (data[0] == 'P' && (data[1] == '5' || data[1] == '6')) {
        return decode_pnm(data, len, out, err, out_http_status);
    }
    if (out_unsupported_format) *out_unsupported_format = true;
    err = "unsupported image format (supported natively: PNG, baseline JPEG, 24/32-bit BMP, PPM/PGM)";
    out_http_status = 400;
    return false;
}

bool preprocess_pixtral_rgb(const VisionDecodedImage& img, const uint8_t input_sha256[32],
                               int max_n_token, VisionPreprocessedImage& out,
                               std::string& err, int& out_http_status) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() != size_t(img.width) * size_t(img.height) * 3u) {
        err = "invalid decoded RGB image";
        out_http_status = 400;
        return false;
    }
    const int eff_max = (max_n_token >= 2) ? max_n_token : 1024;
    const VisionImageGridPlan plan = plan_pixtral_grid(img.width, img.height, eff_max);
    if (plan.n_tokens <= 0) {
        err = "invalid Pixtral grid plan";
        out_http_status = 400;
        return false;
    }
    const int n_vit = plan.n_vit_h * plan.n_vit_w;
    if (n_vit > int(HpuVisionEncoder::kMaxVitTokens)) {
        err = "image patch count exceeds HPU ViT limit (4096 patches)";
        out_http_status = 400;
        return false;
    }
    const int n_pad = (n_vit <= 128) ? 128 : (((n_vit + 255) / 256) * 256);

    const std::vector<uint8_t> resized = resize_rgb_bicubic_pil(img, plan.best_width, plan.best_height);

    out = VisionPreprocessedImage{};
    out.plan = plan;
    out.n_vit = n_vit;
    out.n_pad = n_pad;
    std::memcpy(out.input_sha256, input_sha256, 32u);
    out.patches_bf16.assign(size_t(n_pad) * size_t(kPixtralPatchKPad), 0u);
    out.cos_f32.assign(size_t(n_pad) * size_t(kPixtralRopeHalf), 1.0f);
    out.sin_f32.assign(size_t(n_pad) * size_t(kPixtralRopeHalf), 0.0f);

    // Patchify in exact (C, kh, kw) order + CLIP normalize + BF16 RNE, zero-padded to K=640.
    constexpr float kInv255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / kClipStd[0], 1.0f / kClipStd[1], 1.0f / kClipStd[2]};
    for (int pi = 0; pi < plan.n_vit_h; ++pi) {
        for (int pj = 0; pj < plan.n_vit_w; ++pj) {
            uint16_t* dst = out.patches_bf16.data() + size_t(pi * plan.n_vit_w + pj) * size_t(kPixtralPatchKPad);
            for (int c = 0; c < 3; ++c) {
                const float mean_c = kClipMean[c];
                const float istd_c = inv_std[c];
                for (int kh = 0; kh < kPixtralPatch; ++kh) {
                    const int y = pi * kPixtralPatch + kh;
                    const uint8_t* row = resized.data() + size_t(y) * size_t(plan.best_width) * 3u;
                    const size_t base = size_t(c * kPixtralPatch * kPixtralPatch + kh * kPixtralPatch);
                    for (int kw = 0; kw < kPixtralPatch; ++kw) {
                        const int x = pj * kPixtralPatch + kw;
                        const float v = (float(row[size_t(x) * 3u + size_t(c)]) * kInv255 - mean_c) * istd_c;
                        dst[base + size_t(kw)] = f32_to_bf16_rne(v);
                    }
                }
            }
            // cols [588..639] stay 0
        }
    }

    // Axial 2D RoPE cos/sin [n_pad, 64]: inv_freq_h = inv_freq[0::2], inv_freq_w = inv_freq[1::2].
    float inv_freq_h[32];
    float inv_freq_w[32];
    for (int i = 0; i < 32; ++i) {
        inv_freq_h[i] = float(1.0 / std::pow(kPixtralRopeTheta, double(4 * i) / double(kPixtralHeadDim)));
        inv_freq_w[i] = float(1.0 / std::pow(kPixtralRopeTheta, double(4 * i + 2) / double(kPixtralHeadDim)));
    }
    for (int hp = 0; hp < plan.n_vit_h; ++hp) {
        for (int wp = 0; wp < plan.n_vit_w; ++wp) {
            const size_t r = size_t(hp * plan.n_vit_w + wp);
            float* cp = out.cos_f32.data() + r * size_t(kPixtralRopeHalf);
            float* sp = out.sin_f32.data() + r * size_t(kPixtralRopeHalf);
            for (int i = 0; i < 32; ++i) {
                const float ah = float(hp) * inv_freq_h[i];
                const float aw = float(wp) * inv_freq_w[i];
                cp[i] = std::cos(ah);
                sp[i] = std::sin(ah);
                cp[32 + i] = std::cos(aw);
                sp[32 + i] = std::sin(aw);
            }
        }
    }
    (void)kPixtralPatchK;
    return true;
}

}  // namespace g2m
