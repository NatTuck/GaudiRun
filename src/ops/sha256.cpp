// SPDX-License-Identifier: Apache-2.0
#include "g2m/ops/kernel_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace g2m::ops {

namespace {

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

inline uint32_t rotr32(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           (static_cast<uint32_t>(block[i * 4 + 3]));
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
    const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = S0 + maj;
    h = g; g = f; f = e; e = d + temp1;
    d = c; c = b; b = a; a = temp1 + temp2;
  }
  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

}  // namespace

std::string sha256_hex(const uint8_t* data, size_t size) {
  uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };

  size_t off = 0;
  while (off + 64 <= size) {
    sha256_transform(state, data + off);
    off += 64;
  }

  uint8_t tail[128]{};
  const size_t rem = size - off;
  if (rem > 0) std::memcpy(tail, data + off, rem);
  tail[rem] = 0x80u;

  const size_t pad_blocks = (rem < 56) ? 1u : 2u;
  const uint64_t bit_len = static_cast<uint64_t>(size) * 8ull;
  const size_t len_off = pad_blocks * 64 - 8;
  for (int i = 0; i < 8; ++i) {
    tail[len_off + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
  }
  sha256_transform(state, tail);
  if (pad_blocks == 2u) sha256_transform(state, tail + 64);

  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[static_cast<size_t>(i * 8 + j)] =
          kHex[(state[i] >> (28 - j * 4)) & 0xFu];
    }
  }
  return out;
}

std::string sha256_hex(std::string_view text) {
  return sha256_hex(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

std::string hash_include_directory(const std::string& include_dir) {
  namespace fs = std::filesystem;
  if (include_dir.empty()) {
    return sha256_hex("inc_empty_v1");
  }
  std::error_code ec;
  const fs::path root(include_dir);
  if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
    return sha256_hex("inc_missing_v1:" + include_dir);
  }

  std::vector<fs::path> headers;
  for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const std::string ext = it->path().extension().string();
    if (ext == ".h" || ext == ".hpp" || ext == ".inc" || ext == ".cuh") {
      headers.push_back(it->path());
    }
  }
  std::sort(headers.begin(), headers.end(), [&](const fs::path& a, const fs::path& b) {
    return fs::relative(a, root, ec).generic_string() <
           fs::relative(b, root, ec).generic_string();
  });

  std::string acc = "inc_tree_v1\n";
  for (const auto& h : headers) {
    const std::string rel = fs::relative(h, root, ec).generic_string();
    std::ifstream ifs(h, std::ios::binary | std::ios::ate);
    if (!ifs) continue;
    const std::streamsize sz = ifs.tellg();
    std::string body;
    if (sz > 0) {
      body.resize(static_cast<size_t>(sz));
      ifs.seekg(0, std::ios::beg);
      ifs.read(body.data(), sz);
    }
    acc += rel;
    acc += ':';
    acc += std::to_string(body.size());
    acc += ':';
    acc += sha256_hex(body);
    acc += '\n';
  }
  return sha256_hex(acc);
}

std::string compute_hermetic_kernel_hash(
    const std::string& cache_key,
    const std::string& source_code,
    const std::string& compiler_id,
    const std::string& headers_hash,
    const std::vector<std::string>& effective_flags) {
  std::string payload;
  payload.reserve(cache_key.size() + source_code.size() + compiler_id.size() +
                  headers_hash.size() + 256);
  payload += "g2m_tpc_hermetic_v2\ncompiler:";
  payload += compiler_id;
  payload += "\nheaders:";
  payload += headers_hash;
  payload += "\nkey:";
  payload += cache_key;
  payload += "\nflags:";
  for (const auto& f : effective_flags) {
    payload += '\0';
    payload += f;
  }
  payload += "\n---\n";
  payload += source_code;
  return sha256_hex(payload);
}

}  // namespace g2m::ops
