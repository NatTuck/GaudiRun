#include "g2m/engram.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace g2m {

namespace {
void read_exact_stream(std::ifstream& f, void* dst, size_t n) {
    if (!f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n)))
        throw std::runtime_error("engram: unexpected EOF reading metadata");
}

void pread_exact(int fd, void* dst, size_t n, off_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, off + off_t(got));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            throw std::runtime_error("engram: pread failed");
        }
        got += size_t(r);
    }
}
}  // namespace

EngramTable::EngramTable(const std::string& meta_bin_path, const std::string& ckpt_dir) {
    // 1. Precompute exact OCP E4M3FN and E8M0 lookup tables
    for (int code = 0; code < 256; ++code) {
        const float s = (code & 0x80) ? -1.0f : 1.0f;
        const int e = (code >> 3) & 0x0f;
        const int m = code & 0x07;
        if (e == 15 && m == 7) {
            e4m3_lut_[code] = 0.0f;
        } else if (e == 0) {
            e4m3_lut_[code] = s * (float(m) / 8.0f) * std::ldexp(1.0f, -6);
        } else {
            e4m3_lut_[code] = s * (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7);
        }
        uint32_t bits = uint32_t(code) << 23;
        float sv = 0.0f;
        std::memcpy(&sv, &bits, 4);
        e8m0_lut_[code] = (code == 0 || code == 255) ? 0.0f : sv;
    }

    // 2. Load engram_meta.bin (G2EM0001)
    std::ifstream f(meta_bin_path, std::ios::binary);
    if (!f) throw std::runtime_error("engram: cannot open " + meta_bin_path);
    char magic[8];
    read_exact_stream(f, magic, 8);
    if (std::memcmp(magic, "G2EM0001", 8) != 0)
        throw std::runtime_error("engram: bad magic in " + meta_bin_path);

    uint32_t hdr[6];
    read_exact_stream(f, hdr, sizeof(hdr));
    meta_.vocab_size = hdr[0];
    meta_.compressed_vocab_size = hdr[1];
    meta_.pad_id = hdr[2];
    meta_.n_layers = hdr[3];
    meta_.max_ngram_size = hdr[4];
    meta_.n_heads = hdr[5];
    if (meta_.n_layers != 2 || meta_.max_ngram_size != 4 || meta_.n_heads != 8)
        throw std::runtime_error("engram: unexpected layout dimensions");

    read_exact_stream(f, meta_.layer_ids, sizeof(meta_.layer_ids));
    read_exact_stream(f, meta_.num_embeddings, sizeof(meta_.num_embeddings));
    meta_.token_map.resize(meta_.vocab_size);
    read_exact_stream(f, meta_.token_map.data(), meta_.token_map.size() * sizeof(int32_t));
    read_exact_stream(f, meta_.primes, sizeof(meta_.primes));
    read_exact_stream(f, meta_.offsets, sizeof(meta_.offsets));
    read_exact_stream(f, meta_.multipliers, sizeof(meta_.multipliers));

    // 3. Locate shard filenames from model.safetensors.index.json and open read-only
    std::ifstream idx_f(ckpt_dir + "/model.safetensors.index.json");
    if (!idx_f) throw std::runtime_error("engram: cannot open model.safetensors.index.json in " + ckpt_dir);
    nlohmann::json idx_j;
    idx_f >> idx_j;
    const auto& wm = idx_j.at("weight_map");
    for (int i = 0; i < 2; ++i) {
        const int lid = int(meta_.layer_ids[i]);
        const std::string key = "layers." + std::to_string(lid) + ".engram.embed.weight";
        const std::string shard = wm.at(key).get<std::string>();
        open_shard(i, ckpt_dir + "/" + shard, lid);
    }

    // pread() bypasses MAP_SHARED mmap_lock minor page faults across 8 concurrent ranks (5x faster at C64!).
    // Skip per-row posix_fadvise() storms by default (18K+ concurrent syscalls/step across 64 threads at C64).
    use_madvise_ = false;
    use_pread_ = true;

    // Initialize per-shard read-only dequantized BF16 row cache (32 MiB/shard, 100% exact immutable weights).
    for (int i = 0; i < 2; ++i) {
        cache_[i].resize(kCacheEntries);
        cache_hint_[i] = std::make_unique<std::atomic<uint64_t>[]>(kCacheEntries);
        for (size_t s = 0; s < kCacheEntries; ++s) {
            cache_hint_[i][s].store(~uint64_t(0), std::memory_order_relaxed);
        }
        for (size_t l = 0; l < kLockStripes; ++l) {
            cache_locks_[i][l].clear(std::memory_order_relaxed);
        }
    }

    // Persistent 8-worker pool (zero per-step pthread_create overhead; 128 host cores / 8 ranks = 16 cores/rank!)
    constexpr int kPoolWorkers = 8;
    pool_workers_.reserve(kPoolWorkers);
    for (int w = 0; w < kPoolWorkers; ++w) {
        pool_workers_.emplace_back([this, w]() {
            int my_gen = 0;
            while (true) {
                std::function<void(int, int)> fn;
                {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != my_gen; });
                    if (pool_stop_) return;
                    my_gen = pool_gen_;
                    fn = pool_fn_;
                }
                if (fn) fn(w, kPoolWorkers);
                {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (--pool_active_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
    async_worker_ = std::thread([this]() {
        uint64_t my_gen = 0;
        while (true) {
            const int64_t* hl1 = nullptr;
            uint16_t* dl1 = nullptr;
            const int64_t* hl14 = nullptr;
            uint16_t* dl14 = nullptr;
            int sl = 0;
            {
                std::unique_lock<std::mutex> lk(async_mu_);
                async_cv_.wait(lk, [&]() { return async_stop_ || async_gen_ != my_gen; });
                if (async_stop_) return;
                my_gen = async_gen_;
                hl1 = async_h_l1_;
                dl1 = async_dst_l1_;
                hl14 = async_h_l14_;
                dl14 = async_dst_l14_;
                sl = async_seqlen_;
            }
            prefetch_bf16(0, hl1, sl);
            gather_bf16(0, hl1, sl, dl1);
            {
                std::lock_guard<std::mutex> lk(async_mu_);
                async_l1_done_gen_ = my_gen;
            }
            async_done_cv_.notify_all();
            prefetch_bf16(1, hl14, sl);
            gather_bf16(1, hl14, sl, dl14);
            {
                std::lock_guard<std::mutex> lk(async_mu_);
                async_l14_done_gen_ = my_gen;
            }
            async_done_cv_.notify_all();
        }
    });
}

void EngramTable::open_shard(int idx, const std::string& path, int layer_id) {
    auto& sh = shards_[idx];
    sh.fd = ::open(path.c_str(), O_RDONLY);
    if (sh.fd < 0)
        throw std::runtime_error("engram: open failed for " + path + ": " + std::strerror(errno));
    struct stat st{};
    if (::fstat(sh.fd, &st) != 0)
        throw std::runtime_error("engram: fstat failed for " + path);
    sh.size = size_t(st.st_size);
    sh.map = ::mmap(nullptr, sh.size, PROT_READ, MAP_SHARED, sh.fd, 0);
    if (sh.map == MAP_FAILED) {
        sh.map = nullptr;
        throw std::runtime_error("engram: mmap failed for " + path + ": " + std::strerror(errno));
    }
    (void)::madvise(sh.map, sh.size, MADV_RANDOM);

    const auto* base = static_cast<const uint8_t*>(sh.map);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    const std::string hstr(reinterpret_cast<const char*>(base + 8), hlen);
    const auto j = nlohmann::json::parse(hstr);
    const uint64_t data_base = 8 + hlen;

    const std::string wkey = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string skey = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    sh.w_off = data_base + j.at(wkey).at("data_offsets").at(0).get<uint64_t>();
    sh.s_off = data_base + j.at(skey).at("data_offsets").at(0).get<uint64_t>();
    sh.w_ptr = base + sh.w_off;
    sh.s_ptr = base + sh.s_off;
}

EngramTable::~EngramTable() {
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_stop_ = true;
    }
    async_cv_.notify_all();
    if (async_worker_.joinable()) async_worker_.join();
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : pool_workers_) if (t.joinable()) t.join();
    for (auto& sh : shards_) {
        if (sh.map) ::munmap(sh.map, sh.size);
        if (sh.fd >= 0) ::close(sh.fd);
    }
}

void EngramTable::run_parallel(int n_tasks, const std::function<void(int, int)>& fn) const {
    if (n_tasks <= 1 || pool_workers_.empty()) {
        fn(0, 1);
        return;
    }
    std::lock_guard<std::mutex> call_lk(pool_call_mu_);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_fn_ = fn;
        pool_active_ = int(pool_workers_.size());
        ++pool_gen_;
    }
    pool_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_done_cv_.wait(lk, [&]() { return pool_active_ == 0; });
    }
}

void EngramTable::push_tokens(std::vector<int32_t>& comp_hist, int start_pos,
                              const int32_t* token_ids, int seqlen) const {
    const size_t need = size_t(start_pos + seqlen);
    if (comp_hist.size() < need) comp_hist.resize(need, int32_t(meta_.pad_id));
    for (int i = 0; i < seqlen; ++i) {
        comp_hist[size_t(start_pos + i)] = compress_token(token_ids[i]);
    }
}

void EngramTable::compute_hashes(int layer_idx,
                                 const std::vector<int32_t>& comp_hist,
                                 int start_pos,
                                 int seqlen,
                                 int64_t* hashes_out) const {
    const int64_t pad = int64_t(meta_.pad_id);
    const int64_t* mult = meta_.multipliers[layer_idx];
    const int64_t* offs = meta_.offsets[layer_idx];

    for (int s = 0; s < seqlen; ++s) {
        const int pos = start_pos + s;
        int64_t* out = hashes_out + size_t(s) * 24;
        if (comp_hist[size_t(pos)] < 0) {
            // DEAD image-span position: skip Engram contribution (gather_bf16 zeros row, 0 NVMe reads).
            for (int col = 0; col < 24; ++col) out[col] = -1;
            continue;
        }
        int64_t toks[4];
        bool blocked = false;
        for (int shift = 0; shift < 4; ++shift) {
            const int src_pos = (pos >= shift) ? (pos - shift) : 0;
            const int32_t src = comp_hist[size_t(src_pos)];
            if (pos < shift || src < 0) blocked = true;
            toks[shift] = blocked ? pad : int64_t(src);
        }
        int64_t rolling = toks[0] * mult[0];
        for (int i = 1; i < 4; ++i) {
            rolling ^= (toks[i] * mult[i]);
            for (int h = 0; h < 8; ++h) {
                const int col = (i - 1) * 8 + h;
                const int64_t p = meta_.primes[layer_idx][i - 1][h];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                out[col] = rem + offs[col];
            }
        }
    }
}

void EngramTable::prefetch_bf16(int layer_idx, const int64_t* hashes, int seqlen) const {
    if (!use_madvise_) return;
    const auto& sh = shards_[layer_idx];
    const uint64_t max_rows = meta_.num_embeddings[layer_idx];
    const auto* hints = cache_hint_[layer_idx].get();
    auto work = [&](int tid, int nthr) {
        const int s0 = (seqlen * tid) / nthr;
        const int s1 = (seqlen * (tid + 1)) / nthr;
        for (int s = s0; s < s1; ++s) {
            const int64_t* row_ids = hashes + size_t(s) * 24;
            if (row_ids[0] < 0) continue;
            for (int col = 0; col < 24; ++col) {
                if (row_ids[col] < 0) continue;
                const uint64_t rid = uint64_t(row_ids[col]);
                if (rid >= max_rows)
                    throw std::out_of_range("engram: hash row out of range");
                if (hints[cache_slot(rid)].load(std::memory_order_relaxed) == rid) continue;
                (void)::posix_fadvise(sh.fd, off_t(sh.w_off + rid * 256), 256, POSIX_FADV_WILLNEED);
                (void)::posix_fadvise(sh.fd, off_t(sh.s_off + rid * 8), 8, POSIX_FADV_WILLNEED);
            }
        }
    };
    if (seqlen < 6) {
        work(0, 1);
    } else {
        run_parallel(int(pool_workers_.size()), work);
    }
}

void EngramTable::gather_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    const auto& sh = shards_[layer_idx];
    auto& entries = cache_[layer_idx];
    auto* hints = cache_hint_[layer_idx].get();
    auto& locks = cache_locks_[layer_idx];
    auto work = [&](int tid, int nthr) {
        const int total_items = seqlen * 24;
        const int i0 = (total_items * tid) / nthr;
        const int i1 = (total_items * (tid + 1)) / nthr;
        uint8_t wbuf[256];
        uint8_t sbuf[8];
        for (int item = i0; item < i1; ++item) {
            const int s = item / 24;
            const int col = item - s * 24;
            const int64_t raw_id = hashes[size_t(s) * 24 + size_t(col)];
            uint16_t* dst = dst_bf16 + size_t(s) * 6144 + size_t(col) * 256;
            if (raw_id < 0) {
                std::memset(dst, 0, 256 * sizeof(uint16_t));
                continue;
            }
            const uint64_t rid = uint64_t(raw_id);
            const size_t slot = cache_slot(rid);
            const size_t stripe = slot & (kLockStripes - 1);
            if (hints[slot].load(std::memory_order_relaxed) == rid) {
                while (locks[stripe].test_and_set(std::memory_order_acquire)) {}
                if (entries[slot].rid == rid) {
                    std::memcpy(dst, entries[slot].bf16, 256 * sizeof(uint16_t));
                    locks[stripe].clear(std::memory_order_release);
                    continue;
                }
                locks[stripe].clear(std::memory_order_release);
            }

            const uint8_t* wp;
            const uint8_t* sp;
            if (use_pread_) {
                pread_exact(sh.fd, wbuf, 256, off_t(sh.w_off + rid * 256));
                pread_exact(sh.fd, sbuf, 8, off_t(sh.s_off + rid * 8));
                wp = wbuf;
                sp = sbuf;
            } else {
                wp = sh.w_ptr + rid * 256;
                sp = sh.s_ptr + rid * 8;
            }
            for (int blk = 0; blk < 8; ++blk) {
                const float sc = e8m0_lut_[sp[blk]];
                const uint8_t* wblk = wp + blk * 32;
                uint16_t* dblk = dst + blk * 32;
                for (int k = 0; k < 32; ++k) {
                    dblk[k] = to_bf16(e4m3_lut_[wblk[k]] * sc);
                }
            }

            while (locks[stripe].test_and_set(std::memory_order_acquire)) {}
            entries[slot].rid = rid;
            std::memcpy(entries[slot].bf16, dst, 256 * sizeof(uint16_t));
            locks[stripe].clear(std::memory_order_release);
            hints[slot].store(rid, std::memory_order_relaxed);
        }
    };
    if (seqlen < 2) {
        work(0, 1);
    } else {
        run_parallel(int(pool_workers_.size()), work);
    }
}

void EngramTable::lookup_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    prefetch_bf16(layer_idx, hashes, seqlen);
    gather_bf16(layer_idx, hashes, seqlen, dst_bf16);
}

void EngramTable::lookup_tokens_bf16(int layer_idx,
                                     const std::vector<int32_t>& comp_hist,
                                     int start_pos,
                                     int seqlen,
                                     uint16_t* dst_bf16,
                                     int64_t* optional_hashes_out) const {
    std::vector<int64_t> tmp;
    int64_t* hp = optional_hashes_out;
    if (!hp) {
        tmp.resize(size_t(seqlen) * 24);
        hp = tmp.data();
    }
    compute_hashes(layer_idx, comp_hist, start_pos, seqlen, hp);
    lookup_bf16(layer_idx, hp, seqlen, dst_bf16);
}

void EngramTable::start_async_pair(const int64_t* h_l1, uint16_t* dst_l1,
                                   const int64_t* h_l14, uint16_t* dst_l14, int seqlen) const {
    std::unique_lock<std::mutex> lk(async_mu_);
    async_done_cv_.wait(lk, [&]() { return async_l14_done_gen_ == async_gen_; });
    async_h_l1_ = h_l1;
    async_dst_l1_ = dst_l1;
    async_h_l14_ = h_l14;
    async_dst_l14_ = dst_l14;
    async_seqlen_ = seqlen;
    ++async_gen_;
    lk.unlock();
    async_cv_.notify_one();
}

void EngramTable::wait_async_l1() const {
    std::unique_lock<std::mutex> lk(async_mu_);
    const uint64_t tgt = async_gen_;
    async_done_cv_.wait(lk, [&]() { return async_l1_done_gen_ >= tgt; });
}

void EngramTable::wait_async_l14() const {
    std::unique_lock<std::mutex> lk(async_mu_);
    const uint64_t tgt = async_gen_;
    async_done_cv_.wait(lk, [&]() { return async_l14_done_gen_ >= tgt; });
}

}  // namespace g2m
