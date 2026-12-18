#include "g2m/kv_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace g2m {

namespace {
uint64_t steady_now_us() {
    using namespace std::chrono;
    return uint64_t(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}
}  // namespace

void MoeRoutingHistogram::reset(int rank_id, int ws, int local_experts) {
    rank = rank_id;
    world_size = ws;
    e_loc = std::clamp(local_experts, 1, kMaxLocalExperts);
    decode_steps.fill(0);
    decode_tokens.fill(0);
    prefill_steps.fill(0);
    prefill_tokens.fill(0);
    for (int l = 0; l < kNumLayers; ++l) {
        decode_token_hits[size_t(l)].fill(0);
        decode_active_steps[size_t(l)].fill(0);
        prefill_token_hits[size_t(l)].fill(0);
        prefill_active_steps[size_t(l)].fill(0);
    }
}

void MoeRoutingHistogram::record(int layer_id, const int32_t* raw_cnt, int n_experts, int num_tokens, bool is_decode) {
    if (!raw_cnt || layer_id < 0 || layer_id >= kNumLayers || n_experts <= 0) return;
    const int n = std::min(n_experts, e_loc);
    const size_t li = size_t(layer_id);
    if (is_decode) {
        ++decode_steps[li];
        decode_tokens[li] += uint64_t(std::max(0, num_tokens));
        auto& th = decode_token_hits[li];
        auto& as = decode_active_steps[li];
        for (int e = 0; e < n; ++e) {
            const int32_t c = raw_cnt[e];
            if (c > 0) {
                th[size_t(e)] += uint64_t(c);
                ++as[size_t(e)];
            }
        }
    } else {
        ++prefill_steps[li];
        prefill_tokens[li] += uint64_t(std::max(0, num_tokens));
        auto& th = prefill_token_hits[li];
        auto& as = prefill_active_steps[li];
        for (int e = 0; e < n; ++e) {
            const int32_t c = raw_cnt[e];
            if (c > 0) {
                th[size_t(e)] += uint64_t(c);
                ++as[size_t(e)];
            }
        }
    }
}

bool MoeRoutingHistogram::write_json(const std::string& path) const {
    if (path.empty()) return false;
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;

    ofs << "{\n"
        << "  \"schema\": \"g2m_moe_routing_hist_v1\",\n"
        << "  \"rank\": " << rank << ",\n"
        << "  \"world_size\": " << world_size << ",\n"
        << "  \"num_layers\": " << kNumLayers << ",\n"
        << "  \"e_loc\": " << e_loc << ",\n"
        << "  \"layers\": [\n";

    auto write_u64_arr = [&](const std::array<uint64_t, kMaxLocalExperts>& arr, int n) {
        ofs << "[";
        for (int i = 0; i < n; ++i) {
            if (i > 0) ofs << ",";
            ofs << arr[size_t(i)];
        }
        ofs << "]";
    };

    for (int l = 0; l < kNumLayers; ++l) {
        const size_t li = size_t(l);
        ofs << "    {\"layer\": " << l
            << ", \"decode_steps\": " << decode_steps[li]
            << ", \"decode_tokens\": " << decode_tokens[li]
            << ", \"prefill_steps\": " << prefill_steps[li]
            << ", \"prefill_tokens\": " << prefill_tokens[li]
            << ", \"decode_token_hits\": ";
        write_u64_arr(decode_token_hits[li], e_loc);
        ofs << ", \"decode_active_steps\": ";
        write_u64_arr(decode_active_steps[li], e_loc);
        ofs << ", \"prefill_token_hits\": ";
        write_u64_arr(prefill_token_hits[li], e_loc);
        ofs << ", \"prefill_active_steps\": ";
        write_u64_arr(prefill_active_steps[li], e_loc);
        ofs << "}" << ((l + 1 < kNumLayers) ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

KvTraceWriter::~KvTraceWriter() {
    close();
}

void KvTraceWriter::open(const std::string& path,
                         int rank,
                         int world_size,
                         int e_loc,
                         uint16_t max_slots,
                         uint32_t max_seq_len,
                         bool write_kv_file,
                         uint16_t topk,
                         uint16_t cand_blocks_k) {
    close();
    if (path.empty()) return;

    base_path_ = path;
    moe_hist_path_ = path + ".r" + std::to_string(rank) + ".moe_hist.json";
    moe_hist_.reset(rank, world_size, e_loc);
    start_us_ = steady_now_us();
    step_counter_ = 0;
    record_count_ = 0;

    if (write_kv_file) {
        std::error_code ec;
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent, ec);
        fp_ = std::fopen(path.c_str(), "wb");
        if (!fp_) {
            throw std::runtime_error("kv_trace: cannot open trace file for writing: " + path);
        }
        std::memset(&hdr_, 0, sizeof(hdr_));
        const char magic[8] = {'G', '2', 'M', 'K', 'V', 'T', '\x01', '\x00'};
        std::memcpy(hdr_.magic, magic, 8);
        hdr_.flags = kKvTraceFlagCandBlocks | kKvTraceFlagMultiSlot;
        hdr_.max_slots = max_slots;
        hdr_.topk = topk;
        hdr_.cand_blocks_k = cand_blocks_k;
        hdr_.reserved0 = 0;
        hdr_.max_seq_len = max_seq_len;
        hdr_.record_count = 0;
        if (std::fwrite(&hdr_, sizeof(hdr_), 1, fp_) != 1) {
            std::fclose(fp_);
            fp_ = nullptr;
            throw std::runtime_error("kv_trace: failed writing header to " + path);
        }
        std::fflush(fp_);
    }
    enabled_ = true;
}

void KvTraceWriter::flush_moe_histogram() const {
    if (!enabled_ || moe_hist_path_.empty()) return;
    moe_hist_.write_json(moe_hist_path_);
}

void KvTraceWriter::close() {
    if (enabled_) {
        flush_moe_histogram();
    }
    if (fp_) {
        hdr_.record_count = record_count_;
        if (std::fseek(fp_, 0, SEEK_SET) == 0) {
            (void)std::fwrite(&hdr_, sizeof(hdr_), 1, fp_);
        }
        std::fflush(fp_);
        std::fclose(fp_);
        fp_ = nullptr;
    }
    enabled_ = false;
}

void KvTraceWriter::write_record(uint32_t step_id,
                                 uint8_t phase,
                                 uint8_t layer_id,
                                 uint8_t kv_owner,
                                 uint8_t ratio,
                                 const int32_t* tok_slots,
                                 const int32_t* tok_pos,
                                 uint16_t num_tokens,
                                 const int32_t* c_idxs,
                                 const int32_t* committed_slots,
                                 const int32_t* committed_lrows,
                                 uint16_t num_committed_rows,
                                 const int32_t* cand_blocks,
                                 uint16_t num_cand_blocks,
                                 const float* cand_scores) {
    if (!fp_) return;
    if (num_tokens > 0 && (!tok_slots || !tok_pos || !c_idxs)) return;
    if (num_committed_rows > 0 && (!committed_slots || !committed_lrows)) {
        num_committed_rows = 0;
    }
    const uint16_t n_cb = (cand_blocks && num_tokens > 0) ? num_cand_blocks : 0u;
    const uint8_t has_sc = (n_cb > 0 && cand_scores) ? 1u : 0u;
    const uint64_t now_us = steady_now_us();

    G2mKvTraceRecordHeader rh{};
    rh.step_id = step_id;
    rh.phase = phase;
    rh.layer_id = layer_id;
    rh.kv_owner = kv_owner;
    rh.ratio = ratio;
    rh.num_tokens = num_tokens;
    rh.num_cand_blocks = n_cb;
    rh.has_cand_scores = has_sc;
    rh.num_committed_rows = num_committed_rows;
    rh.timestamp_us = (now_us >= start_us_) ? (now_us - start_us_) : 0ull;

    std::fwrite(&rh, sizeof(rh), 1, fp_);
    if (num_tokens > 0) {
        std::fwrite(tok_slots, sizeof(int32_t), num_tokens, fp_);
        std::fwrite(tok_pos, sizeof(int32_t), num_tokens, fp_);
    }
    if (num_committed_rows > 0) {
        std::fwrite(committed_slots, sizeof(int32_t), num_committed_rows, fp_);
        std::fwrite(committed_lrows, sizeof(int32_t), num_committed_rows, fp_);
    }
    if (num_tokens > 0) {
        std::fwrite(c_idxs, sizeof(int32_t), size_t(num_tokens) * size_t(hdr_.topk), fp_);
        if (n_cb > 0) {
            std::fwrite(cand_blocks, sizeof(int32_t), size_t(num_tokens) * size_t(n_cb), fp_);
            if (has_sc) {
                std::fwrite(cand_scores, sizeof(float), size_t(num_tokens) * size_t(n_cb), fp_);
            }
        }
    }
    ++record_count_;
}

void KvTraceWriter::write_slot_event(uint8_t phase, int slot) {
    if (!fp_) return;
    // mflashkv_sim/experiments.py reads reset/pause slot IDs from rec.tok_slots (not committed_slots).
    const int32_t sl = int32_t(slot);
    const int32_t pos = 0;
    std::vector<int32_t> empty_cidx(static_cast<size_t>(hdr_.topk), -1);
    write_record(step_counter_, phase, /*layer_id=*/0, /*kv_owner=*/0, /*ratio=*/1,
                 /*tok_slots=*/&sl, /*tok_pos=*/&pos, /*num_tokens=*/1,
                 /*c_idxs=*/empty_cidx.data(),
                 /*committed_slots=*/nullptr, /*committed_lrows=*/nullptr, /*num_committed_rows=*/0);
}

}  // namespace g2m
