// SPDX-License-Identifier: Apache-2.0
// Layer 3b: Mistral 5 Nano Content-Hashed Prefix Cache — thin adapter over Layer-2 UnifiedRadixPrefixCache.
#include "g2m/mistral5_prefix_cache.hpp"

#include <cstring>

namespace g2m {
namespace {

constexpr uint64_t kM5BlockMagic = 0x313030304250354Dull;  // "M5PB0001"
constexpr uint64_t kM5CkptMagic  = 0x313030304350354Dull;  // "M5PC0001"
constexpr uint32_t kM5DiskVer    = 1u;
constexpr uint32_t kM5BlkFlagHasMtp = 2u;

struct M5SnapWireHeader {
    uint32_t prefix_len = 0u;
    uint32_t pad = 0u;
    uint64_t tail_kv_bytes = 0u;
    uint64_t gdp_conv_bytes = 0u;
    uint64_t gdp_ssm_bytes = 0u;
    uint64_t last_h_bytes = 0u;
};
static_assert(sizeof(M5SnapWireHeader) == 40u, "M5SnapWireHeader must be 40 bytes");

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

std::vector<uint8_t> encode_snap(const M5BoundarySnapshot& snap) {
    M5SnapWireHeader hdr{};
    hdr.prefix_len = snap.prefix_len;
    hdr.tail_kv_bytes = uint64_t(snap.tail_kv.size());
    hdr.gdp_conv_bytes = uint64_t(snap.gdp_conv.size());
    hdr.gdp_ssm_bytes = uint64_t(snap.gdp_ssm.size());
    hdr.last_h_bytes = uint64_t(snap.last_h.size() * sizeof(uint16_t));
    const size_t total = sizeof(hdr) + size_t(hdr.tail_kv_bytes + hdr.gdp_conv_bytes +
                                              hdr.gdp_ssm_bytes + hdr.last_h_bytes);
    std::vector<uint8_t> buf(total);
    uint8_t* p = buf.data();
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);
    if (hdr.tail_kv_bytes > 0u) {
        std::memcpy(p, snap.tail_kv.data(), size_t(hdr.tail_kv_bytes));
        p += hdr.tail_kv_bytes;
    }
    if (hdr.gdp_conv_bytes > 0u) {
        std::memcpy(p, snap.gdp_conv.data(), size_t(hdr.gdp_conv_bytes));
        p += hdr.gdp_conv_bytes;
    }
    if (hdr.gdp_ssm_bytes > 0u) {
        std::memcpy(p, snap.gdp_ssm.data(), size_t(hdr.gdp_ssm_bytes));
        p += hdr.gdp_ssm_bytes;
    }
    if (hdr.last_h_bytes > 0u) {
        std::memcpy(p, snap.last_h.data(), size_t(hdr.last_h_bytes));
    }
    return buf;
}

bool validate_snap_payload(const M5PrefixLayout& lay, uint32_t prefix_len,
                           const std::vector<uint8_t>& payload) noexcept {
    if (payload.size() < sizeof(M5SnapWireHeader)) return false;
    M5SnapWireHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(hdr));
    if (hdr.prefix_len != prefix_len) return false;
    if (hdr.tail_kv_bytes != lay.tail_kv_bytes(prefix_len) ||
        hdr.gdp_conv_bytes != lay.gdp_conv_bytes() ||
        hdr.gdp_ssm_bytes != lay.gdp_ssm_bytes() ||
        hdr.last_h_bytes != lay.last_h_bytes()) {
        return false;
    }
    const uint64_t exp = sizeof(hdr) + hdr.tail_kv_bytes + hdr.gdp_conv_bytes +
                         hdr.gdp_ssm_bytes + hdr.last_h_bytes;
    return payload.size() == size_t(exp);
}

bool decode_snap(const M5PrefixLayout& lay, uint32_t prefix_len,
                 const std::vector<uint8_t>& payload, M5BoundarySnapshot& out) {
    if (!validate_snap_payload(lay, prefix_len, payload)) return false;
    M5SnapWireHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(hdr));
    const uint8_t* p = payload.data() + sizeof(hdr);
    out = M5BoundarySnapshot{};
    out.prefix_len = hdr.prefix_len;
    out.tail_kv.resize(size_t(hdr.tail_kv_bytes));
    out.gdp_conv.resize(size_t(hdr.gdp_conv_bytes));
    out.gdp_ssm.resize(size_t(hdr.gdp_ssm_bytes));
    out.last_h.resize(size_t(hdr.last_h_bytes / sizeof(uint16_t)));
    if (hdr.tail_kv_bytes > 0u) {
        std::memcpy(out.tail_kv.data(), p, size_t(hdr.tail_kv_bytes));
        p += hdr.tail_kv_bytes;
    }
    if (hdr.gdp_conv_bytes > 0u) {
        std::memcpy(out.gdp_conv.data(), p, size_t(hdr.gdp_conv_bytes));
        p += hdr.gdp_conv_bytes;
    }
    if (hdr.gdp_ssm_bytes > 0u) {
        std::memcpy(out.gdp_ssm.data(), p, size_t(hdr.gdp_ssm_bytes));
        p += hdr.gdp_ssm_bytes;
    }
    if (hdr.last_h_bytes > 0u) {
        std::memcpy(out.last_h.data(), p, size_t(hdr.last_h_bytes));
    }
    return true;
}

UnifiedPrefixKeys to_unified_keys(const M5PrefixKeys& k) {
    UnifiedPrefixKeys u;
    u.prefix_len = k.prefix_len;
    u.block_keys = k.block_keys;
    u.anchor_key = k.anchor_key;
    u.full_key = k.full_key;
    return u;
}

}  // namespace

uint64_t M5PrefixLayout::layout_hash() const noexcept {
    uint64_t h = 0x517cc1b727220a95ull;
    const uint32_t fields[] = {
        kBlockTokens, n_mqa, has_mtp, n_gdp, head_dim, index_head_dim,
        hidden, gdp_conv_layer_bytes, gdp_ssm_layer_bytes, tp_rank, tp_world,
    };
    for (uint32_t v : fields) {
        h = mix64(h ^ (uint64_t(v) + 0x9e3779b97f4a7c15ull));
    }
    return h;
}

PrefixHash128 compute_m5_model_fingerprint(const std::string& g2w_path,
                                           const M5PrefixLayout& layout,
                                           const std::string& salt,
                                           bool include_rank) noexcept {
    std::string combined_salt;
    combined_salt.reserve(salt.size() + 64u);
    combined_salt += (include_rank ? "m5c:" : "m5b:");
    combined_salt += std::to_string(layout.n_mqa) + ":" + std::to_string(layout.has_mtp) + ":" +
                     std::to_string(layout.n_gdp) + ":" + std::to_string(layout.head_dim) + ":" +
                     std::to_string(layout.index_head_dim) + ":" + std::to_string(layout.hidden);
    if (include_rank) {
        combined_salt += ":" + std::to_string(layout.gdp_conv_layer_bytes) + ":" +
                         std::to_string(layout.gdp_ssm_layer_bytes);
    }
    combined_salt += ":" + salt;
    return compute_unified_model_fingerprint(g2w_path, layout.layout_hash(),
                                             layout.tp_rank, layout.tp_world,
                                             combined_salt, include_rank);
}

M5PrefixKeys compute_m5_prefix_keys(const int32_t* tokens,
                                    size_t prefix_len,
                                    const std::vector<VlPrefixSpan>* vl_spans) noexcept {
    const auto u = compute_unified_prefix_keys(tokens, prefix_len, M5PrefixLayout::kBlockTokens, vl_spans);
    M5PrefixKeys out;
    out.prefix_len = u.prefix_len;
    out.block_keys = u.block_keys;
    out.anchor_key = u.anchor_key;
    out.full_key = u.full_key;
    return out;
}

Mistral5PrefixCache::Mistral5PrefixCache(const M5PrefixLayout& layout, const M5PrefixCacheConfig& cfg)
    : layout_(layout), cfg_(cfg) {
    PrefixBlockLayout ul;
    ul.block_tokens = M5PrefixLayout::kBlockTokens;
    ul.block_bytes = layout_.block_bytes();
    ul.layout_hash = layout_.layout_hash();
    ul.tp_rank = layout_.tp_rank;
    ul.tp_world = layout_.tp_world;
    ul.block_magic = kM5BlockMagic;
    ul.ckpt_magic = kM5CkptMagic;
    ul.disk_version = kM5DiskVer;
    ul.block_flags = layout_.has_mtp ? kM5BlkFlagHasMtp : 0u;
    ul.block_ext = ".m5b";
    ul.ckpt_ext = ".m5c";

    UnifiedPrefixCacheConfig uc;
    uc.ram_budget_bytes = cfg_.ram_budget_bytes;
    uc.disk_dir = cfg_.disk_dir;
    uc.disk_max_bytes = cfg_.disk_max_bytes;
    uc.model_fp = cfg_.model_fp;
    uc.block_fp = cfg_.block_fp;
    uc.write_shared_blocks_to_disk = cfg_.write_shared_blocks_to_disk;
    uc.max_slots_per_slab = 32u;
    uc.map_host_pcie = cfg_.map_host_pcie;
    uc.unmap_host_pcie = cfg_.unmap_host_pcie;
    uc.on_checkpoint_evicted = [this](PrefixHash128 fk) {
        std::lock_guard<std::mutex> lk(snap_mu_);
        decoded_snaps_.erase(HashKey{fk.h1, fk.h2});
    };

    BoundarySnapshotCodec codec;
    const M5PrefixLayout lay_copy = layout_;
    codec.validate = [lay_copy](uint32_t plen, const std::vector<uint8_t>& payload) {
        return validate_snap_payload(lay_copy, plen, payload);
    };

    core_ = std::make_unique<UnifiedRadixPrefixCache>(ul, uc, std::move(codec));
}

Mistral5PrefixCache::~Mistral5PrefixCache() = default;

bool Mistral5PrefixCache::match_longest(const int32_t* tokens,
                                        size_t max_len,
                                        const std::vector<VlPrefixSpan>* vl_spans,
                                        M5PrefixMatch& out) const {
    UnifiedPrefixMatch um;
    if (!core_->match_longest(tokens, max_len, vl_spans, um)) {
        out = M5PrefixMatch{};
        return false;
    }
    out.prefix_len = um.prefix_len;
    out.full_key = um.full_key;
    out.block_keys = std::move(um.block_keys);
    return true;
}

bool Mistral5PrefixCache::has_checkpoint(PrefixHash128 full_key) const {
    return core_->has_checkpoint(full_key);
}

std::vector<uint32_t> Mistral5PrefixCache::missing_block_indices(const M5PrefixKeys& keys) const {
    return core_->missing_block_indices(to_unified_keys(keys));
}

bool Mistral5PrefixCache::prepare_restore(const M5PrefixKeys& keys, M5RestoreBundle& out) {
    out = M5RestoreBundle{};
    UnifiedRestoreBundle ub;
    if (!core_->prepare_restore(to_unified_keys(keys), ub) || !ub.boundary_payload) {
        return false;
    }
    const HashKey hk{keys.full_key.h1, keys.full_key.h2};
    std::shared_ptr<const M5BoundarySnapshot> snap_ptr;
    {
        std::lock_guard<std::mutex> lk(snap_mu_);
        auto it = decoded_snaps_.find(hk);
        if (it == decoded_snaps_.end()) {
            auto decoded = std::make_shared<M5BoundarySnapshot>();
            if (!decode_snap(layout_, ub.prefix_len, *ub.boundary_payload, *decoded)) {
                return false;
            }
            snap_ptr = decoded;
            decoded_snaps_.emplace(hk, std::move(decoded));
        } else {
            snap_ptr = it->second;
        }
    }
    out.block_ptrs = std::move(ub.block_ptrs);
    out.block_dev_vas = std::move(ub.block_dev_vas);
    out.snap = std::move(snap_ptr);
    return true;
}

std::vector<M5BlockSlotBuf> Mistral5PrefixCache::acquire_missing_blocks(
    const M5PrefixKeys& keys, std::vector<uint32_t>& out_missing_indices) {
    const auto slots = core_->acquire_missing_blocks(to_unified_keys(keys), out_missing_indices);
    std::vector<M5BlockSlotBuf> out;
    out.reserve(slots.size());
    for (const auto& s : slots) {
        out.push_back(M5BlockSlotBuf{s.host_ptr, s.dev_va, s.slab_idx, s.slot_idx});
    }
    return out;
}

void Mistral5PrefixCache::release_uncommitted_blocks(const std::vector<M5BlockSlotBuf>& bufs) {
    std::vector<PrefixDevVaSlot> slots;
    slots.reserve(bufs.size());
    for (const auto& b : bufs) {
        slots.push_back(PrefixDevVaSlot{b.host_ptr, b.dev_va, b.slab_idx, b.slot_idx});
    }
    core_->release_uncommitted_blocks(slots);
}

void Mistral5PrefixCache::commit_checkpoint(const M5PrefixKeys& keys,
                                            const std::vector<uint32_t>& new_blk_indices,
                                            std::vector<M5BlockSlotBuf>&& new_blks,
                                            M5BoundarySnapshot&& snap) {
    std::vector<PrefixDevVaSlot> slots;
    slots.reserve(new_blks.size());
    for (const auto& b : new_blks) {
        slots.push_back(PrefixDevVaSlot{b.host_ptr, b.dev_va, b.slab_idx, b.slot_idx});
    }
    std::vector<uint8_t> payload = encode_snap(snap);
    const HashKey hk{keys.full_key.h1, keys.full_key.h2};
    core_->commit_checkpoint(to_unified_keys(keys), new_blk_indices, std::move(slots), std::move(payload));
    if (core_->has_checkpoint(keys.full_key)) {
        std::lock_guard<std::mutex> lk(snap_mu_);
        decoded_snaps_[hk] = std::make_shared<M5BoundarySnapshot>(std::move(snap));
    }
}

void Mistral5PrefixCache::insert_checkpoint(const M5PrefixKeys& keys,
                                            const std::vector<uint32_t>& new_blk_indices,
                                            std::vector<std::vector<uint8_t>>&& new_blk_data,
                                            M5BoundarySnapshot&& snap) {
    std::vector<uint8_t> payload = encode_snap(snap);
    const HashKey hk{keys.full_key.h1, keys.full_key.h2};
    core_->insert_checkpoint(to_unified_keys(keys), new_blk_indices, std::move(new_blk_data), std::move(payload));
    if (core_->has_checkpoint(keys.full_key)) {
        std::lock_guard<std::mutex> lk(snap_mu_);
        decoded_snaps_[hk] = std::make_shared<M5BoundarySnapshot>(std::move(snap));
    }
}

void Mistral5PrefixCache::record_hit(uint32_t cached_tokens) noexcept {
    core_->record_hit(cached_tokens);
}

void Mistral5PrefixCache::record_miss() noexcept {
    core_->record_miss();
}

M5PrefixCacheStats Mistral5PrefixCache::stats() const noexcept {
    const auto u = core_->stats();
    M5PrefixCacheStats s;
    s.budget_bytes = u.budget_bytes;
    s.used_bytes = u.used_bytes;
    s.num_blocks = u.num_blocks;
    s.num_ckpts = u.num_ckpts;
    s.hits = u.hits;
    s.misses = u.misses;
    s.cached_tokens_total = u.cached_tokens_total;
    s.disk_hits = u.disk_hits;
    s.disk_writes = u.disk_writes;
    s.disk_corrupt_rejects = u.disk_corrupt_rejects;
    return s;
}

}  // namespace g2m
