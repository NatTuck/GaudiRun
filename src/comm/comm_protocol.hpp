// SPDX-License-Identifier: Apache-2.0
// Pure-host Gaudi2 RDMA WQE encoders, HLS2 scale-up wiring, 3-link striping,
// Split-Half sizing, collective RegisteredBufferTable, Sync-Manager register
// encoders, GP SOB pool budget, and the Double Hardware Mask Guard
// (zero RDMA/SCAL headers; unit-tested directly on host under Release + UBSan).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g2m::comm_detail {

// -----------------------------------------------------------------------------
// HLS2 8-Card Scale-Up Physical Wiring (/opt/habanalabs/qual/gaudi2/bin/hls2.json)
// Every pair (mod_a, mod_b) has 3 direct 100GbE links (37.5 GB/s uni / 75 GB/s bi).
// External scale-out ports {8, 22, 23} have peer == -1.
// -----------------------------------------------------------------------------
inline constexpr int kHls2Peer[8][24] = {
    {3, 3, 7, 3, 7, 7, 4, 4, -1, 4, 2, 2, 2, 1, 1, 1, 6, 6, 6, 5, 5, 5, -1, -1},
    {2, 2, 6, 2, 6, 6, 5, 5, -1, 5, 7, 7, 7, 0, 0, 0, 3, 3, 3, 4, 4, 4, -1, -1},
    {1, 1, 5, 1, 5, 5, 6, 6, -1, 6, 3, 3, 3, 4, 4, 4, 0, 0, 0, 7, 7, 7, -1, -1},
    {0, 0, 4, 0, 4, 4, 7, 7, -1, 7, 2, 2, 2, 5, 5, 5, 1, 1, 1, 6, 6, 6, -1, -1},
    {7, 7, 3, 7, 3, 3, 0, 0, -1, 0, 5, 5, 5, 2, 2, 2, 6, 6, 6, 1, 1, 1, -1, -1},
    {6, 6, 2, 6, 2, 2, 1, 1, -1, 1, 4, 4, 4, 3, 3, 3, 7, 7, 7, 0, 0, 0, -1, -1},
    {5, 5, 1, 5, 1, 1, 2, 2, -1, 2, 4, 4, 4, 7, 7, 7, 0, 0, 0, 3, 3, 3, -1, -1},
    {4, 4, 0, 4, 0, 0, 3, 3, -1, 3, 1, 1, 1, 6, 6, 6, 5, 5, 5, 2, 2, 2, -1, -1},
};

inline constexpr int kHls2DestPort[8][24] = {
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 16, 17, 18, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 10, 11, 12, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 10, 11, 12, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 16, 17, 18, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
};

// Returns the number of direct HLS2 scale-up links (3 for distinct module IDs in [0..7]),
// ordered consistently by canonical pair order so rank 0 link[k] connects directly to
// rank 1 link[k]!
inline int find_hls2_scaleup_links(uint32_t local_mod, uint32_t peer_mod,
                                   uint32_t local_hw_ports[3],
                                   uint32_t peer_hw_ports[3]) noexcept {
  if (local_mod >= 8u || peer_mod >= 8u || local_mod == peer_mod) return 0;
  // Sort links by the smaller module_id's port index so both endpoints pair link[k] <-> link[k].
  struct Pair { uint32_t loc; uint32_t rem; uint32_t sort_key; };
  Pair pairs[3]{};
  int n = 0;
  for (uint32_t p = 0; p < 24u && n < 3; ++p) {
    if (kHls2Peer[local_mod][p] == static_cast<int>(peer_mod)) {
      const uint32_t dst_p = static_cast<uint32_t>(kHls2DestPort[local_mod][p]);
      const uint32_t key = (local_mod < peer_mod) ? p : dst_p;
      pairs[n++] = Pair{p, dst_p, key};
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (pairs[j].sort_key < pairs[i].sort_key) {
        std::swap(pairs[i], pairs[j]);
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    local_hw_ports[i] = pairs[i].loc;
    peer_hw_ports[i] = pairs[i].rem;
  }
  return n;
}

// Builds the kernel driver's exact dense 0-based HW port -> 1-based IB port mapping
// (drivers/infiniband/hw/hbl/hbl_main.c: hdev->hbl_to_ib_port_map).
// Note: when external scale-out ports {8, 22, 23} are disabled in hw_ports_mask
// (e.g. 0x3FFEFF = 21 active scale-up ports), IB ports are numbered densely 1..21,
// so hw_port 9..21 map to ib_port 9..21 (NOT hw_port + 1!). Disabled ports map to 0.
inline uint32_t build_hw_to_ib_port_map(uint64_t hw_ports_mask,
                                       uint32_t hw_to_ib[24]) noexcept {
  uint32_t ib_port = 0u;
  for (uint32_t hw = 0u; hw < 24u; ++hw) {
    if ((hw_ports_mask & (1ULL << hw)) != 0ULL) {
      hw_to_ib[hw] = ++ib_port;
    } else {
      hw_to_ib[hw] = 0u;
    }
  }
  return ib_port;
}

// Compact peer-array slot for `src_rank` inside a rank-local array that omits the
// destination rank itself (world_size - 1 slots, densely packed in rank order).
inline constexpr uint32_t peer_slot_for(uint32_t dst_rank, uint32_t src_rank) noexcept {
  return (src_rank < dst_rank) ? src_rank : (src_rank - 1u);
}

// -----------------------------------------------------------------------------
// Gaudi2 NIC Doorbell LBU & 32B SWQ / 16B RWQ Hardware Descriptors
// -----------------------------------------------------------------------------
inline constexpr uint64_t kNic0Umr0DbBase = 0x1000007FFD400000ULL;
inline constexpr uint64_t kWqeOpcodeLinear = 2ULL;
inline constexpr uint64_t kWqeCompSob      = 1ULL;  // completion_type = 1 (SOB)
inline constexpr uint32_t kRedBf16Add      = 1u | (0x6u << 1) | (0x0u << 5);  // 0x0D
inline constexpr uint32_t kSuMaxWqeBytes   = 2u * 1024u * 1024u;  // 2 MiB max single WQE

struct alignas(32) Gaudi2SqWqe {
  uint64_t data[4];
};
struct alignas(16) Gaudi2RqWqe {
  uint64_t data[2];
};
static_assert(sizeof(Gaudi2SqWqe) == 32u, "Gaudi2SqWqe must be 32 bytes");
static_assert(sizeof(Gaudi2RqWqe) == 16u, "Gaudi2RqWqe must be 16 bytes");

inline constexpr uint64_t nic_db_lbu(uint32_t hw_port, uint32_t uf_num,
                                     uint32_t regs_off) noexcept {
  const uint32_t db_hw = (uf_num > 0u) ? (uf_num - 1u) : 0u;
  return kNic0Umr0DbBase +
         static_cast<uint64_t>(hw_port / 2u) * 0x80000ULL +
         static_cast<uint64_t>(hw_port % 2u) * 0x20000ULL +
         static_cast<uint64_t>(db_hw / 2u) * 0x1000ULL +
         static_cast<uint64_t>(regs_off & 0xFFFu);
}

inline constexpr Gaudi2SqWqe encode_sq_wqe_sob(uint32_t idx, uint64_t lva, uint64_t rva,
                                               uint32_t bytes, uint64_t rsob_addr,
                                               uint32_t sob_val, uint32_t red_cfg) noexcept {
  Gaudi2SqWqe w{};
  w.data[0] = kWqeOpcodeLinear |
              (static_cast<uint64_t>(idx & 0xFFu) << 8) |
              (static_cast<uint64_t>(red_cfg & 0x1FFFu) << 16) |
              (1ULL << 31) |  // ackreq = 1
              (static_cast<uint64_t>(bytes) << 32);
  w.data[1] = lva;
  w.data[2] = rva;
  w.data[3] = static_cast<uint64_t>(sob_val) |
              ((rsob_addr & 0x7FFFFFFULL) << 32) |
              (kWqeCompSob << 62);
  return w;
}

inline constexpr Gaudi2RqWqe encode_rq_wqe_noop(uint32_t idx, uint32_t bytes) noexcept {
  Gaudi2RqWqe w{};
  w.data[0] = kWqeOpcodeLinear | (static_cast<uint64_t>(idx & 0xFFu) << 8);
  w.data[1] = static_cast<uint64_t>(bytes);
  return w;
}

// Local sender-side ACK completion SOB write (completion_type=1, sob_command=SOB_ADD(1),
// local_sync_object_data=1). Fires on the sender card when the peer RoCE ACK arrives,
// proving the sender NIC has finished reading local HBM and retired this WQE!
inline constexpr Gaudi2RqWqe encode_rq_wqe_local_sob(uint32_t idx, uint32_t bytes,
                                                     uint64_t lsob_addr) noexcept {
  Gaudi2RqWqe w{};
  w.data[0] = kWqeOpcodeLinear |
              (static_cast<uint64_t>(idx & 0xFFu) << 8) |
              (1ULL << 31) |                           // sob_command = SOB_ADD (1)
              ((lsob_addr & 0x7FFFFFFULL) << 32) |     // local_sync_object[26:0]
              (1ULL << 59) |                           // local_sync_object_data = 1
              (kWqeCompSob << 62);                     // completion_type = 1 (SOB)
  w.data[1] = static_cast<uint64_t>(bytes);
  return w;
}

// -----------------------------------------------------------------------------
// 1..3-Link 128B-Aligned Striping & BF16 Split-Half Geometry
// -----------------------------------------------------------------------------
inline int stripe_bytes(size_t total_bytes, int max_links,
                        size_t off[3], size_t len[3]) noexcept {
  off[0] = off[1] = off[2] = 0;
  len[0] = len[1] = len[2] = 0;
  if (total_bytes == 0u) return 0;
  const int nl = std::max(1, std::min(3, max_links));
  if (nl == 1 || total_bytes <= 32768u) {
    len[0] = total_bytes;
    return 1;
  }
  if (nl == 2) {
    const size_t c0 = (total_bytes / 2u) & ~size_t(127u);
    if (c0 == 0u) {
      len[0] = total_bytes;
      return 1;
    }
    len[0] = c0;
    off[1] = c0;
    len[1] = total_bytes - c0;
    return 2;
  }
  const size_t c0 = (total_bytes / 3u) & ~size_t(127u);
  if (c0 == 0u) {
    len[0] = total_bytes;
    return 1;
  }
  len[0] = c0;
  off[1] = c0;
  len[1] = c0;
  off[2] = c0 * 2u;
  len[2] = total_bytes - off[2];
  return 3;
}

inline uint32_t count_striped_wqes(size_t total_bytes, int max_links,
                                   uint32_t max_wqe_bytes = kSuMaxWqeBytes) noexcept {
  size_t off[3]{}, len[3]{};
  const int n = stripe_bytes(total_bytes, max_links, off, len);
  uint32_t total = 0;
  for (int i = 0; i < n; ++i) {
    total += static_cast<uint32_t>((len[i] + max_wqe_bytes - 1u) / max_wqe_bytes);
  }
  return total;
}

// Partition `count` BF16 elements (count >= world_size, world_size in [2, 8]) into
// `world_size` non-empty byte slices [off[r], off[r] + len[r]).
// Aligns the first (world_size - 1) split boundaries to 128B when total_bytes >= 128 * world_size
// for optimal HBM/NIC burst alignment; falls back to even element splits for small messages.
inline void split_chunks_bf16(size_t count, uint32_t world_size,
                              size_t off[8], size_t len[8]) {
  for (uint32_t r = 0u; r < 8u; ++r) {
    off[r] = 0u;
    len[r] = 0u;
  }
  if (world_size < 2u || world_size > 8u) {
    throw std::invalid_argument(
        "Comm: world_size must be in [2, 8] (got " + std::to_string(world_size) + ")");
  }
  if (count < world_size) {
    throw std::invalid_argument(
        "Comm::all_reduce(BF16): count must be >= world_size (" +
        std::to_string(world_size) + ", got " + std::to_string(count) + ")");
  }
  if (count > std::numeric_limits<size_t>::max() / 2u) {
    throw std::invalid_argument("Comm::all_reduce(BF16): count overflows byte size");
  }
  const size_t total_bytes = count * 2u;
  if (total_bytes >= 128u * static_cast<size_t>(world_size)) {
    size_t chunk = (total_bytes / world_size) & ~size_t(127u);
    if (chunk == 0u) chunk = 128u;
    size_t cur = 0u;
    for (uint32_t r = 0u; r + 1u < world_size; ++r) {
      off[r] = cur;
      len[r] = chunk;
      cur += chunk;
    }
    off[world_size - 1u] = cur;
    len[world_size - 1u] = total_bytes - cur;
  } else {
    const size_t q = count / world_size;
    const size_t rem = count % world_size;
    size_t cur = 0u;
    for (uint32_t r = 0u; r < world_size; ++r) {
      const size_t elems = q + (r < rem ? 1u : 0u);
      off[r] = cur;
      len[r] = elems * 2u;
      cur += len[r];
    }
  }
}

// Split `count` BF16 elements (count >= 2, even) into two non-empty halves [0, h0) and [h0, N).
// Aligns the split point to 128B when total bytes >= 256B for optimal HBM/NIC burst alignment.
inline void split_half_bf16(size_t count, size_t& half0_bytes, size_t& half1_bytes) {
  if (count < 2u || (count % 2u) != 0u) {
    throw std::invalid_argument(
        "Comm::all_reduce(BF16): count must be an even integer >= 2 (got " +
        std::to_string(count) + ")");
  }
  size_t off[8]{}, len[8]{};
  split_chunks_bf16(count, 2u, off, len);
  half0_bytes = len[0];
  half1_bytes = len[1];
}

// Disjoint 7-bit hardware scheduler ARC fence block per Comm stream index [0..7].
// Keeps [0..31] for SCAL internal, [32..63] for Compute/PDMA, [64..127] for 8 Comm streams.
inline void comm_fence_ids(uint32_t comm_stream_idx,
                           uint32_t& dep, uint32_t& rtr,
                           uint32_t& p1, uint32_t& p2) noexcept {
  const uint32_t base = 64u + (comm_stream_idx & 7u) * 8u;
  dep = base + 0u;
  rtr = base + 1u;
  p1  = base + 2u;
  p2  = base + 3u;
}

// Static, allocation-free per-link QP depth & 15-bit GP SOB capacity validator
// shared by Eager and Capture pre-flight checks BEFORE any device or graph mutation.
// `chunk_len[r]` gives rank r's shard byte length (AllReduce: split_chunks_bf16;
// RS/AG/A2A: uniform chunk_bytes for all r in [0, world_size)).
inline void validate_static_collective_wqe_budget(
    const char* op_name,
    bool is_two_phase,
    uint32_t rank,
    uint32_t world_size,
    const size_t chunk_len[8],
    const int peer_num_links[8],
    const uint32_t peer_wq_size[8],
    uint32_t max_wqe_bytes = kSuMaxWqeBytes) {
  auto ceil_div_u64 = [](uint64_t num, uint64_t den) noexcept -> uint64_t {
    return (num / den) + ((num % den) != 0ull ? 1ull : 0ull);
  };
  auto striped_wqe_count_u64 = [&](size_t bytes, int max_links) noexcept -> uint64_t {
    size_t off[3]{}, len[3]{};
    const int nl = stripe_bytes(bytes, max_links, off, len);
    uint64_t total = 0ull;
    for (int l = 0; l < nl; ++l) {
      total += ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
    }
    return total;
  };

  uint64_t p1_tx = 0ull, p1_rx = 0ull;
  uint64_t p2_tx = 0ull, p2_rx = 0ull;
  for (uint32_t p = 0u; p < world_size; ++p) {
    if (p == rank) continue;
    const int nlinks = peer_num_links[p];
    const uint32_t wq_cap = peer_wq_size[p];
    uint64_t link_wqes[3] = {1ull, 0ull, 0ull};  // Phase 0 RTR = 1 WQE on link 0

    // Phase 1 TX (send chunk_len[p] to peer p) & RX (receive chunk_len[rank] from peer p)
    {
      size_t off[3]{}, len[3]{};
      const int nl = stripe_bytes(chunk_len[p], nlinks, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
        link_wqes[l] += nw;
        p1_tx += nw;
      }
      p1_rx += striped_wqe_count_u64(chunk_len[rank], nlinks);
    }

    // Optional Phase 2 (AllReduce AllGather): TX chunk_len[rank] -> peer p, RX chunk_len[p]
    if (is_two_phase) {
      size_t off[3]{}, len[3]{};
      const int nl = stripe_bytes(chunk_len[rank], nlinks, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
        link_wqes[l] += nw;
        p2_tx += nw;
      }
      p2_rx += striped_wqe_count_u64(chunk_len[p], nlinks);
    }

    for (int l = 0; l < nlinks; ++l) {
      if (wq_cap <= 4u || link_wqes[l] >= static_cast<uint64_t>(wq_cap - 4u)) {
        throw std::invalid_argument(
            std::string(op_name) + ": single collective requires more WQEs (" +
            std::to_string(link_wqes[l]) + ") than QP depth (" +
            std::to_string(wq_cap) + ")");
      }
    }
  }

  const uint64_t exp_p1 = p1_rx + p1_tx;
  const uint64_t exp_p2 = p2_rx + p2_tx;
  if (exp_p1 == 0ull || exp_p1 > 0x7FFFull || exp_p2 > 0x7FFFull) {
    throw std::invalid_argument(
        std::string(op_name) + ": message exceeds 15-bit GP SOB WQE count");
  }
}

// Static, allocation-free QP depth & 15-bit GP SOB validator for Broadcast(root).
inline void validate_static_broadcast_wqe_budget(
    uint32_t rank,
    uint32_t world_size,
    uint32_t root,
    size_t bytes,
    const int peer_num_links[8],
    const uint32_t peer_wq_size[8],
    uint32_t max_wqe_bytes = kSuMaxWqeBytes) {
  auto ceil_div_u64 = [](uint64_t num, uint64_t den) noexcept -> uint64_t {
    return (num / den) + ((num % den) != 0ull ? 1ull : 0ull);
  };
  if (rank == root) {
    uint64_t p1_tx = 0ull;
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      const int nlinks = peer_num_links[p];
      const uint32_t wq_cap = peer_wq_size[p];
      size_t off[3]{}, len[3]{};
      const int nl = stripe_bytes(bytes, nlinks, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
        if (wq_cap <= 4u || nw >= static_cast<uint64_t>(wq_cap - 4u)) {
          throw std::invalid_argument(
              "Comm::broadcast: message requires more WQEs (" + std::to_string(nw) +
              ") than QP depth (" + std::to_string(wq_cap) + ")");
        }
        p1_tx += nw;
      }
    }
    if (p1_tx == 0ull || p1_tx > 0x7FFFull) {
      throw std::invalid_argument(
          "Comm::broadcast: message exceeds 15-bit GP SOB WQE count");
    }
  } else {
    const int nlinks = peer_num_links[root];
    const uint32_t wq_cap = peer_wq_size[root];
    if (wq_cap <= 4u) {
      throw std::invalid_argument("Comm::broadcast: invalid QP depth");
    }
    size_t off[3]{}, len[3]{};
    const int nl = stripe_bytes(bytes, nlinks, off, len);
    uint64_t p1_rx = 0ull;
    for (int l = 0; l < nl; ++l) {
      p1_rx += ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
    }
    if (p1_rx == 0ull || p1_rx > 0x7FFFull) {
      throw std::invalid_argument(
          "Comm::broadcast: message exceeds 15-bit GP SOB WQE count");
    }
  }
}

// -----------------------------------------------------------------------------
// Collective Registered Buffer Table (Zero Silent Staging — Fail-Fast Lookup)
// -----------------------------------------------------------------------------
class RegisteredBufferTable {
 public:
  struct Entry {
    uint64_t local_va = 0;
    size_t bytes = 0;
    std::vector<uint64_t> peer_vas;  // indexed by rank [0 .. world_size - 1]
  };

  void register_entry(uint64_t local_va, size_t bytes, std::vector<uint64_t> peer_vas) {
    if (local_va == 0u || bytes == 0u) {
      throw std::invalid_argument(
          "Comm::register_buffer: dev_addr and bytes must be non-zero");
    }
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      throw std::invalid_argument(
          "Comm::register_buffer: address range [dev_addr, dev_addr + bytes) overflows uint64");
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      const uint64_t e_end = e.local_va + e.bytes;
      if (local_va < e_end && e.local_va < end) {
        throw std::invalid_argument(
            "Comm::register_buffer: range overlaps an already registered buffer");
      }
    }
    entries_.push_back(Entry{local_va, bytes, std::move(peer_vas)});
  }

  void unregister_entry(uint64_t local_va) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->local_va == local_va) {
        entries_.erase(it);
        return;
      }
    }
    throw std::invalid_argument(
        "Comm::unregister_buffer: address is not registered");
  }

  bool is_registered(uint64_t local_va, size_t bytes) const noexcept {
    if (local_va == 0u || bytes == 0u) return false;
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) return false;
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      if (local_va >= e.local_va && end <= e.local_va + e.bytes) {
        return true;
      }
    }
    return false;
  }

  // Lookup result for `[local_va, local_va + bytes)` in the collective registration table.
  enum class LookupStatus : uint8_t {
    NotRegistered = 0,       // Completely disjoint from all registered entries
    Hit = 1,                 // Fully covered by one registered entry -> out_peer_vas populated
    OutOfBoundsOverflow = 2, // Partially overlaps a registered entry (sub-slice OOB!)
  };

  LookupStatus try_resolve_all_peer_vas(uint64_t local_va, size_t bytes,
                                        uint32_t world_size,
                                        uint64_t* out_peer_vas) const noexcept {
    if (local_va == 0u || bytes == 0u) return LookupStatus::NotRegistered;
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      return LookupStatus::OutOfBoundsOverflow;
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      const uint64_t e_end = e.local_va + e.bytes;
      if (local_va < e_end && e.local_va < end) {
        if (local_va >= e.local_va && end <= e_end && e.peer_vas.size() >= world_size) {
          const uint64_t off = local_va - e.local_va;
          for (uint32_t r = 0u; r < world_size; ++r) {
            out_peer_vas[r] = e.peer_vas[r] + off;
          }
          return LookupStatus::Hit;
        }
        return LookupStatus::OutOfBoundsOverflow;
      }
    }
    return LookupStatus::NotRegistered;
  }

  // Resolves `[local_va, local_va + bytes)` to the peer rank's corresponding device VA.
  // Fails fast with std::invalid_argument if unregistered or out-of-bounds.
  uint64_t resolve_peer_va(uint64_t local_va, size_t bytes, uint32_t peer_rank,
                           const char* role = "buffer") const {
    if (local_va == 0u || bytes == 0u) {
      throw std::invalid_argument(
          std::string("Comm: null or empty ") + role + " address");
    }
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      throw std::invalid_argument(
          std::string("Comm: ") + role + " address range overflows uint64");
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      if (local_va >= e.local_va && end <= e.local_va + e.bytes) {
        if (peer_rank >= e.peer_vas.size() || e.peer_vas[peer_rank] == 0u) {
          throw std::runtime_error(
              std::string("Comm: missing peer VA for registered ") + role);
        }
        const uint64_t rel_off = local_va - e.local_va;
        return e.peer_vas[peer_rank] + rel_off;
      }
    }
    throw std::invalid_argument(
        std::string("Comm: ") + role +
        " range is not covered by any buffer registered via Comm::register_buffer() "
        "(g2m never inserts hidden staging copies on the hot path)");
  }

  size_t size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
  }

 private:
  mutable std::mutex mu_;
  std::vector<Entry> entries_;
};

// -----------------------------------------------------------------------------
// Gaudi2 Sync Manager OBJS handles & register encodings (specs/gaudi2/asic_reg)
// -----------------------------------------------------------------------------
struct SobRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint32_t domain = 0;

  constexpr bool valid() const noexcept { return sm_base != 0; }
  constexpr uint64_t mmio_addr(uint32_t offset = 0) const noexcept {
    return sm_base + static_cast<uint64_t>(so_idx + offset) * 4ULL;
  }
};

struct MonRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t mon_idx = 0;
  uint32_t count = 0;
  uint32_t domain = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && count > 0; }
};

struct LongSoRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint64_t target = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && target > 0; }
};

// Gaudi2 Sync Manager OBJS MMIO bases & register offsets (specs/gaudi2/asic_reg).
inline constexpr uint64_t kDcoreSmBases[4] = {
    0x1000007FFC100000ULL,  // DCORE0_SYNC_MNGR_OBJS
    0x1000007FFC300000ULL,  // DCORE1_SYNC_MNGR_OBJS
    0x1000007FFC500000ULL,  // DCORE2_SYNC_MNGR_OBJS
    0x1000007FFC700000ULL,  // DCORE3_SYNC_MNGR_OBJS
};
inline constexpr uint32_t kSw67146WaSob    = 8184u;
inline constexpr uint64_t kMonPayAddrLOff  = 0x08000ULL;
inline constexpr uint64_t kMonPayAddrHOff  = 0x0A000ULL;
inline constexpr uint64_t kMonPayDataOff   = 0x0C000ULL;
inline constexpr uint64_t kMonArmOff       = 0x0E000ULL;
inline constexpr uint64_t kMonConfigOff    = 0x10000ULL;

inline constexpr uint32_t to_lbu_addr(uint64_t mmio_addr) noexcept {
  return static_cast<uint32_t>(mmio_addr & 0xFFFFFFFFULL);
}

inline constexpr uint64_t sm_mon_addrl(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayAddrLOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_addrh(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayAddrHOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_data(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayDataOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_arm(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonArmOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_cfg(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonConfigOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}

// Pure constexpr Gaudi2 SM register encodings (unit-tested on host).
inline constexpr uint32_t encode_sob_set(uint16_t val, bool is_long = false) noexcept {
  return (static_cast<uint32_t>(val) & 0x7FFFu) | (is_long ? (1u << 24) : 0u);
}

inline constexpr uint32_t encode_sob_add(int16_t delta, bool is_long = false) noexcept {
  // Gaudi2 SOB_OBJ[15:0] is signed 16-bit two's complement when bit 31 (inc) is set.
  return (static_cast<uint32_t>(static_cast<uint16_t>(delta)) & 0xFFFFu) |
         (is_long ? (1u << 24) : 0u) | (1u << 31);
}

inline constexpr uint32_t encode_mon_config(uint32_t so_idx, uint32_t wr_num_m1,
                                            bool is_long) noexcept {
  const uint32_t long_high_group = (is_long && ((so_idx & 4u) != 0u)) ? (1u << 31) : 0u;
  return (is_long ? 1u : 0u) |
         ((wr_num_m1 & 3u) << 5) |
         (((so_idx >> 11) & 0xFu) << 16) |
         long_high_group;
}

inline constexpr uint32_t encode_mon_arm_ge(uint32_t so_idx, uint16_t sod) noexcept {
  // sid[7:0] | mask[15:8] (0 = active bit) | sop[16] (0 = >=) | sod[31:17]
  const uint32_t mask = (~(1u << (so_idx & 7u))) & 0xFFu;
  return ((so_idx >> 3) & 0xFFu) | (mask << 8) |
         ((static_cast<uint32_t>(sod) & 0x7FFFu) << 17);
}

inline constexpr uint32_t encode_mon_arm_long_hi(uint16_t hi15) noexcept {
  return (static_cast<uint32_t>(hi15) & 0x7FFFu) << 17;
}

inline constexpr uint32_t encode_fence_update_payload(uint32_t fence_id) noexcept {
  // opcode[1:0] = MON_EXP_FENCE_UPDATE (0) | fence_id[8:2] (6-bit Compute, 7-bit Scaleout)
  return (fence_id & 0x7Fu) << 2;
}

inline constexpr uint32_t encode_fence_wait_cmd(uint32_t fence_id, uint32_t target) noexcept {
  // opcode[4:0] = FENCE_WAIT (0) | fence_id[11:5] | target[17:12]
  return ((fence_id & 0x7Fu) << 5) | ((target & 0x3Fu) << 12);
}

// -----------------------------------------------------------------------------
// GP SOB Pool Budget (SM1 network_gp_sos_3 has 256 entries)
// -----------------------------------------------------------------------------
inline constexpr uint32_t kNumSyncSlots = 8u;
inline constexpr uint32_t kSobsPerSlot = 3u;
inline constexpr uint32_t kExtraD2dSobs = 1u;
inline constexpr uint32_t kSobsPerComm = kNumSyncSlots * kSobsPerSlot + kExtraD2dSobs;  // 25
inline constexpr uint32_t kMaxCommsPerDevice = 8u;
inline constexpr uint32_t kMaxNetworkGpSobPool = 256u;
static_assert(kSobsPerComm == 25u, "Expected 25 GP SOBs per Comm");
static_assert(kMaxCommsPerDevice * kSobsPerComm <= kMaxNetworkGpSobPool,
              "8 concurrent Comms must fit inside SM1 256-entry network_gp_sos_3 pool");

// -----------------------------------------------------------------------------
// Double Hardware Mask Guard (pure host, fail-fast before any device access)
// -----------------------------------------------------------------------------
namespace comm_mask_detail {

// Allocation-free 0x-prefixed lowercase hex formatter for error messages.
inline std::string hex32(uint32_t value) {
  static const char kDigits[] = "0123456789abcdef";
  std::string out = "0x";
  bool started = false;
  for (int shift = 28; shift >= 0; shift -= 4) {
    const uint32_t nibble = (value >> shift) & 0xFu;
    if (nibble != 0u || started || shift == 0) {
      out.push_back(kDigits[nibble]);
      started = true;
    }
  }
  return out;
}

}  // namespace comm_mask_detail

// Rejects any allowed_card_mask that is empty, names modules outside the 8-card
// HLS2 scale-up domain [0..7], or (without the explicit opt-in) reaches modules [4..7].
inline void validate_allowed_card_mask(uint32_t allowed_card_mask,
                                       bool allow_all_modules = false) {
  if (allowed_card_mask == 0u) {
    throw std::invalid_argument(
        "Comm: allowed_card_mask must be non-zero (at least one hardware module "
        "must be permitted)");
  }
  if ((allowed_card_mask & ~0xFFu) != 0u) {
    throw std::invalid_argument(
        "Comm: allowed_card_mask " + comm_mask_detail::hex32(allowed_card_mask) +
        " sets bits outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if (!allow_all_modules && (allowed_card_mask & ~0x0Fu) != 0u) {
    throw std::invalid_argument(
        "Comm: allowed_card_mask " + comm_mask_detail::hex32(allowed_card_mask) +
        " permits hardware modules [4..7]; pass allow_all_modules=true to opt in");
  }
}

// Rejects any collective topology whose local or peer module IDs are out of the
// HLS2 domain, outside allowed_card_mask, or duplicated.
inline void validate_comm_topology_mask(uint32_t local_mod, const uint32_t* mods,
                                        uint32_t world_size, uint32_t allowed_card_mask,
                                        bool allow_all_modules = false) {
  validate_allowed_card_mask(allowed_card_mask, allow_all_modules);
  if (world_size < 2u || world_size > 8u) {
    throw std::invalid_argument(
        "Comm: world_size must be in [2, 8] (got " + std::to_string(world_size) + ")");
  }
  if (mods == nullptr) {
    throw std::invalid_argument("Comm: module ID array must not be null");
  }
  if (local_mod >= 8u) {
    throw std::invalid_argument(
        "Comm: local module ID " + std::to_string(local_mod) +
        " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((allowed_card_mask & (1u << local_mod)) == 0u) {
    throw std::invalid_argument(
        "Comm: local module ID " + std::to_string(local_mod) +
        " is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }
  for (uint32_t r = 0u; r < world_size; ++r) {
    const uint32_t mod = mods[r];
    if (mod >= 8u) {
      throw std::invalid_argument(
          "Comm: rank " + std::to_string(r) + " module ID " + std::to_string(mod) +
          " is outside the 8-module HLS2 scale-up domain [0..7]");
    }
    if ((allowed_card_mask & (1u << mod)) == 0u) {
      throw std::invalid_argument(
          "Comm: rank " + std::to_string(r) + " module ID " + std::to_string(mod) +
          " is not permitted by allowed_card_mask " +
          comm_mask_detail::hex32(allowed_card_mask));
    }
    for (uint32_t prev = 0u; prev < r; ++prev) {
      if (mods[prev] == mod) {
        throw std::invalid_argument(
            "Comm: ranks " + std::to_string(prev) + " and " + std::to_string(r) +
            " both map to module ID " + std::to_string(mod) +
            " (duplicate module IDs are not a valid HLS2 topology)");
      }
    }
  }
}

// Rejects any HLS2 physical port that is out of range, is an external scale-out port
// with no in-cart peer, or reaches a module outside allowed_card_mask.
inline void validate_hls2_port_allowed(uint32_t local_mod, uint32_t hw_port,
                                       uint32_t allowed_card_mask) {
  if (local_mod >= 8u || hw_port >= 24u) {
    throw std::invalid_argument(
        "Comm: HLS2 port guard: local_mod=" + std::to_string(local_mod) +
        ", hw_port=" + std::to_string(hw_port) + " is out of range ([0..7], [0..23])");
  }
  const int peer_mod = kHls2Peer[local_mod][hw_port];
  if (peer_mod < 0) {
    throw std::invalid_argument(
        "Comm: HLS2 port guard: hw_port " + std::to_string(hw_port) + " on module " +
        std::to_string(local_mod) + " is an external scale-out port with no in-cart peer");
  }
  const uint32_t peer = static_cast<uint32_t>(peer_mod);
  if ((allowed_card_mask & (1u << peer)) == 0u) {
    throw std::invalid_argument(
        "Comm: HLS2 port guard: hw_port " + std::to_string(hw_port) + " on module " +
        std::to_string(local_mod) + " reaches module " + std::to_string(peer) +
        " which is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }
}

}  // namespace g2m::comm_detail
