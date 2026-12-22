// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 collective backend (CommBackend::Native).
//
// Architecture
//   * Per-peer HLS2 scale-up QPs (3 x 100GbE links, 32B SQ / 16B RQ WQEs) are
//     driven directly from host memory; each data WQE carries both a remote
//     completion SOB (proves remote arrival into the peer's recv buffer) and a
//     local RoCE-ACK SOB (proves local NIC retirement of the send read).
//   * All synchronisation is emitted into a private `scaleout_send` SCAL ARC
//     command ring (1 MiB host_shared CCB): LBW doorbell writes, GP SOB
//     monitors (SM1), chained SM3 Long SO monitors (60-bit, 4 x 15-bit), and
//     scheduler FENCE_WAITs. One SCAL submit drives a whole collective.
//   * The comm stream persists a monotonic 60-bit SM3 Long SO; every collective
//     bumps it once (`+1`), which is what `record_long_so()` publishes so a
//     DirectPlan can chain after the collective with zero host waits.
//   * Out-of-place local self-copies (own shard -> own recv slot) are issued as
//     PDMA DEV2DEV batches on the `scaleout_send` ARC `PDMA_0` queue 1 so
//     they overlap the RDMA push. For collectives where a peer's accumulation
//     lands on our recv buffer (all_reduce / reduce_scatter / reduce root) the
//     self-copy is drained *before* the RTR barrier is rung.
//   * Small BF16 all-reduce (<= 64 KiB) uses a 1-RTT Direct-Inbox push into the
//     peer inbox ring followed by a cached DirectPlan TPC reduction kernel.

#include "native_comm_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "comm_protocol.hpp"
#include "hbl_transport.hpp"

#include "gaudi2_direct/hcl/gaudi2_arc_sched_packets.h"
#include "gaudi2_direct/hcl/scal.h"

#include "g2m/direct_mme.hpp"

namespace g2m {

namespace {

using comm_detail::Gaudi2RqWqe;
using comm_detail::Gaudi2SqWqe;
using comm_detail::HblTransport;
using comm_detail::LongSoRef;
using comm_detail::MonRef;
using comm_detail::QpLink;
using comm_detail::SobRef;

constexpr uint32_t kMaxWorldSize = 8u;
constexpr uint32_t kQpWqSize = 2048u;
constexpr uint32_t kMaxRoundCcbBytes = 8192u;
constexpr uint32_t kRtrMsgBytes = 16u;
constexpr size_t kInboxRowBytes = 65536u;
constexpr uint32_t kInboxRowElems = 32768u;
constexpr size_t kSmallArMaxBytes = 65536u;
constexpr uint32_t kSmallArSingleLinkBytes = 16384u;
constexpr uint32_t kCommCcbBytes = 1024u * 1024u;
constexpr uint32_t kD2dBatchMax = 4u;
constexpr uint32_t kLongSoPrefixFloor = 128u;
constexpr uint32_t kLongSoAlign = 8u;
constexpr uint32_t kLongMonAlign = 4u;
constexpr uint32_t kLongMonPerStream = 4u;
constexpr uint32_t kSm3LongSoCount = 8192u;
constexpr uint64_t kWaitTimeoutUs = 10'000'000ULL;

inline void host_wqe_sfence() noexcept {
  std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#endif
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
  if (a <= 1u) return v;
  return ((v + a - 1u) / a) * a;
}

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len, uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  return (a0 <= b0) ? ((b0 - a0) < a_len) : ((a0 - b0) < b_len);
}

inline size_t checked_mul(size_t a, size_t b, const char* op) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(op) + ": byte size overflows size_t");
  }
  return a * b;
}

// Element sizes for the HCCL data types the native backend can carry verbatim.
inline size_t hccl_dtype_bytes(hcclDataType_t dtype) noexcept {
  switch (dtype) {
    case hcclInt8:
    case hcclUint8:
      return 1u;
    case hcclFloat16:
    case hcclBfloat16:
      return 2u;
    case hcclInt32:
    case hcclUint32:
    case hcclFloat32:
      return 4u;
    case hcclInt64:
    case hcclUint64:
    case hcclFloat64:
      return 8u;
    default:
      return 0u;
  }
}

inline size_t dtype_bytes_checked(hcclDataType_t dtype, const char* op) {
  const size_t eb = hccl_dtype_bytes(dtype);
  if (eb == 0u) {
    throw std::invalid_argument(std::string(op) +
                                ": unsupported hcclDataType_t for the native backend");
  }
  return eb;
}

// -----------------------------------------------------------------------------
// Private SCAL ARC command-ring writer (one physical stream + its host CCB)
// -----------------------------------------------------------------------------
struct ArcCcb {
  scal_stream_handle_t stream = nullptr;
  scal_buffer_handle_t buf = nullptr;
  uint8_t* host = nullptr;
  uint32_t size = 0u;
  uint32_t pi = 0u;
  uint32_t submitted_pi = 0u;
  uint32_t cmd_align = 256u;
  uint32_t sub_align = 2u;
  uint8_t nop_opcode = 0u;
  uint64_t dccm_msg_q_addr = 0u;
  bool pad_to_cmd_align = false;
  std::string name;

  void open(scal_handle_t scal, const char* stream_name, uint32_t ccb_bytes, uint8_t nop,
            scal_pool_handle_t host_pool, bool pad_cmd_align, bool high_priority) {
    name = stream_name;
    nop_opcode = nop;
    pad_to_cmd_align = pad_cmd_align;
    if (scal_get_stream_handle_by_name(scal, stream_name, &stream) != SCAL_SUCCESS || !stream) {
      throw std::runtime_error(std::string("native_comm: SCAL stream '") + stream_name +
                               "' not found (SCAL_CONFIG_FILE_PATH must select the g2m config)");
    }
    if (scal_allocate_aligned_buffer(host_pool, uint64_t(ccb_bytes), 4096u, &buf) != SCAL_SUCCESS ||
        !buf) {
      throw std::runtime_error(std::string("native_comm: host_shared CCB allocation failed for '") +
                               stream_name + "' (" + std::to_string(ccb_bytes) + " bytes)");
    }
    scal_buffer_info_t bi{};
    if (scal_buffer_get_info(buf, &bi) != SCAL_SUCCESS || !bi.host_address) {
      (void)scal_free_buffer(buf);
      buf = nullptr;
      throw std::runtime_error(std::string("native_comm: CCB buffer info unavailable for '") +
                               stream_name + "'");
    }
    host = static_cast<uint8_t*>(bi.host_address);
    size = ccb_bytes;
    std::memset(host, 0, size);
    if (scal_stream_set_commands_buffer(stream, buf) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("native_comm: scal_stream_set_commands_buffer('") +
                               stream_name + "') failed");
    }
    if (high_priority &&
        scal_stream_set_priority(stream, SCAL_HIGH_PRIORITY_STREAM) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("native_comm: scal_stream_set_priority('") +
                               stream_name + "') failed");
    }
    struct {
      scal_stream_info_t info;
      unsigned char pad[512];
    } st{};
    if (scal_stream_get_info(stream, &st.info) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("native_comm: scal_stream_get_info('") + stream_name +
                               "') failed");
    }
    cmd_align = st.info.command_alignment ? st.info.command_alignment : 256u;
    sub_align = st.info.submission_alignment ? st.info.submission_alignment : 2u;
    pi = st.info.current_pi;
    submitted_pi = pi;
    if (st.info.scheduler_handle) {
      struct {
        scal_control_core_infoV2_t info;
        unsigned char pad[128];
      } c2{};
      if (scal_control_core_get_infoV2(st.info.scheduler_handle, &c2.info) == SCAL_SUCCESS) {
        dccm_msg_q_addr = c2.info.dccm_message_queue_address;
      } else {
        struct {
          scal_control_core_info_t info;
          unsigned char pad[128];
        } c1{};
        if (scal_control_core_get_info(st.info.scheduler_handle, &c1.info) == SCAL_SUCCESS) {
          dccm_msg_q_addr = c1.info.dccm_message_queue_address;
        }
      }
    }
  }

  void close() noexcept {
    if (buf) {
      (void)scal_free_buffer(buf);
      buf = nullptr;
    }
    host = nullptr;
    stream = nullptr;
    pi = 0u;
    submitted_pi = 0u;
  }

  void write_nop_padding(uint32_t pad_bytes) {
    if (pad_bytes == 0u) return;
    if ((pad_bytes % 4u) != 0u) {
      throw std::runtime_error("native_comm: CCB NOP padding must be 4-byte aligned");
    }
    const uint32_t off = pi & (size - 1u);
    sched_arc_cmd_nop_t nop{};
    nop.opcode = nop_opcode;
    nop.padding_count = (pad_bytes / 4u) - 1u;
    std::memcpy(host + off, &nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
      std::memset(host + off + sizeof(nop), 0, pad_bytes - sizeof(nop));
    }
    pi += pad_bytes;
  }

  void push_cmd(const void* cmd, uint32_t bytes) {
    if (bytes == 0u || (bytes % 4u) != 0u || bytes > cmd_align) {
      throw std::invalid_argument("native_comm: invalid ARC CCB command size");
    }
    const uint32_t in_chunk = pi & (cmd_align - 1u);
    if (in_chunk != 0u && in_chunk + bytes > cmd_align) {
      write_nop_padding(cmd_align - in_chunk);
    }
    const uint32_t off = pi & (size - 1u);
    std::memcpy(host + off, cmd, bytes);
    pi += bytes;
  }

  void lbw(uint64_t mmio_addr, uint32_t data) {
    sched_arc_cmd_lbw_write_t cmd{};
    cmd.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;  // == 1 on Compute, PDMA and Scaleout ARCs
    cmd.dst_addr = comm_detail::to_lbu_addr(mmio_addr);
    cmd.src_data = data;
    push_cmd(&cmd, sizeof(cmd));
  }

  void fence_wait(uint32_t fence_id, uint32_t target) {
    if (target == 0u || target > 63u) {
      throw std::invalid_argument("native_comm: scheduler FENCE_WAIT target out of [1..63]");
    }
    const uint32_t raw = comm_detail::encode_fence_wait_cmd(fence_id, target);
    push_cmd(&raw, sizeof(raw));
  }

  void submit() {
    if (pi == submitted_pi) return;
    const uint32_t align = pad_to_cmd_align ? std::max(cmd_align, sub_align) : sub_align;
    if (align > 1u) {
      const uint32_t rem = pi % align;
      if (rem != 0u) write_nop_padding(align - rem);
    }
    std::atomic_thread_fence(std::memory_order_release);
    const int rc = scal_stream_submit(stream, pi, sub_align);
    if (rc != SCAL_SUCCESS) {
      throw std::runtime_error("native_comm: scal_stream_submit('" + name + "') failed rc=" +
                               std::to_string(rc));
    }
    submitted_pi = pi;
  }
};

// -----------------------------------------------------------------------------
// Same-node 4 KiB unlinked /dev/shm page for sub-microsecond peer recv VA
// exchange on unregistered buffers.
// -----------------------------------------------------------------------------
struct ShmVaSlot {
  alignas(64) uint64_t addr[kMaxWorldSize];
  uint64_t bytes[kMaxWorldSize];
  std::atomic<uint64_t> epoch[kMaxWorldSize];
};

struct ShmVaPage {
  static constexpr size_t kSlots = 4u;
  ShmVaSlot slots[kSlots];
};
static_assert(sizeof(ShmVaPage) <= 4096u, "ShmVaPage must fit in one 4 KiB page");

struct HandshakePacket {
  uint32_t rank = 0;
  uint32_t module_id = 0;
  // qpn[peer_rank][link] = local QP number this rank created towards `peer_rank` on `link`.
  uint32_t qpn[kMaxWorldSize][3]{};
  uint64_t rtr_dummy_va = 0;
  uint64_t inbox_va = 0;
  uint64_t rtr_sob_addr[comm_detail::kNumSyncSlots]{};
  uint64_t p1_sob_addr[comm_detail::kNumSyncSlots]{};
  uint64_t p2_sob_addr[comm_detail::kNumSyncSlots]{};
  char shm_path[64]{};
};
static_assert(sizeof(HandshakePacket) <= 1024u,
              "HandshakePacket must fit in one OOB allgather chunk (1024 B/rank)");

struct RegBufExchange {
  uint64_t dev_addr = 0;
  uint64_t bytes = 0;
};

struct P2pRecvPkt {
  uint32_t count = 0;
  uint32_t from[kMaxWorldSize]{};
  uint64_t addr[kMaxWorldSize]{};
  uint64_t bytes[kMaxWorldSize]{};
};
static_assert(sizeof(P2pRecvPkt) <= 1024u, "P2pRecvPkt must fit in one OOB allgather chunk");

// Process-local Comm slot registry: kMaxCommsPerDevice disjoint 25-GP-SOB budget
// partitions inside SM1 network_gp_sos_3 (8 * 25 = 200 <= 256 entries).
std::mutex& comm_slot_mu() {
  static std::mutex mu;
  return mu;
}

uint32_t& comm_slot_bits() {
  static uint32_t bits = 0u;
  return bits;
}

uint32_t acquire_comm_slot() {
  std::lock_guard<std::mutex> lk(comm_slot_mu());
  uint32_t& bits = comm_slot_bits();
  for (uint32_t i = 0u; i < comm_detail::kMaxCommsPerDevice; ++i) {
    if ((bits & (1u << i)) == 0u) {
      bits |= (1u << i);
      return i;
    }
  }
  throw std::runtime_error(
      "native_comm: all " + std::to_string(comm_detail::kMaxCommsPerDevice) +
      " per-device scaleout_send streams are already in use");
}

void release_comm_slot(uint32_t idx) noexcept {
  std::lock_guard<std::mutex> lk(comm_slot_mu());
  if (idx < comm_detail::kMaxCommsPerDevice) {
    comm_slot_bits() &= ~(1u << idx);
  }
}

// Queries an SOB pool; returns false when the pool does not exist or is unreadable.
bool query_so_pool(scal_handle_t scal, const char* name, scal_so_pool_info& out) {
  scal_so_pool_handle_t h = nullptr;
  if (scal_get_so_pool_handle_by_name(scal, name, &h) != SCAL_SUCCESS || !h) return false;
  struct {
    scal_so_pool_info info;
    char pad[256];
  } buf{};
  if (scal_so_pool_get_info(h, &buf.info) != SCAL_SUCCESS) return false;
  out = buf.info;
  return true;
}

bool query_mon_pool(scal_handle_t scal, const char* name, scal_monitor_pool_info& out) {
  scal_monitor_pool_handle_t h = nullptr;
  if (scal_get_so_monitor_handle_by_name(scal, name, &h) != SCAL_SUCCESS || !h) return false;
  struct {
    scal_monitor_pool_info info;
    char pad[256];
  } buf{};
  if (scal_monitor_pool_get_info(h, &buf.info) != SCAL_SUCCESS) return false;
  out = buf.info;
  return true;
}

// Long SO entries owned by SCAL completion groups that must never be reclaimed.
uint32_t long_so_reserved_prefix(scal_handle_t scal, const scal_so_pool_info& lso) {
  static constexpr const char* kKnownCgs[] = {
      "compute_completion_queue0",
      "compute_completion_queue1",
      "compute_completion_queue2",
      "pdma_rx_completion_queue0",
      "pdma_rx_completion_queue1",
      "pdma_rx_completion_queue2",
      "pdma_tx_completion_queue0",
      "pdma_tx_completion_queue1",
      "pdma_tx_completion_queue2",
      "pdma_tx_commands_completion_queue0",
      "pdma_tx_commands_completion_queue1",
      "pdma_tx_commands_completion_queue2",
      "pdma_device2device_completion_queue0",
      "pdma_device2device_completion_queue1",
      "pdma_device2device_completion_queue2",
      "network_scaleup_init_completion_queue0",
  };
  uint32_t reserved_end = lso.baseIdx;
  for (const char* cg_name : kKnownCgs) {
    scal_comp_group_handle_t cg = nullptr;
    if (scal_get_completion_group_handle_by_name(scal, cg_name, &cg) != SCAL_SUCCESS || !cg) {
      continue;
    }
    struct {
      scal_completion_group_infoV3_t info;
      char pad[256];
    } cgi{};
    if (scal_completion_group_get_infoV3(cg, &cgi.info) != SCAL_SUCCESS) continue;
    if (cgi.info.long_so_sm == lso.smIndex && cgi.info.long_so_index >= lso.baseIdx &&
        cgi.info.long_so_index < lso.baseIdx + lso.size) {
      reserved_end = std::max(reserved_end, cgi.info.long_so_index + 8u);
    }
  }
  uint32_t prefix = reserved_end - lso.baseIdx;
  if (prefix < kLongSoPrefixFloor && lso.size > 192u) prefix = kLongSoPrefixFloor;
  prefix = align_up_u32(prefix, kLongSoAlign);
  return std::min(prefix, lso.size);
}

}  // namespace

// =============================================================================
// GaudiRtCommBackend::Impl
// =============================================================================
struct GaudiRtCommBackend::Impl {
  struct PeerConn {
    uint32_t module_id = 0;
    int num_links = 0;
    std::array<QpLink, 3> links{};
    uint64_t rtr_dummy_va = 0;
    uint64_t inbox_va = 0;
    std::array<uint64_t, comm_detail::kNumSyncSlots> rtr_sob_addr{};
    std::array<uint64_t, comm_detail::kNumSyncSlots> p1_sob_addr{};
    std::array<uint64_t, comm_detail::kNumSyncSlots> p2_sob_addr{};
  };

  struct RoundRecord {
    uint64_t target = 0;
    uint32_t ccb_pi_start = 0;
    std::array<std::array<uint64_t, 3>, kMaxWorldSize> posted_end{};
  };

  struct D2dCopySpec {
    uint64_t src = 0u;
    uint64_t dst = 0u;
    size_t bytes = 0u;
    bool valid() const noexcept { return bytes > 0u && src != dst; }
  };

  struct PeerXfer {
    uint32_t peer = 0;
    uint64_t lva = 0;
    uint64_t rva = 0;
    size_t bytes = 0;
    uint32_t red_cfg = 0;
  };

  struct PendingDb {
    uint64_t db_lbu = 0;
    uint32_t sq_pi = 0;
    uint32_t qpn = 0;
  };

  struct InboxPlanKey {
    bool valid = false;
    uint64_t send = 0;
    uint64_t recv = 0;
    size_t count = 0;
  };

  // ---- immutable configuration -------------------------------------------
  const Device* dev = nullptr;
  ShmCoord* coord = nullptr;
  uint32_t rank = 0;
  uint32_t world_size = 2;
  int tier = 1;
  bool hw_chain_supported = false;
  uint32_t my_mod = 0;
  uint32_t allowed_mask = 0;
  bool allow_all = false;
  int core_fd = -1;
  scal_handle_t scal = nullptr;
  scal_pool_handle_t host_pool = nullptr;
  uint32_t comm_idx = 0;
  // mutable: QP WQE ring writes and `sq_pi` advance on every const collective.
  mutable std::array<PeerConn, kMaxWorldSize> peers{};

  // ---- hardware sync resources -------------------------------------------
  SobRef sob_base{};          // SM1, 25 contiguous GP SOBs: 8*3 slot SOBs + d2d SOB
  SobRef d2d_sob{};           // SM1, GP SOB #24 of this comm's partition
  MonRef gp_mon{};            // SM1, one GP monitor shared by all slot/d2d waits
  uint32_t comm_long_so_idx = 0u;
  uint32_t long_mon_comm = 0u;  // SM3, 4 chained monitors for the comm stream
  uint64_t wa_sob_addr = 0u;    // DCORE0 SW-67146 workaround SOB
  volatile uint32_t* sm3_objs = nullptr;

  uint32_t fence_dep = 64u;
  uint32_t fence_rtr = 65u;
  uint32_t fence_p1 = 66u;
  uint32_t fence_p2 = 67u;

  // ---- streams ------------------------------------------------------------
  mutable ArcCcb comm;

  // ---- device buffers -----------------------------------------------------
  mutable DeviceBuffer rtr_dummy_buf;
  mutable DeviceBuffer inbox_buf;

  // ---- mutable runtime state ---------------------------------------------
  mutable std::array<std::array<uint64_t, 3>, kMaxWorldSize> posted_wqes{};
  mutable std::array<std::array<uint64_t, 3>, kMaxWorldSize> retired_wqes{};
  mutable std::deque<RoundRecord> inflight_rounds;
  mutable uint64_t long_so_target = 0u;
  mutable int32_t last_used_slot = -1;
  mutable uint64_t seq = 0u;

  // Zero-RTR elision state for back-to-back in-place all_gather collectives.
  mutable uint64_t last_col_recv_va = 0u;
  mutable size_t last_col_recv_bytes = 0u;
  mutable bool last_col_recv_reg = false;
  mutable bool last_col_had_wait = false;
  mutable uint32_t last_col_wait_so = 0u;

  mutable std::vector<LongSoRef> pending_waits;
  mutable std::vector<PendingDb> dbs_p0;
  mutable std::vector<PendingDb> dbs_p1;
  mutable std::vector<PendingDb> dbs_p2;

  mutable comm_detail::RegisteredBufferTable reg_table;

  // ---- /dev/shm VA exchange page ------------------------------------------
  mutable ShmVaPage* shm_page = nullptr;
  mutable uint64_t shm_epoch = 0u;

  // ---- cached Direct-Inbox BF16 reduce plans (one per sync slot) -----------
  mutable std::array<std::unique_ptr<DirectPlan>, comm_detail::kNumSyncSlots> inbox_plans{};
  mutable std::array<InboxPlanKey, comm_detail::kNumSyncSlots> inbox_keys{};

  bool quarantined = false;

  Impl(const Device& a_dev, ShmCoord& a_coord, int a_rank, int a_world_size, int a_tier,
       int group_id, const CommOptions& opts);
  ~Impl();

  // ---- small helpers ------------------------------------------------------
  SobRef slot_sob(size_t slot, uint32_t which) const noexcept {
    return SobRef{sob_base.sm_base, sob_base.sm_idx,
                  sob_base.so_idx + static_cast<uint32_t>(slot) * comm_detail::kSobsPerSlot + which,
                  sob_base.domain};
  }

  uint64_t long_so_addr() const noexcept {
    return comm_detail::kDcoreSmBases[3] + static_cast<uint64_t>(comm_long_so_idx) * 4ULL;
  }

  size_t next_slot() const noexcept {
    return static_cast<size_t>((last_used_slot + 1) % static_cast<int32_t>(comm_detail::kNumSyncSlots));
  }

  void reset_rtr_elision_state() const noexcept {
    last_col_recv_va = 0u;
    last_col_recv_bytes = 0u;
    last_col_recv_reg = false;
    last_col_had_wait = false;
    last_col_wait_so = 0u;
  }

  uint64_t read_sm3_long_so(uint32_t so) const noexcept {
    if (!sm3_objs) return 0u;
    for (;;) {
      const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
      const uint64_t h2 = scal_read_mapped_reg(&sm3_objs[so + 2u]) & 0x7FFFu;
      const uint64_t h3 = scal_read_mapped_reg(&sm3_objs[so + 3u]) & 0x7FFFu;
      const uint64_t l0 = scal_read_mapped_reg(&sm3_objs[so + 0u]) & 0x7FFFu;
      const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
      if (h1a == h1b) {
        return l0 | (h1a << 15) | (h2 << 30) | (h3 << 45);
      }
    }
  }

  uint64_t read_long_so() const noexcept { return read_sm3_long_so(comm_long_so_idx); }

  void wait_comm_target(uint64_t target) const {
    if (target == 0u) return;
    if (read_long_so() >= target) return;
    comm.submit();
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
      const uint64_t cur = read_long_so();
      if (cur >= target) return;
      if (++spins < 1024u) {
        cpu_relax();
      } else {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                 t0)
                .count());
        if (us >= kWaitTimeoutUs) {
          char diag[768]{};
          const uint32_t slot = (last_used_slot >= 0) ? static_cast<uint32_t>(last_used_slot) : 0u;
          int32_t rtr_v = -1, p1_v = -1, p2_v = -1, d2d_v = -1;
          scal_sm_info_t sm1{};
          if (scal && scal_get_sm_info(scal, 1u, &sm1) == SCAL_SUCCESS && sm1.objs) {
            rtr_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[sob_base.so_idx + slot * 3u + 0u]) & 0x7FFFu);
            p1_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[sob_base.so_idx + slot * 3u + 1u]) & 0x7FFFu);
            p2_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[sob_base.so_idx + slot * 3u + 2u]) & 0x7FFFu);
            d2d_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[d2d_sob.so_idx]) & 0x7FFFu);
          }
          const uint32_t p0 = (rank == 0u) ? 1u : 0u;
          std::snprintf(
              diag, sizeof(diag),
              " slot=%u seq=%llu sob=[rtr=%d p1=%d p2=%d d2d=%d] base=%u d2d_so=%u gp_mon=%u "
              "comm=[dccm=0x%llx pi=%u cal=%u sal=%u] "
              "p0=[mod=%u hw=%u ib=%u qpn=%u db=0x%llx]",
              slot, static_cast<unsigned long long>(seq), rtr_v, p1_v, p2_v, d2d_v,
              sob_base.so_idx, d2d_sob.so_idx, gp_mon.mon_idx,
              static_cast<unsigned long long>(comm.dccm_msg_q_addr),
              comm.pi, comm.cmd_align, comm.sub_align,
              peers[p0].module_id, peers[p0].links[0].hw_port, peers[p0].links[0].ib_port,
              peers[p0].links[0].local_qpn,
              static_cast<unsigned long long>(peers[p0].links[0].db_lbu));
          throw std::runtime_error(std::string("native_comm: comm stream timed out waiting for SM3 Long SO ") +
                                   std::to_string(comm_long_so_idx) + " >= " +
                                   std::to_string(target) + " (current=" + std::to_string(cur) +
                                   ")" + diag);
        }
        std::this_thread::yield();
      }
    }
  }

  // ---- CCB emitters -------------------------------------------------------
  void emit_wait_gp_sob(ArcCcb& s, const SobRef& sob, const MonRef& mon, uint16_t target,
                        uint32_t fence_id, bool auto_dec) const {
    if (!sob.valid() || !mon.valid() || sob.sm_idx != mon.sm_idx) {
      throw std::invalid_argument("native_comm: invalid or mismatched SOB/monitor reference");
    }
    if (target == 0u || target > 0x7FFFu) {
      throw std::invalid_argument("native_comm: GP SOB target out of 15-bit range");
    }
    if (s.dccm_msg_q_addr == 0u) {
      throw std::runtime_error("native_comm: missing scheduler DCCM message queue address for '" +
                               s.name + "'");
    }
    const uint64_t sm = mon.sm_base;
    const uint32_t m = mon.mon_idx;
    s.lbw(comm_detail::sm_mon_cfg(sm, m),
          comm_detail::encode_mon_config(sob.so_idx, /*wr_num_m1=*/0u, /*is_long=*/false));
    s.lbw(comm_detail::sm_mon_addrh(sm, m), static_cast<uint32_t>(s.dccm_msg_q_addr >> 32));
    s.lbw(comm_detail::sm_mon_addrl(sm, m),
          static_cast<uint32_t>(s.dccm_msg_q_addr & 0xFFFFFFFFULL));
    s.lbw(comm_detail::sm_mon_data(sm, m), comm_detail::encode_fence_update_payload(fence_id));
    s.lbw(comm_detail::sm_mon_arm(sm, m), comm_detail::encode_mon_arm_ge(sob.so_idx, target));
    s.fence_wait(fence_id, 1u);
    if (auto_dec) {
      const int16_t neg = static_cast<int16_t>(-static_cast<int32_t>(target));
      s.lbw(sob.mmio_addr(), comm_detail::encode_sob_add(neg, /*is_long=*/false));
    }
  }

  // 60-bit SM3 Long SO LongMonitor (with the Gaudi2 SW-67146 dual-write workaround).
  void emit_wait_long_so(ArcCcb& s, const LongSoRef& ref, uint32_t mon_idx,
                         uint32_t fence_id) const {
    if (!ref.valid()) return;
    if (s.dccm_msg_q_addr == 0u) {
      throw std::runtime_error("native_comm: missing scheduler DCCM message queue address for '" +
                               s.name + "'");
    }
    const uint64_t sm = ref.sm_base;
    const uint32_t m = mon_idx;
    const uint32_t so = ref.so_idx;
    const uint64_t tgt = ref.target;
    s.lbw(comm_detail::sm_mon_cfg(sm, m),
          comm_detail::encode_mon_config(so, /*wr_num_m1=*/1u, /*is_long=*/true));
    s.lbw(comm_detail::sm_mon_addrh(sm, m), static_cast<uint32_t>(s.dccm_msg_q_addr >> 32));
    s.lbw(comm_detail::sm_mon_addrl(sm, m),
          static_cast<uint32_t>(s.dccm_msg_q_addr & 0xFFFFFFFFULL));
    s.lbw(comm_detail::sm_mon_data(sm, m), comm_detail::encode_fence_update_payload(fence_id));
    // Payload 1: SW-67146 dummy write of 0 into the DCORE0 workaround SOB.
    s.lbw(comm_detail::sm_mon_addrh(sm, m + 1u), static_cast<uint32_t>(wa_sob_addr >> 32));
    s.lbw(comm_detail::sm_mon_addrl(sm, m + 1u),
          static_cast<uint32_t>(wa_sob_addr & 0xFFFFFFFFULL));
    s.lbw(comm_detail::sm_mon_data(sm, m + 1u), 0u);
    for (uint32_t k = 3u; k >= 1u; --k) {
      const uint16_t hi15 = static_cast<uint16_t>((tgt >> (15u * k)) & 0x7FFFu);
      s.lbw(comm_detail::sm_mon_arm(sm, m + k), comm_detail::encode_mon_arm_long_hi(hi15));
    }
    s.lbw(comm_detail::sm_mon_arm(sm, m),
          comm_detail::encode_mon_arm_ge(so, static_cast<uint16_t>(tgt & 0x7FFFu)));
    s.fence_wait(fence_id, 1u);
  }

  void merge_pending_wait(const LongSoRef& ref) const {
    if (!ref.valid()) return;
    for (auto& e : pending_waits) {
      if (e.sm_idx == ref.sm_idx && e.so_idx == ref.so_idx) {
        if (ref.target > e.target) e.target = ref.target;
        return;
      }
    }
    pending_waits.push_back(ref);
  }

  void emit_frontier(ArcCcb& s, uint32_t mon_idx, uint32_t fence_id) const {
    const LongSoRef self{comm_detail::kDcoreSmBases[3], 3u, comm_long_so_idx, long_so_target};
    for (const auto& w : pending_waits) {
      if (!w.valid()) continue;
      // The comm stream is already FIFO-ordered after its own Long SO.
      if (&s == &comm && w.sm_idx == self.sm_idx && w.so_idx == self.so_idx) continue;
      emit_wait_long_so(s, w, mon_idx, fence_id);
    }
  }

  void consume_pending_waits() const { pending_waits.clear(); }

  static void ring_dbs(ArcCcb& s, const std::vector<PendingDb>& dbs) {
    for (const auto& db : dbs) {
      s.lbw(db.db_lbu, db.sq_pi);
      s.lbw(db.db_lbu + 4u, db.qpn);
    }
  }

  void write_wqe(QpLink& ql, uint64_t lva, uint64_t rva, uint32_t bytes, uint64_t rsob_addr,
                 uint32_t red_cfg, uint64_t local_ack_sob_addr, std::vector<PendingDb>& dbs) const {
    const uint32_t idx = ql.sq_pi & ql.wq_mask;
    const Gaudi2SqWqe sq =
        comm_detail::encode_sq_wqe_sob(idx, lva, rva, bytes, rsob_addr,
                                       comm_detail::encode_sob_add(static_cast<int16_t>(1), false),
                                       red_cfg);
    ql.swq[idx].data[0] = sq.data[0];
    ql.swq[idx].data[1] = sq.data[1];
    ql.swq[idx].data[2] = sq.data[2];
    ql.swq[idx].data[3] = sq.data[3];
    if (ql.rwq) {
      const Gaudi2RqWqe rq = (local_ack_sob_addr != 0u)
                                 ? comm_detail::encode_rq_wqe_local_sob(idx, bytes, local_ack_sob_addr)
                                 : comm_detail::encode_rq_wqe_noop(idx, bytes);
      ql.rwq[idx].data[0] = rq.data[0];
      ql.rwq[idx].data[1] = rq.data[1];
    }
    ql.sq_pi = (ql.sq_pi + 1u) & ql.wq_mask;
    dbs.push_back(PendingDb{ql.db_lbu, ql.sq_pi, ql.local_qpn});
  }

  void bump_comm_long_so() const {
    comm.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
    ++long_so_target;
  }

  // ---- completion tracking / capacity ------------------------------------
  void reap_completed_rounds() const {
    if (inflight_rounds.empty()) return;
    const uint64_t cur = read_long_so();
    while (!inflight_rounds.empty() && cur >= inflight_rounds.front().target) {
      retired_wqes = inflight_rounds.front().posted_end;
      inflight_rounds.pop_front();
    }
  }

  void ensure_capacity(const std::array<std::array<uint32_t, 3>, kMaxWorldSize>& need) const {
    bool reaped = false;
    for (;;) {
      bool wqe_full = false;
      for (uint32_t p = 0u; p < world_size && !wqe_full; ++p) {
        if (p == rank) continue;
        for (int l = 0; l < peers[p].num_links; ++l) {
          const size_t li = static_cast<size_t>(l);
          const uint64_t qcap = peers[p].links[li].wq_size;
          const uint64_t inflight = posted_wqes[p][li] + need[p][li] - retired_wqes[p][li];
          if (qcap <= 4u || inflight >= qcap - 4u) {
            wqe_full = true;
            break;
          }
        }
      }
      const bool ccb_full =
          !inflight_rounds.empty() &&
          (static_cast<uint32_t>(comm.pi - inflight_rounds.front().ccb_pi_start) +
               kMaxRoundCcbBytes >=
           comm.size);
      if (!wqe_full && !ccb_full) return;
      if (!reaped) {
        reap_completed_rounds();
        reaped = true;
        continue;
      }
      if (inflight_rounds.empty()) {
        throw std::runtime_error(
            "native_comm: single collective requires more WQEs than QP depth (" +
            std::to_string(kQpWqSize) + ")");
      }
      comm.submit();
      wait_comm_target(inflight_rounds.front().target);
      retired_wqes = inflight_rounds.front().posted_end;
      inflight_rounds.pop_front();
      reap_completed_rounds();
    }
  }

  void record_round(uint64_t target, uint32_t ccb_pi_start,
                    const std::array<std::array<uint32_t, 3>, kMaxWorldSize>& need) const {
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        posted_wqes[p][li] += need[p][li];
      }
    }
    RoundRecord rec;
    rec.target = target;
    rec.ccb_pi_start = ccb_pi_start;
    rec.posted_end = posted_wqes;
    inflight_rounds.push_back(rec);
  }

  // ---- peer recv VA resolution -------------------------------------------
  void exchange_peer_recv_vas(uint64_t my_va, size_t my_bytes, uint64_t* out_peer_vas) const {
    if (shm_page) {
      const uint64_t ep = ++shm_epoch;
      ShmVaSlot& slot = shm_page->slots[ep & (ShmVaPage::kSlots - 1u)];
      slot.addr[rank] = my_va;
      slot.bytes[rank] = static_cast<uint64_t>(my_bytes);
      slot.epoch[rank].store(ep, std::memory_order_release);
      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) {
          out_peer_vas[p] = my_va;
          continue;
        }
        while (slot.epoch[p].load(std::memory_order_acquire) < ep) {
          if (++spins < 4096u) {
            cpu_relax();
          } else {
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            if (us >= kWaitTimeoutUs) {
              throw std::runtime_error(
                  "native_comm: peer recv VA exchange timed out (collectives must be invoked in "
                  "lockstep on all ranks)");
            }
            std::this_thread::yield();
          }
        }
        if (slot.bytes[p] != static_cast<uint64_t>(my_bytes)) {
          throw std::invalid_argument(
              "native_comm: mismatched collective buffer byte size across ranks (" +
              std::to_string(my_bytes) + " vs " + std::to_string(slot.bytes[p]) + ")");
        }
        if (slot.addr[p] == 0u) {
          throw std::invalid_argument("native_comm: peer passed a null device address");
        }
        out_peer_vas[p] = slot.addr[p];
      }
      return;
    }
    RegBufExchange mine{};
    mine.dev_addr = my_va;
    mine.bytes = static_cast<uint64_t>(my_bytes);
    std::array<RegBufExchange, kMaxWorldSize> all{};
    coord->oob_allgather(static_cast<int>(rank), &mine, all.data(), sizeof(RegBufExchange));
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (all[p].bytes != static_cast<uint64_t>(my_bytes)) {
        throw std::invalid_argument(
            "native_comm: mismatched collective buffer byte size across ranks (" +
            std::to_string(my_bytes) + " vs " + std::to_string(all[p].bytes) + ")");
      }
      if (all[p].dev_addr == 0u) {
        throw std::invalid_argument("native_comm: peer passed a null device address");
      }
      out_peer_vas[p] = all[p].dev_addr;
    }
  }

  // Returns true on a registered-buffer hit (no OOB/SHM exchange), false after
  // falling back to the dynamic peer recv VA exchange.
  bool resolve_peer_recv_vas(uint64_t recv_addr, size_t recv_bytes,
                             uint64_t* out_peer_vas) const {
    using Lookup = comm_detail::RegisteredBufferTable::LookupStatus;
    const Lookup st =
        reg_table.try_resolve_all_peer_vas(recv_addr, recv_bytes, world_size, out_peer_vas);
    if (st == Lookup::Hit) return true;
    if (st == Lookup::OutOfBoundsOverflow) {
      throw std::invalid_argument(
          "native_comm: recv address range overflows a registered collective buffer");
    }
    exchange_peer_recv_vas(recv_addr, recv_bytes, out_peer_vas);
    return false;
  }

  // ---- D2D self-copy directly on scaleout_send ARC (PDMA_0 queue 1) ------
  void emit_d2d_copy_on_comm(const D2dCopySpec& cp) const {
    if (!cp.valid()) return;
    if (cp.bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("native_comm: D2D self-copy exceeds 32-bit PDMA transfer size");
    }
    struct __attribute__((aligned(4), packed)) D2dCmd {
      sched_arc_cmd_pdma_batch_transfer_t hdr;
      sched_arc_pdma_commands_params_t params[kD2dBatchMax];
    };
    constexpr size_t kMaxXfer = 4u * 1024u * 1024u;
    constexpr size_t kMaxPerCmd = kD2dBatchMax * kMaxXfer;  // 16 MiB per command (96 B CCB)
    const size_t n_cmds = (cp.bytes + kMaxPerCmd - 1u) / kMaxPerCmd;
    size_t done = 0u;
    for (size_t ci = 0u; ci < n_cmds; ++ci) {
      const bool is_last = (ci + 1u == n_cmds);
      const size_t cmd_bytes = std::min(kMaxPerCmd, cp.bytes - done);
      const size_t n = (cmd_bytes + kMaxXfer - 1u) / kMaxXfer;
      D2dCmd cmd{};
      cmd.hdr.opcode = SCHED_SCALEOUT_SEND_ARC_CMD_PDMA_BATCH_TRANSFER;
      cmd.hdr.engine_group_type = SCAL_PDMA_NETWORK_SCALE_OUT_SEND_GROUP;
      cmd.hdr.watch_dog_sig_value = 0u;
      cmd.hdr.signal_to_cg = 0u;
      cmd.hdr.workload_type = ENG_PDMA_ARC_CMD_RX_NETWORK_MEMOPS;
      cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(PDMA_DIR_DEV2DEV) & 0x3u;
      cmd.hdr.api_id = 0u;
      cmd.hdr.has_payload = is_last ? 1u : 0u;
      cmd.hdr.batch_count = static_cast<uint32_t>(n);
      cmd.hdr.memset = 0u;
      if (is_last) {
        cmd.hdr.pay_data = comm_detail::encode_sob_add(static_cast<int16_t>(1), false);
        cmd.hdr.pay_addr = comm_detail::to_lbu_addr(d2d_sob.mmio_addr());
      }
      for (size_t i = 0u; i < n; ++i) {
        const size_t chunk = std::min(kMaxXfer, cp.bytes - done);
        cmd.params[i].transfer_size = static_cast<uint32_t>(chunk);
        cmd.params[i].src_addr = cp.src + done;
        cmd.params[i].dst_addr = cp.dst + done;
        done += chunk;
      }
      comm.push_cmd(&cmd, static_cast<uint32_t>(16u + 20u * n));
    }
  }

  void emit_drain_d2d_on_comm() const {
    emit_wait_gp_sob(comm, d2d_sob, gp_mon, /*target=*/1u, fence_dep, /*auto_dec=*/true);
  }

  // ---- collective engines -------------------------------------------------
  void validate_peer_wqe_budget(const char* op_name, bool is_two_phase,
                                const size_t chunk_len[8]) const {
    int nlinks[kMaxWorldSize]{};
    uint32_t wq[kMaxWorldSize]{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      nlinks[p] = peers[p].num_links;
      uint32_t min_wq = kQpWqSize;
      for (int l = 0; l < peers[p].num_links; ++l) {
        if (peers[p].links[static_cast<size_t>(l)].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links[static_cast<size_t>(l)].wq_size);
        }
      }
      wq[p] = min_wq;
    }
    comm_detail::validate_static_collective_wqe_budget(op_name, is_two_phase, rank, world_size,
                                                       chunk_len, nlinks, wq);
  }

  void validate_broadcast_wqe_budget(uint32_t root, size_t bytes) const {
    int nlinks[kMaxWorldSize]{};
    uint32_t wq[kMaxWorldSize]{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      nlinks[p] = peers[p].num_links;
      uint32_t min_wq = kQpWqSize;
      for (int l = 0; l < peers[p].num_links; ++l) {
        if (peers[p].links[static_cast<size_t>(l)].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links[static_cast<size_t>(l)].wq_size);
        }
      }
      wq[p] = min_wq;
    }
    comm_detail::validate_static_broadcast_wqe_budget(rank, world_size, root, bytes, nlinks, wq);
  }

  // Emits Phase 0 RTR + Phase 1 (+ optional Phase 2) into the comm stream with ONE submit.
  // `skip_rtr = true` elides Phase 0 entirely (no RTR WQEs, no link-0 doorbells and no
  // loc_rtr GP SOB wait) for frontier-ordered registered back-to-back all_gather rounds.
  void enqueue_phases(const char* op_name, const std::vector<PeerXfer>& p1, uint32_t p1_rx_wqes,
                      const std::vector<PeerXfer>& p2, uint32_t p2_rx_wqes,
                      const D2dCopySpec& self_copy, bool d2d_wait_before_rdma,
                      bool skip_rtr = false) const {
    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need{};
    if (!skip_rtr) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p != rank) need[p][0] += 1u;  // Phase 0 RTR
      }
    }
    uint32_t p1_tx_wqes = 0u;
    for (const auto& xf : p1) {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint32_t nw = static_cast<uint32_t>(
            (len[l] + comm_detail::kSuMaxWqeBytes - 1u) / comm_detail::kSuMaxWqeBytes);
        need[xf.peer][static_cast<size_t>(l)] += nw;
        p1_tx_wqes += nw;
      }
    }
    uint32_t p2_tx_wqes = 0u;
    for (const auto& xf : p2) {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint32_t nw = static_cast<uint32_t>(
            (len[l] + comm_detail::kSuMaxWqeBytes - 1u) / comm_detail::kSuMaxWqeBytes);
        need[xf.peer][static_cast<size_t>(l)] += nw;
        p2_tx_wqes += nw;
      }
    }

    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = p1_rx_wqes + p1_tx_wqes;
    const uint32_t exp_p2 = p2_rx_wqes + p2_tx_wqes;
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu || exp_p2 > 0x7FFFu) {
      throw std::invalid_argument(std::string(op_name) +
                                  ": message exceeds the 15-bit GP SOB WQE count");
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);
    const SobRef loc_p2 = slot_sob(slot, 2u);

    dbs_p0.clear();
    dbs_p1.clear();
    dbs_p2.clear();

    // Phase 0: 16B RTR to every peer in cyclic order -> peer rtr_sob[slot] += 1.
    if (!skip_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].links[0], rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
    }
    // Phase 1: striped transfers (remote p1_sob[slot] + local ACK -> loc_p1).
    for (const auto& xf : p1) {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t cur = off[l];
        size_t left = len[l];
        while (left > 0u) {
          const uint32_t chunk =
              static_cast<uint32_t>(std::min<size_t>(left, comm_detail::kSuMaxWqeBytes));
          write_wqe(peers[xf.peer].links[static_cast<size_t>(l)], xf.lva + cur, xf.rva + cur, chunk,
                    peers[xf.peer].p1_sob_addr[slot], xf.red_cfg, loc_p1.mmio_addr(), dbs_p1);
          cur += chunk;
          left -= chunk;
        }
      }
    }
    // Optional Phase 2 (all-reduce all-gather): remote p2_sob[slot] + local ACK -> loc_p2.
    for (const auto& xf : p2) {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t cur = off[l];
        size_t left = len[l];
        while (left > 0u) {
          const uint32_t chunk =
              static_cast<uint32_t>(std::min<size_t>(left, comm_detail::kSuMaxWqeBytes));
          write_wqe(peers[xf.peer].links[static_cast<size_t>(l)], xf.lva + cur, xf.rva + cur, chunk,
                    peers[xf.peer].p2_sob_addr[slot], xf.red_cfg, loc_p2.mmio_addr(), dbs_p2);
          cur += chunk;
          left -= chunk;
        }
      }
    }
    host_wqe_sfence();

    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    if (self_copy.valid()) {
      emit_d2d_copy_on_comm(self_copy);
      if (d2d_wait_before_rdma) emit_drain_d2d_on_comm();
    }

    if (!skip_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
    }
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                     /*auto_dec=*/true);
    if (exp_p2 > 0u) {
      ring_dbs(comm, dbs_p2);
      emit_wait_gp_sob(comm, loc_p2, gp_mon, static_cast<uint16_t>(exp_p2), fence_p2,
                       /*auto_dec=*/true);
    }
    if (self_copy.valid() && !d2d_wait_before_rdma) emit_drain_d2d_on_comm();

    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
  }

  // Broadcast(root): non-root sends 16B RTR, root pushes its buffer straight into every peer.
  void enqueue_broadcast(uint64_t send_addr, uint64_t recv_addr, size_t bytes, uint32_t root,
                         const D2dCopySpec& self_copy) const {
    uint64_t peer_recv_vas[kMaxWorldSize]{};
    resolve_peer_recv_vas((recv_addr != 0u) ? recv_addr : send_addr, bytes, peer_recv_vas);
    const uint64_t src_base = (send_addr != 0u) ? send_addr : recv_addr;

    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need{};
    uint32_t root_tx_wqes = 0u;
    uint32_t rx_wqes = 0u;
    if (rank == root) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        size_t off[3]{}, len[3]{};
        const int nl = comm_detail::stripe_bytes(bytes, peers[p].num_links, off, len);
        for (int l = 0; l < nl; ++l) {
          const uint32_t nw = static_cast<uint32_t>(
              (len[l] + comm_detail::kSuMaxWqeBytes - 1u) / comm_detail::kSuMaxWqeBytes);
          need[p][static_cast<size_t>(l)] += nw;
          root_tx_wqes += nw;
        }
      }
    } else {
      need[root][0] += 1u;  // 16B RTR -> root
      rx_wqes = comm_detail::count_striped_wqes(bytes, peers[root].num_links);
    }
    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = (rank == root) ? root_tx_wqes : rx_wqes;
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu) {
      throw std::invalid_argument("native_comm::broadcast: message exceeds the 15-bit GP SOB WQE count");
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();

    if (rank == root) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        const uint64_t rva_base = peer_recv_vas[p];
        size_t off[3]{}, len[3]{};
        const int nl = comm_detail::stripe_bytes(bytes, peers[p].num_links, off, len);
        for (int l = 0; l < nl; ++l) {
          size_t cur = off[l];
          size_t left = len[l];
          while (left > 0u) {
            const uint32_t chunk =
                static_cast<uint32_t>(std::min<size_t>(left, comm_detail::kSuMaxWqeBytes));
            write_wqe(peers[p].links[static_cast<size_t>(l)], src_base + cur, rva_base + cur, chunk,
                      peers[p].p1_sob_addr[slot], /*red_cfg=*/0u, loc_p1.mmio_addr(), dbs_p1);
            cur += chunk;
            left -= chunk;
          }
        }
      }
    } else {
      write_wqe(peers[root].links[0], rtr_dummy_buf.address(), peers[root].rtr_dummy_va, kRtrMsgBytes,
                peers[root].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
    }
    host_wqe_sfence();

    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    if (self_copy.valid()) emit_d2d_copy_on_comm(self_copy);
    if (rank == root) {
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
      ring_dbs(comm, dbs_p1);
      emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                       /*auto_dec=*/true);
    } else {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                       /*auto_dec=*/true);
    }
    // Root's local self-copy (when send != recv) overlaps the RDMA push and is
    // drained before the collective's Long SO completion signal.
    if (self_copy.valid()) emit_drain_d2d_on_comm();

    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
  }

  void check_reduce_args(const char* op_name, hcclDataType_t dtype, hcclRedOp_t op) const {
    if (dtype != hcclBfloat16) {
      throw std::invalid_argument(std::string(op_name) +
                                  ": native backend supports hcclBfloat16 only");
    }
    if (op != hcclSum) {
      throw std::invalid_argument(std::string(op_name) + ": native backend supports hcclSum only");
    }
  }

  // ---- collectives --------------------------------------------------------
  void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                  hcclDataType_t dtype) const {
    const size_t eb = dtype_bytes_checked(dtype, "native_comm::all_gather");
    if (send_count == 0u) return;
    const size_t chunk_bytes = checked_mul(send_count, eb, "native_comm::all_gather");
    const size_t total_bytes =
        checked_mul(chunk_bytes, world_size, "native_comm::all_gather");
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::all_gather: null device address");
    }
    const uint64_t self_dst = recv_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const bool inplace = (send_addr == self_dst);
    if (!inplace && intervals_overlap_u64(send_addr, chunk_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "native_comm::all_gather: send and recv must use the canonical in-place layout or be "
          "completely disjoint");
    }

    uint64_t peer_vas[kMaxWorldSize]{};
    const bool cur_reg_hit = resolve_peer_recv_vas(recv_addr, total_bytes, peer_vas);

    size_t chunk_len[8]{};
    for (uint32_t r = 0u; r < world_size; ++r) chunk_len[r] = chunk_bytes;
    validate_peer_wqe_budget("native_comm::all_gather", /*is_two_phase=*/false, chunk_len);

    std::vector<PeerXfer> p1;
    p1.reserve(world_size - 1u);
    uint32_t p1_rx_wqes = 0u;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      p1.push_back(PeerXfer{p, send_addr, peer_vas[p] + static_cast<uint64_t>(rank) * chunk_bytes,
                            chunk_bytes, /*red_cfg=*/0u});
      p1_rx_wqes += comm_detail::count_striped_wqes(chunk_bytes, peers[p].num_links);
    }

    // Out-of-place: copy our own chunk into recv[rank] on scaleout_send PDMA_0 (overlaps RDMA).
    const bool need_d2d = !inplace && (send_addr != self_dst);
    const D2dCopySpec self_copy = need_d2d ? D2dCopySpec{send_addr, self_dst, chunk_bytes} : D2dCopySpec{};

    // Zero-RTR elision: when both this round and the previous collective on this
    // comm stream use registered, mutually disjoint recv buffers and carry the
    // same single SM3 LongSO frontier wait, Phase 0's 16B RTR barrier is redundant
    // (the stream is already frontier-ordered and peer VAs are cached).
    // enqueue_phases() consumes `pending_waits`, so sample it first.
    const bool cur_has_single_wait = (pending_waits.size() == 1u);
    const uint32_t cur_wait_so = cur_has_single_wait ? pending_waits[0].so_idx : 0u;
    const bool skip_rtr =
        cur_reg_hit && last_col_recv_reg && last_col_recv_bytes > 0u &&
        !intervals_overlap_u64(recv_addr, total_bytes, last_col_recv_va, last_col_recv_bytes) &&
        last_col_had_wait && cur_has_single_wait && (cur_wait_so == last_col_wait_so);

    std::vector<PeerXfer> no_p2;
    enqueue_phases("native_comm::all_gather", p1, p1_rx_wqes, no_p2, /*p2_rx_wqes=*/0u,
                   self_copy, /*d2d_wait_before_rdma=*/false, skip_rtr);

    last_col_recv_va = recv_addr;
    last_col_recv_bytes = total_bytes;
    last_col_recv_reg = cur_reg_hit;
    last_col_had_wait = cur_has_single_wait;
    last_col_wait_so = cur_wait_so;
  }

  void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                      hcclDataType_t dtype, hcclRedOp_t op) const {
    check_reduce_args("native_comm::reduce_scatter", dtype, op);
    if (recv_count == 0u) return;
    const size_t chunk_bytes = checked_mul(recv_count, 2u, "native_comm::reduce_scatter");
    const size_t total_bytes =
        checked_mul(chunk_bytes, world_size, "native_comm::reduce_scatter");
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::reduce_scatter: null device address");
    }
    const uint64_t inplace_recv = send_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const bool inplace = (recv_addr == inplace_recv);
    if (!inplace && intervals_overlap_u64(send_addr, total_bytes, recv_addr, chunk_bytes)) {
      throw std::invalid_argument(
          "native_comm::reduce_scatter: send and recv must use the canonical in-place layout or "
          "be completely disjoint");
    }

    uint64_t peer_recv_vas[kMaxWorldSize]{};
    if (inplace) {
      // Canonical in-place: each rank's recv is its own shard of the send buffer.
      uint64_t send_bases[kMaxWorldSize]{};
      resolve_peer_recv_vas(send_addr, total_bytes, send_bases);
      for (uint32_t p = 0u; p < world_size; ++p) {
        peer_recv_vas[p] = send_bases[p] + static_cast<uint64_t>(p) * chunk_bytes;
      }
    } else {
      resolve_peer_recv_vas(recv_addr, chunk_bytes, peer_recv_vas);
    }

    size_t chunk_len[8]{};
    for (uint32_t r = 0u; r < world_size; ++r) chunk_len[r] = chunk_bytes;
    validate_peer_wqe_budget("native_comm::reduce_scatter", /*is_two_phase=*/false, chunk_len);

    std::vector<PeerXfer> p1;
    p1.reserve(world_size - 1u);
    uint32_t p1_rx_wqes = 0u;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      p1.push_back(PeerXfer{p, send_addr + static_cast<uint64_t>(p) * chunk_bytes, peer_recv_vas[p],
                            chunk_bytes, comm_detail::kRedBf16Add});
      p1_rx_wqes += comm_detail::count_striped_wqes(chunk_bytes, peers[p].num_links);
    }

    const bool need_d2d = !inplace;
    const D2dCopySpec self_copy = need_d2d ? D2dCopySpec{inplace_recv, recv_addr, chunk_bytes} : D2dCopySpec{};

    reset_rtr_elision_state();
    std::vector<PeerXfer> no_p2;
    enqueue_phases("native_comm::reduce_scatter", p1, p1_rx_wqes, no_p2, /*p2_rx_wqes=*/0u,
                   self_copy, /*d2d_wait_before_rdma=*/true);
  }

  void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                  hcclRedOp_t op) const {
    check_reduce_args("native_comm::all_reduce", dtype, op);
    if (count == 0u) return;
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::all_reduce: null device address");
    }
    size_t off[8]{}, len[8]{};
    comm_detail::split_chunks_bf16(count, world_size, off, len);
    const size_t total_bytes = checked_mul(count, 2u, "native_comm::all_reduce");
    const bool inplace = (send_addr == recv_addr);
    if (!inplace && intervals_overlap_u64(send_addr, total_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "native_comm::all_reduce: send and recv must be identical (in-place) or completely "
          "disjoint");
    }

    uint64_t peer_recv_vas[kMaxWorldSize]{};
    resolve_peer_recv_vas(recv_addr, total_bytes, peer_recv_vas);

    size_t chunk_len[8]{};
    for (uint32_t r = 0u; r < world_size; ++r) chunk_len[r] = len[r];
    validate_peer_wqe_budget("native_comm::all_reduce", /*is_two_phase=*/true, chunk_len);

    std::vector<PeerXfer> p1, p2;
    p1.reserve(world_size - 1u);
    p2.reserve(world_size - 1u);
    uint32_t p1_rx_wqes = 0u, p2_rx_wqes = 0u;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      p1.push_back(PeerXfer{p, send_addr + off[p], peer_recv_vas[p] + off[p], len[p],
                            comm_detail::kRedBf16Add});
      p1_rx_wqes += comm_detail::count_striped_wqes(len[rank], peers[p].num_links);
      p2.push_back(PeerXfer{p, recv_addr + off[rank], peer_recv_vas[p] + off[rank], len[rank],
                            /*red_cfg=*/0u});
      p2_rx_wqes += comm_detail::count_striped_wqes(len[p], peers[p].num_links);
    }

    const bool need_d2d = !inplace;
    const D2dCopySpec self_copy =
        need_d2d ? D2dCopySpec{send_addr + off[rank], recv_addr + off[rank], len[rank]} : D2dCopySpec{};

    reset_rtr_elision_state();
    enqueue_phases("native_comm::all_reduce", p1, p1_rx_wqes, p2, p2_rx_wqes,
                   self_copy, /*d2d_wait_before_rdma=*/true);
  }

  void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root,
              hcclRedOp_t op) const {
    check_reduce_args("native_comm::reduce", dtype, op);
    if (root < 0 || static_cast<uint32_t>(root) >= world_size) {
      throw std::invalid_argument("native_comm::reduce: root rank out of [0, world_size)");
    }
    if (count == 0u) return;
    const uint32_t r = static_cast<uint32_t>(root);
    const size_t bytes = checked_mul(count, 2u, "native_comm::reduce");
    if (send_addr == 0u) {
      throw std::invalid_argument("native_comm::reduce: null send device address");
    }
    if (rank == r && recv_addr == 0u) {
      throw std::invalid_argument("native_comm::reduce: null root recv device address");
    }
    reset_rtr_elision_state();
    // Symmetric peer VA exchange: every rank publishes a valid device VA so the
    // OOB/SHM exchange stays collective across the whole communicator.
    uint64_t peer_recv_vas[kMaxWorldSize]{};
    exchange_peer_recv_vas((recv_addr != 0u) ? recv_addr : send_addr, bytes, peer_recv_vas);
    const uint64_t root_recv_va = peer_recv_vas[r];

    if (rank == r) {
      const bool inplace = (send_addr == recv_addr);
      if (!inplace && intervals_overlap_u64(send_addr, bytes, recv_addr, bytes)) {
        throw std::invalid_argument(
            "native_comm::reduce: root send and recv must be identical (in-place) or completely "
            "disjoint");
      }
      size_t chunk_len[8]{};
      for (uint32_t i = 0u; i < world_size; ++i) chunk_len[i] = bytes;
      validate_peer_wqe_budget("native_comm::reduce", /*is_two_phase=*/false, chunk_len);

      const bool need_d2d = !inplace;

      std::array<std::array<uint32_t, 3>, kMaxWorldSize> need{};
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p != rank) need[p][0] += 1u;
      }
      uint32_t exp_p1 = 0u;
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        exp_p1 += comm_detail::count_striped_wqes(bytes, peers[p].num_links);
      }
      if (exp_p1 == 0u || exp_p1 > 0x7FFFu) {
        throw std::invalid_argument("native_comm::reduce: message exceeds the 15-bit GP SOB WQE count");
      }
      ensure_capacity(need);
      const uint32_t round_pi_start = comm.pi;
      const size_t slot = next_slot();
      last_used_slot = static_cast<int32_t>(slot);
      ++seq;
      const SobRef loc_rtr = slot_sob(slot, 0u);
      const SobRef loc_p1 = slot_sob(slot, 1u);
      dbs_p0.clear();
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].links[0], rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
      host_wqe_sfence();
      emit_frontier(comm, long_mon_comm, fence_dep);
      consume_pending_waits();
      if (need_d2d) {
        emit_d2d_copy_on_comm(D2dCopySpec{send_addr, recv_addr, bytes});
        emit_drain_d2d_on_comm();
      }
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
                       /*auto_dec=*/true);
      emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                       /*auto_dec=*/true);
      bump_comm_long_so();
      comm.submit();
      record_round(long_so_target, round_pi_start, need);
      return;
    }

    // Non-root: push our contribution with BF16-add reduction into the root's recv buffer.
    size_t chunk_len[8]{};
    for (uint32_t i = 0u; i < world_size; ++i) chunk_len[i] = bytes;
    validate_peer_wqe_budget("native_comm::reduce", /*is_two_phase=*/false, chunk_len);

    const uint32_t tx_wqes = comm_detail::count_striped_wqes(bytes, peers[r].num_links);
    if (tx_wqes == 0u || tx_wqes > 0x7FFFu) {
      throw std::invalid_argument("native_comm::reduce: message exceeds the 15-bit GP SOB WQE count");
    }

    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p != rank) need[p][0] += 1u;
    }
    {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(bytes, peers[r].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        need[r][static_cast<size_t>(l)] += static_cast<uint32_t>(
            (len[l] + comm_detail::kSuMaxWqeBytes - 1u) / comm_detail::kSuMaxWqeBytes);
      }
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      write_wqe(peers[p].links[0], rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
    }
    {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(bytes, peers[r].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t cur = off[l];
        size_t left = len[l];
        while (left > 0u) {
          const uint32_t chunk =
              static_cast<uint32_t>(std::min<size_t>(left, comm_detail::kSuMaxWqeBytes));
          write_wqe(peers[r].links[static_cast<size_t>(l)], send_addr + cur, root_recv_va + cur,
                    chunk, peers[r].p1_sob_addr[slot], comm_detail::kRedBf16Add,
                    loc_p1.mmio_addr(), dbs_p1);
          cur += chunk;
          left -= chunk;
        }
      }
    }
    host_wqe_sfence();

    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    ring_dbs(comm, dbs_p0);
    emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
                     /*auto_dec=*/true);
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(tx_wqes), fence_p1,
                     /*auto_dec=*/true);
    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
  }

  void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                 int root) const {
    const size_t eb = dtype_bytes_checked(dtype, "native_comm::broadcast");
    if (root < 0 || static_cast<uint32_t>(root) >= world_size) {
      throw std::invalid_argument("native_comm::broadcast: root rank out of [0, world_size)");
    }
    if (count == 0u) return;
    const size_t bytes = checked_mul(count, eb, "native_comm::broadcast");
    const uint32_t r = static_cast<uint32_t>(root);
    if (rank != r && recv_addr == 0u) {
      throw std::invalid_argument("native_comm::broadcast: null recv device address");
    }
    if (rank == r && send_addr == 0u && recv_addr == 0u) {
      throw std::invalid_argument("native_comm::broadcast: null root buffer address");
    }
    const uint64_t eff_send = (send_addr != 0u) ? send_addr : recv_addr;
    const bool need_d2d = (rank == r) && (eff_send != recv_addr);
    if (need_d2d && intervals_overlap_u64(eff_send, bytes, recv_addr, bytes)) {
      throw std::invalid_argument(
          "native_comm::broadcast: root send and recv must be identical or completely disjoint");
    }
    validate_broadcast_wqe_budget(r, bytes);
    reset_rtr_elision_state();
    const D2dCopySpec self_copy = need_d2d ? D2dCopySpec{eff_send, recv_addr, bytes} : D2dCopySpec{};
    enqueue_broadcast(eff_send, recv_addr, bytes, r, self_copy);
  }

  // ---- P2P batch ----------------------------------------------------------
  void send_recv_batch(const std::vector<P2pOp>& ops) const {
    if (ops.empty()) return;
    reset_rtr_elision_state();
    P2pRecvPkt mine{};
    for (const auto& op : ops) {
      if (op.is_send) continue;
      if (op.bytes == 0u) continue;
      if (op.peer < 0 || static_cast<uint32_t>(op.peer) >= world_size) {
        throw std::invalid_argument("native_comm::send_recv_batch: peer rank out of range");
      }
      if (op.addr == 0u) {
        throw std::invalid_argument("native_comm::send_recv_batch: null recv device address");
      }
      if (mine.count >= kMaxWorldSize) {
        throw std::invalid_argument(
            "native_comm::send_recv_batch: at most 8 recv ops per rank are supported");
      }
      mine.from[mine.count] = static_cast<uint32_t>(op.peer);
      mine.addr[mine.count] = op.addr;
      mine.bytes[mine.count] = static_cast<uint64_t>(op.bytes);
      ++mine.count;
    }
    std::array<P2pRecvPkt, kMaxWorldSize> all{};
    coord->oob_allgather(static_cast<int>(rank), &mine, all.data(), sizeof(P2pRecvPkt));

    // Pair every send op with the peer's matching recv descriptor.
    struct SendXfer {
      uint32_t peer = 0;
      uint64_t lva = 0;
      uint64_t rva = 0;
      size_t bytes = 0;
    };
    std::vector<SendXfer> sends;
    sends.reserve(ops.size());
    for (const auto& op : ops) {
      if (!op.is_send || op.bytes == 0u) continue;
      if (op.peer < 0 || static_cast<uint32_t>(op.peer) >= world_size) {
        throw std::invalid_argument("native_comm::send_recv_batch: peer rank out of range");
      }
      if (op.addr == 0u) {
        throw std::invalid_argument("native_comm::send_recv_batch: null send device address");
      }
      const uint32_t p = static_cast<uint32_t>(op.peer);
      uint64_t rva = 0u;
      bool matched = false;
      for (uint32_t i = 0u; i < all[p].count && i < kMaxWorldSize; ++i) {
        if (all[p].from[i] == rank && all[p].bytes[i] == static_cast<uint64_t>(op.bytes)) {
          rva = all[p].addr[i];
          matched = true;
          break;
        }
      }
      if (!matched) {
        throw std::invalid_argument(
            "native_comm::send_recv_batch: peer " + std::to_string(p) +
            " has no matching recv op of " + std::to_string(op.bytes) + " bytes");
      }
      sends.push_back(SendXfer{p, op.addr, rva, op.bytes});
    }

    // Inbound WQEs: every recv op declared by THIS rank in `mine`.
    uint32_t rx_wqes = 0u;
    for (uint32_t i = 0u; i < mine.count && i < kMaxWorldSize; ++i) {
      const uint32_t src_peer = mine.from[i];
      rx_wqes += comm_detail::count_striped_wqes(static_cast<size_t>(mine.bytes[i]),
                                                 peers[src_peer].num_links);
    }

    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p != rank) need[p][0] += 1u;
    }
    uint32_t tx_wqes = 0u;
    for (const auto& xf : sends) {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        const uint32_t nw = static_cast<uint32_t>(
            (len[l] + comm_detail::kSuMaxWqeBytes - 1u) / comm_detail::kSuMaxWqeBytes);
        need[xf.peer][static_cast<size_t>(l)] += nw;
        tx_wqes += nw;
      }
    }
    const uint32_t exp_p1 = rx_wqes + tx_wqes;
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu) {
      throw std::invalid_argument(
          "native_comm::send_recv_batch: message exceeds the 15-bit GP SOB WQE count");
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      write_wqe(peers[p].links[0], rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
    }
    for (const auto& xf : sends) {
      size_t off[3]{}, len[3]{};
      const int nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t cur = off[l];
        size_t left = len[l];
        while (left > 0u) {
          const uint32_t chunk =
              static_cast<uint32_t>(std::min<size_t>(left, comm_detail::kSuMaxWqeBytes));
          write_wqe(peers[xf.peer].links[static_cast<size_t>(l)], xf.lva + cur, xf.rva + cur, chunk,
                    peers[xf.peer].p1_sob_addr[slot], /*red_cfg=*/0u, loc_p1.mmio_addr(), dbs_p1);
          cur += chunk;
          left -= chunk;
        }
      }
    }
    host_wqe_sfence();

    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    ring_dbs(comm, dbs_p0);
    emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
                     /*auto_dec=*/true);
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                     /*auto_dec=*/true);
    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
    // Point-to-point batch is synchronous (matches the host-visible contract of the HCL backend).
    wait_comm_target(long_so_target);
    reap_completed_rounds();
  }

  // ---- Tier-2 SM3 Long SO hooks ------------------------------------------
  void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
    if (target_value == 0u) return;
    if ((sm3_long_so_idx % 4u) != 0u || sm3_long_so_idx >= kSm3LongSoCount) {
      throw std::invalid_argument(
          "native_comm::wait_long_so: SM3 Long SO index must be 4-aligned and < 8192 (got " +
          std::to_string(sm3_long_so_idx) + ")");
    }
    merge_pending_wait(LongSoRef{comm_detail::kDcoreSmBases[3], 3u, sm3_long_so_idx, target_value});
  }

  HclSyncInfo record_long_so() const {
    HclSyncInfo info{};
    info.long_so_index = static_cast<uint64_t>(comm_long_so_idx);
    info.target_value = long_so_target;
    info.cp_handle = nullptr;
    return info;
  }

  void synchronize() const {
    reset_rtr_elision_state();
    reap_completed_rounds();
    wait_comm_target(long_so_target);
    reap_completed_rounds();
  }

  // ---- 1-RTT Direct-Inbox BF16 all-reduce ---------------------------------
  bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                 size_t count, uint64_t wait_sm3_target) const {
    if (!rt.hcl_bridge_enabled()) return false;
    if (count == 0u) return false;
    if (count > kSmallArMaxBytes / 2u) return false;
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::try_all_reduce_inbox_bf16: null device address");
    }
    reset_rtr_elision_state();
    const size_t bytes = count * 2u;

    // The producer of `send_addr` is the Direct runtime's own SM3 Long SO.
    if (wait_sm3_target > 0u) {
      merge_pending_wait(LongSoRef{comm_detail::kDcoreSmBases[3], 3u, rt.hcl_out_long_so(),
                                   wait_sm3_target});
    }

    const int max_l = (bytes <= kSmallArSingleLinkBytes) ? 1 : 3;
    size_t off[3]{}, len[3]{};
    const int nl = comm_detail::stripe_bytes(bytes, max_l, off, len);
    const uint32_t wqes_per_peer = static_cast<uint32_t>(nl);

    const size_t slot = next_slot();
    const bool need_rtr = (static_cast<int32_t>(slot) == last_used_slot);
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    std::array<std::array<uint32_t, 3>, kMaxWorldSize> need{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      if (need_rtr) need[p][0] += 1u;
      for (int l = 0; l < nl; ++l) need[p][static_cast<size_t>(l)] += 1u;
    }
    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);
    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = 2u * (world_size - 1u) * wqes_per_peer;

    dbs_p0.clear();
    dbs_p1.clear();
    if (need_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].links[0], rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
    }
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      const uint32_t dst_row =
          static_cast<uint32_t>(slot * (world_size - 1u)) + comm_detail::peer_slot_for(p, rank);
      const uint64_t rva_base = peers[p].inbox_va + static_cast<uint64_t>(dst_row) * kInboxRowBytes;
      for (int l = 0; l < nl; ++l) {
        write_wqe(peers[p].links[static_cast<size_t>(l)], send_addr + off[l], rva_base + off[l],
                  static_cast<uint32_t>(len[l]), peers[p].p1_sob_addr[slot], /*red_cfg=*/0u,
                  loc_p1.mmio_addr(), dbs_p1);
      }
    }
    host_wqe_sfence();

    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    if (need_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
    }
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                     /*auto_dec=*/true);
    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
    const uint64_t target = long_so_target;

    // Cached in-card TPC reduction plan (one per sync slot; rebuilt when the
    // buffer pair or element count changes).
    const uint32_t slot_base = static_cast<uint32_t>(slot * (world_size - 1u));
    InboxPlanKey& key = inbox_keys[slot];
    if (!key.valid || key.send != send_addr || key.recv != recv_addr || key.count != count ||
        !inbox_plans[slot]) {
      const uint64_t isa = rt.load_tpc_elf(
          g2m::resolve_tpc_obj_dir({}, "g2m_comm_inbox_reduce_bf16_gaudi2.o") +
          "/g2m_comm_inbox_reduce_bf16_gaudi2.o");
      auto plan = std::make_unique<DirectPlan>(rt);
      const uint32_t cols = static_cast<uint32_t>(count);
      const uint32_t inbox_rows = 8u * (world_size - 1u);
      DirectTpcTensor tensors[3] = {
          DirectTpcTensor{send_addr, DType::BF16, 2u, {cols, 1u, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u},
                          0u},
          DirectTpcTensor{inbox_buf.address(), DType::BF16, 2u,
                          {kInboxRowElems, inbox_rows, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u}, 0u},
          DirectTpcTensor{recv_addr, DType::BF16, 2u, {cols, 1u, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u},
                          0u},
      };
      const uint32_t srfs[3] = {world_size, rank, slot_base};
      const uint32_t n_tiles = (cols + 127u) / 128u;
      plan->add_tpc_grid(isa, tensors, srfs, {n_tiles, 1u, 1u, 1u, 1u}, /*split_dim=*/0u,
                         /*tpcs=*/24u, /*wait_sob=*/-1, /*wait_target=*/0u, /*sig_sob=*/-1);
      plan->prepare();
      inbox_plans[slot] = std::move(plan);
      key.valid = true;
      key.send = send_addr;
      key.recv = recv_addr;
      key.count = count;
    }

    rt.submit_plan_after_hcl(comm_long_so_idx, target, *inbox_plans[slot], /*signal_host=*/true);
    rt.wait_host_credits(1);
    reap_completed_rounds();
    return true;
  }

  // ---- buffer registration -------------------------------------------------
  void register_buffer(uint64_t dev_addr, size_t bytes) {
    if (dev_addr == 0u || bytes == 0u) {
      throw std::invalid_argument(
          "native_comm::register_buffer: dev_addr and bytes must be non-zero");
    }
    RegBufExchange mine{};
    mine.dev_addr = dev_addr;
    mine.bytes = static_cast<uint64_t>(bytes);
    std::array<RegBufExchange, kMaxWorldSize> all{};
    coord->oob_allgather(static_cast<int>(rank), &mine, all.data(), sizeof(RegBufExchange));
    std::vector<uint64_t> peer_vas(static_cast<size_t>(world_size), 0u);
    for (uint32_t r = 0u; r < world_size; ++r) {
      if (all[r].bytes != static_cast<uint64_t>(bytes)) {
        throw std::invalid_argument(
            "native_comm::register_buffer: mismatched buffer sizes across ranks (" +
            std::to_string(bytes) + " vs " + std::to_string(all[r].bytes) + ")");
      }
      if (all[r].dev_addr == 0u) {
        throw std::invalid_argument("native_comm::register_buffer: peer passed a null device address");
      }
      peer_vas[r] = all[r].dev_addr;
    }
    reg_table.register_entry(dev_addr, bytes, std::move(peer_vas));
  }

  void unregister_buffer(uint64_t dev_addr) {
    synchronize();
    reset_rtr_elision_state();
    reg_table.unregister_entry(dev_addr);
  }
};

// =============================================================================
// Impl construction / destruction
// =============================================================================
GaudiRtCommBackend::Impl::Impl(const Device& a_dev, ShmCoord& a_coord, int a_rank,
                               int a_world_size, int a_tier, int group_id, const CommOptions& opts)
    : dev(&a_dev), coord(&a_coord) {
  // ---- 1. Pure host-side fail-closed validation (no OOB / IB / SCAL yet) ----
  if (a_world_size < 2 || a_world_size > static_cast<int>(kMaxWorldSize)) {
    throw std::invalid_argument(
        "native_comm: world_size must be in [2, 8] for same-node HLS2 scale-up (got " +
        std::to_string(a_world_size) + ")");
  }
  if (a_rank < 0 || a_rank >= a_world_size) {
    throw std::invalid_argument("native_comm: rank out of [0, world_size)");
  }
  rank = static_cast<uint32_t>(a_rank);
  world_size = static_cast<uint32_t>(a_world_size);
  allowed_mask = opts.allowed_card_mask;
  allow_all = opts.allow_all_modules;
  tier = std::min(std::max(a_tier, 1), 2);

  comm_detail::validate_allowed_card_mask(opts.allowed_card_mask, opts.allow_all_modules);

  my_mod = dev->info().module_id;
  if (my_mod >= kMaxWorldSize) {
    throw std::invalid_argument("native_comm: local module_id " + std::to_string(my_mod) +
                                " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((opts.allowed_card_mask & (1u << my_mod)) == 0u) {
    throw std::invalid_argument("native_comm: local module_id " + std::to_string(my_mod) +
                                " is not permitted by allowed_card_mask");
  }
  if (group_id >= 0 && a_world_size != coord->world_size()) {
    throw std::invalid_argument(
        "native_comm: subgroup communicators (group_id >= 0) are not supported by the native "
        "backend; world_size must match the ShmCoord world");
  }

  // ---- 2. Module-ID exchange + topology guard ------------------------------
  std::array<uint32_t, kMaxWorldSize> mods{};
  coord->oob_allgather(a_rank, &my_mod, mods.data(), sizeof(uint32_t));
  comm_detail::validate_comm_topology_mask(my_mod, mods.data(), world_size, opts.allowed_card_mask,
                                           opts.allow_all_modules);

  // ---- 3. SCAL handle from the device fd ----------------------------------
  synDeviceInfoV2 dinfo{};
  check(synDeviceGetInfoV2(dev->id(), &dinfo), "native_comm synDeviceGetInfoV2");
  core_fd = static_cast<int>(dinfo.fd);
  if (scal_get_handle_from_fd(core_fd, &scal) != SCAL_SUCCESS || !scal) {
    throw std::runtime_error("native_comm: scal_get_handle_from_fd failed (fd=" +
                             std::to_string(core_fd) + ")");
  }
  if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) != SCAL_SUCCESS || !host_pool) {
    throw std::runtime_error("native_comm: SCAL pool 'host_shared' not found");
  }

  // ---- 4. Per-process comm slot + private scaleout_send ARC stream ---------
  comm_idx = acquire_comm_slot();
  try {
    const std::string stream_name = "scaleout_send" + std::to_string(4u + comm_idx);
    comm.open(scal, stream_name.c_str(), kCommCcbBytes,
              static_cast<uint8_t>(SCHED_SCALEOUT_SEND_ARC_CMD_NOP), host_pool,
              /*pad_cmd_align=*/true, /*high_priority=*/false);

    comm_detail::comm_fence_ids(comm_idx, fence_dep, fence_rtr, fence_p1, fence_p2);

    // ---- 5. Disjoint SM1 GP SOB / GP monitor / SM3 Long SO partitions -------
    scal_so_pool_info gp_sos{};
    if (!query_so_pool(scal, "network_gp_sos_3", gp_sos) || gp_sos.smIndex != 1u) {
      throw std::runtime_error("native_comm: SM1 SOB pool 'network_gp_sos_3' unavailable");
    }
    const uint32_t sob_off = comm_idx * comm_detail::kSobsPerComm;
    if (sob_off + comm_detail::kSobsPerComm > gp_sos.size) {
      throw std::runtime_error("native_comm: SM1 network_gp_sos_3 has insufficient room for " +
                               std::to_string(comm_detail::kSobsPerComm) + " SOBs");
    }
    const uint64_t sm1_base =
        (gp_sos.smBaseAddr != 0u) ? gp_sos.smBaseAddr : comm_detail::kDcoreSmBases[1];
    sob_base = SobRef{sm1_base, 1u, gp_sos.baseIdx + sob_off, 1u};
    d2d_sob = SobRef{sm1_base, 1u,
                     gp_sos.baseIdx + sob_off + comm_detail::kNumSyncSlots * comm_detail::kSobsPerSlot,
                     1u};

    scal_monitor_pool_info gp_mon_info{};
    bool have_gp_mon = query_mon_pool(scal, "network_gp_monitors_2", gp_mon_info);
    if (!have_gp_mon || gp_mon_info.smIndex != 1u) {
      have_gp_mon = query_mon_pool(scal, "network_gp_monitors_0", gp_mon_info);
    }
    if (!have_gp_mon || gp_mon_info.smIndex != 1u) {
      throw std::runtime_error("native_comm: SM1 GP monitor pool unavailable");
    }
    const uint32_t mon_off = (gp_mon_info.size >= 384u) ? 256u : 0u;
    const uint32_t mon_idx = gp_mon_info.baseIdx + mon_off + comm_idx;
    if (mon_idx + 1u > gp_mon_info.baseIdx + gp_mon_info.size) {
      throw std::runtime_error("native_comm: SM1 GP monitor pool exhausted");
    }
    const uint64_t sm1_mon_base =
        (gp_mon_info.smBaseAddr != 0u) ? gp_mon_info.smBaseAddr : comm_detail::kDcoreSmBases[1];
    gp_mon = MonRef{sm1_mon_base, 1u, mon_idx, 1u, 1u};

    scal_so_pool_info lso{};
    if (!query_so_pool(scal, "long_sos", lso) || lso.smIndex != 3u) {
      throw std::runtime_error("native_comm: SM3 Long SO pool 'long_sos' unavailable");
    }
    const uint32_t prefix = long_so_reserved_prefix(scal, lso);
    const uint32_t lso_base = align_up_u32(lso.baseIdx + prefix, kLongSoAlign);
    comm_long_so_idx = lso_base + comm_idx * kLongSoAlign;
    if (comm_long_so_idx + kLongSoAlign > lso.baseIdx + lso.size) {
      throw std::runtime_error("native_comm: SM3 'long_sos' has insufficient room for an 8-entry "
                               "comm Long SO partition");
    }
    scal_sm_info_t smi{};
    if (scal_get_sm_info(scal, 3u, &smi) != SCAL_SUCCESS || !smi.objs) {
      throw std::runtime_error("native_comm: SCAL SM3 objs are not mapped to user space");
    }
    sm3_objs = smi.objs;
    for (uint32_t k = 1u; k < 4u; ++k) {
      scal_write_mapped_reg(&sm3_objs[comm_long_so_idx + k],
                            comm_detail::encode_sob_set(0u, /*is_long=*/false));
    }
    scal_write_mapped_reg(&sm3_objs[comm_long_so_idx + 0u],
                          comm_detail::encode_sob_set(0u, /*is_long=*/true));

    scal_monitor_pool_info lmon_info{};
    bool have_lmon = false;
    static constexpr const char* kLongMonNames[4] = {"network_long_monitors_3",
                                                     "network_long_monitors_2",
                                                     "network_long_monitors_1",
                                                     "network_long_monitors_0"};
    for (const char* nm : kLongMonNames) {
      if (query_mon_pool(scal, nm, lmon_info) && lmon_info.smIndex == 3u) {
        have_lmon = true;
        break;
      }
    }
    if (!have_lmon) {
      throw std::runtime_error("native_comm: SM3 Long monitor pool unavailable");
    }
    long_mon_comm = align_up_u32(lmon_info.baseIdx, kLongMonAlign) +
                    comm_idx * kLongMonPerStream;
    if (long_mon_comm + kLongMonPerStream > lmon_info.baseIdx + lmon_info.size) {
      throw std::runtime_error("native_comm: SM3 Long monitor pool exhausted");
    }

    scal_so_pool_info wa_info{};
    if (query_so_pool(scal, "sos_pool_long_monitor_wa", wa_info)) {
      const uint64_t wa_base =
          (wa_info.smBaseAddr != 0u) ? wa_info.smBaseAddr : comm_detail::kDcoreSmBases[0];
      wa_sob_addr = wa_base + static_cast<uint64_t>(wa_info.baseIdx) * 4ULL;
    } else {
      wa_sob_addr = comm_detail::kDcoreSmBases[0] + static_cast<uint64_t>(comm_detail::kSw67146WaSob) * 4ULL;
    }

    // ---- 6. HLS2 QPs: 3 direct scale-up links per peer --------------------
    HblTransport& tr = comm_detail::get_process_hbl_transport(core_fd, my_mod,
                                                              opts.allowed_card_mask,
                                                              opts.allow_all_modules);
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      PeerConn& pc = peers[p];
      pc.module_id = mods[p];
      uint32_t loc_ports[3]{}, peer_ports[3]{};
      pc.num_links = comm_detail::find_hls2_scaleup_links(my_mod, mods[p], loc_ports, peer_ports);
      if (pc.num_links != 3) {
        throw std::runtime_error(
            "native_comm: failed to resolve 3 direct HLS2 scale-up links between module " +
            std::to_string(my_mod) + " and module " + std::to_string(mods[p]));
      }
      for (int l = 0; l < pc.num_links; ++l) {
        comm_detail::validate_hls2_port_allowed(my_mod, loc_ports[l], opts.allowed_card_mask);
        tr.create_init_qp(pc.links[static_cast<size_t>(l)], loc_ports[l], kQpWqSize);
      }
    }

    // ---- 7. RTR dummy + inbox ring, zeroed on a scratch stream -----------
    rtr_dummy_buf = DeviceBuffer(*dev, 256u);
    const uint64_t inbox_bytes =
        static_cast<uint64_t>(kInboxRowBytes) * static_cast<uint64_t>(world_size - 1u) *
        static_cast<uint64_t>(comm_detail::kNumSyncSlots);
    inbox_buf = DeviceBuffer(*dev, inbox_bytes);
    {
      Stream zero_stream(*dev);
      zero_stream.zero(rtr_dummy_buf, 0u, rtr_dummy_buf.size());
      zero_stream.zero(inbox_buf, 0u, inbox_buf.size());
      zero_stream.synchronize();
    }

    // ---- 8. Reset all 25 GP SOBs and prime the comm Long SO ---------------
    for (uint32_t i = 0u; i < comm_detail::kSobsPerComm; ++i) {
      comm.lbw(sob_base.mmio_addr(i), comm_detail::encode_sob_set(0u, /*is_long=*/false));
    }
    bump_comm_long_so();  // long_so_target = 1
    comm.submit();
    wait_comm_target(long_so_target);

    // ---- 9. Handshake: QP numbers, dummy/inbox VAs, SOB addresses ---------
    HandshakePacket my_hs{};
    my_hs.rank = rank;
    my_hs.module_id = my_mod;
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        my_hs.qpn[p][l] = peers[p].links[static_cast<size_t>(l)].local_qpn;
      }
    }
    my_hs.rtr_dummy_va = rtr_dummy_buf.address();
    my_hs.inbox_va = inbox_buf.address();
    for (size_t s = 0; s < comm_detail::kNumSyncSlots; ++s) {
      my_hs.rtr_sob_addr[s] = slot_sob(s, 0u).mmio_addr();
      my_hs.p1_sob_addr[s] = slot_sob(s, 1u).mmio_addr();
      my_hs.p2_sob_addr[s] = slot_sob(s, 2u).mmio_addr();
    }

    std::string created_shm_path;
    if (rank == 0u) {
      static std::atomic<uint64_t> g_shm_seq{1};
      const uint64_t seq_id = g_shm_seq.fetch_add(1u, std::memory_order_relaxed);
      const uint64_t ts = static_cast<uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count());
      char path[64]{};
      std::snprintf(path, sizeof(path), "/dev/shm/g2m_nva_%d_%llu_%llu", static_cast<int>(::getpid()),
                    static_cast<unsigned long long>(seq_id),
                    static_cast<unsigned long long>(ts & 0xFFFFFull));
      const int sfd = ::open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
      if (sfd >= 0) {
        if (::ftruncate(sfd, 4096) == 0) {
          void* p = ::mmap(nullptr, 4096u, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
          if (p != MAP_FAILED) {
            std::memset(p, 0, 4096u);
            shm_page = static_cast<ShmVaPage*>(p);
            const size_t plen = std::min(std::strlen(path), sizeof(my_hs.shm_path) - 1u);
            std::memcpy(my_hs.shm_path, path, plen);
            my_hs.shm_path[plen] = '\0';
            created_shm_path = path;
          }
        }
        ::close(sfd);
        if (!shm_page) ::unlink(path);
      }
    }

    std::array<HandshakePacket, kMaxWorldSize> all_hs{};
    coord->oob_allgather(a_rank, &my_hs, all_hs.data(), sizeof(HandshakePacket));

    if (rank != 0u && all_hs[0].shm_path[0] != '\0') {
      char peer_path[65]{};
      std::memcpy(peer_path, all_hs[0].shm_path, 64u);
      peer_path[64] = '\0';
      const int sfd = ::open(peer_path, O_RDWR);
      if (sfd >= 0) {
        void* p = ::mmap(nullptr, 4096u, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
        if (p != MAP_FAILED) shm_page = static_cast<ShmVaPage*>(p);
        ::close(sfd);
      }
    }
    uint8_t my_shm_ok = (shm_page != nullptr) ? 1u : 0u;
    std::array<uint8_t, kMaxWorldSize> all_shm_ok{};
    coord->oob_allgather(a_rank, &my_shm_ok, all_shm_ok.data(), sizeof(uint8_t));
    if (rank == 0u && !created_shm_path.empty()) {
      ::unlink(created_shm_path.c_str());
      created_shm_path.clear();
    }
    bool all_have_shm = true;
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (all_shm_ok[p] == 0u) {
        all_have_shm = false;
        break;
      }
    }
    if (!all_have_shm) {
      // Rank 0 could not create the page (or any peer could not map it): all ranks
      // unanimously fall back to OOB VA exchange so collective sync paths never diverge.
      if (shm_page) {
        ::munmap(shm_page, 4096u);
        shm_page = nullptr;
      }
      shm_epoch = 0u;
    }

    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      PeerConn& pc = peers[p];
      const HandshakePacket& peer_hs = all_hs[p];
      pc.rtr_dummy_va = peer_hs.rtr_dummy_va;
      pc.inbox_va = peer_hs.inbox_va;
      for (size_t s = 0; s < comm_detail::kNumSyncSlots; ++s) {
        pc.rtr_sob_addr[s] = peer_hs.rtr_sob_addr[s];
        pc.p1_sob_addr[s] = peer_hs.p1_sob_addr[s];
        pc.p2_sob_addr[s] = peer_hs.p2_sob_addr[s];
      }
      for (int l = 0; l < pc.num_links; ++l) {
        tr.connect_qp_scaleup(pc.links[static_cast<size_t>(l)], peer_hs.qpn[rank][l]);
      }
    }

    hw_chain_supported = true;
  } catch (...) {
    // Best-effort unwind of everything acquired so far; no work is in flight yet.
    try {
      if (core_fd >= 0) {
        HblTransport& tr = comm_detail::get_process_hbl_transport(core_fd, my_mod, allowed_mask,
                                                                  allow_all);
        for (uint32_t p = 0u; p < world_size; ++p) {
          if (p == rank) continue;
          for (int l = 0; l < peers[p].num_links; ++l) {
            if (peers[p].links[static_cast<size_t>(l)].local_qpn != 0u) {
              tr.destroy_qp(peers[p].links[static_cast<size_t>(l)]);
            }
          }
        }
      }
    } catch (...) {
    }
    if (comm.stream) comm.close();
    if (shm_page) {
      ::munmap(shm_page, 4096u);
      shm_page = nullptr;
    }
    release_comm_slot(comm_idx);
    throw;
  }
}

GaudiRtCommBackend::Impl::~Impl() {
  bool clean = true;
  try {
    synchronize();
  } catch (...) {
    clean = false;
  }
  if (!clean) {
    // Drain failed (e.g. a peer timed out): never destroy QPs, CCB rings or the
    // SMEM page that in-flight hardware may still reference. Quarantine them for
    // the lifetime of the process; the comm slot stays reserved.
    quarantined = true;
    return;
  }
  try {
    HblTransport& tr = comm_detail::get_process_hbl_transport(core_fd, my_mod, allowed_mask,
                                                              allow_all);
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        tr.destroy_qp(peers[p].links[static_cast<size_t>(l)]);
      }
    }
  } catch (...) {
  }
  if (comm.stream) comm.close();
  if (shm_page) {
    ::munmap(shm_page, 4096u);
    shm_page = nullptr;
  }
  release_comm_slot(comm_idx);
}

// =============================================================================
// GaudiRtCommBackend public surface
// =============================================================================
GaudiRtCommBackend::GaudiRtCommBackend(const Device& dev, ShmCoord& coord, int rank, int world_size,
                                       int requested_tier, int group_id, const CommOptions& opts)
    : impl_(std::make_unique<Impl>(dev, coord, rank, world_size, requested_tier, group_id, opts)) {}

GaudiRtCommBackend::~GaudiRtCommBackend() = default;

CommBackendKind GaudiRtCommBackend::kind() const noexcept { return CommBackendKind::Native; }
int GaudiRtCommBackend::rank() const noexcept { return static_cast<int>(impl_->rank); }
int GaudiRtCommBackend::world_size() const noexcept { return static_cast<int>(impl_->world_size); }
int GaudiRtCommBackend::tier() const noexcept { return impl_->tier; }
bool GaudiRtCommBackend::hw_chain_supported() const noexcept { return impl_->hw_chain_supported; }

void GaudiRtCommBackend::all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                                    hcclDataType_t dtype) const {
  impl_->all_gather(send_addr, recv_addr, send_count, dtype);
}

void GaudiRtCommBackend::reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                        hcclDataType_t dtype, hcclRedOp_t op) const {
  impl_->reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
}

void GaudiRtCommBackend::broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                   hcclDataType_t dtype, int root) const {
  impl_->broadcast(send_addr, recv_addr, count, dtype, root);
}

void GaudiRtCommBackend::reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                hcclDataType_t dtype, int root, hcclRedOp_t op) const {
  impl_->reduce(send_addr, recv_addr, count, dtype, root, op);
}

void GaudiRtCommBackend::all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                    hcclDataType_t dtype, hcclRedOp_t op) const {
  impl_->all_reduce(send_addr, recv_addr, count, dtype, op);
}

void GaudiRtCommBackend::send_recv_batch(const std::vector<P2pOp>& ops) const {
  impl_->send_recv_batch(ops);
}

void GaudiRtCommBackend::wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
  impl_->wait_long_so(sm3_long_so_idx, target_value);
}

HclSyncInfo GaudiRtCommBackend::record_long_so() const { return impl_->record_long_so(); }

void GaudiRtCommBackend::synchronize() const { impl_->synchronize(); }

void GaudiRtCommBackend::register_buffer(uint64_t dev_addr, size_t bytes) {
  impl_->register_buffer(dev_addr, bytes);
}

void GaudiRtCommBackend::unregister_buffer(uint64_t dev_addr) {
  impl_->unregister_buffer(dev_addr);
}

bool GaudiRtCommBackend::try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr,
                                                   uint64_t recv_addr, size_t count,
                                                   uint64_t wait_sm3_target) const {
  return impl_->try_all_reduce_inbox_bf16(rt, send_addr, recv_addr, count, wait_sm3_target);
}

std::unique_ptr<CommBackend> create_native_comm_backend(const Device& dev, ShmCoord& coord,
                                                        int rank, int world_size,
                                                        int requested_tier, int group_id,
                                                        const CommOptions& opts) {
  return std::make_unique<GaudiRtCommBackend>(dev, coord, rank, world_size, requested_tier,
                                              group_id, opts);
}

}  // namespace g2m
