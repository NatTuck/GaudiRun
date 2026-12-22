// Lock-free POSIX /dev/shm coordinator for multi-process Gaudi2 ranks (1 process per card).
// Handles HCCL UniqueId exchange (no MPI/Gloo needed), spin-barriers, and multi-rank worker spawning.
#pragma once

#include <hccl_types.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace g2m {

inline constexpr int kMaxRanks = 8;

struct alignas(64) ShmBoard {
    uint32_t magic;
    uint32_t world_size;
    std::atomic<uint32_t> ready_count;
    std::atomic<uint32_t> error_flag;
    std::atomic<uint32_t> hccl_id_ready;
    hcclUniqueId hccl_uid;
    hcclUniqueId hccl_uids[kMaxRanks];

    alignas(64) std::atomic<uint32_t> barrier_arrived;
    alignas(64) std::atomic<uint32_t> barrier_sense;

    // Lightweight per-rank scalar scratchpad (for timing aggregation / reduction in benchmarks).
    alignas(64) double rank_metrics[kMaxRanks][8];
    alignas(64) uint64_t rank_checksums[kMaxRanks];
    alignas(64) int32_t bcast_i32[32];
    alignas(64) int32_t bcast_i32_banks[2][128];

    // Per-rank MTPVarlen discrete-bucket scheduling sync scratchpad.
    alignas(64) int32_t mtp_best_q[kMaxRanks];
    alignas(64) int32_t mtp_min_q[kMaxRanks];
    alignas(64) double mtp_expected[kMaxRanks][16];
    alignas(64) double mtp_times[kMaxRanks][16];

    // Model-owned opaque per-rank scratch area (80 KiB total, e.g. online replica hit histograms).
    alignas(64) uint8_t model_scratch[kMaxRanks][40 * 64 * sizeof(uint32_t)];

    // Out-of-band allgather staging slots (1 KiB per rank per chunked oob_allgather round).
    alignas(64) uint8_t oob_slots[kMaxRanks][1024];
};

class ShmCoord {
public:
    // Create (owner=true) or attach (owner=false) a /dev/shm/<name> board.
    ShmCoord(const std::string& name, int world_size, bool owner);
    ~ShmCoord();
    ShmCoord(const ShmCoord&) = delete;
    ShmCoord& operator=(const ShmCoord&) = delete;

    ShmBoard& board() { return *board_; }
    const ShmBoard& board() const { return *board_; }
    int world_size() const { return world_size_; }

    // Sense-reversing lock-free spin barrier across all `world_size` processes.
    // Throws if any rank sets error_flag or timeout_ms expires.
    void barrier(uint64_t timeout_ms = 60000);

    // Rank 0 publishes hcclUniqueId; all ranks receive a copy.
    void broadcast_hccl_uid(int rank, hcclUniqueId& uid);
    // Subgroup broadcast: local_rank==0 of each group_id in [0..kMaxRanks-1] publishes its uid; all peers in group_id receive it.
    void broadcast_hccl_uid_group(int group_id, int local_rank, hcclUniqueId& uid);

    // Out-of-band allgather of `bytes` per rank through the SHM board (chunked <= 1024 B per rank per round).
    // `recv_buf` must hold `world_size * bytes`; rank r's slice lands at recv_buf + r * bytes.
    void oob_allgather(int rank, const void* send_buf, void* recv_buf, size_t bytes);

    // Double-buffered (sense-indexed ping-pong) rank-0 broadcast of `count <= 128` int32 values.
    // Safe for arbitrary back-to-back calls with only a single barrier per broadcast (zero overwrite race).
    void bcast_i32(int rank, int32_t* data, size_t count);

    void signal_error() noexcept;
    bool has_error() const noexcept;

private:
    std::string name_;
    int world_size_ = 1;
    bool owner_ = false;
    int fd_ = -1;
    ShmBoard* board_ = nullptr;
    uint32_t local_sense_ = 0;
};

// Spawn `modules.size()` child processes (one per Gaudi2 module_id), invoke `worker_fn(rank, module_id, shm_name)`,
// wait for all children, and return 0 iff all children exit with status 0.
int run_multi_rank(const std::vector<int>& modules,
                   const std::string& shm_name,
                   const std::function<int(int rank, int world_size, int module_id, const std::string& shm_name)>& worker_fn);

}  // namespace g2m
