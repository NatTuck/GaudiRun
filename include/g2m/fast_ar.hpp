#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace g2m {

class DirectRuntime;
class ShmCoord;

struct alignas(64) FastArShmArena {
    static constexpr uint64_t kMagic = 0x47324D4641523031ull;  // "G2MFAR01"
    static constexpr int kMaxRanks = 8;
    static constexpr size_t kMaxElems = 65536u;  // Generic BF16 staging capacity (128 KiB/rank)

    struct alignas(64) SeqSlot {
        std::atomic<uint64_t> v{0};
    };
    struct alignas(64) OkSlot {
        std::atomic<uint32_t> v{0};
    };

    alignas(64) std::atomic<uint64_t> magic{0};
    alignas(64) uint32_t world_size = 0;
    alignas(64) std::atomic<uint32_t> joined_cnt{0};
    alignas(64) std::atomic<uint32_t> all_ok{0};
    SeqSlot ready_seq[kMaxRanks];
    SeqSlot done_seq[kMaxRanks];
    OkSlot map_ok[kMaxRanks];

    alignas(4096) uint16_t send_buf[kMaxRanks][kMaxElems];
    alignas(4096) uint16_t recv_buf[kMaxElems];
};

// 4-card PCIe-SHM CPU AVX-512 Fast AllReduce channel.
// Each rank maps a POSIX /dev/shm arena into Gaudi2 PCIe DMA VA space so device plans
// can write/read send_buf/recv_buf directly, and CPU ranks execute parallel sliced RNE sums.
class FastArChannel {
public:
    FastArChannel(DirectRuntime& rt, ShmCoord& coord, int rank, int world_size,
                  const std::string& shm_name);
    ~FastArChannel();
    FastArChannel(const FastArChannel&) = delete;
    FastArChannel& operator=(const FastArChannel&) = delete;

    bool enabled() const { return enabled_; }
    uint64_t send_dev_va() const { return send_dev_va_; }
    uint64_t recv_dev_va() const { return recv_dev_va_; }
    uint16_t* send_host_ptr() { return arena_ ? arena_->send_buf[rank_] : nullptr; }
    const uint16_t* recv_host_ptr() const { return arena_ ? arena_->recv_buf : nullptr; }

    // Synchronizes all ranks via ready_seq, reduces `elems` BF16 elements (FP32 sum + IEEE RNE)
    // in parallel slices across ranks into arena->recv_buf, and barriers via done_seq.
    void all_reduce_bf16(size_t elems);

private:
    void cleanup() noexcept;

    DirectRuntime& rt_;
    int rank_ = 0;
    int world_size_ = 1;
    bool enabled_ = false;
    std::string shm_name_;
    size_t shm_bytes_ = 0;
    FastArShmArena* arena_ = nullptr;
    uint64_t base_dev_va_ = 0;
    uint64_t send_dev_va_ = 0;
    uint64_t recv_dev_va_ = 0;
    uint64_t seq_ = 1;
};

}  // namespace g2m
