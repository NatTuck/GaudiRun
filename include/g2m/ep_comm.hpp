// Multi-card EP/DP collective communicator over stock SynapseAI 1.24.1 libhcl.so (HCCL)
// supporting Tier-1 (low-latency spin sync with enable_isr:false) and Tier-2 (hardware SM2 <-> SM3 LongSO chaining).
#pragma once

#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"

#include <hccl.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace g2m {

// Exact ABI match to hcl::syncInfo in libhcl.so (verified against SynapseAI 1.24.1).
struct HclSyncInfo {
    uint64_t long_so_index = 0;
    uint64_t target_value = 0;
    void* cp_handle = nullptr;
};
static_assert(sizeof(HclSyncInfo) == 24, "HclSyncInfo must match 24-byte hcl::syncInfo ABI");

class DirectRuntime;

enum class CommBackendKind : uint8_t { Hcl = 0, Native = 1 };
inline constexpr uint32_t kDefaultAllowedCardMask = 0x0Fu;

struct CommOptions {
    CommBackendKind backend = CommBackendKind::Hcl;
    uint32_t allowed_card_mask = kDefaultAllowedCardMask;
    bool allow_all_modules = false;
};

inline CommOptions make_comm_options(CommBackendKind kind, const std::vector<int>& modules) noexcept {
    CommOptions o{};
    o.backend = kind;
    uint32_t mask = 0u;
    for (int m : modules) {
        if (m >= 0 && m < 32) mask |= (1u << uint32_t(m));
    }
    if (mask != 0u) {
        o.allowed_card_mask = mask;
        o.allow_all_modules = ((mask & ~kDefaultAllowedCardMask) != 0u);
    }
    return o;
}

// Abstract collective transport behind EpCommunicator (HCL/HCCL or direct native RDMA).
class CommBackend {
public:
    struct P2pOp {
        bool is_send = false;
        int peer = 0;
        uint64_t addr = 0;
        size_t bytes = 0;
    };
    virtual ~CommBackend() = default;
    virtual CommBackendKind kind() const noexcept = 0;
    virtual int rank() const noexcept = 0;
    virtual int world_size() const noexcept = 0;
    virtual int tier() const noexcept = 0;
    virtual bool hw_chain_supported() const noexcept = 0;
    virtual void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const = 0;
    virtual void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count, hcclDataType_t dtype, hcclRedOp_t op) const = 0;
    virtual void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root) const = 0;
    virtual void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root, hcclRedOp_t op) const = 0;
    virtual void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, hcclRedOp_t op) const = 0;
    virtual void send_recv_batch(const std::vector<P2pOp>& ops) const = 0;
    virtual void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const = 0;
    virtual HclSyncInfo record_long_so() const = 0;
    virtual void synchronize() const = 0;
    virtual void register_buffer(uint64_t dev_addr, size_t bytes) { (void)dev_addr; (void)bytes; }
    virtual void unregister_buffer(uint64_t dev_addr) { (void)dev_addr; }
    virtual synStreamHandle syn_stream() const noexcept { return nullptr; }
    virtual bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                           size_t count, uint64_t wait_sm3_target) const {
        (void)rt; (void)send_addr; (void)recv_addr; (void)count; (void)wait_sm3_target;
        return false;
    }
};

// Factory implemented in src/comm/native_comm_backend.cpp (dlopen-only, zero link dependencies).
std::unique_ptr<CommBackend> create_native_comm_backend(
    const Device& dev, ShmCoord& coord, int rank, int world_size,
    int requested_tier, int group_id, const CommOptions& opts);

class EpCommunicator {
public:
    using P2pOp = CommBackend::P2pOp;

    // tier: 1 = host spin sync; 2 = hardware SM2<->SM3 LongSO chaining (overridable via G2M_COMM_TIER).
    // group_id < 0: global world communicator; group_id >= 0: subgroup communicator (ranks sharing group_id).
    EpCommunicator(const Device& dev, ShmCoord& coord, int rank, int world_size,
                   int requested_tier = 2, int group_id = -1, CommOptions opts = {});
    ~EpCommunicator();
    EpCommunicator(const EpCommunicator&) = delete;
    EpCommunicator& operator=(const EpCommunicator&) = delete;

    CommBackendKind backend_kind() const { return backend_->kind(); }
    int rank() const { return backend_->rank(); }
    int world_size() const { return backend_->world_size(); }
    int tier() const { return backend_->tier(); }
    bool hw_chain_supported() const { return backend_->hw_chain_supported(); }

    // Collective operations taking 64-bit HBM device addresses.
    void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const;
    void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count, hcclDataType_t dtype,
                        hcclRedOp_t op = hcclSum) const;
    void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root) const;
    void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root,
                hcclRedOp_t op = hcclSum) const;
    void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                    hcclRedOp_t op = hcclSum) const;
    void send_recv_batch(const std::vector<P2pOp>& ops) const;
    ShmCoord* coord() const { return coord_; }

    // Tier-2 hardware sync hooks into HCL's SM3 LongSO engine (zero host wait, zero LD_PRELOAD).
    void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const;
    HclSyncInfo record_long_so() const;

    // Host synchronize collective stream (pure userspace spin when scal-g2m.json sets enable_isr:false).
    void synchronize() const;

    synStreamHandle syn_stream() const { return backend_->syn_stream(); }
    void register_buffer(uint64_t dev_addr, size_t bytes) { backend_->register_buffer(dev_addr, bytes); }
    void unregister_buffer(uint64_t dev_addr) { backend_->unregister_buffer(dev_addr); }
    bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                   size_t count, uint64_t wait_sm3_target) const {
        return backend_->try_all_reduce_inbox_bf16(rt, send_addr, recv_addr, count, wait_sm3_target);
    }

private:
    ShmCoord* coord_ = nullptr;
    std::unique_ptr<CommBackend> backend_;
};

}  // namespace g2m
