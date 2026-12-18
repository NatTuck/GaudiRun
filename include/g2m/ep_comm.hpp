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

class EpCommunicator {
public:
    // tier: 1 = host spin sync; 2 = hardware SM2<->SM3 LongSO chaining (overridable via G2M_COMM_TIER).
    // group_id < 0: global world communicator; group_id >= 0: subgroup communicator (ranks sharing group_id).
    EpCommunicator(const Device& dev, ShmCoord& coord, int rank, int world_size,
                   int requested_tier = 2, int group_id = -1);
    ~EpCommunicator();
    EpCommunicator(const EpCommunicator&) = delete;
    EpCommunicator& operator=(const EpCommunicator&) = delete;

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    int tier() const { return tier_; }
    bool hw_chain_supported() const { return hw_chain_supported_; }

    // Collective operations taking 64-bit HBM device addresses.
    struct P2pOp {
        bool is_send = false;
        int peer = 0;
        uint64_t addr = 0;
        size_t bytes = 0;
    };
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

    // Host synchronize HCL stream (pure userspace spin when scal-g2m.json sets enable_isr:false).
    void synchronize() const;

    synStreamHandle syn_stream() const { return stream_.handle(); }

private:
    int rank_ = 0;
    int world_size_ = 1;
    int tier_ = 1;
    bool hw_chain_supported_ = false;
    ShmCoord* coord_ = nullptr;
    Stream stream_;
    hcclComm_t comm_ = nullptr;
    void* hcl_stream_ = nullptr;

    using FnGetHclStream = void* (*)(synStreamHandle);
    using FnStreamWaitEvent = void (*)(void* fake_this, void* hcl_stream, HclSyncInfo params);
    using FnEventRecord = HclSyncInfo (*)(void* fake_this, void* hcl_stream, bool is_collect_time,
                                          uint64_t ts_handle, uint32_t ts_offset);
    FnGetHclStream fn_get_hcl_stream_ = nullptr;
    FnStreamWaitEvent fn_stream_wait_event_ = nullptr;
    FnEventRecord fn_event_record_ = nullptr;
};

}  // namespace g2m
