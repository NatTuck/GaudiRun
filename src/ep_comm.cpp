#include "g2m/ep_comm.hpp"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace g2m {

namespace {
void hccl_check(hcclResult_t rc, const char* op) {
    if (rc == hcclSuccess) return;
    const char* err = hcclGetErrorString(rc);
    const char* detail = hcclGetLastErrorMessage();
    std::string msg = std::string("HCCL ") + op + " failed: " + (err ? err : "unknown") +
                      " (rc=" + std::to_string(int(rc)) + ")";
    if (detail && *detail) msg += std::string(" [") + detail + "]";
    throw std::runtime_error(msg);
}
}  // namespace

EpCommunicator::EpCommunicator(const Device& dev, ShmCoord& coord, int rank, int world_size,
                               int requested_tier, int group_id)
    : rank_(rank), world_size_(world_size), tier_(requested_tier), coord_(&coord), stream_(dev) {
    if (const char* env = std::getenv("G2M_COMM_TIER"); env && *env) {
        tier_ = std::atoi(env);
    }
    if (tier_ < 1) tier_ = 1;
    if (tier_ > 2) tier_ = 2;

    if (world_size_ > 1) {
        hcclUniqueId uid{};
        if (rank_ == 0) {
            hccl_check(hcclGetUniqueId(&uid), "hcclGetUniqueId");
        }
        if (group_id >= 0) {
            coord.broadcast_hccl_uid_group(group_id, rank_, uid);
        } else {
            coord.broadcast_hccl_uid(rank_, uid);
        }
        hccl_check(hcclCommInitRank(&comm_, world_size_, uid, rank_), "hcclCommInitRank");

        // Warmup collective on stream_ so Synapse materializes the underlying HCL stream handle
        // and pre-initializes all scale-up QPs before timing or LongSO chaining.
        DeviceBuffer warm(dev, 4096);
        stream_.zero(warm, 0, warm.size());
        stream_.synchronize();
        hccl_check(hcclAllReduce(reinterpret_cast<const void*>(warm.address()),
                                 reinterpret_cast<void*>(warm.address()),
                                 16, hcclBfloat16, hcclSum, comm_, stream_.handle()),
                   "warmup hcclAllReduce");
        stream_.synchronize();
    }

    // Resolve direct HCL LongSO symbols already loaded by libSynapse.so / libhcl.so (zero LD_PRELOAD).
    fn_get_hcl_stream_ = reinterpret_cast<FnGetHclStream>(
        dlsym(RTLD_DEFAULT, "_Z27synStreamGetHclStreamHandleP20InternalStreamHandle"));
    fn_stream_wait_event_ = reinterpret_cast<FnStreamWaitEvent>(
        dlsym(RTLD_DEFAULT, "_ZN3hcl16HclPublicStreams15streamWaitEventEPNS_23InternalHclStreamHandleENS_8syncInfoE"));
    fn_event_record_ = reinterpret_cast<FnEventRecord>(
        dlsym(RTLD_DEFAULT, "_ZN3hcl16HclPublicStreams11eventRecordEPNS_23InternalHclStreamHandleEbmj"));

    if (fn_get_hcl_stream_ && fn_stream_wait_event_ && fn_event_record_ && world_size_ > 1) {
        hcl_stream_ = fn_get_hcl_stream_(stream_.handle());
        if (hcl_stream_ != nullptr) {
            // Sanity-probe eventRecord once (must return an 8-aligned SM3 LongSO index in quarter 0).
            const HclSyncInfo probe = fn_event_record_(nullptr, hcl_stream_, false, 0, 0);
            if ((probe.long_so_index % 8) == 0 && probe.long_so_index >= 1408 && probe.long_so_index < 2048) {
                hw_chain_supported_ = true;
            } else if (rank_ == 0) {
                std::fprintf(stderr,
                             "[g2m] warning: unexpected HCL probe long_so_index=%llu target=%llu; Tier-2 disabled\n",
                             (unsigned long long)probe.long_so_index, (unsigned long long)probe.target_value);
            }
        }
    }

    if (tier_ == 2 && !hw_chain_supported_ && world_size_ > 1) {
        if (rank_ == 0) {
            std::fprintf(stderr, "[g2m] warning: Tier-2 HCL LongSO hook unavailable, falling back to Tier-1\n");
        }
        tier_ = 1;
    }
}

EpCommunicator::~EpCommunicator() {
    if (comm_) {
        (void)synStreamSynchronize(stream_.handle());
        (void)hcclCommFinalize(comm_);
        (void)hcclCommDestroy(comm_);
        comm_ = nullptr;
    }
}

void EpCommunicator::all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const {
    if (world_size_ <= 1) return;
    hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             send_count, dtype, comm_, stream_.handle()),
               "hcclAllGather");
}

void EpCommunicator::reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                    hcclDataType_t dtype, hcclRedOp_t op) const {
    if (world_size_ <= 1) return;
    hccl_check(hcclReduceScatter(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 recv_count, dtype, op, comm_, stream_.handle()),
               "hcclReduceScatter");
}

void EpCommunicator::broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count,
                               hcclDataType_t dtype, int root) const {
    if (world_size_ <= 1) return;
    hccl_check(hcclBroadcast(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             count, dtype, root, comm_, stream_.handle()),
               "hcclBroadcast");
}

void EpCommunicator::reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                            hcclDataType_t dtype, int root, hcclRedOp_t op) const {
    if (world_size_ <= 1) return;
    hccl_check(hcclReduce(reinterpret_cast<const void*>(send_addr),
                          reinterpret_cast<void*>(recv_addr),
                          count, dtype, op, root, comm_, stream_.handle()),
               "hcclReduce");
}

void EpCommunicator::all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                hcclDataType_t dtype, hcclRedOp_t op) const {
    if (world_size_ <= 1) return;
    hccl_check(hcclAllReduce(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             count, dtype, op, comm_, stream_.handle()),
               "hcclAllReduce");
}

void EpCommunicator::send_recv_batch(const std::vector<P2pOp>& ops) const {
    if (world_size_ <= 1 || ops.empty()) return;
    hccl_check(hcclGroupStart(), "hcclGroupStart");
    for (const auto& op : ops) {
        if (op.bytes == 0) continue;
        if ((op.bytes & 1u) != 0) throw std::invalid_argument("EpCommunicator::send_recv_batch: odd byte count");
        const size_t cnt = op.bytes / 2u;
        if (op.is_send) {
            hccl_check(hcclSend(reinterpret_cast<const void*>(op.addr), cnt, hcclBfloat16,
                                op.peer, comm_, stream_.handle()),
                       "hcclSend");
        } else {
            hccl_check(hcclRecv(reinterpret_cast<void*>(op.addr), cnt, hcclBfloat16,
                                op.peer, comm_, stream_.handle()),
                       "hcclRecv");
        }
    }
    hccl_check(hcclGroupEnd(), "hcclGroupEnd");
    stream_.synchronize();
}

void EpCommunicator::wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
    if (!hw_chain_supported_) throw std::logic_error("EpCommunicator::wait_long_so: Tier-2 not available");
    HclSyncInfo info{};
    info.long_so_index = sm3_long_so_idx;
    info.target_value = target_value;
    info.cp_handle = nullptr;
    fn_stream_wait_event_(nullptr, hcl_stream_, info);
}

HclSyncInfo EpCommunicator::record_long_so() const {
    if (!hw_chain_supported_) throw std::logic_error("EpCommunicator::record_long_so: Tier-2 not available");
    return fn_event_record_(nullptr, hcl_stream_, false, 0, 0);
}

void EpCommunicator::synchronize() const {
    stream_.synchronize();
}

}  // namespace g2m
