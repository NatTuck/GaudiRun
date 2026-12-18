#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace g2m {

struct SyncSigEvent {
    int sob_rel = -1;     // >= 0 private SOB, -1 host/chain completion SOB, -2 async gather SOB
    uint32_t credits = 0; // static credits emitted; may be 0 when is_dyn_mme
};

struct SyncStageDesc {
    uint32_t stage_idx = 0;
    bool is_mme = false;
    uint32_t engine_mask = 0; // MME: bitmask 1/2/3; TPC: active TPC count 1..24
    int wait_sob = -1;
    uint32_t wait_target = 0;
    bool is_dyn_wait = false;
    bool is_dyn_mme = false;
    uint32_t fence_id = 3;
    uint32_t mon_first = 0;
    int opt_id = -1;
    std::vector<SyncSigEvent> sigs;
};

struct SyncPoolLimits {
    uint32_t sob_off = 0;
    uint32_t sob_pool_cap = 254;      // 256 SM2 SOBs minus 2 reserved (gather + chain)
    uint32_t max_sob_per_plan = 254;  // 64 when lane > 0
    uint32_t mme_mon_begin = 0;
    uint32_t mme_mon_end = 112;
    uint32_t tpc_mon_begin = 112;
    uint32_t tpc_mon_end = 1413;      // 1424 SM2 monitors minus 11 reserved chain monitors
    uint32_t next_mme_mon = 0;
    uint32_t next_tpc_mon = 112;
    uint32_t max_sob_used = 0;
    uint32_t host_credits = 0;
    uint32_t dyn_host_credits = 0;
    uint64_t opt_mask = ~uint64_t(0);
};

struct SyncAuditReport {
    bool ok = true;
    uint32_t peak_sob_rel = 0;
    uint32_t mme_mons_used = 0;
    uint32_t tpc_mons_used = 0;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

// Pure read-only black-box auditor checking Gaudi2 SM2 SOB/Monitor bounds,
// producer/consumer barrier credit pairing, and same-fence credit-stealing races.
SyncAuditReport audit_sync_stages(std::span<const SyncStageDesc> stages, const SyncPoolLimits& limits);

} // namespace g2m
