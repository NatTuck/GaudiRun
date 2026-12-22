// SPDX-License-Identifier: Apache-2.0
// L0 pure-CPU unit tests & optional 4-card silicon validation/benchmark for
// G2M-V2 Wave V2.5 native bare-metal Gaudi2 RDMA communication backend.
//
// Default mode (no --silicon): zero Synapse/HPU init, pure host checks.
// Silicon mode (--silicon --modules 0,1,2,3 [--bench-vs-hcl]): strictly limited
// to dev cards {0,1,2,3}; refuses any module ID outside {0,1,2,3}.

#include "g2m/direct_mme.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"
#include "../src/comm/comm_protocol.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace g2m;
namespace cd = g2m::comm_detail;

namespace {

int g_checks = 0;

void check_true(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[test_native_comm] FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class Fn>
void check_throws(Fn&& fn, const char* what) {
    ++g_checks;
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::fprintf(stderr, "[test_native_comm] FAIL: expected exception for %s\n", what);
    std::exit(1);
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>(u >> 16);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<int> parse_modules_csv(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

int run_l0_cpu_tests() {
    // 1. SOB pool budget invariants
    check_true(cd::kNumSyncSlots == 8u, "kNumSyncSlots == 8");
    check_true(cd::kSobsPerSlot == 3u, "kSobsPerSlot == 3");
    check_true(cd::kExtraD2dSobs == 1u, "kExtraD2dSobs == 1");
    check_true(cd::kSobsPerComm == 25u, "kSobsPerComm == 25");
    check_true(cd::kMaxCommsPerDevice * cd::kSobsPerComm == 200u, "8*25 == 200");
    check_true(cd::kMaxCommsPerDevice * cd::kSobsPerComm <= cd::kMaxNetworkGpSobPool,
               "SOB pool budget <= 256");

    // 2. validate_allowed_card_mask
    check_throws([]() { cd::validate_allowed_card_mask(0u, false); }, "mask=0 rejected");
    check_throws([]() { cd::validate_allowed_card_mask(0x100u, true); }, "mask=0x100 rejected");
    check_throws([]() { cd::validate_allowed_card_mask(0x10u, false); }, "mask=0x10 rejected without opt-in");
    check_throws([]() { cd::validate_allowed_card_mask(0xF0u, false); }, "mask=0xF0 rejected without opt-in");
    check_throws([]() { cd::validate_allowed_card_mask(0xFFu, false); }, "mask=0xFF rejected without opt-in");
    cd::validate_allowed_card_mask(0x0Fu, false);
    cd::validate_allowed_card_mask(0x01u, false);
    cd::validate_allowed_card_mask(0x03u, false);
    cd::validate_allowed_card_mask(0xFFu, true);
    ++g_checks;

    // 3. validate_comm_topology_mask
    const uint32_t dev4[4] = {0u, 1u, 2u, 3u};
    cd::validate_comm_topology_mask(0u, dev4, 4u, 0x0Fu, false);
    cd::validate_comm_topology_mask(3u, dev4, 4u, 0x0Fu, false);
    ++g_checks;
    for (uint32_t bad_mod = 4u; bad_mod < 8u; ++bad_mod) {
        const uint32_t bad_peer[4] = {0u, 1u, 2u, bad_mod};
        check_throws([&]() { cd::validate_comm_topology_mask(0u, bad_peer, 4u, 0x0Fu, false); },
                     "peer module in 4..7 rejected under 0x0F");
        check_throws([&]() { cd::validate_comm_topology_mask(bad_mod, dev4, 4u, 0x0Fu, false); },
                     "local module in 4..7 rejected under 0x0F");
    }
    const uint32_t dup[4] = {0u, 1u, 1u, 2u};
    check_throws([&]() { cd::validate_comm_topology_mask(0u, dup, 4u, 0x0Fu, false); },
                 "duplicate module IDs rejected");
    const uint32_t oob[2] = {0u, 8u};
    check_throws([&]() { cd::validate_comm_topology_mask(0u, oob, 2u, 0xFFu, true); },
                 "module ID >= 8 rejected");
    check_throws([&]() { cd::validate_comm_topology_mask(0u, dev4, 1u, 0x0Fu, false); },
                 "world_size < 2 rejected");
    check_throws([&]() { cd::validate_comm_topology_mask(0u, dev4, 9u, 0xFFu, true); },
                 "world_size > 8 rejected");
    check_throws([&]() { cd::validate_comm_topology_mask(0u, nullptr, 4u, 0x0Fu, false); },
                 "null module array rejected");

    // 4. validate_hls2_port_allowed: for every m in [0..3], exactly 9 ports reach [0..3],
    //    all 12 ports reaching [4..7] and 3 external ports {8,22,23} MUST throw!
    for (uint32_t m = 0u; m < 4u; ++m) {
        int allowed_cnt = 0;
        int blocked_cnt = 0;
        for (uint32_t p = 0u; p < 24u; ++p) {
            const int peer = cd::kHls2Peer[m][p];
            if (peer >= 0 && peer < 4) {
                cd::validate_hls2_port_allowed(m, p, 0x0Fu);
                ++allowed_cnt;
                ++g_checks;
            } else {
                check_throws([&]() { cd::validate_hls2_port_allowed(m, p, 0x0Fu); },
                             "HLS2 port outside dev mask {0..3} rejected");
                ++blocked_cnt;
            }
        }
        check_true(allowed_cnt == 9, "each dev card has exactly 9 ports wired to dev peers");
        check_true(blocked_cnt == 15, "each dev card blocks 12 prod-peer + 3 scaleout ports");
    }
    check_throws([]() { cd::validate_hls2_port_allowed(8u, 0u, 0xFFu); }, "oob local_mod rejected");
    check_throws([]() { cd::validate_hls2_port_allowed(0u, 24u, 0xFFu); }, "oob hw_port rejected");

    // 5. find_hls2_scaleup_links symmetry for all 6 pairs in {0,1,2,3}
    for (uint32_t a = 0u; a < 4u; ++a) {
        for (uint32_t b = a + 1u; b < 4u; ++b) {
            uint32_t la[3]{}, pa[3]{}, lb[3]{}, pb[3]{};
            const int na = cd::find_hls2_scaleup_links(a, b, la, pa);
            const int nb = cd::find_hls2_scaleup_links(b, a, lb, pb);
            check_true(na == 3 && nb == 3, "3 direct HLS2 links per dev pair");
            for (int k = 0; k < 3; ++k) {
                check_true(la[k] == pb[k] && pa[k] == lb[k], "HLS2 link pairing symmetry");
                check_true(cd::kHls2Peer[a][la[k]] == int(b), "HLS2 peer table a->b");
                check_true(cd::kHls2Peer[b][lb[k]] == int(a), "HLS2 peer table b->a");
                check_true(cd::kHls2DestPort[a][la[k]] == int(pa[k]), "HLS2 dest port a->b");
                for (int j = k + 1; j < 3; ++j) {
                    check_true(la[k] != la[j], "3 distinct local ports");
                }
            }
        }
    }

    // 6. build_hw_to_ib_port_map(0x3FFEFFULL): 21 active dense ports, {8,22,23} -> 0
    uint32_t hw2ib[24]{};
    const uint32_t n_ib = cd::build_hw_to_ib_port_map(0x3FFEFFULL, hw2ib);
    check_true(n_ib == 21u, "21 active IB ports for 0x3FFEFF");
    check_true(hw2ib[8] == 0u && hw2ib[22] == 0u && hw2ib[23] == 0u, "scale-out ports map to 0");
    check_true(hw2ib[0] == 1u && hw2ib[7] == 8u && hw2ib[9] == 9u && hw2ib[21] == 21u,
               "dense HW->IB port numbering");

    // 7. WQE encoders, doorbell LBU, striping, split_chunks_bf16, WQE budget, RegisteredBufferTable
    const uint64_t db0 = cd::nic_db_lbu(0u, 1u, 0x10u);
    check_true(db0 == cd::kNic0Umr0DbBase + 0x10u, "nic_db_lbu port 0 uf 1");
    const uint64_t db13 = cd::nic_db_lbu(13u, 1u, 0x20u);
    check_true(db13 == cd::kNic0Umr0DbBase + 6ull * 0x80000ull + 0x20000ull + 0x20u,
               "nic_db_lbu port 13 uf 1");
    const auto sq = cd::encode_sq_wqe_sob(5u, 0x1000ull, 0x2000ull, 4096u,
                                          0x300000ull, cd::encode_sob_add(1, false), cd::kRedBf16Add);
    check_true((sq.data[0] & 0xFFu) == cd::kWqeOpcodeLinear, "SQ opcode linear");
    check_true(((sq.data[0] >> 8) & 0xFFu) == 5u, "SQ wqe idx");
    check_true(((sq.data[0] >> 16) & 0x1FFFu) == cd::kRedBf16Add, "SQ BF16 add reduction cfg");
    check_true(((sq.data[0] >> 31) & 1u) == 1u, "SQ ackreq=1");
    check_true((sq.data[0] >> 32) == 4096ull, "SQ bytes");
    check_true(sq.data[1] == 0x1000ull && sq.data[2] == 0x2000ull, "SQ lva/rva");
    check_true((sq.data[3] >> 62) == cd::kWqeCompSob, "SQ completion type SOB");

    const auto rqn = cd::encode_rq_wqe_noop(3u, 64u);
    check_true((rqn.data[0] & 0xFFu) == cd::kWqeOpcodeLinear && rqn.data[1] == 64ull, "RQ noop");
    const auto rql = cd::encode_rq_wqe_local_sob(7u, 1024u, 0x123456ull);
    check_true((rql.data[0] >> 62) == cd::kWqeCompSob && ((rql.data[0] >> 31) & 1u) == 1u,
               "RQ local SOB completion");

    size_t off[3]{}, len[3]{};
    check_true(cd::stripe_bytes(2048u, 3, off, len) == 1 && len[0] == 2048u, "stripe 2K uses 1 link");
    check_true(cd::stripe_bytes(6144u, 3, off, len) == 1 && len[0] == 6144u, "stripe 6K uses 1 link");
    check_true(cd::stripe_bytes(32768u, 3, off, len) == 1 && len[0] == 32768u, "stripe 32K uses 1 link");
    check_true(cd::stripe_bytes(65536u, 3, off, len) == 3 &&
                   off[0] == 0u && len[0] + len[1] + len[2] == 65536u &&
                   (len[0] % 128u) == 0u && (len[1] % 128u) == 0u,
               "stripe 64K uses 3 128B-aligned links");
    check_true(cd::count_striped_wqes(16u * 1024u * 1024u, 3) >= 9u, "count_striped_wqes 16MiB");

    size_t coff[8]{}, clen[8]{};
    cd::split_chunks_bf16(3072u, 4u, coff, clen);
    check_true(coff[0] == 0u && clen[0] + clen[1] + clen[2] + clen[3] == 6144u,
               "split_chunks_bf16 3072x4");
    check_throws([]() {
        size_t o[8]{}, l[8]{};
        cd::split_chunks_bf16(2u, 4u, o, l);
    }, "split_chunks_bf16 count < world_size rejected");

    const size_t chunks4[8] = {1048576u, 1048576u, 1048576u, 1048576u, 0, 0, 0, 0};
    const int nlinks4[8] = {3, 3, 3, 3, 0, 0, 0, 0};
    const uint32_t wq4[8] = {2048u, 2048u, 2048u, 2048u, 0, 0, 0, 0};
    cd::validate_static_collective_wqe_budget("test_ar", true, 0u, 4u, chunks4, nlinks4, wq4);
    cd::validate_static_broadcast_wqe_budget(0u, 4u, 0u, 16u * 1024u * 1024u, nlinks4, wq4);
    ++g_checks;

    cd::RegisteredBufferTable rtab;
    rtab.register_entry(0x100000ull, 65536u, {0x100000ull, 0x200000ull, 0x300000ull, 0x400000ull});
    uint64_t pvas[8]{};
    check_true(rtab.try_resolve_all_peer_vas(0x101000ull, 4096u, 4u, pvas) ==
                   cd::RegisteredBufferTable::LookupStatus::Hit &&
                   pvas[2] == 0x301000ull,
               "RegisteredBufferTable sub-slice hit");
    check_true(rtab.try_resolve_all_peer_vas(0x10F000ull, 8192u, 4u, pvas) ==
                   cd::RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow,
               "RegisteredBufferTable overflow detected");
    rtab.unregister_entry(0x100000ull);
    check_true(!rtab.is_registered(0x100000ull, 65536u), "RegisteredBufferTable unregister");

    check_true(cd::peer_slot_for(2u, 0u) == 0u && cd::peer_slot_for(2u, 1u) == 1u &&
                   cd::peer_slot_for(2u, 3u) == 2u,
               "peer_slot_for mapping");
    uint32_t fd0 = 0, fr0 = 0, fp1 = 0, fp2 = 0;
    uint32_t fd7 = 0, fr7 = 0, fp17 = 0, fp27 = 0;
    cd::comm_fence_ids(0u, fd0, fr0, fp1, fp2);
    cd::comm_fence_ids(7u, fd7, fr7, fp17, fp27);
    check_true(fd0 == 64u && fp2 == 67u && fd7 == 120u && fp27 == 123u, "disjoint comm fence IDs");

    // 8. SM register encoders
    check_true(cd::to_lbu_addr(cd::kDcoreSmBases[3] + 1920ull * 4ull) == 0xFC701E00u, "to_lbu_addr SM3");
    check_true(cd::kSw67146WaSob == 8184u, "kSw67146WaSob == 8184");
    check_true(cd::encode_sob_set(0u, true) == (1u << 24), "encode_sob_set long 0");
    check_true(cd::encode_sob_add(1, false) == 0x80000001u, "encode_sob_add +1");
    check_true(cd::encode_sob_add(1, true) == 0x81000001u, "encode_sob_add long +1");
    check_true(cd::encode_sob_add(-3, false) == (0x80000000u | 0xFFFDu), "encode_sob_add -3");
    check_true((cd::encode_mon_config(1920u, 1u, true) & 1u) == 1u, "encode_mon_config long bit");
    check_true((cd::encode_mon_arm_ge(8u, 5u) >> 17) == 5u, "encode_mon_arm_ge target");
    check_true(cd::encode_mon_arm_long_hi(0x123u) == (0x123u << 17), "encode_mon_arm_long_hi");
    check_true(cd::encode_fence_update_payload(64u) == (64u << 2), "encode_fence_update_payload");
    check_true(cd::encode_fence_wait_cmd(64u, 1u) == ((64u << 5) | (1u << 12)), "encode_fence_wait_cmd");

    std::printf("[test_native_comm] L0 PASS (%d checks)\n", g_checks);
    return 0;
}

double median_us(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

struct BenchSample {
    size_t bytes = 0;
    double ag_us = 0.0;
    double ar_us = 0.0;
};

constexpr size_t kBenchMaxBytes = 16u * 1024u * 1024u;
constexpr size_t kBenchSizes[] = {2048u, 6144u, 16384u, 65536u, 1048576u, kBenchMaxBytes};
constexpr size_t kNumBenchSizes = sizeof(kBenchSizes) / sizeof(kBenchSizes[0]);

void write_all_fd(int fd, const void* buf, size_t n) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, p + off, n - off);
        if (w <= 0) throw std::runtime_error("pipe write failed");
        off += static_cast<size_t>(w);
    }
}

bool read_all_fd(int fd, void* buf, size_t n) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < n) {
        const ssize_t r = ::read(fd, p + off, n - off);
        if (r <= 0) return false;
        off += static_cast<size_t>(r);
    }
    return true;
}

int run_silicon_worker(int rank, int world_size, int module_id, const std::string& shm_name,
                       bool bench_vs_hcl, int result_pipe_fd) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
        if (module_id < 0 || module_id > 3) {
            throw std::invalid_argument("REFUSED: silicon test restricted to modules {0,1,2,3}");
        }
        DirectRuntime::ensure_scal_config();
        Device dev(module_id, /*init_hccl=*/false);
        Stream st(dev);
        run_direct_anchor(dev, st);
        DirectRuntime rt(dev);

        // Negative runtime mask check before opening any IB device
        if (rank == 0) {
            CommOptions bad_opts{};
            bad_opts.backend = CommBackendKind::Native;
            bad_opts.allowed_card_mask = 0xFFu;
            bad_opts.allow_all_modules = false;
            bool threw = false;
            try {
                EpCommunicator bad(dev, coord, rank, world_size, 2, -1, bad_opts);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) throw std::runtime_error("runtime allowed_card_mask=0xFF did not throw!");
            std::printf("[test_native_comm] runtime mask negative check PASS\n");
        }
        coord.barrier();

        CommOptions nat_opts{};
        nat_opts.backend = CommBackendKind::Native;
        nat_opts.allowed_card_mask = 0x0Fu;
        nat_opts.allow_all_modules = false;
        EpCommunicator nat(dev, coord, rank, world_size, /*requested_tier=*/2, -1, nat_opts);

        constexpr size_t kMaxBytes = kBenchMaxBytes;
        constexpr size_t kSizes[] = {2048u, 6144u, 16384u, 65536u, 1048576u, kMaxBytes};

        DeviceBuffer d_send(dev, kMaxBytes * size_t(world_size));
        DeviceBuffer d_recv(dev, kMaxBytes * size_t(world_size));
        HostBuffer h_send(dev, kMaxBytes * size_t(world_size));
        HostBuffer h_recv(dev, kMaxBytes * size_t(world_size));
        nat.register_buffer(d_send.address(), d_send.size());
        nat.register_buffer(d_recv.address(), d_recv.size());

        auto upload_bf16 = [&](size_t elems, float scale, float base) {
            auto* p = h_send.as<uint16_t>();
            for (size_t i = 0; i < elems; ++i) {
                const float v = base + scale * float((rank + 1) + int(i % 13));
                p[i] = f32_to_bf16_rne(v);
            }
            st.upload(h_send, 0, d_send, 0, elems * 2u);
            st.synchronize();
        };

        for (size_t sz : kSizes) {
            const size_t n_bf16 = sz / 2u;
            const size_t n_f32 = sz / 4u;

            // AllGather (out-of-place BF16)
            upload_bf16(n_bf16, 0.25f, 1.0f);
            st.zero(d_recv, 0, sz * size_t(world_size));
            st.synchronize();
            coord.barrier();
            nat.all_gather(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16);
            nat.synchronize();
            st.download(d_recv, 0, h_recv, 0, sz * size_t(world_size));
            st.synchronize();
            const auto* rp = h_recv.as<uint16_t>();
            for (int r = 0; r < world_size; ++r) {
                for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                    const uint16_t exp = f32_to_bf16_rne(1.0f + 0.25f * float((r + 1) + int(i % 13)));
                    if (rp[size_t(r) * n_bf16 + i] != exp) {
                        throw std::runtime_error("all_gather BF16 OOP mismatch sz=" + std::to_string(sz));
                    }
                }
            }

            // AllGather (in-place FP32)
            auto* sp32 = h_send.as<float>();
            for (size_t i = 0; i < n_f32; ++i) sp32[i] = float(rank * 100) + float(i % 97);
            st.upload(h_send, 0, d_recv, uint64_t(rank) * sz, sz);
            st.synchronize();
            coord.barrier();
            nat.all_gather(d_recv.address() + uint64_t(rank) * sz, d_recv.address(), n_f32, hcclFloat32);
            nat.synchronize();
            st.download(d_recv, 0, h_recv, 0, sz * size_t(world_size));
            st.synchronize();
            const auto* rp32 = h_recv.as<float>();
            for (int r = 0; r < world_size; ++r) {
                for (size_t i = 0; i < std::min<size_t>(n_f32, 256u); ++i) {
                    const float exp = float(r * 100) + float(i % 97);
                    if (rp32[size_t(r) * n_f32 + i] != exp) {
                        throw std::runtime_error("all_gather FP32 IP mismatch sz=" + std::to_string(sz));
                    }
                }
            }

            // AllReduce 2-phase (BF16)
            upload_bf16(n_bf16, 0.125f, 0.5f);
            st.zero(d_recv, 0, sz);
            st.synchronize();
            coord.barrier();
            nat.all_reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
            nat.synchronize();
            st.download(d_recv, 0, h_recv, 0, sz);
            st.synchronize();
            for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                float ref = 0.0f;
                for (int r = 0; r < world_size; ++r) {
                    ref += bf16_to_f32(f32_to_bf16_rne(0.5f + 0.125f * float((r + 1) + int(i % 13))));
                }
                const float got = bf16_to_f32(rp[i]);
                if (std::fabs(got - ref) > 0.25f) {
                    throw std::runtime_error("all_reduce BF16 mismatch sz=" + std::to_string(sz));
                }
            }

            // 1-RTT Direct-Inbox AllReduce (<= 64 KiB): check 0-bit diff across all 4 ranks!
            if (sz <= 65536u) {
                upload_bf16(n_bf16, 0.0625f, 0.25f);
                st.zero(d_recv, 0, sz);
                st.synchronize();
                coord.barrier();
                const bool used_inbox = nat.try_all_reduce_inbox_bf16(
                    rt, d_send.address(), d_recv.address(), n_bf16, 0ull);
                if (!used_inbox) throw std::runtime_error("try_all_reduce_inbox_bf16 returned false for sz<=64K");
                st.download(d_recv, 0, h_recv, 0, sz);
                st.synchronize();
                uint64_t hash = 14695981039346656037ull;
                for (size_t i = 0; i < n_bf16; ++i) {
                    hash ^= rp[i];
                    hash *= 1099511628211ull;
                }
                coord.board().rank_checksums[rank] = hash;
                coord.barrier();
                if (rank == 0) {
                    for (int r = 1; r < world_size; ++r) {
                        if (coord.board().rank_checksums[r] != coord.board().rank_checksums[0]) {
                            throw std::runtime_error("1-RTT Direct-Inbox non-0-bit diff across ranks sz=" +
                                                     std::to_string(sz));
                        }
                    }
                }
                // Check numerical accuracy vs FP32 reference
                for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                    float ref = 0.0f;
                    for (int r = 0; r < world_size; ++r) {
                        ref += bf16_to_f32(f32_to_bf16_rne(0.25f + 0.0625f * float((r + 1) + int(i % 13))));
                    }
                    if (rp[i] != f32_to_bf16_rne(ref)) {
                        throw std::runtime_error("1-RTT Direct-Inbox bit mismatch vs FP32 ref sz=" +
                                                 std::to_string(sz));
                    }
                }
            }

            // Broadcast (BF16 root=0)
            if (rank == 0) upload_bf16(n_bf16, 0.5f, 2.0f);
            st.zero(d_recv, 0, sz);
            st.synchronize();
            coord.barrier();
            nat.broadcast(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, 0);
            nat.synchronize();
            st.download(d_recv, 0, h_recv, 0, sz);
            st.synchronize();
            for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                const uint16_t exp = f32_to_bf16_rne(2.0f + 0.5f * float(1 + int(i % 13)));
                if (rp[i] != exp) throw std::runtime_error("broadcast BF16 mismatch sz=" + std::to_string(sz));
            }

            // Reduce (BF16 root=0)
            upload_bf16(n_bf16, 0.125f, 1.0f);
            st.zero(d_recv, 0, sz);
            st.synchronize();
            coord.barrier();
            nat.reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, 0, hcclSum);
            nat.synchronize();
            if (rank == 0) {
                st.download(d_recv, 0, h_recv, 0, sz);
                st.synchronize();
                for (size_t i = 0; i < std::min<size_t>(n_bf16, 512u); ++i) {
                    float ref = 0.0f;
                    for (int r = 0; r < world_size; ++r) {
                        ref += bf16_to_f32(f32_to_bf16_rne(1.0f + 0.125f * float((r + 1) + int(i % 13))));
                    }
                    if (std::fabs(bf16_to_f32(rp[i]) - ref) > 0.25f) {
                        throw std::runtime_error("reduce BF16 mismatch sz=" + std::to_string(sz));
                    }
                }
            }

            // ReduceScatter (out-of-place BF16, recv chunk = sz / world_size)
            const size_t rs_chunk_el = n_bf16 / size_t(world_size);
            if (rs_chunk_el >= 64u) {
                upload_bf16(rs_chunk_el * size_t(world_size), 0.125f, 0.5f);
                st.zero(d_recv, 0, rs_chunk_el * 2u);
                st.synchronize();
                coord.barrier();
                nat.reduce_scatter(d_send.address(), d_recv.address(), rs_chunk_el, hcclBfloat16, hcclSum);
                nat.synchronize();
                st.download(d_recv, 0, h_recv, 0, rs_chunk_el * 2u);
                st.synchronize();
                for (size_t i = 0; i < std::min<size_t>(rs_chunk_el, 256u); ++i) {
                    const size_t src_i = size_t(rank) * rs_chunk_el + i;
                    float ref = 0.0f;
                    for (int r = 0; r < world_size; ++r) {
                        ref += bf16_to_f32(f32_to_bf16_rne(0.5f + 0.125f * float((r + 1) + int(src_i % 13))));
                    }
                    if (std::fabs(bf16_to_f32(rp[i]) - ref) > 0.25f) {
                        throw std::runtime_error("reduce_scatter BF16 mismatch sz=" + std::to_string(sz));
                    }
                }
            }
        }

        // Ring P2P send_recv_batch
        {
            const int next = (rank + 1) % world_size;
            const int prev = (rank + world_size - 1) % world_size;
            const size_t p2p_bytes = 65536u;
            upload_bf16(p2p_bytes / 2u, 0.5f, 3.0f);
            st.zero(d_recv, 0, p2p_bytes);
            st.synchronize();
            coord.barrier();
            nat.send_recv_batch({
                {true, next, d_send.address(), p2p_bytes},
                {false, prev, d_recv.address(), p2p_bytes},
            });
            st.download(d_recv, 0, h_recv, 0, p2p_bytes);
            st.synchronize();
            const auto* rp = h_recv.as<uint16_t>();
            for (size_t i = 0; i < 512u; ++i) {
                const uint16_t exp = f32_to_bf16_rne(3.0f + 0.5f * float((prev + 1) + int(i % 13)));
                if (rp[i] != exp) throw std::runtime_error("send_recv_batch ring P2P mismatch");
            }
        }

        // Asymmetric P2P send_recv_batch (tests tx_wqes != rx_wqes direction accounting)
        if (world_size >= 4) {
            constexpr size_t kB01 = 32768u;
            constexpr size_t kB02 = 16384u;
            constexpr size_t kB30 = 65536u;
            upload_bf16(kB30 / 2u, 0.25f, 5.0f);
            st.zero(d_recv, 0, kB30 * 2u);
            st.synchronize();
            coord.barrier();
            std::vector<CommBackend::P2pOp> ops;
            if (rank == 0) {
                ops.push_back({true, 1, d_send.address(), kB01});
                ops.push_back({true, 2, d_send.address() + kB01, kB02});
                ops.push_back({false, 3, d_recv.address(), kB30});
            } else if (rank == 1) {
                ops.push_back({false, 0, d_recv.address(), kB01});
            } else if (rank == 2) {
                ops.push_back({false, 0, d_recv.address(), kB02});
            } else if (rank == 3) {
                ops.push_back({true, 0, d_send.address(), kB30});
            }
            nat.send_recv_batch(ops);
            if (rank == 0) {
                st.download(d_recv, 0, h_recv, 0, kB30);
                st.synchronize();
                const auto* rp = h_recv.as<uint16_t>();
                for (size_t i = 0; i < 512u; ++i) {
                    const uint16_t exp = f32_to_bf16_rne(5.0f + 0.25f * float((3 + 1) + int(i % 13)));
                    if (rp[i] != exp) throw std::runtime_error("asymmetric P2P rank0 recv mismatch");
                }
            } else if (rank == 1) {
                st.download(d_recv, 0, h_recv, 0, kB01);
                st.synchronize();
                const auto* rp = h_recv.as<uint16_t>();
                for (size_t i = 0; i < 512u; ++i) {
                    const uint16_t exp = f32_to_bf16_rne(5.0f + 0.25f * float((0 + 1) + int(i % 13)));
                    if (rp[i] != exp) throw std::runtime_error("asymmetric P2P rank1 recv mismatch");
                }
            } else if (rank == 2) {
                st.download(d_recv, 0, h_recv, 0, kB02);
                st.synchronize();
                const auto* rp = h_recv.as<uint16_t>();
                for (size_t i = 0; i < 512u; ++i) {
                    const size_t src_i = (kB01 / 2u) + i;
                    const uint16_t exp = f32_to_bf16_rne(5.0f + 0.25f * float((0 + 1) + int(src_i % 13)));
                    if (rp[i] != exp) throw std::runtime_error("asymmetric P2P rank2 recv mismatch");
                }
            }
            coord.barrier();
        }

        // Tier-2 SM2 <-> SM3 hardware chaining test
        if (nat.hw_chain_supported() && rt.hcl_bridge_enabled()) {
            const uint64_t add_o = rt.load_tpc_elf(std::string(G2M_TPC_OBJ_DIR) + "/g2m_test_add_bf16_gaudi2.o");
            constexpr uint32_t kCols = 512u;
            DeviceBuffer d_tmp(dev, kCols * 2u);
            upload_bf16(kCols, 0.0f, float(rank + 1));
            DirectPlan p_pre(rt), p_post(rt);
            const uint32_t one = 0x3F800000u;  // +1.0f
            const std::array<DirectTpcTensor, 2> pre_t = {
                DirectTpcTensor{d_send.address(), DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
                DirectTpcTensor{d_tmp.address(),  DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
            };
            const std::array<DirectTpcTensor, 2> post_t = {
                DirectTpcTensor{d_recv.address(), DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
                DirectTpcTensor{d_tmp.address(),  DType::BF16, 2u, {kCols, 1u, 1u, 1u, 1u}},
            };
            const std::array<uint32_t, 1> srfs = {one};
            p_pre.add_tpc_grid(add_o, pre_t, srfs, {1u, 1u, 1u, 1u, 1u}, /*split_dim=*/1u, /*tpcs=*/1u);
            p_pre.prepare();
            p_post.add_tpc_grid(add_o, post_t, srfs, {1u, 1u, 1u, 1u, 1u}, /*split_dim=*/1u, /*tpcs=*/1u);
            p_post.prepare();

            st.zero(d_recv, 0, kCols * size_t(world_size) * 2u);
            st.synchronize();
            coord.barrier();
            const uint64_t sq = rt.submit_plan_signal_hcl(p_pre, false, false);
            nat.wait_long_so(rt.hcl_out_long_so(), sq);
            nat.all_gather(d_tmp.address(), d_recv.address(), kCols, hcclBfloat16);
            const HclSyncInfo ev = nat.record_long_so();
            rt.submit_plan_after_hcl(uint32_t(ev.long_so_index), ev.target_value, p_post, true, nullptr, false);
            rt.wait_host_credits(1);
            nat.synchronize();
            st.download(d_tmp, 0, h_recv, 0, kCols * 2u);
            st.synchronize();
            const auto* rp = h_recv.as<uint16_t>();
            const uint16_t exp = f32_to_bf16_rne(3.0f);  // rank 0: (1.0 + 1.0) + 1.0 = 3.0
            if (rp[0] != exp) throw std::runtime_error("Tier-2 SM2<->SM3 hardware chain mismatch");

            // 80-round ping-pong in-place Zero-RTR all_gather + Tier-2 SM3 LongSO stress test
            constexpr size_t kMaxAgBytes = 24576u;
            const size_t kAgSizes[2] = {6144u, 24576u};
            DeviceBuffer d_ag0(dev, kMaxAgBytes * size_t(world_size));
            DeviceBuffer d_ag1(dev, kMaxAgBytes * size_t(world_size));
            DeviceBuffer d_src(dev, kMaxAgBytes);
            DeviceBuffer d_post_out0(dev, kMaxAgBytes * size_t(world_size));
            DeviceBuffer d_post_out1(dev, kMaxAgBytes * size_t(world_size));
            nat.register_buffer(d_ag0.address(), d_ag0.size());
            nat.register_buffer(d_ag1.address(), d_ag1.size());

            for (size_t sz : kAgSizes) {
                const uint32_t elems = static_cast<uint32_t>(sz / 2u);
                auto* sp = h_send.as<uint16_t>();
                for (uint32_t i = 0u; i < elems; ++i) {
                    sp[i] = f32_to_bf16_rne(float(rank + 1) + 0.25f * float(i % 8u));
                }
                st.upload(h_send, 0, d_src, 0, sz);
                st.zero(d_ag0, 0, sz * size_t(world_size));
                st.zero(d_ag1, 0, sz * size_t(world_size));
                st.zero(d_post_out0, 0, sz * size_t(world_size));
                st.zero(d_post_out1, 0, sz * size_t(world_size));
                st.synchronize();

                DirectPlan p_pre0(rt), p_pre1(rt), p_post0(rt), p_post1(rt);
                const uint64_t ag_addrs[2] = {d_ag0.address(), d_ag1.address()};
                const uint64_t out_addrs[2] = {d_post_out0.address(), d_post_out1.address()};
                DirectPlan* pre_ps[2] = {&p_pre0, &p_pre1};
                DirectPlan* post_ps[2] = {&p_post0, &p_post1};
                for (int b = 0; b < 2; ++b) {
                    const std::array<DirectTpcTensor, 2> t_pre = {
                        DirectTpcTensor{d_src.address(), DType::BF16, 2u, {elems, 1u, 1u, 1u, 1u}},
                        DirectTpcTensor{ag_addrs[b] + uint64_t(rank) * sz, DType::BF16, 2u, {elems, 1u, 1u, 1u, 1u}},
                    };
                    const std::array<DirectTpcTensor, 2> t_post = {
                        DirectTpcTensor{ag_addrs[b], DType::BF16, 2u, {elems, uint32_t(world_size), 1u, 1u, 1u}},
                        DirectTpcTensor{out_addrs[b], DType::BF16, 2u, {elems, uint32_t(world_size), 1u, 1u, 1u}},
                    };
                    pre_ps[b]->add_tpc_grid(add_o, t_pre, srfs, {1u, 1u, 1u, 1u, 1u}, /*split_dim=*/1u, /*tpcs=*/1u);
                    pre_ps[b]->prepare();
                    post_ps[b]->add_tpc_grid(add_o, t_post, srfs, {1u, uint32_t(world_size), 1u, 1u, 1u},
                                             /*split_dim=*/1u, /*tpcs=*/uint32_t(world_size));
                    post_ps[b]->prepare();
                }

                coord.barrier();
                int inflight = 0;
                for (int r = 0; r < 80; ++r) {
                    const int b = r & 1;
                    const uint64_t sq_r = rt.submit_plan_signal_hcl(*pre_ps[b], false, false);
                    nat.wait_long_so(rt.hcl_out_long_so(), sq_r);
                    nat.all_gather(ag_addrs[b] + uint64_t(rank) * sz, ag_addrs[b], elems, hcclBfloat16);
                    const HclSyncInfo ev_r = nat.record_long_so();
                    const bool sig_host = ((r + 1) % 8 == 0) || (r == 79);
                    rt.submit_plan_after_hcl(uint32_t(ev_r.long_so_index), ev_r.target_value, *post_ps[b],
                                             sig_host, nullptr, false);
                    if (sig_host) {
                        ++inflight;
                        if (inflight >= 2) {
                            rt.wait_host_credits(1);
                            --inflight;
                        }
                    }
                }
                if (inflight > 0) rt.wait_host_credits(uint64_t(inflight));
                nat.synchronize();

                for (int b = 0; b < 2; ++b) {
                    const DeviceBuffer& ag_buf = (b == 0) ? d_ag0 : d_ag1;
                    st.download(ag_buf, 0, h_recv, 0, sz * size_t(world_size));
                    st.synchronize();
                    const auto* gp = h_recv.as<uint16_t>();
                    for (int src_r = 0; src_r < world_size; ++src_r) {
                        for (uint32_t i = 0u; i < elems; ++i) {
                            const uint16_t want = f32_to_bf16_rne(float(src_r + 2) + 0.25f * float(i % 8u));
                            if (gp[size_t(src_r) * elems + i] != want) {
                                throw std::runtime_error("ping-pong zero-RTR AG mismatch sz=" + std::to_string(sz) +
                                                         " buf=" + std::to_string(b) +
                                                         " src_rank=" + std::to_string(src_r));
                            }
                        }
                    }
                    const DeviceBuffer& out_buf = (b == 0) ? d_post_out0 : d_post_out1;
                    st.download(out_buf, 0, h_recv, 0, sz * size_t(world_size));
                    st.synchronize();
                    const auto* op = h_recv.as<uint16_t>();
                    for (int src_r = 0; src_r < world_size; ++src_r) {
                        for (uint32_t i = 0u; i < elems; ++i) {
                            const uint16_t want = f32_to_bf16_rne(float(src_r + 3) + 0.25f * float(i % 8u));
                            if (op[size_t(src_r) * elems + i] != want) {
                                throw std::runtime_error("ping-pong zero-RTR post-plan mismatch sz=" + std::to_string(sz) +
                                                         " buf=" + std::to_string(b) +
                                                         " src_rank=" + std::to_string(src_r));
                            }
                        }
                    }
                }
                coord.barrier();
            }
            nat.unregister_buffer(d_ag0.address());
            nat.unregister_buffer(d_ag1.address());
            if (rank == 0) {
                std::printf("[test_native_comm] ping-pong zero-RTR AG stress PASS (80 rounds x 6KiB & 24KiB)\n");
            }
        }

        if (rank == 0) std::printf("[test_native_comm] silicon correctness PASS (all 6 sizes + P2P + asymmetric P2P + Tier-2 chain)\n");

        if (bench_vs_hcl) {
            auto time_op = [&](auto&& fn, int iters) -> double {
                for (int w = 0; w < 5; ++w) fn();
                coord.barrier();
                std::vector<double> samples;
                samples.reserve(size_t(iters));
                for (int it = 0; it < iters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    fn();
                    const auto t1 = std::chrono::steady_clock::now();
                    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
                coord.board().rank_metrics[rank][0] = median_us(samples);
                coord.barrier();
                double mx = 0.0;
                for (int r = 0; r < world_size; ++r) mx = std::max(mx, coord.board().rank_metrics[r][0]);
                return mx;
            };
            BenchSample out[kNumBenchSizes]{};
            for (size_t si = 0; si < kNumBenchSizes; ++si) {
                const size_t sz = kSizes[si];
                const size_t n_bf16 = sz / 2u;
                const int iters = (sz <= 65536u) ? 40 : 15;
                const double nat_ag = time_op([&]() {
                    nat.all_gather(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16);
                    nat.synchronize();
                }, iters);
                const double nat_ar = time_op([&]() {
                    if (sz <= 65536u) {
                        nat.try_all_reduce_inbox_bf16(rt, d_send.address(), d_recv.address(), n_bf16, 0ull);
                    } else {
                        nat.all_reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                        nat.synchronize();
                    }
                }, iters);
                out[si] = BenchSample{sz, nat_ag, nat_ar};
            }
            if (rank == 0 && result_pipe_fd >= 0) {
                write_all_fd(result_pipe_fd, out, sizeof(out));
            }
        }

        nat.unregister_buffer(d_send.address());
        nat.unregister_buffer(d_recv.address());
        coord.barrier();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_native_comm][rank %d mod %d] FATAL: %s\n", rank, module_id, e.what());
        coord.signal_error();
        return 1;
    }
}

int run_hcl_bench_worker(int rank, int world_size, int module_id, const std::string& shm_name,
                         int result_pipe_fd) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
        if (module_id < 0 || module_id > 3) {
            throw std::invalid_argument("REFUSED: HCL bench restricted to modules {0,1,2,3}");
        }
        Device dev(module_id, /*init_hccl=*/true);
        Stream st(dev);
        CommOptions hcl_opts{};
        hcl_opts.backend = CommBackendKind::Hcl;
        EpCommunicator hcl(dev, coord, rank, world_size, 2, -1, hcl_opts);

        DeviceBuffer d_send(dev, kBenchMaxBytes * size_t(world_size));
        DeviceBuffer d_recv(dev, kBenchMaxBytes * size_t(world_size));
        st.zero(d_send, 0, d_send.size());
        st.zero(d_recv, 0, d_recv.size());
        st.synchronize();
        coord.barrier();

        // 1-shot canonical in-place hcclAllGather correctness check (6 KiB = 3072 BF16)
        {
            constexpr size_t kChkBytes = 6144u;
            constexpr size_t kChkElems = kChkBytes / 2u;
            HostBuffer h_chk(dev, kChkBytes * size_t(world_size));
            auto* sp = h_chk.as<uint16_t>();
            for (size_t i = 0; i < kChkElems; ++i) {
                sp[i] = f32_to_bf16_rne(float(rank + 1) + 0.25f * float(i % 8u));
            }
            st.zero(d_recv, 0, kChkBytes * size_t(world_size));
            st.upload(h_chk, 0, d_recv, uint64_t(rank) * kChkBytes, kChkBytes);
            st.synchronize();
            coord.barrier();
            hcl.all_gather(d_recv.address() + uint64_t(rank) * kChkBytes, d_recv.address(), kChkElems, hcclBfloat16);
            hcl.synchronize();
            st.download(d_recv, 0, h_chk, 0, kChkBytes * size_t(world_size));
            st.synchronize();
            const auto* rp = h_chk.as<uint16_t>();
            for (int src_r = 0; src_r < world_size; ++src_r) {
                for (size_t i = 0; i < kChkElems; ++i) {
                    const uint16_t want = f32_to_bf16_rne(float(src_r + 1) + 0.25f * float(i % 8u));
                    if (rp[size_t(src_r) * kChkElems + i] != want) {
                        throw std::runtime_error("HCL canonical in-place all_gather mismatch src_rank=" +
                                                 std::to_string(src_r));
                    }
                }
            }
            if (rank == 0) std::printf("[test_native_comm] HCL canonical in-place AG check PASS\n");
            coord.barrier();
        }

        auto time_op = [&](auto&& fn, int iters) -> double {
            for (int w = 0; w < 5; ++w) fn();
            coord.barrier();
            std::vector<double> samples;
            samples.reserve(size_t(iters));
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                const auto t1 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            coord.board().rank_metrics[rank][0] = median_us(samples);
            coord.barrier();
            double mx = 0.0;
            for (int r = 0; r < world_size; ++r) mx = std::max(mx, coord.board().rank_metrics[r][0]);
            return mx;
        };

        BenchSample out[kNumBenchSizes]{};
        for (size_t si = 0; si < kNumBenchSizes; ++si) {
            const size_t sz = kBenchSizes[si];
            const size_t n_bf16 = sz / 2u;
            const int iters = (sz <= 65536u) ? 40 : 15;
            const double hcl_ag = time_op([&]() {
                hcl.all_gather(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16);
                hcl.synchronize();
            }, iters);
            const double hcl_ar = time_op([&]() {
                hcl.all_reduce(d_send.address(), d_recv.address(), n_bf16, hcclBfloat16, hcclSum);
                hcl.synchronize();
            }, iters);
            out[si] = BenchSample{sz, hcl_ag, hcl_ar};
        }
        if (rank == 0 && result_pipe_fd >= 0) {
            write_all_fd(result_pipe_fd, out, sizeof(out));
        }
        coord.barrier();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[test_native_comm][hcl][rank %d mod %d] FATAL: %s\n", rank, module_id, e.what());
        coord.signal_error();
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool silicon = false;
    bool bench_vs_hcl = false;
    std::string modules_raw = "0,1,2,3";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--silicon") silicon = true;
        else if (a == "--bench-vs-hcl") bench_vs_hcl = true;
        else if (a == "--modules" && i + 1 < argc) modules_raw = argv[++i];
        else {
            std::fprintf(stderr, "Usage: %s [--silicon --modules 0,1,2,3 [--bench-vs-hcl]]\n", argv[0]);
            return 2;
        }
    }
    if (!silicon) return run_l0_cpu_tests();

    const std::vector<int> mods = parse_modules_csv(modules_raw);
    if (mods.size() < 2u || mods.size() > 8u) {
        std::fprintf(stderr, "[test_native_comm] REFUSED: --modules must list 2..8 modules\n");
        return 2;
    }
    for (int m : mods) {
        if (m < 0 || m > 3) {
            std::fprintf(stderr, "[test_native_comm] REFUSED: module %d outside allowed dev set {0,1,2,3}\n", m);
            return 2;
        }
    }
    const std::string pid_str = std::to_string(::getpid());
    const std::string nat_shm = "/g2m_native_comm_test_" + pid_str;
    int nat_pipe[2] = {-1, -1};
    if (bench_vs_hcl && ::pipe(nat_pipe) != 0) {
        std::fprintf(stderr, "[test_native_comm] failed to create native result pipe\n");
        return 1;
    }
    const int rc_nat = run_multi_rank(
        mods, nat_shm,
        [&](int rank, int world_size, int mod_id, const std::string& shm) {
            if (bench_vs_hcl) ::close(nat_pipe[0]);
            const int fd = (bench_vs_hcl && rank == 0) ? nat_pipe[1] : -1;
            const int r = run_silicon_worker(rank, world_size, mod_id, shm, bench_vs_hcl, fd);
            if (bench_vs_hcl) ::close(nat_pipe[1]);
            return r;
        });
    if (!bench_vs_hcl) return rc_nat;
    ::close(nat_pipe[1]);
    BenchSample nat_res[kNumBenchSizes]{};
    const bool nat_ok = (rc_nat == 0) && read_all_fd(nat_pipe[0], nat_res, sizeof(nat_res));
    ::close(nat_pipe[0]);
    if (!nat_ok) return rc_nat != 0 ? rc_nat : 1;

    // Pass 2: process-isolated HCL benchmark (never coexists in-process with GaudiRtCommBackend).
    const std::string hcl_shm = "/g2m_hcl_comm_bench_" + pid_str;
    int hcl_pipe[2] = {-1, -1};
    if (::pipe(hcl_pipe) != 0) {
        std::fprintf(stderr, "[test_native_comm] failed to create HCL result pipe\n");
        return 1;
    }
    const int rc_hcl = run_multi_rank(
        mods, hcl_shm,
        [&](int rank, int world_size, int mod_id, const std::string& shm) {
            ::close(hcl_pipe[0]);
            const int fd = (rank == 0) ? hcl_pipe[1] : -1;
            const int r = run_hcl_bench_worker(rank, world_size, mod_id, shm, fd);
            ::close(hcl_pipe[1]);
            return r;
        });
    ::close(hcl_pipe[1]);
    BenchSample hcl_res[kNumBenchSizes]{};
    const bool hcl_ok = (rc_hcl == 0) && read_all_fd(hcl_pipe[0], hcl_res, sizeof(hcl_res));
    ::close(hcl_pipe[0]);
    if (!hcl_ok) return rc_hcl != 0 ? rc_hcl : 1;

    const int world_size = static_cast<int>(mods.size());
    std::string json_rows;
    std::printf("\n| Size | Op | Native (us) | HCL (us) | Native BW (GB/s) | HCL BW (GB/s) |\n");
    std::printf("| :--- | :--- | ---: | ---: | ---: | ---: |\n");
    for (size_t si = 0; si < kNumBenchSizes; ++si) {
        const size_t sz = nat_res[si].bytes;
        const double nat_ag = nat_res[si].ag_us;
        const double hcl_ag = hcl_res[si].ag_us;
        const double nat_ar = nat_res[si].ar_us;
        const double hcl_ar = hcl_res[si].ar_us;
        const double bytes_ag = double(sz) * double(world_size - 1);
        const double bytes_ar = 2.0 * double(sz) * double(world_size - 1) / double(world_size);
        std::printf("| %zu | AG | %.1f | %.1f | %.2f | %.2f |\n",
                    sz, nat_ag, hcl_ag, bytes_ag / (nat_ag * 1e3), bytes_ag / (hcl_ag * 1e3));
        std::printf("| %zu | AR | %.1f | %.1f | %.2f | %.2f |\n",
                    sz, nat_ar, hcl_ar, bytes_ar / (nat_ar * 1e3), bytes_ar / (hcl_ar * 1e3));
        if (!json_rows.empty()) json_rows += ",";
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"bytes\":%zu,\"ag_native_us\":%.2f,\"ag_hcl_us\":%.2f,\"ar_native_us\":%.2f,\"ar_hcl_us\":%.2f}",
                      sz, nat_ag, hcl_ag, nat_ar, hcl_ar);
        json_rows += buf;
    }
    std::printf("COMM_BENCH_JSON=[%s]\n", json_rows.c_str());
    return 0;
}
