// Phase 4A W2 KV-ABI v2 L0/L1 equivalence suites (backend-agnostic; header-only).
//
//   kv_abi_v2_legacy_parity   : slot_fold = 0 + idx_pt dims {1,1} on all 18 KV-ABI v2 kernels. A multi-slot legacy launch
//                               must equal (byte-exact) per-item single-slot launches, a fold-equivalent launch
//                               (slot_fold = K | 0 | 0) and -- when v1 golden ELFs are supplied -- the pre-KV-ABI-v2 kernels.
//   kv_abi_v2_fold_addressing : slot_fold != 0 (K in {1,2,3,6} x slot_base in {0,3,15} x t0 in {0,48,64}), the
//                               mme_attn_pack_kv_{f4,swa} W=64 / W=48 two-wave launches, compressor / comp_rollback with a
//                               fixed grid of 24 on 1 and 24 TPCs (B_act up to 64) and the C1 tree pattern.
//   kv_abi_v2_paged_idx       : the 5 idx_k kernels on shuffled 544 KiB page frames (strides[2] = 557056, sc at +524288),
//                               8191/8192-row boundary and -1 poisoned pages (fail-closed).
//
// Equivalence is proven kernel-vs-kernel on the SAME compiled ELF: a folded / multi-slot launch is decomposed into
// per-item single-slot legacy launches whose tensor bases are shifted with KSpec::va_offset -- exactly the v1 host
// "slot base address" idiom -- so every byte of every output region must match. Backends:
//   * tools/tpc_sim_check.cpp       : libtpcsim_shared.so (canary + OOB checked). libtpcsim 1.24.1 cannot execute the
//                                     FP8/MXFP4 convert ops (11 of the 18 kernels abort inside the simulator) nor
//                                     udiv_4step, so the sim backend runs the 7 sim-clean kernels and udiv-free v1 checks.
//   * tools/test_kv_abi_v2_device.cpp: real Gaudi2 (one module of g2m_4a, guard-band checked), all 18 kernels, v1 golden
//                                     ELFs on every legacy configuration.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g2m_kvsuite {

enum class KDt : uint8_t { F32, BF16, I32, U8 };

inline size_t kdt_bytes(KDt d) { return (d == KDt::U8) ? 1u : (d == KDt::BF16 ? 2u : 4u); }

struct KSpec {
    KDt dtype = KDt::BF16;
    uint32_t dims = 1;
    std::array<uint32_t, 5> sizes{1, 1, 1, 1, 1};
    std::array<uint32_t, 5> strides{0, 0, 0, 0, 0};  // elements; 0 = dense
    uint32_t padding = 0;
    uint64_t va_offset = 0;  // byte offset of the tensor base inside its region

    size_t elem_count() const {
        size_t mx = 1;
        uint32_t st = 1;
        for (uint32_t d = 0; d < 5; ++d) {
            const uint32_t cur = strides[d] ? strides[d] : st;
            if (sizes[d] > 0) mx = std::max(mx, size_t(cur) * size_t(sizes[d]));
            st = cur * std::max(1u, sizes[d]);
        }
        return mx;
    }
    size_t payload_bytes() const { return elem_count() * kdt_bytes(dtype); }
};

struct KRegion {
    size_t payload = 0;
    bool writable = true;
    std::vector<uint8_t> bytes;
    uint8_t* data() { return bytes.data(); }
    const uint8_t* data() const { return bytes.data(); }
    template <typename T> T* ptr() { return reinterpret_cast<T*>(bytes.data()); }
    template <typename T> const T* ptr() const { return reinterpret_cast<const T*>(bytes.data()); }
};

struct KImage {
    std::vector<KRegion> regions;
    int add_bytes(size_t bytes, bool writable, uint8_t fill = 0) {
        KRegion r;
        r.payload = std::max<size_t>(bytes, 64u);  // matches the simulator's minimum region payload
        r.writable = writable;
        r.bytes.assign(r.payload, fill);
        regions.push_back(std::move(r));
        return int(regions.size() - 1);
    }
    int add(const KSpec& sp, bool writable, uint8_t fill = 0) { return add_bytes(sp.payload_bytes(), writable, fill); }
};

using KBinds = std::vector<std::pair<int, KSpec>>;

struct KExec {
    virtual ~KExec() = default;
    virtual void launch(const std::string& dir, const std::string& kernel, const KBinds& binds,
                        const std::vector<uint32_t>& srfs, uint32_t grid, uint32_t tpcs) = 0;
    virtual void fetch(KImage& out) = 0;  // copy region payloads back (and verify guard bands)
};

struct KBackend {
    std::string dir;                   // KV-ABI v2 ELFs
    std::string v1_dir;                // optional v1 golden ELFs
    bool udiv_ok = false;              // backend executes udiv_4step correctly (real hardware)
    std::function<bool(const std::string&)> can_run = [](const std::string&) { return true; };
    uint64_t launches = 0;
    int v1_cmp = 0;
    int checks = 0;                    // byte-exact equivalence checks actually executed
    std::vector<std::string> skipped;  // kernels this backend cannot execute
    virtual ~KBackend() = default;
    virtual std::unique_ptr<KExec> open(const KImage& img) = 0;
};

// ------------------------------------------------------------------------------------------------
enum class KvRole : uint8_t { Shared, Slot, Tok, Grp, Pt };

struct KvArg {
    int region = -1;
    KSpec spec;
    KvRole role = KvRole::Shared;
    int dim = 0;
    uint32_t hilo_T = 0;  // Tok view of stacked hi/lo rows (t and hilo_T + t); single-token items only
};

struct KvItem {
    int t_begin = 0, t_count = 1;  // token-indexed views
    int g_begin = 0, g_count = 1;  // group (per-stream) indexed views
    int slot = 0;                  // physical slot for Slot views
};

inline uint64_t kv_stride_elems(const KSpec& sp, int dim) {
    uint64_t st = sp.strides[0] ? sp.strides[0] : 1u;
    for (int d = 1; d <= dim; ++d) st = sp.strides[size_t(d)] ? sp.strides[size_t(d)] : st * sp.sizes[size_t(d) - 1];
    return st;
}

inline KSpec kv_view(const KvArg& a, const KvItem& it) {
    KSpec v = a.spec;
    for (uint32_t d = 0; d < a.spec.dims && d < 5; ++d) v.strides[d] = uint32_t(kv_stride_elems(a.spec, int(d)));
    const uint64_t st = kv_stride_elems(a.spec, a.dim) * kdt_bytes(a.spec.dtype);
    switch (a.role) {
        case KvRole::Slot:
            v.va_offset += uint64_t(it.slot) * st;
            v.sizes[size_t(a.dim)] = 1;
            break;
        case KvRole::Tok:
            v.va_offset += uint64_t(it.t_begin) * st;
            v.sizes[size_t(a.dim)] = uint32_t(it.t_count);
            if (a.hilo_T) {
                if (it.t_count != 1) throw std::runtime_error("kv_view: hi/lo view needs single-token items");
                v.sizes[size_t(a.dim)] = 2u;
                v.strides[size_t(a.dim)] = uint32_t(kv_stride_elems(a.spec, a.dim) * a.hilo_T);
            }
            break;
        case KvRole::Grp:
            v.va_offset += uint64_t(it.g_begin) * st;
            v.sizes[size_t(a.dim)] = uint32_t(it.g_count);
            break;
        default:
            break;
    }
    return v;
}

inline void kv_launch(KBackend& be, KExec& ex, bool v1_abi, const std::string& kernel, const std::vector<KvArg>& args,
                      const KvItem* item, std::vector<uint32_t> srfs, uint32_t grid, uint32_t tpcs) {
    KBinds b;
    for (const auto& a : args) {
        if (v1_abi && a.role == KvRole::Pt) continue;  // v1 ABI has no idx_pt tensor
        b.push_back({a.region, item ? kv_view(a, *item) : a.spec});
    }
    if (v1_abi) srfs.pop_back();  // v1 ABI has no slot_fold / slot_b scalar
    ex.launch(v1_abi ? be.v1_dir : be.dir, kernel, b, srfs, grid, tpcs);
    ++be.launches;
}

inline void kv_expect_equal(const KImage& got, const KImage& ref, const std::vector<int>& regions, const std::string& label) {
    for (int r : regions) {
        const auto& a = got.regions[size_t(r)];
        const auto& e = ref.regions[size_t(r)];
        if (a.payload != e.payload) throw std::runtime_error(label + ": region size mismatch");
        if (std::memcmp(a.data(), e.data(), a.payload) != 0) {
            size_t off = 0;
            while (off < a.payload && a.data()[off] == e.data()[off]) ++off;
            std::ostringstream os;
            os << label << ": region#" << r << " differs at byte " << off << " (got 0x" << std::hex << int(a.data()[off])
               << ", exp 0x" << int(e.data()[off]) << std::dec << ")";
            throw std::runtime_error(os.str());
        }
    }
}

struct KvScenario {
    std::string kernel;
    KImage img;
    std::vector<KvArg> args;
    std::vector<int> outs;
    std::function<std::vector<uint32_t>(uint32_t)> srfs;           // full launch (arg = slot_fold)
    std::function<std::vector<uint32_t>(const KvItem&)> ref_srfs;  // per-item legacy single-slot launch
    std::function<uint32_t(const KvItem*)> grid;                   // nullptr = full launch
    uint32_t tpcs = 24;
    bool v1_ok_items = true;  // per-item legacy launches are udiv-free in the v1 ELF
};

inline bool kv_runnable(KBackend& be, const std::string& kernel) {
    if (be.can_run(kernel)) return true;
    if (std::find(be.skipped.begin(), be.skipped.end(), kernel) == be.skipped.end()) be.skipped.push_back(kernel);
    return false;
}

// full launch with slot_fold `sf` == sequential per-item legacy single-slot launches (byte-exact on all outputs)
inline void kv_check_decomposed(KBackend& be, const KvScenario& sc, uint32_t sf, const std::vector<KvItem>& items,
                                const std::string& label) {
    if (!kv_runnable(be, sc.kernel)) return;
    KImage full = sc.img, ref = sc.img;
    {
        auto ex = be.open(sc.img);
        kv_launch(be, *ex, false, sc.kernel, sc.args, nullptr, sc.srfs(sf), sc.grid(nullptr), sc.tpcs);
        ex->fetch(full);
    }
    {
        auto ex = be.open(sc.img);
        for (const auto& it : items) kv_launch(be, *ex, false, sc.kernel, sc.args, &it, sc.ref_srfs(it), sc.grid(&it), 24);
        ex->fetch(ref);
    }
    kv_expect_equal(full, ref, sc.outs, label + " [full vs per-item]");
    ++be.checks;
    if (!be.v1_dir.empty() && (sc.v1_ok_items || be.udiv_ok) && sf == 0u) {
        KImage v1 = sc.img;
        auto ex = be.open(sc.img);
        for (const auto& it : items) kv_launch(be, *ex, true, sc.kernel, sc.args, &it, sc.ref_srfs(it), sc.grid(&it), 24);
        ex->fetch(v1);
        kv_expect_equal(ref, v1, sc.outs, label + " [v2 legacy per-item vs v1 golden]");
        ++be.v1_cmp;
        ++be.checks;
    }
}

// legacy (sf = 0) full launch == fold-equivalent launch on the same tensors
inline void kv_check_fold_equiv(KBackend& be, const KvScenario& sc, uint32_t sf_equiv, const std::string& label) {
    if (!kv_runnable(be, sc.kernel)) return;
    KImage a = sc.img, b = sc.img;
    {
        auto ex = be.open(sc.img);
        kv_launch(be, *ex, false, sc.kernel, sc.args, nullptr, sc.srfs(0u), sc.grid(nullptr), sc.tpcs);
        ex->fetch(a);
    }
    {
        auto ex = be.open(sc.img);
        kv_launch(be, *ex, false, sc.kernel, sc.args, nullptr, sc.srfs(sf_equiv), sc.grid(nullptr), sc.tpcs);
        ex->fetch(b);
    }
    kv_expect_equal(a, b, sc.outs, label + " [legacy vs fold-equivalent]");
    ++be.checks;
}

// v1 golden full launch (udiv_free: the v1 ELF never executes udiv_4step on this configuration)
inline void kv_check_v1_full(KBackend& be, const KvScenario& sc, bool udiv_free, const std::string& label) {
    if (be.v1_dir.empty() || !(udiv_free || be.udiv_ok) || !kv_runnable(be, sc.kernel)) return;
    KImage a = sc.img, b = sc.img;
    {
        auto ex = be.open(sc.img);
        kv_launch(be, *ex, false, sc.kernel, sc.args, nullptr, sc.srfs(0u), sc.grid(nullptr), sc.tpcs);
        ex->fetch(a);
    }
    {
        auto ex = be.open(sc.img);
        kv_launch(be, *ex, true, sc.kernel, sc.args, nullptr, sc.srfs(0u), sc.grid(nullptr), sc.tpcs);
        ex->fetch(b);
    }
    kv_expect_equal(a, b, sc.outs, label + " [v2 legacy vs v1 golden full launch]");
    ++be.v1_cmp;
    ++be.checks;
}

// two scenarios built from the same seed (identical images) launched with different grids / slot_fold
inline void kv_check_pair(KBackend& be, const KvScenario& a_sc, uint32_t a_sf, const KvScenario& b_sc, uint32_t b_sf,
                          const std::string& label) {
    if (!kv_runnable(be, a_sc.kernel)) return;
    KImage a = a_sc.img, b = b_sc.img;
    {
        auto ex = be.open(a_sc.img);
        kv_launch(be, *ex, false, a_sc.kernel, a_sc.args, nullptr, a_sc.srfs(a_sf), a_sc.grid(nullptr), a_sc.tpcs);
        ex->fetch(a);
    }
    {
        auto ex = be.open(b_sc.img);
        kv_launch(be, *ex, false, b_sc.kernel, b_sc.args, nullptr, b_sc.srfs(b_sf), b_sc.grid(nullptr), b_sc.tpcs);
        ex->fetch(b);
    }
    kv_expect_equal(a, b, a_sc.outs, label);
    ++be.checks;
}

constexpr uint32_t kv_sf(uint32_t K, uint32_t sb, uint32_t t0) { return K | (sb << 8) | (t0 << 16); }
inline int kv_fold_slot(uint32_t sf, int t) {
    const uint32_t K = sf & 0xffu;
    return int((sf >> 8) & 0xffu) + (K ? int((((sf >> 16) & 0xffffu) + uint32_t(t)) / K) : 0);
}

// ---------------- deterministic fillers ----------------
inline uint16_t kv_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
inline uint32_t kv_f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
struct KvRng {
    std::mt19937 g;
    explicit KvRng(uint32_t seed) : g(seed) {}
    float f(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g); }
    int i(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(g); }
};
inline void kv_fill_bf16(KImage& m, int r, KvRng& rng, float lo = -1.0f, float hi = 1.0f) {
    auto& reg = m.regions[size_t(r)];
    auto* p = reg.ptr<uint16_t>();
    for (size_t i = 0; i < reg.payload / 2; ++i) p[i] = kv_bf16(rng.f(lo, hi));
}
inline void kv_fill_f32(KImage& m, int r, KvRng& rng, float lo = -1.0f, float hi = 1.0f) {
    auto& reg = m.regions[size_t(r)];
    auto* p = reg.ptr<float>();
    for (size_t i = 0; i < reg.payload / 4; ++i) p[i] = rng.f(lo, hi);
}
inline void kv_fill_u8(KImage& m, int r, KvRng& rng, int lo = 0, int hi = 255) {
    auto& reg = m.regions[size_t(r)];
    for (size_t i = 0; i < reg.payload; ++i) reg.data()[i] = uint8_t(rng.i(lo, hi));
}
inline void kv_fill_e4m3_nonan(KImage& m, int r, KvRng& rng) {  // OCP E4M3FN codes without NaN (0x7f / 0xff)
    auto& reg = m.regions[size_t(r)];
    for (size_t i = 0; i < reg.payload; ++i) {
        uint8_t v = uint8_t(rng.i(0, 255));
        if ((v & 0x7fu) == 0x7fu) v ^= 1u;
        reg.data()[i] = v;
    }
}
inline int32_t* kv_i32(KImage& m, int r) { return m.regions[size_t(r)].ptr<int32_t>(); }

// legacy idx_pt binding (i32 dims {1,1}; never dereferenced by the kernels)
inline KvArg kv_pt_dummy(KImage& m) {
    KSpec sp{KDt::I32, 2, {1, 1, 1, 1, 1}};
    const int r = m.add(sp, false, 0x5a);
    return {r, sp, KvRole::Pt, 0};
}

// consecutive decode positions per K-token stream (aligned with folded stream index (t0 + t) / K so tokens
// mapped to the same physical slot never collide on the same ring-buffer row across parallel TPCs).
inline std::vector<int> kv_group_positions(uint32_t T, uint32_t K, KvRng& rng, int lo, int hi, uint32_t t0 = 0u) {
    std::vector<int> p(T);
    int base = -1000, prev = -1000;
    uint32_t cur_grp = UINT32_MAX;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t grp = (t0 + t) / K;
        if (grp != cur_grp) {
            cur_grp = grp;
            do { base = rng.i(lo, hi); } while (base == prev);
            prev = base;
        }
        p[t] = base + int((t0 + t) % K);
    }
    return p;
}

inline std::vector<KvItem> kv_token_items(uint32_t T, const std::function<int(int)>& slot_of) {
    std::vector<KvItem> v;
    for (int t = 0; t < int(T); ++t) {
        KvItem it;
        it.t_begin = t;
        it.g_begin = t;
        it.slot = slot_of(t);
        v.push_back(it);
    }
    return v;
}

// per-token commit items: skip masked tokens (pos < 0) and, for slot_mode 1, even positions (incomplete pair)
inline std::vector<KvItem> kv_commit_items(const std::vector<int>& pos, int slot_mode, const std::function<int(int)>& slot_of) {
    std::vector<KvItem> items;
    for (int t = 0; t < int(pos.size()); ++t) {
        if (pos[size_t(t)] < 0) continue;
        if (slot_mode == 1 && (pos[size_t(t)] & 1) == 0) continue;
        KvItem it;
        it.t_begin = t;
        it.slot = slot_of(t);
        items.push_back(it);
    }
    return items;
}

// =============================== scenario builders ===============================
constexpr uint32_t kKvD = 512, kKvH = 16, kKvWinCap = 16, kKvMaxCmp = 64, kKvMaxPos = 160, kKvNc = 5;

// csa2_attn_{f4,swa,h4_f4,h4_swa}: T decode tokens over N slots
inline KvScenario kv_build_csa2(const std::string& variant, uint32_t T, uint32_t N, const std::vector<int>& pos, uint32_t seed) {
    KvScenario sc;
    const bool swa = variant.find("swa") != std::string::npos;
    const bool h4 = variant.find("h4") != std::string::npos;
    sc.kernel = "dsv41_csa2_attn_" + variant + "_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec sq{KDt::BF16, 3, {kKvD, kKvH, T, 1, 1}};
    KSpec swin = swa ? KSpec{KDt::U8, 3, {kKvD, kKvWinCap, N, 1, 1}} : KSpec{KDt::BF16, 3, {kKvD, kKvWinCap, N, 1, 1}};
    KSpec swsc{KDt::U8, 3, {16, kKvWinCap, N, 1, 1}};
    KSpec scmp{KDt::U8, 3, {256, kKvMaxCmp, N, 1, 1}};
    KSpec scsc{KDt::U8, 3, {32, kKvMaxCmp, N, 1, 1}};
    KSpec ssink{KDt::F32, 1, {64, 1, 1, 1, 1}};
    KSpec sci{KDt::I32, 2, {512, T, 1, 1, 1}};
    KSpec srope{KDt::F32, 2, {64, kKvMaxPos, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
    KSpec so{KDt::BF16, 3, {kKvD, kKvH, T, 1, 1}};
    const int rq = m.add(sq, false), rwin = m.add(swin, false), rwsc = swa ? m.add(swsc, false) : -1;
    const int rcmp = m.add(scmp, false), rcsc = m.add(scsc, false), rsink = m.add(ssink, false);
    const int rci = m.add(sci, false), rcos = m.add(srope, false), rsin = m.add(srope, false);
    const int rpos = m.add(spos, false), ro = m.add(so, true, 0x55);
    kv_fill_bf16(m, rq, rng);
    if (swa) {
        kv_fill_e4m3_nonan(m, rwin, rng);
        kv_fill_u8(m, rwsc, rng, 118, 130);
    } else {
        kv_fill_bf16(m, rwin, rng);
    }
    kv_fill_u8(m, rcmp, rng);
    kv_fill_u8(m, rcsc, rng, 48, 60);
    kv_fill_f32(m, rsink, rng);
    kv_fill_f32(m, rcos, rng);
    kv_fill_f32(m, rsin, rng);
    auto* ci = kv_i32(m, rci);
    auto* pp = kv_i32(m, rpos);
    for (uint32_t t = 0; t < T; ++t) {
        pp[t] = pos[t];
        for (uint32_t k = 0; k < 512; ++k) ci[t * 512 + k] = (k < kKvNc) ? rng.i(0, int(kKvMaxCmp) - 1) : -1;
    }
    sc.args = {{rq, sq, KvRole::Tok, 2}, {rwin, swin, KvRole::Slot, 2}};
    if (swa) sc.args.push_back({rwsc, swsc, KvRole::Slot, 2});
    sc.args.push_back({rcmp, scmp, KvRole::Slot, 2});
    sc.args.push_back({rcsc, scsc, KvRole::Slot, 2});
    sc.args.push_back({rsink, ssink, KvRole::Shared, 0});
    sc.args.push_back({rci, sci, KvRole::Tok, 1});
    sc.args.push_back({rcos, srope, KvRole::Shared, 0});
    sc.args.push_back({rsin, srope, KvRole::Shared, 0});
    sc.args.push_back({rpos, spos, KvRole::Tok, 0});
    sc.args.push_back({ro, so, KvRole::Tok, 2});
    sc.outs = {ro};
    const uint32_t scale = kv_f32_bits(0.044194173f);
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{0u, 1u, 8u, 512u, scale, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{0u, 1u, 8u, 512u, scale, 0u}; };
    const uint32_t per_t = h4 ? (kKvH / 4u) : kKvH;
    sc.grid = [=](const KvItem* it) { return per_t * (it ? uint32_t(it->t_count) : T); };
    sc.v1_ok_items = true;  // single-slot per-token v1 launches never divide (multi_win == 0)
    return sc;
}

// csa2_attn_{f4,swa,h4_f4,h4_swa}: is_prefill = 1 (1-slot linear scratch win_kv + multi-slot cmp_kv pool)
inline KvScenario kv_build_csa2_prefill(const std::string& variant, uint32_t T, uint32_t N, int start_pos, uint32_t seed) {
    KvScenario sc;
    const bool swa = variant.find("swa") != std::string::npos;
    const bool h4 = variant.find("h4") != std::string::npos;
    sc.kernel = "dsv41_csa2_attn_" + variant + "_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec sq{KDt::BF16, 3, {kKvD, kKvH, T, 1, 1}};
    KSpec swin = swa ? KSpec{KDt::U8, 3, {kKvD, T, 1, 1, 1}} : KSpec{KDt::BF16, 3, {kKvD, T, 1, 1, 1}};
    KSpec swsc{KDt::U8, 3, {16, T, 1, 1, 1}};
    KSpec scmp{KDt::U8, 3, {256, kKvMaxCmp, N, 1, 1}};
    KSpec scsc{KDt::U8, 3, {32, kKvMaxCmp, N, 1, 1}};
    KSpec ssink{KDt::F32, 1, {64, 1, 1, 1, 1}};
    KSpec sci{KDt::I32, 2, {512, T, 1, 1, 1}};
    KSpec srope{KDt::F32, 2, {64, kKvMaxPos, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
    KSpec so{KDt::BF16, 3, {kKvD, kKvH, T, 1, 1}};
    const int rq = m.add(sq, false), rwin = m.add(swin, false), rwsc = swa ? m.add(swsc, false) : -1;
    const int rcmp = m.add(scmp, false), rcsc = m.add(scsc, false), rsink = m.add(ssink, false);
    const int rci = m.add(sci, false), rcos = m.add(srope, false), rsin = m.add(srope, false);
    const int rpos = m.add(spos, false), ro = m.add(so, true, 0x55);
    kv_fill_bf16(m, rq, rng);
    if (swa) {
        kv_fill_e4m3_nonan(m, rwin, rng);
        kv_fill_u8(m, rwsc, rng, 118, 130);
    } else {
        kv_fill_bf16(m, rwin, rng);
    }
    kv_fill_u8(m, rcmp, rng);
    kv_fill_u8(m, rcsc, rng, 48, 60);
    kv_fill_f32(m, rsink, rng);
    kv_fill_f32(m, rcos, rng);
    kv_fill_f32(m, rsin, rng);
    kv_i32(m, rpos)[0] = start_pos;
    auto* ci = kv_i32(m, rci);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t k = 0; k < 512; ++k) ci[t * 512 + k] = (k < kKvNc) ? rng.i(0, int(kKvMaxCmp) - 1) : -1;
    sc.args = {{rq, sq, KvRole::Shared, 0}, {rwin, swin, KvRole::Shared, 0}};
    if (swa) sc.args.push_back({rwsc, swsc, KvRole::Shared, 0});
    sc.args.push_back({rcmp, scmp, KvRole::Slot, 2});
    sc.args.push_back({rcsc, scsc, KvRole::Slot, 2});
    sc.args.push_back({rsink, ssink, KvRole::Shared, 0});
    sc.args.push_back({rci, sci, KvRole::Shared, 0});
    sc.args.push_back({rcos, srope, KvRole::Shared, 0});
    sc.args.push_back({rsin, srope, KvRole::Shared, 0});
    sc.args.push_back({rpos, spos, KvRole::Shared, 0});
    sc.args.push_back({ro, so, KvRole::Shared, 0});
    sc.outs = {ro};
    const uint32_t scale = kv_f32_bits(0.044194173f);
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{1u, 1u, 8u, 512u, scale, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{1u, 1u, 8u, 512u, scale, 0u}; };
    const uint32_t per_t = h4 ? (kKvH / 4u) : kKvH;
    sc.grid = [=](const KvItem*) { return per_t * T; };
    sc.v1_ok_items = true;
    return sc;
}

// mme_attn_pack_kv_{f4,swa}: mode 2 (G tokens, per-token slot) or mode 0 (G streams of 6 tokens)
inline KvScenario kv_build_pack(const std::string& variant, int mode, uint32_t G, uint32_t N, const std::vector<int>& pos,
                                uint32_t has_cmp, uint32_t seed) {
    KvScenario sc;
    const bool swa = (variant == "swa");
    sc.kernel = "dsv41_mme_attn_pack_kv_" + variant + "_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    const uint32_t T = (mode == 0) ? 6u * G : G;
    const uint32_t N_kv = (mode == 0) ? 32u : ((has_cmp == 2) ? 128u : 136u);
    KSpec swin = swa ? KSpec{KDt::U8, 3, {kKvD, kKvWinCap, N, 1, 1}} : KSpec{KDt::BF16, 3, {kKvD, kKvWinCap, N, 1, 1}};
    KSpec swsc{KDt::U8, 3, {16, kKvWinCap, N, 1, 1}};
    KSpec scmp{KDt::U8, 3, {256, kKvMaxCmp, N, 1, 1}};
    KSpec scsc{KDt::U8, 3, {32, kKvMaxCmp, N, 1, 1}};
    KSpec sci{KDt::I32, 2, {512, T, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
    KSpec sout{KDt::BF16, 3, {kKvD, N_kv, G, 1, 1}};
    const int rwin = m.add(swin, false), rwsc = swa ? m.add(swsc, false) : -1;
    const int rcmp = m.add(scmp, false), rcsc = m.add(scsc, false);
    const int rci = m.add(sci, false), rpos = m.add(spos, false), rout = m.add(sout, true, 0x33);
    if (swa) {
        kv_fill_e4m3_nonan(m, rwin, rng);
        kv_fill_u8(m, rwsc, rng, 118, 130);
    } else {
        kv_fill_bf16(m, rwin, rng);
    }
    kv_fill_u8(m, rcmp, rng);
    kv_fill_u8(m, rcsc, rng, 48, 60);
    auto* ci = kv_i32(m, rci);
    auto* pp = kv_i32(m, rpos);
    for (uint32_t t = 0; t < T; ++t) {
        pp[t] = pos[t];
        for (uint32_t k = 0; k < 512; ++k) ci[t * 512 + k] = (k < 8 && rng.i(0, 3) != 0) ? rng.i(0, int(kKvMaxCmp) - 1) : -1;
    }
    sc.args = {{rwin, swin, KvRole::Slot, 2}};
    if (swa) sc.args.push_back({rwsc, swsc, KvRole::Slot, 2});
    sc.args.push_back({rcmp, scmp, KvRole::Slot, 2});
    sc.args.push_back({rcsc, scsc, KvRole::Slot, 2});
    sc.args.push_back({rci, sci, KvRole::Tok, 1});
    sc.args.push_back({rpos, spos, KvRole::Tok, 0});
    sc.args.push_back({rout, sout, KvRole::Grp, 2});
    sc.outs = {rout};
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{uint32_t(mode), has_cmp, 2u, 8u, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{uint32_t(mode), has_cmp, 2u, 8u, 0u}; };
    sc.grid = [=](const KvItem* it) { return N_kv * (it ? uint32_t(it->g_count) : G); };
    sc.v1_ok_items = (mode == 2 && has_cmp == 2);  // v1 divides pp / N_kv except in the win-only mode-2 path
    return sc;
}

// mme_attn_pack_kv_{f4,swa}: single-slot modes (3, -1, -12, -13, >=4 including has_cmp=3 N_kv=512 fast path & linear_win)
inline KvScenario kv_build_pack_single(const std::string& variant, int mode, uint32_t G, uint32_t N_kv, uint32_t N,
                                       uint32_t has_cmp, const std::vector<int>& pos, uint32_t T_ci, uint32_t seed,
                                       bool linear_win = false) {
    KvScenario sc;
    const bool swa = (variant == "swa");
    sc.kernel = "dsv41_mme_attn_pack_kv_" + variant + "_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    const uint32_t T_pos = uint32_t(pos.size());
    const uint32_t win_cap = linear_win ? 256u : kKvWinCap;
    const uint32_t win_slots = linear_win ? 1u : N;
    KSpec swin = swa ? KSpec{KDt::U8, 3, {kKvD, win_cap, win_slots, 1, 1}}
                     : KSpec{KDt::BF16, 3, {kKvD, win_cap, win_slots, 1, 1}};
    KSpec swsc{KDt::U8, 3, {16, win_cap, win_slots, 1, 1}};
    KSpec scmp{KDt::U8, 3, {256, kKvMaxCmp, N, 1, 1}};
    KSpec scsc{KDt::U8, 3, {32, kKvMaxCmp, N, 1, 1}};
    KSpec sci{KDt::I32, 2, {512, T_ci, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {T_pos, 1, 1, 1, 1}};
    KSpec sout{KDt::BF16, 3, {kKvD, N_kv, G, 1, 1}};
    const int rwin = m.add(swin, false), rwsc = swa ? m.add(swsc, false) : -1;
    const int rcmp = m.add(scmp, false), rcsc = m.add(scsc, false);
    const int rci = m.add(sci, false), rpos = m.add(spos, false), rout = m.add(sout, true, 0x33);
    if (swa) {
        kv_fill_e4m3_nonan(m, rwin, rng);
        kv_fill_u8(m, rwsc, rng, 118, 130);
    } else {
        kv_fill_bf16(m, rwin, rng);
    }
    kv_fill_u8(m, rcmp, rng);
    kv_fill_u8(m, rcsc, rng, 48, 60);
    auto* ci = kv_i32(m, rci);
    auto* pp = kv_i32(m, rpos);
    for (uint32_t t = 0; t < T_pos; ++t) pp[t] = pos[t];
    for (uint32_t t = 0; t < T_ci; ++t) {
        for (uint32_t k = 0; k < 512; ++k) {
            if (has_cmp == 3 && N_kv == 512) {
                if (k < 32) ci[t * 512 + k] = rng.i(0, int(kKvMaxCmp) - 1);              // hits 4-row fast path
                else if (k < 48) ci[t * 512 + k] = (k & 1u) ? -1 : rng.i(0, int(kKvMaxCmp) - 1);  // hits mixed tail
                else ci[t * 512 + k] = -1;
            } else {
                ci[t * 512 + k] = (k < 8 && rng.i(0, 3) != 0) ? rng.i(0, int(kKvMaxCmp) - 1) : -1;
            }
        }
    }
    const KvRole win_role = linear_win ? KvRole::Shared : KvRole::Slot;
    sc.args = {{rwin, swin, win_role, linear_win ? 0 : 2}};
    if (swa) sc.args.push_back({rwsc, swsc, win_role, linear_win ? 0 : 2});
    sc.args.push_back({rcmp, scmp, KvRole::Slot, 2});
    sc.args.push_back({rcsc, scsc, KvRole::Slot, 2});
    sc.args.push_back({rci, sci, KvRole::Shared, 0});
    sc.args.push_back({rpos, spos, KvRole::Shared, 0});
    sc.args.push_back({rout, sout, KvRole::Shared, 0});
    sc.outs = {rout};
    const uint32_t win_arg = 8u | (linear_win ? (1u << 16) : 0u);
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{uint32_t(mode), has_cmp, 2u, win_arg, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{uint32_t(mode), has_cmp, 2u, win_arg, 0u}; };
    sc.grid = [=](const KvItem*) { return N_kv * G; };
    sc.v1_ok_items = false;
    return sc;
}

// kv_commit_f4 (qmode 1/2/3) and BF16 kv_commit (qmode 0..3)
inline KvScenario kv_build_commit(bool f4, int qmode, int slot_mode, uint32_t T, uint32_t N, uint32_t cap, uint32_t mod_cap,
                                  const std::vector<int>& pos, uint32_t seed) {
    KvScenario sc;
    sc.kernel = f4 ? "dsv41_kv_commit_f4_gaudi2" : "dsv41_kv_commit_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    const uint32_t D = (qmode == 3) ? 128u : 512u;
    KSpec ssrc{KDt::BF16, 2, {D, T, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
    const int rsrc = m.add(ssrc, false), rpos = m.add(spos, false);
    kv_fill_bf16(m, rsrc, rng, -3.0f, 3.0f);
    auto* pp = kv_i32(m, rpos);
    for (uint32_t t = 0; t < T; ++t) pp[t] = pos[t];
    sc.args = {{rsrc, ssrc, KvRole::Tok, 1}};
    if (f4) {
        const uint32_t dd = (qmode == 1) ? 512u : (qmode == 2 ? 256u : 64u);
        const uint32_t ds = (qmode == 1) ? 16u : (qmode == 2 ? 32u : 4u);
        KSpec sd{KDt::U8, 3, {dd, cap, N, 1, 1}};
        KSpec ss{KDt::U8, 3, {ds, cap, N, 1, 1}};
        const int rd = m.add(sd, true, 0x11), rs = m.add(ss, true, 0x22);
        sc.args.push_back({rd, sd, KvRole::Slot, 2});
        sc.args.push_back({rs, ss, KvRole::Slot, 2});
        sc.args.push_back({rpos, spos, KvRole::Tok, 0});
        sc.args.push_back(kv_pt_dummy(m));
        sc.outs = {rd, rs};
    } else {
        KSpec sca{KDt::BF16, 3, {D, cap, N, 1, 1}};
        const int rc = m.add(sca, true, 0x11);
        sc.args.push_back({rc, sca, KvRole::Slot, 2});
        sc.args.push_back({rpos, spos, KvRole::Tok, 0});
        sc.outs = {rc};
    }
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{uint32_t(qmode), mod_cap, uint32_t(slot_mode), sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{uint32_t(qmode), mod_cap, uint32_t(slot_mode), 0u}; };
    sc.grid = [=](const KvItem* it) { return it ? uint32_t(it->t_count) : T; };
    sc.v1_ok_items = (mod_cap == 0);  // v1 computes slot % mod_cap with udiv_4step
    return sc;
}

// kv_norm_rope_commit{,_f8,_swa,_f8_swa}
inline KvScenario kv_build_norm_rope(const std::string& variant, uint32_t T, uint32_t N, uint32_t cap, uint32_t mod_cap,
                                     int qmode, int use_hilo, const std::vector<int>& pos, uint32_t seed) {
    KvScenario sc;
    sc.kernel = "dsv41_kv_norm_rope_commit" + (variant.empty() ? std::string() : ("_" + variant)) + "_gaudi2";
    const bool f8 = variant.find("f8") != std::string::npos;
    const bool swa = variant.find("swa") != std::string::npos;
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec skv{KDt::BF16, 2, {kKvD, (use_hilo ? 2u : 1u) * T, 1, 1, 1}};
    KSpec scs{KDt::F32, 1, {kKvD, 1, 1, 1, 1}};
    KSpec sxs{KDt::F32, 2, {64, T, 1, 1, 1}};
    KSpec snw{KDt::BF16, 1, {kKvD, 1, 1, 1, 1}};
    KSpec srope{KDt::F32, 2, {64, kKvMaxPos, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
    const int rkv = m.add(skv, false);
    const int rcs = f8 ? m.add(scs, false) : -1, rxs = f8 ? m.add(sxs, false) : -1;
    const int rnw = m.add(snw, false), rcos = m.add(srope, false), rsin = m.add(srope, false);
    const int rpos = m.add(spos, false);
    kv_fill_bf16(m, rkv, rng, -2.0f, 2.0f);
    if (f8) {
        kv_fill_f32(m, rcs, rng, 0.5f, 1.5f);
        kv_fill_f32(m, rxs, rng, 0.5f, 1.5f);
    }
    kv_fill_bf16(m, rnw, rng, 0.5f, 1.5f);
    kv_fill_f32(m, rcos, rng);
    kv_fill_f32(m, rsin, rng);
    auto* pp = kv_i32(m, rpos);
    for (uint32_t t = 0; t < T; ++t) pp[t] = pos[t];
    sc.args = {{rkv, skv, KvRole::Tok, 1, use_hilo ? T : 0u}};  // hi/lo rows at t and T + t
    if (f8) {
        sc.args.push_back({rcs, scs, KvRole::Shared, 0});
        sc.args.push_back({rxs, sxs, KvRole::Tok, 1});
    }
    sc.args.push_back({rnw, snw, KvRole::Shared, 0});
    sc.args.push_back({rcos, srope, KvRole::Shared, 0});
    sc.args.push_back({rsin, srope, KvRole::Shared, 0});
    sc.args.push_back({rpos, spos, KvRole::Tok, 0});
    if (swa) {
        KSpec sd{KDt::U8, 3, {kKvD, cap, N, 1, 1}};
        KSpec ss{KDt::U8, 3, {16, cap, N, 1, 1}};
        const int rd = m.add(sd, true, 0x11), rs = m.add(ss, true, 0x22);
        sc.args.push_back({rd, sd, KvRole::Slot, 2});
        sc.args.push_back({rs, ss, KvRole::Slot, 2});
        sc.outs = {rd, rs};
    } else {
        KSpec sca{KDt::BF16, 3, {kKvD, cap, N, 1, 1}};
        const int rc = m.add(sca, true, 0x11);
        sc.args.push_back({rc, sca, KvRole::Slot, 2});
        sc.outs = {rc};
    }
    const uint32_t eps = kv_f32_bits(1e-20f);
    auto mk = [=](uint32_t sf) {
        std::vector<uint32_t> s{eps};
        if (!swa) s.push_back(uint32_t(qmode));
        s.push_back(mod_cap);
        if (f8) s.push_back(uint32_t(use_hilo));
        s.push_back(sf);
        return s;
    };
    sc.srfs = mk;
    sc.ref_srfs = [=](const KvItem&) { return mk(0u); };
    sc.grid = [=](const KvItem* it) { return it ? uint32_t(it->t_count) : T; };
    sc.v1_ok_items = (mod_cap == 0);
    return sc;
}

// compressor (decode): S tokens over N slots, launched with `grid_full` work items on `tpcs` TPCs
inline KvScenario kv_build_compressor(uint32_t S, uint32_t N, const std::vector<int>& pos, uint32_t grid_full, uint32_t tpcs,
                                      uint32_t seed) {
    KvScenario sc;
    sc.kernel = "dsv41_compressor_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec sck{KDt::F32, 2, {kKvD, S, 1, 1, 1}};
    KSpec sst{KDt::F32, 3, {kKvD, 2, N, 1, 1}};
    KSpec snw{KDt::BF16, 1, {kKvD, 1, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {S, 1, 1, 1, 1}};
    KSpec slat{KDt::BF16, 2, {kKvD, S, 1, 1, 1}};
    const int rck = m.add(sck, false), rcs = m.add(sck, false);
    const int rks = m.add(sst, true), rss = m.add(sst, true);
    const int rnw = m.add(snw, false), rpos = m.add(spos, false), rlat = m.add(slat, true, 0x44);
    kv_fill_f32(m, rck, rng, -2.0f, 2.0f);
    kv_fill_f32(m, rcs, rng, -2.0f, 2.0f);
    kv_fill_f32(m, rks, rng, -2.0f, 2.0f);
    kv_fill_f32(m, rss, rng, -2.0f, 2.0f);
    kv_fill_bf16(m, rnw, rng, 0.5f, 1.5f);
    auto* pp = kv_i32(m, rpos);
    for (uint32_t t = 0; t < S; ++t) pp[t] = pos[t];
    sc.args = {{rck, sck, KvRole::Tok, 1}, {rcs, sck, KvRole::Tok, 1}, {rks, sst, KvRole::Slot, 2},
               {rss, sst, KvRole::Slot, 2}, {rnw, snw, KvRole::Shared, 0}, {rpos, spos, KvRole::Tok, 0},
               {rlat, slat, KvRole::Tok, 1}};
    sc.outs = {rks, rss, rlat};
    const uint32_t eps = kv_f32_bits(1e-20f);
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{eps, 0u, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{eps, 0u, 0u}; };
    sc.grid = [=](const KvItem* it) { return it ? 1u : grid_full; };
    sc.tpcs = tpcs;
    sc.v1_ok_items = false;  // v1 computes K_per = S / B_streams with udiv_4step whenever S > 1
    return sc;
}

// compressor (prefill, is_prefill = 1): S tokens (odd S saves trailing token S-1 to kv_state/sc_state slot sf_sb)
inline KvScenario kv_build_compressor_prefill(uint32_t S, uint32_t N, uint32_t tpcs, uint32_t seed) {
    KvScenario sc;
    sc.kernel = "dsv41_compressor_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    const uint32_t n_out = std::max(1u, S / 2u);
    KSpec sck{KDt::F32, 2, {kKvD, S, 1, 1, 1}};
    KSpec sst{KDt::F32, 3, {kKvD, 2, N, 1, 1}};
    KSpec snw{KDt::BF16, 1, {kKvD, 1, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
    KSpec slat{KDt::BF16, 2, {kKvD, n_out, 1, 1, 1}};
    const int rck = m.add(sck, false), rcs = m.add(sck, false);
    const int rks = m.add(sst, true), rss = m.add(sst, true);
    const int rnw = m.add(snw, false), rpos = m.add(spos, false), rlat = m.add(slat, true, 0x44);
    kv_fill_f32(m, rck, rng, -2.0f, 2.0f);
    kv_fill_f32(m, rcs, rng, -2.0f, 2.0f);
    kv_fill_f32(m, rks, rng, -2.0f, 2.0f);
    kv_fill_f32(m, rss, rng, -2.0f, 2.0f);
    kv_fill_bf16(m, rnw, rng, 0.5f, 1.5f);
    kv_i32(m, rpos)[0] = 0;
    sc.args = {{rck, sck, KvRole::Shared, 0}, {rcs, sck, KvRole::Shared, 0}, {rks, sst, KvRole::Slot, 2},
               {rss, sst, KvRole::Slot, 2}, {rnw, snw, KvRole::Shared, 0}, {rpos, spos, KvRole::Shared, 0},
               {rlat, slat, KvRole::Shared, 0}};
    sc.outs = {rks, rss, rlat};
    const uint32_t eps = kv_f32_bits(1e-20f);
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{eps, 1u, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{eps, 1u, 0u}; };
    sc.grid = [=](const KvItem*) { return n_out; };
    sc.tpcs = tpcs;
    sc.v1_ok_items = true;
    return sc;
}

// comp_rollback: B_act streams of K verify tokens over N slots
inline KvScenario kv_build_rollback(uint32_t B_act, uint32_t K, uint32_t N, uint32_t grid_full, uint32_t tpcs, uint32_t seed) {
    KvScenario sc;
    sc.kernel = "dsv41_comp_rollback_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    const uint32_t T = B_act * K;
    KSpec ssv{KDt::F32, 2, {kKvD, T, 1, 1, 1}};
    KSpec sst{KDt::F32, 3, {kKvD, 2, N, 1, 1}};
    KSpec sb{KDt::I32, 1, {B_act, 1, 1, 1, 1}};
    const int rck = m.add(ssv, false), rcs = m.add(ssv, false);
    const int rks = m.add(sst, true), rss = m.add(sst, true);
    const int rnp = m.add(sb, false), rcm = m.add(sb, false);
    kv_fill_f32(m, rck, rng);
    kv_fill_f32(m, rcs, rng);
    kv_fill_f32(m, rks, rng);
    kv_fill_f32(m, rss, rng);
    auto* np = kv_i32(m, rnp);
    auto* cm = kv_i32(m, rcm);
    for (uint32_t b = 0; b < B_act; ++b) {
        cm[b] = (b % 7 == 5) ? 0 : 1 + int(b % K);  // includes invalid committed == 0 streams
        np[b] = 100 + int(b) * 3 + cm[b];           // mix of odd (rollback) and even (no-op) next positions
    }
    sc.args = {{rck, ssv, KvRole::Tok, 1}, {rcs, ssv, KvRole::Tok, 1}, {rks, sst, KvRole::Slot, 2},
               {rss, sst, KvRole::Slot, 2}, {rnp, sb, KvRole::Grp, 0}, {rcm, sb, KvRole::Grp, 0}};
    sc.outs = {rks, rss};
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{K, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{K, 0u}; };
    sc.grid = [=](const KvItem* it) { return it ? 1u : grid_full; };
    sc.tpcs = tpcs;
    sc.v1_ok_items = true;  // v1 rollback has no runtime division
    return sc;
}

// indexer_score_f4 (decode, ratio 1): cand_mode 0 (dense) or 2 (pruned for odd tokens)
inline KvScenario kv_build_iscore(uint32_t T, uint32_t N, uint32_t max_cmp, const std::vector<int>& pos, uint32_t cand_mode,
                                  uint32_t seed) {
    KvScenario sc;
    sc.kernel = "dsv41_indexer_score_f4_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec siq{KDt::BF16, 3, {128, 32, T, 1, 1}};
    KSpec sik{KDt::U8, 3, {256, max_cmp / 4, N, 1, 1}};
    KSpec sis{KDt::U8, 3, {16, max_cmp / 4, N, 1, 1}};
    KSpec siw{KDt::F32, 2, {32, T, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
    KSpec scb{KDt::I32, 2, {2048, T, 1, 1, 1}};
    KSpec scc{KDt::I32, 2, {64, T, 1, 1, 1}};
    KSpec ssc{KDt::F32, 2, {max_cmp, T, 1, 1, 1}};
    const int riq = m.add(siq, false), rik = m.add(sik, false), ris = m.add(sis, false);
    const int riw = m.add(siw, false), rpos = m.add(spos, false), rcb = m.add(scb, false);
    const int rcc = m.add(scc, false), rsc = m.add(ssc, true, 0x66);
    kv_fill_bf16(m, riq, rng);
    kv_fill_u8(m, rik, rng);
    kv_fill_u8(m, ris, rng, 118, 130);
    kv_fill_f32(m, riw, rng);
    auto* pp = kv_i32(m, rpos);
    auto* cb = kv_i32(m, rcb);
    auto* cc = kv_i32(m, rcc);
    for (uint32_t t = 0; t < T; ++t) {
        pp[t] = pos[t];
        const int nblk_all = (pos[t] + 1 + 7) / 8;
        const int nb = (cand_mode == 2 && (t & 1u)) ? std::min(nblk_all, 5) : -1;
        cc[t * 64] = nb;
        for (int i = 0; i < 2048; ++i) cb[t * 2048 + uint32_t(i)] = (i < nb) ? (i * 3) % nblk_all : 0;
    }
    sc.args = {{riq, siq, KvRole::Tok, 2}, {rik, sik, KvRole::Slot, 2}, {ris, sis, KvRole::Slot, 2},
               {riw, siw, KvRole::Tok, 1}, {rpos, spos, KvRole::Tok, 0}, {rcb, scb, KvRole::Tok, 1},
               {rcc, scc, KvRole::Tok, 1}, {rsc, ssc, KvRole::Tok, 1}, kv_pt_dummy(m)};
    sc.outs = {rsc};
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{1u, 0u, cand_mode, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{1u, 0u, cand_mode, 0u}; };
    sc.grid = [=](const KvItem* it) { return 24u * (it ? uint32_t(it->t_count) : T); };
    sc.v1_ok_items = true;  // single-slot v1 launches never divide (multi_kv == 0)
    return sc;
}

// indexer_pack_cand_k_f4: candidate blocks of one token over slot (slot_fold >> 8)
inline KvScenario kv_build_pack_cand(uint32_t N, uint32_t max_cmp, int clen_pos, uint32_t nb, uint32_t seed) {
    KvScenario sc;
    sc.kernel = "dsv41_indexer_pack_cand_k_f4_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec sik{KDt::U8, 3, {256, max_cmp / 4, N, 1, 1}};
    KSpec sis{KDt::U8, 3, {16, max_cmp / 4, N, 1, 1}};
    KSpec scb{KDt::I32, 2, {2048, 1, 1, 1, 1}};
    KSpec scc{KDt::I32, 2, {64, 1, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
    KSpec ssk{KDt::BF16, 2, {128, 512, 1, 1, 1}};
    const int rik = m.add(sik, false), ris = m.add(sis, false), rcb = m.add(scb, false);
    const int rcc = m.add(scc, false), rpos = m.add(spos, false), rsk = m.add(ssk, true, 0x77);
    kv_fill_u8(m, rik, rng);
    kv_fill_u8(m, ris, rng, 118, 130);
    const int nblk_all = (clen_pos + 1 + 7) / 8;
    auto* cb = kv_i32(m, rcb);
    for (int i = 0; i < 2048; ++i) cb[i] = (i < int(nb)) ? (i * 5 + 1) % nblk_all : 0;
    kv_i32(m, rcc)[0] = int(nb);
    kv_i32(m, rpos)[0] = clen_pos;  // !multi: clen = start_pos + T_full (T_full = 1)
    sc.args = {{rik, sik, KvRole::Slot, 2}, {ris, sis, KvRole::Slot, 2}, {rcb, scb, KvRole::Shared, 0},
               {rcc, scc, KvRole::Shared, 0}, {rpos, spos, KvRole::Shared, 0}, {rsk, ssk, KvRole::Shared, 0},
               kv_pt_dummy(m)};
    sc.outs = {rsk};
    sc.srfs = [=](uint32_t sf) { return std::vector<uint32_t>{0u, 1u, 0u, sf}; };
    sc.ref_srfs = [=](const KvItem&) { return std::vector<uint32_t>{0u, 1u, 0u, 0u}; };
    sc.grid = [=](const KvItem*) { return 24u; };
    return sc;
}

// idx_unpack_f4 / idx_unpack_f4_f8 (legacy unpaged)
inline KvScenario kv_build_idx_unpack(bool f8, uint32_t rows_cap, int start_quad, int n_rows, uint32_t ratio, uint32_t seed) {
    KvScenario sc;
    sc.kernel = f8 ? "dsv41_idx_unpack_f4_f8_gaudi2" : "dsv41_idx_unpack_f4_gaudi2";
    KvRng rng(seed);
    auto& m = sc.img;
    KSpec sik{KDt::U8, 2, {256, rows_cap / 4, 1, 1, 1}};
    KSpec sis{KDt::U8, 2, {16, rows_cap / 4, 1, 1, 1}};
    KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
    const int rik = m.add(sik, false), ris = m.add(sis, false);
    kv_fill_u8(m, rik, rng);
    kv_fill_u8(m, ris, rng, 118, 130);
    sc.args = {{rik, sik, KvRole::Shared, 0}, {ris, sis, KvRole::Shared, 0}};
    if (f8) {
        KSpec s8{KDt::U8, 2, {256, rows_cap / 2, 1, 1, 1}};
        KSpec sks{KDt::F32, 1, {rows_cap, 1, 1, 1, 1}};
        const int r8 = m.add(s8, true, 0x12), rks = m.add(sks, true, 0x34);
        sc.args.push_back({r8, s8, KvRole::Shared, 0});
        sc.args.push_back({rks, sks, KvRole::Shared, 0});
        sc.outs = {r8, rks};
    } else {
        KSpec sbf{KDt::BF16, 2, {128, rows_cap, 1, 1, 1}};
        const int rbf = m.add(sbf, true, 0x12);
        sc.args.push_back({rbf, sbf, KvRole::Shared, 0});
        sc.outs = {rbf};
    }
    const int rpos = m.add(spos, false);
    kv_i32(m, rpos)[0] = 0;
    sc.args.push_back({rpos, spos, KvRole::Shared, 0});
    sc.args.push_back(kv_pt_dummy(m));
    auto mk = [=](uint32_t slot_b) { return std::vector<uint32_t>{uint32_t(start_quad), uint32_t(n_rows), ratio, slot_b}; };
    sc.srfs = mk;
    sc.ref_srfs = [=](const KvItem&) { return mk(0u); };
    const uint32_t nq = uint32_t((n_rows + 3) / 4);
    sc.grid = [=](const KvItem*) { return (ratio & 0x200u) ? 24u : nq; };
    return sc;
}

// =============================== suite 1: legacy parity ===============================
inline int kv_suite_legacy_parity(KBackend& be) {
    int cases = 0;
    KvRng rng(20261209);
    // (N slots, k tokens per slot): C1 single slot and DP B2/B4/B8-style multi-slot launches (k = T / N in {1,2,3,6})
    const std::vector<std::pair<uint32_t, uint32_t>> nk = {{1, 6}, {2, 6}, {4, 3}, {3, 2}, {4, 1}};
    auto by_k = [](uint32_t k) { return [k](int t) { return t / int(k); }; };

    for (const char* v : {"f4", "swa", "h4_f4", "h4_swa"}) {  // 1-4) csa2_attn_*
        for (auto [N, k] : nk) {
            const uint32_t T = N * k;
            auto pos = kv_group_positions(T, k, rng, 20, 120);
            auto sc = kv_build_csa2(v, T, N, pos, 1000 + uint32_t(cases));
            const std::string lb = std::string("csa2_attn_") + v + " N=" + std::to_string(N) + " k=" + std::to_string(k);
            kv_check_decomposed(be, sc, 0u, kv_token_items(T, by_k(k)), lb);
            if (N > 1) kv_check_fold_equiv(be, sc, kv_sf(k, 0, 0), lb);
            kv_check_v1_full(be, sc, N == 1, lb);
            ++cases;
        }
    }
    for (const char* v : {"f4", "swa"}) {  // 5-6) mme_attn_pack_kv_*: mode 2 (b = g / 6) with/without cmp, mode 0 (b = g)
        for (uint32_t has_cmp : {1u, 2u}) {
            for (uint32_t N : {1u, 2u, 3u}) {
                const uint32_t G = 6u * N;
                auto pos = kv_group_positions(G, 6, rng, 20, 120);
                auto sc = kv_build_pack(v, 2, G, N, pos, has_cmp, 2000 + uint32_t(cases));
                const std::string lb = std::string("mme_attn_pack_kv_") + v + " mode2 cmp=" + std::to_string(has_cmp) +
                                       " N=" + std::to_string(N);
                kv_check_decomposed(be, sc, 0u, kv_token_items(G, by_k(6)), lb);
                kv_check_fold_equiv(be, sc, kv_sf(6, 0, 0), lb);
                kv_check_v1_full(be, sc, has_cmp == 2, lb);
                ++cases;
            }
        }
        const uint32_t N = 3;
        auto pos = kv_group_positions(6 * N, 6, rng, 20, 60);
        auto sc = kv_build_pack(v, 0, N, N, pos, 1u, 2100 + uint32_t(cases));
        std::vector<KvItem> items;
        for (int g = 0; g < int(N); ++g) {
            KvItem it;
            it.t_begin = 6 * g;
            it.t_count = 6;
            it.g_begin = g;
            it.slot = g;
            items.push_back(it);
        }
        const std::string lb = std::string("mme_attn_pack_kv_") + v + " mode0 N=3";
        kv_check_decomposed(be, sc, 0u, items, lb);
        kv_check_fold_equiv(be, sc, kv_sf(6, 0, 0), lb);
        kv_check_v1_full(be, sc, false, lb);
        ++cases;
    }
    for (int f4 = 1; f4 >= 0; --f4) {  // 7-8) kv_commit_f4 (qmode 1/2/3) / kv_commit (qmode 0..3)
        for (int qmode = f4 ? 1 : 0; qmode <= 3; ++qmode) {
            for (int slot_mode : {0, 1}) {
                for (auto [N, k] : nk) {
                    const uint32_t T = N * k;
                    const bool ring = (N > 1);
                    const uint32_t cap = ring ? 16u : 256u, mod_cap = ring ? 16u : 0u;
                    auto pos = kv_group_positions(T, k, rng, 20, 120);
                    if (T > 2) pos[1] = -1;  // masked token: never written
                    auto sc = kv_build_commit(f4 != 0, qmode, slot_mode, T, N, cap, mod_cap, pos, 3000 + uint32_t(cases));
                    const std::string lb = std::string(f4 ? "kv_commit_f4" : "kv_commit") + " q=" + std::to_string(qmode) +
                                           " sm=" + std::to_string(slot_mode) + " N=" + std::to_string(N) +
                                           " k=" + std::to_string(k);
                    kv_check_decomposed(be, sc, 0u, kv_commit_items(pos, slot_mode, by_k(k)), lb);
                    if (N > 1) kv_check_fold_equiv(be, sc, kv_sf(k, 0, 0), lb);
                    kv_check_v1_full(be, sc, N == 1 && mod_cap == 0, lb);
                    ++cases;
                }
            }
        }
        // slot_mode 2 (direct t; kv_b forced to 0 even with a non-zero slot_fold)
        auto pos = kv_group_positions(8, 8, rng, 0, 0);
        auto sc = kv_build_commit(f4 != 0, 3, 2, 8, 1, 8, 0, pos, 3900 + uint32_t(f4));
        const std::string lb = std::string(f4 ? "kv_commit_f4" : "kv_commit") + " slot_mode2";
        kv_check_fold_equiv(be, sc, kv_sf(2, 3, 48), lb);
        kv_check_v1_full(be, sc, true, lb);
        ++cases;
    }
    for (const char* v : {"", "f8", "swa", "f8_swa"}) {  // 9-12) kv_norm_rope_commit*
        const bool f8 = std::string(v).find("f8") != std::string::npos;
        const bool swa = std::string(v).find("swa") != std::string::npos;
        for (int qmode : {0, 1}) {
            if (swa && qmode == 1) continue;
            for (int hilo : {0, 1}) {
                if (!f8 && hilo) continue;
                for (auto [N, k] : nk) {
                    const uint32_t T = N * k;
                    const bool ring = (N > 1);
                    const uint32_t cap = ring ? 16u : 160u, mod_cap = ring ? 16u : 0u;
                    auto pos = kv_group_positions(T, k, rng, 20, 120);
                    if (T > 2) pos[T - 1] = -1;
                    auto sc = kv_build_norm_rope(v, T, N, cap, mod_cap, qmode, hilo, pos, 4000 + uint32_t(cases));
                    const std::string lb = std::string("kv_norm_rope_commit") + (*v ? "_" : "") + v + " q=" +
                                           std::to_string(qmode) + " hilo=" + std::to_string(hilo) + " N=" +
                                           std::to_string(N) + " k=" + std::to_string(k);
                    kv_check_decomposed(be, sc, 0u, kv_commit_items(pos, 0, by_k(k)), lb);
                    if (N > 1) kv_check_fold_equiv(be, sc, kv_sf(k, 0, 0), lb);
                    kv_check_v1_full(be, sc, N == 1 && mod_cap == 0, lb);
                    ++cases;
                }
            }
        }
    }
    // 13) compressor: legacy grid = UB == fold-equivalent fixed grid 24 == per-stream launches
    for (auto [N, k] : std::vector<std::pair<uint32_t, uint32_t>>{{1, 6}, {4, 3}, {8, 2}, {16, 6}, {2, 1}}) {
        const uint32_t S = N * k;
        auto pos = kv_group_positions(S, k, rng, 20, 120);
        auto sc = kv_build_compressor(S, N, pos, N, 24, 5000 + uint32_t(cases));
        std::vector<KvItem> items;
        for (int b = 0; b < int(N); ++b) {
            KvItem it;
            it.t_begin = b * int(k);
            it.t_count = int(k);
            it.slot = b;
            items.push_back(it);
        }
        const std::string lb = "compressor N=" + std::to_string(N) + " k=" + std::to_string(k);
        kv_check_decomposed(be, sc, 0u, items, lb);
        if (N > 1) {
            auto sc24 = kv_build_compressor(S, N, pos, 24, 24, 5000 + uint32_t(cases));
            kv_check_pair(be, sc, 0u, sc24, kv_sf(k, 0, 0), lb + " [legacy grid=UB vs fold grid=24]");
        }
        kv_check_v1_full(be, sc, false, lb);
        ++cases;
    }
    for (uint32_t B : {1u, 4u, 8u, 16u}) {  // 14) comp_rollback
        auto sc = kv_build_rollback(B, 6, B, B, 24, 6000 + B);
        std::vector<KvItem> items;
        for (int b = 0; b < int(B); ++b) {
            KvItem it;
            it.t_begin = b * 6;
            it.t_count = 6;
            it.g_begin = b;
            it.slot = b;
            items.push_back(it);
        }
        const std::string lb = "comp_rollback B=" + std::to_string(B);
        kv_check_decomposed(be, sc, 0u, items, lb);
        kv_check_v1_full(be, sc, true, lb);
        auto sc24 = kv_build_rollback(B, 6, B, 24, 24, 6000 + B);
        kv_check_pair(be, sc, 0u, sc24, kv_sf(6, 0, 0), lb + " [legacy grid=B vs fold grid=24]");
        ++cases;
    }
    for (uint32_t cand_mode : {0u, 2u}) {  // 15) indexer_score_f4 (dense + pruned)
        for (auto [N, k] : nk) {
            const uint32_t T = N * k;
            auto pos = kv_group_positions(T, k, rng, 40, 150);
            auto sc = kv_build_iscore(T, N, 256, pos, cand_mode, 7000 + uint32_t(cases));
            const std::string lb = "indexer_score_f4 cm=" + std::to_string(cand_mode) + " N=" + std::to_string(N) +
                                   " k=" + std::to_string(k);
            kv_check_decomposed(be, sc, 0u, kv_token_items(T, by_k(k)), lb);
            if (N > 1) kv_check_fold_equiv(be, sc, kv_sf(k, 0, 0), lb);
            kv_check_v1_full(be, sc, N == 1, lb);
            ++cases;
        }
    }
    for (uint32_t nb : {1u, 7u, 40u}) {  // 16) indexer_pack_cand_k_f4
        auto sc = kv_build_pack_cand(1, 512, 300, nb, 8000 + nb);
        const std::string lb = "indexer_pack_cand_k_f4 nb=" + std::to_string(nb);
        kv_check_decomposed(be, sc, 0u, {KvItem{}}, lb);
        kv_check_v1_full(be, sc, true, lb);
        ++cases;
    }
    for (int f8 = 0; f8 <= 1; ++f8) {  // 17-18) idx_unpack_f4 / _f8 (plain, zero_base_dst, balanced 24-TPC)
        for (uint32_t ratio : {1u, 0x101u, 0x201u, 0x301u}) {
            auto sc = kv_build_idx_unpack(f8 != 0, 512, 3, 201, ratio, 9000 + ratio + uint32_t(f8));
            const std::string lb = std::string(f8 ? "idx_unpack_f4_f8" : "idx_unpack_f4") + " ratio=" + std::to_string(ratio);
            kv_check_decomposed(be, sc, 0u, {KvItem{}}, lb);
            kv_check_v1_full(be, sc, true, lb);
            ++cases;
        }
    }
    return cases;
}

// =============================== suite 2: fold addressing ===============================
inline int kv_suite_fold_addressing(KBackend& be) {
    int cases = 0;
    KvRng rng(4242);
    for (uint32_t K : {1u, 2u, 3u, 6u}) {
        for (uint32_t sb : {0u, 3u, 15u}) {
            for (uint32_t t0 : {0u, 48u, 64u}) {
                const uint32_t sf = kv_sf(K, sb, t0);
                const uint32_t T = 2u * K;                                   // 2 folded streams
                // >= 1 spare slot that must stay untouched; N >= T keeps the (unused) legacy k_per_slot = T / N path
                // udiv-free so the libtpcsim udiv_4step defect cannot perturb the sim backend.
                const uint32_t N = std::max(uint32_t(kv_fold_slot(sf, int(T) - 1)) + 2u, T + 1u);
                auto slot_of = [sf](int t) { return kv_fold_slot(sf, t); };
                const std::string tag = " K=" + std::to_string(K) + " sb=" + std::to_string(sb) + " t0=" + std::to_string(t0);
                auto pos = kv_group_positions(T, K, rng, 20, 120, t0);
                for (const char* v : {"f4", "swa", "h4_f4", "h4_swa"}) {
                    auto sc = kv_build_csa2(v, T, N, pos, 11000 + uint32_t(cases));
                    kv_check_decomposed(be, sc, sf, kv_token_items(T, slot_of), std::string("csa2_attn_") + v + tag);
                    ++cases;
                }
                for (const char* v : {"f4", "swa"}) {
                    for (uint32_t has_cmp : {1u, 2u}) {
                        auto sc = kv_build_pack(v, 2, T, N, pos, has_cmp, 12000 + uint32_t(cases));
                        kv_check_decomposed(be, sc, sf, kv_token_items(T, slot_of),
                                            std::string("mme_attn_pack_kv_") + v + " mode2 cmp=" + std::to_string(has_cmp) + tag);
                        ++cases;
                    }
                }
                {
                    auto sc = kv_build_iscore(T, N, 256, pos, (K & 1u) ? 0u : 2u, 13000 + uint32_t(cases));
                    kv_check_decomposed(be, sc, sf, kv_token_items(T, slot_of), "indexer_score_f4" + tag);
                    ++cases;
                }
                auto cpos = pos;
                cpos[0] = -1;  // masked token
                for (int f4 = 0; f4 <= 1; ++f4) {
                    for (int qmode = f4 ? 1 : 0; qmode <= 3; ++qmode) {
                        const int slot_mode = (qmode == 2) ? 1 : 0;
                        auto sc = kv_build_commit(f4 != 0, qmode, slot_mode, T, N, 16, 16, cpos, 14000 + uint32_t(cases));
                        kv_check_decomposed(be, sc, sf, kv_commit_items(cpos, slot_mode, slot_of),
                                            std::string(f4 ? "kv_commit_f4" : "kv_commit") + " q=" + std::to_string(qmode) + tag);
                        ++cases;
                    }
                }
                for (const char* v : {"", "f8", "swa", "f8_swa"}) {
                    const bool f8 = std::string(v).find("f8") != std::string::npos;
                    const bool swa = std::string(v).find("swa") != std::string::npos;
                    const int hilo = (f8 && t0 == 48u) ? 1 : 0;
                    auto sc = kv_build_norm_rope(v, T, N, 16, 16, swa ? 0 : 1, hilo, cpos, 15000 + uint32_t(cases));
                    kv_check_decomposed(be, sc, sf, kv_commit_items(cpos, 0, slot_of),
                                        std::string("kv_norm_rope_commit") + (*v ? "_" : "") + v + tag);
                    ++cases;
                }
                {
                    auto sc = kv_build_pack_cand(16, 512, 300, 9, 16000 + uint32_t(cases));
                    KvItem it;
                    it.slot = int(sb);
                    kv_check_decomposed(be, sc, sf, {it}, "indexer_pack_cand_k_f4" + tag);
                    ++cases;
                }
            }
        }
    }
    // mme_attn_pack_kv_{f4,swa} two-wave launches: FB128 (K=2, W=64, t0 = 0 / 64) and FB96 (K=3, W=48, t0 = 0 / 48)
    for (const char* v : {"f4", "swa"}) {
        for (auto [K, W] : std::vector<std::pair<uint32_t, uint32_t>>{{2u, 64u}, {3u, 48u}}) {
            const uint32_t sb = 3, N = sb + (2u * W) / K + 1u;
            auto pos_all = kv_group_positions(2u * W, K, rng, 20, 120);
            for (uint32_t w = 0; w < 2; ++w) {
                const uint32_t sf = kv_sf(K, sb, w * W);
                std::vector<int> pos(pos_all.begin() + w * W, pos_all.begin() + (w + 1) * W);
                auto sc = kv_build_pack(v, 2, W, N, pos, 1u, 17000 + uint32_t(cases));
                kv_check_decomposed(be, sc, sf, kv_token_items(W, [sf](int g) { return kv_fold_slot(sf, g); }),
                                    std::string("mme_attn_pack_kv_") + v + " W=" + std::to_string(W) + " wave " +
                                        std::to_string(w) + " (t0=" + std::to_string(w * W) + ")");
                ++cases;
            }
        }
    }
    // compressor / comp_rollback: fixed grid of 24 on 1 TPC and on 24 TPCs; B_act up to 64 (b = gid, gid + 24, gid + 48)
    for (uint32_t tpcs : {1u, 24u}) {
        for (auto [K, B_act] : std::vector<std::pair<uint32_t, uint32_t>>{{6u, 16u}, {3u, 32u}, {2u, 64u}, {1u, 5u}}) {
            for (uint32_t sb : {0u, 3u, 15u}) {
                const uint32_t sf = kv_sf(K, sb, 0), S = K * B_act, N = sb + B_act + 1u;
                auto pos = kv_group_positions(S, K, rng, 20, 120);
                auto sc = kv_build_compressor(S, N, pos, 24, tpcs, 18000 + uint32_t(cases));
                std::vector<KvItem> items;
                for (int b = 0; b < int(B_act); ++b) {
                    KvItem it;
                    it.t_begin = b * int(K);
                    it.t_count = int(K);
                    it.g_begin = b;
                    it.slot = int(sb) + b;
                    items.push_back(it);
                }
                const std::string tag = " K=" + std::to_string(K) + " B_act=" + std::to_string(B_act) + " sb=" +
                                        std::to_string(sb) + " tpcs=" + std::to_string(tpcs);
                kv_check_decomposed(be, sc, sf, items, "compressor" + tag);
                ++cases;
                auto rb = kv_build_rollback(B_act, K, N, 24, tpcs, 19000 + uint32_t(cases));
                kv_check_decomposed(be, rb, sf, items, "comp_rollback" + tag);
                ++cases;
            }
        }
    }
    // C1 tree (K = 6, B_act = 1): folded launch == legacy single-slot launch (both detect the tree pattern)
    {
        const std::vector<int> tpos = {40, 41, 42, 43, 41, 42};
        KvItem it;
        it.t_count = 6;
        it.slot = 7;
        for (int f4 = 0; f4 <= 1; ++f4) {
            for (int qmode : {1, 3}) {
                auto sc = kv_build_commit(f4 != 0, qmode, 0, 6, 9, 64, 0, tpos, 20000 + uint32_t(cases));
                kv_check_decomposed(be, sc, kv_sf(6, 7, 0), {it},
                                    std::string(f4 ? "kv_commit_f4" : "kv_commit") + " tree q=" + std::to_string(qmode));
                ++cases;
            }
        }
        for (const char* v : {"", "f8", "swa", "f8_swa"}) {
            auto sc = kv_build_norm_rope(v, 6, 9, 64, 0, 0, 0, tpos, 20100 + uint32_t(cases));
            kv_check_decomposed(be, sc, kv_sf(6, 7, 0), {it}, std::string("kv_norm_rope_commit") + (*v ? "_" : "") + v + " tree");
            ++cases;
        }
        auto sc = kv_build_compressor(6, 9, tpos, 24, 24, 20200);
        kv_check_decomposed(be, sc, kv_sf(6, 7, 0), {it}, "compressor tree");
        ++cases;
        auto si = kv_build_iscore(6, 9, 256, tpos, 0, 20300);
        kv_check_decomposed(be, si, kv_sf(6, 7, 0), {it}, "indexer_score_f4 tree");
        ++cases;
        for (const char* v : {"f4", "swa"}) {
            for (uint32_t has_cmp : {1u, 2u}) {
                auto sp = kv_build_pack(v, 2, 6, 9, tpos, has_cmp, 20400 + uint32_t(cases));
                KvItem pit;
                pit.t_count = 6;
                pit.g_count = 6;
                pit.slot = 7;
                const std::string lb = std::string("mme_attn_pack_kv_") + v + " tree cmp=" + std::to_string(has_cmp);
                kv_check_decomposed(be, sp, kv_sf(6, 7, 0), {pit}, lb);
                // Negative guard: prove is_tree genuinely shifted g >= 4 vs per-token non-tree launches
                if (kv_runnable(be, sp.kernel)) {
                    KImage tree_out = sp.img, nt_out = sp.img;
                    {
                        auto ex = be.open(sp.img);
                        kv_launch(be, *ex, false, sp.kernel, sp.args, nullptr, sp.srfs(kv_sf(6, 7, 0)), sp.grid(nullptr), 24);
                        ex->fetch(tree_out);
                    }
                    {
                        auto ex = be.open(sp.img);
                        for (const auto& tk : kv_token_items(6, [](int) { return 7; }))
                            kv_launch(be, *ex, false, sp.kernel, sp.args, &tk, sp.ref_srfs(tk), sp.grid(&tk), 24);
                        ex->fetch(nt_out);
                    }
                    const int r = sp.outs[0];
                    if (std::memcmp(tree_out.regions[size_t(r)].data(), nt_out.regions[size_t(r)].data(),
                                    tree_out.regions[size_t(r)].payload) == 0) {
                        throw std::runtime_error(lb + ": is_tree did not activate (output matches non-tree)");
                    }
                    ++be.checks;
                }
                ++cases;
            }
        }
    }
    // Anti-false-tree guard for mme_attn_pack_kv_{f4,swa}: mode 2, G = 6 with colliding pos (pos[1]==pos[4]==pos[0]+1)
    // across K in {1, 2, 3} (multi-slot t0 = 0) and K = 6, t0 = 64 (cross-slot wave 1) must NEVER activate is_tree.
    {
        struct PackNoTreeCase {
            uint32_t K, sb, t0, N;
            std::vector<int> pos;
        };
        const std::vector<PackNoTreeCase> ntc = {
            {0u, 3u, 1u, 6u,  {40, 41, 42, 43, 41, 42}},
            {1u, 3u, 0u, 10u, {40, 41, 42, 40, 41, 42}},
            {2u, 3u, 0u, 8u,  {40, 41, 40, 41, 41, 42}},
            {3u, 3u, 0u, 7u,  {40, 41, 42, 40, 41, 42}},
            {6u, 2u, 64u, 15u, {40, 41, 39, 40, 41, 42}},
        };
        for (const char* v : {"f4", "swa"}) {
            for (const auto& c : ntc) {
                const uint32_t sf = kv_sf(c.K, c.sb, c.t0);
                for (uint32_t has_cmp : {1u, 2u}) {
                    auto sc = kv_build_pack(v, 2, 6, c.N, c.pos, has_cmp, 21000 + uint32_t(cases));
                    kv_check_decomposed(be, sc, sf, kv_token_items(6, [sf](int g) { return kv_fold_slot(sf, g); }),
                                        std::string("mme_attn_pack_kv_") + v + " anti-tree K=" + std::to_string(c.K) +
                                            " t0=" + std::to_string(c.t0) + " cmp=" + std::to_string(has_cmp));
                    ++cases;
                }
            }
        }
    }
    // mme_attn_pack_kv_{f4,swa}: mode 0 with sb > 0 + single-slot modes (3, -1, -12, -13, >=4 incl. has_cmp=3 fast path)
    {
        const uint32_t sb = 5, N = 9;
        for (const char* v : {"f4", "swa"}) {
            // mode == 0 with sb = 5 (both K = 6 and K = 0 constant-slot encoding resolve src_b = sb + g)
            auto m0pos = kv_group_positions(18, 6, rng, 20, 60);
            std::vector<KvItem> m0items;
            for (int g = 0; g < 3; ++g) {
                KvItem it;
                it.t_begin = 6 * g;
                it.t_count = 6;
                it.g_begin = g;
                it.slot = int(sb) + g;
                m0items.push_back(it);
            }
            for (uint32_t sf : {kv_sf(6, sb, 0), kv_sf(0, sb, 1)}) {
                auto sc = kv_build_pack(v, 0, 3, N, m0pos, 1u, 21500 + uint32_t(cases));
                kv_check_decomposed(be, sc, sf, m0items,
                                    std::string("mme_attn_pack_kv_") + v + " mode0 sb=5 K=" + std::to_string(sf & 0xffu));
                ++cases;
            }
            // single-slot modes with sb = 5 using K = 0 constant-slot encoding sf = kv_sf(0, sb, 1)
            struct SingleModeCase {
                int mode;
                uint32_t G, N_kv, has_cmp, T_ci;
                std::vector<int> pos;
                const char* name;
            };
            const std::vector<SingleModeCase> smc = {
                {3,   1u, 264u, 1u, 1u, {40},         "mode3"},
                {-1,  1u, 32u,  1u, 1u, {40},         "mode-1"},
                {-12, 1u, 48u,  1u, 1u, {40},         "mode-12"},
                {-13, 3u, 136u, 1u, 3u, {40, 41, 42}, "mode-13"},
                {6,   2u, 136u, 1u, 4u, {40},         "mode6_cmp1"},
                {6,   2u, 64u,  3u, 4u, {40},         "mode6_cmp3_64"},
                {6,   2u, 512u, 3u, 4u, {40},         "mode6_cmp3_512"},
            };
            KvItem sit;
            sit.slot = int(sb);
            for (const auto& c : smc) {
                auto sc = kv_build_pack_single(v, c.mode, c.G, c.N_kv, N, c.has_cmp, c.pos, c.T_ci, 21600 + uint32_t(cases));
                kv_check_decomposed(be, sc, kv_sf(0, sb, 1), {sit},
                                    std::string("mme_attn_pack_kv_") + v + " " + c.name + " sb=5");
                ++cases;
            }
            // linear_win = 1 with sb = 5: 1-slot linear scratch win_kv must read slot 0 while cmp_kv reads slot sb=5
            for (const auto& c : std::vector<SingleModeCase>{
                     {3, 1u, 264u, 1u, 1u, {10}, "mode3_linear_win"},
                     {6, 2u, 136u, 1u, 4u, {10}, "mode6_linear_win"},
                 }) {
                auto sc = kv_build_pack_single(v, c.mode, c.G, c.N_kv, N, c.has_cmp, c.pos, c.T_ci, 21700 + uint32_t(cases),
                                               /*linear_win=*/true);
                kv_check_decomposed(be, sc, kv_sf(0, sb, 1), {sit},
                                    std::string("mme_attn_pack_kv_") + v + " " + c.name + " sb=5");
                ++cases;
            }
        }
    }
    // Anti-false-tree guard for all 7 tree_ok kernels + compressor: T = 6, K = 6, t0 = 64 cross-slot colliding pos
    // (t = 0,1 -> slot 12; t = 2..5 -> slot 13; pos[1] == pos[4] == pos[0] + 1 must NOT trigger is_tree).
    {
        const uint32_t sf = kv_sf(6, 2, 64), N = 15;
        const std::vector<int> cpos = {40, 41, 39, 40, 41, 42};
        auto slot_of = [sf](int t) { return kv_fold_slot(sf, t); };
        for (int f4 = 1; f4 >= 0; --f4) {
            for (int qmode = f4 ? 1 : 0; qmode <= 3; ++qmode) {
                const int slot_mode = (qmode == 2) ? 1 : 0;
                auto sc = kv_build_commit(f4 != 0, qmode, slot_mode, 6, N, 64, 0, cpos, 22000 + uint32_t(cases));
                kv_check_decomposed(be, sc, sf, kv_commit_items(cpos, slot_mode, slot_of),
                                    std::string(f4 ? "kv_commit_f4" : "kv_commit") + " anti-tree t0=64 q=" +
                                        std::to_string(qmode));
                ++cases;
            }
        }
        for (const char* v : {"", "f8", "swa", "f8_swa"}) {
            auto sc = kv_build_norm_rope(v, 6, N, 64, 0, 0, 0, cpos, 22100 + uint32_t(cases));
            kv_check_decomposed(be, sc, sf, kv_commit_items(cpos, 0, slot_of),
                                std::string("kv_norm_rope_commit") + (*v ? "_" : "") + v + " anti-tree t0=64");
            ++cases;
        }
        {
            auto si = kv_build_iscore(6, N, 256, cpos, 0, 22200);
            kv_check_decomposed(be, si, sf, kv_token_items(6, slot_of), "indexer_score_f4 anti-tree t0=64");
            ++cases;
        }
        // Phase 4B W1.4 (#1): same-slot K-token shared MXFP4 read/unpack exhaustive edge-case matrix!
        // Covers: (a) cross-64-key boundary different clen[ki] with 0x66 canary intact;
        //         (b) mixed active & inactive (pos=-6) tokens in same slot + all-inactive slot;
        //         (c) mixed pruned/unpruned within same slot (cand_mode=2);
        //         (d) K in {2, 3, 6} + single-slot T=12 (slot_fold=0, N=1);
        //         (e) ratio=2 crossing 64-key boundary.
        {
            // (a) K=6, B=2, T=12 crossing 64-key boundary (clen = 61..66 -> v_end = 1..2; canary past v_end[0]=1!)
            const std::vector<int> bnd_pos = {60, 61, 62, 63, 64, 65, 125, 126, 127, 128, 129, 130};
            auto s_bnd = kv_build_iscore(12, 6, 256, bnd_pos, 0, 24001);
            auto sl_k6_sb2 = [](int t) { return 2 + t / 6; };
            kv_check_decomposed(be, s_bnd, kv_sf(6, 2, 0), kv_token_items(12, sl_k6_sb2),
                                "4B-W1.4 indexer_score_f4 K=6 cross-64-key boundary canary");
            ++cases;

            // (b) K=6, B=2, T=12 mixed active/inactive (slot 0: alternating -6; slot 1: all -6 inactive!)
            const std::vector<int> mix_act = {62, -6, 64, -6, 66, -6, -6, -6, -6, -6, -6, -6};
            auto s_act = kv_build_iscore(12, 4, 256, mix_act, 0, 24002);
            auto sl_k6_sb0 = [](int t) { return t / 6; };
            kv_check_decomposed(be, s_act, kv_sf(6, 0, 0), kv_token_items(12, sl_k6_sb0),
                                "4B-W1.4 indexer_score_f4 K=6 mixed active/inactive + all-inactive slot");
            ++cases;

            // (c) K=6, B=2, T=12 mixed pruned/unpruned within same slot (odd tokens pruned, even unpruned)
            auto s_mpr = kv_build_iscore(12, 4, 256, bnd_pos, 2, 24003);
            kv_check_decomposed(be, s_mpr, kv_sf(6, 1, 0),
                                kv_token_items(12, [](int t) { return 1 + t / 6; }),
                                "4B-W1.4 indexer_score_f4 K=6 mixed pruned/unpruned fallback");
            ++cases;

            // (d1) K=3 (FB96 shape), B=4, T=12 crossing 64-key boundary + inactive token
            const std::vector<int> k3_pos = {62, 63, 64, -6, 65, 66, 126, 127, 128, 30, 31, 32};
            auto s_k3 = kv_build_iscore(12, 8, 256, k3_pos, 0, 24004);
            kv_check_decomposed(be, s_k3, kv_sf(3, 2, 0),
                                kv_token_items(12, [](int t) { return 2 + t / 3; }),
                                "4B-W1.4 indexer_score_f4 K=3 cross-64-key + inactive");
            ++cases;

            // (d2) K=2 (FB128 shape), B=4, T=8 crossing 64-key boundary + inactive
            const std::vector<int> k2_pos = {63, 64, 127, 128, -6, 70, 62, 63};
            auto s_k2 = kv_build_iscore(8, 8, 256, k2_pos, 0, 24005);
            kv_check_decomposed(be, s_k2, kv_sf(2, 3, 0),
                                kv_token_items(8, [](int t) { return 3 + t / 2; }),
                                "4B-W1.4 indexer_score_f4 K=2 cross-64-key + inactive");
            ++cases;

            // (d3) Single-slot T=12 (B1_t12, slot_fold=0, N=1) crossing 64-key boundary
            const std::vector<int> t12_pos = {58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69};
            auto s_t12 = kv_build_iscore(12, 1, 256, t12_pos, 0, 24006);
            kv_check_decomposed(be, s_t12, 0u, kv_token_items(12, [](int) { return 0; }),
                                "4B-W1.4 indexer_score_f4 single-slot T=12 cross-64-key");
            ++cases;

            // (e) ratio=2 with K=6 crossing 64-key boundary (pos=124..129 -> clen=62,63,63,64,64,65)
            const std::vector<int> r2_pos = {124, 125, 126, 127, 128, 129, 252, 253, 254, 255, 256, 257};
            auto s_r2 = kv_build_iscore(12, 4, 256, r2_pos, 0, 24007);
            s_r2.srfs = [](uint32_t sf_in) { return std::vector<uint32_t>{2u, 0u, 0u, sf_in}; };
            s_r2.ref_srfs = [](const KvItem&) { return std::vector<uint32_t>{2u, 0u, 0u, 0u}; };
            kv_check_decomposed(be, s_r2, kv_sf(6, 1, 0),
                                kv_token_items(12, [](int t) { return 1 + t / 6; }),
                                "4B-W1.4 indexer_score_f4 ratio=2 K=6 cross-64-key");
            ++cases;

            // (f) is_tree guard (T=6, pos={70,71,72,73,71,72}, ratio=1 & ratio=2): MUST fall back from K_grp=6 to
            //     per-token tree path and mask branch-A hole [skip_lo, skip_hi) to -1.0e30f!
            const std::vector<int> tr_pos = {70, 71, 72, 73, 71, 72};
            for (uint32_t rat : {1u, 2u}) {
                auto s_tr = kv_build_iscore(6, 4, 256, tr_pos, 0, 24008 + rat);
                s_tr.srfs = [rat](uint32_t sf_in) { return std::vector<uint32_t>{rat, 0u, 0u, sf_in}; };
                s_tr.ref_srfs = [rat](const KvItem&) { return std::vector<uint32_t>{rat, 0u, 0u, 0u}; };
                KvItem pit;
                pit.t_begin = 0;
                pit.t_count = 6;
                pit.slot = 2;
                const std::string lb = "4B-W1.4 indexer_score_f4 is_tree ratio=" + std::to_string(rat);
                kv_check_decomposed(be, s_tr, kv_sf(6, 2, 0), {pit}, lb);
                if (kv_runnable(be, s_tr.kernel)) {
                    KImage tout = s_tr.img;
                    auto ex = be.open(s_tr.img);
                    kv_launch(be, *ex, false, s_tr.kernel, s_tr.args, nullptr, s_tr.srfs(kv_sf(6, 2, 0)),
                              s_tr.grid(nullptr), 24);
                    ex->fetch(tout);
                    const auto* sp = tout.regions[size_t(s_tr.outs[0])].ptr<float>();
                    const int skip_lo = (rat == 1u) ? 71 : 35;
                    const int skip_hi = (rat == 1u) ? 74 : 37;
                    for (int t = 4; t < 6; ++t) {
                        for (int j = skip_lo; j < skip_hi; ++j) {
                            if (sp[size_t(t) * 256u + size_t(j)] != -1.0e30f) {
                                throw std::runtime_error(lb + ": branch-A hole not masked to -1e30");
                            }
                        }
                        const int valid_j = (rat == 1u) ? 70 : 34;
                        if (sp[size_t(t) * 256u + size_t(valid_j)] == -1.0e30f) {
                            throw std::runtime_error(lb + ": valid pre-branch key erroneously masked");
                        }
                    }
                    ++be.checks;
                }
                ++cases;
            }
        }
        {
            // compressor decode with S = 6, K = 6, t0 = 64: pos[1]==pos[4]==pos[0]+1, t=2 masked -> must stay non-tree
            const std::vector<int> cmp_pos = {40, 41, -1, 40, 41, 42};
            auto sc = kv_build_compressor(6, 8, cmp_pos, 24, 24, 22300);
            std::vector<KvItem> items;
            for (int t = 0; t < 6; ++t) {
                KvItem it;
                it.t_begin = t;
                it.t_count = 1;
                it.slot = 3;
                items.push_back(it);
            }
            kv_check_decomposed(be, sc, kv_sf(6, 3, 64), items, "compressor anti-tree t0=64");
            ++cases;
        }
    }
    // compressor is_prefill = 1 odd trailing token with sb > 0 (must write kv_state/sc_state slot sb, not slot 0)
    for (uint32_t tpcs : {1u, 24u}) {
        for (uint32_t S : {1u, 7u}) {
            const uint32_t sb = 5, N = 8;
            auto sc = kv_build_compressor_prefill(S, N, tpcs, 23000 + uint32_t(cases));
            KvItem it;
            it.slot = int(sb);
            kv_check_decomposed(be, sc, kv_sf(0, sb, 1), {it},
                                "compressor prefill odd S=" + std::to_string(S) + " sb=5 tpcs=" + std::to_string(tpcs));
            ++cases;
        }
    }
    // K = 0 constant-slot (T > N, non-{1,2,3,6} ratio -> proves 0 dead udiv) on kv_commit{,_f4} & 4x kv_norm_rope_commit*,
    // plus K = 0 fail-closed no-op (0 div-by-zero, outputs untouched) on comp_rollback & compressor decode.
    {
        const uint32_t sf0 = kv_sf(0, 5, 1), T = 10, N = 7;
        std::vector<int> k0pos(T);
        for (uint32_t t = 0; t < T; ++t) k0pos[t] = 20 + int(t);
        auto slot5 = [](int) { return 5; };
        for (int f4 = 1; f4 >= 0; --f4) {
            auto sc = kv_build_commit(f4 != 0, 1, 0, T, N, 64, 0, k0pos, 23100 + uint32_t(cases));
            kv_check_decomposed(be, sc, sf0, kv_commit_items(k0pos, 0, slot5),
                                std::string(f4 ? "kv_commit_f4" : "kv_commit") + " K=0 const-slot T=10 N=7");
            ++cases;
        }
        for (const char* v : {"", "f8", "swa", "f8_swa"}) {
            auto sc = kv_build_norm_rope(v, T, N, 64, 0, 0, 0, k0pos, 23200 + uint32_t(cases));
            kv_check_decomposed(be, sc, sf0, kv_commit_items(k0pos, 0, slot5),
                                std::string("kv_norm_rope_commit") + (*v ? "_" : "") + v + " K=0 const-slot T=10 N=7");
            ++cases;
        }
        {
            auto rb = kv_build_rollback(4, 6, 8, 24, 24, 23300);
            kv_check_decomposed(be, rb, kv_sf(0, 3, 1), {}, "comp_rollback K=0 fail-closed noop");
            ++cases;
            auto cmp = kv_build_compressor(6, 8, {40, 41, 42, 43, 44, 45}, 24, 24, 23301);
            kv_check_decomposed(be, cmp, kv_sf(0, 3, 1), {}, "compressor decode K=0 fail-closed noop");
            ++cases;
        }
        // K = 0 constant-slot T = 10 > N = 7 (0 dead udiv) + is_prefill = 1 pin-sb (K = 6 & K = 0) on all 4 csa2_attn_*
        for (const char* v : {"f4", "swa", "h4_f4", "h4_swa"}) {
            auto sc0 = kv_build_csa2(v, T, N, k0pos, 23400 + uint32_t(cases));
            kv_check_decomposed(be, sc0, sf0, kv_token_items(T, slot5),
                                std::string("csa2_attn_") + v + " K=0 const-slot T=10 N=7");
            ++cases;
            for (uint32_t pfsf : {kv_sf(6, 5, 0), kv_sf(0, 5, 1)}) {
                auto spf = kv_build_csa2_prefill(v, 12, 9, 20, 23500 + uint32_t(cases));
                KvItem pit;
                pit.slot = 5;
                kv_check_decomposed(be, spf, pfsf, {pit},
                                    std::string("csa2_attn_") + v + " prefill pin-sb K=" + std::to_string(pfsf & 0xffu));
                ++cases;
            }
        }
        // compressor anti-false-tree when S = 7 (B_act = 7/6 = 1, K = 6, t0 = 0, S != 6 must stay non-tree)
        {
            const std::vector<int> s7pos = {40, 41, -1, 40, 41, 42, 43};
            auto sc = kv_build_compressor(7, 8, s7pos, 24, 24, 23600);
            std::vector<KvItem> items;
            for (int t = 0; t < 6; ++t) {
                KvItem it;
                it.t_begin = t;
                it.t_count = 1;
                it.slot = 3;
                items.push_back(it);
            }
            kv_check_decomposed(be, sc, kv_sf(6, 3, 0), items, "compressor anti-tree S=7 K=6");
            ++cases;
        }
        // compressor & comp_rollback fold == 1 with grid = 32 > 24 (gid >= 24 must exit without duplicating b = 24..27)
        for (uint32_t tpcs : {1u, 24u}) {
            const uint32_t K = 2, B_act = 28, sb = 3, N_st = sb + B_act + 1u;
            std::vector<int> pos32(K * B_act);
            for (uint32_t b = 0; b < B_act; ++b) {
                pos32[b * 2] = 41 + int(b & 1u) * 2;  // odd first -> reads initial kv_state; even second -> overwrites kv_state!
                pos32[b * 2 + 1] = pos32[b * 2] + 1;
            }
            std::vector<KvItem> items;
            for (int b = 0; b < int(B_act); ++b) {
                KvItem it;
                it.t_begin = b * int(K);
                it.t_count = int(K);
                it.g_begin = b;
                it.slot = int(sb) + b;
                items.push_back(it);
            }
            auto cmp32 = kv_build_compressor(K * B_act, N_st, pos32, 32, tpcs, 23700 + tpcs);
            kv_check_decomposed(be, cmp32, kv_sf(K, sb, 0), items,
                                "compressor fold grid=32>24 tpcs=" + std::to_string(tpcs));
            ++cases;
            auto rb32 = kv_build_rollback(B_act, K, N_st, 32, tpcs, 23750 + tpcs);
            kv_check_decomposed(be, rb32, kv_sf(K, sb, 0), items,
                                "comp_rollback fold grid=32>24 tpcs=" + std::to_string(tpcs));
            ++cases;
        }
    }
    return cases;
}

// =============================== suite 3: paged idx_k ===============================
// 544 KiB unified frame: [0, 512 KiB) = 8192 rows x 64 B MXFP4 data, [512 KiB, 544 KiB) = 8192 x 4 B UE8M0 scales.
constexpr uint64_t kKvFrameB = 557056, kKvFrameScOff = 524288;
constexpr uint32_t kKvPtStride = 192;  // ints per page-table column (768 B)

struct KvPagePool {
    int frames = -1;
    int pt = -1;
    uint32_t P = 0, N = 0;
    KSpec pt_spec;
};

inline KvPagePool kv_make_pool(KImage& m, uint32_t P, uint32_t N, KvRng& rng) {
    KvPagePool pool;
    pool.P = P;
    pool.N = N;
    pool.frames = m.add_bytes(size_t(kKvFrameB) * P, true);
    auto& fr = m.regions[size_t(pool.frames)];
    for (uint32_t f = 0; f < P; ++f) {
        uint8_t* base = fr.data() + f * kKvFrameB;
        for (uint64_t i = 0; i < kKvFrameScOff; i += 4) {
            const uint32_t w = rng.g();
            std::memcpy(base + i, &w, 4);
        }
        for (uint64_t i = kKvFrameScOff; i < kKvFrameB; ++i) base[i] = uint8_t(118u + rng.g() % 13u);
    }
    pool.pt_spec = KSpec{KDt::I32, 2, {129, N, 1, 1, 1}, {1, kKvPtStride, 0, 0, 0}};
    pool.pt = m.add_bytes(size_t(kKvPtStride) * N * 4u, false);
    auto* pt = kv_i32(m, pool.pt);
    for (uint32_t i = 0; i < kKvPtStride * N; ++i) pt[i] = -1;
    return pool;
}
inline void kv_pt_set(KImage& m, const KvPagePool& p, uint32_t slot, uint32_t page, int frame) {
    kv_i32(m, p.pt)[slot * kKvPtStride + page] = frame;
}
inline int kv_pt_get(KImage& m, const KvPagePool& p, uint32_t slot, uint32_t page) {
    return kv_i32(m, p.pt)[slot * kKvPtStride + page];
}
inline KSpec kv_pool_ik(const KvPagePool& p) {  // u8 [256, 2048, P] (4 keys per row)
    return KSpec{KDt::U8, 3, {256, 2048, p.P, 1, 1}, {1, 256, uint32_t(kKvFrameB), 0, 0}};
}
inline KSpec kv_pool_is(const KvPagePool& p) {  // u8 [16, 2048, P] at +524288
    KSpec s{KDt::U8, 3, {16, 2048, p.P, 1, 1}, {1, 16, uint32_t(kKvFrameB), 0, 0}};
    s.va_offset = kKvFrameScOff;
    return s;
}
inline KSpec kv_pool_cd(const KvPagePool& p) {  // u8 [64, 8192, P] (1 key per row)
    return KSpec{KDt::U8, 3, {64, 8192, p.P, 1, 1}, {1, 64, uint32_t(kKvFrameB), 0, 0}};
}
inline KSpec kv_pool_cs(const KvPagePool& p) {  // u8 [4, 8192, P] at +524288
    KSpec s{KDt::U8, 3, {4, 8192, p.P, 1, 1}, {1, 4, uint32_t(kKvFrameB), 0, 0}};
    s.va_offset = kKvFrameScOff;
    return s;
}
// gather logical rows [0, rows) of `slot` into linear [64 x rows] data / [4 x rows] sc (unmapped pages untouched)
inline void kv_pool_gather(KImage& m, const KvPagePool& p, uint32_t slot, uint32_t rows, uint8_t* lin_d, uint8_t* lin_s) {
    const uint8_t* fr = m.regions[size_t(p.frames)].data();
    for (uint32_t r = 0; r < rows; ++r) {
        const int f = kv_pt_get(m, p, slot, r >> 13);
        if (f < 0) continue;
        const uint64_t base = uint64_t(f) * kKvFrameB;
        std::memcpy(lin_d + uint64_t(r) * 64, fr + base + uint64_t(r & 8191u) * 64, 64);
        std::memcpy(lin_s + uint64_t(r) * 4, fr + base + kKvFrameScOff + uint64_t(r & 8191u) * 4, 4);
    }
}

inline int kv_suite_paged_idx(KBackend& be) {
    int checks = 0;
    KvRng rng(0x544);
    constexpr uint32_t P = 6, N = 3, ROWS = 8192 * 2 + 64;  // 3 logical pages per slot (third partially used)
    // shuffled page tables: slot 0 -> {4, 1, 5}; slot 1 -> {0, 3, -1}; slot 2 -> {2, -1, -1}  (-1 = poisoned / unmapped)
    const int map[N][3] = {{4, 1, 5}, {0, 3, -1}, {2, -1, -1}};
    auto build_pool = [&](KImage& m) {
        auto pool = kv_make_pool(m, P, N, rng);
        for (uint32_t s = 0; s < N; ++s)
            for (uint32_t pg = 0; pg < 3; ++pg) kv_pt_set(m, pool, s, pg, map[s][pg]);
        return pool;
    };
    const float neg = -1.0e30f;

    // 1) indexer_score_f4: dense vectors 127 (page 0) / 128 (page 1) and pruned blocks on both sides of the boundary
    const std::string ks = "dsv41_indexer_score_f4_gaudi2";
    if (kv_runnable(be, ks)) {
        for (uint32_t cand_mode : {0u, 2u}) {
            KImage m;
            auto pool = build_pool(m);
            constexpr uint32_t T = 3, MAXC = ROWS;
            KSpec siq{KDt::BF16, 3, {128, 32, T, 1, 1}};
            KSpec siw{KDt::F32, 2, {32, T, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
            KSpec scb{KDt::I32, 2, {2048, T, 1, 1, 1}};
            KSpec scc{KDt::I32, 2, {64, T, 1, 1, 1}};
            KSpec ssc{KDt::F32, 2, {MAXC, T, 1, 1, 1}};
            const int riq = m.add(siq, false), riw = m.add(siw, false), rpos = m.add(spos, false);
            const int rcb = m.add(scb, false), rcc = m.add(scc, false), rsc = m.add(ssc, true, 0x66);
            kv_fill_bf16(m, riq, rng);
            kv_fill_f32(m, riw, rng);
            const int blks[4] = {3, 1022, 1023, 1024};  // keys 24..31, 8176..8199 (block 1024 = first block of page 1)
            for (uint32_t t = 0; t < T; ++t) {
                kv_i32(m, rpos)[t] = 8199;  // clen = 8200
                kv_i32(m, rcc)[t * 64] = (cand_mode == 2) ? 4 : -1;
                for (int i = 0; i < 2048; ++i) kv_i32(m, rcb)[t * 2048 + uint32_t(i)] = (i < 4) ? blks[i] : 0;
            }
            const uint32_t cm = (cand_mode == 2) ? 2u : (8128u << 2);  // dense j_start = 8128
            std::vector<KvArg> args = {{riq, siq, KvRole::Tok, 2},
                                       {pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                       {riw, siw, KvRole::Tok, 1},
                                       {rpos, spos, KvRole::Tok, 0},
                                       {rcb, scb, KvRole::Tok, 1},
                                       {rcc, scc, KvRole::Tok, 1},
                                       {rsc, ssc, KvRole::Tok, 1},
                                       {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, ks, args, nullptr, {1u, 0u, cm, kv_sf(1, 0, 0)}, 24 * T, 24);  // token t -> slot t
                ex->fetch(paged);
            }
            KImage ref = m;
            KSpec lin_d{KDt::U8, 3, {256, ROWS / 4, 1, 1, 1}};
            KSpec lin_s{KDt::U8, 3, {16, ROWS / 4, 1, 1, 1}};
            for (uint32_t t = 0; t < T; ++t) {
                KImage rimg = ref;
                const int rld = rimg.add(lin_d, false), rls = rimg.add(lin_s, false);
                kv_pool_gather(rimg, pool, t, ROWS, rimg.regions[size_t(rld)].data(), rimg.regions[size_t(rls)].data());
                std::vector<KvArg> ra = args;
                ra[1] = {rld, lin_d, KvRole::Shared, 0};
                ra[2] = {rls, lin_s, KvRole::Shared, 0};
                ra[8] = kv_pt_dummy(rimg);
                KvItem it;
                it.t_begin = int(t);
                auto ex = be.open(rimg);
                kv_launch(be, *ex, false, ks, ra, &it, {1u, 0u, cm, 0u}, 24, 24);
                ex->fetch(rimg);
                ref.regions[size_t(rsc)] = rimg.regions[size_t(rsc)];
            }
            auto* sp = paged.regions[size_t(rsc)].ptr<float>();
            auto* sr = ref.regions[size_t(rsc)].ptr<float>();
            int pois = 0;
            for (uint32_t t = 0; t < T; ++t) {
                if (cand_mode == 0) {
                    for (uint32_t j = 8128; j < 8256; ++j) {  // written dense vectors
                        if (kv_pt_get(m, pool, t, j >> 13) >= 0) continue;
                        const size_t i = size_t(t) * MAXC + j;
                        if (sp[i] != neg) throw std::runtime_error("paged indexer_score_f4: poisoned dense key != -1e30");
                        sr[i] = neg;
                        ++pois;
                    }
                } else if (kv_pt_get(m, pool, t, 1) < 0) {
                    for (uint32_t lane = 24; lane < 32; ++lane) {  // block 1024 (page 1) -> lanes 24..31 of vector 0
                        const size_t i = size_t(t) * MAXC + lane;
                        if (sp[i] != neg) throw std::runtime_error("paged indexer_score_f4: poisoned block != -1e30");
                        sr[i] = neg;
                        ++pois;
                    }
                }
            }
            kv_expect_equal(paged, ref, {rsc}, "paged indexer_score_f4 cm=" + std::to_string(cand_mode));
            if (pois == 0) throw std::runtime_error("paged indexer_score_f4: poison scenario not exercised");
            ++checks;
            ++be.checks;
        }

        // 1b) Phase 4B W1.4 (#1): K_grp in {2, 3, 6} fast path on paged idx_pt crossing page 0 -> page 1 (8192),
        //     with poisoned pg_b < 0 (slot 2 page 1 == -1), cross-64-key different clen[ki] canary, and inactive pos=-6!
        for (uint32_t K : {2u, 3u, 6u}) {
            KImage m;
            auto pool = build_pool(m);
            const uint32_t T = N * K, MAXC = ROWS;
            KSpec siq{KDt::BF16, 3, {128, 32, T, 1, 1}};
            KSpec siw{KDt::F32, 2, {32, T, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
            KSpec scb{KDt::I32, 2, {2048, T, 1, 1, 1}};
            KSpec scc{KDt::I32, 2, {64, T, 1, 1, 1}};
            KSpec ssc{KDt::F32, 2, {MAXC, T, 1, 1, 1}};
            const int riq = m.add(siq, false), riw = m.add(siw, false), rpos = m.add(spos, false);
            const int rcb = m.add(scb, false), rcc = m.add(scc, false), rsc = m.add(ssc, true, 0x66);
            kv_fill_bf16(m, riq, rng);
            kv_fill_f32(m, riw, rng);
            for (uint32_t s = 0; s < N; ++s) {
                for (uint32_t ki = 0; ki < K; ++ki) {
                    const uint32_t t = s * K + ki;
                    // ki==0 -> clen=8191 (v_end=128: page 0 only; vector 128 stays 0x66 canary!)
                    // ki>0  -> clen=8193+2*ki (v_end=129: crosses into page 1; slot 2 page 1 is poisoned -1!)
                    // slot 1 last token -> pos=-6 (inactive: full row stays 0x66 canary!)
                    const int pos_v = (s == 1u && ki + 1u == K) ? -6 : (8190 + int(ki) * 2);
                    kv_i32(m, rpos)[t] = pos_v;
                    kv_i32(m, rcc)[t * 64] = -1;
                    for (int i = 0; i < 2048; ++i) kv_i32(m, rcb)[t * 2048 + uint32_t(i)] = 0;
                }
            }
            const uint32_t cm = 8128u << 2;  // j_start = 8128 (v_beg = 127)
            std::vector<KvArg> args = {{riq, siq, KvRole::Tok, 2},
                                       {pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                       {riw, siw, KvRole::Tok, 1},
                                       {rpos, spos, KvRole::Tok, 0},
                                       {rcb, scb, KvRole::Tok, 1},
                                       {rcc, scc, KvRole::Tok, 1},
                                       {rsc, ssc, KvRole::Tok, 1},
                                       {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, ks, args, nullptr, {1u, 0u, cm, kv_sf(K, 0, 0)}, 24u * T, 24);
                ex->fetch(paged);
            }
            KImage ref = m;
            KSpec lin_d{KDt::U8, 3, {256, ROWS / 4, 1, 1, 1}};
            KSpec lin_s{KDt::U8, 3, {16, ROWS / 4, 1, 1, 1}};
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t / K;
                if (kv_i32(m, rpos)[t] < 0) continue;  // inactive token keeps 0x66 canary untouched
                KImage rimg = ref;
                const int rld = rimg.add(lin_d, false), rls = rimg.add(lin_s, false);
                kv_pool_gather(rimg, pool, s, ROWS, rimg.regions[size_t(rld)].data(), rimg.regions[size_t(rls)].data());
                std::vector<KvArg> ra = args;
                ra[1] = {rld, lin_d, KvRole::Shared, 0};
                ra[2] = {rls, lin_s, KvRole::Shared, 0};
                ra[8] = kv_pt_dummy(rimg);
                KvItem it;
                it.t_begin = int(t);
                auto ex = be.open(rimg);
                kv_launch(be, *ex, false, ks, ra, &it, {1u, 0u, cm, 0u}, 24, 24);
                ex->fetch(rimg);
                ref.regions[size_t(rsc)] = rimg.regions[size_t(rsc)];
            }
            auto* sp = paged.regions[size_t(rsc)].ptr<float>();
            auto* sr = ref.regions[size_t(rsc)].ptr<float>();
            int pois = 0;
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t / K;
                const int clen_t = kv_i32(m, rpos)[t] + 1;
                if (clen_t <= 0) continue;
                const uint32_t ve = uint32_t((clen_t + 63) >> 6);
                for (uint32_t v = 127u; v < ve; ++v) {
                    const uint32_t j0 = v << 6;
                    if (kv_pt_get(m, pool, s, j0 >> 13) >= 0) continue;
                    for (uint32_t j = j0; j < j0 + 64u; ++j) {
                        const size_t i = size_t(t) * MAXC + j;
                        if (sp[i] != neg) throw std::runtime_error("paged K_grp indexer_score_f4: poisoned key != -1e30");
                        sr[i] = neg;
                        ++pois;
                    }
                }
            }
            kv_expect_equal(paged, ref, {rsc}, "paged K_grp=" + std::to_string(K) + " indexer_score_f4");
            if (pois == 0) throw std::runtime_error("paged K_grp indexer_score_f4: poison scenario not exercised");
            ++checks;
            ++be.checks;
        }

        // 1c) Phase 4B W1.4 (#1): K_grp=6 paged stream_seg=1 (seg=1, k_seg=65536, wrap_sc=1) + pg_b<0 + canary!
        {
            KImage m;
            auto pool = build_pool(m);
            // Map page 8 (rows 65536..73727): slot 0 -> frame 4, slot 1 -> frame 0, slot 2 -> -1 (poisoned!)
            kv_pt_set(m, pool, 0, 8, 4);
            kv_pt_set(m, pool, 1, 8, 0);
            kv_pt_set(m, pool, 2, 8, -1);
            constexpr uint32_t K = 6, T = N * K, SC_W = 256;
            KSpec siq{KDt::BF16, 3, {128, 32, T, 1, 1}};
            KSpec siw{KDt::F32, 2, {32, T, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
            KSpec scb{KDt::I32, 2, {2048, T, 1, 1, 1}};
            KSpec scc{KDt::I32, 2, {64, T, 1, 1, 1}};
            KSpec ssc{KDt::F32, 2, {SC_W, T, 1, 1, 1}};
            const int riq = m.add(siq, false), riw = m.add(siw, false), rpos = m.add(spos, false);
            const int rcb = m.add(scb, false), rcc = m.add(scc, false), rsc = m.add(ssc, true, 0x66);
            kv_fill_bf16(m, riq, rng);
            kv_fill_f32(m, riw, rng);
            // Relative positions past k_seg=65536:
            //   ki=0 -> 65535 (clen=65536 <= k_seg -> ve<=v_beg -> skipped, 0x66 canary intact!)
            //   ki=1 -> 65598 (clen=65599 -> writes vec 0 [0..63], leaves [64..127] canary!)
            //   ki=2..5 -> 65600..65606 (writes vec 0 & 1 [0..127]; slot 2 page 8 is -1 -> -1e30!)
            const int rel_pos[6] = {-1, 62, 64, 66, 68, 70};
            for (uint32_t s = 0; s < N; ++s) {
                for (uint32_t ki = 0; ki < K; ++ki) {
                    const uint32_t t = s * K + ki;
                    kv_i32(m, rpos)[t] = (s == 1u && ki == 5u) ? -6 : (65536 + rel_pos[ki]);
                    kv_i32(m, rcc)[t * 64] = -1;
                    for (int i = 0; i < 2048; ++i) kv_i32(m, rcb)[t * 2048 + uint32_t(i)] = 0;
                }
            }
            const uint32_t cm_seg1 = 0x40000000u | (1u << 16);  // stream_seg=1, seg=1 (k_seg=65536)
            std::vector<KvArg> args = {{riq, siq, KvRole::Tok, 2},
                                       {pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                       {riw, siw, KvRole::Tok, 1},
                                       {rpos, spos, KvRole::Tok, 0},
                                       {rcb, scb, KvRole::Tok, 1},
                                       {rcc, scc, KvRole::Tok, 1},
                                       {rsc, ssc, KvRole::Tok, 1},
                                       {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, ks, args, nullptr, {1u, 0u, cm_seg1, kv_sf(K, 0, 0)}, 24u * T, 24);
                ex->fetch(paged);
            }
            // Reference: gather page 8's first SC_W rows linearly into [0..SC_W) and run non-streaming per-token K=1!
            KImage ref = m;
            KSpec lin_d{KDt::U8, 3, {256, SC_W / 4, 1, 1, 1}};
            KSpec lin_s{KDt::U8, 3, {16, SC_W / 4, 1, 1, 1}};
            const uint8_t* fr_all = m.regions[size_t(pool.frames)].data();
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t / K;
                const int rp = kv_i32(m, rpos)[t] - 65536;
                if (rp < 0) continue;  // clen <= 65536 or inactive -> 0x66 canary untouched
                const int f8 = kv_pt_get(m, pool, s, 8);
                if (f8 < 0) continue;  // poisoned page 8 checked explicitly below
                KImage rimg = ref;
                kv_i32(rimg, rpos)[t] = rp;
                const int rld = rimg.add(lin_d, false), rls = rimg.add(lin_s, false);
                const uint64_t fbase = uint64_t(f8) * kKvFrameB;
                std::memcpy(rimg.regions[size_t(rld)].data(), fr_all + fbase, size_t(SC_W) * 64u);
                std::memcpy(rimg.regions[size_t(rls)].data(), fr_all + fbase + kKvFrameScOff, size_t(SC_W) * 4u);
                std::vector<KvArg> ra = args;
                ra[1] = {rld, lin_d, KvRole::Shared, 0};
                ra[2] = {rls, lin_s, KvRole::Shared, 0};
                ra[8] = kv_pt_dummy(rimg);
                KvItem it;
                it.t_begin = int(t);
                auto ex = be.open(rimg);
                kv_launch(be, *ex, false, ks, ra, &it, {1u, 0u, 0u, 0u}, 24, 24);
                ex->fetch(rimg);
                ref.regions[size_t(rsc)] = rimg.regions[size_t(rsc)];
            }
            auto* sp = paged.regions[size_t(rsc)].ptr<float>();
            auto* sr = ref.regions[size_t(rsc)].ptr<float>();
            int pois = 0;
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t / K;
                const int rp = kv_i32(m, rpos)[t] - 65536;
                if (rp < 0 || kv_pt_get(m, pool, s, 8) >= 0) continue;
                const uint32_t n_wr = uint32_t(((rp + 1 + 63) >> 6) << 6);
                for (uint32_t j = 0; j < n_wr; ++j) {
                    const size_t i = size_t(t) * SC_W + j;
                    if (sp[i] != neg) throw std::runtime_error("paged stream_seg K=6 indexer_score_f4: poisoned key != -1e30");
                    sr[i] = neg;
                    ++pois;
                }
            }
            kv_expect_equal(paged, ref, {rsc}, "paged stream_seg=1 K=6 indexer_score_f4");
            if (pois == 0) throw std::runtime_error("paged stream_seg=1 K=6: poison scenario not exercised");
            ++checks;
            ++be.checks;
        }
    }

    // 2) idx_unpack_f4 / idx_unpack_f4_f8: quads 2040..2055 straddle the 2048-quad (8192-row) frame boundary
    for (int f8 = 0; f8 <= 1; ++f8) {
        const std::string kn = f8 ? "dsv41_idx_unpack_f4_f8_gaudi2" : "dsv41_idx_unpack_f4_gaudi2";
        if (!kv_runnable(be, kn)) continue;
        for (uint32_t slot : {0u, 1u, 2u}) {
            KImage m;
            auto pool = build_pool(m);
            const int start_quad = 2040, n_rows = 64;  // rows 8160..8223
            constexpr uint32_t OUT_ROWS = 8256;
            std::vector<KvArg> args = {{pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_is(pool), KvRole::Shared, 0}};
            int rout = -1, rks = -1;
            KSpec sbf{KDt::BF16, 2, {128, OUT_ROWS, 1, 1, 1}};
            KSpec s8{KDt::U8, 2, {256, OUT_ROWS / 2, 1, 1, 1}};
            KSpec sk{KDt::F32, 1, {OUT_ROWS, 1, 1, 1, 1}};
            if (f8) {
                rout = m.add(s8, true, 0x12);
                rks = m.add(sk, true, 0x34);
                args.push_back({rout, s8, KvRole::Shared, 0});
                args.push_back({rks, sk, KvRole::Shared, 0});
            } else {
                rout = m.add(sbf, true, 0x12);
                args.push_back({rout, sbf, KvRole::Shared, 0});
            }
            KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
            const int rpos = m.add(spos, false);
            args.push_back({rpos, spos, KvRole::Shared, 0});
            args.push_back({pool.pt, pool.pt_spec, KvRole::Pt, 0});
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, kn, args, nullptr, {uint32_t(start_quad), uint32_t(n_rows), 1u, slot}, 16, 24);
                ex->fetch(paged);
            }
            KImage ref = m;
            KSpec lin_d{KDt::U8, 2, {256, ROWS / 4, 1, 1, 1}};
            KSpec lin_s{KDt::U8, 2, {16, ROWS / 4, 1, 1, 1}};
            const int rld = ref.add(lin_d, false), rls = ref.add(lin_s, false);
            kv_pool_gather(ref, pool, slot, ROWS, ref.regions[size_t(rld)].data(), ref.regions[size_t(rls)].data());
            std::vector<KvArg> ra = args;
            ra[0] = {rld, lin_d, KvRole::Shared, 0};
            ra[1] = {rls, lin_s, KvRole::Shared, 0};
            ra.back() = kv_pt_dummy(ref);
            {
                auto ex = be.open(ref);
                kv_launch(be, *ex, false, kn, ra, nullptr, {uint32_t(start_quad), uint32_t(n_rows), 1u, 0u}, 16, 24);
                ex->fetch(ref);
            }
            int pois_rows = 0;  // fail-closed rows of poisoned frames: zero BF16 keys / zero FP8 rows + k_scale 1.0f
            for (int r = start_quad * 4; r < start_quad * 4 + n_rows; ++r) {
                if (kv_pt_get(m, pool, slot, uint32_t(r) >> 13) >= 0) continue;
                ++pois_rows;
                if (f8) {
                    std::memset(ref.regions[size_t(rout)].data() + uint64_t(r) * 128, 0, 128);
                    ref.regions[size_t(rks)].ptr<float>()[r] = 1.0f;
                } else {
                    std::memset(ref.regions[size_t(rout)].data() + uint64_t(r) * 256, 0, 256);
                }
            }
            std::vector<int> outs = {rout};
            if (f8) outs.push_back(rks);
            kv_expect_equal(paged, ref, outs, "paged " + kn + " slot=" + std::to_string(slot));
            if (slot == 2 && pois_rows == 0) throw std::runtime_error("paged idx_unpack: poison not exercised");
            ++checks;
            ++be.checks;
        }
    }

    // 3) indexer_pack_cand_k_f4: blocks on both sides of the frame boundary + inside poisoned frames
    const std::string kp = "dsv41_indexer_pack_cand_k_f4_gaudi2";
    if (kv_runnable(be, kp)) {
        for (uint32_t slot : {0u, 1u, 2u}) {
            KImage m;
            auto pool = build_pool(m);
            KSpec scb{KDt::I32, 2, {2048, 1, 1, 1, 1}};
            KSpec scc{KDt::I32, 2, {64, 1, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
            KSpec ssk{KDt::BF16, 2, {128, 64, 1, 1, 1}};
            const int rcb = m.add(scb, false), rcc = m.add(scc, false), rpos = m.add(spos, false);
            const int rsk = m.add(ssk, true, 0x77);
            const int blks[6] = {0, 1023, 1024, 1025, 2047, 2048};
            for (int i = 0; i < 6; ++i) kv_i32(m, rcb)[i] = blks[i];
            kv_i32(m, rcc)[0] = 6;
            kv_i32(m, rpos)[0] = 16400;  // clen = 16401
            std::vector<KvArg> args = {{pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                       {rcb, scb, KvRole::Shared, 0},
                                       {rcc, scc, KvRole::Shared, 0},
                                       {rpos, spos, KvRole::Shared, 0},
                                       {rsk, ssk, KvRole::Shared, 0},
                                       {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, kp, args, nullptr, {0u, 1u, 0u, kv_sf(1, slot, 0)}, 24, 24);
                ex->fetch(paged);
            }
            KImage ref = m;
            KSpec lin_d{KDt::U8, 3, {256, ROWS / 4, 1, 1, 1}};
            KSpec lin_s{KDt::U8, 3, {16, ROWS / 4, 1, 1, 1}};
            const int rld = ref.add(lin_d, false), rls = ref.add(lin_s, false);
            kv_pool_gather(ref, pool, slot, ROWS, ref.regions[size_t(rld)].data(), ref.regions[size_t(rls)].data());
            std::vector<KvArg> ra = args;
            ra[0] = {rld, lin_d, KvRole::Shared, 0};
            ra[1] = {rls, lin_s, KvRole::Shared, 0};
            ra.back() = kv_pt_dummy(ref);
            {
                auto ex = be.open(ref);
                kv_launch(be, *ex, false, kp, ra, nullptr, {0u, 1u, 0u, 0u}, 24, 24);
                ex->fetch(ref);
            }
            for (int i = 0; i < 6; ++i) {  // poisoned frames emit zero keys
                if (kv_pt_get(m, pool, slot, uint32_t(blks[i] * 8) >> 13) < 0)
                    std::memset(ref.regions[size_t(rsk)].data() + uint64_t(i) * 8 * 256, 0, 8 * 256);
            }
            kv_expect_equal(paged, ref, {rsk}, "paged indexer_pack_cand_k_f4 slot=" + std::to_string(slot));
            ++checks;
            ++be.checks;
        }
    }

    // 4) kv_commit_f4 qmode 3 paged writes at wpos 8191 / 8192 / 8193 / 16383 / 16384 (+ poison skip)
    const std::string kc = "dsv41_kv_commit_f4_gaudi2";
    if (kv_runnable(be, kc)) {
        for (uint32_t sb : {0u, 1u}) {
            KImage m;
            auto pool = build_pool(m);
            const uint32_t T = (sb == 0) ? 6u : 4u;  // fold K = 2: streams over slots sb .. 2
            const std::vector<int> wpos = {8191, 8192, 8193, 16383, 16384, 100};
            const uint32_t sf = kv_sf(2, sb, 0);
            KSpec ssrc{KDt::BF16, 2, {128, T, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
            const int rsrc = m.add(ssrc, false), rpos = m.add(spos, false);
            kv_fill_bf16(m, rsrc, rng, -3.0f, 3.0f);
            for (uint32_t t = 0; t < T; ++t) kv_i32(m, rpos)[t] = wpos[t];
            std::vector<KvArg> args = {{rsrc, ssrc, KvRole::Tok, 1},
                                       {pool.frames, kv_pool_cd(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_cs(pool), KvRole::Shared, 0},
                                       {rpos, spos, KvRole::Tok, 0},
                                       {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, kc, args, nullptr, {3u, 0u, 0u, sf}, T, 24);
                ex->fetch(paged);
            }
            // reference: legacy unpaged commits into linear per-slot buffers, then scattered through the page table
            KImage ref = m;
            KSpec lin_d{KDt::U8, 3, {64, ROWS, N, 1, 1}};
            KSpec lin_s{KDt::U8, 3, {4, ROWS, N, 1, 1}};
            const int rld = ref.add(lin_d, true), rls = ref.add(lin_s, true);
            const KvArg pt_d = kv_pt_dummy(ref);
            {
                auto ex = be.open(ref);
                for (uint32_t t = 0; t < T; ++t) {
                    std::vector<KvArg> ra = {{rsrc, ssrc, KvRole::Tok, 1}, {rld, lin_d, KvRole::Slot, 2},
                                             {rls, lin_s, KvRole::Slot, 2}, {rpos, spos, KvRole::Tok, 0}, pt_d};
                    KvItem it;
                    it.t_begin = int(t);
                    it.slot = kv_fold_slot(sf, int(t));
                    kv_launch(be, *ex, false, kc, ra, &it, {3u, 0u, 0u, 0u}, 1, 24);
                }
                ex->fetch(ref);
            }
            int written = 0, skipped = 0;
            for (uint32_t t = 0; t < T; ++t) {
                const int slot = kv_fold_slot(sf, int(t));
                const int f = kv_pt_get(m, pool, uint32_t(slot), uint32_t(wpos[t]) >> 13);
                if (f < 0) {  // fail-closed: poisoned page row is never written
                    ++skipped;
                    continue;
                }
                uint8_t* fr = ref.regions[size_t(pool.frames)].data() + uint64_t(f) * kKvFrameB;
                const uint64_t row = uint64_t(wpos[t]) & 8191u;
                const uint64_t lin_row = uint64_t(slot) * ROWS + uint64_t(wpos[t]);
                std::memcpy(fr + row * 64, ref.regions[size_t(rld)].data() + lin_row * 64, 64);
                std::memcpy(fr + kKvFrameScOff + row * 4, ref.regions[size_t(rls)].data() + lin_row * 4, 4);
                ++written;
            }
            KImage exp = m;
            exp.regions[size_t(pool.frames)] = ref.regions[size_t(pool.frames)];
            kv_expect_equal(paged, exp, {pool.frames}, "paged kv_commit_f4 sb=" + std::to_string(sb));
            if (written == 0 || skipped == 0) throw std::runtime_error("paged kv_commit_f4: boundary/poison not exercised");
            ++checks;
            ++be.checks;
        }
    }

    // 5) Paged idx_pt [129, N_phys] with K = 0 constant-slot T = 256 single-slot prefill (sb > 0):
    //    kv_commit_f4 (write) -> indexer_score_f4 is_prefill = 1 (dense & pruned read) closed loop across page 0 / 1.
    if (kv_runnable(be, kc)) {
        constexpr uint32_t PF_T = 256, PF_START = 8064, PF_ROWS = PF_START + PF_T;  // rows 8064..8319 straddle 8192
        for (uint32_t sb : {1u, 2u}) {  // sb=1 -> pages {0,3} both mapped; sb=2 -> page 0=frame 2, page 1=-1 poisoned
            KImage m;
            auto pool = build_pool(m);
            const uint32_t sf_const = kv_sf(0, sb, 1);  // (sb << 8) | (1 << 16): K = 0 constant-slot encoding, 0 udiv
            KSpec ssrc{KDt::BF16, 2, {128, PF_T, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {1, 1, 1, 1, 1}};
            const int rsrc = m.add(ssrc, false), rpos = m.add(spos, false);
            kv_fill_bf16(m, rsrc, rng, -3.0f, 3.0f);
            kv_i32(m, rpos)[0] = int(PF_START);
            std::vector<KvArg> cargs = {{rsrc, ssrc, KvRole::Shared, 0},
                                        {pool.frames, kv_pool_cd(pool), KvRole::Shared, 0},
                                        {pool.frames, kv_pool_cs(pool), KvRole::Shared, 0},
                                        {rpos, spos, KvRole::Shared, 0},
                                        {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage paged = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, kc, cargs, nullptr, {3u, 0u, 0u, sf_const}, PF_T, 24);
                ex->fetch(paged);
            }
            KImage lin = m;
            KSpec lin_cd{KDt::U8, 3, {64, PF_ROWS, 1, 1, 1}};
            KSpec lin_cs{KDt::U8, 3, {4, PF_ROWS, 1, 1, 1}};
            const int rld = lin.add(lin_cd, true), rls = lin.add(lin_cs, true);
            std::vector<KvArg> largs = {{rsrc, ssrc, KvRole::Shared, 0}, {rld, lin_cd, KvRole::Shared, 0},
                                        {rls, lin_cs, KvRole::Shared, 0}, {rpos, spos, KvRole::Shared, 0},
                                        kv_pt_dummy(lin)};
            {
                auto ex = be.open(lin);
                kv_launch(be, *ex, false, kc, largs, nullptr, {3u, 0u, 0u, 0u}, PF_T, 24);
                ex->fetch(lin);
            }
            KImage exp = m;
            int written = 0, skipped = 0;
            for (uint32_t t = 0; t < PF_T; ++t) {
                const uint32_t r = PF_START + t;
                const int f = kv_pt_get(m, pool, sb, r >> 13);
                if (f < 0) {
                    ++skipped;
                    continue;
                }
                uint8_t* fr = exp.regions[size_t(pool.frames)].data() + uint64_t(f) * kKvFrameB;
                const uint64_t row = uint64_t(r) & 8191u;
                std::memcpy(fr + row * 64, lin.regions[size_t(rld)].data() + uint64_t(r) * 64, 64);
                std::memcpy(fr + kKvFrameScOff + row * 4, lin.regions[size_t(rls)].data() + uint64_t(r) * 4, 4);
                ++written;
            }
            kv_expect_equal(paged, exp, {pool.frames}, "paged kv_commit_f4 prefill K=0 T=256 sb=" + std::to_string(sb));
            if ((sb == 1 && (written != int(PF_T) || skipped != 0)) ||
                (sb == 2 && (written != 128 || skipped != 128))) {
                throw std::runtime_error("paged kv_commit_f4 prefill K=0 T=256: unexpected write/skip counts");
            }
            ++checks;
            ++be.checks;

            // Closed-loop read back via indexer_score_f4 (is_prefill = 1, K = 0, T = 256, dense + pruned)
            if (kv_runnable(be, ks)) {
                for (int pruned = 0; pruned <= 1; ++pruned) {
                    const uint32_t sc_rows = pruned ? 64u : PF_ROWS;
                    const uint32_t cm = pruned ? 2u : (PF_START << 2);
                    KImage sm;
                    const int rframes = sm.add_bytes(paged.regions[size_t(pool.frames)].payload, false);
                    sm.regions[size_t(rframes)].bytes = paged.regions[size_t(pool.frames)].bytes;
                    const int rpt = sm.add_bytes(paged.regions[size_t(pool.pt)].payload, false);
                    sm.regions[size_t(rpt)].bytes = paged.regions[size_t(pool.pt)].bytes;
                    KSpec siq{KDt::BF16, 3, {128, 32, PF_T, 1, 1}};
                    KSpec siw{KDt::F32, 2, {32, PF_T, 1, 1, 1}};
                    KSpec spf_pos{KDt::I32, 1, {1, 1, 1, 1, 1}};
                    KSpec scb{KDt::I32, 2, {2048, PF_T, 1, 1, 1}};
                    KSpec scc{KDt::I32, 2, {64, PF_T, 1, 1, 1}};
                    KSpec ssc{KDt::F32, 2, {sc_rows, PF_T, 1, 1, 1}};
                    const int riq = sm.add(siq, false), riw = sm.add(siw, false), rpp = sm.add(spf_pos, false);
                    const int rcb = sm.add(scb, false), rcc = sm.add(scc, false), rsc = sm.add(ssc, true, 0x66);
                    kv_fill_bf16(sm, riq, rng);
                    kv_fill_f32(sm, riw, rng);
                    kv_i32(sm, rpp)[0] = int(PF_START);
                    const int pblks[4] = {1008, 1023, 1024, 1039};  // rows 8064..8071, 8184..8191, 8192..8199, 8312..8319
                    for (uint32_t t = 0; t < PF_T; ++t) {
                        kv_i32(sm, rcc)[t * 64] = pruned ? 4 : -1;
                        for (int i = 0; i < 4; ++i) kv_i32(sm, rcb)[t * 2048 + uint32_t(i)] = pblks[i];
                    }
                    std::vector<KvArg> pargs = {{riq, siq, KvRole::Shared, 0},
                                                {rframes, kv_pool_ik(pool), KvRole::Shared, 0},
                                                {rframes, kv_pool_is(pool), KvRole::Shared, 0},
                                                {riw, siw, KvRole::Shared, 0},
                                                {rpp, spf_pos, KvRole::Shared, 0},
                                                {rcb, scb, KvRole::Shared, 0},
                                                {rcc, scc, KvRole::Shared, 0},
                                                {rsc, ssc, KvRole::Shared, 0},
                                                {rpt, pool.pt_spec, KvRole::Pt, 0}};
                    KImage spaged = sm;
                    {
                        auto ex = be.open(sm);
                        kv_launch(be, *ex, false, ks, pargs, nullptr, {1u, 1u, cm, sf_const}, 24u * PF_T, 24);
                        ex->fetch(spaged);
                    }
                    KImage sref = sm;
                    KSpec lin_ik{KDt::U8, 3, {256, PF_ROWS / 4, 1, 1, 1}};
                    KSpec lin_is{KDt::U8, 3, {16, PF_ROWS / 4, 1, 1, 1}};
                    const int rlik = sref.add_bytes(lin.regions[size_t(rld)].payload, false);
                    sref.regions[size_t(rlik)].bytes = lin.regions[size_t(rld)].bytes;
                    const int rlis = sref.add_bytes(lin.regions[size_t(rls)].payload, false);
                    sref.regions[size_t(rlis)].bytes = lin.regions[size_t(rls)].bytes;
                    std::vector<KvArg> rargs = pargs;
                    rargs[1] = {rlik, lin_ik, KvRole::Shared, 0};
                    rargs[2] = {rlis, lin_is, KvRole::Shared, 0};
                    rargs[8] = kv_pt_dummy(sref);
                    {
                        auto ex = be.open(sref);
                        kv_launch(be, *ex, false, ks, rargs, nullptr, {1u, 1u, cm, 0u}, 24u * PF_T, 24);
                        ex->fetch(sref);
                    }
                    auto* sp = spaged.regions[size_t(rsc)].ptr<float>();
                    auto* sr = sref.regions[size_t(rsc)].ptr<float>();
                    int pois = 0;
                    if (sb == 2) {
                        for (uint32_t t = 0; t < PF_T; ++t) {
                            if (!pruned) {
                                const uint32_t clen = PF_START + t + 1;
                                const uint32_t j_end = ((clen + 63u) >> 6) << 6;
                                for (uint32_t j = 8192; j < j_end; ++j) {
                                    const size_t idx = size_t(t) * PF_ROWS + j;
                                    if (sp[idx] != neg)
                                        throw std::runtime_error("paged prefill indexer_score_f4: poisoned dense != -1e30");
                                    sr[idx] = neg;
                                    ++pois;
                                }
                            } else {
                                for (uint32_t lane = 16; lane < 32; ++lane) {  // blocks 1024, 1039 (page 1)
                                    const size_t idx = size_t(t) * 64 + lane;
                                    if (sp[idx] != neg)
                                        throw std::runtime_error("paged prefill indexer_score_f4: poisoned pruned != -1e30");
                                    sr[idx] = neg;
                                    ++pois;
                                }
                            }
                        }
                        if (pois == 0) throw std::runtime_error("paged prefill indexer_score_f4: poison not exercised");
                    }
                    kv_expect_equal(spaged, sref, {rsc},
                                    std::string("paged prefill indexer_score_f4 K=0 T=256 sb=") + std::to_string(sb) +
                                        (pruned ? " pruned" : " dense"));
                    ++checks;
                    ++be.checks;
                    // Also prove is_prefill = 1 pins kv_b = (slot_fold >> 8) & 0xff even when K > 0 (never t / K)
                    if (sb == 1 && pruned) {
                        KImage spaged_k6 = sm;
                        auto ex = be.open(sm);
                        kv_launch(be, *ex, false, ks, pargs, nullptr, {1u, 1u, cm, kv_sf(6, sb, 0)}, 24u * PF_T, 24);
                        ex->fetch(spaged_k6);
                        kv_expect_equal(spaged_k6, sref, {rsc},
                                        "paged prefill indexer_score_f4 is_prefill pin-sb (K=6) T=256 sb=1 pruned");
                        ++checks;
                        ++be.checks;
                    }
                }
            }
        }
    }

    // 6) dsv41_kv_row_copy_gaudi2: legacy flat/ring (dim0(idx_pt) == 1) + paged 3D i32 (strides[2] = 139264)
    //    crossing 8192-row page boundaries (Branch-B fixup 8194->8191, 8195->8192) + poison (-1) fail-closed skip.
    const std::string krc = "dsv41_kv_row_copy_gaudi2";
    if (kv_runnable(be, krc)) {
        constexpr uint32_t kFrameI32Stride = uint32_t(kKvFrameB / 4u);  // 139264
        // 6a) Legacy unpaged flat & power-of-2 ring wrap (both scalar n_i32=16 and vector n_i32=64; disjoint src/dst)
        for (uint32_t n_i32 : {16u, 64u}) {
            for (uint32_t mod_cap : {0u, 32u}) {
                const int pairs[2][2] = {{(mod_cap == 0u) ? 10 : 31, (mod_cap == 0u) ? 3 : 2},
                                         {(mod_cap == 0u) ? 14 : 2, (mod_cap == 0u) ? 11 : 31}};
                for (int pi = 0; pi < (mod_cap == 0u ? 1 : 2); ++pi) {
                    KImage m;
                    KSpec sbuf{KDt::I32, 2, {n_i32, 64, 1, 1, 1}};
                    KSpec sctrl{KDt::I32, 1, {64, 1, 1, 1, 1}};
                    const int rbuf = m.add(sbuf, true), rctrl = m.add(sctrl, false);
                    auto* bptr = kv_i32(m, rbuf);
                    for (uint32_t i = 0; i < n_i32 * 64u; ++i) bptr[i] = int(rng.g());
                    const uint32_t ctrl_off = 4u;
                    const int src_base = pairs[pi][0];
                    const int dst_base = pairs[pi][1];
                    const int n_rows = 2;
                    kv_i32(m, rctrl)[ctrl_off + 0] = src_base;
                    kv_i32(m, rctrl)[ctrl_off + 1] = dst_base;
                    kv_i32(m, rctrl)[ctrl_off + 2] = n_rows;
                    std::vector<KvArg> args = {{rbuf, sbuf, KvRole::Shared, 0},
                                               {rctrl, sctrl, KvRole::Shared, 0},
                                               kv_pt_dummy(m)};
                    KImage got = m, exp = m;
                    {
                        auto ex = be.open(m);
                        kv_launch(be, *ex, false, krc, args, nullptr, {ctrl_off, mod_cap, 0u}, 1, 1);
                        ex->fetch(got);
                    }
                    auto* eb = kv_i32(exp, rbuf);
                    for (int j = 0; j < n_rows; ++j) {
                        int sr = src_base + j;
                        int dr = dst_base + j;
                        if (mod_cap > 0u) {
                            sr &= int(mod_cap - 1u);
                            dr &= int(mod_cap - 1u);
                        }
                        if (sr == dr) continue;
                        std::memcpy(eb + size_t(dr) * n_i32, eb + size_t(sr) * n_i32, size_t(n_i32) * 4u);
                    }
                    kv_expect_equal(got, exp, {rbuf},
                                    "kv_row_copy legacy n_i32=" + std::to_string(n_i32) +
                                        " mod=" + std::to_string(mod_cap) + " pi=" + std::to_string(pi));
                    ++checks;
                    ++be.checks;
                }
            }
        }
        // 6b) Paged cross-8192 (both idx data n_i32=16 @ +0 and idx sc n_i32=1 @ +524288) + poison fail-closed
        struct RowCopyCase {
            uint32_t slot;
            int src_base, dst_base, n_rows;
            int exp_copied, exp_skipped;
        };
        const RowCopyCase rcases[3] = {
            {0u, 8194, 8191, 2, 2, 0},   // slot 0 {4,1,5}: 8194(f1,r2)->8191(f4,r8191), 8195(f1,r3)->8192(f1,r0)
            {1u, 8191, 16383, 2, 1, 1},  // slot 1 {0,3,-1}: 8191(f0)->16383(f3) ok, 8192(f3)->16384(-1) skipped!
            {2u, 8192, 10, 2, 0, 2},     // slot 2 {2,-1,-1}: src page 1 poisoned -> skip all, frame 2 untouched!
        };
        for (int is_sc = 0; is_sc <= 1; ++is_sc) {
            const uint32_t n_i32 = is_sc ? 1u : 16u;
            const uint64_t va_off = is_sc ? kKvFrameScOff : 0u;
            for (const auto& rc : rcases) {
                KImage m;
                auto pool = build_pool(m);
                KSpec sbuf{KDt::I32, 3, {n_i32, 8192, pool.P, 1, 1}, {1, n_i32, kFrameI32Stride, 0, 0}};
                sbuf.va_offset = va_off;
                KSpec sctrl{KDt::I32, 1, {64, 1, 1, 1, 1}};
                const int rctrl = m.add(sctrl, false);
                const uint32_t ctrl_off = 12u;
                kv_i32(m, rctrl)[ctrl_off + 0] = rc.src_base;
                kv_i32(m, rctrl)[ctrl_off + 1] = rc.dst_base;
                kv_i32(m, rctrl)[ctrl_off + 2] = rc.n_rows;
                std::vector<KvArg> args = {{pool.frames, sbuf, KvRole::Shared, 0},
                                           {rctrl, sctrl, KvRole::Shared, 0},
                                           {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
                KImage got = m, exp = m;
                {
                    auto ex = be.open(m);
                    kv_launch(be, *ex, false, krc, args, nullptr, {ctrl_off, 0u, rc.slot}, 1, 1);
                    ex->fetch(got);
                }
                int copied = 0, skipped = 0;
                uint8_t* fr = exp.regions[size_t(pool.frames)].data();
                for (int j = 0; j < rc.n_rows; ++j) {
                    const int sr = rc.src_base + j;
                    const int dr = rc.dst_base + j;
                    if (sr < 0 || dr < 0 || sr == dr) continue;
                    const int sp = kv_pt_get(exp, pool, rc.slot, uint32_t(sr) >> 13);
                    const int dp = kv_pt_get(exp, pool, rc.slot, uint32_t(dr) >> 13);
                    if (sp < 0 || dp < 0) {
                        ++skipped;
                        continue;
                    }
                    const uint64_t row_b = uint64_t(n_i32) * 4u;
                    const uint64_t soff = uint64_t(sp) * kKvFrameB + va_off + uint64_t(sr & 8191) * row_b;
                    const uint64_t doff = uint64_t(dp) * kKvFrameB + va_off + uint64_t(dr & 8191) * row_b;
                    std::memcpy(fr + doff, fr + soff, size_t(row_b));
                    ++copied;
                }
                if (copied != rc.exp_copied || skipped != rc.exp_skipped)
                    throw std::runtime_error("paged kv_row_copy: unexpected copy/skip count");
                kv_expect_equal(got, exp, {pool.frames},
                                std::string("paged kv_row_copy ") + (is_sc ? "sc" : "data") +
                                    " slot=" + std::to_string(rc.slot));
                ++checks;
                ++be.checks;
            }
        }
    }

    // 7) dsv41_idx_page_scatter_gaudi2: aligned, unaligned cross-8192 straddle, non-64-aligned narrow cross-8192,
    //    and poisoned (-1) page fail-closed skip across 24 TPCs (0 false sharing on 64-row/256B scale lines).
    const std::string ksc = "dsv41_idx_page_scatter_gaudi2";
    if (kv_runnable(be, ksc)) {
        struct ScatterCase {
            uint32_t slot, row0, n_rows;
            int exp_written, exp_skipped;
            const char* tag;
        };
        const ScatterCase scases[4] = {
            {0u, 0u, 256u, 256, 0, "aligned_pg0"},
            {0u, 8100u, 256u, 256, 0, "straddle_8192"},
            {1u, 8189u, 7u, 7, 0, "narrow_non64_straddle"},
            {2u, 8100u, 256u, 92, 164, "poison_straddle"},  // slot 2 {2,-1,-1}: rows 8100..8191 ok (92), 8192..8355 skip
        };
        for (const auto& sc : scases) {
            KImage m;
            auto pool = build_pool(m);
            KSpec ssrc_d{KDt::U8, 2, {64, sc.n_rows, 1, 1, 1}};
            KSpec ssrc_s{KDt::U8, 2, {4, sc.n_rows, 1, 1, 1}};
            const int rsd = m.add(ssrc_d, false), rss = m.add(ssrc_s, false);
            for (size_t i = 0; i < m.regions[size_t(rsd)].payload; ++i)
                m.regions[size_t(rsd)].data()[i] = uint8_t(rng.g() & 0xffu);
            for (size_t i = 0; i < m.regions[size_t(rss)].payload; ++i)
                m.regions[size_t(rss)].data()[i] = uint8_t(115u + (rng.g() % 20u));
            std::vector<KvArg> args = {{rsd, ssrc_d, KvRole::Shared, 0},
                                       {rss, ssrc_s, KvRole::Shared, 0},
                                       {pool.frames, kv_pool_cd(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_cs(pool), KvRole::Shared, 0},
                                       {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
            KImage got = m, exp = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, ksc, args, nullptr, {sc.row0, sc.n_rows, sc.slot}, 24, 24);
                ex->fetch(got);
            }
            int written = 0, skipped = 0;
            uint8_t* fr = exp.regions[size_t(pool.frames)].data();
            const uint8_t* sd = exp.regions[size_t(rsd)].data();
            const uint8_t* ss = exp.regions[size_t(rss)].data();
            for (uint32_t i = 0; i < sc.n_rows; ++i) {
                const uint32_t r = sc.row0 + i;
                const int f = kv_pt_get(exp, pool, sc.slot, r >> 13);
                if (f < 0) {
                    ++skipped;
                    continue;
                }
                const uint64_t row = uint64_t(r & 8191u);
                std::memcpy(fr + uint64_t(f) * kKvFrameB + row * 64u, sd + uint64_t(i) * 64u, 64u);
                std::memcpy(fr + uint64_t(f) * kKvFrameB + kKvFrameScOff + row * 4u, ss + uint64_t(i) * 4u, 4u);
                ++written;
            }
            if (written != sc.exp_written || skipped != sc.exp_skipped)
                throw std::runtime_error(std::string("paged idx_page_scatter ") + sc.tag +
                                         ": unexpected write/skip count");
            kv_expect_equal(got, exp, {pool.frames}, std::string("paged idx_page_scatter ") + sc.tag);
            ++checks;
            ++be.checks;
        }
    }

    // 8) Phase 4B W2 (#3): dsv41_idx_unpack_page_sram_gaudi2
    //    Tests K in {2,3,6}, paged (k_base=0/8192, multi-slot, partial last page, pg_b<0 early-return canary,
    //    pos_flat<0 inactive skip canary, is_tree ratio=1/2) AND unpaged linear (idx_pt dims {1,1}).
    const std::string kups = "dsv41_idx_unpack_page_sram_gaudi2";
    const std::string kref_u = "dsv41_idx_unpack_f4_gaudi2";
    if (kv_runnable(be, kups) && kv_runnable(be, kref_u)) {
        // 8a) Paged K in {2,3,6} across mapped pages (slot 0 pg 0 & pg 1, slot 1 pg 0, partial page),
        //     plus poison pg_b<0 (slot 2 pg 1) and inactive slot (pos=-6) canary preservation!
        for (uint32_t K : {6u, 3u, 2u}) {
            struct UpsCase {
                uint32_t slot;
                uint32_t k_base;
                int pos_lo;
                uint32_t ratio;
                bool expect_skip;
                const char* tag;
            };
            const UpsCase cases[] = {
                {0u, 0u,    8400, 1u, false, "slot0_pg0_full"},
                {0u, 8192u, 8300, 1u, false, "slot0_pg1_partial"},
                {1u, 0u,    4099, 2u, false, "slot1_pg0_r2_partial"},
                {2u, 8192u, 9000, 1u, true,  "slot2_pg1_poison_skip"},
                {0u, 0u,      -6, 1u, true,  "inactive_slot_skip"},
            };
            for (const auto& cs : cases) {
                KImage m;
                auto pool = build_pool(m);
                const uint32_t T = 2u * K;
                const uint32_t t_base = K;  // non-zero t_base to exercise slot_tok packing!
                KSpec ssk{KDt::BF16, 2, {128, 8192, 1, 1, 1}};
                KSpec spos{KDt::I32, 1, {T, 1, 1, 1, 1}};
                const int rsk = m.add(ssk, true, 0x5a);
                const int rpos = m.add(spos, false);
                for (uint32_t t = 0; t < T; ++t) kv_i32(m, rpos)[t] = -6;
                for (uint32_t k = 0; k < K; ++k) {
                    kv_i32(m, rpos)[t_base + k] = (cs.pos_lo < 0) ? -6 : (cs.pos_lo + int(k));
                }
                std::vector<KvArg> args = {{pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                           {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                           {rsk, ssk, KvRole::Shared, 0},
                                           {rpos, spos, KvRole::Shared, 0},
                                           {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
                const uint32_t slot_tok = (cs.slot << 16) | t_base;
                const uint32_t ratio_k = (K << 8) | cs.ratio;
                KImage got = m;
                {
                    auto ex = be.open(m);
                    kv_launch(be, *ex, false, kups, args, nullptr, {cs.k_base, slot_tok, ratio_k, 0u}, 24, 24);
                    ex->fetch(got);
                }
                if (cs.expect_skip) {
                    kv_expect_equal(got, m, {rsk},
                                    std::string("4B-W2 unpack_page_sram K=") + std::to_string(K) + " " + cs.tag);
                } else {
                    const int clen_max = (cs.ratio == 2u) ? ((cs.pos_lo + int(K)) >> 1) : (cs.pos_lo + int(K));
                    const int n_rows = std::min(8192, clen_max - int(cs.k_base));
                    KImage ref = m;
                    std::vector<KvArg> rargs = {{pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                                {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                                {rsk, ssk, KvRole::Shared, 0},
                                                {rpos, spos, KvRole::Shared, 0},
                                                {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
                    {
                        auto ex = be.open(ref);
                        kv_launch(be, *ex, false, kref_u, rargs, nullptr,
                                  {cs.k_base >> 2, uint32_t(n_rows), cs.ratio | 0x300u, cs.slot}, 24, 24);
                        ex->fetch(ref);
                    }
                    kv_expect_equal(got, ref, {rsk},
                                    std::string("4B-W2 unpack_page_sram K=") + std::to_string(K) + " " + cs.tag);
                }
                ++checks;
                ++be.checks;
            }
        }
        // 8b) Unpaged linear mode (idx_pt dims {1,1}) + is_tree (ratio=1 & 2)
        for (uint32_t ratio : {1u, 2u}) {
            KImage m;
            auto pool = build_pool(m);
            KSpec lin_d{KDt::U8, 2, {256, ROWS / 4, 1, 1, 1}};
            KSpec lin_s{KDt::U8, 2, {16, ROWS / 4, 1, 1, 1}};
            KSpec ssk{KDt::BF16, 2, {128, 8192, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {6, 1, 1, 1, 1}};
            const int rld = m.add(lin_d, false), rls = m.add(lin_s, false);
            const int rsk = m.add(ssk, true, 0x6b);
            const int rpos = m.add(spos, false);
            kv_pool_gather(m, pool, 0u, ROWS, m.regions[size_t(rld)].data(), m.regions[size_t(rls)].data());
            // Tree pos pattern: [p0, p0+1, p0+2, p0+3, p0+1, p0+2] where p0=8190 -> ratio=1 needs clen_max=8196 (pg1=4 rows)!
            const int p0 = (ratio == 1u) ? 8190 : 16380;
            const int tp[6] = {p0, p0 + 1, p0 + 2, p0 + 3, p0 + 1, p0 + 2};
            for (int k = 0; k < 6; ++k) kv_i32(m, rpos)[k] = tp[k];
            const uint32_t k_base = (ratio == 1u) ? 8192u : 0u;
            const int exp_rows = (ratio == 1u) ? 4 : 8192;
            std::vector<KvArg> args = {{rld, lin_d, KvRole::Shared, 0},
                                       {rls, lin_s, KvRole::Shared, 0},
                                       {rsk, ssk, KvRole::Shared, 0},
                                       {rpos, spos, KvRole::Shared, 0},
                                       kv_pt_dummy(m)};
            KImage got = m, ref = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, kups, args, nullptr, {k_base, 0u, (6u << 8) | ratio, 0u}, 24, 24);
                ex->fetch(got);
            }
            {
                auto ex = be.open(ref);
                kv_launch(be, *ex, false, kref_u, args, nullptr,
                          {k_base >> 2, uint32_t(exp_rows), ratio | 0x300u, 0u}, 24, 24);
                ex->fetch(ref);
            }
            kv_expect_equal(got, ref, {rsk},
                            std::string("4B-W2 unpack_page_sram unpaged+tree r=") + std::to_string(ratio));
            ++checks;
            ++be.checks;
        }
        // 8c) OOB page index (pg_idx >= pt_pages) fail-closed: MUST skip even if last valid pt entry is mapped!
        {
            KImage m;
            auto pool = build_pool(m);
            KSpec spt2{KDt::I32, 2, {2, 4, 1, 1, 1}};
            const int rpt2 = m.add(spt2, false);
            for (int i = 0; i < 8; ++i) kv_i32(m, rpt2)[i] = 0;  // all entries validly mapped -> clamp would falsely read!
            KSpec ssk{KDt::BF16, 2, {128, 8192, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {6, 1, 1, 1, 1}};
            const int rsk = m.add(ssk, true, 0x5c);
            const int rpos = m.add(spos, false);
            for (int k = 0; k < 6; ++k) kv_i32(m, rpos)[k] = 16450 + k;
            std::vector<KvArg> args = {{pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                                       {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                                       {rsk, ssk, KvRole::Shared, 0},
                                       {rpos, spos, KvRole::Shared, 0},
                                       {rpt2, spt2, KvRole::Pt, 0}};
            KImage got = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, kups, args, nullptr, {16384u, 0u, (6u << 8) | 1u, 0u}, 24, 24);
                ex->fetch(got);
            }
            kv_expect_equal(got, m, {rsk}, "4B-W2 unpack_page_sram oob_pg_fail_closed");
            ++checks;
            ++be.checks;
        }
    }

    // 9) Phase 4B W2 (#3): dsv41_indexer_mme_reduce_paged_gaudi2
    //    Tests K in {2,3,6} exact CPU F32 parity (positive & negative iw), P0 C-7 Fail-Closed (pg_b < 0 with
    //    positive dots_f32 -> MUST write -1.0e30f!), pos_flat < 0 skip, stream_seg=1 (65536 ring wrap/clamp),
    //    is_tree (ratio=1 & 2, even & odd pos0), unpaged linear (idx_pt dims {1,1}), and 0 guard-band hits!
    const std::string krmp = "dsv41_indexer_mme_reduce_paged_gaudi2";
    if (kv_runnable(be, krmp)) {
        auto cpu_reduce_ref = [&](const float* dots, const float* iw, const int* pos, uint32_t T_full, uint32_t TW,
                                  uint32_t t_base, uint32_t k_base, uint32_t ratio, uint32_t flags,
                                  uint32_t sc_stride, bool page_mapped, float* scores_io) {
            const bool stream_seg = ((flags & 0x100u) != 0u);
            const bool wrap_64k = stream_seg || (sc_stride == 65536u);
            const int k_seg_end = int((k_base & ~65535u) + 65536u);
            const bool is_tree = (T_full == 6u && TW == 6u && t_base == 0u && pos[0] >= 0 &&
                                  pos[1] == pos[0] + 1 && pos[4] == pos[0] + 1);
            for (uint32_t wt = 0; wt < TW; ++wt) {
                const uint32_t t = t_base + wt;
                if (t >= T_full) continue;
                int cmp_len = 0, skip_lo = 0, skip_hi = 0;
                if (is_tree && wt >= 4u) {
                    const int p0 = pos[0];
                    if (ratio == 1u) {
                        cmp_len = p0 + int(wt) + 1;
                        skip_lo = p0 + 1;
                        skip_hi = p0 + 4;
                    } else {
                        const int m0 = p0 >> 1;
                        if ((p0 & 1) == 0) { cmp_len = m0 + 3; skip_lo = m0; skip_hi = m0 + 2; }
                        else if (wt == 4u) { cmp_len = m0 + 1; }
                        else               { cmp_len = m0 + 3; skip_lo = m0 + 1; skip_hi = m0 + 2; }
                    }
                } else if (pos[t] >= 0) {
                    const int pt = pos[t] + 1;
                    cmp_len = (ratio == 2u) ? (pt >> 1) : pt;
                }
                int N_eff = cmp_len;
                if (stream_seg && N_eff > k_seg_end) N_eff = k_seg_end;
                for (int v = 0; v < 128; ++v) {
                    const int j0 = int(k_base) + (v << 6);
                    if (j0 >= N_eff) continue;
                    const int j_loc = wrap_64k ? (j0 & 65535) : j0;
                    for (int lane = 0; lane < 64; ++lane) {
                        const int j = j0 + lane;
                        float out = -1.0e30f;
                        if (page_mapped && j < N_eff && !(skip_hi > skip_lo && j >= skip_lo && j < skip_hi)) {
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            for (int h = 0; h < 32; h += 4) {
                                const size_t b0 = (size_t(wt) * 32u + size_t(h + 0)) * 8192u + size_t((v << 6) + lane);
                                const size_t b1 = (size_t(wt) * 32u + size_t(h + 1)) * 8192u + size_t((v << 6) + lane);
                                const size_t b2 = (size_t(wt) * 32u + size_t(h + 2)) * 8192u + size_t((v << 6) + lane);
                                const size_t b3 = (size_t(wt) * 32u + size_t(h + 3)) * 8192u + size_t((v << 6) + lane);
                                a0 = std::fma(std::max(dots[b0], 0.0f), iw[size_t(t) * 32u + size_t(h + 0)], a0);
                                a1 = std::fma(std::max(dots[b1], 0.0f), iw[size_t(t) * 32u + size_t(h + 1)], a1);
                                a2 = std::fma(std::max(dots[b2], 0.0f), iw[size_t(t) * 32u + size_t(h + 2)], a2);
                                a3 = std::fma(std::max(dots[b3], 0.0f), iw[size_t(t) * 32u + size_t(h + 3)], a3);
                            }
                            out = (a0 + a1) + (a2 + a3);
                        }
                        scores_io[size_t(t) * size_t(sc_stride) + size_t(j_loc + lane)] = out;
                    }
                }
            }
        };

        auto check_reduce_case = [&](uint32_t TW, uint32_t T_full, uint32_t t_base, uint32_t slot, uint32_t k_base,
                                     uint32_t ratio, uint32_t flags, uint32_t sc_stride, bool use_pt,
                                     int pt_entry, const std::vector<int>& pos_v, const std::string& label) {
            KImage m;
            KSpec sdots{KDt::F32, 3, {8192, 32, TW, 1, 1}};
            KSpec siw{KDt::F32, 2, {32, T_full, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {T_full, 1, 1, 1, 1}};
            KSpec ssc{KDt::F32, 2, {sc_stride, T_full, 1, 1, 1}};
            const int rdots = m.add(sdots, false);
            const int riw = m.add(siw, false);
            const int rpos = m.add(spos, false);
            const int rsc = m.add(ssc, true, 0x66);
            float* dp = m.regions[size_t(rdots)].ptr<float>();
            const size_t n_dots = size_t(8192) * 32u * TW;
            for (size_t i = 0; i < n_dots; ++i) {
                // Mix positive & negative values (small integer-exact quarters so FMA matches CPU bit-for-bit!)
                dp[i] = float(int(rng.g() % 9u) - 3) * 0.25f;
            }
            float* wp = m.regions[size_t(riw)].ptr<float>();
            for (size_t i = 0; i < size_t(32) * T_full; ++i) {
                // Include BOTH positive and negative weights so Fail-Open 0.0f would beat negative true scores!
                wp[i] = float(int(rng.g() % 7u) - 3) * 0.25f;
            }
            for (uint32_t t = 0; t < T_full; ++t) kv_i32(m, rpos)[t] = pos_v[t];

            KvArg pt_arg = kv_pt_dummy(m);
            if (use_pt) {
                KSpec spt{KDt::I32, 2, {129, 4, 1, 1, 1}};
                const int rpt = m.add(spt, false);
                for (int i = 0; i < 129 * 4; ++i) kv_i32(m, rpt)[i] = -1;
                kv_i32(m, rpt)[slot * 129u + (k_base >> 13)] = pt_entry;
                pt_arg = {rpt, spt, KvRole::Pt, 0};
            }
            std::vector<KvArg> args = {{rdots, sdots, KvRole::Shared, 0},
                                       {riw, siw, KvRole::Shared, 0},
                                       {rpos, spos, KvRole::Shared, 0},
                                       {rsc, ssc, KvRole::Shared, 0},
                                       pt_arg};
            const uint32_t slot_tok = (slot << 16) | t_base;
            KImage got = m, exp = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, krmp, args, nullptr, {slot_tok, k_base, ratio, flags}, 128u * TW, 24);
                ex->fetch(got);
            }
            cpu_reduce_ref(exp.regions[size_t(rdots)].ptr<float>(), exp.regions[size_t(riw)].ptr<float>(),
                           kv_i32(exp, rpos), T_full, TW, t_base, k_base, ratio, flags, sc_stride,
                           !use_pt || (pt_entry >= 0), exp.regions[size_t(rsc)].ptr<float>());
            kv_expect_equal(got, exp, {rsc}, "4B-W2 mme_reduce_paged " + label);
            if (use_pt && pt_entry < 0) {
                // Explicitly confirm P0 C-7 fail-closed: active tokens in range received exact -1.0e30f!
                const float* gp = got.regions[size_t(rsc)].ptr<float>();
                int neg_hits = 0;
                for (uint32_t wt = 0; wt < TW; ++wt) {
                    const uint32_t t = t_base + wt;
                    if (pos_v[t] < 0) continue;
                    const int clen = (ratio == 2u) ? ((pos_v[t] + 1) >> 1) : (pos_v[t] + 1);
                    if (int(k_base) < clen) {
                        const uint32_t jloc = ((flags & 0x100u) || sc_stride == 65536u) ? (k_base & 65535u) : k_base;
                        if (gp[size_t(t) * sc_stride + jloc] != -1.0e30f) {
                            throw std::runtime_error("4B-W2 C-7 fail-closed violated on " + label);
                        }
                        ++neg_hits;
                    }
                }
                if (neg_hits == 0) throw std::runtime_error("4B-W2 C-7 fail-closed test had 0 active tokens: " + label);
            }
            ++checks;
            ++be.checks;
        };

        // 9a) K in {6, 3, 2}: mapped paged, P0 C-7 poison (pg_b < 0 -> -1.0e30f), mixed inactive (pos=-6), unpaged linear!
        for (uint32_t K : {6u, 3u, 2u}) {
            const uint32_t T_full = 2u * K;
            std::vector<int> pos_mix(T_full, -6);
            // Slot 0 (inactive) stays -6; Slot 1 (t_base=K) crosses partial page 1 (8192..8300) with one inactive tok!
            for (uint32_t k = 0; k < K; ++k) pos_mix[K + k] = (k == K - 1 && K > 2) ? -6 : (8250 + int(k));
            check_reduce_case(K, T_full, K, 1u, 8192u, 1u, 0u, 16384u, true, 5, pos_mix,
                              "K=" + std::to_string(K) + "_mapped_pg1_partial_inactive");
            check_reduce_case(K, T_full, K, 2u, 8192u, 1u, 0u, 16384u, true, -1, pos_mix,
                              "K=" + std::to_string(K) + "_C7_fail_closed_pg_neg1");
            check_reduce_case(K, T_full, K, 1u, 0u, 2u, 0u, 16384u, false, 0, pos_mix,
                              "K=" + std::to_string(K) + "_unpaged_r2");
        }
        // 9b) stream_seg=1 (65536 ring window) at k_base=65536 (seg 1 wrap + clamp) for mapped & poison!
        {
            std::vector<int> pos_st = {65530, 65540, 65600, 140000, -6, 70000};
            check_reduce_case(6u, 6u, 0u, 1u, 65536u, 1u, 0x100u, 65536u, true, 3, pos_st,
                              "stream_seg_k65536_mapped");
            check_reduce_case(6u, 6u, 0u, 1u, 65536u, 1u, 0x100u, 65536u, true, -1, pos_st,
                              "stream_seg_k65536_C7_fail_closed");
        }
        // 9c) is_tree (T=6, K=6, ratio=1 & ratio=2, even & odd pos0)
        for (uint32_t ratio : {1u, 2u}) {
            for (int p0 : {1000, 1001}) {
                std::vector<int> pos_tr = {p0, p0 + 1, p0 + 2, p0 + 3, p0 + 1, p0 + 2};
                check_reduce_case(6u, 6u, 0u, 0u, 0u, ratio, 0u, 8192u, true, 0, pos_tr,
                                  "is_tree_r" + std::to_string(ratio) + "_p" + std::to_string(p0));
            }
        }
        // 9d) OOB page index (pg_idx >= pt_pages) fail-closed: MUST emit -1.0e30f even if pt[pt_pages-1] is mapped!
        {
            KImage m;
            constexpr uint32_t TW = 6u, T_full = 6u, sc_stride = 24576u, k_base = 16384u;
            KSpec sdots{KDt::F32, 3, {8192, 32, TW, 1, 1}};
            KSpec siw{KDt::F32, 2, {32, T_full, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {T_full, 1, 1, 1, 1}};
            KSpec ssc{KDt::F32, 2, {sc_stride, T_full, 1, 1, 1}};
            KSpec spt2{KDt::I32, 2, {2, 4, 1, 1, 1}};
            const int rdots = m.add(sdots, false), riw = m.add(siw, false), rpos = m.add(spos, false);
            const int rsc = m.add(ssc, true, 0x66), rpt2 = m.add(spt2, false);
            float* dp = m.regions[size_t(rdots)].ptr<float>();
            for (size_t i = 0; i < size_t(8192) * 32u * TW; ++i) dp[i] = 1.5f;
            float* wp = m.regions[size_t(riw)].ptr<float>();
            for (size_t i = 0; i < size_t(32) * T_full; ++i) wp[i] = 0.5f;
            for (int i = 0; i < 8; ++i) kv_i32(m, rpt2)[i] = 0;  // all entries mapped -> clamp would falsely score!
            for (uint32_t t = 0; t < T_full; ++t) kv_i32(m, rpos)[t] = 16450 + int(t);
            std::vector<KvArg> args = {{rdots, sdots, KvRole::Shared, 0},
                                       {riw, siw, KvRole::Shared, 0},
                                       {rpos, spos, KvRole::Shared, 0},
                                       {rsc, ssc, KvRole::Shared, 0},
                                       {rpt2, spt2, KvRole::Pt, 0}};
            KImage got = m, exp = m;
            {
                auto ex = be.open(m);
                kv_launch(be, *ex, false, krmp, args, nullptr, {0u, k_base, 1u, 0u}, 128u * TW, 24);
                ex->fetch(got);
            }
            cpu_reduce_ref(exp.regions[size_t(rdots)].ptr<float>(), exp.regions[size_t(riw)].ptr<float>(),
                           kv_i32(exp, rpos), T_full, TW, 0u, k_base, 1u, 0u, sc_stride, false,
                           exp.regions[size_t(rsc)].ptr<float>());
            kv_expect_equal(got, exp, {rsc}, "4B-W2 mme_reduce_paged oob_pg_fail_closed");
            if (got.regions[size_t(rsc)].ptr<float>()[k_base] != -1.0e30f) {
                throw std::runtime_error("4B-W2 OOB pg_idx fail-closed violated");
            }
            ++checks;
            ++be.checks;
        }
    }

    // 10) Phase 4B W2 (#3): indexer_pack_cand_k_f4 in DP multi-slot mode (multi=1, is_pf=0, slot_fold_const(kv_b))
    //     Verifies per-token multi-slot packing + unpruned (nb=-1) skip + inactive (pos=-6) skip (paged & linear)!
    if (kv_runnable(be, kp)) {
        for (int paged_mode = 0; paged_mode <= 1; ++paged_mode) {
            KImage m;
            auto pool = build_pool(m);
            constexpr uint32_t DP_T = 12u;
            KSpec scb{KDt::I32, 2, {2048, DP_T, 1, 1, 1}};
            KSpec scc{KDt::I32, 2, {64, DP_T, 1, 1, 1}};
            KSpec spos{KDt::I32, 1, {DP_T, 1, 1, 1, 1}};
            KSpec ssk{KDt::BF16, 2, {128, 64, 1, 1, 1}};
            const int rcb = m.add(scb, false), rcc = m.add(scc, false), rpos = m.add(spos, false);
            const int rsk = m.add(ssk, true, 0x79);
            const int blks[4] = {1, 1023, 1024, 2047};
            for (uint32_t t = 0; t < DP_T; ++t) {
                kv_i32(m, rcc)[t * 64u] = (t == 9u) ? -1 : 4;  // t=9 unpruned (nb=-1)
                kv_i32(m, rpos)[t] = (t == 10u) ? -6 : (16400 + int(t));  // t=10 inactive (pos=-6)
                for (int i = 0; i < 4; ++i) kv_i32(m, rcb)[t * 2048u + size_t(i)] = blks[i];
            }
            KSpec lin_d{KDt::U8, 3, {256, ROWS / 4, 3, 1, 1}};
            KSpec lin_s{KDt::U8, 3, {16, ROWS / 4, 3, 1, 1}};
            const int rld = m.add(lin_d, false), rls = m.add(lin_s, false);
            for (uint32_t sl = 0; sl < 3u; ++sl) {
                kv_pool_gather(m, pool, sl, ROWS,
                               m.regions[size_t(rld)].data() + uint64_t(sl) * (ROWS / 4u) * 256u,
                               m.regions[size_t(rls)].data() + uint64_t(sl) * (ROWS / 4u) * 16u);
            }
            auto make_args = [&](bool use_p) -> std::vector<KvArg> {
                if (use_p) {
                    return {{pool.frames, kv_pool_ik(pool), KvRole::Shared, 0},
                            {pool.frames, kv_pool_is(pool), KvRole::Shared, 0},
                            {rcb, scb, KvRole::Shared, 0},
                            {rcc, scc, KvRole::Shared, 0},
                            {rpos, spos, KvRole::Shared, 0},
                            {rsk, ssk, KvRole::Shared, 0},
                            {pool.pt, pool.pt_spec, KvRole::Pt, 0}};
                }
                return {{rld, lin_d, KvRole::Shared, 0},
                        {rls, lin_s, KvRole::Shared, 0},
                        {rcb, scb, KvRole::Shared, 0},
                        {rcc, scc, KvRole::Shared, 0},
                        {rpos, spos, KvRole::Shared, 0},
                        {rsk, ssk, KvRole::Shared, 0},
                        kv_pt_dummy(m)};
            };
            // Test t_off=8, t_idx=0 (slot 1 active), t_idx=1 (t=9 unpruned skip), t_idx=2 (t=10 inactive skip)
            const uint32_t t_off = 8u;
            for (uint32_t ti : {0u, 1u, 2u}) {
                const uint32_t slot = (ti == 0u) ? 1u : 2u;
                const uint32_t sf_const = (slot << 8) | (1u << 16);
                KImage got = m;
                {
                    auto ex = be.open(m);
                    kv_launch(be, *ex, false, kp, make_args(paged_mode != 0), nullptr,
                              {ti, 1u, t_off << 8, sf_const}, 24, 24);
                    ex->fetch(got);
                }
                if (ti >= 1u) {
                    kv_expect_equal(got, m, {rsk},
                                    std::string("4B-W2 dp pack_cand_k_f4 skip p=") + std::to_string(paged_mode) +
                                        " ti=" + std::to_string(ti));
                } else {
                    KImage ref = m;
                    {
                        auto ex = be.open(ref);
                        kv_launch(be, *ex, false, kp, make_args(false), nullptr,
                                  {ti, 1u, t_off << 8, sf_const}, 24, 24);
                        ex->fetch(ref);
                    }
                    if (paged_mode) {
                        for (int i = 0; i < 4; ++i) {
                            if (kv_pt_get(m, pool, slot, uint32_t(blks[i] * 8) >> 13) < 0)
                                std::memset(ref.regions[size_t(rsk)].data() + uint64_t(i) * 8 * 256, 0, 8 * 256);
                        }
                    }
                    kv_expect_equal(got, ref, {rsk},
                                    std::string("4B-W2 dp pack_cand_k_f4 active p=") + std::to_string(paged_mode));
                }
                ++checks;
                ++be.checks;
            }
        }
    }
    return checks;
}

}  // namespace g2m_kvsuite
