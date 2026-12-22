// Direct Gaudi2 MME + TPC + SRAM runtime: MmeTemplate loader, DirectRuntime SCAL/QMAN ring,
// PDMA transfers, ELF loader, and 50 MHz HW tick profiler.
#include "direct_mme_internal.hpp"

namespace g2m {

namespace {

std::vector<char> extract_elf_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("direct_mme: cannot open TPC object " + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
    if (buf.size() < EI_NIDENT || std::memcmp(buf.data(), ELFMAG, SELFMAG) != 0)
        throw std::runtime_error("direct_mme: not an ELF file " + path);
    if (buf[EI_CLASS] == ELFCLASS32) {
        if (buf.size() < sizeof(Elf32_Ehdr)) throw std::runtime_error("direct_mme: truncated ELF32 " + path);
        const auto* eh = reinterpret_cast<const Elf32_Ehdr*>(buf.data());
        const auto* shs = reinterpret_cast<const Elf32_Shdr*>(buf.data() + eh->e_shoff);
        const char* shstr = buf.data() + shs[eh->e_shstrndx].sh_offset;
        for (uint16_t i = 0; i < eh->e_shnum; ++i) {
            if (std::strcmp(shstr + shs[i].sh_name, ".text") == 0) {
                if (shs[i].sh_offset + shs[i].sh_size > buf.size())
                    throw std::runtime_error("direct_mme: invalid .text bounds in " + path);
                return std::vector<char>(buf.begin() + shs[i].sh_offset, buf.begin() + shs[i].sh_offset + shs[i].sh_size);
            }
        }
    } else if (buf[EI_CLASS] == ELFCLASS64) {
        if (buf.size() < sizeof(Elf64_Ehdr)) throw std::runtime_error("direct_mme: truncated ELF64 " + path);
        const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(buf.data());
        const auto* shs = reinterpret_cast<const Elf64_Shdr*>(buf.data() + eh->e_shoff);
        const char* shstr = buf.data() + shs[eh->e_shstrndx].sh_offset;
        for (uint16_t i = 0; i < eh->e_shnum; ++i) {
            if (std::strcmp(shstr + shs[i].sh_name, ".text") == 0) {
                if (shs[i].sh_offset + shs[i].sh_size > buf.size())
                    throw std::runtime_error("direct_mme: invalid .text bounds in " + path);
                return std::vector<char>(buf.begin() + shs[i].sh_offset, buf.begin() + shs[i].sh_offset + shs[i].sh_size);
            }
        }
    } else {
        throw std::runtime_error("direct_mme: unsupported ELF class in " + path);
    }
    throw std::runtime_error("direct_mme: .text section not found in " + path);
}

std::array<uint32_t, 182> parse_mme_desc_text(const std::string& text) {
    std::array<uint32_t, 182> words{};
    auto set = [&](uint32_t off, uint32_t val) { words[(off - 8) / 4] = val; };

    auto slice = [&](const char* start, const char* end) -> std::string {
        const auto p0 = text.find(start);
        if (p0 == std::string::npos) throw std::runtime_error(std::string("mme_desc: missing ") + start);
        const auto p1 = text.find(end, p0 + std::strlen(start));
        if (p1 == std::string::npos) throw std::runtime_error(std::string("mme_desc: missing ") + end);
        return text.substr(p0 + std::strlen(start), p1 - (p0 + std::strlen(start)));
    };

    const struct { const char* s; const char* e; uint32_t off; uint32_t cnt; } sections[] = {
        {"Brains:", "Header:", 0x28, 2},
        {"Header:", "Ctrl:", 0x30, 2},
        {"Ctrl:", "Tensor: tensorA", 0x38, 2},
        {"Tensor: tensorA", "Tensor: tensorB", 0x40, 22},
        {"Tensor: tensorB", "Tensor: tensorCout", 0x98, 22},
        {"Tensor: tensorCout", "SyncObject:", 0xF0, 22},
        {"SyncObject:", "AguIn:", 0x148, 5},
    };
    const std::regex dw_re(R"(dw\[(\d+)\]\s*:\s*0x([0-9a-fA-F]+))");
    for (const auto& sec : sections) {
        const std::string blk = slice(sec.s, sec.e);
        uint32_t got = 0;
        for (std::sregex_iterator it(blk.begin(), blk.end(), dw_re), end; it != end; ++it) {
            const uint32_t idx = std::stoul((*it)[1]);
            const uint32_t val = uint32_t(std::stoull((*it)[2], nullptr, 16));
            if (idx >= sec.cnt) throw std::runtime_error("mme_desc: dw index out of range");
            set(sec.off + idx * 4, val);
            ++got;
        }
        if (got != sec.cnt) throw std::runtime_error(std::string("mme_desc: incomplete section ") + sec.s);
    }

    auto parse_agu = [&](const char* tag, uint32_t base, uint32_t cnt) {
        const std::regex agu_re(std::string(tag) + R"(\[(\d+)\]\[(MASTER|SLAVE)\]:\s*\[([^\]]+)\])");
        uint32_t got = 0;
        for (std::sregex_iterator it(text.begin(), text.end(), agu_re), end; it != end; ++it) {
            const uint32_t i = std::stoul((*it)[1]);
            const bool slave = (*it)[2] == "SLAVE";
            const std::string arr = (*it)[3];
            uint32_t j = 0;
            size_t pos = 0;
            while (pos < arr.size() && j < 5) {
                while (pos < arr.size() && (arr[pos] == ' ' || arr[pos] == ',')) ++pos;
                size_t next = arr.find(',', pos);
                if (next == std::string::npos) next = arr.size();
                const int64_t v = std::stoll(arr.substr(pos, next - pos));
                set(base + i * 40 + (slave ? 20u : 0u) + j * 4, uint32_t(v));
                pos = next + 1;
                ++j;
            }
            if (j != 5) throw std::runtime_error("mme_desc: AGU entry != 5 values");
            ++got;
        }
        if (got != cnt * 2) throw std::runtime_error(std::string("mme_desc: incomplete ") + tag);
    };
    parse_agu("aguIn", 0x15C, 5);
    parse_agu("aguOut", 0x22C, 2);

    auto find_hex = [&](const std::string& s, const std::string& pat) -> uint32_t {
        std::smatch m;
        if (!std::regex_search(s, m, std::regex(pat))) throw std::runtime_error("mme_desc: missing " + pat);
        return uint32_t(std::stoull(m[1], nullptr, 16));
    };
    set(0x224, find_hex(text, R"(spatialSizeMinus1A\s*:\s*0x([0-9a-fA-F]+))"));
    set(0x228, find_hex(text, R"(spatialSizeMinus1B\s*:\s*0x([0-9a-fA-F]+))"));
    set(0x27C, find_hex(text, R"(spatialSizeMinus1Cout\s*:\s*0x([0-9a-fA-F]+))"));

    const std::string conv = slice("Conv:", "OuterLoop:");
    set(0x280, find_hex(conv, R"(dw\[0\]:\s*0x([0-9a-fA-F]+))"));
    uint32_t h[4] = {};
    const std::regex w_re(R"(w\[([1-4])\]:\s*0x([0-9a-fA-F]+))");
    for (std::sregex_iterator it(conv.begin(), conv.end(), w_re), end; it != end; ++it)
        h[std::stoul((*it)[1]) - 1] = uint32_t(std::stoull((*it)[2], nullptr, 16));
    set(0x284, h[0] | (h[1] << 16));
    set(0x288, h[2] | (h[3] << 16));

    const std::string outer = slice("OuterLoop:", "numIterationsMinus1");
    set(0x28C, find_hex(outer, R"(dw:\s*0x([0-9a-fA-F]+))"));
    set(0x290, find_hex(text, R"(numIterationsMinus1\s*:\s*0x([0-9a-fA-F]+))"));

    const std::string rep = slice("SBRepeat:", "Fp8Bias:");
    set(0x294, find_hex(rep, R"(dw:\s*0x([0-9a-fA-F]+))"));

    const std::string bias = slice("Fp8Bias:", "AxiUserData:");
    const uint32_t ba = find_hex(bias, R"(a:\s*0x([0-9a-fA-F]+))");
    const uint32_t bb = find_hex(bias, R"(b:\s*0x([0-9a-fA-F]+))");
    const uint32_t bo = find_hex(bias, R"(out:\s*0x([0-9a-fA-F]+))");
    set(0x298, (ba & 0xfu) | ((bb & 0xfu) << 4) | ((bo & 0x1fu) << 8));
    set(0x29C, kRateLimiter);

    for (uint32_t off : {0x08u, 0x0cu, 0x10u, 0x14u, 0x18u, 0x1cu, 0x20u, 0x24u, 0x14cu}) set(off, 0);
    return words;
}


}  // namespace

MmeTemplate MmeTemplate::load_dir(const std::string& dir) {
    MmeTemplate t;
    const std::filesystem::path dp(dir);
    t.name = dp.filename().string();
    if (t.name.empty() || t.name == "mme_debug") t.name = dp.parent_path().filename().string();
    const std::regex fn_re(R"(act_(\d+)_mme_descriptor_dump_(\d+)\.txt$)");
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        std::smatch m;
        if (!std::regex_search(name, m, fn_re)) continue;
        std::ifstream f(entry.path());
        std::string text((std::istreambuf_iterator<char>(f)), {});
        MmeDesc d;
        d.act = uint32_t(std::stoul(m[1]));
        d.engine = uint32_t(std::stoul(m[2]));
        d.words = parse_mme_desc_text(text);
        if (d.signals()) ++t.signal_count;
        t.engine_mask |= (1u << d.engine);
        t.descs.push_back(d);
    }
    std::sort(t.descs.begin(), t.descs.end(), [](const MmeDesc& a, const MmeDesc& b) {
        return a.act != b.act ? a.act < b.act : a.engine < b.engine;
    });
    if (t.descs.empty()) throw std::runtime_error("direct_mme: no descriptors in " + dir);
    return t;
}

MmeTemplate MmeTemplate::with_cout_row_stride_mult(uint32_t mult) const {
    if (mult <= 1u) return *this;
    MmeTemplate out = *this;
    for (auto& d : out.descs) {
        // Scale aguOut roiBaseOffset dims [1..4] (0 when single-row-tile, non-zero e.g. 1024 on 256/512 multi-row tiles).
        for (uint32_t i = 0; i < 2u; ++i) {
            for (uint32_t sl = 0; sl < 2u; ++sl) {
                for (uint32_t dim = 1u; dim < 5u; ++dim) {
                    const uint32_t widx = (0x22Cu + i * 40u + sl * 20u + dim * 4u - 8u) / 4u;
                    d.words[widx] *= mult;
                }
            }
        }
        // tensorCout (0xF0, 22 dwords): multiply validElements[1..4], loopStride[1..4], roiSize[1..3], spatialStrides[0..3], startOffset[0..3].
        const uint32_t cout_base = (0xF0u - 8u) / 4u;
        for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 7u, 8u, 9u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u}) {
            d.words[cout_base + k] *= mult;
        }
    }
    return out;
}

bool MmeTemplate::has_idle_engine1() const {
    // Gaudi2 MME tensorCout base = 0xF0 (word 58); agu_cout[0][0] base = 0x22C (word 137).
    constexpr uint32_t kCoutValid2 = (0xF0u - 8u) / 4u + 2u;
    constexpr uint32_t kCoutValid3 = (0xF0u - 8u) / 4u + 3u;
    constexpr uint32_t kAguOut00Dim2 = (0x22Cu - 8u) / 4u + 2u;
    constexpr uint32_t kAguOut00Dim3 = (0x22Cu - 8u) / 4u + 3u;
    for (const auto& d : descs) {
        if (d.engine != 1u) continue;
        const uint32_t v2 = d.words[kCoutValid2];
        const uint32_t v3 = d.words[kCoutValid3];
        if ((v2 > 0u && d.words[kAguOut00Dim2] >= v2) ||
            (v3 > 0u && d.words[kAguOut00Dim3] >= v3)) {
            return true;
        }
    }
    return false;
}

bool MmeTemplate::can_outer_loop() const {
    if (descs.empty()) return false;
    for (const auto& d : descs) {
        if (d.act != 0u) return false;
        if (d.words[158] != 0u) return false;                  // conv.kernel_size_minus_1
        if (((d.words[161] >> 16) & 0xFFu) != 0u) return false;  // outer_loop.size_minus_1
        if (d.words[162] != 0u) return false;                  // num_iter_minus_1
        if (d.words[163] != 0u) return false;                  // sb_repeat
    }
    return true;
}

MmeTemplate MmeTemplate::with_outer_loop(uint32_t batch_count, uint32_t stride_a_el, uint32_t stride_b_el,
                                         uint32_t stride_c_el, bool engine0_only) const {
    if (batch_count == 0u || batch_count > 256u) {
        throw std::invalid_argument("direct_mme: with_outer_loop batch_count must be in [1, 256]");
    }
    MmeTemplate out;
    out.name = name.empty() ? ("mme_ol" + std::to_string(batch_count)) : (name + "_ol" + std::to_string(batch_count));
    out.descs.reserve(descs.size());
    for (const auto& src : descs) {
        if (src.act != 0u) {
            throw std::invalid_argument("direct_mme: with_outer_loop requires single-activation template (act == 0)");
        }
        if (engine0_only && src.engine != 0u) continue;
        MmeDesc d = src;
        if (batch_count > 1u) {
            constexpr uint32_t kTensorABase = (0x040u - 8u) / 4u;  // 14
            constexpr uint32_t kTensorBBase = (0x098u - 8u) / 4u;  // 36
            constexpr uint32_t kTensorCBase = (0x0F0u - 8u) / 4u;  // 58
            constexpr uint32_t kAguInBase   = (0x15Cu - 8u) / 4u;  // 85
            constexpr uint32_t kAguOutBase  = (0x22Cu - 8u) / 4u;  // 137
            constexpr uint32_t kOuterLoopW  = (0x28Cu - 8u) / 4u;  // 161

            auto calc_batch_total = [&](uint32_t tbase, uint32_t stride_el, const char* name) -> uint32_t {
                const uint32_t mat = d.words[tbase + 1u];
                const uint64_t tot64 = (stride_el > 0u)
                                           ? (uint64_t(batch_count - 1u) * uint64_t(stride_el) + uint64_t(mat))
                                           : uint64_t(mat);
                if (tot64 > 0xFFFFFFFFull) {
                    throw std::invalid_argument(std::string("direct_mme: with_outer_loop 32-bit overflow in ") + name);
                }
                return uint32_t(tot64);
            };

            const uint32_t old_va2 = d.words[kTensorABase + 2u];
            const uint32_t old_vb2 = d.words[kTensorBBase + 2u];
            const uint32_t old_vc2 = d.words[kTensorCBase + 2u];
            const uint32_t tot_a = calc_batch_total(kTensorABase, stride_a_el, "tensor_a");
            const uint32_t tot_b = calc_batch_total(kTensorBBase, stride_b_el, "tensor_b");
            const uint32_t tot_c = calc_batch_total(kTensorCBase, stride_c_el, "tensor_cout");

            // Check whether this engine is OOB-masked as idle on dim 2 (e.g., Synapse N=256 eng 1).
            // Moving its OOB mask from dim 2 -> dim 3 keeps it safely masked across ALL batch iterations!
            const bool is_idle_dim2 = (old_vc2 > 0u && d.words[kAguOutBase + 2u] >= old_vc2);
            if (is_idle_dim2) {
                const uint32_t header_dw0 = d.words[(0x030u - 8u) / 4u];
                const uint32_t reads_a = (header_dw0 >> 11) & 0x1Fu;
                const uint32_t reads_b = (header_dw0 >> 16) & 0x1Fu;
                for (uint32_t sb = 0; sb < 5u; ++sb) {
                    for (uint32_t sl = 0; sl < 2u; ++sl) {
                        const uint32_t ab = kAguInBase + sb * 10u + sl * 5u;
                        if (reads_a & (1u << sb)) {
                            if (old_va2 > 0u && d.words[ab + 2u] >= old_va2) {
                                d.words[ab + 2u] = 0u;
                                d.words[ab + 3u] = tot_a;
                            }
                        } else if (reads_b & (1u << sb)) {
                            if (old_vb2 > 0u && d.words[ab + 2u] >= old_vb2) {
                                d.words[ab + 2u] = 0u;
                                d.words[ab + 3u] = tot_b;
                            }
                        }
                    }
                }
                for (uint32_t p = 0; p < 2u; ++p) {
                    for (uint32_t sl = 0; sl < 2u; ++sl) {
                        const uint32_t cb = kAguOutBase + p * 10u + sl * 5u;
                        if (d.words[cb + 2u] >= old_vc2) {
                            d.words[cb + 2u] = 0u;
                            d.words[cb + 3u] = tot_c;
                        }
                    }
                }
            }

            auto patch_tensor = [&](uint32_t tbase, uint32_t stride_el, uint32_t tot) {
                d.words[tbase + 2u]  = tot;        // validElements[2]
                d.words[tbase + 3u]  = tot;        // validElements[3]
                d.words[tbase + 4u]  = tot;        // validElements[4]
                d.words[tbase + 7u]  = stride_el;  // loopStride[2]
                d.words[tbase + 8u]  = tot;        // loopStride[3]
                d.words[tbase + 9u]  = tot;        // loopStride[4]
                d.words[tbase + 12u] = tot;        // roiSize[2]
                d.words[tbase + 13u] = tot;        // roiSize[3]
                d.words[tbase + 16u] = tot;        // spatialStrides[2]
                d.words[tbase + 17u] = tot;        // spatialStrides[3]
            };
            patch_tensor(kTensorABase, stride_a_el, tot_a);
            patch_tensor(kTensorBBase, stride_b_el, tot_b);
            patch_tensor(kTensorCBase, stride_c_el, tot_c);

            const uint32_t da = (stride_a_el > 0u) ? 2u : 5u;
            const uint32_t db = (stride_b_el > 0u) ? 2u : 5u;
            const uint32_t dc = (stride_c_el > 0u) ? 2u : 5u;
            const uint32_t assoc = (da & 7u) | ((db & 7u) << 3) | ((dc & 7u) << 6);
            d.words[kOuterLoopW] = assoc | (((batch_count - 1u) & 0xFFu) << 16);
        }
        if (d.signals()) ++out.signal_count;
        out.engine_mask |= (1u << d.engine);
        out.descs.push_back(d);
    }
    if (out.descs.empty()) {
        throw std::invalid_argument("direct_mme: with_outer_loop produced empty descriptor set");
    }
    return out;
}

MmeTemplate MmeTemplate::make_attn_pv_4w1h_single(uint32_t M, uint32_t K, uint32_t N) {
    // Derived from tracycam/GaudiRT src/mme_desc.cpp (Apache-2.0):
    // Single-engine Gaudi2 4w1h (128x512) BF16->BF16 GEMM: A[M, K] @ B[K, N] -> C[M, N], trans_b=false.
    if (M == 0u || M > 128u || K == 0u || N == 0u || N > 512u) {
        throw std::invalid_argument("direct_mme: make_attn_pv_4w1h_single requires M<=128, K>=1, N<=512");
    }
    MmeTemplate t;
    t.name = "attn_pv_4w1h_" + std::to_string(M) + "x" + std::to_string(K);
    MmeDesc d{};
    d.act = 0u;
    d.engine = 0u;
    auto& w = d.words;
    w.fill(0u);

    auto assoc = [](uint32_t a, uint32_t b, uint32_t c) -> uint32_t {
        return (a & 7u) | ((b & 7u) << 3) | ((c & 7u) << 6);
    };

    // Brains (0xB028..0xB02C): all enabled, loop_mask=0, shuffle_a=1, sb_a/b_cache_en=1
    w[8]  = 0xC0C0C0C0u;
    w[9]  = 0x00C2C0C0u;
    // Header (0xB030..0xB034): trans_a=1, trans_b=0, agu_reads_a=0x01, agu_reads_b=0x1E,
    // double_accums=1, store_en0=1, dtype_in=BF16(9), dtype_out=BF16(9)
    w[10] = 1u | (0x01u << 11) | (0x1Eu << 16) | (1u << 21) | (1u << 22) | (9u << 24) | (9u << 28);
    w[11] = (1u << 16) | (2u << 24);  // partial_height_loop_a=kLoopConv0, partial_height_loop_b=kLoopConv1
    // Crossbar EU ctrl (0xB038..0xB03C): 4w1h master/slave
    w[12] = 0x10759C3Fu;
    w[13] = 0x10359CBFu;

    // Tensor A (word 14): A[M, K], row stride K, 2-stream interleaved (SB0 master/slave)
    const uint32_t a_mat = M * K;
    w[14 + 0]  = K;      w[14 + 1]  = a_mat; w[14 + 2]  = a_mat; w[14 + 3]  = a_mat; w[14 + 4]  = a_mat;
    w[14 + 5]  = 0u;     w[14 + 6]  = 0u;    w[14 + 7]  = 0u;    w[14 + 8]  = a_mat; w[14 + 9]  = a_mat;
    w[14 + 10] = K;      w[14 + 11] = a_mat; w[14 + 12] = a_mat; w[14 + 13] = a_mat;
    w[14 + 14] = 2u * K; w[14 + 15] = a_mat; w[14 + 16] = a_mat; w[14 + 17] = a_mat;

    // Tensor B (word 36): B[K, N], row stride N, trans_b=false, 64 BF16 cols/stream on SB{2,3,4,1}
    const uint32_t b_mat = K * N;
    w[36 + 0]  = N;    w[36 + 1]  = b_mat; w[36 + 2]  = b_mat; w[36 + 3]  = b_mat; w[36 + 4]  = b_mat;
    w[36 + 5]  = 512u; w[36 + 6]  = 0u;    w[36 + 7]  = 0u;    w[36 + 8]  = b_mat; w[36 + 9]  = b_mat;
    w[36 + 10] = 64u;  w[36 + 11] = b_mat; w[36 + 12] = b_mat; w[36 + 13] = b_mat;
    w[36 + 14] = N;    w[36 + 15] = b_mat; w[36 + 16] = b_mat; w[36 + 17] = b_mat;

    // Tensor COUT (word 58): C[M, N], row stride N, 4w1h (roi_size[0]=256, spatial_stride=N)
    const uint32_t c_mat = M * N;
    w[58 + 0]  = N;    w[58 + 1]  = c_mat; w[58 + 2]  = c_mat; w[58 + 3]  = c_mat; w[58 + 4]  = c_mat;
    w[58 + 5]  = 512u; w[58 + 6]  = 0u;    w[58 + 7]  = 0u;    w[58 + 8]  = c_mat; w[58 + 9]  = c_mat;
    w[58 + 10] = 256u; w[58 + 11] = c_mat; w[58 + 12] = c_mat; w[58 + 13] = c_mat;
    w[58 + 14] = N;    w[58 + 15] = c_mat; w[58 + 16] = c_mat; w[58 + 17] = c_mat;

    // Sync object (word 80): master-waits-for-slave ADD +1 on color 0
    w[80] = 0x0001BF7Fu;
    w[82] = 0x80000001u;
    w[84] = 0x80000001u;

    // AGU_IN (word 85): SB0 = A rows {0, K}; SB{2,3,4,1} x {master, slave} = B cols {0,64,...,448}
    w[85 + 0u * 10u + 1u * 5u + 1u] = K;
    constexpr uint32_t kBSbs[4] = {2u, 3u, 4u, 1u};
    for (uint32_t sl = 0u; sl < 2u; ++sl) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            w[85 + kBSbs[i] * 10u + sl * 5u + 0u] = (sl * 4u + i) * 64u;
        }
    }
    w[135] = ((M + 1u) / 2u) - 1u;  // spatial_size_a
    w[136] = K - 1u;                // spatial_size_b

    // AGU_COUT (word 137): 4w1h master cols {0, 128}, slave cols {256, 384}
    w[137 + 0u * 10u + 0u * 5u + 0u] = 0u;
    w[137 + 1u * 10u + 0u * 5u + 0u] = 128u;
    w[137 + 0u * 10u + 1u * 5u + 0u] = 256u;
    w[137 + 1u * 10u + 1u * 5u + 0u] = 384u;
    w[157] = M - 1u;                // spatial_size_cout

    // CONV (word 158..160), OUTER_LOOP (word 161), RATE_LIMITER (word 165)
    w[158] = 0u;
    w[159] = assoc(1u, 5u, 1u) | (assoc(5u, 0u, 0u) << 16);
    w[160] = assoc(5u, 5u, 2u) | (assoc(5u, 5u, 3u) << 16);
    w[161] = assoc(5u, 5u, 4u);
    w[165] = 0x00040404u;

    t.descs.push_back(d);
    t.signal_count = 1u;
    t.engine_mask = 1u;
    return t;
}

MmeTemplate MmeTemplate::make_fp8_balanced_w13_tb(uint32_t M, uint32_t K, uint32_t N_half) {
    // Derived from tracycam/GaudiRT src/mme_desc.cpp (Apache-2.0):
    // Dual-MME balanced 4w1h FP8_143(bias=7)->BF16 trans_b=true GEMM with ZERO BaseAddr offsets:
    //   MME0: A[M, K] @ B[0..N_half-1, K]^T       -> C[0, M, N_half]
    //   MME1: A[M, K] @ B[N_half..2*N_half-1, K]^T -> C[1, M, N_half]
    // Both engines share identical BaseAddr{A,B,C}; engine 1 shifts B & C purely via AGU dim1.
    if (M == 0u || K == 0u || (K % 128u) != 0u || N_half == 0u || N_half > 512u) {
        throw std::invalid_argument("direct_mme: make_fp8_balanced_w13_tb requires M>=1, K%128==0, 1<=N_half<=512");
    }
    const uint32_t m_steps = (M + 127u) / 128u;
    const uint32_t step_m = (m_steps > 1u) ? 128u : M;
    const uint32_t b_cls = 64u * (K / 128u);
    const bool do_reuse_b = (m_steps > 1u) && (b_cls <= 2560u);
    auto assoc = [](uint32_t a, uint32_t b, uint32_t c) -> uint32_t {
        return (a & 7u) | ((b & 7u) << 3) | ((c & 7u) << 6);
    };
    // Loop mask encoding: kLoopNone=0, kLoopConv0=1 (M-loop), kLoopConv1=2 (N-loop)
    auto brain_byte = [](uint32_t mask, bool en) -> uint32_t {
        return (mask & 0x3Fu) | (en ? 0xC0u : 0u);
    };

    MmeDesc d0{};
    d0.act = 0u;
    d0.engine = 0u;
    auto& w = d0.words;
    w.fill(0u);

    // Brains (0xB028..0xB02C): agu_a(0..7), agu_b(8..15), agu_out0(16..23), agu_out1(24..31),
    // eu(0..7), ap(8..15), shuffle_a=1 (bit 17:16=1 -> 0x01<<16? matches 0x00C2C0C0 -> bit 17=1!), sb_a/b_cache_en (bits 22,23)
    w[8] = brain_byte(0u, true) | (brain_byte(do_reuse_b ? 1u : 0u, true) << 8) |
           (brain_byte(0u, true) << 16) | (brain_byte(0u, true) << 24);
    w[9] = brain_byte(0u, true) | (brain_byte(0u, true) << 8) | 0x00C20000u;

    // Header (0xB030..0xB034): trans_a=1, trans_b=1, agu_reads_a=0x01, agu_reads_b=0x1E,
    // double_accums=1, store_en0=1, dtype_in=FP8_143(12), dtype_out=BF16(9)
    w[10] = 1u | (1u << 1) | (0x01u << 11) | (0x1Eu << 16) | (1u << 21) | (1u << 22) | (12u << 24) | (9u << 28);
    w[11] = (1u << 16) | (2u << 24);  // partial_height_loop_a=kLoopConv0(1), partial_height_loop_b=kLoopConv1(2)
    // Crossbar EU ctrl (0xB038..0xB03C): 4w1h master/slave
    w[12] = 0x10759C3Fu;
    w[13] = 0x10359CBFu;

    // Tensor A (word 14): A[M, K], row stride K, 2-stream interleaved (SB0 master/slave)
    const uint32_t a_mat = M * K;
    w[14 + 0]  = K;      w[14 + 1]  = a_mat; w[14 + 2]  = a_mat; w[14 + 3]  = a_mat; w[14 + 4]  = a_mat;
    w[14 + 5]  = 0u;     w[14 + 6]  = (m_steps > 1u) ? (128u * K) : 0u;
    w[14 + 7]  = 0u;     w[14 + 8]  = a_mat; w[14 + 9]  = a_mat;
    w[14 + 10] = K;      w[14 + 11] = a_mat; w[14 + 12] = a_mat; w[14 + 13] = a_mat;
    w[14 + 14] = 2u * K; w[14 + 15] = a_mat; w[14 + 16] = a_mat; w[14 + 17] = a_mat;

    // Tensor B (word 36): B[N_half, K] row-major, trans_b=true, spatial_stride=K
    const uint32_t b_mat0 = N_half * K;
    w[36 + 0]  = K; w[36 + 1]  = b_mat0; w[36 + 2]  = b_mat0; w[36 + 3]  = b_mat0; w[36 + 4]  = b_mat0;
    w[36 + 5]  = 0u; w[36 + 6]  = 0u;    w[36 + 7]  = 0u;     w[36 + 8]  = b_mat0; w[36 + 9]  = b_mat0;
    w[36 + 10] = K; w[36 + 11] = b_mat0; w[36 + 12] = b_mat0; w[36 + 13] = b_mat0;
    w[36 + 14] = K; w[36 + 15] = b_mat0; w[36 + 16] = b_mat0; w[36 + 17] = b_mat0;

    // Tensor COUT (word 58): C[M, N_half], row stride N_half, 4w1h (roi_size[0]=256, spatial_stride=N_half)
    const uint32_t c_mat0 = M * N_half;
    w[58 + 0]  = N_half; w[58 + 1]  = c_mat0; w[58 + 2]  = c_mat0; w[58 + 3]  = c_mat0; w[58 + 4]  = c_mat0;
    w[58 + 5]  = 512u;   w[58 + 6]  = (m_steps > 1u) ? (128u * N_half) : 0u;
    w[58 + 7]  = 0u;     w[58 + 8]  = c_mat0; w[58 + 9]  = c_mat0;
    w[58 + 10] = 256u;   w[58 + 11] = c_mat0; w[58 + 12] = c_mat0; w[58 + 13] = c_mat0;
    w[58 + 14] = N_half; w[58 + 15] = c_mat0; w[58 + 16] = c_mat0; w[58 + 17] = c_mat0;

    // Sync object (word 80): master-waits-for-slave ADD +1 on color 0
    w[80] = 0x0001BF7Fu;
    w[82] = 0x80000001u;
    w[84] = 0x80000001u;

    // AGU_IN (word 85): SB0 = A rows {0, K}; SB{2,3,4,1} x {master, slave} = B rows {0,64,...,448} * K
    w[85 + 0u * 10u + 1u * 5u + 1u] = K;
    constexpr uint32_t kBSbs[4] = {2u, 3u, 4u, 1u};
    for (uint32_t sl = 0u; sl < 2u; ++sl) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            w[85 + kBSbs[i] * 10u + sl * 5u + 1u] = (sl * 4u + i) * 64u * K;
        }
    }
    w[135] = ((step_m + 1u) / 2u) - 1u;  // spatial_size_a
    w[136] = 63u;                        // spatial_size_b (64 rows per SB half for trans_b=true)

    // AGU_COUT (word 137): 4w1h master cols {0, 128}, slave cols {256, 384}
    w[137 + 0u * 10u + 0u * 5u + 0u] = 0u;
    w[137 + 1u * 10u + 0u * 5u + 0u] = 128u;
    w[137 + 0u * 10u + 1u * 5u + 0u] = 256u;
    w[137 + 1u * 10u + 1u * 5u + 0u] = 384u;
    w[157] = step_m - 1u;  // spatial_size_cout

    // CONV (words 158..160), OUTER_LOOP (word 161), SB_REPEAT (word 163), FP8_BIAS (word 164), RATE_LIMITER (word 165)
    w[158] = (m_steps - 1u) & 0xFFu;
    w[159] = assoc(1u, 5u, 1u) | (assoc(5u, 1u, 0u) << 16);  // dim0=M(A1,C1), dim1=N(B1,C0) for trans_b=true
    w[160] = assoc(5u, 5u, 2u) | (assoc(5u, 5u, 3u) << 16);
    w[161] = assoc(5u, 5u, 4u);
    w[163] = do_reuse_b ? (((m_steps - 1u) & 0xFFu) << 8) : 0u;
    w[164] = (7u & 0xFu) | ((7u & 0xFu) << 4) | ((7u & 0x1Fu) << 8);
    w[165] = kRateLimiter;

    // Engine 1: identical descriptor shifted via AGU dim1 to plane 1 (W3 rows N_half..2*N_half-1 -> C[1, M, N_half])
    MmeDesc d1 = d0;
    d1.engine = 1u;
    const uint32_t b_tot = 2u * b_mat0;
    for (int idx : {1, 2, 3, 4, 8, 9, 11, 12, 13, 15, 16, 17}) d1.words[36 + idx] = b_tot;
    for (uint32_t sb : {1u, 2u, 3u, 4u}) {
        for (uint32_t sl = 0u; sl < 2u; ++sl) {
            d1.words[85 + sb * 10u + sl * 5u + 1u] += b_mat0;
        }
    }
    const uint32_t c_tot = 2u * c_mat0;
    for (int idx : {1, 2, 3, 4, 8, 9, 11, 12, 13, 15, 16, 17}) d1.words[58 + idx] = c_tot;
    for (uint32_t o = 0u; o < 2u; ++o) {
        for (uint32_t sl = 0u; sl < 2u; ++sl) {
            d1.words[137 + o * 10u + sl * 5u + 1u] += c_mat0;
        }
    }

    MmeTemplate t;
    t.name = "fp8_bal_w13_tb_" + std::to_string(M) + "x" + std::to_string(K) + "x2x" + std::to_string(N_half);
    t.descs.push_back(d0);
    t.descs.push_back(d1);
    t.signal_count = 2u;
    t.engine_mask = 0x3u;
    return t;
}

MmeTemplate MmeTemplate::make_fp8_w2_4w1h(uint32_t M, uint32_t K, uint32_t N) {
    // Derived from tracycam/GaudiRT src/mme_desc.cpp (Apache-2.0):
    // Dual-MME 4w1h FP8_143(bias=7)->BF16 trans_b=false GEMM: A[M, K] @ B[K, N] -> C[M, N].
    // Splits N tiles (512 cols/tile) interleaved across MME0 (col_base=0, stride=1024) & MME1 (col_base=512, stride=1024).
    if (M == 0u || K < 2u || (K % 2u) != 0u || N == 0u) {
        throw std::invalid_argument("direct_mme: make_fp8_w2_4w1h requires M>=1, even K>=2, N>=1");
    }
    const uint32_t m_steps = (M + 127u) / 128u;
    const uint32_t step_m = (m_steps > 1u) ? 128u : M;
    const uint32_t total_nt = (N + 511u) / 512u;
    const uint32_t n0 = (total_nt + 1u) / 2u;
    const uint32_t n1 = total_nt / 2u;
    const uint32_t a_cl_mult = ((K % 128u) == 0u) ? 1u : 2u;
    const uint32_t b_cl_mult = ((N % 128u) == 0u) ? 1u : 2u;
    const uint32_t a_cls = ((step_m + 1u) / 2u) * ((K + 127u) / 128u) * a_cl_mult;
    const uint32_t b_cls = ((K + 1u) / 2u) * b_cl_mult;

    auto assoc = [](uint32_t a, uint32_t b, uint32_t c) -> uint32_t {
        return (a & 7u) | ((b & 7u) << 3) | ((c & 7u) << 6);
    };
    auto brain_byte = [](uint32_t mask, bool en) -> uint32_t {
        return (mask & 0x3Fu) | (en ? 0xC0u : 0u);
    };

    auto build_core = [&](uint32_t eng, uint32_t col_base, uint32_t n_steps) -> MmeDesc {
        MmeDesc d{};
        d.act = 0u;
        d.engine = eng;
        auto& w = d.words;
        w.fill(0u);
        const bool do_reuse_b = (m_steps > 1u) && (b_cls <= 2560u);
        const bool do_reuse_a = !do_reuse_b && (m_steps == 1u) && (n_steps > 1u) && (a_cls <= 2560u);
        const uint32_t col_stride = 1024u;

        // Brains (0xB028..0xB02C)
        w[8] = brain_byte(do_reuse_a ? 2u : 0u, true) |
               (brain_byte(do_reuse_b ? 1u : 0u, true) << 8) |
               (brain_byte(0u, true) << 16) | (brain_byte(0u, true) << 24);
        w[9] = brain_byte(0u, true) | (brain_byte(0u, true) << 8) | 0x00C20000u;

        // Header (0xB030..0xB034): trans_a=1, trans_b=0, dtype_in=FP8_143(12), dtype_out=BF16(9)
        w[10] = 1u | (0x01u << 11) | (0x1Eu << 16) | (1u << 21) | (1u << 22) | (12u << 24) | (9u << 28);
        w[11] = (1u << 16) | (2u << 24);
        w[12] = 0x10759C3Fu;
        w[13] = 0x10359CBFu;

        // Tensor A (word 14)
        const uint32_t a_mat = M * K;
        w[14 + 0]  = K;      w[14 + 1]  = a_mat; w[14 + 2]  = a_mat; w[14 + 3]  = a_mat; w[14 + 4]  = a_mat;
        w[14 + 5]  = 0u;     w[14 + 6]  = (m_steps > 1u) ? (128u * K) : 0u;
        w[14 + 7]  = 0u;     w[14 + 8]  = a_mat; w[14 + 9]  = a_mat;
        w[14 + 10] = K;      w[14 + 11] = a_mat; w[14 + 12] = a_mat; w[14 + 13] = a_mat;
        w[14 + 14] = 2u * K; w[14 + 15] = a_mat; w[14 + 16] = a_mat; w[14 + 17] = a_mat;

        // Tensor B (word 36): FP8 !trans_b (roi_size[0]=128, spatial_stride=2*N, loop_stride[0]=col_stride)
        const uint32_t b_mat = K * N;
        w[36 + 0]  = N;          w[36 + 1]  = b_mat; w[36 + 2]  = b_mat; w[36 + 3]  = b_mat; w[36 + 4]  = b_mat;
        w[36 + 5]  = col_stride; w[36 + 6]  = 0u;    w[36 + 7]  = 0u;    w[36 + 8]  = b_mat; w[36 + 9]  = b_mat;
        w[36 + 10] = 128u;       w[36 + 11] = b_mat; w[36 + 12] = b_mat; w[36 + 13] = b_mat;
        w[36 + 14] = 2u * N;     w[36 + 15] = b_mat; w[36 + 16] = b_mat; w[36 + 17] = b_mat;

        // Tensor COUT (word 58)
        const uint32_t c_mat = M * N;
        w[58 + 0]  = N;          w[58 + 1]  = c_mat; w[58 + 2]  = c_mat; w[58 + 3]  = c_mat; w[58 + 4]  = c_mat;
        w[58 + 5]  = col_stride; w[58 + 6]  = (m_steps > 1u) ? (128u * N) : 0u;
        w[58 + 7]  = 0u;         w[58 + 8]  = c_mat; w[58 + 9]  = c_mat;
        w[58 + 10] = 256u;       w[58 + 11] = c_mat; w[58 + 12] = c_mat; w[58 + 13] = c_mat;
        w[58 + 14] = N;          w[58 + 15] = c_mat; w[58 + 16] = c_mat; w[58 + 17] = c_mat;

        // Sync object (word 80)
        w[80] = 0x0001BF7Fu;
        w[82] = 0x80000001u;
        w[84] = 0x80000001u;

        // AGU_IN (word 85): SB0 = A rows {0, K}; SB{2,3,4,1} = FP8 4w1h 2 fcd strips/half x 2 K-rows
        w[85 + 0u * 10u + 1u * 5u + 1u] = K;
        constexpr uint32_t kBSbs[4] = {2u, 3u, 4u, 1u};
        for (uint32_t sl = 0u; sl < 2u; ++sl) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t fcd_idx = sl * 2u + (i / 2u);
                const uint32_t row_off = (i % 2u) * N;
                w[85 + kBSbs[i] * 10u + sl * 5u + 0u] = col_base + fcd_idx * 128u;
                w[85 + kBSbs[i] * 10u + sl * 5u + 1u] = row_off;
            }
        }
        w[135] = ((step_m + 1u) / 2u) - 1u;  // spatial_size_a
        w[136] = (K / 2u) - 1u;              // spatial_size_b (FP8 2-row interleave)

        // AGU_COUT (word 137)
        w[137 + 0u * 10u + 0u * 5u + 0u] = col_base + 0u;
        w[137 + 1u * 10u + 0u * 5u + 0u] = col_base + 128u;
        w[137 + 0u * 10u + 1u * 5u + 0u] = col_base + 256u;
        w[137 + 1u * 10u + 1u * 5u + 0u] = col_base + 384u;
        w[157] = step_m - 1u;

        // CONV, OUTER_LOOP, SB_REPEAT, FP8_BIAS, RATE_LIMITER
        w[158] = ((m_steps - 1u) & 0xFFu) | (((n_steps - 1u) & 0xFFu) << 8);
        w[159] = assoc(1u, 5u, 1u) | (assoc(5u, 0u, 0u) << 16);  // dim0=M(A1,C1), dim1=N(B0,C0)
        w[160] = assoc(5u, 5u, 2u) | (assoc(5u, 5u, 3u) << 16);
        w[161] = assoc(5u, 5u, 4u);
        uint32_t sb_rep = 0u;
        if (do_reuse_a) sb_rep |= ((n_steps - 1u) & 0xFFu);
        if (do_reuse_b) sb_rep |= (((m_steps - 1u) & 0xFFu) << 8);
        w[163] = sb_rep;
        w[164] = (7u & 0xFu) | ((7u & 0xFu) << 4) | ((7u & 0x1Fu) << 8);
        w[165] = kRateLimiter;
        return d;
    };

    MmeTemplate t;
    t.name = "fp8_w2_4w1h_" + std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N);
    if (n0 > 0u) {
        t.descs.push_back(build_core(0u, 0u, n0));
        ++t.signal_count;
        t.engine_mask |= 1u;
    }
    if (n1 > 0u) {
        t.descs.push_back(build_core(1u, 512u, n1));
        ++t.signal_count;
        t.engine_mask |= 2u;
    }
    return t;
}


bool DirectRuntime::ensure_scal_config(const std::string& explicit_path) {
    if (!explicit_path.empty() && std::filesystem::exists(explicit_path)) {
        setenv("SCAL_CONFIG_FILE_PATH", explicit_path.c_str(), 1);
        setenv("SCAL_CFG_FILE_PATH", explicit_path.c_str(), 1);
        return true;
    }
    if (const char* cur = std::getenv("SCAL_CONFIG_FILE_PATH"); cur && cur[0] != '\0') {
        setenv("SCAL_CFG_FILE_PATH", cur, 1);
        return true;
    }
    if (const char* cur = std::getenv("SCAL_CFG_FILE_PATH"); cur && cur[0] != '\0') {
        setenv("SCAL_CONFIG_FILE_PATH", cur, 1);
        return true;
    }
    std::vector<std::filesystem::path> cands;
    {
        std::error_code ec;
        const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (!ec && !exe.empty()) {
            const auto exe_dir = exe.parent_path();
            cands.push_back(exe_dir.parent_path() / "tools" / "scal-g2m.json");
            cands.push_back(exe_dir / "tools" / "scal-g2m.json");
        }
    }
    cands.emplace_back("tools/scal-g2m.json");
    cands.emplace_back("../tools/scal-g2m.json");
    cands.emplace_back(G2M_SOURCE_DIR "/tools/scal-g2m.json");
    for (const auto& p : cands) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            const std::string sp = p.string();
            setenv("SCAL_CONFIG_FILE_PATH", sp.c_str(), 1);
            setenv("SCAL_CFG_FILE_PATH", sp.c_str(), 1);
            return true;
        }
    }
    return false;
}

DirectRuntime::DirectRuntime(const Device& dev) : impl_(std::make_unique<Impl>()) {
    auto& s = *impl_;
    set_options(Options{});
    s.dev_id = dev.id();
    synDeviceInfoV2 info{};
    check(synDeviceGetInfoV2(s.dev_id, &info), "direct_mme synDeviceGetInfoV2");
    s.fd = int(info.fd);
    s.sram_base = info.sramBaseAddress;
    s.sram_size = info.sramSize;

    if (scal_get_handle_from_fd(s.fd, &s.scal) || !s.scal)
        throw std::runtime_error("direct_mme: scal_get_handle_from_fd failed");
    s.sram_usable = s.sram_size;
    if (const uint32_t scal_sram = scal_get_sram_size(s.scal); scal_sram > 0 && uint64_t(scal_sram) < s.sram_size)
        s.sram_usable = scal_sram;
    if (scal_get_stream_handle_by_name(s.scal, "mme_attention0", &s.stream))
        throw std::runtime_error("direct_mme: stream 'mme_attention0' not found (set SCAL_CFG_FILE_PATH=tools/scal-g2m.json)");
    if (scal_get_pool_handle_by_name(s.scal, "host_shared", &s.host_pool) ||
        scal_get_pool_handle_by_name(s.scal, "hbm_shared", &s.hbm_pool) ||
        scal_get_pool_handle_by_name(s.scal, "hbm_binary", &s.bin_pool))
        throw std::runtime_error("direct_mme: missing SCAL memory pools");
    if (scal_allocate_buffer(s.host_pool, kOwnRing, &s.cmd_buf))
        throw std::runtime_error("direct_mme: cannot allocate 64 KiB command buffer");
    scal_buffer_info_t mem{};
    if (scal_buffer_get_info(s.cmd_buf, &mem) || !mem.host_address)
        throw std::runtime_error("direct_mme: cmd_buf info failed");
    std::memset(mem.host_address, 0, kOwnRing);
    if (scal_stream_set_commands_buffer(s.stream, s.cmd_buf))
        throw std::runtime_error("direct_mme: scal_stream_set_commands_buffer failed");

    struct { scal_stream_info_t info; unsigned char pad[512]; } st{};
    if (scal_stream_get_info(s.stream, &st.info))
        throw std::runtime_error("direct_mme: scal_stream_get_info failed");
    s.sub_align = st.info.submission_alignment;
    s.cmd_align = st.info.command_alignment;
    s.commands = mem.host_address;

    if (scal_get_host_fence_counter_handle_by_name(s.scal, "mme_attention_fence0", &s.fence))
        throw std::runtime_error("direct_mme: fence 'mme_attention_fence0' not found");
    struct { scal_host_fence_counter_info_t info; unsigned char pad[512]; } fi{};
    if (scal_host_fence_counter_get_info(s.fence, &fi.info) || fi.info.sm != 2)
        throw std::runtime_error("direct_mme: bad host fence info");
    s.host_sob = fi.info.so_index;
    s.host_counter = fi.info.ctr;
    s.host_req_counter = fi.info.request_counter;

    scal_so_pool_handle_t sos = nullptr;
    scal_monitor_pool_handle_t mons = nullptr;
    if (scal_get_so_pool_handle_by_name(s.scal, "mme_attention_sos", &sos) ||
        scal_get_so_monitor_handle_by_name(s.scal, "mme_attention_monitors", &mons))
        throw std::runtime_error("direct_mme: private SOB/monitor pools not found");
    struct { scal_so_pool_info info; char pad[512]; } si{};
    struct { scal_monitor_pool_info info; char pad[512]; } mi{};
    if (scal_so_pool_get_info(sos, &si.info) || scal_monitor_pool_get_info(mons, &mi.info))
        throw std::runtime_error("direct_mme: SOB/monitor pool info failed");
    if (si.info.smIndex != 2 || mi.info.smIndex != 2 || si.info.size < 8 || mi.info.size < 64)
        throw std::runtime_error("direct_mme: unexpected SOB/monitor pool geometry");
    s.sob_base = si.info.baseIdx;
    s.sob_count = si.info.size;
    s.mon_base = mi.info.baseIdx;
    s.mon_count = mi.info.size;
    s.host_sob_addr64 = mmDCORE2_SYNC_MNGR_OBJS_BASE + uint64_t(s.host_sob) * 4ull;
    s.chain_sob = s.sob_base + s.sob_count - 1;
    s.gather_sob = s.sob_base + s.sob_count - 2;
    s.chain_mon_gather = s.mon_base + s.mon_count - 11;
    s.chain_mon_fence = s.mon_base + s.mon_count - 10;
    s.chain_mon_host = s.mon_base + s.mon_count - 9;
    s.chain_mon_both = s.mon_base + s.mon_count - 8;
    s.chain_mon_hcl = s.mon_base + s.mon_count - 6;
    s.chain_mon_hcl_fence = s.mon_base + s.mon_count - 5;
    s.chain_mon_hcl_host = s.mon_base + s.mon_count - 3;
    s.ensure_pdma_dyn_buf(512u << 10);

    // 2-iteration NOP+SOB warmup.
    const uint32_t cbytes = s.sub_align < 16 ? 16 : s.sub_align;
    for (uint32_t run = 0; run < 2; ++run) {
        auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(static_cast<char*>(s.commands) + run * cbytes);
        nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
        nop->padding_count = 0;
        auto* mk = reinterpret_cast<sched_arc_cmd_lbw_write_t*>(reinterpret_cast<char*>(nop) + 4);
        mk->opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        mk->dst_addr = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + s.host_sob * 4);
        mk->src_data = 0x80000001u;
        if (cbytes > 16) {
            auto* pad = reinterpret_cast<sched_arc_cmd_nop_t*>(reinterpret_cast<char*>(nop) + 16);
            pad->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            pad->padding_count = (cbytes - 16) / 4 - 1;
        }
        s.pi = (run + 1) * cbytes;
        s.submit();
        s.wait_fence(1);
    }
    s.run_start = s.pi;

    // Probe and pre-configure on-device SM2 SOB -> Scheduler ARC FENCE_WAIT(63) chaining.
    if (s.sob_count >= 16 && s.mon_count >= 1024 && st.info.scheduler_handle) {
        scal_control_core_info_t ci{};
        if (scal_control_core_get_info(st.info.scheduler_handle, &ci) == SCAL_SUCCESS &&
            ci.dccm_message_queue_address != 0) {
            s.sched_dccm_mq = ci.dccm_message_queue_address;
            sched_mon_exp_fence_t fmsg{};
            fmsg.opcode = MON_EXP_FENCE_UPDATE;
            fmsg.fence_id = Impl::kChainFenceId;
            const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
            const uint64_t chain_sob_addr64 = base + uint64_t(s.chain_sob) * 4ull;
            s.begin();
            s.cfg_chain_monitor_1(s.chain_mon_gather, s.gather_sob, chain_sob_addr64, 0x80000001u);
            s.cfg_chain_monitor_1(s.chain_mon_fence, s.chain_sob, s.sched_dccm_mq, fmsg.raw);
            s.cfg_chain_monitor_1(s.chain_mon_host, s.chain_sob, s.host_sob_addr64, 0x80000001u);
            s.cfg_chain_monitor_2(s.chain_mon_both, s.chain_sob, s.sched_dccm_mq, fmsg.raw,
                                  s.host_sob_addr64, 0x80000001u);
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_fence, s.chain_sob, 1);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.fence_wait(Impl::kChainFenceId, 1);
            // Self-test gather_sob -> chain_mon_gather -> chain_sob(+1) join with 2-credit fence63:
            s.lbw(base + s.gather_sob * 4, 0);
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_fence, s.chain_sob, 2);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.lbw(base + s.gather_sob * 4, 0x80000001u);
            s.arm_only(s.chain_mon_gather, s.gather_sob, 1);
            s.fence_wait(Impl::kChainFenceId, 1);
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_both, s.chain_sob, 1);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.fence_wait(Impl::kChainFenceId, 1);
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_host, s.chain_sob, 1);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.submit();
            s.wait_fence(2, 2000000, "init_chain_selftest");
            s.chain_enabled = true;
        }
    }

    // Probe and hardware self-test Tier-2 SM2 <-> SM3 LongSO HCL bridge (requires scal-g2m.json SM3 pools).
    if (s.chain_enabled) {
        scal_so_pool_handle_t long_sos = nullptr;
        scal_monitor_pool_handle_t sm3_mons = nullptr;
        scal_so_pool_handle_t wa_sos = nullptr;
        if (scal_get_so_pool_handle_by_name(s.scal, "mme_attention_long_sos", &long_sos) == SCAL_SUCCESS &&
            scal_get_so_monitor_handle_by_name(s.scal, "mme_attention_sm3_monitors", &sm3_mons) == SCAL_SUCCESS &&
            scal_get_so_pool_handle_by_name(s.scal, "sos_pool_long_monitor_wa", &wa_sos) == SCAL_SUCCESS) {
            struct { scal_so_pool_info info; char pad[512]; } lsi{}, wasi{};
            struct { scal_monitor_pool_info info; char pad[512]; } smi{};
            if (scal_so_pool_get_info(long_sos, &lsi.info) == SCAL_SUCCESS &&
                scal_monitor_pool_get_info(sm3_mons, &smi.info) == SCAL_SUCCESS &&
                scal_so_pool_get_info(wa_sos, &wasi.info) == SCAL_SUCCESS &&
                lsi.info.smIndex == 3 && smi.info.smIndex == 3 &&
                (lsi.info.baseIdx % 8) == 0 && (smi.info.baseIdx % 8) == 0 &&
                smi.info.size >= 4) {
                s.hcl_out_long_so = lsi.info.baseIdx;
                s.hcl_out_long_so_addr64 = mmDCORE3_SYNC_MNGR_OBJS_BASE + uint64_t(s.hcl_out_long_so) * 4ull;
                s.hcl_wait_sm3_mon = smi.info.baseIdx;
                s.wa_sob_addr64 = mmDCORE0_SYNC_MNGR_OBJS_BASE + uint64_t(wasi.info.baseIdx) * 4ull;

                sched_mon_exp_fence_t fmsg63{};
                fmsg63.opcode = MON_EXP_FENCE_UPDATE;
                fmsg63.fence_id = Impl::kChainFenceId;

                const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
                const uint64_t sm3 = mmDCORE3_SYNC_MNGR_OBJS_BASE;
                s.begin();
                // Configure SM2 -> SM3 LongSO (+1 in 60-bit mode: 0x81000001) chain monitors.
                s.cfg_chain_monitor_1(s.chain_mon_hcl, s.chain_sob, s.hcl_out_long_so_addr64, 0x81000001u);
                s.cfg_chain_monitor_2(s.chain_mon_hcl_fence, s.chain_sob, s.hcl_out_long_so_addr64, 0x81000001u,
                                      s.sched_dccm_mq, fmsg63.raw);
                s.cfg_chain_monitor_2(s.chain_mon_hcl_host, s.chain_sob, s.hcl_out_long_so_addr64, 0x81000001u,
                                      s.host_sob_addr64, 0x80000001u);
                // Reset SM3 hcl_out_long_so to 0 (Op=0, Long=1, val=0 => 0x01000000).
                s.lbw(sm3 + s.hcl_out_long_so * 4, 0x01000000u);
                // Hardware self-test: SM2 chain_sob -> SM2 chain_mon_hcl -> SM3 LongSO(+1) -> SM3 LongMonitor(SW-67146) -> FENCE_WAIT(62)
                s.lbw(sm2 + s.chain_sob * 4, 0);
                s.arm_only(s.chain_mon_hcl, s.chain_sob, 1);
                s.lbw(sm2 + s.chain_sob * 4, 0x80000001u);
                s.emit_arm_sm3_long_monitor(s.hcl_out_long_so, 1);
                s.fence_wait(Impl::kHclWaitFenceId, 1);
                // Reset SM3 hcl_out_long_so back to 0 for live runs.
                s.lbw(sm3 + s.hcl_out_long_so * 4, 0x01000000u);
                s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
                s.submit();
                s.wait_fence(1, 2000000, "init_hcl_bridge_selftest");
                s.sm3_mon_configured_so = ~0u;
                s.sm3_mon_prev_target = 0;
                s.hcl_out_seq = 0;
                s.hcl_bridge_enabled = true;
            }
        }
    }
    s.ring_tracker.reset(s.pi, s.host_req_counter ? *s.host_req_counter : 0ull);
}

DirectRuntime::~DirectRuntime() = default;

void DirectRuntime::set_options(const Options& o) {
    auto& s = *impl_;
    s.opt = o;
}

const DirectRuntime::Options& DirectRuntime::options() const { return impl_->opt; }
uint64_t DirectRuntime::sram_base() const { return impl_->sram_base; }
uint64_t DirectRuntime::sram_size() const { return impl_->sram_size; }
uint64_t DirectRuntime::sram_usable() const { return impl_->sram_usable; }
uint32_t DirectRuntime::sob_base() const { return impl_->sob_base; }
uint32_t DirectRuntime::sob_count() const { return impl_->sob_count; }
uint32_t DirectRuntime::monitor_base() const { return impl_->mon_base; }
uint32_t DirectRuntime::monitor_count() const { return impl_->mon_count; }
uint32_t DirectRuntime::host_sob() const { return impl_->host_sob; }
uint32_t DirectRuntime::gather_sob() const { return impl_->gather_sob; }
uint32_t DirectRuntime::chain_sob() const { return impl_->chain_sob; }
const void* DirectRuntime::pdma_rx_data() const { return impl_->pdma_dyn_host; }
bool DirectRuntime::chain_enabled() const { return impl_->chain_enabled; }
uint64_t DirectRuntime::code_pool_used_bytes() const {
    return impl_->code_pool_alloc ? impl_->code_pool_alloc->used_bytes() : 0ull;
}
std::shared_ptr<DirectCodePoolAllocator> DirectRuntime::code_pool_allocator() const {
    return impl_->code_pool_alloc;
}
CodePoolStats DirectRuntime::code_pool_stats() const {
    return impl_->code_pool_alloc ? impl_->code_pool_alloc->stats() : CodePoolStats{};
}
uint64_t DirectRuntime::code_pool_evictions() const {
    return impl_->code_pool_alloc ? impl_->code_pool_alloc->eviction_count() : 0ull;
}
void DirectRuntime::set_code_pool_watermarks(CodePoolWatermarks wm) {
    if (impl_->code_pool_alloc) impl_->code_pool_alloc->set_watermarks(wm);
}
bool DirectRuntime::hcl_bridge_enabled() const { return impl_->hcl_bridge_enabled; }
uint32_t DirectRuntime::hcl_out_long_so() const { return impl_->hcl_out_long_so; }
uint64_t DirectRuntime::hcl_out_seq() const { return impl_->hcl_out_seq; }

static uint64_t upload_tpc_text_locked(DirectRuntime::Impl& s, const std::string& cache_key,
                                       std::span<const uint8_t> isa, const std::string& debug_name) {
    if (auto it = s.isa_cache.find(cache_key); it != s.isa_cache.end()) return it->second;
    const uint64_t cap = (uint64_t(isa.size()) + 65535) / 65536 * 65536;
    if (isa.empty() || isa.size() > 4 * 65536)
        throw std::runtime_error("direct_mme: TPC ISA size out of range: " + std::to_string(isa.size()));
    scal_buffer_handle_t buf = nullptr;
    if (scal_allocate_aligned_buffer(s.bin_pool, cap, 256, &buf))
        throw std::runtime_error("direct_mme: hbm_binary alloc failed");
    scal_buffer_info_t bi{};
    if (scal_buffer_get_info(buf, &bi) || !bi.device_address)
        throw std::runtime_error("direct_mme: hbm_binary info failed");
    void* host = nullptr;
    synStreamHandle upload = nullptr;
    check(synHostMalloc(s.dev_id, cap, 0, &host), "direct_mme isa synHostMalloc");
    check(synStreamCreateGeneric(&upload, s.dev_id, 0), "direct_mme isa synStreamCreateGeneric");
    std::memset(host, 0, cap);
    std::memcpy(host, isa.data(), isa.size());
    check(synMemCopyAsync(upload, reinterpret_cast<uintptr_t>(host), cap, bi.device_address, HOST_TO_DRAM),
          "direct_mme upload TPC ISA");
    check(synStreamSynchronize(upload), "direct_mme sync TPC ISA");
    synStreamDestroy(upload);
    synHostFree(s.dev_id, host, 0);
    s.isa_cache[cache_key] = bi.device_address;
    s.isa_names[bi.device_address] = debug_name.empty() ? cache_key : debug_name;
    return bi.device_address;
}

uint64_t DirectRuntime::load_tpc_elf(const std::string& obj_path) {
    auto& s = *impl_;
    std::lock_guard<std::mutex> lk(s.isa_mu);
    if (auto it = s.isa_cache.find(obj_path); it != s.isa_cache.end()) return it->second;
    const auto isa = extract_elf_text(obj_path);
    const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(isa.data()), isa.size());
    return upload_tpc_text_locked(s, obj_path, bytes, std::filesystem::path(obj_path).stem().string());
}

uint64_t DirectRuntime::load_tpc_binary(const std::string& cache_key, std::span<const uint8_t> text_bytes,
                                        const std::string& debug_name) {
    if (cache_key.empty())
        throw std::invalid_argument("direct_mme: load_tpc_binary empty cache_key");
    if (text_bytes.empty() || (text_bytes.size() % 16u) != 0u || text_bytes.size() > 4u * 65536u)
        throw std::invalid_argument("direct_mme: load_tpc_binary invalid text size: " +
                                    std::to_string(text_bytes.size()));
    auto& s = *impl_;
    std::lock_guard<std::mutex> lk(s.isa_mu);
    return upload_tpc_text_locked(s, cache_key, text_bytes, debug_name);
}

void DirectRuntime::copy_sync(uint64_t src, uint64_t dst, uint64_t bytes) const {
    synStreamHandle st = nullptr;
    check(synStreamCreateGeneric(&st, impl_->dev_id, 0), "direct_mme copy stream");
    check(synMemCopyAsync(st, src, bytes, dst, DRAM_TO_DRAM), "direct_mme copy");
    check(synStreamSynchronize(st), "direct_mme copy sync");
    synStreamDestroy(st);
}

void DirectRuntime::download_sync(uint64_t src_dev_addr, void* dst_host, size_t bytes) {
    pdma_d2h_sync(src_dev_addr, dst_host, bytes);
}

void DirectRuntime::pdma_d2h_sync(uint64_t src_dev_addr, void* dst_host, size_t bytes) {
    auto& s = *impl_;
    s.ensure_pdma_buf(bytes);
    s.ensure_ring_room(128u, "pdma_d2h_sync_ring");
    s.begin();
    s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, src_dev_addr, s.pdma_dev, uint32_t(bytes), s.host_sob);
    s.submit();
    s.wait_fence_own(1, Impl::kDefaultWaitTimeoutUs, "pdma_d2h_sync");
    std::memcpy(dst_host, s.pdma_host, bytes);
}

void DirectRuntime::pdma_h2d_sync(const void* src_host, uint64_t dst_dev_addr, size_t bytes) {
    auto& s = *impl_;
    s.ensure_pdma_buf(bytes);
    std::memcpy(s.pdma_host, src_host, bytes);
    s.ensure_ring_room(128u, "pdma_h2d_sync_ring");
    s.begin();
    s.emit_pdma_1(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, s.pdma_dev, dst_dev_addr, uint32_t(bytes), s.host_sob);
    s.submit();
    s.wait_fence_own(1, Impl::kDefaultWaitTimeoutUs, "pdma_h2d_sync");
}

void DirectRuntime::pdma_h2d_scatter_sync(std::span<const PdmaH2D> xfers) {
    if (xfers.empty()) return;
    auto& s = *impl_;
    size_t total = 0;
    for (const auto& x : xfers) total += (size_t(x.bytes) + 7) & ~size_t(7);
    s.ensure_pdma_buf(total);
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(xfers.size());
    size_t off = 0;
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        std::memcpy(static_cast<char*>(s.pdma_host) + off, x.src, x.bytes);
        ps.push_back({x.bytes, s.pdma_dev + off, x.dst});
        off += (size_t(x.bytes) + 7) & ~size_t(7);
    }
    if (ps.empty()) return;
    s.ensure_ring_room(uint32_t(((ps.size() + 1u) / 2u) * 64u + 128u), "pdma_h2d_scatter_sync_ring");
    s.begin();
    uint32_t sigs = 0;
    for (size_t i = 0; i < ps.size(); i += 2) {
        const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[i], cnt, s.host_sob);
        ++sigs;
    }
    s.submit();
    s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "pdma_h2d_scatter_sync");
}

void DirectRuntime::pdma_d2h_scatter_sync(std::span<const PdmaD2H> xfers) {
    if (xfers.empty()) return;
    auto& s = *impl_;
    size_t total = 0;
    for (const auto& x : xfers) total += (size_t(x.bytes) + 7) & ~size_t(7);
    s.ensure_pdma_buf(total);
    std::vector<sched_arc_pdma_commands_params_t> ps;
    std::vector<std::tuple<size_t, void*, uint32_t>> cp;
    ps.reserve(xfers.size());
    cp.reserve(xfers.size());
    size_t off = 0;
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        ps.push_back({x.bytes, x.src, s.pdma_dev + off});
        cp.push_back({off, x.dst, x.bytes});
        off += (size_t(x.bytes) + 7) & ~size_t(7);
    }
    if (ps.empty()) return;
    s.ensure_ring_room(uint32_t(((ps.size() + 1u) / 2u) * 64u + 128u), "pdma_d2h_scatter_sync_ring");
    s.begin();
    uint32_t sigs = 0;
    for (size_t i = 0; i < ps.size(); i += 2) {
        const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
        s.emit_pdma_batch(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, &ps[i], cnt, s.host_sob);
        ++sigs;
    }
    s.submit();
    s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "pdma_d2h_scatter_sync");
    for (const auto& [o, dst, nb] : cp) std::memcpy(dst, static_cast<const char*>(s.pdma_host) + o, nb);
}

void DirectRuntime::pdma_h2d_devva_scatter_sync(std::span<const PdmaDevVaXfer> xfers) {
    if (xfers.empty()) return;
    for (const auto& x : xfers) {
        if (x.bytes && (x.src_va == 0ull || x.dst_va == 0ull)) {
            throw std::invalid_argument("direct_mme: pdma_h2d_devva_scatter_sync null VA with non-zero bytes");
        }
    }
    auto& s = *impl_;
    constexpr uint32_t kMaxSingleB = 4u << 20;  // 4 MiB max per PDMA descriptor
    constexpr size_t kMaxBatchXfers = 512u;     // 256 Cmd2 (~14 KiB < 64 KiB ring budget)
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(std::min<size_t>(xfers.size(), kMaxBatchXfers));
    auto flush_ps = [&]() {
        if (ps.empty()) return;
        s.ensure_ring_room(uint32_t(((ps.size() + 1u) / 2u) * 64u + 128u), "pdma_h2d_devva_scatter_sync_ring");
        s.begin();
        uint32_t sigs = 0;
        for (size_t i = 0; i < ps.size(); i += 2) {
            const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[i], cnt, s.host_sob);
            ++sigs;
        }
        s.submit();
        s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "pdma_h2d_devva_scatter_sync");
        ps.clear();
    };
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        uint32_t rem = x.bytes;
        uint64_t src = x.src_va;
        uint64_t dst = x.dst_va;
        while (rem > 0) {
            const uint32_t take = std::min(rem, kMaxSingleB);
            ps.push_back({take, src, dst});
            src += take;
            dst += take;
            rem -= take;
            if (ps.size() >= kMaxBatchXfers) flush_ps();
        }
    }
    flush_ps();
}

// P2-B: Single-roundtrip combined PDMA TX. Copies host_xfers + any dirty ECB shadows from
// dirty_plans into pdma_host (8B-aligned), appends zero-copy devva_xfers (split <=4 MiB),
// submits ONE batch and waits once. pdma_dyn_buf (dyn MME code) and pdma_buf are distinct
// buffers, so appending DirectDynMmeSet::get_upload_xfer() entries never aliases staging.
void DirectRuntime::pdma_h2d_scatter_with_devva_sync(std::span<const PdmaH2D> host_xfers,
                                                     std::span<const PdmaDevVaXfer> devva_xfers,
                                                     std::span<DirectPlan* const> dirty_plans) {
    auto& s = *impl_;
    for (const auto& x : devva_xfers) {
        if (x.bytes && (x.src_va == 0ull || x.dst_va == 0ull)) {
            throw std::invalid_argument("direct_mme: pdma_h2d_scatter_with_devva_sync null VA with non-zero bytes");
        }
    }
    // Legacy (non-PDMA) patch mode: upload dirty ECB shadows through the async Synapse path
    // first, then exclude them from the combined PDMA staging below.
    std::span<DirectPlan* const> patch_plans = dirty_plans;
    if (!s.opt.pdma_patches && !patch_plans.empty()) {
        flush_patches(patch_plans);
        patch_plans = std::span<DirectPlan* const>{};
    }
    size_t total = 0;
    for (const auto& x : host_xfers) {
        if (!x.bytes) continue;
        total += (size_t(x.bytes) + 7) & ~size_t(7);
    }
    if (s.opt.pdma_patches) {
        for (DirectPlan* pl : dirty_plans) {
            if (!pl) continue;
            const auto& p = pl->impl();
            if (!p.any_dirty) continue;
            for (const PreparedEcb* ecb : p.dirty_ecbs) total += ecb->shadow.size();
        }
    }
    if (total > 0) s.ensure_pdma_buf(total);
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(host_xfers.size() + devva_xfers.size() + 8u);
    size_t off = 0;
    for (const auto& x : host_xfers) {
        if (!x.bytes) continue;
        std::memcpy(static_cast<char*>(s.pdma_host) + off, x.src, x.bytes);
        ps.push_back({x.bytes, s.pdma_dev + off, x.dst});
        off += (size_t(x.bytes) + 7) & ~size_t(7);
    }
    if (s.opt.pdma_patches) {
        for (DirectPlan* pl : dirty_plans) {
            if (!pl) continue;
            auto& p = pl->impl();
            if (!p.any_dirty) continue;
            std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                      [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
            size_t di = 0;
            while (di < p.dirty_ecbs.size()) {
                const uint64_t dst0 = p.dirty_ecbs[di]->code_dev_addr;
                const size_t src_off0 = off;
                uint64_t run_bytes = 0;
                while (di < p.dirty_ecbs.size() && p.dirty_ecbs[di]->code_dev_addr == dst0 + run_bytes) {
                    PreparedEcb* ecb = p.dirty_ecbs[di++];
                    std::memcpy(static_cast<char*>(s.pdma_host) + off, ecb->shadow.data(), ecb->shadow.size());
                    off += ecb->shadow.size();
                    run_bytes += ecb->shadow.size();
                    ecb->dirty = false;
                }
                ps.push_back({uint32_t(run_bytes), s.pdma_dev + src_off0, dst0});
            }
            p.dirty_ecbs.clear();
            p.any_dirty = false;
        }
    }
    constexpr uint32_t kMaxSingleB = 4u << 20;  // 4 MiB max per PDMA descriptor
    for (const auto& x : devva_xfers) {
        if (!x.bytes) continue;
        uint32_t rem = x.bytes;
        uint64_t src = x.src_va;
        uint64_t dst = x.dst_va;
        while (rem > 0) {
            const uint32_t take = std::min(rem, kMaxSingleB);
            ps.push_back({take, src, dst});
            src += take;
            dst += take;
            rem -= take;
        }
    }
    if (ps.empty()) return;
    // ONE begin/submit/wait in the common case (<= 512 xfers); chunk only when huge so the
    // 64 KiB SCAL command ring budget is never exceeded.
    constexpr size_t kMaxBatchXfers = 512u;
    for (size_t pos = 0; pos < ps.size(); pos += kMaxBatchXfers) {
        const size_t n = std::min(kMaxBatchXfers, ps.size() - pos);
        s.ensure_ring_room(uint32_t(((n + 1u) / 2u) * 64u + 128u), "pdma_h2d_scatter_with_devva_sync_ring");
        s.begin();
        uint32_t sigs = 0;
        for (size_t k = 0; k < n; k += 2) {
            const uint32_t cnt = uint32_t(std::min<size_t>(2, n - k));
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[pos + k], cnt, s.host_sob);
            ++sigs;
        }
        s.submit();
        s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "pdma_h2d_scatter_with_devva_sync");
    }
}

void DirectRuntime::pdma_d2h_devva_scatter_sync(std::span<const PdmaDevVaXfer> xfers) {
    if (xfers.empty()) return;
    for (const auto& x : xfers) {
        if (x.bytes && (x.src_va == 0ull || x.dst_va == 0ull)) {
            throw std::invalid_argument("direct_mme: pdma_d2h_devva_scatter_sync null VA with non-zero bytes");
        }
    }
    auto& s = *impl_;
    constexpr uint32_t kMaxSingleB = 4u << 20;
    constexpr size_t kMaxBatchXfers = 512u;
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(std::min<size_t>(xfers.size(), kMaxBatchXfers));
    auto flush_ps = [&]() {
        if (ps.empty()) return;
        s.ensure_ring_room(uint32_t(((ps.size() + 1u) / 2u) * 64u + 128u), "pdma_d2h_devva_scatter_sync_ring");
        s.begin();
        uint32_t sigs = 0;
        for (size_t i = 0; i < ps.size(); i += 2) {
            const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
            s.emit_pdma_batch(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, &ps[i], cnt, s.host_sob);
            ++sigs;
        }
        s.submit();
        s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "pdma_d2h_devva_scatter_sync");
        ps.clear();
    };
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        uint32_t rem = x.bytes;
        uint64_t src = x.src_va;
        uint64_t dst = x.dst_va;
        while (rem > 0) {
            const uint32_t take = std::min(rem, kMaxSingleB);
            ps.push_back({take, src, dst});
            src += take;
            dst += take;
            rem -= take;
            if (ps.size() >= kMaxBatchXfers) flush_ps();
        }
    }
    flush_ps();
}

uint32_t DirectRuntime::submit_pdma_d2h_devva_scatter(std::span<const PdmaDevVaXfer> xfers) {
    if (xfers.empty()) return 0u;
    for (const auto& x : xfers) {
        if (x.bytes && (x.src_va == 0ull || x.dst_va == 0ull)) {
            throw std::invalid_argument("direct_mme: submit_pdma_d2h_devva_scatter null VA with non-zero bytes");
        }
    }
    auto& s = *impl_;
    constexpr uint32_t kMaxSingleB = 4u << 20;
    constexpr size_t kMaxBatchXfers = 512u;
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(xfers.size());
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        uint32_t rem = x.bytes;
        uint64_t src = x.src_va;
        uint64_t dst = x.dst_va;
        while (rem > 0) {
            const uint32_t take = std::min(rem, kMaxSingleB);
            ps.push_back({take, src, dst});
            src += take;
            dst += take;
            rem -= take;
        }
    }
    if (ps.empty()) return 0u;
    if (ps.size() > kMaxBatchXfers) {
        // Drain excess synchronously and leave final chunk async so SCAL ring never overflows.
        const size_t sync_n = ps.size() - kMaxBatchXfers;
        size_t pos = 0;
        while (pos < sync_n) {
            const size_t n = std::min(kMaxBatchXfers, sync_n - pos);
            s.ensure_ring_room(uint32_t(((n + 1u) / 2u) * 64u + 128u), "submit_pdma_d2h_devva_scatter_drain_ring");
            s.begin();
            uint32_t sigs = 0;
            for (size_t i = 0; i < n; i += 2) {
                const uint32_t cnt = uint32_t(std::min<size_t>(2, n - i));
                s.emit_pdma_batch(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, &ps[pos + i], cnt, s.host_sob);
                ++sigs;
            }
            s.submit();
            s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "submit_pdma_d2h_devva_scatter_drain");
            pos += n;
        }
        ps.erase(ps.begin(), ps.begin() + ptrdiff_t(sync_n));
    }
    s.ensure_ring_room(uint32_t(((ps.size() + 1u) / 2u) * 64u + 128u), "submit_pdma_d2h_devva_scatter_ring");
    s.begin();
    uint32_t sigs = 0;
    for (size_t i = 0; i < ps.size(); i += 2) {
        const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
        s.emit_pdma_batch(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, &ps[i], cnt, s.host_sob);
        ++sigs;
    }
    s.submit();
    return sigs;
}

uint32_t DirectRuntime::submit_pdma_h2d_devva_scatter(std::span<const PdmaDevVaXfer> xfers) {
    if (xfers.empty()) return 0u;
    for (const auto& x : xfers) {
        if (x.bytes && (x.src_va == 0ull || x.dst_va == 0ull)) {
            throw std::invalid_argument("direct_mme: submit_pdma_h2d_devva_scatter null VA with non-zero bytes");
        }
    }
    auto& s = *impl_;
    constexpr uint32_t kMaxSingleB = 4u << 20;
    constexpr size_t kMaxBatchXfers = 512u;
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(xfers.size());
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        uint32_t rem = x.bytes;
        uint64_t src = x.src_va;
        uint64_t dst = x.dst_va;
        while (rem > 0) {
            const uint32_t take = std::min(rem, kMaxSingleB);
            ps.push_back({take, src, dst});
            src += take;
            dst += take;
            rem -= take;
        }
    }
    if (ps.empty()) return 0u;
    if (ps.size() > kMaxBatchXfers) {
        const size_t sync_n = ps.size() - kMaxBatchXfers;
        size_t pos = 0;
        while (pos < sync_n) {
            const size_t n = std::min(kMaxBatchXfers, sync_n - pos);
            s.ensure_ring_room(uint32_t(((n + 1u) / 2u) * 64u + 128u), "submit_pdma_h2d_devva_scatter_drain_ring");
            s.begin();
            uint32_t sigs = 0;
            for (size_t i = 0; i < n; i += 2) {
                const uint32_t cnt = uint32_t(std::min<size_t>(2, n - i));
                s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[pos + i], cnt, s.host_sob);
                ++sigs;
            }
            s.submit();
            s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "submit_pdma_h2d_devva_scatter_drain");
            pos += n;
        }
        ps.erase(ps.begin(), ps.begin() + ptrdiff_t(sync_n));
    }
    s.ensure_ring_room(uint32_t(((ps.size() + 1u) / 2u) * 64u + 128u), "submit_pdma_h2d_devva_scatter_ring");
    s.begin();
    uint32_t sigs = 0;
    for (size_t i = 0; i < ps.size(); i += 2) {
        const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[i], cnt, s.host_sob);
        ++sigs;
    }
    s.submit();
    return sigs;
}

uint64_t DirectRuntime::map_host_pcie(void* host_ptr, size_t bytes) {
    auto& s = *impl_;
    if (s.fd < 0 || !host_ptr || bytes == 0) return 0ull;
    return hlthunk_host_memory_map(s.fd, host_ptr, 0ull, uint64_t(bytes));
}

void DirectRuntime::unmap_host_pcie(uint64_t dev_va) {
    auto& s = *impl_;
    if (s.fd >= 0 && dev_va != 0ull) {
        hlthunk_memory_unmap(s.fd, dev_va);
    }
}

std::vector<float> DirectRuntime::interleave_f32_scales(std::span<const float> src) {
    if ((src.size() % 128) != 0) throw std::invalid_argument("interleave_f32_scales: size must be multiple of 128");
    std::vector<float> out(src.size());
    for (size_t base = 0; base < src.size(); base += 128) {
        for (size_t k = 0; k < 64; ++k) {
            out[base + k] = src[base + 2 * k];
            out[base + 64 + k] = src[base + 2 * k + 1];
        }
    }
    return out;
}

void DirectRuntime::enable_device_tick_profiler(uint32_t max_slots) {
    auto& s = *impl_;
    if (s.tick_prof && s.tick_prof->enabled) return;
    if (max_slots < 256u) max_slots = 256u;
    max_slots = (max_slots + 1u) & ~1u;
    auto tp = std::make_shared<Impl::TickProfState>();
    const uint64_t bytes = uint64_t(max_slots) * Impl::TickProfState::kSlotBytes;
    check(synDeviceMalloc(s.dev_id, bytes, 0, 0, &tp->dev_addr), "direct_mme tick_prof synDeviceMalloc");
    tp->enabled = true;
    tp->max_slots = max_slots;
    tp->sink_slot = max_slots - 1u;
    tp->dyn_base = tp->sink_slot / 2u;
    tp->static_meta.reserve(tp->dyn_base);
    tp->dyn_meta.reserve(tp->sink_slot - tp->dyn_base);
    s.tick_prof = std::move(tp);
    reset_device_tick_buffer();
}

bool DirectRuntime::device_tick_enabled() const {
    return impl_->tick_prof && impl_->tick_prof->enabled;
}

double DirectRuntime::device_tick_mhz() const {
    return impl_->tick_prof ? impl_->tick_prof->mhz : 49.97681;
}

void DirectRuntime::set_device_tick_mhz(double mhz) {
    if (impl_->tick_prof && mhz > 1.0 && mhz < 1000.0) impl_->tick_prof->mhz = mhz;
}

uint32_t DirectRuntime::device_tick_dropped() const {
    return impl_->tick_prof ? impl_->tick_prof->dropped : 0u;
}

void DirectRuntime::reset_device_tick_buffer() {
    auto& s = *impl_;
    if (!s.tick_prof || !s.tick_prof->enabled) return;
    auto& tp = *s.tick_prof;
    // Restore any previously rebound DirectPlans back to their original static slots so an
    // unrebound execution in the next capture can never overwrite an unrelated dynamic slot.
    for (auto& kv : tp.rebound_restorers) {
        if (kv.second) kv.second();
    }
    tp.rebound_restorers.clear();
    tp.dyn_used = 0;
    tp.dyn_meta.clear();
    tp.dropped = 0;
    constexpr uint32_t kChunkSlots = 512u;  // 128 KiB per chunk (never bloats SCAL host_pool pdma_buf!)
    std::vector<uint32_t> sent(size_t(kChunkSlots) * 64u, Impl::TickProfState::kSentinel);
    for (uint32_t base = 0u; base < tp.max_slots; base += kChunkSlots) {
        const uint32_t cnt = std::min(kChunkSlots, tp.max_slots - base);
        pdma_h2d_sync(sent.data(), tp.dev_addr + uint64_t(base) * Impl::TickProfState::kSlotBytes,
                      cnt * Impl::TickProfState::kSlotBytes);
    }
}

std::vector<DirectTickEvent> DirectRuntime::collect_device_ticks() {
    std::vector<DirectTickEvent> out;
    auto& s = *impl_;
    if (!s.tick_prof || !s.tick_prof->enabled) return out;
    auto& tp = *s.tick_prof;
    constexpr uint32_t kChunkSlots = 512u;
    std::vector<uint32_t> raw(size_t(kChunkSlots) * 64u, 0u);

    auto scan_range = [&](uint32_t slot_base, const std::vector<Impl::TickSlotMeta>& metas) {
        const uint32_t total = uint32_t(metas.size());
        for (uint32_t off = 0u; off < total; off += kChunkSlots) {
            const uint32_t cnt = std::min(kChunkSlots, total - off);
            pdma_d2h_sync(tp.dev_addr + uint64_t(slot_base + off) * Impl::TickProfState::kSlotBytes,
                          raw.data(), cnt * Impl::TickProfState::kSlotBytes);
            for (uint32_t j = 0u; j < cnt; ++j) {
                const auto& m = metas[size_t(off + j)];
                if (!m.alive) continue;
                const uint32_t* w = raw.data() + size_t(j) * 64u;
                const uint32_t n_eng = m.is_mme ? 2u : 24u;
                bool have_s = false, have_e = false;
                uint32_t s_anchor = 0u, e_anchor = 0u;
                int32_t s_min_d = 0, s_max_d = 0, e_min_d = 0, e_max_d = 0;
                for (uint32_t e = 0u; e < n_eng; ++e) {
                    if ((m.engine_mask & (1u << e)) == 0u) continue;
                    const uint32_t ts = w[e];
                    const uint32_t te = w[32u + e];
                    if (ts != Impl::TickProfState::kSentinel) {
                        if (!have_s) {
                            have_s = true;
                            s_anchor = ts;
                            s_min_d = s_max_d = 0;
                        } else {
                            const int32_t d = static_cast<int32_t>(ts - s_anchor);
                            if (d < s_min_d) s_min_d = d;
                            if (d > s_max_d) s_max_d = d;
                        }
                    }
                    if (te != Impl::TickProfState::kSentinel) {
                        if (!have_e) {
                            have_e = true;
                            e_anchor = te;
                            e_min_d = e_max_d = 0;
                        } else {
                            const int32_t d = static_cast<int32_t>(te - e_anchor);
                            if (d < e_min_d) e_min_d = d;
                            if (d > e_max_d) e_max_d = d;
                        }
                    }
                }
                if (have_s && (have_e || m.is_mme)) {
                    DirectTickEvent ev;
                    ev.plan_tag = m.plan_tag;
                    ev.op_name = m.op_name;
                    ev.is_mme = m.is_mme;
                    ev.is_dyn = m.is_dyn;
                    ev.stage_idx = m.stage_idx;
                    ev.active_engines = m.active_engines;
                    ev.slot_index = slot_base + off + j;
                    ev.t_start_min = s_anchor + static_cast<uint32_t>(s_min_d);
                    ev.t_start_max = s_anchor + static_cast<uint32_t>(s_max_d);
                    ev.t_end_min = have_e ? (e_anchor + static_cast<uint32_t>(e_min_d)) : ev.t_start_min;
                    ev.t_end_max = have_e ? (e_anchor + static_cast<uint32_t>(e_max_d)) : ev.t_start_max;
                    ev.has_end = have_e;
                    ev.valid = true;
                    out.push_back(std::move(ev));
                }
            }
        }
    };

    scan_range(0u, tp.static_meta);
    scan_range(tp.dyn_base, tp.dyn_meta);
    if (out.size() > 1u) {
        const uint32_t base_t = out[0].t_start_min;
        std::sort(out.begin(), out.end(), [base_t](const DirectTickEvent& a, const DirectTickEvent& b) {
            const int32_t da = static_cast<int32_t>(a.t_start_min - base_t);
            const int32_t db = static_cast<int32_t>(b.t_start_min - base_t);
            if (da != db) return da < db;
            return a.slot_index < b.slot_index;
        });
    }
    return out;
}

std::string resolve_tpc_obj_dir(const std::string& explicit_dir, const char* probe_obj_name) {
    namespace fs = std::filesystem;
    if (!explicit_dir.empty()) return explicit_dir;
    std::vector<fs::path> cands;
    std::error_code ec;
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !exe.empty()) {
        const fs::path exe_dir = exe.parent_path();
        cands.push_back(exe_dir.parent_path() / "tpc");
        cands.push_back(exe_dir / "tpc");
    }
    cands.emplace_back("tpc");
    cands.emplace_back("build/tpc");
    cands.emplace_back("../tpc");
#ifdef G2M_TPC_OBJ_DIR
    cands.emplace_back(G2M_TPC_OBJ_DIR);
#endif
    const bool has_probe = (probe_obj_name != nullptr && probe_obj_name[0] != '\0');
    for (const auto& dir : cands) {
        std::error_code cec;
        if (has_probe) {
            if (fs::exists(dir / probe_obj_name, cec)) return dir.string();
        } else {
            if (fs::is_directory(dir, cec)) return dir.string();
        }
    }
#ifdef G2M_TPC_OBJ_DIR
    return std::string(G2M_TPC_OBJ_DIR);
#else
    return "build/tpc";
#endif
}

}  // namespace g2m
