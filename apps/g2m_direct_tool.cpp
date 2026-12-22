// MME descriptor template capture & verification tool for g2m.
//   g2m_direct_tool capture <out_dir> [module_id]   Capture Phase 1 benchmark MME templates via Synapse.
//   g2m_direct_tool gemmtest <desc_dir> <name> [module_id]  Verify Direct MME bit-exactness vs Synapse.
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/numeric.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace g2m;
namespace fs = std::filesystem;

struct GemmSpec {
    std::string name;
    uint64_t M, K, N;
    DType a, b, out;
    bool tb;
    int bias_a = -1;
    int bias_b = -1;
    uint64_t B = 1;
    bool ta = false;
};

static std::vector<GemmSpec> specs() {
    std::vector<GemmSpec> v = {
        // Phase 1 overlap benchmark shapes:
        {"bench_mme_small", 64, 5120, 2304, DType::BF16, DType::BF16, DType::BF16, true},
        {"bench_mme_med",   128, 5120, 2304, DType::BF16, DType::BF16, DType::BF16, true},
        {"bench_mme_wide",  64, 5120, 5120, DType::BF16, DType::BF16, DType::BF16, true},
        // DSV4.1f LM Head (BF16 -> F32, transpose_b=true, head.weight [129280, 5120]):
        {"d_lmhead_t1",     1,  5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t4",     4,  5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t6",     6,  5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t8",     8,  5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        // DSV4.1f Prefill / Batched dense projections (M=128 BF16 -> BF16, transpose_b=false on dequantized tiles):
        {"p_wq_a_128",      128, 5120, 1280,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wq_b_128",      128, 1280, 32768, DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wkv_128",       128, 5120, 512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wo_b_128",      128, 8192, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh_w2_128",     128, 2304, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        // DSV4.1f DPxEP Batched Router gate.w (raw BF16 [384, 5120], tb=true -> F32 [TG, 384], ZERO dequant!):
        {"d_gate_t8",       8,   5120, 384,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_gate_t16",      16,  5120, 384,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_gate_t32",      32,  5120, 384,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_gate_t64",      64,  5120, 384,   DType::BF16, DType::BF16, DType::F32,  true},
        // DSV4.1f DPxEP SRAM-tiled Dense MME GEMMs (B=4, 8; BF16xBF16->BF16, tb=false on SRAM-dequantized tiles):
        {"d_wqb_t4",        4,   1280, 8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_t8",        8,   1280, 8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t4",        4,   4096, 1024,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t8",        8,   4096, 1024,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_t4",        4,   8192, 1280,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_t8",        8,   8192, 1280,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_t4",       4,   5120, 2304,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_t8",       8,   5120, 2304,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t4",        4,   2304, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t8",        8,   2304, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        // DSV4.1f Compressor raw BF16 [512, 5120], tb=true -> F32 [B, 512]:
        {"d_comp_t4",       4,   5120, 512,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_comp_t8",       8,   5120, 512,   DType::BF16, DType::BF16, DType::F32,  true},
        // DSV4.1f SRAM-pipelined Routed MXFP4 MoE MME tiles (15 MiB w13 x3, 11.25 MiB w2 x2, 22.5 MiB half/full):
        {"d_moe13_t16_n1536", 16, 5120, 1536, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe13_t32_n1536", 32, 5120, 1536, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe13_t64_n1536", 64, 5120, 1536, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe13_t16_n2304", 16, 5120, 2304, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe2_t16_n2560",  16, 2304, 2560, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe2_t32_n2560",  32, 2304, 2560, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe2_t64_n2560",  64, 2304, 2560, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe2_t16_n5120",  16, 2304, 5120, DType::BF16, DType::BF16, DType::BF16, false},
        // DSV4.1f Lossless MXFP4 -> FP8_152 Single-Tile SRAM MoE MME (w13=22.5MiB 1-tile, w2=11.25MiB 1-tile!):
        {"d_moe13_fp8_t8",    8,  5120, 4608, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe13_fp8_t16",   16, 5120, 4608, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe13_fp8_t32",   32, 5120, 4608, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe13_fp8_t64",   64, 5120, 4608, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe2_fp8_t8",     8,  2304, 5120, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe2_fp8_t16",    16, 2304, 5120, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe2_fp8_t32",    32, 2304, 5120, DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe2_fp8_t64",    64, 2304, 5120, DType::F8_152, DType::F8_152, DType::BF16, false},
        // Full-N zero-dequant BF16 HBM Direct MME for B=4, 8, 48 (C32, C64, DSpark C64!):
        {"d_wqb_full_t4",     4,  1280, 32768, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_full_t8",     8,  1280, 32768, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_full_t48",    48, 1280, 32768, DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t4",     4,  8192, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t8",     8,  8192, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t48",    48, 8192, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t4",    4,  5120, 4608,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t8",    8,  5120, 4608,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t48",   48, 5120, 4608,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t48",         48, 2304, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t48",         48, 4096, 1024,  DType::BF16, DType::BF16, DType::BF16, false},
        // DSpark (MTP 0-2, block_size=5, verify K=6) Direct MME templates:
        {"d_lmhead_t5",       5,  5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t12",      12, 5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t24",      24, 5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t40",      40, 5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_lmhead_t48",      48, 5120, 129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_markov_t1",       1,  256,  129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_markov_t2",       2,  256,  129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_markov_t4",       4,  256,  129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_markov_t8",       8,  256,  129280, DType::BF16, DType::BF16, DType::F32, true},
        {"d_gate_t6",         6,  5120, 384,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_gate_t48",        48, 5120, 384,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_gate_t96",        96, 5120, 384,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_gate_t192",       192, 5120, 384,   DType::BF16, DType::BF16, DType::F32, true},
        {"d_gate_t384",       384, 5120, 384,   DType::BF16, DType::BF16, DType::F32, true},
        {"d_mtpgate_t5",      5,  5120, 128,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_mtpgate_t40",     40, 5120, 128,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_mtpgate_t80",     80, 5120, 128,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_mtpgate_t160",    160, 5120, 128,   DType::BF16, DType::BF16, DType::F32, true},
        {"d_mtpgate_t320",    320, 5120, 128,   DType::BF16, DType::BF16, DType::F32, true},
        {"d_wqb_full_t5",     5,  1280, 32768,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_full_t6",     6,  1280, 32768,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_full_t12",    12, 1280, 32768,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_full_t24",    24, 1280, 32768,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_full_t40",    40, 1280, 32768,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t5",          5,  4096, 1024,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t6",          6,  4096, 1024,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t12",         12, 4096, 1024,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t24",         24, 4096, 1024,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_woa_t40",         40, 4096, 1024,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t5",     5,  8192, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t6",     6,  8192, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t12",    12, 8192, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t24",    24, 8192, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_full_t40",    40, 8192, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t5",    5,  5120, 4608,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t6",    6,  5120, 4608,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t12",   12, 5120, 4608,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t24",   24, 5120, 4608,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_full_t40",   40, 5120, 4608,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t5",          5,  2304, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t6",          6,  2304, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t12",         12, 2304, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t24",         24, 2304, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_t40",         40, 2304, 5120,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_comp_t6",         6,  5120, 512,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_comp_t12",        12, 5120, 512,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_comp_t24",        24, 5120, 512,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_comp_t48",        48, 5120, 512,    DType::BF16, DType::BF16, DType::F32, true},
        {"d_mainproj_t6",     6,  15360, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_mainproj_t12",    12, 15360, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_mainproj_t24",    24, 15360, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_mainproj_t48",    48, 15360, 5120,  DType::BF16, DType::BF16, DType::BF16, false},
        // Phase 4b Mega-Opt: Direct BF16 MME for wq_a, wkv, engram.wkv, idx.wq_b + overflow-proof t128 MTP FP8 MoE!
        {"d_wqa_t5",          5,  5120, 1280,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqa_t6",          6,  5120, 1280,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqa_t12",         12, 5120, 1280,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqa_t24",         24, 5120, 1280,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqa_t40",         40, 5120, 1280,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqa_t48",         48, 5120, 1280,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wkv_t5",          5,  5120, 512,    DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wkv_t6",          6,  5120, 512,    DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wkv_t12",         12, 5120, 512,    DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wkv_t24",         24, 5120, 512,    DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wkv_t40",         40, 5120, 512,    DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wkv_t48",         48, 5120, 512,    DType::BF16, DType::BF16, DType::BF16, false},
        {"d_engwkv_t6",       6,  6144, 25600,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_engwkv_t12",      12, 6144, 25600,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_engwkv_t24",      24, 6144, 25600,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_engwkv_t48",      48, 6144, 25600,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_idxqb_t6",        6,  1280, 4096,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_idxqb_t12",       12, 1280, 4096,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_idxqb_t24",       24, 1280, 4096,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_idxqb_t48",       48, 1280, 4096,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_moe13_fp8_t128",  128, 5120, 4608,  DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe2_fp8_t128",   128, 2304, 5120,  DType::F8_152, DType::F8_152, DType::BF16, false},
        // Phase 4d Mega-Opt: Direct SRAM MME Attention (QK & PV) + MME hc_mix_proj + overflow-proof t256 MTP MoE!
        {"d_att_qk_384_256",  384, 512,  256,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_att_pv_384_256",  384, 256,  512,   DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_att_qk_384_640",  384, 512,  640,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_att_pv_384_640",  384, 640,  512,   DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_att_qk_64_640",   64,  512,  640,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_att_pv_64_640",   64,  640,  512,   DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_att_qk_320_256",  320, 512,  256,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_att_pv_320_256",  320, 256,  512,   DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_hcmix_t5",        5,   20480, 24,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_hcmix_t6",        6,   20480, 24,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_hcmix_t12",       12,  20480, 24,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_hcmix_t24",       24,  20480, 24,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_hcmix_t40",       40,  20480, 24,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_hcmix_t48",       48,  20480, 24,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_moe13_fp8_t256",  256, 5120, 4608,  DType::F8_152, DType::F8_152, DType::BF16, false},
        {"d_moe2_fp8_t256",   256, 2304, 5120,  DType::F8_152, DType::F8_152, DType::BF16, false},
        // Phase 5: AngelSlim DS-V4.1-Flash-DFly2-B6 (block_size=6, 646-key SRAM attn, MTP fusion, fused hidden+attentive correction):
        {"d_att_qk_384_768",  384, 512,  768,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_att_pv_384_768",  384, 768,  512,   DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_att_qk_64_256",   64,  512,  256,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_att_pv_64_256",   64,  256,  512,   DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_mtpgate_t6",      6,   5120, 128,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_mtpgate_t48",     48,  5120, 128,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_mtpgate_t96",     96,  5120, 128,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_mtpgate_t192",    192, 5120, 128,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_mtpgate_t384",    384, 5120, 128,   DType::BF16,   DType::BF16,   DType::F32,  true},
        {"d_dfly_eh_t1",      1,   10240, 5120, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_eh_t2",      2,   10240, 5120, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_eh_t4",      4,   10240, 5120, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_eh_t8",      8,   10240, 5120, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t1",    1,   5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t2",    2,   5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t4",    4,   5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t6",    6,   5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t8",    8,   5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t12",   12,  5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t24",   24,  5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t48",   48,  5120, 12096, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcdn_t1",    1,   5120, 5120,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcdn_t2",    2,   5120, 5120,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcdn_t4",    4,   5120, 5120,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_dfly_hcdn_t8",    8,   5120, 5120,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_wqb_full_t1",     1,   1280, 32768, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_wqb_full_t2",     2,   1280, 32768, DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_woa_t1",          1,   4096, 1024,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_woa_t2",          2,   4096, 1024,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_wob_full_t1",     1,   8192, 5120,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_wob_full_t2",     2,   8192, 5120,  DType::BF16,   DType::BF16,   DType::BF16, false},
        {"d_lmhead_t2",       2,   5120, 129280, DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_lmhead_f8_t1",    1,   5120, 129280, DType::F8,    DType::F8,     DType::F32,  true},
        {"d_lmhead_f8_t2",    2,   5120, 129280, DType::F8,    DType::F8,     DType::F32,  true},
        {"d_lmhead_f8_t4",    4,   5120, 129280, DType::F8,    DType::F8,     DType::F32,  true},
        {"d_lmhead_f8_t8",    8,   5120, 129280, DType::F8,    DType::F8,     DType::F32,  true},
        // EAT Iter 1: T=128 Direct MME Prefill + L20 BF16 Compressor templates
        {"p_wo_a_128",        128, 4096,  1024,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_sh_w13_128",      128, 5120,  4608,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_engwkv_128",      128, 6144,  25600, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_idxqb_128",       128, 1280,  4096,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_hcmix_128",       128, 20480, 24,    DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_gate_128",        128, 5120,  384,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_comp_128",        128, 5120,  512,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_comp_bf16_128",   128, 5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_idxwk_64",        64,  512,   128,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_idxwk_128",       128, 512,   128,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_att_qk_512_256",  512, 512,   256,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_att_pv_512_256",  512, 256,   512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_att_qk_512_768",  512, 512,   768,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_att_pv_512_768",  512, 768,   512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_comp_bf16_t6",    6,   5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"d_comp_bf16_t12",   12,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"d_comp_bf16_t24",   24,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"d_comp_bf16_t48",   48,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        // EAT Iter 3: Direct MME Indexer dot-product shapes (iq [32*TW, 128] @ ik_tile [N, 128]^T -> SRAM F32)
        {"p_idx_dot_t8_1024", 256, 128,   1024,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_idx_dot_t8_2048", 256, 128,   2048,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_idx_dot_t6_4096", 192, 128,   4096,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_idx_dot_t6_8192", 192, 128,   8192,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_idx_dot_t3_8192", 96,  128,   8192,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_idx_dot_t2_8192", 64,  128,   8192,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_idx_dot_t1_8192", 32,  128,   8192,  DType::BF16,  DType::BF16,   DType::F32,  true},
        // EAT Iter 4: T=256 Direct MME Prefill shapes (halves 4K chunks 32->16 and runs DP8 256 in 1 chunk!)
        {"p_wq_a_256",        256, 5120,  1280,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wkv_256",         256, 5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wq_b_256",        256, 1280,  32768, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wo_a_256",        256, 4096,  1024,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wo_b_256",        256, 8192,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_sh_w13_256",      256, 5120,  4608,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_sh_w2_256",       256, 2304,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_engwkv_256",      256, 6144,  25600, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_idxqb_256",       256, 1280,  4096,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_hcmix_256",       256, 20480, 24,    DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_gate_256",        256, 5120,  384,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_comp_256",        256, 5120,  512,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_comp_bf16_256",   256, 5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_idxwk_256",       256, 512,   128,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_idx_dot_t16_1024",512, 128,   1024,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_idx_dot_t16_2048",512, 128,   2048,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_att_qk_64_512",   64,  512,   512,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_att_pv_64_512",   64,  512,   512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        // 4-card DP4xEP4 C64 (B_local=16: T_dec=16, T_drf=80/96, T_ver=96) + Long-Context T=512 Prefill templates:
        {"d_wqa_t16",         16,  5120,  1280,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wkv_t16",         16,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wqb_full_t16",    16,  1280,  32768, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_woa_t16",         16,  4096,  1024,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wob_full_t16",    16,  8192,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_sh13_full_t16",   16,  5120,  4608,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_sh2_t16",         16,  2304,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_engwkv_t16",      16,  6144,  25600, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_idxqb_t16",       16,  1280,  4096,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_hcmix_t16",       16,  20480, 24,    DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_comp_t16",        16,  5120,  512,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_comp_bf16_t16",   16,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"d_lmhead_t16",      16,  5120,  129280,DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_lmhead_f8_t16",   16,  5120,  129280,DType::F8,    DType::F8,     DType::F32,  true},
        {"d_wqa_t80",         80,  5120,  1280,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wkv_t80",         80,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wqb_full_t80",    80,  1280,  32768, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_woa_t80",         80,  4096,  1024,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wob_full_t80",    80,  8192,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_sh13_full_t80",   80,  5120,  4608,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_sh2_t80",         80,  2304,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_hcmix_t80",       80,  20480, 24,    DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_lmhead_t80",      80,  5120,  129280,DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_markov_t16",      16,  256,   129280,DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_wqa_t96",         96,  5120,  1280,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wkv_t96",         96,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wqb_full_t96",    96,  1280,  32768, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_woa_t96",         96,  4096,  1024,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_wob_full_t96",    96,  8192,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_sh13_full_t96",   96,  5120,  4608,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_sh2_t96",         96,  2304,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_engwkv_t96",      96,  6144,  25600, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_idxqb_t96",       96,  1280,  4096,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_hcmix_t96",       96,  20480, 24,    DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_comp_t96",        96,  5120,  512,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_comp_bf16_t96",   96,  5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"d_mainproj_t96",    96,  15360, 5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_lmhead_t96",      96,  5120,  129280,DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_dfly_eh_t16",     16,  10240, 5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t16",   16,  5120,  12096, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_dfly_hcin_t96",   96,  5120,  12096, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"d_dfly_hcdn_t16",   16,  5120,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wq_a_512",        512, 5120,  1280,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wkv_512",         512, 5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wq_b_512",        512, 1280,  32768, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wo_a_512",        512, 4096,  1024,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_wo_b_512",        512, 8192,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_sh_w13_512",      512, 5120,  4608,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_sh_w2_512",       512, 2304,  5120,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_engwkv_512",      512, 6144,  25600, DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_idxqb_512",       512, 1280,  4096,  DType::BF16,  DType::BF16,   DType::BF16, false},
        {"p_hcmix_512",       512, 20480, 24,    DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_gate_512",        512, 5120,  384,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_gate_1024",       1024,5120,  384,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_gate_2048",       2048,5120,  384,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_comp_512",        512, 5120,  512,   DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_comp_bf16_512",   512, 5120,  512,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_idxwk_512",       512, 512,   128,   DType::BF16,  DType::BF16,   DType::BF16, true},
        {"p_idx_dot_t16_4096",512, 128,   4096,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"p_idx_dot_t32_4096",1024,128,   4096,  DType::BF16,  DType::BF16,   DType::F32,  true},
        {"d_lmhead_f8_t12",   12,  5120,  129280,DType::F8,    DType::F8,     DType::F32,  true},
        {"d_lmhead_f8_t24",   24,  5120,  129280,DType::F8,    DType::F8,     DType::F32,  true},
        {"d_lmhead_f8_t40",   40,  5120,  129280,DType::F8,    DType::F8,     DType::F32,  true},
        {"d_lmhead_f8_t80",   80,  5120,  129280,DType::F8,    DType::F8,     DType::F32,  true},
        // Boost Prefill 20K-30K: Big-M Union Attention, True M=1024/2048 Dense, v41f Merged Projections, Hot MoE t512
        {"p_att_qk_512_512",     512,  512,   512,   DType::BF16, DType::BF16, DType::F32,  true},
        {"p_att_pv_512_512",     512,  512,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"p_att_qk_512_1024",    512,  512,   1024,  DType::BF16, DType::BF16, DType::F32,  true},
        {"p_att_pv_512_1024",    512,  1024,  512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"p_att_qk_1024_512",    1024, 512,   512,   DType::BF16, DType::BF16, DType::F32,  true},
        {"p_att_pv_1024_512",    1024, 512,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"p_att_qk_f8_512_512",  512,  512,   512,   DType::F8,   DType::F8,   DType::F32,  true,  7, 7},
        {"p_att_pv_f8_512_512",  512,  512,   512,   DType::F8,   DType::F8,   DType::BF16, false, 7, 7},
        {"p_hcmix_1024",         1024, 20480, 24,    DType::BF16, DType::BF16, DType::F32,  true},
        {"p_hcmix_2048",         2048, 20480, 24,    DType::BF16, DType::BF16, DType::F32,  true},
        {"p_comp_1024",          1024, 5120,  512,   DType::BF16, DType::BF16, DType::F32,  true},
        {"p_comp_2048",          2048, 5120,  512,   DType::BF16, DType::BF16, DType::F32,  true},
        {"p_comp_bf16_1024",     1024, 5120,  512,   DType::BF16, DType::BF16, DType::BF16, true},
        {"p_comp_bf16_2048",     2048, 5120,  512,   DType::BF16, DType::BF16, DType::BF16, true},
        {"p_idxwk_1024",         1024, 512,   128,   DType::BF16, DType::BF16, DType::BF16, true},
        {"p_idxwk_2048",         2048, 512,   128,   DType::BF16, DType::BF16, DType::BF16, true},
        {"p_sh_w2_1024",         1024, 2304,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh_w2_2048",         2048, 2304,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_engwkv_1024",        1024, 6144,  25600, DType::BF16, DType::BF16, DType::BF16, false},
        {"p_gate_4096",          4096, 5120,  384,   DType::BF16, DType::BF16, DType::F32,  true},
        {"p_idx_dot_f8_t32_4096",   1024, 128,   4096,  DType::F8,   DType::F8,   DType::F32,  true,  7, 7},
        {"p_idx_dot_t16_8192",      512,  128,   8192,  DType::BF16, DType::BF16, DType::F32,  true},
        {"p_idx_dot_bf16_t16_8192",     512,  128,   8192,  DType::BF16, DType::BF16, DType::BF16, true},
        {"p_idx_dot_bf16_t16_4096",     512,  128,   4096,  DType::BF16, DType::BF16, DType::BF16, true},
        {"p_idx_dot_f8_bf16_t32_8192",  1024, 128,   8192,  DType::F8,   DType::F8,   DType::BF16, true,  7, 7},
        {"p_idx_dot_f8_bf16_t16_8192",  512,  128,   8192,  DType::F8,   DType::F8,   DType::BF16, true,  7, 7},
        {"p_idx_dot_f8_bf16_t32_4096",  1024, 128,   4096,  DType::F8,   DType::F8,   DType::BF16, true,  7, 7},
        {"p_idx_dot_f8_bf16_t16_4096",  512,  128,   4096,  DType::F8,   DType::F8,   DType::BF16, true,  7, 7},
        {"p_idx_dot_f8_bf16_t8_4096",   256,  128,   4096,  DType::F8,   DType::F8,   DType::BF16, true,  7, 7},
        {"p_att_bgemm_qk_16_64_512",    64,   512,   512,   DType::BF16, DType::BF16, DType::F32,  true,  -1, -1, 16},
        {"p_att_bgemm_pv_16_64_512",    64,   512,   512,   DType::BF16, DType::BF16, DType::BF16, false, -1, -1, 16},
        {"p_att_bgemm_qk_8_64_512",     64,   512,   512,   DType::BF16, DType::BF16, DType::F32,  true,  -1, -1, 8},
        {"p_att_bgemm_pv_8_64_512",     64,   512,   512,   DType::BF16, DType::BF16, DType::BF16, false, -1, -1, 8},
        {"p_att_bgemm_qk_4_64_512",     64,   512,   512,   DType::BF16, DType::BF16, DType::F32,  true,  -1, -1, 4},
        {"p_att_bgemm_pv_4_64_512",     64,   512,   512,   DType::BF16, DType::BF16, DType::BF16, false, -1, -1, 4},
        // Hybrid TP4-Dense + EP4-MoE (16 heads / 2 O-groups / 32320 vocab / 768-1536 shared expert):
        {"p_att_bgemm_qk_16_16_512",    16,   512,   512,   DType::BF16, DType::BF16, DType::F32,  true,  -1, -1, 16},
        {"p_att_bgemm_pv_16_16_512",    16,   512,   512,   DType::BF16, DType::BF16, DType::BF16, false, -1, -1, 16},
        {"d_att_qk_16_256",             16,   512,   256,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_att_pv_16_256",             16,   256,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_att_qk_16_640",             16,   512,   640,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_att_pv_16_640",             16,   640,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_att_qk_16_512",             16,   512,   512,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_att_pv_16_512",             16,   512,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_att_qk_80_256",             80,   512,   256,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_att_pv_80_256",             80,   256,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_att_qk_96_256",             96,   512,   256,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_att_pv_96_256",             96,   256,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_att_qk_96_640",             96,   512,   640,   DType::BF16, DType::BF16, DType::F32,  true},
        {"d_att_pv_96_640",             96,   640,   512,   DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t4",                4,    1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t5",                5,    1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t6",                6,    1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t8",                8,    1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t12",               12,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t16",               16,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t24",               24,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t40",               40,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t48",               48,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t80",               80,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wqb_tp4_t96",               96,   1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t4",                4,    2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t5",                5,    2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t6",                6,    2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t8",                8,    2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t12",               12,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t16",               16,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t24",               24,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t40",               40,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t48",               48,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t80",               80,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_wob_tp4_t96",               96,   2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t4",               4,    5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t5",               5,    5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t6",               6,    5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t8",               8,    5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t12",              12,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t16",              16,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t24",              24,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t40",              40,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t48",              48,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t80",              80,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh13_tp4_t96",              96,   5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t1",                1,    768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t2",                2,    768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t4",                4,    768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t5",                5,    768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t6",                6,    768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t8",                8,    768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t12",               12,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t16",               16,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t24",               24,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t40",               40,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t48",               48,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t80",               80,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_sh2_tp4_t96",               96,   768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh2_tp4_128",               128,  768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh2_tp4_256",               256,  768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh2_tp4_512",               512,  768,   5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wqb_tp4_128",               128,  1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wqb_tp4_256",               256,  1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wqb_tp4_512",               512,  1280,  8192,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wob_tp4_128",               128,  2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wob_tp4_256",               256,  2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_wob_tp4_512",               512,  2048,  5120,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh13_tp4_128",              128,  5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh13_tp4_256",              256,  5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"p_sh13_tp4_512",              512,  5120,  1536,  DType::BF16, DType::BF16, DType::BF16, false},
        {"d_lmhead_tp4_t1",             1,    5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t4",             4,    5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t5",             5,    5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t6",             6,    5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t8",             8,    5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t12",            12,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t16",            16,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t24",            24,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t40",            40,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t48",            48,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t80",            80,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_t96",            96,   5120,  32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_markov_tp4_t1",             1,    256,   32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_markov_tp4_t2",             2,    256,   32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_markov_tp4_t4",             4,    256,   32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_markov_tp4_t8",             8,    256,   32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_markov_tp4_t16",            16,   256,   32320, DType::BF16, DType::BF16, DType::F32,  true},
        {"d_lmhead_tp4_f8_t1",          1,    5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t4",          4,    5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t6",          6,    5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t8",          8,    5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t12",         12,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t16",         16,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t24",         24,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t40",         40,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t48",         48,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t80",         80,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
        {"d_lmhead_tp4_f8_t96",         96,   5120,  32320, DType::F8,   DType::F8,   DType::F32,  true},
    };
    struct DenseOp { const char* op; uint64_t K, N; int bias_a, bias_b; };
    const DenseOp f8_ops[] = {
        {"wqa",     5120, 1280,   7, 11},
        {"wkv",     5120, 512,    7, 11},
        {"wqkv",    5120, 1792,   7, 11},
        {"wqb",     1280, 32768,  7, 11},
        {"woa",     4096, 1024,   7, 11},
        {"wob",     8192, 5120,   7, 11},
        {"sh13",    5120, 4608,   7, 11},
        {"sh2",     2304, 5120,   7, 11},
        {"engwkv",  6144, 25600,  7, 11},
        {"idxqb",   1280, 4096,   7, 11},
        {"wqb_tp4", 1280, 8192,   7, 11},
        {"wob_tp4", 2048, 5120,   7, 11},
        {"sh13_tp4",5120, 1536,   7, 11},
        {"sh2_tp4", 768,  5120,   7, 11},
    };
    const uint64_t dec_ms[] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 96, 192};
    const uint64_t pf_ms[]  = {128, 256, 512, 1024, 2048};
    for (const auto& op : f8_ops) {
        if (std::string(op.op) != "wqkv") {
            for (uint64_t M : dec_ms) {
                v.push_back({"d_" + std::string(op.op) + "_f8_t" + std::to_string(M),
                             M, op.K, op.N, DType::F8, DType::F8, DType::BF16, false, op.bias_a, op.bias_b});
            }
        }
        for (uint64_t M : pf_ms) {
            if (std::string(op.op) == "engwkv" && M == 2048) continue;
            v.push_back({"p_" + std::string(op.op) + "_f8_" + std::to_string(M),
                         M, op.K, op.N, DType::F8, DType::F8, DType::BF16, false, op.bias_a, op.bias_b});
        }
    }
    for (uint64_t M : {8ull, 16ull, 32ull, 64ull, 128ull, 256ull, 512ull}) {
        v.push_back({"d_moe13_f8_t" + std::to_string(M), M, 5120, 4608, DType::F8, DType::F8, DType::BF16, false, 7, 7});
        v.push_back({"d_moe2_f8_t"  + std::to_string(M), M, 2304, 5120, DType::F8, DType::F8, DType::BF16, false, 7, 7});
    }
    return v;
}

static fs::path dump_dir() {
    const char* l = std::getenv("HABANA_LOGS");
    const char* h = std::getenv("HOME");
    return fs::path(l && *l ? l : (std::string(h ? h : ".") + "/.habana_logs")) / "mme_debug";
}

static std::unique_ptr<Recipe> build_gemm(Device& dev, const GemmSpec& s, const std::string& key) {
    GraphBuilder g(dev);
    if (s.B > 1) {
        const auto a = s.ta ? g.input("a", s.a, {s.B, s.K, s.M}) : g.input("a", s.a, {s.B, s.M, s.K});
        const auto b = s.tb ? g.input("b", s.b, {s.B, s.N, s.K}) : g.input("b", s.b, {s.B, s.K, s.N});
        const auto c = g.input("c", s.out, {s.B, s.M, s.N});
        if (s.bias_a >= 0) g.fp8_bias(a, uint32_t(s.bias_a), 1.0);
        if (s.bias_b >= 0) g.fp8_bias(b, uint32_t(s.bias_b), 1.0);
        g.batch_gemm(a, b, c, s.ta, s.tb);
        return g.compile(key);
    }
    const auto a = s.ta ? g.input("a", s.a, {s.K, s.M}) : g.input("a", s.a, {s.M, s.K});
    const auto b = s.tb ? g.input("b", s.b, {s.N, s.K}) : g.input("b", s.b, {s.K, s.N});
    const auto c = g.input("c", s.out, {s.M, s.N});
    if (s.bias_a >= 0) g.fp8_bias(a, uint32_t(s.bias_a), 1.0);
    if (s.bias_b >= 0) g.fp8_bias(b, uint32_t(s.bias_b), 1.0);
    g.gemm(a, b, c, s.ta, s.tb);
    return g.compile(key);
}

static DType parse_dtype_str(const std::string& s) {
    if (s == "bf16" || s == "BF16") return DType::BF16;
    if (s == "f32" || s == "F32") return DType::F32;
    if (s == "f16" || s == "F16") return DType::F16;
    if (s == "f8" || s == "F8" || s == "f8_143" || s == "F8_143") return DType::F8;
    if (s == "f8_152" || s == "F8_152") return DType::F8_152;
    throw std::runtime_error("unknown dtype in manifest: " + s);
}

static std::vector<GemmSpec> load_manifest_specs(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("failed to open manifest: " + path);
    nlohmann::json j;
    ifs >> j;
    const nlohmann::json& arr = j.is_object() && j.contains("specs") ? j.at("specs") : j;
    if (!arr.is_array()) throw std::runtime_error("manifest must be a JSON array or {\"specs\": [...]}");
    std::vector<GemmSpec> out;
    out.reserve(arr.size());
    for (size_t idx = 0; idx < arr.size(); ++idx) {
        const auto& item = arr[idx];
        try {
            GemmSpec s{};
            s.name = item.at("name").get<std::string>();
            s.M = item.at("M").get<uint64_t>();
            s.K = item.at("K").get<uint64_t>();
            s.N = item.at("N").get<uint64_t>();
            if (s.M == 0 || s.K == 0 || s.N == 0) {
                throw std::runtime_error("M/K/N must all be > 0");
            }
            s.a = parse_dtype_str(item.value("a", "BF16"));
            s.b = parse_dtype_str(item.value("b", "BF16"));
            s.out = parse_dtype_str(item.value("out", "BF16"));
            s.ta = item.value("ta", false);
            s.tb = item.value("tb", false);
            s.bias_a = item.value("bias_a", -1);
            s.bias_b = item.value("bias_b", -1);
            s.B = item.value("B", uint64_t(1));
            if (s.B == 0) throw std::runtime_error("B must be > 0");
            out.push_back(std::move(s));
        } catch (const std::exception& e) {
            throw std::runtime_error("manifest entry[" + std::to_string(idx) + "]: " + e.what());
        }
    }
    return out;
}

static int cmd_capture(const std::string& root, int module_id, const std::string& manifest_path = {}) {
    setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
    setenv("PRINT_MME_DESCRIPTORS", "1", 1);
    set_recipe_cache_dir("");
    DirectRuntime::ensure_scal_config();

    const bool only_missing = (std::getenv("G2M_CAPTURE_ONLY_MISSING") != nullptr);
    const char* filter_env = std::getenv("G2M_CAPTURE_FILTER");
    const std::string filter = (filter_env && *filter_env) ? std::string(filter_env) : std::string();
    const auto spec_list = manifest_path.empty() ? specs() : load_manifest_specs(manifest_path);
    Device dev(module_id);
    const fs::path dd = dump_dir();
    for (const auto& s : spec_list) {
        if (!filter.empty() && s.name.find(filter) == std::string::npos) continue;
        const fs::path dir = fs::path(root) / s.name / "mme_debug";
        if (only_missing && fs::exists(dir) && !fs::is_empty(dir)) continue;
        fs::remove_all(dir);
        fs::create_directories(dir);
        if (fs::exists(dd))
            for (auto& e : fs::directory_iterator(dd)) fs::remove(e.path());
        (void)build_gemm(dev, s, "g2mcap_" + s.name);
        int n = 0;
        if (fs::exists(dd)) {
            for (auto& e : fs::directory_iterator(dd)) {
                fs::copy_file(e.path(), dir / e.path().filename(), fs::copy_options::overwrite_existing);
                fs::remove(e.path());
                ++n;
            }
        }
        std::printf("%-20s M=%llu K=%llu N=%llu -> %d descriptors in %s\n",
                    s.name.c_str(), (unsigned long long)s.M, (unsigned long long)s.K,
                    (unsigned long long)s.N, n, dir.c_str());
        if (n == 0) {
            std::fprintf(stderr, "ERROR: 0 descriptors captured (check HABANA_LOGS=%s)\n", dd.c_str());
            return 1;
        }
    }
    return 0;
}

static int cmd_gemmtest(const std::string& desc_dir, const std::string& name, int module_id) {
    GemmSpec s{};
    bool found = false;
    for (const auto& x : specs()) if (x.name == name) { s = x; found = true; }
    if (!found) { std::fprintf(stderr, "unknown spec %s\n", name.c_str()); return 2; }

    DirectRuntime::ensure_scal_config();
    Device dev(module_id);
    Stream st(dev);
    const uint64_t na = s.B * s.M * s.K, nb = s.B * s.K * s.N, nc = s.B * s.M * s.N;
    DeviceBuffer da(dev, na * dtype_bytes(s.a)), db(dev, nb * dtype_bytes(s.b)),
        dc(dev, nc * dtype_bytes(s.out)), dr(dev, nc * dtype_bytes(s.out));
    HostBuffer hb(dev, std::max({da.size(), db.size(), dc.size()}) + 4096);

    uint64_t seed = 12345;
    auto rnd = [&]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return float(int((seed >> 33) % 2001) - 1000) / 1000.f;
    };
    auto fill_buf = [&](DType dt, uint64_t n) {
        if (dt == DType::BF16) {
            for (uint64_t i = 0; i < n; ++i) hb.as<uint16_t>()[i] = to_bf16(rnd());
        } else if (dt == DType::F8_152) {
            // Valid normal FP8_152 values in [-2.0, +2.0] (exp 12..15, mant 0..3)
            for (uint64_t i = 0; i < n; ++i) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                uint8_t sgn = uint8_t((seed >> 63) << 7);
                uint8_t exp = uint8_t(12 + ((seed >> 58) & 3));
                uint8_t man = uint8_t((seed >> 56) & 3);
                hb.as<uint8_t>()[i] = uint8_t(sgn | (exp << 2) | man);
            }
        } else if (dt == DType::F8) {
            // Valid normal FP8_143 values (exp 4..7, mant 0..7)
            for (uint64_t i = 0; i < n; ++i) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                uint8_t sgn = uint8_t((seed >> 63) << 7);
                uint8_t exp = uint8_t(4 + ((seed >> 58) & 3));
                uint8_t man = uint8_t((seed >> 55) & 7);
                hb.as<uint8_t>()[i] = uint8_t(sgn | (exp << 3) | man);
            }
        }
    };
    fill_buf(s.a, na);
    st.upload(hb, 0, da, 0, da.size()); st.synchronize();
    fill_buf(s.b, nb);
    st.upload(hb, 0, db, 0, db.size()); st.synchronize();

    auto r = build_gemm(dev, s, "g2mgt_" + s.name);
    const std::vector<Binding> bd = {{"a", &da, 0}, {"b", &db, 0}, {"c", &dr, 0}};
    r->enqueue(st, bd);
    st.synchronize();

    DirectRuntime rt(dev);
    const auto tmpl = MmeTemplate::load_dir(desc_dir + "/" + name + "/mme_debug");
    DirectPlan plan(rt);
    plan.add_mme(tmpl, da.address(), db.address(), dc.address());
    plan.prepare();
    plan.run();
    double best_us = 1e30;
    for (int i = 0; i < 10; ++i) best_us = std::min(best_us, plan.run());

    uint64_t same = 0;
    if (s.out == DType::F32) {
        std::vector<float> c(nc), ref(nc);
        st.download(dc, 0, hb, 0, dc.size()); st.synchronize(); std::memcpy(c.data(), hb.data(), dc.size());
        st.download(dr, 0, hb, 0, dr.size()); st.synchronize(); std::memcpy(ref.data(), hb.data(), dr.size());
        double max_abs = 0.0;
        for (uint64_t i = 0; i < nc; ++i) {
            same += (std::memcmp(&c[i], &ref[i], 4) == 0);
            max_abs = std::max(max_abs, std::fabs(double(c[i]) - double(ref[i])));
        }
        std::printf("%s (F32): %zu descs, direct best %.1f us, bit-identical %.4f%% (%llu/%llu), max_abs=%.3e\n",
                    name.c_str(), tmpl.descs.size(), best_us, 100.0 * double(same) / double(nc),
                    (unsigned long long)same, (unsigned long long)nc, max_abs);
        return (same == nc || max_abs < 1e-4) ? 0 : 1;
    }
    std::vector<uint16_t> c(nc), ref(nc);
    st.download(dc, 0, hb, 0, dc.size()); st.synchronize(); std::memcpy(c.data(), hb.data(), dc.size());
    st.download(dr, 0, hb, 0, dr.size()); st.synchronize(); std::memcpy(ref.data(), hb.data(), dr.size());
    for (uint64_t i = 0; i < nc; ++i) same += (c[i] == ref[i]);
    std::printf("%s: %zu descs, direct best %.1f us, bit-identical %.4f%% (%llu/%llu)\n",
                name.c_str(), tmpl.descs.size(), best_us, 100.0 * double(same) / double(nc),
                (unsigned long long)same, (unsigned long long)nc);
    return same == nc ? 0 : 1;
}

static int cmd_sramtest(const std::string& desc_dir, const std::string& tpc_dir, int module_id) {
    DirectRuntime::ensure_scal_config();
    Device dev(module_id);
    // Anchor Synapse MME+TPC QMAN state once before DirectRuntime runs TPC/MME plans!
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    const uint64_t sb = rt.sram_base();
    const uint64_t ss = rt.sram_size();
    const uint64_t su = rt.sram_usable();
    std::printf("SRAM: base=0x%llx size=%.2f MiB usable=%.2f MiB | sobs=%u mons=%u\n",
                (unsigned long long)sb, double(ss) / (1024.0 * 1024.0), double(su) / (1024.0 * 1024.0),
                rt.sob_count(), rt.monitor_count());

    const uint64_t k_deq8 = rt.load_tpc_elf(tpc_dir + "/dsv41_mxfp8_deq_bf16_gaudi2.o");
    const uint64_t k_deq4 = rt.load_tpc_elf(tpc_dir + "/dsv41_mxfp4_deq_bf16_gaudi2.o");
    const uint64_t k_deq4_fp8 = rt.load_tpc_elf(tpc_dir + "/dsv41_mxfp4_deq_fp8_gaudi2.o");
    const uint64_t k_swig = rt.load_tpc_elf(tpc_dir + "/dsv41_bf16_swiglu_gaudi2.o");

    // Allocate dummy HBM buffers large enough for all tests
    DeviceBuffer d_w8(dev, 48ull << 20), d_s8(dev, 2ull << 20), d_tmp(dev, 24ull << 20);
    DeviceBuffer d_w4(dev, 64ull << 20), d_s4(dev, 4ull << 20);
    DeviceBuffer d_x(dev, 4ull << 20), d_y(dev, 4ull << 20), d_el(dev, 4096);
    std::printf("ADDRS: w8=0x%llx s8=0x%llx tmp=0x%llx x=0x%llx y=0x%llx k_deq8=0x%llx\n",
                (unsigned long long)d_w8.address(), (unsigned long long)d_s8.address(),
                (unsigned long long)d_tmp.address(), (unsigned long long)d_x.address(),
                (unsigned long long)d_y.address(), (unsigned long long)k_deq8);
    std::fflush(stdout);
    std::vector<int32_t> el(64, 0);
    for (int i = 0; i < 48; ++i) el[size_t(i)] = i % 4;
    rt.pdma_h2d_sync(el.data(), d_el.address(), el.size() * 4);
    std::printf("  [init pdma ok]\n"); std::fflush(stdout);

    auto t2 = [](uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
        DirectTpcTensor t; t.addr = addr; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
    };
    auto t3 = [](uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
        DirectTpcTensor t; t.addr = addr; t.dtype = dt; t.dims = 3; t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
    };
    auto t1 = [](uint64_t addr, DType dt, uint32_t d0) {
        DirectTpcTensor t; t.addr = addr; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
    };

    // Quick sanity: 1 tile deq8 -> HBM, then 1 tile deq8 -> SRAM, then 1 MME from SRAM
    {
        std::printf("  [sanity 1: deq8 -> HBM] "); std::fflush(stdout);
        DirectPlan pl(rt);
        DirectTpcTensor ts[3] = {
            t3(d_w8.address(), DType::U8, 32768, 1280, 1),
            t3(d_s8.address(), DType::U8, 32768, 40, 1),
            t2(d_tmp.address(), DType::BF16, 8192, 1280),
        };
        uint32_t srfs[3] = {0u, 0u, 3u};
        pl.add_tpc_grid(k_deq8, ts, srfs, {96u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl.prepare();
        double u = pl.run();
        std::printf("OK %.1f us\n", u); std::fflush(stdout);
    }
    {
        std::printf("  [sanity 2: deq8 -> SRAM 0x%llx] ", (unsigned long long)sb); std::fflush(stdout);
        DirectPlan pl(rt);
        DirectTpcTensor ts[3] = {
            t3(d_w8.address(), DType::U8, 32768, 1280, 1),
            t3(d_s8.address(), DType::U8, 32768, 40, 1),
            t2(sb, DType::BF16, 8192, 1280),
        };
        uint32_t srfs[3] = {0u, 0u, 3u};
        pl.add_tpc_grid(k_deq8, ts, srfs, {96u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl.prepare();
        double u = pl.run();
        std::printf("OK %.1f us\n", u); std::fflush(stdout);
    }
    {
        std::printf("  [sanity 3: MME reading SRAM] "); std::fflush(stdout);
        const auto tmpl = MmeTemplate::load_dir(desc_dir + "/d_wqb_t8/mme_debug");
        DirectPlan pl(rt);
        pl.add_mme(tmpl, d_x.address(), sb, d_y.address(), 0, -1, 0, -1);
        pl.prepare();
        double u = pl.run();
        std::printf("OK %.1f us\n", u); std::fflush(stdout);
    }
    auto bench = [&](DirectPlan& pl, int iters = 25) {
        pl.prepare();
        pl.run();
        double sum = 0, best = 1e30;
        for (int i = 0; i < iters; ++i) {
            double u = pl.run();
            sum += u; best = std::min(best, u);
        }
        return std::pair<double, double>(best, sum / double(iters));
    };

    // 1. Ping-pong SRAM MXFP8 dequant || MME for wq_b (B=8, 4 tiles x 20 MiB -> 40 MiB ping/pong)
    auto bench_dense_pp = [&](const char* label, const std::string& tmpl_name,
                              uint32_t K, uint32_t N_tot, uint32_t N_tile, uint32_t k_splits,
                              uint32_t G = 1, bool by_group = false) {
        const auto tmpl = MmeTemplate::load_dir(desc_dir + "/" + tmpl_name + "/mme_debug");
        const uint64_t tile_bytes = uint64_t(K) * N_tile * 2;
        if (tile_bytes * 2 > su) {
            std::printf("  %-24s SKIP (2x %.2f MiB > usable %.2f MiB)\n", label,
                        double(tile_bytes) / (1024.0 * 1024.0), double(su) / (1024.0 * 1024.0));
            return;
        }
        const uint64_t sram[2] = {sb, sb + ((tile_bytes + 4095) & ~4095ull)};
        const uint32_t n_tiles = by_group ? G : (N_tot / N_tile);
        const uint32_t deq_grid = (N_tile / 256) * k_splits;

        // A) Standalone dequant only (all tiles sequentially -> SRAM)
        double deq_best = 0;
        {
            DirectPlan pl(rt);
            int prev_sob = -1;
            uint32_t prev_cred = 0;
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                DirectTpcTensor ts[3] = {
                    t3(d_w8.address(), DType::U8, N_tot, K, G),
                    t3(d_s8.address(), DType::U8, N_tot, K / 32, G),
                    t2(sram[ti & 1], DType::BF16, N_tile, K),
                };
                uint32_t srfs[3] = {by_group ? 0u : ti * N_tile, by_group ? ti : 0u, k_splits};
                const int sig = (ti + 1 == n_tiles) ? -1 : int(ti);
                pl.add_tpc_grid(k_deq8, ts, srfs, {deq_grid, 1, 1, 1, 1}, 0, 24, prev_sob, prev_cred, sig);
                prev_sob = sig; prev_cred = std::min(24u, deq_grid);
            }
            deq_best = bench(pl).first;
        }
        // B) Full ping-pong overlapped TPC dequant || Direct MME
        double pp_best = 0, pp_avg = 0;
        {
            DirectPlan pl(rt);
            int sob_m[16];
            for (int i = 0; i < 16; ++i) sob_m[i] = -1;
            int next_sob = 0;
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                const uint32_t buf = ti & 1;
                const int w_deq = (ti >= 2) ? sob_m[ti - 2] : -1;
                const uint32_t wt_deq = (ti >= 2) ? tmpl.signal_count : 0u;
                const int s_deq = next_sob++;
                DirectTpcTensor ts[3] = {
                    t3(d_w8.address(), DType::U8, N_tot, K, G),
                    t3(d_s8.address(), DType::U8, N_tot, K / 32, G),
                    t2(sram[buf], DType::BF16, N_tile, K),
                };
                uint32_t srfs[3] = {by_group ? 0u : ti * N_tile, by_group ? ti : 0u, k_splits};
                pl.add_tpc_grid(k_deq8, ts, srfs, {deq_grid, 1, 1, 1, 1}, 0, 24, w_deq, wt_deq, s_deq);
                const int s_mme = (ti + 1 == n_tiles) ? -1 : next_sob++;
                sob_m[ti] = s_mme;
                pl.add_mme(tmpl, d_x.address(), sram[buf], d_y.address() + ti * 256 * 1024, 0,
                           s_deq, std::min(24u, deq_grid), s_mme);
            }
            auto r = bench(pl);
            pp_best = r.first; pp_avg = r.second;
        }
        // C) 4x chained (eliminates ~10 us host launch overhead -> true in-plan per-layer us!)
        double chain_per = 0;
        {
            DirectPlan pl(rt);
            // Measure 1x vs 4x identical plans via run_chain!
            DirectPlan pl2(rt), pl3(rt), pl4(rt);
            auto fill = [&](DirectPlan& p) {
                int sob_m[16];
                int next_sob = 0;
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    const uint32_t buf = ti & 1;
                    const int w_deq = (ti >= 2) ? sob_m[ti - 2] : -1;
                    const uint32_t wt_deq = (ti >= 2) ? tmpl.signal_count : 0u;
                    const int s_deq = next_sob++;
                    DirectTpcTensor ts[3] = {
                        t3(d_w8.address(), DType::U8, N_tot, K, G),
                        t3(d_s8.address(), DType::U8, N_tot, K / 32, G),
                        t2(sram[buf], DType::BF16, N_tile, K),
                    };
                    uint32_t srfs[3] = {by_group ? 0u : ti * N_tile, by_group ? ti : 0u, k_splits};
                    p.add_tpc_grid(k_deq8, ts, srfs, {deq_grid, 1, 1, 1, 1}, 0, 24, w_deq, wt_deq, s_deq);
                    const int s_mme = (ti + 1 == n_tiles) ? -1 : next_sob++;
                    sob_m[ti] = s_mme;
                    p.add_mme(tmpl, d_x.address(), sram[buf], d_y.address() + ti * 256 * 1024, 0,
                              s_deq, std::min(24u, deq_grid), s_mme);
                }
                p.prepare();
            };
            fill(pl); fill(pl2); fill(pl3); fill(pl4);
            DirectPlan* arr[4] = {&pl, &pl2, &pl3, &pl4};
            rt.run_chain(arr);
            double best4 = 1e30;
            for (int i = 0; i < 15; ++i) best4 = std::min(best4, rt.run_chain(arr));
            chain_per = best4 / 4.0;
        }
        std::printf("  %-24s (%ux %.1fMiB): deq=%.1f us | pp=%.1f (avg %.1f) us | chained=%.1f us/layer!\n",
                    label, n_tiles, double(tile_bytes) / (1024.0 * 1024.0), deq_best, pp_best, pp_avg, chain_per);
    };

    std::printf("\n=== 1. Dense MXFP8 SRAM Ping-Pong Dequant || Direct MME (B=8) ===\n");
    bench_dense_pp("wq_b (B=8, 4x8192)",  "d_wqb_t8",  1280, 32768, 8192, 3);
    bench_dense_pp("wo_a (B=8, 8x1024)",  "d_woa_t8",  4096, 1024,  1024, 6, 8, true);
    bench_dense_pp("wo_b (B=8, 4x1280)",  "d_wob_t8",  8192, 1280 * 4, 1280, 10);
    bench_dense_pp("sh13 (B=8, 2x2304)",  "d_sh13_t8", 5120, 4608,  2304, 4);
    bench_dense_pp("sh2  (B=8, 1x5120)",  "d_sh2_t8",  2304, 5120,  5120, 6);

    // 2. Routed MXFP4 MoE SRAM Ping-Pong Dequant || Direct MME!
    std::printf("\n=== 2. Routed MXFP4 MoE SRAM Ping-Pong Dequant || Direct MME ===\n");
    auto bench_moe_pp = [&](const char* label, const std::string& tmpl_name,
                            uint32_t K, uint32_t N_tot, uint32_t N_tile, uint32_t k_splits,
                            uint32_t num_exps, bool inactive_tail = false) {
        const auto tmpl = MmeTemplate::load_dir(desc_dir + "/" + tmpl_name + "/mme_debug");
        const uint64_t tile_bytes = uint64_t(K) * N_tile * 2;
        if (tile_bytes * 2 > su) {
            std::printf("  %-28s SKIP (2x %.2f MiB > usable %.2f MiB)\n", label,
                        double(tile_bytes) / (1024.0 * 1024.0), double(su) / (1024.0 * 1024.0));
            return;
        }
        const uint64_t sram[2] = {sb, sb + ((tile_bytes + 4095) & ~4095ull)};
        const uint32_t tiles_per_exp = N_tot / N_tile;
        const uint32_t total_tiles = num_exps * tiles_per_exp;
        const uint32_t deq_grid = (N_tile / 256) * k_splits;

        // Build 1 plan with up to 48 tiles (or chain multiple plans if > 36 tiles)
        const uint32_t max_tiles_per_plan = 36;
        const uint32_t exps_per_plan = std::max(1u, max_tiles_per_plan / tiles_per_exp);
        std::vector<std::unique_ptr<DirectPlan>> plans;
        for (uint32_t e0 = 0; e0 < num_exps; e0 += exps_per_plan) {
            const uint32_t e1 = std::min(num_exps, e0 + exps_per_plan);
            auto pl = std::make_unique<DirectPlan>(rt);
            int sob_m[64];
            int next_sob = 0;
            uint32_t t_idx = 0;
            const uint32_t n_local = (e1 - e0) * tiles_per_exp;
            for (uint32_t e = e0; e < e1; ++e) {
                for (uint32_t ti = 0; ti < tiles_per_exp; ++ti) {
                    const uint32_t buf = t_idx & 1;
                    const int w_deq = (t_idx >= 2) ? sob_m[t_idx - 2] : -1;
                    const uint32_t wt_deq = (t_idx >= 2) ? tmpl.signal_count : 0u;
                    const int s_deq = next_sob++;
                    DirectTpcTensor ts[4] = {
                        t3(d_w4.address(), DType::U8, N_tot, K / 2, 4),
                        t3(d_s4.address(), DType::U8, N_tot, K / 32, 4),
                        t1(d_el.address(), DType::I32, 64),
                        t2(sram[buf], DType::BF16, N_tile, K),
                    };
                    const int32_t slot_arg = inactive_tail ? int32_t(e) : -int32_t((e % 4) + 1);
                    uint32_t srfs[3] = {ti * N_tile, uint32_t(slot_arg), k_splits};
                    pl->add_tpc_grid(k_deq4, ts, srfs, {deq_grid, 1, 1, 1, 1}, 0, 24, w_deq, wt_deq, s_deq);
                    const int s_mme = (t_idx + 1 == n_local) ? -1 : next_sob++;
                    sob_m[t_idx] = s_mme;
                    pl->add_mme(tmpl, d_x.address(), sram[buf], d_y.address(), 0,
                                s_deq, std::min(24u, deq_grid), s_mme);
                    ++t_idx;
                }
            }
            pl->prepare();
            plans.push_back(std::move(pl));
        }
        std::vector<DirectPlan*> ptrs;
        for (auto& p : plans) ptrs.push_back(p.get());
        rt.run_chain(ptrs);
        double best = 1e30, sum = 0;
        for (int i = 0; i < 15; ++i) {
            double u = rt.run_chain(ptrs);
            best = std::min(best, u); sum += u;
        }
        std::printf("  %-28s (%2u exp x %u tiles=%.1fMiB, %zu plans): best=%.1f us (%.1f us/exp) avg=%.1f us\n",
                    label, num_exps, tiles_per_exp, double(tile_bytes) / (1024.0 * 1024.0),
                    plans.size(), best, best / double(num_exps), sum / 15.0);
    };

    bench_moe_pp("w13 M=16 N=1536 (3t, 16e)",  "d_moe13_t16_n1536", 5120, 4608, 1536, 4, 16);
    bench_moe_pp("w13 M=16 N=1536 (3t, 48e)",  "d_moe13_t16_n1536", 5120, 4608, 1536, 4, 48);
    bench_moe_pp("w13 M=32 N=1536 (3t, 48e)",  "d_moe13_t32_n1536", 5120, 4608, 1536, 4, 48);
    bench_moe_pp("w13 M=64 N=1536 (3t, 48e)",  "d_moe13_t64_n1536", 5120, 4608, 1536, 4, 48);
    bench_moe_pp("w13 M=16 N=2304 (2t, 48e)",  "d_moe13_t16_n2304", 5120, 4608, 2304, 4, 48);
    bench_moe_pp("w2  M=16 N=2560 (2t, 48e)",  "d_moe2_t16_n2560",  2304, 5120, 2560, 6, 48);
    bench_moe_pp("w2  M=32 N=2560 (2t, 48e)",  "d_moe2_t32_n2560",  2304, 5120, 2560, 6, 48);
    bench_moe_pp("w2  M=64 N=2560 (2t, 48e)",  "d_moe2_t64_n2560",  2304, 5120, 2560, 6, 48);
    bench_moe_pp("w2  M=16 N=5120 (1t, 48e)",  "d_moe2_t16_n5120",  2304, 5120, 5120, 6, 48);

    // Test dynamic inactive tail (32 active + 16 inactive = 48 slots!)
    for (int i = 0; i < 48; ++i) el[size_t(i)] = (i < 32) ? (i % 4) : -1;
    rt.pdma_h2d_sync(el.data(), d_el.address(), el.size() * 4);
    bench_moe_pp("w13 M=16 32act+16skip",      "d_moe13_t16_n1536", 5120, 4608, 1536, 4, 48, true);
    bench_moe_pp("w2  M=16 32act+16skip",      "d_moe2_t16_n2560",  2304, 5120, 2560, 6, 48, true);

    // 3. Lossless MXFP4 -> FP8_152 Single-Tile SRAM Ping-Pong || 865 TFLOPS FP8 Direct MME!!
    std::printf("\n=== 3. Lossless MXFP4 -> FP8_152 Single-Tile SRAM || 865 TFLOPS FP8 MME ===\n");
    auto bench_moe_fp8 = [&](const char* label, const std::string& tmpl_name,
                             uint32_t K, uint32_t N_tot, uint32_t k_splits,
                             uint32_t num_exps, bool inactive_tail = false) {
        const auto tmpl = MmeTemplate::load_dir(desc_dir + "/" + tmpl_name + "/mme_debug");
        const uint64_t tile_bytes = uint64_t(K) * N_tot;  // 1 byte/weight in FP8_152!
        const uint64_t sram[2] = {sb, sb + ((tile_bytes + 4095) & ~4095ull)};
        const uint32_t deq_grid = (N_tot / 256) * k_splits;

        // Up to 32 experts per plan (32 MME waits <= 48 MME monitor pairs, 64 SOBs <= 128!)
        const uint32_t exps_per_plan = 24;
        std::vector<std::unique_ptr<DirectPlan>> plans;
        for (uint32_t e0 = 0; e0 < num_exps; e0 += exps_per_plan) {
            const uint32_t e1 = std::min(num_exps, e0 + exps_per_plan);
            auto pl = std::make_unique<DirectPlan>(rt);
            int sob_m[64];
            int next_sob = 0;
            const uint32_t n_local = e1 - e0;
            for (uint32_t idx = 0; idx < n_local; ++idx) {
                const uint32_t e = e0 + idx;
                const uint32_t buf = idx & 1;
                const int w_deq = (idx >= 2) ? sob_m[idx - 2] : -1;
                const uint32_t wt_deq = (idx >= 2) ? tmpl.signal_count : 0u;
                const int s_deq = next_sob++;
                DirectTpcTensor ts[4] = {
                    t3(d_w4.address(), DType::U8, N_tot, K / 2, 4),
                    t3(d_s4.address(), DType::U8, N_tot, K / 32, 4),
                    t1(d_el.address(), DType::I32, 64),
                    t2(sram[buf], DType::U8, N_tot, K),
                };
                const int32_t slot_arg = inactive_tail ? int32_t(e) : -int32_t((e % 4) + 1);
                uint32_t srfs[4] = {0u, uint32_t(slot_arg), k_splits, 113u};
                pl->add_tpc_grid(k_deq4_fp8, ts, srfs, {deq_grid, 1, 1, 1, 1}, 0, 24, w_deq, wt_deq, s_deq);
                const int s_mme = (idx + 1 == n_local) ? -1 : next_sob++;
                sob_m[idx] = s_mme;
                pl->add_mme(tmpl, d_x.address(), sram[buf], d_y.address(), 0,
                            s_deq, std::min(24u, deq_grid), s_mme);
            }
            pl->prepare();
            plans.push_back(std::move(pl));
        }
        std::vector<DirectPlan*> ptrs;
        for (auto& p : plans) ptrs.push_back(p.get());
        rt.run_chain(ptrs);
        double best = 1e30, sum = 0;
        for (int i = 0; i < 15; ++i) {
            double u = rt.run_chain(ptrs);
            best = std::min(best, u); sum += u;
        }
        std::printf("  %-30s (%2u exp x 1t=%.1fMiB, %zu plans): best=%6.1f us (%.1f us/exp) avg=%.1f us\n",
                    label, num_exps, double(tile_bytes) / (1024.0 * 1024.0),
                    plans.size(), best, best / double(num_exps), sum / 15.0);
    };

    bench_moe_fp8("w13 FP8_152 M=16 (48e)",       "d_moe13_fp8_t16", 5120, 4608, 4, 48);
    bench_moe_fp8("w13 FP8_152 M=32 (48e)",       "d_moe13_fp8_t32", 5120, 4608, 4, 48);
    bench_moe_fp8("w13 FP8_152 M=64 (48e)",       "d_moe13_fp8_t64", 5120, 4608, 4, 48);
    bench_moe_fp8("w2  FP8_152 M=16 (48e)",       "d_moe2_fp8_t16",  2304, 5120, 6, 48);
    bench_moe_fp8("w2  FP8_152 M=32 (48e)",       "d_moe2_fp8_t32",  2304, 5120, 6, 48);
    bench_moe_fp8("w2  FP8_152 M=64 (48e)",       "d_moe2_fp8_t64",  2304, 5120, 6, 48);
    bench_moe_fp8("w13 FP8_152 32act+16skip",     "d_moe13_fp8_t16", 5120, 4608, 4, 48, true);
    bench_moe_fp8("w2  FP8_152 32act+16skip",     "d_moe2_fp8_t16",  2304, 5120, 6, 48, true);

    // 4. ZERO-DEQUANT Direct HBM MME (Pre-dequantized FP8_152 MoE + Pre-dequantized BF16 Dense!)
    std::printf("\n=== 4. ZERO-DEQUANT Direct HBM MME (Back-to-back, ZERO TPC dequant!) ===\n");
    DeviceBuffer d_hbm_big(dev, 1152ull << 20);  // 1.125 GiB for realistic 48-expert cold HBM footprint!
    auto bench_hbm_mme_batch = [&](const char* label, const std::string& tmpl_name,
                                   uint32_t reps, uint64_t b_stride) {
        const auto tmpl = MmeTemplate::load_dir(desc_dir + "/" + tmpl_name + "/mme_debug");
        DirectPlan pl(rt);
        for (uint32_t r = 0; r < reps; ++r) {
            const uint64_t b_addr = d_hbm_big.address() + (uint64_t(r) * b_stride) % (1024ull << 20);
            pl.add_mme(tmpl, d_x.address(), b_addr, d_y.address(), 0, -1, 0, -1);
        }
        pl.prepare();
        pl.run();
        double best = 1e30, sum = 0;
        for (int i = 0; i < 15; ++i) {
            double u = pl.run();
            best = std::min(best, u); sum += u;
        }
        std::printf("  %-30s (%2ux, %zu descs/op): best=%6.1f us (%.2f us/op) avg=%.1f us\n",
                    label, reps, tmpl.descs.size(), best, best / double(reps), sum / 15.0);
    };
    bench_hbm_mme_batch("MoE w13 FP8_152 M=8  (48e)", "d_moe13_fp8_t8",  48, 23592960ull);
    bench_hbm_mme_batch("MoE w13 FP8_152 M=16 (48e)", "d_moe13_fp8_t16", 48, 23592960ull);
    bench_hbm_mme_batch("MoE w13 FP8_152 M=32 (48e)", "d_moe13_fp8_t32", 48, 23592960ull);
    bench_hbm_mme_batch("MoE w13 FP8_152 M=64 (48e)", "d_moe13_fp8_t64", 48, 23592960ull);
    bench_hbm_mme_batch("MoE w2  FP8_152 M=8  (48e)", "d_moe2_fp8_t8",   48, 11796480ull);
    bench_hbm_mme_batch("MoE w2  FP8_152 M=16 (48e)", "d_moe2_fp8_t16",  48, 11796480ull);
    bench_hbm_mme_batch("MoE w2  FP8_152 M=32 (48e)", "d_moe2_fp8_t32",  48, 11796480ull);
    bench_hbm_mme_batch("MoE w2  FP8_152 M=64 (48e)", "d_moe2_fp8_t64",  48, 11796480ull);
    bench_hbm_mme_batch("Dense wq_b BF16 B=8  (4x)",  "d_wqb_full_t8",   4,  83886080ull);
    bench_hbm_mme_batch("Dense wq_b BF16 B=48 (4x)",  "d_wqb_full_t48",  4,  83886080ull);
    bench_hbm_mme_batch("Dense wo_a BF16 B=8  (8g)",  "d_woa_t8",        8,  8388608ull);
    bench_hbm_mme_batch("Dense wo_a BF16 B=48 (8g)",  "d_woa_t48",       8,  8388608ull);
    bench_hbm_mme_batch("Dense wo_b BF16 B=8  (4x)",  "d_wob_full_t8",   4,  83886080ull);
    bench_hbm_mme_batch("Dense wo_b BF16 B=48 (4x)",  "d_wob_full_t48",  4,  83886080ull);
    bench_hbm_mme_batch("Dense sh13 BF16 B=8  (4x)",  "d_sh13_full_t8",  4,  47185920ull);
    bench_hbm_mme_batch("Dense sh13 BF16 B=48 (4x)",  "d_sh13_full_t48", 4,  47185920ull);
    bench_hbm_mme_batch("Dense sh2  BF16 B=8  (4x)",  "d_sh2_t8",        4,  23592960ull);
    bench_hbm_mme_batch("Dense sh2  BF16 B=48 (4x)",  "d_sh2_t48",       4,  23592960ull);

    (void)k_swig;
    return 0;
}

static int cmd_fp8probe(int module_id) {
    setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
    setenv("PRINT_MME_DESCRIPTORS", "1", 1);
    set_recipe_cache_dir("");
    DirectRuntime::ensure_scal_config();

    const fs::path dd = dump_dir();
    const fs::path tmp_dir = "/tmp/g2m_fp8probe";
    auto clear_dd = [&]() {
        std::error_code ec;
        fs::create_directories(dd, ec);
        if (fs::exists(dd, ec)) {
            for (auto& e : fs::directory_iterator(dd, ec)) fs::remove(e.path(), ec);
        }
    };
    struct Cleanup {
        fs::path tmp;
        fs::path dd_path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(tmp, ec);
            if (fs::exists(dd_path, ec)) {
                for (auto& e : fs::directory_iterator(dd_path, ec)) fs::remove(e.path(), ec);
            }
        }
    } cleanup{tmp_dir, dd};
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    Device dev(module_id);
    Stream st(dev);

    std::printf("=== FP8_143 MME Support & expBias Polarity Probe (module=%d) ===\n", module_id);
    {
        constexpr uint64_t M = 8, K = 64, N = 64;
        DeviceBuffer da(dev, M * K), db(dev, K * N), dc(dev, M * N * 2);
        HostBuffer hb(dev, 65536);

        auto probe_case = [&](const char* label, DType dt_a, uint8_t val_a, int bias_a,
                              DType dt_b, uint8_t val_b, int bias_b) {
            std::memset(hb.data(), val_a, M * K);
            st.upload(hb, 0, da, 0, M * K);
            st.synchronize();
            std::memset(hb.data(), val_b, K * N);
            st.upload(hb, 0, db, 0, K * N);
            st.synchronize();
            std::memset(hb.data(), 0, M * N * 2);
            st.upload(hb, 0, dc, 0, M * N * 2);
            st.synchronize();

            clear_dd();
            try {
                GraphBuilder g(dev);
                const auto a = g.input("a", dt_a, {M, K});
                const auto b = g.input("b", dt_b, {K, N});
                const auto c = g.input("c", DType::BF16, {M, N});
                if (bias_a >= 0) g.fp8_bias(a, uint32_t(bias_a), 1.0);
                if (bias_b >= 0) g.fp8_bias(b, uint32_t(bias_b), 1.0);
                g.gemm(a, b, c, false, false);
                auto r = g.compile(std::string("fp8probe_") + label);
                const std::vector<Binding> bd = {{"a", &da, 0}, {"b", &db, 0}, {"c", &dc, 0}};
                r->enqueue(st, bd);
                st.synchronize();

                int ndesc = 0;
                if (fs::exists(dd)) {
                    for (auto& e : fs::directory_iterator(dd)) { (void)e; ++ndesc; }
                }
                st.download(dc, 0, hb, 0, M * N * 2);
                st.synchronize();
                const float c0 = from_bf16(hb.as<uint16_t>()[0]);
                const float c_last = from_bf16(hb.as<uint16_t>()[M * N - 1]);
                std::printf("  %-30s -> PASS (descs=%d, C[0]=%.6f, C[-1]=%.6f)\n",
                            label, ndesc, c0, c_last);
            } catch (const std::exception& e) {
                std::printf("  %-30s -> FAIL: %s\n", label, e.what());
            }
        };

        probe_case("F8_152(1.0) x F8(0x38 def)",     DType::F8_152, 0x3c, -1, DType::F8, 0x38, -1);
        probe_case("F8_152(1.0) x F8(0x38 b=11)",    DType::F8_152, 0x3c, -1, DType::F8, 0x38, 11);
        probe_case("F8(0x38 def) x F8(0x38 def)",    DType::F8,     0x38, -1, DType::F8, 0x38, -1);
        probe_case("F8(0x38 b=7) x F8(0x38 b=7)",    DType::F8,     0x38,  7, DType::F8, 0x38,  7);
        probe_case("F8(0x38 def) x F8(0x38 b=11)",   DType::F8,     0x38, -1, DType::F8, 0x38, 11);
        probe_case("F8(0x38 b=7) x F8(0x38 b=11)",   DType::F8,     0x38,  7, DType::F8, 0x38, 11);
    }

    struct BenchSpec {
        std::string name;
        uint64_t M, K, N;
        DType dt_a, dt_b;
        int bias_a, bias_b;
        bool captured = false;
    };
    std::vector<BenchSpec> bspecs = {
        {"wqb_bf16_t6",    6,  1280, 32768, DType::BF16,   DType::BF16, -1, -1},
        {"wqb_f8_t6",      6,  1280, 32768, DType::F8,     DType::F8,    7, 11},
        {"wqb_bf16_t96",   96, 1280, 32768, DType::BF16,   DType::BF16, -1, -1},
        {"wqb_f8_t96",     96, 1280, 32768, DType::F8,     DType::F8,    7, 11},
    };
    for (auto& bs : bspecs) {
        const fs::path dir = tmp_dir / bs.name / "mme_debug";
        fs::create_directories(dir);
        clear_dd();
        try {
            GraphBuilder g(dev);
            const auto a = g.input("a", bs.dt_a, {bs.M, bs.K});
            const auto b = g.input("b", bs.dt_b, {bs.K, bs.N});
            const auto c = g.input("c", DType::BF16, {bs.M, bs.N});
            if (bs.bias_a >= 0) g.fp8_bias(a, uint32_t(bs.bias_a), 1.0);
            if (bs.bias_b >= 0) g.fp8_bias(b, uint32_t(bs.bias_b), 1.0);
            g.gemm(a, b, c, false, false);
            (void)g.compile("fp8b_" + bs.name);
            int n = 0;
            if (fs::exists(dd)) {
                for (auto& e : fs::directory_iterator(dd)) {
                    fs::copy_file(e.path(), dir / e.path().filename(), fs::copy_options::overwrite_existing);
                    fs::remove(e.path());
                    ++n;
                }
            }
            bs.captured = (n > 0);
        } catch (const std::exception& e) {
            std::printf("  capture %-16s -> FAIL: %s\n", bs.name.c_str(), e.what());
        }
    }

    std::printf("\n=== wq_b Direct MME Latency (K=1280, N=32768, BF16 vs FP8) ===\n");
    DirectRuntime rt(dev);
    DeviceBuffer d_a(dev, 96ull * 1280ull * 2ull);
    DeviceBuffer d_b(dev, 1280ull * 32768ull * 2ull);
    DeviceBuffer d_c(dev, 96ull * 32768ull * 2ull);
    for (const auto& bs : bspecs) {
        if (!bs.captured) {
            std::printf("  %-16s : NOT SUPPORTED\n", bs.name.c_str());
            continue;
        }
        const auto tmpl = MmeTemplate::load_dir((tmp_dir / bs.name / "mme_debug").string());
        DirectPlan pl(rt);
        pl.add_mme(tmpl, d_a.address(), d_b.address(), d_c.address());
        pl.prepare();
        pl.run();
        pl.run();
        double best = 1e30, sum = 0.0;
        for (int i = 0; i < 20; ++i) {
            const double u = pl.run();
            best = std::min(best, u);
            sum += u;
        }
        std::printf("  %-16s (M=%2llu, %zu descs): best=%6.1f us | avg=%6.1f us\n",
                    bs.name.c_str(), (unsigned long long)bs.M, tmpl.descs.size(), best, sum / 20.0);
    }
    return 0;
}

static int cmd_woa_strided_test(const std::string& desc_dir, int module_id) {
    DirectRuntime::ensure_scal_config();
    Device dev(module_id);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);

    constexpr uint64_t kMaxM = 256, kK = 4096, kN = 1024, kG = 8;
    DeviceBuffer d_a(dev, kG * kMaxM * kK * 2);
    DeviceBuffer d_b(dev, kG * kK * kN * 2);
    DeviceBuffer d_ref_grp(dev, kG * kMaxM * kN * 2);
    DeviceBuffer d_strided(dev, kMaxM * kG * kN * 2);
    HostBuffer hb(dev, std::max(kG * kMaxM * kK, kG * kK * kN) * 2);

    auto fill_bf16 = [&](DeviceBuffer& dst, uint64_t n, uint32_t seed) {
        auto* p = hb.as<uint16_t>();
        for (uint64_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            p[i] = to_bf16((int32_t((seed >> 16) & 0xFFu) - 128) * 0.01f);
        }
        syn_st.upload(hb, 0, dst, 0, n * 2);
        syn_st.synchronize();
    };
    fill_bf16(d_a, kG * kMaxM * kK, 12345u);
    fill_bf16(d_b, kG * kK * kN, 67890u);

    const struct { const char* name; uint64_t M; } cases[] = {
        {"d_woa_t4",   4},
        {"d_woa_t6",   6},
        {"d_woa_t96",  96},
        {"p_wo_a_128", 128},
        {"p_wo_a_256", 256},
    };
    int fail = 0;
    for (const auto& c : cases) {
        const fs::path dd = fs::path(desc_dir) / c.name / "mme_debug";
        if (!fs::exists(dd)) {
            std::printf("  %-12s SKIP (missing %s)\n", c.name, dd.c_str());
            continue;
        }
        const auto tmpl = MmeTemplate::load_dir(dd.string());
        const auto tmpl_s8 = tmpl.with_cout_row_stride_mult(kG);

        syn_st.zero(d_ref_grp, 0, d_ref_grp.size());
        syn_st.zero(d_strided, 0, d_strided.size());
        syn_st.synchronize();

        DirectPlan pl_ref(rt);
        for (uint64_t gr = 0; gr < kG; ++gr) {
            pl_ref.add_mme(tmpl,
                           d_a.address() + gr * c.M * kK * 2,
                           d_b.address() + gr * kK * kN * 2,
                           d_ref_grp.address() + gr * c.M * kN * 2);
        }
        pl_ref.prepare();
        const double u_ref = pl_ref.run();

        DirectPlan pl_s8(rt);
        for (uint64_t gr = 0; gr < kG; ++gr) {
            pl_s8.add_mme(tmpl_s8,
                          d_a.address() + gr * c.M * kK * 2,
                          d_b.address() + gr * kK * kN * 2,
                          d_strided.address() + gr * kN * 2);
        }
        pl_s8.prepare();
        pl_s8.run();
        double u_s8 = 1e30;
        for (int i = 0; i < 5; ++i) u_s8 = std::min(u_s8, pl_s8.run());

        std::vector<uint16_t> h_ref(c.M * kG * kN), h_s8(c.M * kG * kN);
        syn_st.download(d_ref_grp, 0, hb, 0, h_ref.size() * 2);
        syn_st.synchronize();
        std::memcpy(h_ref.data(), hb.data(), h_ref.size() * 2);
        syn_st.download(d_strided, 0, hb, 0, h_s8.size() * 2);
        syn_st.synchronize();
        std::memcpy(h_s8.data(), hb.data(), h_s8.size() * 2);

        uint64_t same = 0;
        const uint64_t total = c.M * kG * kN;
        for (uint64_t m = 0; m < c.M; ++m) {
            for (uint64_t gr = 0; gr < kG; ++gr) {
                for (uint64_t n = 0; n < kN; ++n) {
                    const uint16_t vr = h_ref[gr * c.M * kN + m * kN + n];
                    const uint16_t vs = h_s8[m * kG * kN + gr * kN + n];
                    if (vr == vs) ++same;
                }
            }
        }
        std::printf("  %-12s M=%3llu: ref=%.1fus s8=%.1fus | bit-identical %.4f%% (%llu/%llu)\n",
                    c.name, (unsigned long long)c.M, u_ref, u_s8,
                    100.0 * double(same) / double(total),
                    (unsigned long long)same, (unsigned long long)total);
        if (same != total) fail = 1;
    }
    return fail;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "fp8probe") {
        try {
            const int mid = argc >= 3 ? std::atoi(argv[2]) : -1;
            return cmd_fp8probe(mid);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 1;
        }
    }
    if (argc < 3) {
        std::fprintf(stderr, "Usage:\n  %s capture <out_dir> [module_id] [--manifest <json>]\n  %s gemmtest <desc_dir> <name> [module_id]\n  %s sramtest <desc_dir> <tpc_dir> [module_id]\n  %s woa_strided_test <desc_dir> [module_id]\n  %s fp8probe [module_id]\n",
                     argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "capture") {
            int mid = -1;
            std::string manifest;
            for (int i = 3; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--manifest" && i + 1 < argc) {
                    manifest = argv[++i];
                } else if (a.rfind("--manifest=", 0) == 0) {
                    manifest = a.substr(11);
                } else if (!a.empty() && a[0] == '-') {
                    std::fprintf(stderr, "ERROR: unknown flag for capture: %s\n", a.c_str());
                    return 2;
                } else {
                    mid = std::atoi(a.c_str());
                }
            }
            return cmd_capture(argv[2], mid, manifest);
        }
        if (cmd == "gemmtest" && argc >= 4) {
            const int mid = argc >= 5 ? std::atoi(argv[4]) : -1;
            return cmd_gemmtest(argv[2], argv[3], mid);
        }
        if (cmd == "sramtest" && argc >= 4) {
            const int mid = argc >= 5 ? std::atoi(argv[4]) : -1;
            return cmd_sramtest(argv[2], argv[3], mid);
        }
        if (cmd == "woa_strided_test") {
            const int mid = argc >= 4 ? std::atoi(argv[3]) : -1;
            return cmd_woa_strided_test(argv[2], mid);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 2;
}
