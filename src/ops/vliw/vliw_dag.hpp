// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "vliw_program.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace g2m::ops::vliw {

// =============================================================================
// Gaudi2VliwAsm Layer 1b: Virtual-VRF SSA Basic-Block DAG Compiler
// =============================================================================
// Builds a straight-line basic block using unlimited virtual vector registers
// (`VId`), then lowers it into `VliwProgram` via:
//   1. Per-block read-only constant CSE (`v_const_u32` / `v_const_f32`)
//   2. Exact RAW/WAR/WAW dependency DAG construction across virtual VRFs and
//      physical SPU/IRF/AD/SP/VLM/tensor state
//   3. Pressure-aware critical-path 4-slot list scheduler (interleaves parallel
//      vector chains automatically while keeping live VRFs within 32 registers)
//   4. Linear-scan physical VRF allocator with aligned DReg pair coalescing,
//      LRU physical register selection, in-place MAC/partial-write coalescing,
//      and transparent 64 KiB VLM Belady-MIN spill/reload fallback.

struct VId {
  uint32_t id = std::numeric_limits<uint32_t>::max();
  constexpr bool valid() const { return id != std::numeric_limits<uint32_t>::max(); }
  constexpr bool operator==(const VId&) const = default;
};

struct VPair {
  VId lo{};
  VId hi{};
};

enum class AccOp : uint8_t {
  Add,
  MacSq,
  Max,
  Min,
};

class VliwBlock {
 public:
  VliwBlock() = default;

  // --- External / Constant Vector Producers ---
  // Bind a read-only external physical VRF (e.g., lane_id, shuffle masks, row scalars).
  VId bind_vreg(VReg phys);
  // Read-only CSE'd per-block vector constant (materialized once on LOAD slot).
  VId v_const_u32(uint32_t bits, OpType dt = OpType::I32);
  VId v_const_f32(float val) { return v_const_u32(float_to_u32(val), OpType::F32); }
  // Fresh (non-CSE'd) vector constant for in-place MAC accumulator initialization.
  VId v_const_fresh_u32(uint32_t bits, OpType dt = OpType::I32);
  VId v_const_fresh_f32(float val) { return v_const_fresh_u32(float_to_u32(val), OpType::F32); }
  // Broadcast a scalar SRF into a virtual vector register.
  VId v_mov_vs(SReg src, OpType dt = OpType::F32);

  // --- Tensor & VLM Memory ---
  VId ld_tnsr(uint32_t tid, IReg coord, uint8_t flags = ld_sw::kNone, Pred p = Pred::always());
  VId ld_l_v(uint32_t vlm_byte_off);
  void st_tnsr(uint32_t tid, IReg coord, VId src, uint16_t flags = st_sw::kNone,
               Pred p = Pred::always());
  void st_l_v(uint32_t vlm_byte_off, VId src, Pred p = Pred::always());
  // Export a virtual value into a specific physical VRF (e.g., persistent row scalar).
  void export_to_vreg(VReg dst_phys, VId src);
  // In-place update of a persistent physical accumulator VRF (supports scalar predication).
  void acc_update(VReg acc_phys, VId val, AccOp kind, Pred p = Pred::always());

  // --- Scalar / IRF / Predicate Setup (scheduled on SPU/LOAD/STORE in parallel with VPU) ---
  void s_add_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_add_i32_imm(SReg dst, SReg a, int32_t imm, Pred p = Pred::always());
  void s_sub_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_min_i32_imm(SReg dst, SReg a, int32_t imm, Pred p = Pred::always());
  void s_and_i32_imm(SReg dst, SReg a, uint32_t imm, Pred p = Pred::always());
  void s_cmp_less_i32(SpReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_convert_bf16_to_f32(SReg dst, SReg src, Pred p = Pred::always());
  void s_convert_f16_to_f32(SReg dst, SReg src, Pred p = Pred::always());
  void set_indx(IReg dst, uint8_t mask, SReg src, Pred p = Pred::always());
  void set_indx_imm(IReg dst, uint8_t mask, uint32_t imm, Pred p = Pred::always());
  void gen_addr(AdReg dst, uint32_t tid, IReg coord, Pred p = Pred::always());
  void ld_g(SReg dst, AdReg ad, Pred p = Pred::always());
  void mov_st_partial_reg(SReg src, Pred p = Pred::always());

  // --- Pure SSA VPU Arithmetic ---
  VId v_add_f32(VId a, VId b);
  VId v_add_f32_imm(VId a, float imm);
  VId v_sub_f32(VId a, VId b);
  VId v_sub_f32_imm(VId a, float imm);
  VId v_mul_f32(VId a, VId b);
  VId v_mul_f32_imm(VId a, float imm);
  // SSA fused multiply-accumulate: returns `acc + (neg ? -a*b : a*b)`.
  // Automatically reuses `acc`'s physical VRF in-place on last use (0 copies!).
  VId v_mac_f32(VId acc, VId a, VId b, bool neg = false);
  VId v_mac_f32_imm(VId acc, VId a, float b_imm, bool neg = false);
  VId v_min_f32(VId a, VId b);
  VId v_min_f32_imm(VId a, float imm);
  VId v_max_f32(VId a, VId b);
  VId v_max_f32_imm(VId a, float imm);
  VId v_abs_f32(VId a);

  VId v_add_i32(VId a, VId b);
  VId v_add_i32_imm(VId a, int32_t imm);
  VId v_add_i32_s(VId a, SReg b);
  VId v_sub_i32(VId a, VId b);
  VId v_sub_i32_imm(VId a, int32_t imm);
  VId v_and_u32(VId a, VId b);
  VId v_and_u32_imm(VId a, uint32_t imm);
  VId v_or_u32(VId a, VId b);
  VId v_or_u32_imm(VId a, uint32_t imm);
  VId v_xor_u32(VId a, VId b);
  VId v_xor_u32_imm(VId a, uint32_t imm);
  VId v_shl_i32_imm(VId a, uint32_t shift);
  VId v_shr_i32_imm(VId a, uint32_t shift);
  VId v_shr_u32_imm(VId a, uint32_t shift);

  // VPU selects: if (a <cmp> b) c_true else d_false
  VId v_sel(VpuOp sel_op, OpType dt, VId a, VId b, VId c_true, VId d_false);
  VId v_sel_s(VpuOp sel_op, OpType dt, VId a, SReg b, VId c_true, VId d_false);
  VId v_sel_bi(VpuOp sel_op, OpType dt, VId a, uint32_t b_imm, VId c_true, VId d_false);
  VId v_sel_di(VpuOp sel_op, OpType dt, VId a, VId b, VId c_true, uint32_t d_imm);

  // VPU conversions, packs, unpacks, and cross-lane shuffles/moves
  VPair v_convert_bf16_to_f32_all(VId src);
  VPair v_convert_f16_to_f32_all(VId src);
  VId v_convert_f32_to_bf16_all(VId lo, VId hi);
  VId v_convert_f32_to_f16_all(VId lo, VId hi);
  VId v_convert_f32_to_i32(VId src);
  VId v_convert_i32_to_f32(VId src);
  VId v_convert_f32_to_bf16(VId src);
  VId v_convert_f8_to_bf16(VId src);
  VId v_convert_bf16_to_f8(VId src, bool clip_fp = true);

  // Partial-write SSA chains: first write omits `prev`; subsequent writes pass `prev`.
  VId v_pack_stride2(OpType dt, VId src, uint8_t src_group, VId prev = {});
  VId v_unpack_bf16_stride2(VId src, uint8_t half, VId prev = {});
  VId v_mov_dg_all(VId src,
                   uint8_t sdg0, uint8_t sdg1, uint8_t sdg2, uint8_t sdg3,
                   uint8_t weg0, uint8_t weg1, uint8_t weg2, uint8_t weg3,
                   uint32_t lane_mask = 0xffffffffu,
                   uint16_t mode_sw = vpu_sw::kMovDgAll,
                   VId prev = {});
  VId v_mov_dg_single(VId src, uint8_t src_dg, uint8_t dst_dg,
                      bool wr_lg, bool wr_ug,
                      uint32_t lane_mask = 0xffffffffu,
                      VId prev = {});
  VId v_mov_g(VId src, uint8_t g_en, uint8_t dg_en, uint32_t lane_mask = 0xffffffffu);
  VId v_shuffle_f32(VId src, VId idx_vec);

  // Compile, list-schedule, allocate VRFs (with VLM spill fallback), and emit into `prog`.
  // `pool` tracks permanently pinned / persistent VRFs and VLM spill slots.
  void emit_to(VliwProgram& prog, VrfPool& pool);

  uint32_t num_ops() const { return static_cast<uint32_t>(ops_.size()); }
  uint32_t num_vids() const { return static_cast<uint32_t>(vids_.size()); }

 private:
  enum class OpKind : uint8_t {
    // Load / Store / Export / Accumulate
    VMovVI,
    VMovVS,
    LdTnsr,
    LdLV,
    StTnsr,
    StLV,
    ExportVReg,
    AccUpdate,
    // Scalar / IRF / Pred
    SAddI32,
    SAddI32Imm,
    SSubI32,
    SMinI32Imm,
    SAndI32Imm,
    SCmpLessI32,
    SConvBf16ToF32,
    SConvF16ToF32,
    SetIndx,
    SetIndxImm,
    GenAddr,
    LdG,
    MovStPartialReg,
    // VPU arithmetic
    VAddF32,
    VAddF32Imm,
    VSubF32,
    VSubF32Imm,
    VMulF32,
    VMulF32Imm,
    VMacF32,
    VMacF32Imm,
    VMinF32,
    VMinF32Imm,
    VMaxF32,
    VMaxF32Imm,
    VAbsF32,
    VAddI32,
    VAddI32Imm,
    VAddI32S,
    VSubI32,
    VSubI32Imm,
    VAndU32,
    VAndU32Imm,
    VOrU32,
    VOrU32Imm,
    VXorU32,
    VXorU32Imm,
    VShlI32Imm,
    VShrI32Imm,
    VShrU32Imm,
    // VPU select
    VSel,
    VSelS,
    VSelBI,
    VSelDI,
    // VPU convert / pack / unpack / cross-lane
    VConvBf16ToF32All,
    VConvF16ToF32All,
    VConvF32ToBf16All,
    VConvF32ToF16All,
    VConvF32ToI32,
    VConvI32ToF32,
    VConvF32ToBf16,
    VConvF8ToBf16,
    VConvBf16ToF8,
    VPackStride2,
    VUnpackBf16Stride2,
    VMovDgAll,
    VMovDgSingle,
    VMovG,
    VShuffleF32,
  };

  enum class PrefSlot : uint8_t { Vpu = 0, Load = 1, Store = 2, Spu = 3 };

  struct VInfo {
    bool is_pinned = false;
    VReg pinned_reg{0};
    uint32_t def_op = std::numeric_limits<uint32_t>::max();
    uint32_t pair_partner = std::numeric_limits<uint32_t>::max();
    bool pair_is_lo = false;
  };

  struct DagOp {
    OpKind kind = OpKind::VMovVI;
    PrefSlot slot = PrefSlot::Vpu;
    uint8_t num_vsrcs = 0;
    std::array<VId, 4> vsrc{};
    VId dst{};
    VId dst2{};              // second output for DReg-defining ops
    int8_t in_place_src = -1; // index into vsrc[] that wants in-place reuse (mac / partial)
    bool partial_write = false;
    bool defines_pair = false;
    bool consumes_pair_01 = false;  // vsrc[0], vsrc[1] must form aligned DReg pair

    // Payload fields
    OpType dt = OpType::F32;
    VpuOp vpu_op = VpuOp::Nop;
    Pred pred = Pred::always();
    bool flag_bool = false;   // mac neg, clip_fp, wr_lg
    bool flag_bool2 = false;  // wr_ug
    uint8_t u8_a = 0, u8_b = 0, u8_c = 0, u8_d = 0;
    uint8_t u8_e = 0, u8_f = 0, u8_g = 0, u8_h = 0;
    uint16_t u16_a = 0;
    uint32_t u32_a = 0;       // imm32 / tid / vlm_off / lane_mask
    SReg s_dst{0}, s_a{0}, s_b{0};
    IReg i_dst{0}, i_a{0};
    AdReg ad_dst{0}, ad_a{0};
    SpReg sp_dst{0};
    VReg v_phys{0};           // for ExportVReg / AccUpdate
    AccOp acc_op = AccOp::Add;

    // Scheduling metadata (for exact cycle-accurate 4-slot packing)
    bool has_imm = false;
    uint32_t imm = 0;
    bool has_ls_pred = false;
    uint8_t lat_vpu = 4;      // latency to VPU consumer
    uint8_t lat_alt = 4;      // latency to mac-acc / store / special consumer
  };

  VId new_vid(uint32_t def_op);
  uint32_t add_op(DagOp op);

  std::vector<VInfo> vids_;
  std::vector<DagOp> ops_;
  std::unordered_map<uint32_t, VId> const_cse_;
  std::array<VId, 32> pinned_cache_{};
};

}  // namespace g2m::ops::vliw
