// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gaudi2_isa.hpp"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace g2m::ops::vliw {

// =============================================================================
// Gaudi2VliwAsm Layer 1: Latency-Aware 4-Slot VLIW Scheduler + VRF/VLM Pool
// =============================================================================
// Automatically packs independent LOAD + SPU + VPU + STORE operations into
// 256-bit uncompressed VLIW bundles while enforcing exact Gaudi2 hardware
// latencies (RAW, WAR, WAW writeback ordering, IMM32 & LD/ST pred sharing,
// hardware loop delay slots & backedge/exit hazards, and jmpr patching).

struct Label {
  uint32_t id = 0;
};

struct LoopHandle {
  uint32_t frame_idx = 0;
};

struct SwLoopHandle {
  SReg counter{0};
  SReg bound{0};
  int32_t step = 1;
  Label lbl_body{};
  Label lbl_end{};
};

// Thrown by VliwProgram::loop_end if a hardware loop body exceeds Gaudi2's
// 16-bit end_offset_bytes limit (65,535 bytes); callers may fall back to SwLoop.
class LoopOffsetOverflowError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class VliwProgram {
 public:
  VliwProgram();

  // --- Standard Gaudi2 kernel prologue & epilogue ---
  // `scratch_srf` must be a free scalar register (not holding a kernel SRF arg).
  void emit_prologue(SReg scratch_srf);
  void emit_epilogue();

  // --- Labels & Control Flow ---
  Label create_label();
  void bind(Label lbl);

  // Conditional/unconditional PC-relative jump (inserts 1 delay-slot NOP).
  void jmpr(Label target, Pred pred = Pred::always());

  // Hardware zero-overhead loops (nesting depth 0..3 -> S32..S35).
  LoopHandle loop_begin_rrr(SReg start, SReg bound, SReg step, LoopCmp cmp,
                            Pred pred = Pred::always());
  LoopHandle loop_begin_rri(SReg start, SReg bound, int32_t step_imm, LoopCmp cmp,
                            Pred pred = Pred::always());
  LoopHandle loop_begin_iri(int32_t start_imm, SReg bound, int32_t step_imm, LoopCmp cmp,
                            Pred pred = Pred::always());
  void loop_end(const LoopHandle& h);

  // Unlimited-size software loop using SPU cmp + 32-bit jmpr (for bodies > 64 KiB).
  SwLoopHandle sw_loop_begin_rr(SReg counter, SReg start, SReg bound, int32_t step_imm);
  SwLoopHandle sw_loop_begin_ir(SReg counter, int32_t start_imm, SReg bound, int32_t step_imm);
  void sw_loop_end(const SwLoopHandle& h);

  // Force a scheduling barrier (advances basic block start past all pending ops).
  void fence_all();

  // --- SPU Operations ---
  void s_add_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_add_i32_imm(SReg dst, SReg a, int32_t imm, Pred p = Pred::always());
  void s_sub_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_mul_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_min_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_min_i32_imm(SReg dst, SReg a, int32_t imm, Pred p = Pred::always());
  void s_max_i32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_max_i32_imm(SReg dst, SReg a, int32_t imm, Pred p = Pred::always());
  void s_and_i32_imm(SReg dst, SReg a, uint32_t imm, Pred p = Pred::always());
  void s_or_i32_imm(SReg dst, SReg a, uint32_t imm, Pred p = Pred::always());
  void s_shl_i32_imm(SReg dst, SReg a, uint32_t shift, Pred p = Pred::always());
  void s_shr_i32_imm(SReg dst, SReg a, uint32_t shift, Pred p = Pred::always());
  void s_shr_u32_imm(SReg dst, SReg a, uint32_t shift, Pred p = Pred::always());
  void s_mov_i32(SReg dst, SReg src, Pred p = Pred::always());
  void s_mov_i32_imm(SReg dst, uint32_t imm, Pred p = Pred::always());
  void s_add_f32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_mul_f32(SReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_cmp_less_i32(SpReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_cmp_geq_i32(SpReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_cmp_eq_i32(SpReg dst, SReg a, SReg b, Pred p = Pred::always());
  void s_add_irf(IReg dst, IReg a, IReg b, uint8_t mask = 0x1fu, Pred p = Pred::always());
  void s_mov_irf_dim(SReg dst, IReg src, uint8_t dim, Pred p = Pred::always());
  void s_convert_i32_to_f32(SReg dst, SReg src, Pred p = Pred::always());
  void s_convert_bf16_to_f32(SReg dst, SReg src, Pred p = Pred::always());
  void s_convert_f16_to_f32(SReg dst, SReg src, Pred p = Pred::always());

  // Multi-slot flexible helpers (automatically pick earliest of SPU/LOAD/STORE):
  void set_indx(IReg dst, uint8_t mask, SReg src, Pred p = Pred::always());
  void set_indx_imm(IReg dst, uint8_t mask, uint32_t imm, Pred p = Pred::always());
  void mov_irf(IReg dst, IReg src, uint8_t mask = 0x1fu, Pred p = Pred::always());
  void gen_addr(AdReg dst, uint32_t tid, IReg coord, Pred p = Pred::always());

  // --- LOAD / STORE Operations ---
  void ld_mmio(SReg dst, uint32_t mmio_addr);
  void st_mmio(uint32_t mmio_addr, SReg src);
  void ld_g(SReg dst, AdReg ad, Pred p = Pred::always());
  void st_g(AdReg ad, SReg src, Pred p = Pred::always());
  void ld_tnsr(VReg dst, uint32_t tid, IReg coord, uint8_t flags = ld_sw::kNone,
               Pred p = Pred::always());
  void st_tnsr(uint32_t tid, IReg coord, VReg src, uint16_t flags = st_sw::kNone,
               Pred p = Pred::always());
  void ld_l_v(VReg dst, uint32_t vlm_byte_off);
  void st_l_v(uint32_t vlm_byte_off, VReg src, Pred p = Pred::always());
  void mov_vs(VReg dst, SReg src, OpType dt = OpType::F32, Pred p = Pred::always());
  void mov_vi(VReg dst, uint32_t imm, OpType dt = OpType::F32, Pred p = Pred::always());
  void mov_vv(VReg dst, VReg src, Pred p = Pred::always());
  void mov_st_partial_reg(SReg src, Pred p = Pred::always());

  // --- VPU Operations ---
  void v_add_f32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_add_f32_imm(VReg dst, VReg a, float imm, Pred p = Pred::always());
  void v_sub_f32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_sub_f32_imm(VReg dst, VReg a, float imm, Pred p = Pred::always());
  void v_mul_f32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_mul_f32_imm(VReg dst, VReg a, float imm, Pred p = Pred::always());
  void v_mac_f32(VReg acc, VReg a, VReg b, bool neg = false, Pred p = Pred::always());
  void v_mac_f32_imm(VReg acc, VReg a, float b_imm, bool neg = false, Pred p = Pred::always());
  void v_min_f32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_min_f32_imm(VReg dst, VReg a, float imm, Pred p = Pred::always());
  void v_max_f32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_max_f32_imm(VReg dst, VReg a, float imm, Pred p = Pred::always());
  void v_abs_f32(VReg dst, VReg a, Pred p = Pred::always());

  void v_add_i32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_add_i32_imm(VReg dst, VReg a, int32_t imm, Pred p = Pred::always());
  void v_add_i32_s(VReg dst, VReg a, SReg b, Pred p = Pred::always());
  void v_add_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p = Pred::always());
  void v_sub_i32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_sub_i32_imm(VReg dst, VReg a, int32_t imm, Pred p = Pred::always());
  void v_mul_i32_d_imm(DReg dst, VReg a, uint32_t imm, Pred p = Pred::always());
  void v_and_u32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_and_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p = Pred::always());
  void v_or_u32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_or_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p = Pred::always());
  void v_xor_u32(VReg dst, VReg a, VReg b, Pred p = Pred::always());
  void v_xor_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p = Pred::always());
  void v_shl_i32_imm(VReg dst, VReg a, uint32_t shift, Pred p = Pred::always());
  void v_shr_i32_imm(VReg dst, VReg a, uint32_t shift, Pred p = Pred::always());
  void v_shr_u32_imm(VReg dst, VReg a, uint32_t shift, Pred p = Pred::always());

  void v_read_lane_id_32(VReg dst);
  void v_mov_vp_zero(VpReg dst);
  void v_mov_vp_group_imm(VpReg dst, uint8_t group, uint32_t imm);

  // VPU selects: if (a <cmp> b) c_true else d_false
  void v_sel(VpuOp sel_op, OpType dt, VReg dst, VReg a, VReg b, VReg c_true, VReg d_false);
  void v_sel_s(VpuOp sel_op, OpType dt, VReg dst, VReg a, SReg b, VReg c_true, VReg d_false);
  void v_sel_bi(VpuOp sel_op, OpType dt, VReg dst, VReg a, uint32_t b_imm,
                VReg c_true, VReg d_false);
  void v_sel_di(VpuOp sel_op, OpType dt, VReg dst, VReg a, VReg b,
                VReg c_true, uint32_t d_imm);

  // VPU conversions, packs, unpacks, and cross-lane shuffles/moves
  void v_convert_bf16_to_f32_all(DReg dst, VReg src);
  void v_convert_f16_to_f32_all(DReg dst, VReg src);
  void v_convert_f32_to_bf16_all(VReg dst, DReg src);
  void v_convert_f32_to_f16_all(VReg dst, DReg src);
  void v_convert_f32_to_i32(VReg dst, VReg src);
  void v_convert_i32_to_f32(VReg dst, VReg src);
  void v_convert_f32_to_bf16(VReg dst, VReg src);
  void v_convert_f8_to_bf16(VReg dst, VReg src);
  void v_convert_bf16_to_f8(VReg dst, VReg src, bool clip_fp = true);

  void v_pack_stride2(OpType dt, VReg dst, VReg src, uint8_t src_group, bool is_second_half);
  void v_unpack_bf16_stride2(VReg dst, VReg src, uint8_t half);
  void v_mov_dg_all(VReg dst, VReg src,
                    uint8_t sdg0, uint8_t sdg1, uint8_t sdg2, uint8_t sdg3,
                    uint8_t weg0, uint8_t weg1, uint8_t weg2, uint8_t weg3,
                    uint32_t lane_mask = 0xffffffffu,
                    uint16_t mode_sw = vpu_sw::kMovDgAll,
                    bool partial_write = false);
  void v_mov_dg_single(VReg dst, VReg src, uint8_t src_dg, uint8_t dst_dg,
                       bool wr_lg, bool wr_ug, uint32_t lane_mask = 0xffffffffu,
                       bool partial_write = false);
  void v_mov_g(VReg dst, VReg src, uint8_t g_en, uint8_t dg_en,
               uint32_t lane_mask = 0xffffffffu);
  void v_shuffle_f32(VReg dst, VReg src, VReg idx_vec);

  // Finalize all jumps/loops (with optional Gaudi2 128-bit pair compression) and
  // return raw 32-byte-aligned Gaudi2 .text bytes.
  std::vector<uint8_t> finalize(bool enable_compress = true);

  uint32_t num_bundles() const { return static_cast<uint32_t>(bundles_.size()); }
  // Cycle until which physical VReg `r` has an in-flight read or write (for LRU VRF selection).
  uint32_t vreg_busy_until(VReg r) const;

 private:
  struct PendingBundle {
    bool is_loop = false;
    bool no_compress = false;
    LoopPacket loop{};
    LoadSlot ld{};
    SpuSlot spu{};
    VpuSlot vpu{};
    StoreSlot st{};
    bool has_imm = false;
    uint32_t imm = 0;
    bool has_ls_pred = false;
    Pred ls_pred = Pred::always();
  };

  struct RegState {
    uint32_t ready_main = 0;   // VPU / SPU / LD-ST normal read latency
    uint32_t ready_alt = 0;    // VPU mac-acc / SPU jmpr / SPU->st_mmio
    uint32_t ready_loop = 0;   // SP -> hardware loop predicate (3 cycles)
    uint32_t ready_st = 0;     // VPU->st_tnsr / LD->st_tnsr (1 cycle)
    uint32_t ready_vlm_st = 0; // VPU->st_l_v (4-cyc: 1, 5-cyc: 2, 6-cyc: 3) / LD->st_l_v (1)
    uint32_t last_read = 0;
    uint32_t last_write = 0;
    uint32_t write_done = 0;   // issue + wb_lat (prevents WAW writeback inversion)
    bool has_read = false;
    bool written = false;
  };

  struct JmprFixup {
    uint32_t bundle_idx = 0;
    uint32_t label_id = 0;
  };

  enum class SlotKind : uint8_t { Load, Spu, Vpu, Store };

  // Find earliest cycle >= min_c where slot fits (no IMM32 / LD-ST pred conflict).
  uint32_t find_slot_cycle(SlotKind kind, uint32_t min_c,
                           bool has_imm, uint32_t imm,
                           Pred pred, bool has_ls_pred);
  void ensure_bundle(uint32_t c);
  void place_load(uint32_t c, const LoadSlot& s);
  void place_spu(uint32_t c, const SpuSlot& s);
  void place_vpu(uint32_t c, const VpuSlot& s);
  void place_store(uint32_t c, const StoreSlot& s);

  // Generic hardware-scoreboarded emitters (shared across all SPU & VPU ops;
  // uniformly enforce `!pred.is_always()` implicit dst-read tracking & `lat::*`).
  void emit_spu_s(const SpuSlot& sl, SReg dst, std::initializer_list<SReg> srcs,
                  uint32_t s_lat = lat::kSpuAlu);
  void emit_spu_cmp(const SpuSlot& sl, SpReg dst, SReg a, SReg b);
  void emit_vpu_v(const VpuSlot& sl, VReg dst, std::initializer_list<VReg> vsrcs,
                  uint32_t v_lat = lat::kVpuAlu, bool partial = false,
                  const SReg* s_src = nullptr);
  void emit_vpu_mac(const VpuSlot& sl, VReg acc, std::initializer_list<VReg> vsrcs);
  void emit_vpu_d(const VpuSlot& sl, DReg dst, VReg src, uint32_t v_lat = lat::kVpuAlu);

  uint32_t min_write_cycle(const RegState& r, uint32_t new_wb_lat, bool partial) const;
  void record_read(RegState& r, uint32_t c);
  void record_write(RegState& r, uint32_t c, uint32_t lat_main, uint32_t lat_alt,
                    uint32_t lat_st, uint32_t wb_lat, bool partial,
                    uint32_t lat_vlm_st = 0u);
  void note_loop_read_v(uint8_t idx, uint32_t c);
  void note_loop_read_s(uint8_t idx, uint32_t c);
  void note_loop_read_i(uint8_t idx, uint32_t c);
  void note_loop_read_sp(uint8_t idx, uint32_t c);
  void note_loop_read_vlm(uint32_t slot, uint32_t c);
  void note_loop_read_st_partial(uint32_t c);
  void note_loop_write_v(uint8_t idx, uint32_t ready_c);
  void note_loop_write_s(uint8_t idx, uint32_t ready_c);
  void note_loop_write_i(uint8_t idx, uint32_t ready_c);
  void note_loop_write_sp(uint8_t idx, uint32_t ready_c);
  void note_loop_write_vlm(uint32_t slot, uint32_t ready_c);
  void note_loop_write_st_partial(uint32_t ready_c);

  // consumer_kind: 0 = normal ALU/LD/ST, 1 = jmpr (2 cyc), 2 = loop (3 cyc)
  uint32_t pred_read_ready(Pred p, uint8_t consumer_kind = 0u) const;
  void record_pred_read(Pred p, uint32_t c);

  uint32_t max_in_flight_cycle() const;
  LoopHandle emit_loop_packet(const LoopPacket& lp, uint32_t min_c,
                              bool r_start, SReg s_start,
                              bool r_bound, SReg s_bound,
                              bool r_step, SReg s_step);

  std::vector<PendingBundle> bundles_;
  uint32_t bb_start_ = 0;

  std::array<RegState, 32> vreg_{};
  std::array<RegState, 36> sreg_{};
  std::array<RegState, 32> ireg_{};
  std::array<RegState, 8> adreg_{};
  std::array<RegState, 16> spreg_{};
  std::array<RegState, 16> vpreg_{};
  RegState st_partial_{};

  // Per-256B VLM slot ordering (up to 64 KiB = 256 vector spill slots).
  std::array<uint32_t, 256> vlm_last_write_{};
  std::array<uint32_t, 256> vlm_last_read_{};

  // Strict tensor & scalar global memory ordering barriers.
  uint32_t last_tnsr_store_ = 0;
  uint32_t last_tnsr_load_ = 0;
  uint32_t last_scalar_mem_ = 0;
  uint32_t last_mmio_op_ = 0;
  bool used_st_g_ = false;

  // Labels & fixups
  std::vector<uint32_t> label_pos_;  // UINT32_MAX = unbound
  std::vector<JmprFixup> jmpr_fixups_;

  struct LoopFrame {
    uint32_t loop_bundle_idx = 0;
    uint32_t body_start_idx = 0;
    uint32_t end_bundle_idx = 0;
    uint32_t depth = 0;
    bool open = true;
    bool has_inner_loop_end = false;
    uint32_t last_inner_loop_end = 0;
    bool has_label_inside = false;
    uint32_t max_label_pos = 0;
    std::array<uint32_t, 32> v_first_read{};
    std::array<uint32_t, 36> s_first_read{};
    std::array<uint32_t, 32> i_first_read{};
    std::array<uint32_t, 16> sp_first_read{};
    std::array<uint32_t, 256> vlm_first_read{};
    std::array<uint32_t, 1> st_part_first_read{};
    std::array<uint32_t, 32> v_last_write_ready{};
    std::array<uint32_t, 36> s_last_write_ready{};
    std::array<uint32_t, 32> i_last_write_ready{};
    std::array<uint32_t, 16> sp_last_write_ready{};
    std::array<uint32_t, 256> vlm_last_write_ready{};
    std::array<uint32_t, 1> st_part_last_write_ready{};
  };

  // Active hardware loop stack (for exact backedge hazard checks)
  std::vector<LoopFrame> loop_frames_;
  std::vector<uint32_t> open_loop_stack_;
};

// =============================================================================
// Simple, Spill-Capable VRF Allocator (32 VRFs + 64 KiB VLM Spill Slots)
// =============================================================================
// Manages physical V0..V31 allocation for temporaries, aligned DReg pairs, and
// long-lived IR values. Values that cannot fit in 32 VRFs spill cleanly to
// 256-byte-aligned VLM (`st_l_v` / `ld_l_v`, up to 256 vectors = 64 KiB).

class VrfPool {
 public:
  VrfPool() = default;

  // Reserve a permanently pinned VRF (e.g., lane ID, shuffle masks, row scalars).
  VReg alloc_pinned();
  // Allocate a temporary VRF (throws if all 32 VRFs are pinned/busy without spill).
  VReg alloc_temp();
  // Allocate an even-aligned DReg pair (2k, 2k+1).
  DReg alloc_temp_pair();

  void free(VReg r);
  void free_pair(DReg d);

  // Allocate a 256-byte-aligned VLM spill slot byte offset (0, 256, 512, ...).
  uint32_t alloc_vlm_slot();
  uint32_t vlm_bytes_used() const { return next_vlm_slot_ * 256u; }

  uint32_t num_free() const;
  bool is_used(VReg r) const { return used_[r.idx]; }

  // Reset non-pinned temp allocations (sanity check that no temps leaked).
  void check_no_temp_leaks() const;

 private:
  std::array<bool, 32> used_{};
  std::array<bool, 32> pinned_{};
  uint32_t next_vlm_slot_ = 0;
};

// RAII guard for a temporary VReg inside math/lowering helpers.
class ScopedVReg {
 public:
  ScopedVReg(VrfPool& pool) : pool_(&pool), reg_(pool.alloc_temp()), owned_(true) {}
  ScopedVReg(VrfPool& pool, VReg r, bool owned = true) : pool_(&pool), reg_(r), owned_(owned) {}
  ~ScopedVReg() {
    if (owned_ && pool_) pool_->free(reg_);
  }
  ScopedVReg(const ScopedVReg&) = delete;
  ScopedVReg& operator=(const ScopedVReg&) = delete;
  ScopedVReg(ScopedVReg&& o) noexcept : pool_(o.pool_), reg_(o.reg_), owned_(o.owned_) {
    o.owned_ = false;
  }
  ScopedVReg& operator=(ScopedVReg&& o) noexcept {
    if (this != &o) {
      if (owned_ && pool_) pool_->free(reg_);
      pool_ = o.pool_;
      reg_ = o.reg_;
      owned_ = o.owned_;
      o.owned_ = false;
    }
    return *this;
  }

  VReg get() const { return reg_; }
  operator VReg() const { return reg_; }
  VReg release() {
    owned_ = false;
    return reg_;
  }

 private:
  VrfPool* pool_ = nullptr;
  VReg reg_{0};
  bool owned_ = false;
};

}  // namespace g2m::ops::vliw
