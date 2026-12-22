// SPDX-License-Identifier: Apache-2.0
#include "vliw_program.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace g2m::ops::vliw {

namespace {

constexpr uint32_t kUnboundLabel = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kNoRead = std::numeric_limits<uint32_t>::max();

}  // namespace

VliwProgram::VliwProgram() = default;

void VliwProgram::ensure_bundle(uint32_t c) {
  if (c >= bundles_.size()) {
    bundles_.resize(static_cast<size_t>(c) + 1u);
  }
}

uint32_t VliwProgram::find_slot_cycle(SlotKind kind, uint32_t min_c,
                                      bool has_imm, uint32_t imm,
                                      Pred pred, bool has_ls_pred) {
  uint32_t c = std::max(bb_start_, min_c);
  while (true) {
    ensure_bundle(c);
    const PendingBundle& b = bundles_[c];
    if (b.is_loop) {
      ++c;
      continue;
    }
    bool slot_busy = false;
    switch (kind) {
      case SlotKind::Load:  slot_busy = !b.ld.is_nop(); break;
      case SlotKind::Spu:   slot_busy = !b.spu.is_nop(); break;
      case SlotKind::Vpu:   slot_busy = !b.vpu.is_nop(); break;
      case SlotKind::Store: slot_busy = !b.st.is_nop(); break;
    }
    if (slot_busy) {
      ++c;
      continue;
    }
    if (has_imm && b.has_imm && b.imm != imm) {
      ++c;
      continue;
    }
    if (has_ls_pred && b.has_ls_pred && !(b.ls_pred == pred)) {
      ++c;
      continue;
    }
    return c;
  }
}

void VliwProgram::place_load(uint32_t c, const LoadSlot& s) {
  ensure_bundle(c);
  PendingBundle& b = bundles_[c];
  b.ld = s;
  if (s.has_imm) {
    b.has_imm = true;
    b.imm = s.imm;
  }
  b.has_ls_pred = true;
  b.ls_pred = s.pred;
}

void VliwProgram::place_spu(uint32_t c, const SpuSlot& s) {
  ensure_bundle(c);
  PendingBundle& b = bundles_[c];
  b.spu = s;
  if (s.has_imm) {
    b.has_imm = true;
    b.imm = s.imm;
  }
}

void VliwProgram::place_vpu(uint32_t c, const VpuSlot& s) {
  ensure_bundle(c);
  PendingBundle& b = bundles_[c];
  b.vpu = s;
  if (s.has_imm) {
    b.has_imm = true;
    b.imm = s.imm;
  }
}

void VliwProgram::place_store(uint32_t c, const StoreSlot& s) {
  ensure_bundle(c);
  PendingBundle& b = bundles_[c];
  b.st = s;
  if (s.has_imm) {
    b.has_imm = true;
    b.imm = s.imm;
  }
  b.has_ls_pred = true;
  b.ls_pred = s.pred;
}

uint32_t VliwProgram::vreg_busy_until(VReg r) const {
  make::check_v(r);
  const RegState& st = vreg_[r.idx];
  uint32_t u = st.written ? st.write_done : 0u;
  if (st.has_read) u = std::max(u, st.last_read + 1u);
  return u;
}

uint32_t VliwProgram::min_write_cycle(const RegState& r, uint32_t new_wb_lat,
                                      bool partial) const {
  // WAR: enforce strictly after any earlier read (zero cross-slot same-cycle WAR).
  uint32_t c = r.has_read ? (r.last_read + 1u) : 0u;
  if (!r.written) return c;
  // WAW: never issue two writes to the same register in the exact same cycle.
  c = std::max(c, r.last_write + 1u);
  // WAW writeback ordering: ensure newer writeback finishes strictly after older writeback.
  if (r.write_done >= new_wb_lat) {
    c = std::max(c, r.write_done - new_wb_lat + 1u);
  }
  (void)partial;
  return c;
}

void VliwProgram::record_read(RegState& r, uint32_t c) {
  r.has_read = true;
  r.last_read = std::max(r.last_read, c);
}

void VliwProgram::record_write(RegState& r, uint32_t c, uint32_t lat_main,
                               uint32_t lat_alt, uint32_t lat_st,
                               uint32_t wb_lat, bool partial,
                               uint32_t lat_vlm_st) {
  (void)partial;
  r.written = true;
  r.last_write = std::max(r.last_write, c);
  r.ready_main = std::max(r.ready_main, c + lat_main);
  r.ready_alt = std::max(r.ready_alt, c + lat_alt);
  r.ready_st = std::max(r.ready_st, c + lat_st);
  // Gaudi2 VLM store (`st_l_v`) reads VRF 2 cycles earlier than `st_tnsr`:
  // 4-cyc VPU -> 1, 5-cyc (pack/unpack/shuffle/mov_g) -> 2, 6-cyc (mul/mac/mov_dg) -> 3;
  // LD (`ld_tnsr` / `ld_l_v`) -> `st_l_v` is 1 cycle.
  const uint32_t vlm_lat = (lat_vlm_st != 0u)
                               ? lat_vlm_st
                               : ((lat_st == lat::kToStTnsr) ? lat::vpu_to_st_vlm(wb_lat) : lat_st);
  r.ready_vlm_st = std::max(r.ready_vlm_st, c + vlm_lat);
  r.write_done = std::max(r.write_done, c + wb_lat);
}

void VliwProgram::note_loop_read_v(uint8_t idx, uint32_t c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (c >= f.body_start_idx) {
      f.v_first_read[idx] = std::min(f.v_first_read[idx], c);
    }
  }
}

void VliwProgram::note_loop_read_s(uint8_t idx, uint32_t c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (c >= f.body_start_idx) {
      f.s_first_read[idx] = std::min(f.s_first_read[idx], c);
    }
  }
}

void VliwProgram::note_loop_read_i(uint8_t idx, uint32_t c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (c >= f.body_start_idx) {
      f.i_first_read[idx] = std::min(f.i_first_read[idx], c);
    }
  }
}

void VliwProgram::note_loop_read_sp(uint8_t idx, uint32_t c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (c >= f.body_start_idx) {
      f.sp_first_read[idx] = std::min(f.sp_first_read[idx], c);
    }
  }
}

void VliwProgram::note_loop_read_vlm(uint32_t slot, uint32_t c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (c >= f.body_start_idx) {
      f.vlm_first_read[slot] = std::min(f.vlm_first_read[slot], c);
    }
  }
}

void VliwProgram::note_loop_read_st_partial(uint32_t c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (c >= f.body_start_idx) {
      f.st_part_first_read[0] = std::min(f.st_part_first_read[0], c);
    }
  }
}

void VliwProgram::note_loop_write_v(uint8_t idx, uint32_t ready_c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    f.v_last_write_ready[idx] = std::max(f.v_last_write_ready[idx], ready_c);
  }
}

void VliwProgram::note_loop_write_s(uint8_t idx, uint32_t ready_c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    f.s_last_write_ready[idx] = std::max(f.s_last_write_ready[idx], ready_c);
  }
}

void VliwProgram::note_loop_write_i(uint8_t idx, uint32_t ready_c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    f.i_last_write_ready[idx] = std::max(f.i_last_write_ready[idx], ready_c);
  }
}

void VliwProgram::note_loop_write_sp(uint8_t idx, uint32_t ready_c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    f.sp_last_write_ready[idx] = std::max(f.sp_last_write_ready[idx], ready_c);
  }
}

void VliwProgram::note_loop_write_vlm(uint32_t slot, uint32_t ready_c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    f.vlm_last_write_ready[slot] = std::max(f.vlm_last_write_ready[slot], ready_c);
  }
}

void VliwProgram::note_loop_write_st_partial(uint32_t ready_c) {
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    f.st_part_last_write_ready[0] = std::max(f.st_part_last_write_ready[0], ready_c);
  }
}

uint32_t VliwProgram::pred_read_ready(Pred p, uint8_t consumer_kind) const {
  if (p.is_always()) return 0u;
  if (p.is_vector()) {
    return vpreg_[p.id - 16u].ready_main;
  }
  if (consumer_kind == 2u) return spreg_[p.id].ready_loop;
  if (consumer_kind == 1u) return spreg_[p.id].ready_alt;
  return spreg_[p.id].ready_main;
}

void VliwProgram::record_pred_read(Pred p, uint32_t c) {
  if (p.is_always()) return;
  if (p.is_vector()) {
    record_read(vpreg_[p.id - 16u], c);
  } else {
    record_read(spreg_[p.id], c);
    note_loop_read_sp(p.id, c);
  }
}

uint32_t VliwProgram::max_in_flight_cycle() const {
  uint32_t m = static_cast<uint32_t>(bundles_.size());
  auto upd = [&](const RegState& r) {
    if (r.written) {
      m = std::max(m, std::max({r.ready_main, r.ready_alt, r.write_done}));
    }
  };
  for (const auto& r : vreg_) upd(r);
  for (const auto& r : sreg_) upd(r);
  for (const auto& r : ireg_) upd(r);
  for (const auto& r : adreg_) upd(r);
  for (const auto& r : spreg_) upd(r);
  for (const auto& r : vpreg_) upd(r);
  upd(st_partial_);
  return m;
}

void VliwProgram::fence_all() {
  const uint32_t c = max_in_flight_cycle();
  if (c > bundles_.size()) {
    ensure_bundle(c - 1u);
  }
  bb_start_ = static_cast<uint32_t>(bundles_.size());
}

// --- Prologue & Epilogue ---
void VliwProgram::emit_prologue(SReg scratch_srf) {
  make::check_s(scratch_srf, false);
  // Exact Gaudi2 hardware prologue emitted by tpc-clang -march=gaudi2:
  //   event vpu 0xff
  //   cache_invalidate lu
  //   ld_l mmio %Sscratch, 0x538
  //   (3 NOPs -> 4-cycle latency)
  //   or.i32 %Sscratch, %Sscratch, 0x01000000
  //   (6 NOPs -> 7-cycle latency to st_l mmio)
  //   st_l mmio 0x538, %Sscratch
  //   (4 NOPs)
  uint32_t c = static_cast<uint32_t>(bundles_.size());
  place_load(c, make::ld_event_vpu(0xffu));
  ++c;
  place_store(c, make::st_cache_invalidate_lu());
  ++c;
  bb_start_ = c;
  last_mmio_op_ = c;

  ld_mmio(scratch_srf, kMmioTpcCfgReg);
  s_or_i32_imm(scratch_srf, scratch_srf, kMmioTpcCfgOrMask);
  st_mmio(kMmioTpcCfgReg, scratch_srf);

  // 4 post-CSR-write NOPs before kernel body.
  const uint32_t after_st = static_cast<uint32_t>(bundles_.size());
  ensure_bundle(after_st + 3u);
  bb_start_ = static_cast<uint32_t>(bundles_.size());
  // Reset scratch_srf state after fence so body can freely reuse it.
  sreg_[scratch_srf.idx] = RegState{};
}

void VliwProgram::emit_epilogue() {
  if (!open_loop_stack_.empty()) {
    throw std::logic_error("VliwProgram::emit_epilogue: unclosed hardware loop(s)");
  }
  fence_all();
  if (used_st_g_) {
    // Gaudi2 TPC scalar `st_g` writes to the write-back scalar L1 D-cache;
    // flush to HBM before halting (matches tpc-clang epilogue).
    const uint32_t fc = find_slot_cycle(
        SlotKind::Store, static_cast<uint32_t>(bundles_.size()),
        false, 0u, Pred::always(), true);
    place_store(fc, make::st_cache_flush());
    bundles_[fc].no_compress = true;
  }
  // Safety NOPs before { halt; halt }, followed by 6 trailing NOPs.
  const uint32_t base = static_cast<uint32_t>(bundles_.size());
  const uint32_t halt_c = base + 2u;
  ensure_bundle(halt_c + 6u);
  place_spu(halt_c, make::spu_halt());
  place_vpu(halt_c, make::vpu_halt());
  bundles_[halt_c].no_compress = true;
  bb_start_ = static_cast<uint32_t>(bundles_.size());
}

// --- Labels & Control Flow ---
Label VliwProgram::create_label() {
  const uint32_t id = static_cast<uint32_t>(label_pos_.size());
  label_pos_.push_back(kUnboundLabel);
  return Label{id};
}

void VliwProgram::bind(Label lbl) {
  if (lbl.id >= label_pos_.size() || label_pos_[lbl.id] != kUnboundLabel) {
    throw std::logic_error("VliwProgram::bind: invalid or duplicate label");
  }
  fence_all();
  const uint32_t pos = static_cast<uint32_t>(bundles_.size());
  label_pos_[lbl.id] = pos;
  // Track labels bound inside open hardware loops so loop_end guarantees >= 6
  // uncompressed bundles between any internal branch target and loop exit.
  for (uint32_t fi : open_loop_stack_) {
    auto& f = loop_frames_[fi];
    if (pos >= f.body_start_idx) {
      f.has_label_inside = true;
      f.max_label_pos = std::max(f.max_label_pos, pos);
    }
  }
}

void VliwProgram::jmpr(Label target, Pred pred) {
  if (target.id >= label_pos_.size()) {
    throw std::logic_error("VliwProgram::jmpr: invalid label");
  }
  if (pred.is_vector()) {
    throw std::logic_error("VliwProgram::jmpr: cannot predicate on VP");
  }
  // Flush all live state before branching so target basic block sees clean registers.
  const uint32_t c = std::max(max_in_flight_cycle(), pred_read_ready(pred, /*consumer_kind=*/1u));
  if (c > bundles_.size()) ensure_bundle(c - 1u);
  const uint32_t jmp_c = static_cast<uint32_t>(bundles_.size());
  place_spu(jmp_c, make::spu_jmpr(0, pred));
  bundles_[jmp_c].no_compress = true;
  record_pred_read(pred, jmp_c);
  jmpr_fixups_.push_back(JmprFixup{jmp_c, target.id});
  // Emit 1 hardware delay-slot NOP after jmpr (uncompressed).
  ensure_bundle(jmp_c + 1u);
  bundles_[jmp_c + 1u].no_compress = true;
  bb_start_ = jmp_c + 2u;
}

LoopHandle VliwProgram::emit_loop_packet(const LoopPacket& lp, uint32_t min_c,
                                         bool r_start, SReg s_start,
                                         bool r_bound, SReg s_bound,
                                         bool r_step, SReg s_step) {
  if (open_loop_stack_.size() >= 4u) {
    throw std::logic_error("VliwProgram: Gaudi2 supports at most 4 nested hardware loops");
  }
  // Flush preheader so all live registers are settled before entering loop body.
  const uint32_t ready_c = std::max(max_in_flight_cycle(), min_c);
  if (ready_c > bundles_.size()) ensure_bundle(ready_c - 1u);
  const uint32_t loop_c = static_cast<uint32_t>(bundles_.size());
  ensure_bundle(loop_c + 1u);  // loop_c = loop packet, loop_c + 1 = delay slot NOP
  bundles_[loop_c].is_loop = true;
  bundles_[loop_c].no_compress = true;
  bundles_[loop_c].loop = lp;
  bundles_[loop_c + 1u].no_compress = true;

  if (r_start) { record_read(sreg_[s_start.idx], loop_c); note_loop_read_s(s_start.idx, loop_c); }
  if (r_bound) { record_read(sreg_[s_bound.idx], loop_c); note_loop_read_s(s_bound.idx, loop_c); }
  if (r_step)  { record_read(sreg_[s_step.idx], loop_c);  note_loop_read_s(s_step.idx, loop_c); }
  record_pred_read(lp.pred, loop_c);

  const uint32_t depth = static_cast<uint32_t>(open_loop_stack_.size());
  const uint32_t body_start = loop_c + 2u;
  bb_start_ = body_start;

  // Hardware loop counter S{32+depth} is ready at body_start.
  sreg_[32u + depth] = RegState{};

  LoopFrame frame{};
  frame.loop_bundle_idx = loop_c;
  frame.body_start_idx = body_start;
  frame.depth = depth;
  frame.open = true;
  frame.v_first_read.fill(kNoRead);
  frame.s_first_read.fill(kNoRead);
  frame.i_first_read.fill(kNoRead);
  frame.sp_first_read.fill(kNoRead);
  frame.vlm_first_read.fill(kNoRead);
  frame.st_part_first_read.fill(kNoRead);
  frame.v_last_write_ready.fill(0u);
  frame.s_last_write_ready.fill(0u);
  frame.i_last_write_ready.fill(0u);
  frame.sp_last_write_ready.fill(0u);
  frame.vlm_last_write_ready.fill(0u);
  frame.st_part_last_write_ready.fill(0u);

  const uint32_t fi = static_cast<uint32_t>(loop_frames_.size());
  loop_frames_.push_back(frame);
  open_loop_stack_.push_back(fi);
  return LoopHandle{fi};
}

LoopHandle VliwProgram::loop_begin_rrr(SReg start, SReg bound, SReg step,
                                       LoopCmp cmp, Pred pred) {
  make::check_s(start); make::check_s(bound); make::check_s(step);
  LoopPacket lp{};
  lp.start_reg = start; lp.bound_reg = bound; lp.step_reg = step;
  lp.cmp = cmp; lp.pred = pred;
  const uint32_t min_c = std::max({sreg_[start.idx].ready_main, sreg_[bound.idx].ready_main,
                                   sreg_[step.idx].ready_main, pred_read_ready(pred, 2u)});
  return emit_loop_packet(lp, min_c, true, start, true, bound, true, step);
}

LoopHandle VliwProgram::loop_begin_rri(SReg start, SReg bound, int32_t step_imm,
                                       LoopCmp cmp, Pred pred) {
  make::check_s(start); make::check_s(bound);
  LoopPacket lp{};
  lp.start_reg = start; lp.bound_reg = bound;
  lp.step_is_imm = true; lp.step_imm = static_cast<uint32_t>(step_imm);
  lp.cmp = cmp; lp.pred = pred;
  const uint32_t min_c = std::max({sreg_[start.idx].ready_main, sreg_[bound.idx].ready_main,
                                   pred_read_ready(pred, 2u)});
  return emit_loop_packet(lp, min_c, true, start, true, bound, false, SReg{0});
}

LoopHandle VliwProgram::loop_begin_iri(int32_t start_imm, SReg bound, int32_t step_imm,
                                       LoopCmp cmp, Pred pred) {
  make::check_s(bound);
  LoopPacket lp{};
  lp.start_is_imm = true; lp.start_imm = static_cast<uint32_t>(start_imm);
  lp.bound_reg = bound;
  lp.step_is_imm = true; lp.step_imm = static_cast<uint32_t>(step_imm);
  lp.cmp = cmp; lp.pred = pred;
  const uint32_t min_c = std::max(sreg_[bound.idx].ready_main, pred_read_ready(pred, 2u));
  return emit_loop_packet(lp, min_c, false, SReg{0}, true, bound, false, SReg{0});
}

void VliwProgram::loop_end(const LoopHandle& h) {
  if (open_loop_stack_.empty() || open_loop_stack_.back() != h.frame_idx) {
    throw std::logic_error("VliwProgram::loop_end: mismatched loop nesting");
  }
  open_loop_stack_.pop_back();
  LoopFrame& f = loop_frames_[h.frame_idx];
  f.open = false;

  // Gaudi2 hardware loop end constraints (verified against tpc-clang -march=gaudi2):
  //   1. Body has at least 6 bundles (matches tpc-clang minimum hardware loop size).
  //   2. Nested hardware loops have >= 4 uncompressed bundles between inner & outer end.
  //   3. Any branch target label inside the loop has >= 6 uncompressed bundles before end.
  uint32_t end_c = std::max(static_cast<uint32_t>(bundles_.size()), f.body_start_idx + 6u);
  if (f.has_inner_loop_end) {
    end_c = std::max(end_c, f.last_inner_loop_end + 4u);
  }
  if (f.has_label_inside) {
    end_c = std::max(end_c, f.max_label_pos + 6u);
  }

  // Backedge hazard check: for every register both written inside this loop and read inside
  // this loop, the next iteration executes `first_read` at offset `(first_read - body_start)`
  // after `end_c`. So we need: `end_c + (first_read - body_start) >= last_write_ready`!
  auto check_backedge = [&](const auto& first_read, const auto& last_wr_ready) {
    for (size_t i = 0; i < first_read.size(); ++i) {
      if (last_wr_ready[i] == 0u || first_read[i] == kNoRead) continue;
      const uint32_t next_iter_offset = first_read[i] - f.body_start_idx;
      if (last_wr_ready[i] > next_iter_offset) {
        end_c = std::max(end_c, last_wr_ready[i] - next_iter_offset);
      }
    }
  };
  check_backedge(f.v_first_read, f.v_last_write_ready);
  check_backedge(f.s_first_read, f.s_last_write_ready);
  check_backedge(f.i_first_read, f.i_last_write_ready);
  check_backedge(f.sp_first_read, f.sp_last_write_ready);
  check_backedge(f.vlm_first_read, f.vlm_last_write_ready);
  check_backedge(f.st_part_first_read, f.st_part_last_write_ready);

  if (end_c > bundles_.size()) {
    ensure_bundle(end_c - 1u);
  }
  const uint32_t end_bundle_idx = static_cast<uint32_t>(bundles_.size());
  f.end_bundle_idx = end_bundle_idx;

  // Mark loop entry target and last 5 bundles of the loop body uncompressed (matches tpc-clang).
  if (f.body_start_idx < bundles_.size()) {
    bundles_[f.body_start_idx].no_compress = true;
  }
  const uint32_t uncomp_tail_start = (end_bundle_idx >= 5u) ? (end_bundle_idx - 5u) : 0u;
  for (uint32_t bi = std::max(f.body_start_idx, uncomp_tail_start); bi < end_bundle_idx; ++bi) {
    bundles_[bi].no_compress = true;
  }
  if (f.has_label_inside) {
    for (uint32_t bi = f.max_label_pos; bi < end_bundle_idx; ++bi) {
      bundles_[bi].no_compress = true;
    }
  }

  // Notify enclosing outer hardware loop of our end index.
  if (!open_loop_stack_.empty()) {
    auto& parent = loop_frames_[open_loop_stack_.back()];
    parent.has_inner_loop_end = true;
    parent.last_inner_loop_end = std::max(parent.last_inner_loop_end, end_bundle_idx);
  }

  // Note: exact end_offset_bytes is patched in finalize() after 128-bit pair compression.
  bb_start_ = end_bundle_idx;
}

SwLoopHandle VliwProgram::sw_loop_begin_rr(SReg counter, SReg start, SReg bound,
                                           int32_t step_imm) {
  SwLoopHandle h{};
  h.counter = counter;
  h.bound = bound;
  h.step = step_imm;
  h.lbl_body = create_label();
  h.lbl_end = create_label();
  s_mov_i32(counter, start);
  s_cmp_geq_i32(SpReg{2}, counter, bound);
  jmpr(h.lbl_end, Pred::sp(SpReg{2}));
  bind(h.lbl_body);
  return h;
}

SwLoopHandle VliwProgram::sw_loop_begin_ir(SReg counter, int32_t start_imm, SReg bound,
                                           int32_t step_imm) {
  SwLoopHandle h{};
  h.counter = counter;
  h.bound = bound;
  h.step = step_imm;
  h.lbl_body = create_label();
  h.lbl_end = create_label();
  s_mov_i32_imm(counter, static_cast<uint32_t>(start_imm));
  s_cmp_geq_i32(SpReg{2}, counter, bound);
  jmpr(h.lbl_end, Pred::sp(SpReg{2}));
  bind(h.lbl_body);
  return h;
}

void VliwProgram::sw_loop_end(const SwLoopHandle& h) {
  s_add_i32_imm(h.counter, h.counter, h.step);
  s_cmp_less_i32(SpReg{2}, h.counter, h.bound);
  jmpr(h.lbl_body, Pred::sp(SpReg{2}));
  bind(h.lbl_end);
}

// --- Generic Hardware-Scoreboarded SPU / VPU Emitters ---
void VliwProgram::emit_spu_s(const SpuSlot& sl, SReg dst,
                             std::initializer_list<SReg> srcs, uint32_t s_lat) {
  const Pred p = sl.pred;
  uint32_t min_c = std::max(pred_read_ready(p), min_write_cycle(sreg_[dst.idx], s_lat, false));
  for (SReg r : srcs) min_c = std::max(min_c, sreg_[r.idx].ready_main);
  if (!p.is_always()) min_c = std::max(min_c, sreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Spu, min_c, sl.has_imm, sl.imm, p, false);
  place_spu(c, sl);
  for (SReg r : srcs) { record_read(sreg_[r.idx], c); note_loop_read_s(r.idx, c); }
  if (!p.is_always()) { record_read(sreg_[dst.idx], c); note_loop_read_s(dst.idx, c); }
  record_pred_read(p, c);
  record_write(sreg_[dst.idx], c, s_lat, lat::kSpuToStMmio, s_lat, s_lat, false);
  note_loop_write_s(dst.idx, c + std::max(s_lat, lat::kSpuToStMmio));
}

void VliwProgram::emit_spu_cmp(const SpuSlot& sl, SpReg dst, SReg a, SReg b) {
  const Pred p = sl.pred;
  uint32_t min_c = std::max({sreg_[a.idx].ready_main, sreg_[b.idx].ready_main,
                             pred_read_ready(p),
                             min_write_cycle(spreg_[dst.idx], lat::kSpuCmpToLoop, false)});
  if (!p.is_always()) min_c = std::max(min_c, spreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Spu, min_c, sl.has_imm, sl.imm, p, false);
  place_spu(c, sl);
  record_read(sreg_[a.idx], c); note_loop_read_s(a.idx, c);
  record_read(sreg_[b.idx], c); note_loop_read_s(b.idx, c);
  if (!p.is_always()) { record_read(spreg_[dst.idx], c); note_loop_read_sp(dst.idx, c); }
  record_pred_read(p, c);
  record_write(spreg_[dst.idx], c, lat::kSpuCmpToPred, lat::kSpuCmpToJmpr,
               lat::kSpuCmpToPred, lat::kSpuCmpToLoop, false);
  spreg_[dst.idx].ready_loop = std::max(spreg_[dst.idx].ready_loop, c + lat::kSpuCmpToLoop);
  note_loop_write_sp(dst.idx, c + lat::kSpuCmpToLoop);
}

void VliwProgram::emit_vpu_v(const VpuSlot& sl, VReg dst, std::initializer_list<VReg> vsrcs,
                             uint32_t v_lat, bool partial, const SReg* s_src) {
  const Pred p = sl.pred;
  uint32_t min_c = std::max(pred_read_ready(p), min_write_cycle(vreg_[dst.idx], v_lat, partial));
  for (VReg r : vsrcs) min_c = std::max(min_c, vreg_[r.idx].ready_main);
  if (s_src) min_c = std::max(min_c, sreg_[s_src->idx].ready_main);
  if (!p.is_always()) min_c = std::max(min_c, vreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Vpu, min_c, sl.has_imm, sl.imm, p, false);
  place_vpu(c, sl);
  for (VReg r : vsrcs) { record_read(vreg_[r.idx], c); note_loop_read_v(r.idx, c); }
  if (s_src) { record_read(sreg_[s_src->idx], c); note_loop_read_s(s_src->idx, c); }
  if (!p.is_always()) { record_read(vreg_[dst.idx], c); note_loop_read_v(dst.idx, c); }
  record_pred_read(p, c);
  record_write(vreg_[dst.idx], c, v_lat, v_lat, lat::kToStTnsr, v_lat, partial);
  note_loop_write_v(dst.idx, c + v_lat);
}

void VliwProgram::emit_vpu_mac(const VpuSlot& sl, VReg acc, std::initializer_list<VReg> vsrcs) {
  const Pred p = sl.pred;
  // Hardware verified: unconditional mac acc reads ready_alt (4 cycles from prior mac);
  // predicated mac & a/b operands read ready_main (6 cycles).
  const uint32_t acc_ready = p.is_always() ? vreg_[acc.idx].ready_alt : vreg_[acc.idx].ready_main;
  uint32_t min_c = std::max({acc_ready, pred_read_ready(p),
                             min_write_cycle(vreg_[acc.idx], lat::kVpuFma, false)});
  for (VReg r : vsrcs) min_c = std::max(min_c, vreg_[r.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Vpu, min_c, sl.has_imm, sl.imm, p, false);
  place_vpu(c, sl);
  for (VReg r : vsrcs) { record_read(vreg_[r.idx], c); note_loop_read_v(r.idx, c); }
  record_read(vreg_[acc.idx], c); note_loop_read_v(acc.idx, c);
  record_pred_read(p, c);
  record_write(vreg_[acc.idx], c, lat::kVpuFma, lat::kVpuMacAccFwd,
               lat::kToStTnsr, lat::kVpuFma, false);
  note_loop_write_v(acc.idx, c + lat::kVpuFma);
}

void VliwProgram::emit_vpu_d(const VpuSlot& sl, DReg dst, VReg src, uint32_t v_lat) {
  const Pred p = sl.pred;
  uint32_t min_c = std::max({vreg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(vreg_[dst.lo().idx], v_lat, false),
                             min_write_cycle(vreg_[dst.hi().idx], v_lat, false)});
  if (!p.is_always()) {
    min_c = std::max({min_c, vreg_[dst.lo().idx].ready_main, vreg_[dst.hi().idx].ready_main});
  }
  const uint32_t c = find_slot_cycle(SlotKind::Vpu, min_c, sl.has_imm, sl.imm, p, false);
  place_vpu(c, sl);
  record_read(vreg_[src.idx], c); note_loop_read_v(src.idx, c);
  if (!p.is_always()) {
    record_read(vreg_[dst.lo().idx], c); note_loop_read_v(dst.lo().idx, c);
    record_read(vreg_[dst.hi().idx], c); note_loop_read_v(dst.hi().idx, c);
  }
  record_pred_read(p, c);
  record_write(vreg_[dst.lo().idx], c, v_lat, v_lat, lat::kToStTnsr, v_lat, false);
  record_write(vreg_[dst.hi().idx], c, v_lat, v_lat, lat::kToStTnsr, v_lat, false);
  note_loop_write_v(dst.lo().idx, c + v_lat);
  note_loop_write_v(dst.hi().idx, c + v_lat);
}

// --- SPU Operations ---
void VliwProgram::s_add_i32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Add, OpType::I32, dst, a, b, p), dst, {a, b});
}
void VliwProgram::s_add_i32_imm(SReg dst, SReg a, int32_t imm, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Add, OpType::I32, dst, a, static_cast<uint32_t>(imm), p),
             dst, {a});
}
void VliwProgram::s_sub_i32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Sub, OpType::I32, dst, a, b, p), dst, {a, b});
}
void VliwProgram::s_mul_i32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Mul, OpType::I32, dst, a, b, p), dst, {a, b});
}
void VliwProgram::s_min_i32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Min, OpType::I32, dst, a, b, p), dst, {a, b});
}
void VliwProgram::s_min_i32_imm(SReg dst, SReg a, int32_t imm, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Min, OpType::I32, dst, a, static_cast<uint32_t>(imm), p),
             dst, {a});
}
void VliwProgram::s_max_i32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Max, OpType::I32, dst, a, b, p), dst, {a, b});
}
void VliwProgram::s_max_i32_imm(SReg dst, SReg a, int32_t imm, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Max, OpType::I32, dst, a, static_cast<uint32_t>(imm), p),
             dst, {a});
}
void VliwProgram::s_and_i32_imm(SReg dst, SReg a, uint32_t imm, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::And, OpType::I32, dst, a, imm, p), dst, {a});
}
void VliwProgram::s_or_i32_imm(SReg dst, SReg a, uint32_t imm, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Or, OpType::I32, dst, a, imm, p), dst, {a});
}
void VliwProgram::s_shl_i32_imm(SReg dst, SReg a, uint32_t shift, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Shl, OpType::I32, dst, a, shift, p), dst, {a});
}
void VliwProgram::s_shr_i32_imm(SReg dst, SReg a, uint32_t shift, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Shr, OpType::I32, dst, a, shift, p), dst, {a});
}
void VliwProgram::s_shr_u32_imm(SReg dst, SReg a, uint32_t shift, Pred p) {
  emit_spu_s(make::spu_alu_imm(SpuOp::Shr, OpType::U32, dst, a, shift, p), dst, {a});
}
void VliwProgram::s_mov_i32(SReg dst, SReg src, Pred p) {
  emit_spu_s(make::spu_mov(OpType::I32, dst, src, p), dst, {src});
}
void VliwProgram::s_mov_i32_imm(SReg dst, uint32_t imm, Pred p) {
  emit_spu_s(make::spu_mov_imm(OpType::I32, dst, imm, p), dst, {});
}
void VliwProgram::s_add_f32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Add, OpType::F32, dst, a, b, p), dst, {a, b});
}
void VliwProgram::s_mul_f32(SReg dst, SReg a, SReg b, Pred p) {
  emit_spu_s(make::spu_alu(SpuOp::Mul, OpType::F32, dst, a, b, p), dst, {a, b}, lat::kSpuMulF32);
}
void VliwProgram::s_cmp_less_i32(SpReg dst, SReg a, SReg b, Pred p) {
  emit_spu_cmp(make::spu_cmp(SpuOp::CmpLess, OpType::I32, dst, a, b, p), dst, a, b);
}
void VliwProgram::s_cmp_geq_i32(SpReg dst, SReg a, SReg b, Pred p) {
  emit_spu_cmp(make::spu_cmp(SpuOp::CmpGeq, OpType::I32, dst, a, b, p), dst, a, b);
}
void VliwProgram::s_cmp_eq_i32(SpReg dst, SReg a, SReg b, Pred p) {
  emit_spu_cmp(make::spu_cmp(SpuOp::CmpEq, OpType::I32, dst, a, b, p), dst, a, b);
}

void VliwProgram::s_add_irf(IReg dst, IReg a, IReg b, uint8_t mask, Pred p) {
  const SpuSlot sl = make::spu_add_irf(dst, a, b, mask, p);
  uint32_t min_c = std::max({ireg_[a.idx].ready_main, ireg_[b.idx].ready_main,
                             pred_read_ready(p),
                             min_write_cycle(ireg_[dst.idx], lat::kAddIrf, false)});
  if (!p.is_always()) min_c = std::max(min_c, ireg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Spu, min_c, false, 0u, p, false);
  place_spu(c, sl);
  record_read(ireg_[a.idx], c); note_loop_read_i(a.idx, c);
  record_read(ireg_[b.idx], c); note_loop_read_i(b.idx, c);
  if (!p.is_always()) { record_read(ireg_[dst.idx], c); note_loop_read_i(dst.idx, c); }
  record_pred_read(p, c);
  record_write(ireg_[dst.idx], c, lat::kAddIrf, lat::kAddIrf, lat::kAddIrf, lat::kAddIrf, false);
  note_loop_write_i(dst.idx, c + lat::kAddIrf);
}

void VliwProgram::s_mov_irf_dim(SReg dst, IReg src, uint8_t dim, Pred p) {
  const SpuSlot sl = make::spu_mov_irf_dim(dst, src, dim, p);
  uint32_t min_c = std::max({ireg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(sreg_[dst.idx], lat::kSpuAlu, false)});
  if (!p.is_always()) min_c = std::max(min_c, sreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Spu, min_c, false, 0u, p, false);
  place_spu(c, sl);
  record_read(ireg_[src.idx], c); note_loop_read_i(src.idx, c);
  if (!p.is_always()) { record_read(sreg_[dst.idx], c); note_loop_read_s(dst.idx, c); }
  record_pred_read(p, c);
  record_write(sreg_[dst.idx], c, lat::kSpuAlu, lat::kSpuToStMmio,
               lat::kSpuAlu, lat::kSpuAlu, false);
  note_loop_write_s(dst.idx, c + lat::kSpuAlu);
}

void VliwProgram::s_convert_i32_to_f32(SReg dst, SReg src, Pred p) {
  emit_spu_s(make::spu_convert_i32_to_f32(dst, src, p), dst, {src});
}
void VliwProgram::s_convert_bf16_to_f32(SReg dst, SReg src, Pred p) {
  emit_spu_s(make::spu_convert_bf16_to_f32(dst, src, p), dst, {src});
}
void VliwProgram::s_convert_f16_to_f32(SReg dst, SReg src, Pred p) {
  emit_spu_s(make::spu_convert_f16_to_f32(dst, src, p), dst, {src});
}

// --- Multi-Slot Flexible Helpers ---
void VliwProgram::set_indx(IReg dst, uint8_t mask, SReg src, Pred p) {
  make::check_i(dst); make::check_mask(mask); make::check_s(src);
  const bool partial = (mask != 0x1fu);
  uint32_t min_c = std::max({sreg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(ireg_[dst.idx], lat::kSetIndx, partial)});
  if (!p.is_always()) min_c = std::max(min_c, ireg_[dst.idx].ready_main);
  const uint32_t c_spu = p.is_vector()
      ? std::numeric_limits<uint32_t>::max()
      : find_slot_cycle(SlotKind::Spu, min_c, false, 0u, p, false);
  const uint32_t c_ld = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  const uint32_t c_st = find_slot_cycle(SlotKind::Store, min_c, false, 0u, p, true);

  uint32_t c = c_spu;
  if (c_spu <= c_ld && c_spu <= c_st) {
    place_spu(c_spu, make::spu_set_indx(dst, mask, src, p));
  } else if (c_ld <= c_st) {
    c = c_ld;
    place_load(c_ld, make::ld_set_indx(dst, mask, src, p));
  } else {
    c = c_st;
    place_store(c_st, make::st_set_indx(dst, mask, src, p));
  }
  record_read(sreg_[src.idx], c); note_loop_read_s(src.idx, c);
  if (!p.is_always()) { record_read(ireg_[dst.idx], c); note_loop_read_i(dst.idx, c); }
  record_pred_read(p, c);
  record_write(ireg_[dst.idx], c, lat::kSetIndx, lat::kSetIndx,
               lat::kSetIndx, lat::kSetIndx, partial);
  note_loop_write_i(dst.idx, c + lat::kSetIndx);
}

void VliwProgram::set_indx_imm(IReg dst, uint8_t mask, uint32_t imm, Pred p) {
  make::check_i(dst); make::check_mask(mask);
  const bool partial = (mask != 0x1fu);
  const bool has_imm = (imm != 0u);
  uint32_t min_c = std::max(pred_read_ready(p),
                            min_write_cycle(ireg_[dst.idx], lat::kSetIndx, partial));
  if (!p.is_always()) min_c = std::max(min_c, ireg_[dst.idx].ready_main);
  const uint32_t c_spu = p.is_vector()
      ? std::numeric_limits<uint32_t>::max()
      : find_slot_cycle(SlotKind::Spu, min_c, has_imm, imm, p, false);
  const uint32_t c_ld = find_slot_cycle(SlotKind::Load, min_c, has_imm, imm, p, true);
  const uint32_t c_st = find_slot_cycle(SlotKind::Store, min_c, has_imm, imm, p, true);

  uint32_t c = c_spu;
  if (c_spu <= c_ld && c_spu <= c_st) {
    place_spu(c_spu, make::spu_set_indx_imm(dst, mask, imm, p));
  } else if (c_ld <= c_st) {
    c = c_ld;
    place_load(c_ld, make::ld_set_indx_imm(dst, mask, imm, p));
  } else {
    c = c_st;
    place_store(c_st, make::st_set_indx_imm(dst, mask, imm, p));
  }
  if (!p.is_always()) { record_read(ireg_[dst.idx], c); note_loop_read_i(dst.idx, c); }
  record_pred_read(p, c);
  record_write(ireg_[dst.idx], c, lat::kSetIndx, lat::kSetIndx,
               lat::kSetIndx, lat::kSetIndx, partial);
  note_loop_write_i(dst.idx, c + lat::kSetIndx);
}

void VliwProgram::mov_irf(IReg dst, IReg src, uint8_t mask, Pred p) {
  make::check_i(dst); make::check_i(src); make::check_mask(mask);
  const bool partial = (mask != 0x1fu);
  uint32_t min_c = std::max({ireg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(ireg_[dst.idx], lat::kSetIndx, partial)});
  if (!p.is_always()) min_c = std::max(min_c, ireg_[dst.idx].ready_main);
  const uint32_t c_spu = p.is_vector()
      ? std::numeric_limits<uint32_t>::max()
      : find_slot_cycle(SlotKind::Spu, min_c, false, 0u, p, false);
  const uint32_t c_ld = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  uint32_t c = c_spu;
  if (c_spu <= c_ld) {
    place_spu(c_spu, make::spu_mov_irf(dst, src, mask, p));
  } else {
    c = c_ld;
    place_load(c_ld, make::ld_mov_irf(dst, src, mask, p));
  }
  record_read(ireg_[src.idx], c); note_loop_read_i(src.idx, c);
  if (!p.is_always()) { record_read(ireg_[dst.idx], c); note_loop_read_i(dst.idx, c); }
  record_pred_read(p, c);
  record_write(ireg_[dst.idx], c, lat::kSetIndx, lat::kSetIndx,
               lat::kSetIndx, lat::kSetIndx, partial);
  note_loop_write_i(dst.idx, c + lat::kSetIndx);
}

void VliwProgram::gen_addr(AdReg dst, uint32_t tid, IReg coord, Pred p) {
  make::check_ad(dst); make::check_tid(tid); make::check_i(coord);
  uint32_t min_c = std::max({ireg_[coord.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(adreg_[dst.idx], lat::kGenAddr, false)});
  if (!p.is_always()) min_c = std::max(min_c, adreg_[dst.idx].ready_main);
  const uint32_t c_ld = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  const uint32_t c_st = find_slot_cycle(SlotKind::Store, min_c, false, 0u, p, true);
  uint32_t c = c_st;
  if (c_st <= c_ld) {
    place_store(c_st, make::st_gen_addr(dst, tid, coord, p));
  } else {
    c = c_ld;
    place_load(c_ld, make::ld_gen_addr(dst, tid, coord, p));
  }
  record_read(ireg_[coord.idx], c); note_loop_read_i(coord.idx, c);
  if (!p.is_always()) record_read(adreg_[dst.idx], c);
  record_pred_read(p, c);
  record_write(adreg_[dst.idx], c, lat::kGenAddr, lat::kGenAddr,
               lat::kGenAddr, lat::kGenAddr, false);
}

// --- LOAD / STORE Operations ---
void VliwProgram::ld_mmio(SReg dst, uint32_t mmio_addr) {
  const LoadSlot sl = make::ld_mmio(dst, mmio_addr);
  const uint32_t min_c = std::max(last_mmio_op_,
                                  min_write_cycle(sreg_[dst.idx], lat::kLdScalar, false));
  const uint32_t c = find_slot_cycle(SlotKind::Load, min_c, sl.has_imm, sl.imm, sl.pred, true);
  place_load(c, sl);
  last_mmio_op_ = c + 1u;
  record_write(sreg_[dst.idx], c, lat::kLdScalar, lat::kSpuToStMmio,
               lat::kLdScalar, lat::kLdScalar, false);
  note_loop_write_s(dst.idx, c + lat::kLdScalar);
}

void VliwProgram::st_mmio(uint32_t mmio_addr, SReg src) {
  const StoreSlot sl = make::st_mmio(mmio_addr, src);
  // SPU -> st_l mmio requires 7 cycles (exact prologue timing).
  const uint32_t min_c = std::max(last_mmio_op_, sreg_[src.idx].ready_alt);
  const uint32_t c = find_slot_cycle(SlotKind::Store, min_c, sl.has_imm, sl.imm, sl.pred, true);
  place_store(c, sl);
  record_read(sreg_[src.idx], c); note_loop_read_s(src.idx, c);
  last_mmio_op_ = c + 1u;
}

void VliwProgram::ld_g(SReg dst, AdReg ad, Pred p) {
  const LoadSlot sl = make::ld_g(dst, ad, p);
  uint32_t min_c = std::max({adreg_[ad.idx].ready_main, pred_read_ready(p),
                             last_scalar_mem_,
                             min_write_cycle(sreg_[dst.idx], lat::kLdScalar, false)});
  if (!p.is_always()) min_c = std::max(min_c, sreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  place_load(c, sl);
  record_read(adreg_[ad.idx], c);
  if (!p.is_always()) { record_read(sreg_[dst.idx], c); note_loop_read_s(dst.idx, c); }
  record_pred_read(p, c);
  record_write(sreg_[dst.idx], c, lat::kLdScalar, lat::kSpuToStMmio,
               lat::kLdScalar, lat::kLdScalar, false);
  note_loop_write_s(dst.idx, c + lat::kSpuToStMmio);
  last_scalar_mem_ = std::max(last_scalar_mem_, c + 1u);
}

void VliwProgram::st_g(AdReg ad, SReg src, Pred p) {
  const StoreSlot sl = make::st_g(ad, src, p);
  // Gaudi2 TPC scalar SPU/LD -> st_g requires 7 cycles (`ready_alt`, verified vs tpc-clang).
  const uint32_t min_c = std::max({adreg_[ad.idx].ready_main, sreg_[src.idx].ready_alt,
                                   pred_read_ready(p), last_scalar_mem_});
  const uint32_t c = find_slot_cycle(SlotKind::Store, min_c, false, 0u, p, true);
  place_store(c, sl);
  record_read(adreg_[ad.idx], c);
  record_read(sreg_[src.idx], c); note_loop_read_s(src.idx, c);
  record_pred_read(p, c);
  last_scalar_mem_ = std::max(last_scalar_mem_, c + 1u);
  used_st_g_ = true;
}

void VliwProgram::ld_tnsr(VReg dst, uint32_t tid, IReg coord, uint8_t flags, Pred p) {
  const LoadSlot sl = make::ld_tnsr(dst, tid, coord, flags, p);
  uint32_t min_c = std::max({ireg_[coord.idx].ready_main, pred_read_ready(p),
                             last_tnsr_store_,
                             min_write_cycle(vreg_[dst.idx], lat::kLdTnsr, false)});
  if (!p.is_always()) min_c = std::max(min_c, vreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  place_load(c, sl);
  record_read(ireg_[coord.idx], c); note_loop_read_i(coord.idx, c);
  if (!p.is_always()) { record_read(vreg_[dst.idx], c); note_loop_read_v(dst.idx, c); }
  record_pred_read(p, c);
  record_write(vreg_[dst.idx], c, lat::kLdTnsr, lat::kLdTnsr,
               lat::kToStTnsr, lat::kLdTnsr, false);
  note_loop_write_v(dst.idx, c + lat::kLdTnsr);
  last_tnsr_load_ = std::max(last_tnsr_load_, c);
}

void VliwProgram::st_tnsr(uint32_t tid, IReg coord, VReg src, uint16_t flags, Pred p) {
  const StoreSlot sl = make::st_tnsr(tid, coord, src, flags, p);
  uint32_t min_c = std::max({ireg_[coord.idx].ready_main, vreg_[src.idx].ready_st,
                             pred_read_ready(p), last_tnsr_load_});
  if ((flags & st_sw::kPartial) != 0u) {
    min_c = std::max(min_c, st_partial_.ready_main);
  }
  const uint32_t c = find_slot_cycle(SlotKind::Store, min_c, false, 0u, p, true);
  place_store(c, sl);
  record_read(ireg_[coord.idx], c); note_loop_read_i(coord.idx, c);
  record_read(vreg_[src.idx], c); note_loop_read_v(src.idx, c);
  if ((flags & st_sw::kPartial) != 0u) {
    record_read(st_partial_, c);
    note_loop_read_st_partial(c);
  }
  record_pred_read(p, c);
  last_tnsr_store_ = std::max(last_tnsr_store_, c + 1u);
}

void VliwProgram::ld_l_v(VReg dst, uint32_t vlm_byte_off) {
  if ((vlm_byte_off & 0xffu) != 0u || (vlm_byte_off >> 8u) >= 256u) {
    throw std::invalid_argument("VliwProgram::ld_l_v: VLM offset must be 256B-aligned in [0, 64KiB)");
  }
  const uint32_t slot = vlm_byte_off >> 8u;
  const LoadSlot sl = make::ld_l_v_imm(dst, vlm_byte_off);
  const uint32_t min_c = std::max({vlm_last_write_[slot],
                                   min_write_cycle(vreg_[dst.idx], lat::kLdVlm, false)});
  const uint32_t c = find_slot_cycle(SlotKind::Load, min_c, sl.has_imm, sl.imm, sl.pred, true);
  place_load(c, sl);
  vlm_last_read_[slot] = std::max(vlm_last_read_[slot], c);
  note_loop_read_vlm(slot, c);
  record_write(vreg_[dst.idx], c, lat::kLdVlm, lat::kLdVlm,
               lat::kToStTnsr, lat::kLdVlm, false, /*lat_vlm_st=*/lat::kToStTnsr);
  note_loop_write_v(dst.idx, c + lat::kLdVlm);
}

void VliwProgram::st_l_v(uint32_t vlm_byte_off, VReg src, Pred p) {
  if ((vlm_byte_off & 0xffu) != 0u || (vlm_byte_off >> 8u) >= 256u) {
    throw std::invalid_argument("VliwProgram::st_l_v: VLM offset must be 256B-aligned in [0, 64KiB)");
  }
  const uint32_t slot = vlm_byte_off >> 8u;
  const StoreSlot sl = make::st_l_v_imm(vlm_byte_off, src, p);
  const uint32_t min_c = std::max({vreg_[src.idx].ready_vlm_st, pred_read_ready(p),
                                   vlm_last_read_[slot], vlm_last_write_[slot]});
  const uint32_t c = find_slot_cycle(SlotKind::Store, min_c, sl.has_imm, sl.imm, p, true);
  place_store(c, sl);
  record_read(vreg_[src.idx], c); note_loop_read_v(src.idx, c);
  record_pred_read(p, c);
  vlm_last_write_[slot] = std::max(vlm_last_write_[slot], c + lat::kStVlmToLdVlm);
  note_loop_write_vlm(slot, c + lat::kStVlmToLdVlm);
}

void VliwProgram::mov_vs(VReg dst, SReg src, OpType dt, Pred p) {
  const LoadSlot sl = make::ld_mov_vs(dt, dst, src, p);
  uint32_t min_c = std::max({sreg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(vreg_[dst.idx], lat::kVpuAlu, false)});
  if (!p.is_always()) min_c = std::max(min_c, vreg_[dst.idx].ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  place_load(c, sl);
  record_read(sreg_[src.idx], c); note_loop_read_s(src.idx, c);
  if (!p.is_always()) { record_read(vreg_[dst.idx], c); note_loop_read_v(dst.idx, c); }
  record_pred_read(p, c);
  record_write(vreg_[dst.idx], c, lat::kVpuAlu, lat::kVpuAlu,
               lat::kToStTnsr, lat::kVpuAlu, false);
  note_loop_write_v(dst.idx, c + lat::kVpuAlu);
}

void VliwProgram::mov_vi(VReg dst, uint32_t imm, OpType dt, Pred p) {
  const LoadSlot ld = make::ld_mov_vi(dt, dst, imm, p);
  const VpuSlot vp = make::vpu_mov_imm(dt, dst, imm, p);
  uint32_t min_c = std::max(pred_read_ready(p),
                            min_write_cycle(vreg_[dst.idx], lat::kVpuAlu, false));
  if (!p.is_always()) min_c = std::max(min_c, vreg_[dst.idx].ready_main);
  // Prefer LOAD slot (keeps VPU free for math!), unless VPU finishes strictly earlier.
  const uint32_t c_ld = find_slot_cycle(SlotKind::Load, min_c, ld.has_imm, ld.imm, p, true);
  const uint32_t c_vp = find_slot_cycle(SlotKind::Vpu, min_c, vp.has_imm, vp.imm, p, false);
  uint32_t c = c_ld;
  if (c_ld <= c_vp) {
    place_load(c_ld, ld);
  } else {
    c = c_vp;
    place_vpu(c_vp, vp);
  }
  if (!p.is_always()) { record_read(vreg_[dst.idx], c); note_loop_read_v(dst.idx, c); }
  record_pred_read(p, c);
  record_write(vreg_[dst.idx], c, lat::kVpuAlu, lat::kVpuAlu,
               lat::kToStTnsr, lat::kVpuAlu, false);
  note_loop_write_v(dst.idx, c + lat::kVpuAlu);
}

void VliwProgram::mov_vv(VReg dst, VReg src, Pred p) {
  if (dst == src && p.is_always()) return;
  const LoadSlot ld = make::ld_mov_vv(dst, src, p);
  const VpuSlot vp = make::vpu_mov_vv(dst, src, p);
  uint32_t min_c = std::max({vreg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(vreg_[dst.idx], lat::kVpuAlu, false)});
  if (!p.is_always()) min_c = std::max(min_c, vreg_[dst.idx].ready_main);
  const uint32_t c_ld = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  const uint32_t c_vp = find_slot_cycle(SlotKind::Vpu, min_c, false, 0u, p, false);
  uint32_t c = c_ld;
  if (c_ld <= c_vp) {
    place_load(c_ld, ld);
  } else {
    c = c_vp;
    place_vpu(c_vp, vp);
  }
  record_read(vreg_[src.idx], c); note_loop_read_v(src.idx, c);
  if (!p.is_always()) { record_read(vreg_[dst.idx], c); note_loop_read_v(dst.idx, c); }
  record_pred_read(p, c);
  record_write(vreg_[dst.idx], c, lat::kVpuAlu, lat::kVpuAlu,
               lat::kToStTnsr, lat::kVpuAlu, false);
  note_loop_write_v(dst.idx, c + lat::kVpuAlu);
}

void VliwProgram::mov_st_partial_reg(SReg src, Pred p) {
  const LoadSlot sl = make::ld_mov_st_partial_reg(src, p);
  uint32_t min_c = std::max({sreg_[src.idx].ready_main, pred_read_ready(p),
                             min_write_cycle(st_partial_, lat::kStPartial, false)});
  if (!p.is_always()) min_c = std::max(min_c, st_partial_.ready_main);
  const uint32_t c = find_slot_cycle(SlotKind::Load, min_c, false, 0u, p, true);
  place_load(c, sl);
  record_read(sreg_[src.idx], c); note_loop_read_s(src.idx, c);
  if (!p.is_always()) { record_read(st_partial_, c); note_loop_read_st_partial(c); }
  record_pred_read(p, c);
  record_write(st_partial_, c, lat::kStPartial, lat::kStPartial,
               lat::kStPartial, lat::kStPartial, false);
  note_loop_write_st_partial(c + lat::kStPartial);
}

// --- VPU Operations ---
void VliwProgram::v_add_f32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Add, OpType::F32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_add_f32_imm(VReg dst, VReg a, float imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Add, OpType::F32, dst, a, float_to_u32(imm), 0u, p),
             dst, {a});
}
void VliwProgram::v_sub_f32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Sub, OpType::F32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_sub_f32_imm(VReg dst, VReg a, float imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Sub, OpType::F32, dst, a, float_to_u32(imm), 0u, p),
             dst, {a});
}
void VliwProgram::v_mul_f32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Mul, OpType::F32, dst, a, b, 0u, p),
             dst, {a, b}, lat::kVpuFma);
}
void VliwProgram::v_mul_f32_imm(VReg dst, VReg a, float imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Mul, OpType::F32, dst, a, float_to_u32(imm), 0u, p),
             dst, {a}, lat::kVpuFma);
}
void VliwProgram::v_mac_f32(VReg acc, VReg a, VReg b, bool neg, Pred p) {
  emit_vpu_mac(make::vpu_bin_vv(VpuOp::Mac, OpType::F32, acc, a, b,
                                neg ? vpu_sw::kMacNeg : vpu_sw::kNone, p),
               acc, {a, b});
}
void VliwProgram::v_mac_f32_imm(VReg acc, VReg a, float b_imm, bool neg, Pred p) {
  emit_vpu_mac(make::vpu_bin_vi(VpuOp::Mac, OpType::F32, acc, a, float_to_u32(b_imm),
                                neg ? vpu_sw::kMacNeg : vpu_sw::kNone, p),
               acc, {a});
}
void VliwProgram::v_min_f32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Min, OpType::F32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_min_f32_imm(VReg dst, VReg a, float imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Min, OpType::F32, dst, a, float_to_u32(imm), 0u, p),
             dst, {a});
}
void VliwProgram::v_max_f32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Max, OpType::F32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_max_f32_imm(VReg dst, VReg a, float imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Max, OpType::F32, dst, a, float_to_u32(imm), 0u, p),
             dst, {a});
}
void VliwProgram::v_abs_f32(VReg dst, VReg a, Pred p) {
  emit_vpu_v(make::vpu_abs_f32(dst, a, p), dst, {a});
}
void VliwProgram::v_add_i32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Add, OpType::I32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_add_i32_imm(VReg dst, VReg a, int32_t imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Add, OpType::I32, dst, a, static_cast<uint32_t>(imm), 0u, p),
             dst, {a});
}
void VliwProgram::v_add_i32_s(VReg dst, VReg a, SReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vs(VpuOp::Add, OpType::I32, dst, a, b, 0u, p),
             dst, {a}, lat::kVpuAlu, false, &b);
}
void VliwProgram::v_add_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Add, OpType::U32, dst, a, imm, 0u, p), dst, {a});
}
void VliwProgram::v_sub_i32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Sub, OpType::I32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_sub_i32_imm(VReg dst, VReg a, int32_t imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Sub, OpType::I32, dst, a, static_cast<uint32_t>(imm), 0u, p),
             dst, {a});
}
void VliwProgram::v_mul_i32_d_imm(DReg dst, VReg a, uint32_t imm, Pred p) {
  emit_vpu_d(make::vpu_mul_i32_d_imm(dst, a, imm, p), dst, a);
}
void VliwProgram::v_and_u32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::And, OpType::U32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_and_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::And, OpType::U32, dst, a, imm, 0u, p), dst, {a});
}
void VliwProgram::v_or_u32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Or, OpType::U32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_or_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Or, OpType::U32, dst, a, imm, 0u, p), dst, {a});
}
void VliwProgram::v_xor_u32(VReg dst, VReg a, VReg b, Pred p) {
  emit_vpu_v(make::vpu_bin_vv(VpuOp::Xor, OpType::U32, dst, a, b, 0u, p), dst, {a, b});
}
void VliwProgram::v_xor_u32_imm(VReg dst, VReg a, uint32_t imm, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Xor, OpType::U32, dst, a, imm, 0u, p), dst, {a});
}
void VliwProgram::v_shl_i32_imm(VReg dst, VReg a, uint32_t shift, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Shl, OpType::I32, dst, a, shift, 0u, p), dst, {a});
}
void VliwProgram::v_shr_i32_imm(VReg dst, VReg a, uint32_t shift, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Shr, OpType::I32, dst, a, shift, 0u, p), dst, {a});
}
void VliwProgram::v_shr_u32_imm(VReg dst, VReg a, uint32_t shift, Pred p) {
  emit_vpu_v(make::vpu_bin_vi(VpuOp::Shr, OpType::U32, dst, a, shift, 0u, p), dst, {a});
}

void VliwProgram::v_read_lane_id_32(VReg dst) {
  emit_vpu_v(make::vpu_read_lane_id_32(dst), dst, {});
}

void VliwProgram::v_mov_vp_zero(VpReg dst) {
  const VpuSlot sl = make::vpu_mov_vp_zero(dst);
  const uint32_t min_c = min_write_cycle(vpreg_[dst.idx], lat::kVpuAlu, false);
  const uint32_t c = find_slot_cycle(SlotKind::Vpu, min_c, false, 0u, Pred::always(), false);
  place_vpu(c, sl);
  record_write(vpreg_[dst.idx], c, lat::kVpuAlu, lat::kVpuAlu, lat::kVpuAlu, lat::kVpuAlu, false);
}

void VliwProgram::v_mov_vp_group_imm(VpReg dst, uint8_t group, uint32_t imm) {
  const VpuSlot sl = make::vpu_mov_vp_group_imm(dst, group, imm);
  // Wait for prior mov VP,0 to complete before setting group bits (matches tpc-clang 3-4 cycle spacing).
  const uint32_t min_c = std::max(vpreg_[dst.idx].ready_main,
                                  min_write_cycle(vpreg_[dst.idx], lat::kVpuAlu, false));
  const uint32_t c = find_slot_cycle(SlotKind::Vpu, min_c, sl.has_imm, sl.imm, Pred::always(), false);
  place_vpu(c, sl);
  record_write(vpreg_[dst.idx], c, lat::kVpuAlu, lat::kVpuAlu, lat::kVpuAlu, lat::kVpuAlu, false);
}

void VliwProgram::v_sel(VpuOp sel_op, OpType dt, VReg dst, VReg a, VReg b,
                        VReg c_true, VReg d_false) {
  emit_vpu_v(make::vpu_sel_vvvv(sel_op, dt, dst, a, b, c_true, d_false),
             dst, {a, b, c_true, d_false});
}
void VliwProgram::v_sel_s(VpuOp sel_op, OpType dt, VReg dst, VReg a, SReg b,
                          VReg c_true, VReg d_false) {
  emit_vpu_v(make::vpu_sel_vsvv(sel_op, dt, dst, a, b, c_true, d_false),
             dst, {a, c_true, d_false}, lat::kVpuAlu, false, &b);
}
void VliwProgram::v_sel_bi(VpuOp sel_op, OpType dt, VReg dst, VReg a, uint32_t b_imm,
                           VReg c_true, VReg d_false) {
  emit_vpu_v(make::vpu_sel_vivv(sel_op, dt, dst, a, b_imm, c_true, d_false),
             dst, {a, c_true, d_false});
}
void VliwProgram::v_sel_di(VpuOp sel_op, OpType dt, VReg dst, VReg a, VReg b,
                           VReg c_true, uint32_t d_imm) {
  emit_vpu_v(make::vpu_sel_vvvi(sel_op, dt, dst, a, b, c_true, d_imm),
             dst, {a, b, c_true});
}

// --- Conversions, Packs, Unpacks, Cross-Lane Moves ---
void VliwProgram::v_convert_bf16_to_f32_all(DReg dst, VReg src) {
  make::check_d(dst); make::check_v(src);
  emit_vpu_d(make::vpu_convert(OpType::BF16, OpType::F32, true, dst.idx, src.idx), dst, src);
}
void VliwProgram::v_convert_f16_to_f32_all(DReg dst, VReg src) {
  make::check_d(dst); make::check_v(src);
  emit_vpu_d(make::vpu_convert(OpType::F16, OpType::F32, true, dst.idx, src.idx), dst, src);
}
void VliwProgram::v_convert_f32_to_bf16_all(VReg dst, DReg src) {
  make::check_v(dst); make::check_d(src);
  emit_vpu_v(make::vpu_convert(OpType::F32, OpType::BF16, true, dst.idx, src.idx),
             dst, {src.lo(), src.hi()});
}
void VliwProgram::v_convert_f32_to_f16_all(VReg dst, DReg src) {
  make::check_v(dst); make::check_d(src);
  emit_vpu_v(make::vpu_convert(OpType::F32, OpType::F16, true, dst.idx, src.idx),
             dst, {src.lo(), src.hi()});
}
void VliwProgram::v_convert_f32_to_i32(VReg dst, VReg src) {
  emit_vpu_v(make::vpu_convert(OpType::F32, OpType::I32, false, dst.idx, src.idx), dst, {src});
}
void VliwProgram::v_convert_i32_to_f32(VReg dst, VReg src) {
  emit_vpu_v(make::vpu_convert(OpType::I32, OpType::F32, false, dst.idx, src.idx), dst, {src});
}
void VliwProgram::v_convert_f32_to_bf16(VReg dst, VReg src) {
  emit_vpu_v(make::vpu_convert(OpType::F32, OpType::BF16, false, dst.idx, src.idx), dst, {src});
}
void VliwProgram::v_convert_f8_to_bf16(VReg dst, VReg src) {
  emit_vpu_v(make::vpu_convert(OpType::F8_143, OpType::BF16, false, dst.idx, src.idx), dst, {src});
}
void VliwProgram::v_convert_bf16_to_f8(VReg dst, VReg src, bool clip_fp) {
  emit_vpu_v(make::vpu_convert(OpType::BF16, OpType::F8_143, false, dst.idx, src.idx,
                               clip_fp ? vpu_sw::kClipFp : vpu_sw::kNone),
             dst, {src});
}

void VliwProgram::v_pack_stride2(OpType dt, VReg dst, VReg src, uint8_t src_group,
                                 bool is_second_half) {
  emit_vpu_v(make::vpu_pack_stride2(dt, dst, src, src_group),
             dst, {src}, lat::kVpuPerm, is_second_half);
}
void VliwProgram::v_unpack_bf16_stride2(VReg dst, VReg src, uint8_t half) {
  emit_vpu_v(make::vpu_unpack_bf16_stride2(dst, src, half),
             dst, {src}, lat::kVpuPerm, half == 1u);
}
void VliwProgram::v_mov_dg_all(VReg dst, VReg src,
                               uint8_t sdg0, uint8_t sdg1, uint8_t sdg2, uint8_t sdg3,
                               uint8_t weg0, uint8_t weg1, uint8_t weg2, uint8_t weg3,
                               uint32_t lane_mask, uint16_t mode_sw, bool partial_write) {
  emit_vpu_v(make::vpu_mov_dg_all(dst, src, sdg0, sdg1, sdg2, sdg3,
                                  weg0, weg1, weg2, weg3, lane_mask, mode_sw),
             dst, {src}, lat::kVpuMovDg, partial_write);
}
void VliwProgram::v_mov_dg_single(VReg dst, VReg src, uint8_t src_dg, uint8_t dst_dg,
                                  bool wr_lg, bool wr_ug, uint32_t lane_mask,
                                  bool partial_write) {
  emit_vpu_v(make::vpu_mov_dg_single(dst, src, src_dg, dst_dg, wr_lg, wr_ug, lane_mask),
             dst, {src}, lat::kVpuMovDg, partial_write);
}
void VliwProgram::v_mov_g(VReg dst, VReg src, uint8_t g_en, uint8_t dg_en,
                          uint32_t lane_mask) {
  emit_vpu_v(make::vpu_mov_g(dst, src, g_en, dg_en, lane_mask), dst, {src}, lat::kVpuPerm);
}
void VliwProgram::v_shuffle_f32(VReg dst, VReg src, VReg idx_vec) {
  emit_vpu_v(make::vpu_shuffle_f32(dst, src, idx_vec), dst, {src, idx_vec}, lat::kVpuPerm);
}

std::vector<uint8_t> VliwProgram::finalize(bool enable_compress) {
  if (!open_loop_stack_.empty()) {
    throw std::logic_error("VliwProgram::finalize: unclosed hardware loop(s)");
  }
  const size_t n = bundles_.size();

  // Validate all jump labels and mark jump targets uncompressed (32-byte aligned).
  std::vector<uint8_t> no_comp(n, 0u);
  for (size_t i = 0; i < n; ++i) {
    if (bundles_[i].no_compress || bundles_[i].is_loop) no_comp[i] = 1u;
  }
  for (const auto& fx : jmpr_fixups_) {
    const uint32_t target = label_pos_[fx.label_id];
    if (target == kUnboundLabel) {
      throw std::logic_error("VliwProgram::finalize: unbound jump target label");
    }
    if (target < n) no_comp[target] = 1u;
    no_comp[fx.bundle_idx] = 1u;
    if (fx.bundle_idx + 1u < n) no_comp[fx.bundle_idx + 1u] = 1u;
  }

  // Pass 1: Pre-encode uncompressed bundles and pair-compress eligible adjacent bundles
  // strictly on 32-byte-aligned boundaries so every 32B packet, label, loop, jmpr, and halt
  // stays 32-byte aligned (`byte_off % 32 == 0`).
  std::vector<VliwBundle> uncomp(n);
  std::vector<std::array<uint64_t, 2>> comp16(n);
  std::vector<uint8_t> can_comp(n, 0u);
  for (size_t i = 0; i < n; ++i) {
    const auto& b = bundles_[i];
    if (b.is_loop) {
      uncomp[i] = encode_loop(b.loop);
    } else {
      uncomp[i] = encode_bundle(b.ld, b.spu, b.vpu, b.st);
      if (enable_compress && !no_comp[i]) {
        if (try_compress_bundle_128(b.ld, b.spu, b.vpu, b.st, uncomp[i], comp16[i])) {
          can_comp[i] = 1u;
        }
      }
    }
  }

  std::vector<uint8_t> is_comp(n, 0u);
  std::vector<uint32_t> byte_off(n + 1u, 0u);
  uint32_t cur_off = 0u;
  for (size_t i = 0; i < n; ) {
    if (can_comp[i] && (i + 1u < n) && can_comp[i + 1u]) {
      is_comp[i] = 1u;
      is_comp[i + 1u] = 1u;
      byte_off[i] = cur_off;
      byte_off[i + 1u] = cur_off + 16u;
      cur_off += 32u;
      i += 2u;
    } else {
      byte_off[i] = cur_off;
      cur_off += 32u;
      i += 1u;
    }
  }
  byte_off[n] = cur_off;

  // Pass 2: Patch exact byte offsets for all hardware loops and jmpr instructions.
  for (const auto& f : loop_frames_) {
    const uint32_t last_body = f.end_bundle_idx - 1u;
    const uint32_t off_bytes = byte_off[last_body] - byte_off[f.loop_bundle_idx];
    if (off_bytes > 0xffffu || (off_bytes & 0xfu) != 0u) {
      throw LoopOffsetOverflowError(
          "VliwProgram::finalize: hardware loop body exceeds 64 KiB offset limit (bytes=" +
          std::to_string(off_bytes) + ")");
    }
    bundles_[f.loop_bundle_idx].loop.end_offset_bytes = off_bytes;
    uncomp[f.loop_bundle_idx] = encode_loop(bundles_[f.loop_bundle_idx].loop);
  }
  for (const auto& fx : jmpr_fixups_) {
    const uint32_t target = label_pos_[fx.label_id];
    const int64_t diff_bytes = static_cast<int64_t>(byte_off[target]) -
                               static_cast<int64_t>(byte_off[fx.bundle_idx]);
    if (diff_bytes < std::numeric_limits<int32_t>::min() ||
        diff_bytes > std::numeric_limits<int32_t>::max()) {
      throw std::logic_error("VliwProgram::finalize: jmpr offset out of int32 range");
    }
    PendingBundle& b = bundles_[fx.bundle_idx];
    b.spu.imm = static_cast<uint32_t>(static_cast<int32_t>(diff_bytes));
    b.imm = b.spu.imm;
    uncomp[fx.bundle_idx] = encode_bundle(b.ld, b.spu, b.vpu, b.st);
  }

  // Pass 3: Emit compact 32-byte-aligned .text stream.
  std::vector<uint8_t> out;
  out.reserve(cur_off);
  for (size_t i = 0; i < n; ++i) {
    if (is_comp[i]) {
      const size_t pos = out.size();
      out.resize(pos + 16u);
      std::memcpy(out.data() + pos, comp16[i].data(), 16u);
    } else {
      uncomp[i].append_bytes(out);
    }
  }
  return out;
}

// =============================================================================
// VrfPool Implementation
// =============================================================================
VReg VrfPool::alloc_pinned() {
  for (uint8_t i = 0; i < 32u; ++i) {
    if (!used_[i]) {
      used_[i] = true;
      pinned_[i] = true;
      return VReg{i};
    }
  }
  throw std::runtime_error("VrfPool::alloc_pinned: out of 32 Gaudi2 VRFs");
}

VReg VrfPool::alloc_temp() {
  // Prefer high VRFs for single temps so low even pairs stay open for DReg pairs!
  for (int i = 31; i >= 0; --i) {
    if (!used_[static_cast<size_t>(i)]) {
      used_[static_cast<size_t>(i)] = true;
      return VReg{static_cast<uint8_t>(i)};
    }
  }
  throw std::runtime_error("VrfPool::alloc_temp: out of 32 Gaudi2 VRFs");
}

DReg VrfPool::alloc_temp_pair() {
  for (uint8_t i = 0; i < 32u; i += 2u) {
    if (!used_[i] && !used_[i + 1u]) {
      used_[i] = true;
      used_[i + 1u] = true;
      return DReg{i};
    }
  }
  throw std::runtime_error("VrfPool::alloc_temp_pair: no free even VRF pair (DReg)");
}

void VrfPool::free(VReg r) {
  if (r.idx >= 32u || !used_[r.idx] || pinned_[r.idx]) {
    throw std::logic_error("VrfPool::free: invalid or pinned VReg");
  }
  used_[r.idx] = false;
}

void VrfPool::free_pair(DReg d) {
  free(d.lo());
  free(d.hi());
}

uint32_t VrfPool::alloc_vlm_slot() {
  if (next_vlm_slot_ >= 256u) {
    throw std::runtime_error("VrfPool::alloc_vlm_slot: exceeded 64 KiB VLM spill capacity");
  }
  return (next_vlm_slot_++) * 256u;
}

uint32_t VrfPool::num_free() const {
  uint32_t n = 0;
  for (bool u : used_) {
    if (!u) ++n;
  }
  return n;
}

void VrfPool::check_no_temp_leaks() const {
  for (uint8_t i = 0; i < 32u; ++i) {
    if (used_[i] && !pinned_[i]) {
      throw std::logic_error("VrfPool: leaked temporary VReg V" + std::to_string(i));
    }
  }
}

}  // namespace g2m::ops::vliw
