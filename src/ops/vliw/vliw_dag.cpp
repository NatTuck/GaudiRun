// SPDX-License-Identifier: Apache-2.0
#include "vliw_dag.hpp"

#include <algorithm>
#include <stdexcept>

namespace g2m::ops::vliw {

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

bool imm_needs_slot(uint32_t imm, bool is_int, bool is_shift) {
  if (imm == 0u) return false;
  uint8_t code = 0;
  if (is_int && enc::try_inline_small_const(imm, is_shift, code)) {
    return false;
  }
  return true;
}

}  // namespace

VId VliwBlock::new_vid(uint32_t def_op) {
  const uint32_t id = static_cast<uint32_t>(vids_.size());
  VInfo info{};
  info.def_op = def_op;
  vids_.push_back(info);
  return VId{id};
}

uint32_t VliwBlock::add_op(DagOp op) {
  const uint32_t idx = static_cast<uint32_t>(ops_.size());
  ops_.push_back(op);
  return idx;
}

VId VliwBlock::bind_vreg(VReg phys) {
  make::check_v(phys);
  if (pinned_cache_[phys.idx].valid()) {
    return pinned_cache_[phys.idx];
  }
  const uint32_t id = static_cast<uint32_t>(vids_.size());
  VInfo info{};
  info.is_pinned = true;
  info.pinned_reg = phys;
  info.def_op = kNone;
  vids_.push_back(info);
  pinned_cache_[phys.idx] = VId{id};
  return VId{id};
}

VId VliwBlock::v_const_u32(uint32_t bits, OpType dt) {
  if (auto it = const_cse_.find(bits); it != const_cse_.end()) {
    return it->second;
  }
  VId v = v_const_fresh_u32(bits, dt);
  const_cse_.emplace(bits, v);
  return v;
}

VId VliwBlock::v_const_fresh_u32(uint32_t bits, OpType dt) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMovVI;
  op.slot = PrefSlot::Load;
  op.dst = dst;
  op.dt = dt;
  op.u32_a = bits;
  op.has_imm = (bits != 0u);
  op.imm = bits;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu);
  op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_mov_vs(SReg src, OpType dt) {
  make::check_s(src);
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMovVS;
  op.slot = PrefSlot::Load;
  op.dst = dst;
  op.s_a = src;
  op.dt = dt;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu);
  op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::ld_tnsr(uint32_t tid, IReg coord, uint8_t flags, Pred p) {
  make::check_tid(tid);
  make::check_i(coord);
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::LdTnsr;
  op.slot = PrefSlot::Load;
  op.dst = dst;
  op.u32_a = tid;
  op.i_a = coord;
  op.u8_a = flags;
  op.pred = p;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kLdTnsr);
  op.lat_alt = static_cast<uint8_t>(lat::kLdTnsr);
  add_op(op);
  return dst;
}

VId VliwBlock::ld_l_v(uint32_t vlm_byte_off) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::LdLV;
  op.slot = PrefSlot::Load;
  op.dst = dst;
  op.u32_a = vlm_byte_off;
  op.has_imm = (vlm_byte_off != 0u);
  op.imm = vlm_byte_off;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kLdVlm);
  op.lat_alt = static_cast<uint8_t>(lat::kLdVlm);
  add_op(op);
  return dst;
}

void VliwBlock::st_tnsr(uint32_t tid, IReg coord, VId src, uint16_t flags, Pred p) {
  make::check_tid(tid);
  make::check_i(coord);
  DagOp op{};
  op.kind = OpKind::StTnsr;
  op.slot = PrefSlot::Store;
  op.num_vsrcs = 1u;
  op.vsrc[0] = src;
  op.u32_a = tid;
  op.i_a = coord;
  op.u16_a = flags;
  op.pred = p;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kToStTnsr);
  op.lat_alt = static_cast<uint8_t>(lat::kToStTnsr);
  add_op(op);
}

void VliwBlock::st_l_v(uint32_t vlm_byte_off, VId src, Pred p) {
  DagOp op{};
  op.kind = OpKind::StLV;
  op.slot = PrefSlot::Store;
  op.num_vsrcs = 1u;
  op.vsrc[0] = src;
  op.u32_a = vlm_byte_off;
  op.has_imm = (vlm_byte_off != 0u);
  op.imm = vlm_byte_off;
  op.pred = p;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kStVlmToLdVlm);
  op.lat_alt = static_cast<uint8_t>(lat::kStVlmToLdVlm);
  add_op(op);
}

void VliwBlock::export_to_vreg(VReg dst_phys, VId src) {
  make::check_v(dst_phys);
  DagOp op{};
  op.kind = OpKind::ExportVReg;
  op.slot = PrefSlot::Load;
  op.num_vsrcs = 1u;
  op.vsrc[0] = src;
  op.v_phys = dst_phys;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu);
  op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
}

void VliwBlock::acc_update(VReg acc_phys, VId val, AccOp kind, Pred p) {
  make::check_v(acc_phys);
  DagOp op{};
  op.kind = OpKind::AccUpdate;
  op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u;
  op.vsrc[0] = val;
  op.v_phys = acc_phys;
  op.acc_op = kind;
  op.pred = p;
  op.lat_vpu = static_cast<uint8_t>((kind == AccOp::MacSq) ? lat::kVpuFma : lat::kVpuAlu);
  op.lat_alt = static_cast<uint8_t>(lat::kVpuMacAccFwd);
  add_op(op);
}

// --- Scalar / IRF / Predicate Setup ---
void VliwBlock::s_add_i32(SReg dst, SReg a, SReg b, Pred p) {
  DagOp op{};
  op.kind = OpKind::SAddI32; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = a; op.s_b = b; op.pred = p;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::s_add_i32_imm(SReg dst, SReg a, int32_t imm, Pred p) {
  const uint32_t u = static_cast<uint32_t>(imm);
  DagOp op{};
  op.kind = OpKind::SAddI32Imm; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = a; op.u32_a = u; op.pred = p;
  op.has_imm = imm_needs_slot(u, true, false); op.imm = u;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::s_sub_i32(SReg dst, SReg a, SReg b, Pred p) {
  DagOp op{};
  op.kind = OpKind::SSubI32; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = a; op.s_b = b; op.pred = p;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::s_min_i32_imm(SReg dst, SReg a, int32_t imm, Pred p) {
  const uint32_t u = static_cast<uint32_t>(imm);
  DagOp op{};
  op.kind = OpKind::SMinI32Imm; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = a; op.u32_a = u; op.pred = p;
  op.has_imm = imm_needs_slot(u, true, false); op.imm = u;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::s_and_i32_imm(SReg dst, SReg a, uint32_t imm, Pred p) {
  DagOp op{};
  op.kind = OpKind::SAndI32Imm; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = a; op.u32_a = imm; op.pred = p;
  op.has_imm = imm_needs_slot(imm, true, false); op.imm = imm;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::s_cmp_less_i32(SpReg dst, SReg a, SReg b, Pred p) {
  DagOp op{};
  op.kind = OpKind::SCmpLessI32; op.slot = PrefSlot::Spu;
  op.sp_dst = dst; op.s_a = a; op.s_b = b; op.pred = p;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuCmpToPred);
  op.lat_alt = static_cast<uint8_t>(lat::kSpuCmpToJmpr);
  add_op(op);
}

void VliwBlock::s_convert_bf16_to_f32(SReg dst, SReg src, Pred p) {
  DagOp op{};
  op.kind = OpKind::SConvBf16ToF32; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = src; op.pred = p;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::s_convert_f16_to_f32(SReg dst, SReg src, Pred p) {
  DagOp op{};
  op.kind = OpKind::SConvF16ToF32; op.slot = PrefSlot::Spu;
  op.s_dst = dst; op.s_a = src; op.pred = p;
  op.lat_vpu = static_cast<uint8_t>(lat::kSpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kSpuAlu);
  add_op(op);
}

void VliwBlock::set_indx(IReg dst, uint8_t mask, SReg src, Pred p) {
  DagOp op{};
  op.kind = OpKind::SetIndx; op.slot = PrefSlot::Spu;
  op.i_dst = dst; op.u8_a = mask; op.s_a = src; op.pred = p;
  op.lat_vpu = static_cast<uint8_t>(lat::kSetIndx); op.lat_alt = static_cast<uint8_t>(lat::kSetIndx);
  add_op(op);
}

void VliwBlock::set_indx_imm(IReg dst, uint8_t mask, uint32_t imm, Pred p) {
  DagOp op{};
  op.kind = OpKind::SetIndxImm; op.slot = PrefSlot::Spu;
  op.i_dst = dst; op.u8_a = mask; op.u32_a = imm; op.pred = p;
  op.has_imm = (imm != 0u); op.imm = imm;
  op.lat_vpu = static_cast<uint8_t>(lat::kSetIndx); op.lat_alt = static_cast<uint8_t>(lat::kSetIndx);
  add_op(op);
}

void VliwBlock::gen_addr(AdReg dst, uint32_t tid, IReg coord, Pred p) {
  DagOp op{};
  op.kind = OpKind::GenAddr; op.slot = PrefSlot::Store;
  op.ad_dst = dst; op.u32_a = tid; op.i_a = coord; op.pred = p;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kGenAddr); op.lat_alt = static_cast<uint8_t>(lat::kGenAddr);
  add_op(op);
}

void VliwBlock::ld_g(SReg dst, AdReg ad, Pred p) {
  DagOp op{};
  op.kind = OpKind::LdG; op.slot = PrefSlot::Load;
  op.s_dst = dst; op.ad_a = ad; op.pred = p;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kLdScalar); op.lat_alt = static_cast<uint8_t>(lat::kLdScalar);
  add_op(op);
}

void VliwBlock::mov_st_partial_reg(SReg src, Pred p) {
  DagOp op{};
  op.kind = OpKind::MovStPartialReg; op.slot = PrefSlot::Load;
  op.s_a = src; op.pred = p;
  op.has_ls_pred = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kStPartial); op.lat_alt = static_cast<uint8_t>(lat::kStPartial);
  add_op(op);
}

// --- Pure SSA VPU Operations ---
#define DEFINE_VPU_BIN(FN, KIND, LAT)                           \
  VId VliwBlock::FN(VId a, VId b) {                             \
    const uint32_t op_idx = static_cast<uint32_t>(ops_.size()); \
    VId dst = new_vid(op_idx);                                  \
    DagOp op{};                                                 \
    op.kind = OpKind::KIND;                                     \
    op.slot = PrefSlot::Vpu;                                    \
    op.num_vsrcs = 2u;                                          \
    op.vsrc[0] = a;                                             \
    op.vsrc[1] = b;                                             \
    op.dst = dst;                                               \
    op.lat_vpu = static_cast<uint8_t>(LAT);                     \
    op.lat_alt = static_cast<uint8_t>(LAT);                     \
    add_op(op);                                                 \
    return dst;                                                 \
  }

DEFINE_VPU_BIN(v_add_f32, VAddF32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_sub_f32, VSubF32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_mul_f32, VMulF32, lat::kVpuFma)
DEFINE_VPU_BIN(v_min_f32, VMinF32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_max_f32, VMaxF32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_add_i32, VAddI32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_sub_i32, VSubI32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_and_u32, VAndU32, lat::kVpuAlu)
DEFINE_VPU_BIN(v_or_u32,  VOrU32,  lat::kVpuAlu)
DEFINE_VPU_BIN(v_xor_u32, VXorU32, lat::kVpuAlu)
#undef DEFINE_VPU_BIN

#define DEFINE_VPU_FIMM(FN, KIND, LAT)                          \
  VId VliwBlock::FN(VId a, float imm) {                         \
    const uint32_t u = float_to_u32(imm);                       \
    const uint32_t op_idx = static_cast<uint32_t>(ops_.size()); \
    VId dst = new_vid(op_idx);                                  \
    DagOp op{};                                                 \
    op.kind = OpKind::KIND;                                     \
    op.slot = PrefSlot::Vpu;                                    \
    op.num_vsrcs = 1u;                                          \
    op.vsrc[0] = a;                                             \
    op.dst = dst;                                               \
    op.u32_a = u;                                               \
    op.has_imm = (u != 0u);                                     \
    op.imm = u;                                                 \
    op.lat_vpu = static_cast<uint8_t>(LAT);                     \
    op.lat_alt = static_cast<uint8_t>(LAT);                     \
    add_op(op);                                                 \
    return dst;                                                 \
  }

DEFINE_VPU_FIMM(v_add_f32_imm, VAddF32Imm, lat::kVpuAlu)
DEFINE_VPU_FIMM(v_sub_f32_imm, VSubF32Imm, lat::kVpuAlu)
DEFINE_VPU_FIMM(v_mul_f32_imm, VMulF32Imm, lat::kVpuFma)
DEFINE_VPU_FIMM(v_min_f32_imm, VMinF32Imm, lat::kVpuAlu)
DEFINE_VPU_FIMM(v_max_f32_imm, VMaxF32Imm, lat::kVpuAlu)
#undef DEFINE_VPU_FIMM

VId VliwBlock::v_mac_f32(VId acc, VId a, VId b, bool neg) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMacF32;
  op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 3u;
  op.vsrc[0] = acc;
  op.vsrc[1] = a;
  op.vsrc[2] = b;
  op.dst = dst;
  op.in_place_src = 0;
  op.flag_bool = neg;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuFma);
  op.lat_alt = static_cast<uint8_t>(lat::kVpuMacAccFwd);
  add_op(op);
  return dst;
}

VId VliwBlock::v_mac_f32_imm(VId acc, VId a, float b_imm, bool neg) {
  const uint32_t u = float_to_u32(b_imm);
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMacF32Imm;
  op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 2u;
  op.vsrc[0] = acc;
  op.vsrc[1] = a;
  op.dst = dst;
  op.in_place_src = 0;
  op.flag_bool = neg;
  op.u32_a = u;
  op.has_imm = (u != 0u);
  op.imm = u;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuFma);
  op.lat_alt = static_cast<uint8_t>(lat::kVpuMacAccFwd);
  add_op(op);
  return dst;
}

VId VliwBlock::v_abs_f32(VId a) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VAbsF32; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = a; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_add_i32_imm(VId a, int32_t imm) {
  const uint32_t u = static_cast<uint32_t>(imm);
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VAddI32Imm; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = a; op.dst = dst;
  op.u32_a = u; op.has_imm = imm_needs_slot(u, true, false); op.imm = u;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_add_i32_s(VId a, SReg b) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VAddI32S; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = a; op.s_b = b; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_sub_i32_imm(VId a, int32_t imm) {
  const uint32_t u = static_cast<uint32_t>(imm);
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VSubI32Imm; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = a; op.dst = dst;
  op.u32_a = u; op.has_imm = imm_needs_slot(u, true, false); op.imm = u;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

#define DEFINE_VPU_UIMM(FN, KIND, IS_SHIFT)                     \
  VId VliwBlock::FN(VId a, uint32_t imm) {                      \
    const uint32_t op_idx = static_cast<uint32_t>(ops_.size()); \
    VId dst = new_vid(op_idx);                                  \
    DagOp op{};                                                 \
    op.kind = OpKind::KIND;                                     \
    op.slot = PrefSlot::Vpu;                                    \
    op.num_vsrcs = 1u;                                          \
    op.vsrc[0] = a;                                             \
    op.dst = dst;                                               \
    op.u32_a = imm;                                             \
    op.has_imm = imm_needs_slot(imm, true, (IS_SHIFT));         \
    op.imm = imm;                                               \
    op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu);            \
    op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);            \
    add_op(op);                                                 \
    return dst;                                                 \
  }

DEFINE_VPU_UIMM(v_and_u32_imm, VAndU32Imm, false)
DEFINE_VPU_UIMM(v_or_u32_imm,  VOrU32Imm,  false)
DEFINE_VPU_UIMM(v_xor_u32_imm, VXorU32Imm, false)
DEFINE_VPU_UIMM(v_shl_i32_imm, VShlI32Imm, true)
DEFINE_VPU_UIMM(v_shr_i32_imm, VShrI32Imm, true)
DEFINE_VPU_UIMM(v_shr_u32_imm, VShrU32Imm, true)
#undef DEFINE_VPU_UIMM

VId VliwBlock::v_sel(VpuOp sel_op, OpType dt, VId a, VId b, VId c_true, VId d_false) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VSel; op.slot = PrefSlot::Vpu;
  op.vpu_op = sel_op; op.dt = dt;
  op.num_vsrcs = 4u; op.vsrc = {a, b, c_true, d_false}; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_sel_s(VpuOp sel_op, OpType dt, VId a, SReg b, VId c_true, VId d_false) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VSelS; op.slot = PrefSlot::Vpu;
  op.vpu_op = sel_op; op.dt = dt;
  op.num_vsrcs = 3u; op.vsrc[0] = a; op.vsrc[1] = c_true; op.vsrc[2] = d_false;
  op.s_b = b; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_sel_bi(VpuOp sel_op, OpType dt, VId a, uint32_t b_imm, VId c_true, VId d_false) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VSelBI; op.slot = PrefSlot::Vpu;
  op.vpu_op = sel_op; op.dt = dt;
  op.num_vsrcs = 3u; op.vsrc[0] = a; op.vsrc[1] = c_true; op.vsrc[2] = d_false;
  op.u32_a = b_imm; op.has_imm = (b_imm != 0u); op.imm = b_imm; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_sel_di(VpuOp sel_op, OpType dt, VId a, VId b, VId c_true, uint32_t d_imm) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VSelDI; op.slot = PrefSlot::Vpu;
  op.vpu_op = sel_op; op.dt = dt;
  op.num_vsrcs = 3u; op.vsrc[0] = a; op.vsrc[1] = b; op.vsrc[2] = c_true;
  op.u32_a = d_imm; op.has_imm = (d_imm != 0u); op.imm = d_imm; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VPair VliwBlock::v_convert_bf16_to_f32_all(VId src) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId lo = new_vid(op_idx);
  VId hi = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VConvBf16ToF32All; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = src;
  op.dst = lo; op.dst2 = hi; op.defines_pair = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return VPair{lo, hi};
}

VPair VliwBlock::v_convert_f16_to_f32_all(VId src) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId lo = new_vid(op_idx);
  VId hi = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VConvF16ToF32All; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = src;
  op.dst = lo; op.dst2 = hi; op.defines_pair = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return VPair{lo, hi};
}

VId VliwBlock::v_convert_f32_to_bf16_all(VId lo, VId hi) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  if (lo.id != hi.id && !vids_[lo.id].is_pinned && !vids_[hi.id].is_pinned) {
    vids_[lo.id].pair_partner = hi.id;
    vids_[lo.id].pair_is_lo = true;
    vids_[hi.id].pair_partner = lo.id;
    vids_[hi.id].pair_is_lo = false;
  }
  DagOp op{};
  op.kind = OpKind::VConvF32ToBf16All; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 2u; op.vsrc[0] = lo; op.vsrc[1] = hi;
  op.dst = dst; op.consumes_pair_01 = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_convert_f32_to_f16_all(VId lo, VId hi) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  if (lo.id != hi.id && !vids_[lo.id].is_pinned && !vids_[hi.id].is_pinned) {
    vids_[lo.id].pair_partner = hi.id;
    vids_[lo.id].pair_is_lo = true;
    vids_[hi.id].pair_partner = lo.id;
    vids_[hi.id].pair_is_lo = false;
  }
  DagOp op{};
  op.kind = OpKind::VConvF32ToF16All; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 2u; op.vsrc[0] = lo; op.vsrc[1] = hi;
  op.dst = dst; op.consumes_pair_01 = true;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

#define DEFINE_VPU_UNARY(FN, KIND, LAT)                         \
  VId VliwBlock::FN(VId src) {                                  \
    const uint32_t op_idx = static_cast<uint32_t>(ops_.size()); \
    VId dst = new_vid(op_idx);                                  \
    DagOp op{};                                                 \
    op.kind = OpKind::KIND;                                     \
    op.slot = PrefSlot::Vpu;                                    \
    op.num_vsrcs = 1u;                                          \
    op.vsrc[0] = src;                                           \
    op.dst = dst;                                               \
    op.lat_vpu = static_cast<uint8_t>(LAT);                     \
    op.lat_alt = static_cast<uint8_t>(LAT);                     \
    add_op(op);                                                 \
    return dst;                                                 \
  }

DEFINE_VPU_UNARY(v_convert_f32_to_i32,  VConvF32ToI32,  lat::kVpuAlu)
DEFINE_VPU_UNARY(v_convert_i32_to_f32,  VConvI32ToF32,  lat::kVpuAlu)
DEFINE_VPU_UNARY(v_convert_f32_to_bf16, VConvF32ToBf16, lat::kVpuAlu)
DEFINE_VPU_UNARY(v_convert_f8_to_bf16,  VConvF8ToBf16,  lat::kVpuAlu)
#undef DEFINE_VPU_UNARY

VId VliwBlock::v_convert_bf16_to_f8(VId src, bool clip_fp) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VConvBf16ToF8; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = src; op.dst = dst; op.flag_bool = clip_fp;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuAlu); op.lat_alt = static_cast<uint8_t>(lat::kVpuAlu);
  add_op(op);
  return dst;
}

VId VliwBlock::v_pack_stride2(OpType dt, VId src, uint8_t src_group, VId prev) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VPackStride2; op.slot = PrefSlot::Vpu;
  op.dt = dt; op.u8_a = src_group; op.dst = dst;
  if (prev.valid()) {
    op.num_vsrcs = 2u; op.vsrc[0] = prev; op.vsrc[1] = src;
    op.in_place_src = 0; op.partial_write = true;
  } else {
    op.num_vsrcs = 1u; op.vsrc[0] = src;
  }
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuPerm); op.lat_alt = static_cast<uint8_t>(lat::kVpuPerm);
  add_op(op);
  return dst;
}

VId VliwBlock::v_unpack_bf16_stride2(VId src, uint8_t half, VId prev) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VUnpackBf16Stride2; op.slot = PrefSlot::Vpu;
  op.u8_a = half; op.dst = dst;
  if (prev.valid()) {
    op.num_vsrcs = 2u; op.vsrc[0] = prev; op.vsrc[1] = src;
    op.in_place_src = 0; op.partial_write = true;
  } else {
    op.num_vsrcs = 1u; op.vsrc[0] = src;
  }
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuPerm); op.lat_alt = static_cast<uint8_t>(lat::kVpuPerm);
  add_op(op);
  return dst;
}

VId VliwBlock::v_mov_dg_all(VId src,
                            uint8_t sdg0, uint8_t sdg1, uint8_t sdg2, uint8_t sdg3,
                            uint8_t weg0, uint8_t weg1, uint8_t weg2, uint8_t weg3,
                            uint32_t lane_mask, uint16_t mode_sw, VId prev) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMovDgAll; op.slot = PrefSlot::Vpu;
  op.dst = dst;
  op.u8_a = sdg0; op.u8_b = sdg1; op.u8_c = sdg2; op.u8_d = sdg3;
  op.u8_e = weg0; op.u8_f = weg1; op.u8_g = weg2; op.u8_h = weg3;
  op.u32_a = lane_mask; op.u16_a = mode_sw;
  op.has_imm = true; op.imm = lane_mask;
  if (prev.valid()) {
    op.num_vsrcs = 2u; op.vsrc[0] = prev; op.vsrc[1] = src;
    op.in_place_src = 0; op.partial_write = true;
  } else {
    op.num_vsrcs = 1u; op.vsrc[0] = src;
  }
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuMovDg); op.lat_alt = static_cast<uint8_t>(lat::kVpuMovDg);
  add_op(op);
  return dst;
}

VId VliwBlock::v_mov_dg_single(VId src, uint8_t src_dg, uint8_t dst_dg,
                               bool wr_lg, bool wr_ug, uint32_t lane_mask, VId prev) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMovDgSingle; op.slot = PrefSlot::Vpu;
  op.dst = dst;
  op.u8_a = src_dg; op.u8_b = dst_dg;
  op.flag_bool = wr_lg; op.flag_bool2 = wr_ug;
  op.u32_a = lane_mask; op.has_imm = true; op.imm = lane_mask;
  if (prev.valid()) {
    op.num_vsrcs = 2u; op.vsrc[0] = prev; op.vsrc[1] = src;
    op.in_place_src = 0; op.partial_write = true;
  } else {
    op.num_vsrcs = 1u; op.vsrc[0] = src;
  }
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuMovDg); op.lat_alt = static_cast<uint8_t>(lat::kVpuMovDg);
  add_op(op);
  return dst;
}

VId VliwBlock::v_mov_g(VId src, uint8_t g_en, uint8_t dg_en, uint32_t lane_mask) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VMovG; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 1u; op.vsrc[0] = src; op.dst = dst;
  op.u8_a = g_en; op.u8_b = dg_en;
  op.u32_a = lane_mask; op.has_imm = true; op.imm = lane_mask;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuPerm); op.lat_alt = static_cast<uint8_t>(lat::kVpuPerm);
  add_op(op);
  return dst;
}

VId VliwBlock::v_shuffle_f32(VId src, VId idx_vec) {
  const uint32_t op_idx = static_cast<uint32_t>(ops_.size());
  VId dst = new_vid(op_idx);
  DagOp op{};
  op.kind = OpKind::VShuffleF32; op.slot = PrefSlot::Vpu;
  op.num_vsrcs = 2u; op.vsrc[0] = src; op.vsrc[1] = idx_vec; op.dst = dst;
  op.lat_vpu = static_cast<uint8_t>(lat::kVpuPerm); op.lat_alt = static_cast<uint8_t>(lat::kVpuPerm);
  add_op(op);
  return dst;
}

// =============================================================================
// DAG Construction + Pressure-Aware Critical-Path List Scheduler +
// Linear-Scan VRF Allocator (with Belady-MIN VLM Spill & Pair Coalescing)
// =============================================================================
void VliwBlock::emit_to(VliwProgram& prog, VrfPool& pool) {
  const uint32_t n_ops = static_cast<uint32_t>(ops_.size());
  const uint32_t n_vids = static_cast<uint32_t>(vids_.size());
  if (n_ops == 0u) return;

  // ---------------------------------------------------------------------------
  // 1. Dead-code elimination (backward from side-effecting ops)
  // ---------------------------------------------------------------------------
  std::vector<uint8_t> live(n_ops, 0u);
  auto is_root = [&](const DagOp& op) -> bool {
    switch (op.kind) {
      case OpKind::StTnsr:
      case OpKind::StLV:
      case OpKind::ExportVReg:
      case OpKind::AccUpdate:
      case OpKind::SAddI32:
      case OpKind::SAddI32Imm:
      case OpKind::SSubI32:
      case OpKind::SMinI32Imm:
      case OpKind::SAndI32Imm:
      case OpKind::SCmpLessI32:
      case OpKind::SConvBf16ToF32:
      case OpKind::SConvF16ToF32:
      case OpKind::SetIndx:
      case OpKind::SetIndxImm:
      case OpKind::GenAddr:
      case OpKind::LdG:
      case OpKind::MovStPartialReg:
        return true;
      default:
        return false;
    }
  };
  for (uint32_t i = n_ops; i > 0u; --i) {
    const uint32_t u = i - 1u;
    if (is_root(ops_[u])) live[u] = 1u;
    if (!live[u]) continue;
    for (uint8_t k = 0; k < ops_[u].num_vsrcs; ++k) {
      const VId s = ops_[u].vsrc[k];
      if (s.valid() && !vids_[s.id].is_pinned && vids_[s.id].def_op != kNone) {
        live[vids_[s.id].def_op] = 1u;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Build exact RAW/WAR/WAW dependency DAG across virtual & physical regs
  // ---------------------------------------------------------------------------
  struct Edge {
    uint32_t to = 0;
    uint8_t lat = 1;
  };
  std::vector<std::vector<Edge>> succ(n_ops);
  std::vector<uint32_t> pred_cnt(n_ops, 0u);
  auto add_edge = [&](uint32_t u, uint32_t v, uint8_t edge_lat) {
    if (u == kNone || u == v || !live[u] || !live[v]) return;
    // Deduplicate parallel edges u -> v keeping max latency.
    for (auto& e : succ[u]) {
      if (e.to == v) {
        e.lat = std::max(e.lat, edge_lat);
        return;
      }
    }
    succ[u].push_back(Edge{v, edge_lat});
    ++pred_cnt[v];
  };

  struct PhysTrack {
    uint32_t writer = kNone;
    uint8_t write_lat = 1;
    std::vector<uint32_t> readers;
  };
  std::array<PhysTrack, 36> s_trk{};
  std::array<PhysTrack, 32> i_trk{};
  std::array<PhysTrack, 8> ad_trk{};
  std::array<PhysTrack, 16> sp_trk{};
  std::array<PhysTrack, 32> vphys_trk{};
  std::array<PhysTrack, 256> vlm_trk{};
  PhysTrack st_part_trk{};
  std::array<uint32_t, 16> last_tid_st{};
  last_tid_st.fill(kNone);
  std::array<std::vector<uint32_t>, 32> coord_lds{};
  uint32_t last_tnsr_st = kNone;

  auto p_read = [&](PhysTrack& t, uint32_t u, uint8_t override_lat = 0u) {
    if (t.writer != kNone) {
      add_edge(t.writer, u, override_lat ? override_lat : t.write_lat);
    }
    t.readers.push_back(u);
  };
  auto p_write = [&](PhysTrack& t, uint32_t u, uint8_t write_lat) {
    if (t.writer != kNone) add_edge(t.writer, u, 1u);
    for (uint32_t r : t.readers) add_edge(r, u, 1u);
    t.writer = u;
    t.write_lat = write_lat;
    t.readers.clear();
  };

  std::vector<uint32_t> init_rem_uses(n_vids, 0u);

  for (uint32_t u = 0; u < n_ops; ++u) {
    if (!live[u]) continue;
    const DagOp& op = ops_[u];

    // Virtual VRF RAW edges + pinned VReg read tracking
    for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
      const VId s = op.vsrc[k];
      ++init_rem_uses[s.id];
      const VInfo& vi = vids_[s.id];
      if (vi.is_pinned) {
        p_read(vphys_trk[vi.pinned_reg.idx], u);
      } else if (vi.def_op != kNone) {
        const DagOp& def = ops_[vi.def_op];
        uint8_t edge_lat = def.lat_vpu;
        if (op.kind == OpKind::StTnsr) {
          edge_lat = static_cast<uint8_t>(lat::kToStTnsr);
        } else if (op.kind == OpKind::StLV) {
          edge_lat = static_cast<uint8_t>(
              (def.kind == OpKind::LdLV) ? lat::kToStTnsr : lat::vpu_to_st_vlm(def.lat_vpu));
        } else if (op.partial_write && static_cast<int8_t>(k) == op.in_place_src) {
          edge_lat = 1u;
        } else if ((op.kind == OpKind::VMacF32 || op.kind == OpKind::VMacF32Imm) && k == 0u) {
          edge_lat = def.lat_alt;
        }
        add_edge(vi.def_op, u, edge_lat);
      }
    }

    // Predicate read
    if (!op.pred.is_always() && !op.pred.is_vector()) {
      p_read(sp_trk[op.pred.id], u, static_cast<uint8_t>(lat::kSpuCmpToPred));
    }

    // Per-op physical S/I/AD/SP/V_phys/memory dependencies
    switch (op.kind) {
      case OpKind::VMovVS:
        p_read(s_trk[op.s_a.idx], u);
        break;
      case OpKind::LdTnsr:
        p_read(i_trk[op.i_a.idx], u);
        if (last_tid_st[op.u32_a] != kNone) add_edge(last_tid_st[op.u32_a], u, 1u);
        coord_lds[op.i_a.idx].push_back(u);
        break;
      case OpKind::StTnsr:
        p_read(i_trk[op.i_a.idx], u);
        if ((op.u16_a & st_sw::kPartial) != 0u) {
          p_read(st_part_trk, u, static_cast<uint8_t>(lat::kStPartial));
        }
        for (uint32_t ld : coord_lds[op.i_a.idx]) add_edge(ld, u, 0u);
        if (last_tnsr_st != kNone) add_edge(last_tnsr_st, u, 1u);
        last_tid_st[op.u32_a] = u;
        last_tnsr_st = u;
        break;
      case OpKind::LdLV:
        p_read(vlm_trk[op.u32_a >> 8u], u, static_cast<uint8_t>(lat::kStVlmToLdVlm));
        break;
      case OpKind::StLV:
        p_write(vlm_trk[op.u32_a >> 8u], u, static_cast<uint8_t>(lat::kStVlmToLdVlm));
        break;
      case OpKind::ExportVReg:
        p_write(vphys_trk[op.v_phys.idx], u, static_cast<uint8_t>(lat::kVpuAlu));
        break;
      case OpKind::AccUpdate: {
        // Reads & writes acc_phys in-place; mac-acc forwarding applies when unconditional.
        const uint8_t acc_lat = (op.acc_op == AccOp::MacSq && op.pred.is_always())
                                    ? static_cast<uint8_t>(lat::kVpuMacAccFwd)
                                    : 0u;
        p_read(vphys_trk[op.v_phys.idx], u, acc_lat);
        p_write(vphys_trk[op.v_phys.idx], u,
                static_cast<uint8_t>((op.acc_op == AccOp::MacSq) ? lat::kVpuFma : lat::kVpuAlu));
        break;
      }
      case OpKind::SAddI32:
      case OpKind::SSubI32:
        p_read(s_trk[op.s_a.idx], u);
        p_read(s_trk[op.s_b.idx], u);
        p_write(s_trk[op.s_dst.idx], u, static_cast<uint8_t>(lat::kSpuAlu));
        break;
      case OpKind::SAddI32Imm:
      case OpKind::SMinI32Imm:
      case OpKind::SAndI32Imm:
      case OpKind::SConvBf16ToF32:
      case OpKind::SConvF16ToF32:
        p_read(s_trk[op.s_a.idx], u);
        p_write(s_trk[op.s_dst.idx], u, static_cast<uint8_t>(lat::kSpuAlu));
        break;
      case OpKind::SCmpLessI32:
        p_read(s_trk[op.s_a.idx], u);
        p_read(s_trk[op.s_b.idx], u);
        p_write(sp_trk[op.sp_dst.idx], u, static_cast<uint8_t>(lat::kSpuCmpToPred));
        break;
      case OpKind::SetIndx:
        p_read(s_trk[op.s_a.idx], u);
        p_write(i_trk[op.i_dst.idx], u, static_cast<uint8_t>(lat::kSetIndx));
        break;
      case OpKind::SetIndxImm:
        p_write(i_trk[op.i_dst.idx], u, static_cast<uint8_t>(lat::kSetIndx));
        break;
      case OpKind::GenAddr:
        p_read(i_trk[op.i_a.idx], u);
        p_write(ad_trk[op.ad_dst.idx], u, static_cast<uint8_t>(lat::kGenAddr));
        break;
      case OpKind::LdG:
        p_read(ad_trk[op.ad_a.idx], u, static_cast<uint8_t>(lat::kGenAddr));
        p_write(s_trk[op.s_dst.idx], u, static_cast<uint8_t>(lat::kLdScalar));
        break;
      case OpKind::MovStPartialReg:
        p_read(s_trk[op.s_a.idx], u);
        p_write(st_part_trk, u, static_cast<uint8_t>(lat::kStPartial));
        break;
      case OpKind::VAddI32S:
      case OpKind::VSelS:
        p_read(s_trk[op.s_b.idx], u);
        break;
      default:
        break;
    }
  }

  // ---------------------------------------------------------------------------
  // 3. Bottom-up critical-path heights
  // ---------------------------------------------------------------------------
  std::vector<uint32_t> height(n_ops, 0u);
  for (uint32_t i = n_ops; i > 0u; --i) {
    const uint32_t u = i - 1u;
    if (!live[u]) continue;
    uint32_t h = ops_[u].lat_vpu;
    for (const auto& e : succ[u]) {
      h = std::max(h, static_cast<uint32_t>(e.lat) + height[e.to]);
    }
    height[u] = h;
  }

  // ---------------------------------------------------------------------------
  // 4. Pressure-Aware Critical-Path 4-Slot List Scheduler
  // ---------------------------------------------------------------------------
  const uint32_t avail_vrfs = pool.num_free();
  const int32_t soft_limit = static_cast<int32_t>(
      (avail_vrfs > 4u) ? (avail_vrfs - 4u) : avail_vrfs);

  std::vector<uint32_t> rem_preds = pred_cnt;
  std::vector<uint32_t> earliest(n_ops, 0u);
  std::vector<uint32_t> sched_rem = init_rem_uses;
  std::vector<uint32_t> ready;
  ready.reserve(n_ops);
  uint32_t total_live_ops = 0u;
  for (uint32_t u = 0; u < n_ops; ++u) {
    if (!live[u]) continue;
    ++total_live_ops;
    if (rem_preds[u] == 0u) ready.push_back(u);
  }

  auto op_delta_live = [&](uint32_t u) -> int32_t {
    const DagOp& op = ops_[u];
    int32_t defs = 0;
    if (op.dst.valid() && !vids_[op.dst.id].is_pinned && init_rem_uses[op.dst.id] > 0u) ++defs;
    if (op.dst2.valid() && !vids_[op.dst2.id].is_pinned && init_rem_uses[op.dst2.id] > 0u) ++defs;
    int32_t kills = 0;
    for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
      const VId s = op.vsrc[k];
      if (!s.valid() || vids_[s.id].is_pinned) continue;
      // Count distinct occurrences of s in op.vsrc
      bool seen = false;
      for (uint8_t j = 0; j < k; ++j) {
        if (op.vsrc[j].id == s.id) { seen = true; break; }
      }
      if (seen) continue;
      uint32_t occ = 0u;
      for (uint8_t j = k; j < op.num_vsrcs; ++j) {
        if (op.vsrc[j].id == s.id) ++occ;
      }
      if (sched_rem[s.id] == occ) ++kills;
    }
    return defs - kills;
  };

  std::vector<uint32_t> sched_order;
  sched_order.reserve(total_live_ops);
  int32_t cur_live_vids = 0;
  uint32_t cur_c = 0u;

  while (sched_order.size() < total_live_ops) {
    // Check if any ready op is eligible at cur_c; if not, jump cur_c forward.
    uint32_t min_ready_c = kNone;
    for (uint32_t u : ready) {
      min_ready_c = std::min(min_ready_c, earliest[u]);
    }
    if (min_ready_c == kNone) {
      throw std::logic_error("VliwBlock::emit_to: cycle detected in basic-block DAG");
    }
    if (min_ready_c > cur_c) cur_c = min_ready_c;

    // Issue up to 4 independent ops in cycle cur_c (VPU, LOAD, STORE, SPU) obeying
    // shared IMM32 and shared LOAD/STORE predicate constraints.
    std::array<bool, 4> slot_used{false, false, false, false};
    bool cyc_has_imm = false;
    uint32_t cyc_imm = 0u;
    bool cyc_has_ls_pred = false;
    Pred cyc_ls_pred = Pred::always();

    while (true) {
      int best_ri = -1;
      int32_t best_dl = 0;
      uint32_t best_h = 0u;
      uint32_t best_u = kNone;

      const bool high_pressure = (cur_live_vids >= soft_limit);

      for (size_t ri = 0; ri < ready.size(); ++ri) {
        const uint32_t u = ready[ri];
        if (earliest[u] > cur_c) continue;
        const DagOp& op = ops_[u];
        const uint8_t sl = static_cast<uint8_t>(op.slot);
        if (slot_used[sl]) continue;
        if (op.has_imm && cyc_has_imm && cyc_imm != op.imm) continue;
        if (op.has_ls_pred && cyc_has_ls_pred && !(cyc_ls_pred == op.pred)) continue;

        // Just-in-time constant materialization: defer `VMovVI` (0-input const) until
        // at least one consumer has all its other operands scheduled, so constants never
        // occupy live VRFs dozens of cycles before use and cause spurious VLM spills!
        if (op.kind == OpKind::VMovVI && !succ[u].empty()) {
          bool consumer_nearly_ready = false;
          for (const auto& e : succ[u]) {
            if (rem_preds[e.to] <= 1u) {
              consumer_nearly_ready = true;
              break;
            }
          }
          if (!consumer_nearly_ready) continue;
        }

        const int32_t dl = op_delta_live(u);
        const uint32_t h = height[u];

        bool better = false;
        if (best_ri < 0) {
          better = true;
        } else if (high_pressure) {
          // Under VRF pressure, strictly prefer ops that reduce/maintain live VRFs!
          const int b_bucket = (best_dl < 0) ? 0 : (best_dl == 0 ? 1 : 2);
          const int c_bucket = (dl < 0) ? 0 : (dl == 0 ? 1 : 2);
          if (c_bucket != b_bucket) {
            better = (c_bucket < b_bucket);
          } else if (dl != best_dl) {
            better = (dl < best_dl);
          } else if (h != best_h) {
            better = (h > best_h);
          } else {
            better = (u < best_u);
          }
        } else {
          // Normal ILP mode: highest critical-path height first, then free dead regs early.
          if (h != best_h) {
            better = (h > best_h);
          } else if (dl != best_dl) {
            better = (dl < best_dl);
          } else {
            better = (u < best_u);
          }
        }
        if (better) {
          best_ri = static_cast<int>(ri);
          best_dl = dl;
          best_h = h;
          best_u = u;
        }
      }

      if (best_ri < 0) {
        // Fallback: if nothing could issue in this cycle at all (e.g., an op consuming
        // two constants simultaneously), unblock one deferred VMovVI with highest height.
        if (!slot_used[0] && !slot_used[1] && !slot_used[2] && !slot_used[3]) {
          bool any_non_const_waiting = false;
          for (uint32_t u : ready) {
            if (ops_[u].kind != OpKind::VMovVI) {
              any_non_const_waiting = true;
              break;
            }
          }
          if (!any_non_const_waiting) {
            for (size_t ri = 0; ri < ready.size(); ++ri) {
              const uint32_t u = ready[ri];
              if (earliest[u] > cur_c) continue;
              if (best_ri < 0 || height[u] > best_h) {
                best_ri = static_cast<int>(ri);
                best_h = height[u];
                best_dl = op_delta_live(u);
                best_u = u;
              }
            }
          }
        }
        if (best_ri < 0) break;
      }

      const uint32_t u = ready[static_cast<size_t>(best_ri)];
      ready.erase(ready.begin() + best_ri);
      const DagOp& op = ops_[u];

      slot_used[static_cast<uint8_t>(op.slot)] = true;
      if (op.has_imm) {
        cyc_has_imm = true;
        cyc_imm = op.imm;
      }
      if (op.has_ls_pred) {
        cyc_has_ls_pred = true;
        cyc_ls_pred = op.pred;
      }

      cur_live_vids += best_dl;
      for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
        if (op.vsrc[k].valid()) --sched_rem[op.vsrc[k].id];
      }

      sched_order.push_back(u);

      for (const auto& e : succ[u]) {
        earliest[e.to] = std::max(earliest[e.to], cur_c + static_cast<uint32_t>(e.lat));
        if (--rem_preds[e.to] == 0u) {
          ready.push_back(e.to);
        }
      }
    }

    ++cur_c;
  }

  // ---------------------------------------------------------------------------
  // 5. Linear-Scan Physical VRF Allocator + Belady-MIN VLM Spill + Emit
  // ---------------------------------------------------------------------------
  // Precompute sorted use positions in `sched_order` for Belady-MIN spill selection.
  std::vector<std::vector<uint32_t>> use_pos(n_vids);
  for (uint32_t pos = 0; pos < sched_order.size(); ++pos) {
    const DagOp& op = ops_[sched_order[pos]];
    for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
      if (op.vsrc[k].valid()) {
        auto& up = use_pos[op.vsrc[k].id];
        if (up.empty() || up.back() != pos) up.push_back(pos);
      }
    }
  }
  std::vector<uint32_t> use_cursor(n_vids, 0u);
  auto next_use_after = [&](uint32_t vid, uint32_t cur_pos) -> uint32_t {
    const auto& up = use_pos[vid];
    uint32_t& cur = use_cursor[vid];
    while (cur < up.size() && up[cur] <= cur_pos) ++cur;
    return (cur < up.size()) ? up[cur] : kNone;
  };

  enum class VLoc : uint8_t { None, Vrf, Vlm };
  std::vector<VLoc> vloc(n_vids, VLoc::None);
  std::vector<VReg> vphys(n_vids, VReg{0});
  std::vector<uint32_t> vvlm(n_vids, 0u);
  std::vector<uint8_t> has_vlm(n_vids, 0u);
  std::vector<uint32_t> rem_uses = init_rem_uses;
  std::array<uint32_t, 32> phys_owner{};
  phys_owner.fill(kNone);

  // Initialize pinned external VIds.
  for (uint32_t id = 0; id < n_vids; ++id) {
    if (vids_[id].is_pinned) {
      vloc[id] = VLoc::Vrf;
      vphys[id] = vids_[id].pinned_reg;
    }
  }

  const uint32_t entry_free_vrfs = pool.num_free();
  std::array<bool, 32> local_used{};
  for (uint8_t r = 0; r < 32u; ++r) {
    local_used[r] = pool.is_used(VReg{r});
  }

  auto free_phys = [&](VReg r) {
    if (phys_owner[r.idx] != kNone) {
      phys_owner[r.idx] = kNone;
    }
    local_used[r.idx] = false;
  };

  auto spill_vrf = [&](uint8_t r) {
    const uint32_t victim = phys_owner[r];
    if (victim == kNone) {
      throw std::logic_error("VliwBlock: attempted to spill unowned physical VRF");
    }
    if (!has_vlm[victim]) {
      vvlm[victim] = pool.alloc_vlm_slot();
      has_vlm[victim] = 1u;
    }
    prog.st_l_v(vvlm[victim], VReg{r});
    vloc[victim] = VLoc::Vlm;
    phys_owner[r] = kNone;
    local_used[r] = false;
  };

  auto pick_spill_victim = [&](uint32_t cur_pos, uint32_t prot_mask) -> int {
    int best_r = -1;
    uint32_t best_next = 0u;
    for (uint8_t r = 0; r < 32u; ++r) {
      if (phys_owner[r] == kNone) continue;
      if ((prot_mask & (1u << r)) != 0u) continue;
      const uint32_t nu = next_use_after(phys_owner[r], cur_pos);
      if (best_r < 0 || nu > best_next) {
        best_r = static_cast<int>(r);
        best_next = nu;
      }
    }
    return best_r;
  };

  auto alloc_single = [&](uint32_t for_vid, uint32_t cur_pos, uint32_t prot_mask) -> VReg {
    // 1. Pair coalescing hint: if this VId is consumed with a partner in convert_all,
    // try to place it directly adjacent to its partner (even 2k for lo, 2k+1 for hi)!
    if (for_vid != kNone && vids_[for_vid].pair_partner != kNone) {
      const uint32_t partner = vids_[for_vid].pair_partner;
      if (vids_[for_vid].pair_is_lo) {
        if (vloc[partner] == VLoc::Vrf && (vphys[partner].idx & 1u) == 1u) {
          const uint8_t want = static_cast<uint8_t>(vphys[partner].idx - 1u);
          if (!local_used[want]) {
            local_used[want] = true;
            return VReg{want};
          }
        }
        // Prefer an even 2k whose buddy 2k+1 is also free (lowest busy_until)!
        int best = -1;
        uint32_t best_busy = kNone;
        for (uint8_t r = 0; r < 32u; r += 2u) {
          if (!local_used[r] && !local_used[r + 1u]) {
            const uint32_t b = prog.vreg_busy_until(VReg{r});
            if (best < 0 || b < best_busy) {
              best = static_cast<int>(r);
              best_busy = b;
            }
          }
        }
        if (best >= 0) {
          local_used[best] = true;
          return VReg{static_cast<uint8_t>(best)};
        }
      } else {
        if (vloc[partner] == VLoc::Vrf && (vphys[partner].idx & 1u) == 0u) {
          const uint8_t want = static_cast<uint8_t>(vphys[partner].idx + 1u);
          if (!local_used[want]) {
            local_used[want] = true;
            return VReg{want};
          }
        }
      }
    }

    // 2. General LRU selection: pick free VReg with minimum busy_until; on ties prefer
    // a register whose buddy is already used (preserves even pairs for DReg ops!).
    int best = -1;
    uint32_t best_busy = kNone;
    bool best_buddy_used = false;
    for (uint8_t r = 0; r < 32u; ++r) {
      if (local_used[r]) continue;
      const uint32_t b = prog.vreg_busy_until(VReg{r});
      const bool bu = local_used[r ^ 1u];
      if (best < 0 || b < best_busy || (b == best_busy && bu && !best_buddy_used)) {
        best = static_cast<int>(r);
        best_busy = b;
        best_buddy_used = bu;
      }
    }
    if (best >= 0) {
      local_used[best] = true;
      return VReg{static_cast<uint8_t>(best)};
    }

    // 3. Spill furthest-next-use VId to VLM!
    const int vic = pick_spill_victim(cur_pos, prot_mask);
    if (vic < 0) {
      throw std::runtime_error("VliwBlock: out of physical VRFs (all 32 VRFs pinned/protected)");
    }
    spill_vrf(static_cast<uint8_t>(vic));
    local_used[vic] = true;
    return VReg{static_cast<uint8_t>(vic)};
  };

  auto alloc_pair = [&](uint32_t cur_pos, uint32_t prot_mask) -> DReg {
    int best = -1;
    uint32_t best_busy = kNone;
    for (uint8_t r = 0; r < 32u; r += 2u) {
      if (!local_used[r] && !local_used[r + 1u]) {
        const uint32_t b = std::max(prog.vreg_busy_until(VReg{r}),
                                    prog.vreg_busy_until(VReg{static_cast<uint8_t>(r + 1u)}));
        if (best < 0 || b < best_busy) {
          best = static_cast<int>(r);
          best_busy = b;
        }
      }
    }
    if (best >= 0) {
      local_used[best] = true;
      local_used[best + 1] = true;
      return DReg{static_cast<uint8_t>(best)};
    }

    // Spill to create an aligned even pair (prefer a pair where 1 half is already free).
    int best_pair = -1;
    int best_spills = 3;
    uint32_t best_min_next = 0u;
    for (uint8_t r = 0; r < 32u; r += 2u) {
      const bool u0 = local_used[r];
      const bool u1 = local_used[r + 1u];
      const bool ok0 = !u0 || (phys_owner[r] != kNone && (prot_mask & (1u << r)) == 0u);
      const bool ok1 = !u1 || (phys_owner[r + 1u] != kNone && (prot_mask & (1u << (r + 1u))) == 0u);
      if (!ok0 || !ok1) continue;
      const int sp = (u0 ? 1 : 0) + (u1 ? 1 : 0);
      uint32_t mn = kNone;
      if (u0) mn = std::min(mn, next_use_after(phys_owner[r], cur_pos));
      if (u1) mn = std::min(mn, next_use_after(phys_owner[r + 1u], cur_pos));
      if (best_pair < 0 || sp < best_spills || (sp == best_spills && mn > best_min_next)) {
        best_pair = static_cast<int>(r);
        best_spills = sp;
        best_min_next = mn;
      }
    }
    if (best_pair < 0) {
      throw std::runtime_error("VliwBlock: unable to allocate aligned DReg pair");
    }
    if (local_used[best_pair]) spill_vrf(static_cast<uint8_t>(best_pair));
    if (local_used[best_pair + 1]) spill_vrf(static_cast<uint8_t>(best_pair + 1));
    local_used[best_pair] = true;
    local_used[best_pair + 1] = true;
    return DReg{static_cast<uint8_t>(best_pair)};
  };

  auto ensure_in_vrf = [&](VId s, uint32_t cur_pos, uint32_t& prot_mask) -> VReg {
    if (vloc[s.id] == VLoc::Vrf) {
      prot_mask |= (1u << vphys[s.id].idx);
      return vphys[s.id];
    }
    if (vloc[s.id] != VLoc::Vlm) {
      throw std::logic_error("VliwBlock: reading unassigned VId");
    }
    VReg r = alloc_single(s.id, cur_pos, prot_mask);
    prog.ld_l_v(r, vvlm[s.id]);
    vloc[s.id] = VLoc::Vrf;
    vphys[s.id] = r;
    phys_owner[r.idx] = s.id;
    prot_mask |= (1u << r.idx);
    return r;
  };

  auto bind_dst = [&](VId d, VReg r) {
    vloc[d.id] = VLoc::Vrf;
    vphys[d.id] = r;
    phys_owner[r.idx] = d.id;
  };

  // Walk scheduled ops and emit through VliwProgram's hardware scoreboard!
  for (uint32_t pos = 0; pos < sched_order.size(); ++pos) {
    const uint32_t u = sched_order[pos];
    const DagOp& op = ops_[u];

    // 5a. Ensure all source VIds are in VRF and protect them from spilling during this op.
    uint32_t prot = 0u;
    for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
      if (vloc[op.vsrc[k].id] == VLoc::Vrf) {
        prot |= (1u << vphys[op.vsrc[k].id].idx);
      }
    }
    std::array<VReg, 4> sr{};
    for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
      sr[k] = ensure_in_vrf(op.vsrc[k], pos, prot);
    }

    // 5b. Check if in-place source (mac acc / partial-write prev) can be reused with 0 copies!
    bool reused_in_place = false;
    VReg d0{0}, d1{0};
    DReg dpair{0};

    if (op.defines_pair) {
      dpair = alloc_pair(pos, prot);
      d0 = dpair.lo();
      d1 = dpair.hi();
    } else if (op.dst.valid()) {
      if (op.in_place_src >= 0) {
        const VId ip = op.vsrc[static_cast<size_t>(op.in_place_src)];
        uint32_t occ = 0u;
        for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
          if (op.vsrc[k].id == ip.id) ++occ;
        }
        if (!vids_[ip.id].is_pinned && rem_uses[ip.id] == occ) {
          // Last use of ip -> reuse its physical VRF in-place (ZERO copies)!
          d0 = sr[static_cast<size_t>(op.in_place_src)];
          reused_in_place = true;
        } else {
          // Still live elsewhere (or pinned) -> copy into a fresh VRF first!
          d0 = alloc_single(op.dst.id, pos, prot);
          prog.mov_vv(d0, sr[static_cast<size_t>(op.in_place_src)]);
        }
      } else {
        d0 = alloc_single(op.dst.id, pos, prot);
      }
    }

    // 5c. Emit exact physical instruction via VliwProgram!
    switch (op.kind) {
      case OpKind::VMovVI:        prog.mov_vi(d0, op.u32_a, op.dt); break;
      case OpKind::VMovVS:        prog.mov_vs(d0, op.s_a, op.dt); break;
      case OpKind::LdTnsr:        prog.ld_tnsr(d0, op.u32_a, op.i_a, op.u8_a, op.pred); break;
      case OpKind::LdLV:          prog.ld_l_v(d0, op.u32_a); break;
      case OpKind::StTnsr:        prog.st_tnsr(op.u32_a, op.i_a, sr[0], op.u16_a, op.pred); break;
      case OpKind::StLV:          prog.st_l_v(op.u32_a, sr[0], op.pred); break;
      case OpKind::ExportVReg:    prog.mov_vv(op.v_phys, sr[0]); break;
      case OpKind::AccUpdate:
        if (op.acc_op == AccOp::Add) {
          prog.v_add_f32(op.v_phys, op.v_phys, sr[0], op.pred);
        } else if (op.acc_op == AccOp::MacSq) {
          prog.v_mac_f32(op.v_phys, sr[0], sr[0], /*neg=*/false, op.pred);
        } else if (op.acc_op == AccOp::Min) {
          prog.v_min_f32(op.v_phys, op.v_phys, sr[0], op.pred);
        } else {
          prog.v_max_f32(op.v_phys, op.v_phys, sr[0], op.pred);
        }
        break;
      case OpKind::SAddI32:       prog.s_add_i32(op.s_dst, op.s_a, op.s_b, op.pred); break;
      case OpKind::SAddI32Imm:
        prog.s_add_i32_imm(op.s_dst, op.s_a, static_cast<int32_t>(op.u32_a), op.pred); break;
      case OpKind::SSubI32:       prog.s_sub_i32(op.s_dst, op.s_a, op.s_b, op.pred); break;
      case OpKind::SMinI32Imm:
        prog.s_min_i32_imm(op.s_dst, op.s_a, static_cast<int32_t>(op.u32_a), op.pred); break;
      case OpKind::SAndI32Imm:    prog.s_and_i32_imm(op.s_dst, op.s_a, op.u32_a, op.pred); break;
      case OpKind::SCmpLessI32:   prog.s_cmp_less_i32(op.sp_dst, op.s_a, op.s_b, op.pred); break;
      case OpKind::SConvBf16ToF32:prog.s_convert_bf16_to_f32(op.s_dst, op.s_a, op.pred); break;
      case OpKind::SConvF16ToF32: prog.s_convert_f16_to_f32(op.s_dst, op.s_a, op.pred); break;
      case OpKind::SetIndx:       prog.set_indx(op.i_dst, op.u8_a, op.s_a, op.pred); break;
      case OpKind::SetIndxImm:    prog.set_indx_imm(op.i_dst, op.u8_a, op.u32_a, op.pred); break;
      case OpKind::GenAddr:       prog.gen_addr(op.ad_dst, op.u32_a, op.i_a, op.pred); break;
      case OpKind::LdG:           prog.ld_g(op.s_dst, op.ad_a, op.pred); break;
      case OpKind::MovStPartialReg: prog.mov_st_partial_reg(op.s_a, op.pred); break;

      case OpKind::VAddF32:       prog.v_add_f32(d0, sr[0], sr[1]); break;
      case OpKind::VAddF32Imm: {
        float f = 0.0f; std::memcpy(&f, &op.u32_a, 4u);
        prog.v_add_f32_imm(d0, sr[0], f);
        break;
      }
      case OpKind::VSubF32:       prog.v_sub_f32(d0, sr[0], sr[1]); break;
      case OpKind::VSubF32Imm: {
        float f = 0.0f; std::memcpy(&f, &op.u32_a, 4u);
        prog.v_sub_f32_imm(d0, sr[0], f);
        break;
      }
      case OpKind::VMulF32:       prog.v_mul_f32(d0, sr[0], sr[1]); break;
      case OpKind::VMulF32Imm: {
        float f = 0.0f; std::memcpy(&f, &op.u32_a, 4u);
        prog.v_mul_f32_imm(d0, sr[0], f);
        break;
      }
      case OpKind::VMacF32:       prog.v_mac_f32(d0, sr[1], sr[2], op.flag_bool); break;
      case OpKind::VMacF32Imm: {
        float f = 0.0f; std::memcpy(&f, &op.u32_a, 4u);
        prog.v_mac_f32_imm(d0, sr[1], f, op.flag_bool);
        break;
      }
      case OpKind::VMinF32:       prog.v_min_f32(d0, sr[0], sr[1]); break;
      case OpKind::VMinF32Imm: {
        float f = 0.0f; std::memcpy(&f, &op.u32_a, 4u);
        prog.v_min_f32_imm(d0, sr[0], f);
        break;
      }
      case OpKind::VMaxF32:       prog.v_max_f32(d0, sr[0], sr[1]); break;
      case OpKind::VMaxF32Imm: {
        float f = 0.0f; std::memcpy(&f, &op.u32_a, 4u);
        prog.v_max_f32_imm(d0, sr[0], f);
        break;
      }
      case OpKind::VAbsF32:       prog.v_abs_f32(d0, sr[0]); break;
      case OpKind::VAddI32:       prog.v_add_i32(d0, sr[0], sr[1]); break;
      case OpKind::VAddI32Imm:
        prog.v_add_i32_imm(d0, sr[0], static_cast<int32_t>(op.u32_a)); break;
      case OpKind::VAddI32S:      prog.v_add_i32_s(d0, sr[0], op.s_b); break;
      case OpKind::VSubI32:       prog.v_sub_i32(d0, sr[0], sr[1]); break;
      case OpKind::VSubI32Imm:
        prog.v_sub_i32_imm(d0, sr[0], static_cast<int32_t>(op.u32_a)); break;
      case OpKind::VAndU32:       prog.v_and_u32(d0, sr[0], sr[1]); break;
      case OpKind::VAndU32Imm:    prog.v_and_u32_imm(d0, sr[0], op.u32_a); break;
      case OpKind::VOrU32:        prog.v_or_u32(d0, sr[0], sr[1]); break;
      case OpKind::VOrU32Imm:     prog.v_or_u32_imm(d0, sr[0], op.u32_a); break;
      case OpKind::VXorU32:       prog.v_xor_u32(d0, sr[0], sr[1]); break;
      case OpKind::VXorU32Imm:    prog.v_xor_u32_imm(d0, sr[0], op.u32_a); break;
      case OpKind::VShlI32Imm:    prog.v_shl_i32_imm(d0, sr[0], op.u32_a); break;
      case OpKind::VShrI32Imm:    prog.v_shr_i32_imm(d0, sr[0], op.u32_a); break;
      case OpKind::VShrU32Imm:    prog.v_shr_u32_imm(d0, sr[0], op.u32_a); break;

      case OpKind::VSel:
        prog.v_sel(op.vpu_op, op.dt, d0, sr[0], sr[1], sr[2], sr[3]); break;
      case OpKind::VSelS:
        prog.v_sel_s(op.vpu_op, op.dt, d0, sr[0], op.s_b, sr[1], sr[2]); break;
      case OpKind::VSelBI:
        prog.v_sel_bi(op.vpu_op, op.dt, d0, sr[0], op.u32_a, sr[1], sr[2]); break;
      case OpKind::VSelDI:
        prog.v_sel_di(op.vpu_op, op.dt, d0, sr[0], sr[1], sr[2], op.u32_a); break;

      case OpKind::VConvBf16ToF32All:
        prog.v_convert_bf16_to_f32_all(dpair, sr[0]); break;
      case OpKind::VConvF16ToF32All:
        prog.v_convert_f16_to_f32_all(dpair, sr[0]); break;
      case OpKind::VConvF32ToBf16All:
      case OpKind::VConvF32ToF16All: {
        const bool is_bf16 = (op.kind == OpKind::VConvF32ToBf16All);
        if ((sr[0].idx & 1u) == 0u && sr[1].idx == sr[0].idx + 1u) {
          if (is_bf16) prog.v_convert_f32_to_bf16_all(d0, DReg{sr[0].idx});
          else         prog.v_convert_f32_to_f16_all(d0, DReg{sr[0].idx});
        } else {
          // Fallback when lo/hi were not already coalesced into an aligned even DReg.
          const uint32_t prot2 = prot | (1u << d0.idx);
          DReg tmp = alloc_pair(pos, prot2);
          prog.mov_vv(tmp.lo(), sr[0]);
          prog.mov_vv(tmp.hi(), sr[1]);
          if (is_bf16) prog.v_convert_f32_to_bf16_all(d0, tmp);
          else         prog.v_convert_f32_to_f16_all(d0, tmp);
          free_phys(tmp.lo());
          free_phys(tmp.hi());
        }
        break;
      }
      case OpKind::VConvF32ToI32:  prog.v_convert_f32_to_i32(d0, sr[0]); break;
      case OpKind::VConvI32ToF32:  prog.v_convert_i32_to_f32(d0, sr[0]); break;
      case OpKind::VConvF32ToBf16: prog.v_convert_f32_to_bf16(d0, sr[0]); break;
      case OpKind::VConvF8ToBf16:  prog.v_convert_f8_to_bf16(d0, sr[0]); break;
      case OpKind::VConvBf16ToF8:  prog.v_convert_bf16_to_f8(d0, sr[0], op.flag_bool); break;

      case OpKind::VPackStride2:
        prog.v_pack_stride2(op.dt, d0, op.partial_write ? sr[1] : sr[0],
                            op.u8_a, op.partial_write);
        break;
      case OpKind::VUnpackBf16Stride2:
        prog.v_unpack_bf16_stride2(d0, op.partial_write ? sr[1] : sr[0], op.u8_a);
        break;
      case OpKind::VMovDgAll:
        prog.v_mov_dg_all(d0, op.partial_write ? sr[1] : sr[0],
                          op.u8_a, op.u8_b, op.u8_c, op.u8_d,
                          op.u8_e, op.u8_f, op.u8_g, op.u8_h,
                          op.u32_a, op.u16_a, op.partial_write);
        break;
      case OpKind::VMovDgSingle:
        prog.v_mov_dg_single(d0, op.partial_write ? sr[1] : sr[0],
                             op.u8_a, op.u8_b, op.flag_bool, op.flag_bool2,
                             op.u32_a, op.partial_write);
        break;
      case OpKind::VMovG:
        prog.v_mov_g(d0, sr[0], op.u8_a, op.u8_b, op.u32_a);
        break;
      case OpKind::VShuffleF32:
        prog.v_shuffle_f32(d0, sr[0], sr[1]);
        break;
    }

    // 5d. Free dead source VIds (except the physical reg transferred to d0 via in-place reuse).
    for (uint8_t k = 0; k < op.num_vsrcs; ++k) {
      const VId s = op.vsrc[k];
      if (!s.valid()) continue;
      if (--rem_uses[s.id] == 0u && !vids_[s.id].is_pinned) {
        if (vloc[s.id] == VLoc::Vrf) {
          if (!(reused_in_place && vphys[s.id] == d0)) {
            free_phys(vphys[s.id]);
          }
        }
        vloc[s.id] = VLoc::None;
      }
    }

    // 5e. Bind newly defined dst VId(s) (or immediately release if 0 uses, e.g. unused half of pair).
    if (op.defines_pair) {
      if (init_rem_uses[op.dst.id] > 0u) bind_dst(op.dst, d0);
      else free_phys(d0);
      if (init_rem_uses[op.dst2.id] > 0u) bind_dst(op.dst2, d1);
      else free_phys(d1);
    } else if (op.dst.valid()) {
      if (init_rem_uses[op.dst.id] > 0u) bind_dst(op.dst, d0);
      else free_phys(d0);
    }
  }

  // Sanity check: zero VRF leaks inside this basic block.
  uint32_t exit_free = 0u;
  for (uint8_t r = 0; r < 32u; ++r) {
    if (!local_used[r]) ++exit_free;
  }
  if (exit_free != entry_free_vrfs) {
    throw std::logic_error("VliwBlock::emit_to: internal VRF leak detected (" +
                           std::to_string(exit_free) + " vs " +
                           std::to_string(entry_free_vrfs) + ")");
  }
}

}  // namespace g2m::ops::vliw
