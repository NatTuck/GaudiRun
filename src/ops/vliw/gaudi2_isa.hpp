// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m::ops::vliw {

// =============================================================================
// Gaudi2 (HL-225) 256-bit Uncompressed 4-Slot VLIW ISA Encoder (Pure Host)
// =============================================================================
// Verified bit-for-bit against Intel/Habana Gaudi2 TPC ISA (`-march=gaudi2`,
// uncompressed 256-bit bundles: 32 bytes little-endian per cycle).
//
// 256-bit Uncompressed VLIW Bundle Layout:
//   [  0 ..   1] : compression tag (0b00 = uncompressed 256-bit 4-slot bundle)
//   [  2 ..  44] : SPU slot   (43 bits: op[6], srcA[7], srcB[7], dst[7], dt[4], predPol[1], predId[4], sw[7])
//   [ 45 ..  95] : VPU slot   (51 bits: op[6], srcA[8], srcB[8], dst[8], dt[4], predPol[1], predId[5], sw[11])
//   [ 96 .. 127] : IMM32 slot (32 bits shared across slots that consume a 32-bit immediate)
//   [128 .. 172] : LOAD slot  (45 bits: pad[2], srcA[8], dst[8], op[5], sw_lo[9], predPol[1], predId[5], sw_hi[7])
//   [173 .. 217] : STORE slot (45 bits: srcA[8], sw_lo[8], op[5], srcB[8], sw_hi[16]; shares pred[160..165] w/ LOAD)
//   [218 .. 255] : VPU ext    (38 bits: pad[6], srcC[8] at [224..231], srcD[8] at [232..239], pad[16])
//
// Special Full-Bundle Packet: Hardware `loop` (op=0x22 at [2..7]):
//   [  0 ..   1] : 0b00
//   [  2 ..   7] : 0x22 (LOOP)
//   [  8 ..  14] : start SReg (or low 7 bits of start_imm)
//   [ 15 ..  21] : bound SReg (or low 7 bits of bound_imm)
//   [ 22 ..  27] : step  SReg (or low 6 bits of step_imm)
//   [ 28 ..  30] : start_is_imm | (bound_is_imm << 1) | (step_is_imm << 2)
//   [ 33 ..  37] : predPol[1] | (predId[4] << 1)
//   [ 38 ..  69] : bound_imm32 (if bound_is_imm)
//   [ 70 ..  85] : end_offset_bytes = (end_bundle_idx - loop_bundle_idx - 1) * 32
//   [ 96 .. 127] : start_imm32 (if start_is_imm)
//   [128 .. 159] : step_imm32  (if step_is_imm)
//   [160 .. 162] : LoopCmp (Gt=0, Ge=1, Lt=2, Le=3, Eq=4, Ne=5)

// Strongly-typed Gaudi2 register handles (prevents cross-file register bugs).
struct VReg {
  uint8_t idx = 0;  // 0..31 (V0..V31)
  constexpr bool operator==(const VReg&) const = default;
};

struct DReg {
  uint8_t idx = 0;  // even 0..30: pair (V{idx}, V{idx+1})
  constexpr VReg lo() const { return VReg{idx}; }
  constexpr VReg hi() const { return VReg{static_cast<uint8_t>(idx + 1u)}; }
  constexpr bool operator==(const DReg&) const = default;
};

struct SReg {
  uint8_t idx = 0;  // 0..31 = S0..S31; 32..35 = HW loop counters S32..S35
  constexpr bool is_loop_counter() const { return idx >= 32u && idx <= 35u; }
  constexpr bool operator==(const SReg&) const = default;
};

struct IReg {
  uint8_t idx = 0;  // 0..31 (I0 = index_space_offset, I1 = index_space_size)
  constexpr bool operator==(const IReg&) const = default;
};

struct AdReg {
  uint8_t idx = 0;  // 0..7 (AD0..AD7)
  constexpr bool operator==(const AdReg&) const = default;
};

struct SpReg {
  uint8_t idx = 0;  // 0..15 (SP0 = always true)
  constexpr bool operator==(const SpReg&) const = default;
};

struct VpReg {
  uint8_t idx = 0;  // 0..15 (VP0 = always true)
  constexpr bool operator==(const VpReg&) const = default;
};

struct Pred {
  uint8_t id = 0;      // 0..15 (SP0..15) or 16..31 (VP0..15)
  bool invert = false;

  static constexpr Pred always() { return Pred{0u, false}; }
  static constexpr Pred sp(SpReg r, bool inv = false) { return Pred{r.idx, inv}; }
  static constexpr Pred vp(VpReg r, bool inv = false) {
    return Pred{static_cast<uint8_t>(16u + r.idx), inv};
  }
  constexpr bool is_always() const { return id == 0u && !invert; }
  constexpr bool is_vector() const { return id >= 16u; }
  constexpr bool operator==(const Pred&) const = default;
};

// Common hardware register constants.
constexpr IReg kIrfOffset{0};   // get_index_space_offset()
constexpr IReg kIrfSize{1};     // get_index_space_size()
constexpr SReg kLoopS0{32};     // Outer HW loop counter (%S32)
constexpr SReg kLoopS1{33};     // Depth-2 HW loop counter (%S33)
constexpr SReg kLoopS2{34};     // Depth-3 HW loop counter (%S34)
constexpr SReg kLoopS3{35};     // Depth-4 HW loop counter (%S35)

// Gaudi2 TPC MMIO addresses (local CSR space).
constexpr uint32_t kMmioTpcCfgReg = 0x538u;
constexpr uint32_t kMmioTpcCfgOrMask = 0x01000000u;

// Exact Gaudi2 tensor descriptor dimension size MMIO address (verified tid=0..15, dim=0..4).
inline uint32_t tensor_dim_mmio_addr(uint32_t tid, uint32_t dim) {
  if (tid >= 16u || dim >= 5u) {
    throw std::invalid_argument("Gaudi2VliwAsm: tensor_dim_mmio_addr out of range");
  }
  return 0x10u + tid * 0x50u + dim * 0x08u;
}

inline uint32_t float_to_u32(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

// =============================================================================
// Single-Source Gaudi2 (HL-225) Hardware Pipeline Latency Table (cycles)
// =============================================================================
// Verified against Intel/Habana `tpc-clang -O2 -march=gaudi2` and Mod 2 silicon.
// Shared by both Layer 1a (`VliwProgram` scoreboard) and Layer 1b (`VliwBlock` DAG).
namespace lat {
// SPU / IRF / ADRF / Predicate latencies
constexpr uint32_t kSpuAlu        = 4u;  // SPU ALU/mov/convert -> SPU/LOAD/VPU
constexpr uint32_t kSpuMulF32     = 6u;  // SPU mul.f32 -> SPU/LOAD/VPU
constexpr uint32_t kSpuToStMmio   = 7u;  // SPU -> st_l mmio (exact prologue timing)
constexpr uint32_t kSpuCmpToPred  = 1u;  // SPU cmp -> predicated SPU/VPU/LD/ST
constexpr uint32_t kSpuCmpToJmpr  = 2u;  // SPU cmp -> predicated jmpr
constexpr uint32_t kSpuCmpToLoop  = 3u;  // SPU cmp -> predicated hardware loop
constexpr uint32_t kAddIrf        = 3u;  // SPU add.i32 IRF -> mov_irf_dim / IRF consumer
constexpr uint32_t kSetIndx       = 1u;  // set_indx / mov_irf -> ld_tnsr / st_tnsr / gen_addr
constexpr uint32_t kGenAddr       = 7u;  // gen_addr -> ld_g / st_g

// LOAD / STORE / VLM / Special register latencies
constexpr uint32_t kLdScalar      = 4u;  // ld_g / ld_l mmio -> SPU/LOAD
constexpr uint32_t kLdTnsr        = 4u;  // ld_tnsr -> VPU
constexpr uint32_t kLdVlm         = 5u;  // ld_l_v -> VPU
constexpr uint32_t kStVlmToLdVlm  = 2u;  // st_l_v -> ld_l_v / st_l_v (same 256B slot)
constexpr uint32_t kStPartial     = 2u;  // mov ST_PARTIAL_REG -> st_tnsr partial
constexpr uint32_t kToStTnsr      = 1u;  // VPU / LOAD -> st_tnsr (and LOAD -> st_l_v)

// VPU latencies
constexpr uint32_t kVpuAlu        = 4u;  // VPU add/sub/min/max/abs/bitops/sel/mov/convert/VP
constexpr uint32_t kVpuPerm       = 5u;  // VPU pack/unpack/mov_g/shuffle -> VPU
constexpr uint32_t kVpuFma        = 6u;  // VPU mul.f32 / mac.f32 -> general VPU consumer
constexpr uint32_t kVpuMacAccFwd  = 4u;  // VPU mac.f32 acc -> unconditional mac.f32 acc
constexpr uint32_t kVpuMovDg      = 6u;  // VPU mov_dg -> VPU

// Gaudi2 VLM store (`st_l_v`) reads VRF 2 cycles earlier than `st_tnsr`:
// 4-cyc VPU -> 1, 5-cyc (pack/unpack/shuffle/mov_g) -> 2, 6-cyc (mul/mac/mov_dg) -> 3.
constexpr uint32_t vpu_to_st_vlm(uint32_t wb_lat) {
  return (wb_lat > 4u) ? (wb_lat - 3u) : kToStTnsr;
}
}  // namespace lat

// Gaudi2 hardware OpType encoding (4-bit).
enum class OpType : uint8_t {
  F32    = 0x0,
  BF16   = 0x1,
  I32    = 0x2,
  U32    = 0x3,
  I8     = 0x4,
  U8     = 0x5,
  I16    = 0x7,
  U16    = 0x8,
  F16    = 0xb,
  F8_143 = 0xd,
};

// Gaudi2 hardware register encoding constants.
namespace enc {
// 7-bit SPU register codes
constexpr uint8_t kSpuSrfBase = 0x00u;   // S0..S31 = 0x00..0x1f, S32..S35 = 0x20..0x23
constexpr uint8_t kSpuSpBase  = 0x30u;   // SP0..SP15 = 0x30..0x3f (dst of cmp_*)
constexpr uint8_t kSpuIrfBase = 0x40u;   // I0..I31 = 0x40..0x5f
constexpr uint8_t kSpuShift15 = 0x6fu;   // inline shift constant 15 (shl/shr only)
constexpr uint8_t kSpuZero    = 0x70u;   // inline constant 0 (0x70..0x77 = 0..7; shl/shr: 0..14)
constexpr uint8_t kSpuImm     = 0x7fu;   // shared 32-bit IMM slot

// 8-bit VPU / LOAD / STORE register codes
constexpr uint8_t kVecVrfBase  = 0x00u;  // V0..V31 = 0x00..0x1f
constexpr uint8_t kVecLaneId32 = 0x2au;  // READ V_LANE_ID_32 special source
constexpr uint8_t kVecSrfBase  = 0x40u;  // S0..S31 = 0x40..0x5f, S32..S35 = 0x60..0x63
constexpr uint8_t kVecShift15  = 0x6fu;  // inline shift constant 15 (shl/shr only)
constexpr uint8_t kVecZero     = 0x70u;  // inline constant 0 (0x70..0x77 = 0..7; shl/shr: 0..14)
constexpr uint8_t kVecOne      = 0x71u;  // inline constant 1
constexpr uint8_t kVecImm      = 0x7fu;  // shared 32-bit IMM slot
constexpr uint8_t kVecIrfBase  = 0x80u;  // I0..I31 = 0x80..0x9f
constexpr uint8_t kVecAdBase   = 0xa0u;  // AD0..AD7 = 0xa0..0xa7
constexpr uint8_t kVecVpBase   = 0xf0u;  // VP0..VP15 = 0xf0..0xff (dst of mov VP)

// Encode an inline small integer constant (returns true if encoded without IMM32).
inline bool try_inline_small_const(uint32_t imm, bool is_shift, uint8_t& reg_code) {
  if (imm <= 7u) {
    reg_code = static_cast<uint8_t>(kVecZero + imm);
    return true;
  }
  if (is_shift) {
    if (imm <= 14u) {
      reg_code = static_cast<uint8_t>(kVecZero + imm);
      return true;
    }
    if (imm == 15u) {
      reg_code = kVecShift15;
      return true;
    }
  }
  return false;
}
}  // namespace enc

// SPU 6-bit opcodes.
enum class SpuOp : uint8_t {
  Mac       = 0x00,
  Mul       = 0x01,
  Add       = 0x02,
  Sub       = 0x03,
  Max       = 0x05,
  Min       = 0x06,
  Mov       = 0x08,
  CmpEq     = 0x09,
  CmpLess   = 0x0b,
  CmpLeq    = 0x0c,
  CmpGrt    = 0x0d,
  CmpGeq    = 0x0e,
  Or        = 0x0f,
  And       = 0x10,
  Xor       = 0x11,
  Shr       = 0x13,
  Shl       = 0x14,
  Convert   = 0x16,
  Halt      = 0x20,
  Loop      = 0x22,
  Jmpr      = 0x24,
  MovIrfDim = 0x26,
  SetIndx   = 0x27,
  Nop       = 0x3f,
};

// VPU 6-bit opcodes.
enum class VpuOp : uint8_t {
  Mac       = 0x00,
  Mul       = 0x01,
  Add       = 0x02,
  Sub       = 0x03,
  Max       = 0x05,
  Min       = 0x06,
  Abs       = 0x07,
  Mov       = 0x08,
  Or        = 0x0f,
  And       = 0x10,
  Xor       = 0x11,
  Shr       = 0x13,
  Shl       = 0x14,
  Convert   = 0x16,
  Halt      = 0x20,
  SelEq     = 0x22,
  SelLess   = 0x24,
  SelLeq    = 0x25,
  SelGrt    = 0x26,
  SelGeq    = 0x27,
  Shuffle   = 0x2c,
  Pack      = 0x2d,
  Unpack    = 0x2e,
  FormFpNum = 0x30,
  MovDg     = 0x31,
  MovG      = 0x32,
  Nop       = 0x3f,
};

// LOAD 5-bit opcodes.
enum class LoadOp : uint8_t {
  GenAddr = 0x00,
  SetIndx = 0x04,
  Mov     = 0x05,
  LdL     = 0x0b,
  LdG     = 0x0c,
  LdLV    = 0x0e,
  LdTnsr  = 0x11,
  Event   = 0x18,
  Nop     = 0x1f,
};

// STORE 5-bit opcodes.
enum class StoreOp : uint8_t {
  GenAddr         = 0x00,
  SetIndx         = 0x04,
  StL             = 0x05,
  StG             = 0x06,
  StLV            = 0x07,
  StTnsr          = 0x0b,
  CacheFlush      = 0x14,
  CacheInvalidate = 0x15,
  Nop             = 0x1f,
};

// Hardware `loop` comparison modes (bits [160..162]).
enum class LoopCmp : uint8_t {
  Gt = 0,
  Ge = 1,
  Lt = 2,
  Le = 3,
  Eq = 4,
  Ne = 5,
};

// Load `ld_tnsr` switches (placed in LOAD sw_hi [166..172]).
namespace ld_sw {
constexpr uint8_t kNone        = 0x00u;
constexpr uint8_t kUnpack      = 0x10u;
constexpr uint8_t kUnpck8To16  = 0x02u;  // combined with kUnpack -> 0x12
}  // namespace ld_sw

// Store `st_tnsr` switches (placed in STORE sw_hi [202..217]).
namespace st_sw {
constexpr uint16_t kNone    = 0x0000u;
constexpr uint16_t kPartial = 0x0001u;
constexpr uint16_t kPack    = 0x0004u;
}  // namespace st_sw

// VPU switches (placed in VPU sw [85..95]).
namespace vpu_sw {
constexpr uint16_t kNone           = 0x000u;
constexpr uint16_t kMacNeg         = 0x002u;
constexpr uint16_t kClipFp         = 0x010u;
constexpr uint16_t kMovDgSingle    = 0x000u;
constexpr uint16_t kMovDgAll       = 0x001u;
constexpr uint16_t kMovDgUnpack0   = 0x003u;
constexpr uint16_t kMovDgUnpack1   = 0x007u;
}  // namespace vpu_sw

// Encoded slot payloads (decoded/human-auditable before bit-packing).
struct SpuSlot {
  SpuOp op = SpuOp::Nop;
  uint8_t src_a = 0;    // 7-bit
  uint8_t src_b = 0;    // 7-bit
  uint8_t dst = 0;      // 7-bit
  OpType dtype = OpType::F32;
  Pred pred = Pred::always();
  uint8_t switches = 0; // 7-bit
  bool has_imm = false;
  uint32_t imm = 0;

  constexpr bool is_nop() const { return op == SpuOp::Nop; }
};

struct VpuSlot {
  VpuOp op = VpuOp::Nop;
  uint8_t src_a = 0;     // 8-bit
  uint8_t src_b = 0;     // 8-bit
  uint8_t dst = 0;       // 8-bit
  OpType dtype = OpType::F32;
  Pred pred = Pred::always();
  uint16_t switches = 0; // 11-bit
  uint8_t src_c = 0;     // 8-bit ([224..231])
  uint8_t src_d = 0;     // 8-bit ([232..239])
  bool has_imm = false;
  uint32_t imm = 0;

  constexpr bool is_nop() const { return op == VpuOp::Nop; }
};

struct LoadSlot {
  LoadOp op = LoadOp::Nop;
  uint8_t src_a = 0;     // 8-bit
  uint8_t dst = 0;       // 8-bit
  uint16_t sw_lo = 0;    // 9-bit ([151..159])
  Pred pred = Pred::always();
  uint8_t sw_hi = 0;     // 7-bit ([166..172])
  bool has_imm = false;
  uint32_t imm = 0;

  constexpr bool is_nop() const { return op == LoadOp::Nop; }
};

struct StoreSlot {
  StoreOp op = StoreOp::Nop;
  uint8_t src_a = 0;     // 8-bit
  uint8_t sw_lo = 0;     // 8-bit ([181..188])
  uint8_t src_b = 0;     // 8-bit ([194..201])
  uint16_t sw_hi = 0;    // 16-bit ([202..217])
  Pred pred = Pred::always();
  bool has_imm = false;
  uint32_t imm = 0;

  constexpr bool is_nop() const { return op == StoreOp::Nop; }
};

struct LoopPacket {
  bool start_is_imm = false;
  bool bound_is_imm = false;
  bool step_is_imm = false;
  SReg start_reg{0};
  SReg bound_reg{0};
  SReg step_reg{0};
  uint32_t start_imm = 0;
  uint32_t bound_imm = 0;
  uint32_t step_imm = 0;
  LoopCmp cmp = LoopCmp::Lt;
  Pred pred = Pred::always();
  uint32_t end_offset_bytes = 0;  // (end_bundle_idx - loop_bundle_idx - 1) * 32
};

// 256-bit (32-byte) little-endian uncompressed VLIW bundle.
struct VliwBundle {
  std::array<uint64_t, 4> w{0, 0, 0, 0};

  void set_bits(uint32_t lo_bit, uint32_t width, uint64_t val) {
    if (width == 0u || width > 64u || lo_bit + width > 256u) {
      throw std::logic_error("VliwBundle::set_bits: invalid bit range");
    }
    if (width < 64u && (val >> width) != 0ull) {
      throw std::logic_error("VliwBundle::set_bits: value exceeds field width");
    }
    const uint32_t word = lo_bit / 64u;
    const uint32_t off = lo_bit % 64u;
    w[word] |= (val << off);
    if (off + width > 64u) {
      w[word + 1u] |= (val >> (64u - off));
    }
  }

  void append_bytes(std::vector<uint8_t>& out) const {
    const size_t pos = out.size();
    out.resize(pos + 32u);
    std::memcpy(out.data() + pos, w.data(), 32u);
  }
};

// Encode an uncompressed 4-slot 256-bit VLIW bundle with full invariant validation.
inline VliwBundle encode_bundle(const LoadSlot& ld, const SpuSlot& spu,
                                const VpuSlot& vpu, const StoreSlot& st) {
  // Validate shared IMM32 slot: all active slots requesting IMM32 must agree.
  bool any_imm = false;
  uint32_t imm_val = 0;
  auto take_imm = [&](bool has, uint32_t val) {
    if (!has) return;
    if (any_imm && imm_val != val) {
      throw std::logic_error("Gaudi2VliwAsm: conflicting IMM32 values in same 256-bit bundle");
    }
    any_imm = true;
    imm_val = val;
  };
  if (!ld.is_nop()) take_imm(ld.has_imm, ld.imm);
  if (!spu.is_nop()) take_imm(spu.has_imm, spu.imm);
  if (!vpu.is_nop()) take_imm(vpu.has_imm, vpu.imm);
  if (!st.is_nop()) take_imm(st.has_imm, st.imm);

  // Validate shared LOAD/STORE predicate field [160..165].
  Pred ls_pred = Pred::always();
  if (!ld.is_nop() && !st.is_nop()) {
    if (!(ld.pred == st.pred)) {
      throw std::logic_error(
          "Gaudi2VliwAsm: LOAD and STORE slots in the same bundle must share the same predicate");
    }
    ls_pred = ld.pred;
  } else if (!ld.is_nop()) {
    ls_pred = ld.pred;
  } else if (!st.is_nop()) {
    ls_pred = st.pred;
  }

  if (spu.pred.is_vector()) {
    throw std::logic_error("Gaudi2VliwAsm: SPU slot cannot use vector predicate VP");
  }

  VliwBundle b{};
  // [0..1] = 0b00 (uncompressed)

  // SPU [2..44]
  b.set_bits(2u, 6u, static_cast<uint64_t>(spu.op));
  b.set_bits(8u, 7u, spu.src_a);
  b.set_bits(15u, 7u, spu.src_b);
  b.set_bits(22u, 7u, spu.dst);
  b.set_bits(29u, 4u, static_cast<uint64_t>(spu.dtype));
  b.set_bits(33u, 1u, spu.pred.invert ? 1ull : 0ull);
  b.set_bits(34u, 4u, spu.pred.id);
  b.set_bits(38u, 7u, spu.switches);

  // VPU [45..95] + ext [224..239]
  b.set_bits(45u, 6u, static_cast<uint64_t>(vpu.op));
  b.set_bits(51u, 8u, vpu.src_a);
  b.set_bits(59u, 8u, vpu.src_b);
  b.set_bits(67u, 8u, vpu.dst);
  b.set_bits(75u, 4u, static_cast<uint64_t>(vpu.dtype));
  b.set_bits(79u, 1u, vpu.pred.invert ? 1ull : 0ull);
  b.set_bits(80u, 5u, vpu.pred.id);
  b.set_bits(85u, 11u, vpu.switches);
  b.set_bits(224u, 8u, vpu.src_c);
  b.set_bits(232u, 8u, vpu.src_d);

  // Shared IMM32 [96..127]
  b.set_bits(96u, 32u, imm_val);

  // LOAD [128..172] (predicate [160..165] shared with STORE)
  b.set_bits(130u, 8u, ld.src_a);
  b.set_bits(138u, 8u, ld.dst);
  b.set_bits(146u, 5u, static_cast<uint64_t>(ld.op));
  b.set_bits(151u, 9u, ld.sw_lo);
  b.set_bits(160u, 1u, ls_pred.invert ? 1ull : 0ull);
  b.set_bits(161u, 5u, ls_pred.id);
  b.set_bits(166u, 7u, ld.sw_hi);

  // STORE [173..217]
  b.set_bits(173u, 8u, st.src_a);
  b.set_bits(181u, 8u, st.sw_lo);
  b.set_bits(189u, 5u, static_cast<uint64_t>(st.op));
  b.set_bits(194u, 8u, st.src_b);
  b.set_bits(202u, 16u, st.sw_hi);

  return b;
}

// Compress an uncompressed 4-slot 256-bit bundle into a 128-bit (16-byte) Gaudi2 half-packet
// when only {SPU, VPU} or only {LOAD, STORE} are active and VPU ext bits [224..239] are zero.
// Hardware rule: 16-byte compressed packets MUST be emitted in 32-byte-aligned pairs so every
// 32-byte uncompressed packet stays 32-byte aligned.
// Returns true and writes 2 uint64_t words to `out16` if compressible; false otherwise.
inline bool try_compress_bundle_128(const LoadSlot& ld, const SpuSlot& spu,
                                    const VpuSlot& vpu, const StoreSlot& st,
                                    const VliwBundle& uncomp,
                                    std::array<uint64_t, 2>& out16) {
  // Never compress halt, jmpr, or bundles using VPU ext [224..239] (sel_*, mov_dg, form_fp_num).
  if (spu.op == SpuOp::Halt || spu.op == SpuOp::Jmpr || vpu.op == VpuOp::Halt) {
    return false;
  }
  if (vpu.src_c != 0u || vpu.src_d != 0u) {
    return false;
  }
  const bool sv_empty = spu.is_nop() && vpu.is_nop();
  const bool ls_empty = ld.is_nop() && st.is_nop();

  if (sv_empty) {
    // Tag 0b11: LD+ST half-packet (also covers pure NOP!).
    out16[0] = uncomp.w[2] | 3ull;
    out16[1] = (uncomp.w[3] & 0xffffffffull) | (uncomp.w[1] & 0xffffffff00000000ull);
    return true;
  }
  if (ls_empty) {
    // Tag 0b01: SPU+VPU half-packet.
    out16[0] = uncomp.w[0] | 1ull;
    out16[1] = uncomp.w[1];
    return true;
  }
  return false;
}

// Encode a Gaudi2 hardware `loop` full-256-bit packet.
inline VliwBundle encode_loop(const LoopPacket& lp) {
  if (lp.pred.is_vector()) {
    throw std::logic_error("Gaudi2VliwAsm: loop cannot use vector predicate VP");
  }
  if ((lp.end_offset_bytes & 0xfu) != 0u || lp.end_offset_bytes > 0xffffu) {
    throw std::logic_error("Gaudi2VliwAsm: loop end_offset_bytes invalid or exceeds 64 KiB");
  }
  if (!lp.start_is_imm && lp.start_reg.idx >= 36u) {
    throw std::logic_error("Gaudi2VliwAsm: loop start_reg out of range");
  }
  if (!lp.bound_is_imm && lp.bound_reg.idx >= 36u) {
    throw std::logic_error("Gaudi2VliwAsm: loop bound_reg out of range");
  }
  if (!lp.step_is_imm && lp.step_reg.idx >= 36u) {
    throw std::logic_error("Gaudi2VliwAsm: loop step_reg out of range");
  }

  VliwBundle b{};
  b.set_bits(2u, 6u, static_cast<uint64_t>(SpuOp::Loop));
  b.set_bits(8u, 7u, lp.start_is_imm ? (lp.start_imm & 0x7fu) : lp.start_reg.idx);
  b.set_bits(15u, 7u, lp.bound_is_imm ? (lp.bound_imm & 0x7fu) : lp.bound_reg.idx);
  b.set_bits(22u, 6u, lp.step_is_imm ? (lp.step_imm & 0x3fu) : lp.step_reg.idx);
  b.set_bits(28u, 1u, lp.start_is_imm ? 1ull : 0ull);
  b.set_bits(29u, 1u, lp.bound_is_imm ? 1ull : 0ull);
  b.set_bits(30u, 1u, lp.step_is_imm ? 1ull : 0ull);
  b.set_bits(33u, 1u, lp.pred.invert ? 1ull : 0ull);
  b.set_bits(34u, 4u, lp.pred.id);
  if (lp.bound_is_imm) {
    b.set_bits(38u, 32u, lp.bound_imm);
  }
  b.set_bits(70u, 16u, lp.end_offset_bytes);
  if (lp.start_is_imm) {
    b.set_bits(96u, 32u, lp.start_imm);
  }
  if (lp.step_is_imm) {
    b.set_bits(128u, 32u, lp.step_imm);
  }
  b.set_bits(160u, 3u, static_cast<uint64_t>(lp.cmp));
  return b;
}

// =============================================================================
// Typed Instruction Builders (Zero Magic Bits in Callers)
// =============================================================================

namespace make {

inline void check_v(VReg v) {
  if (v.idx >= 32u) throw std::logic_error("VReg out of range (0..31)");
}
inline void check_d(DReg d) {
  if (d.idx >= 32u || (d.idx & 1u) != 0u) {
    throw std::logic_error("DReg must be even in 0..30");
  }
}
inline void check_s(SReg s, bool allow_loop = true) {
  if (s.idx >= (allow_loop ? 36u : 32u)) throw std::logic_error("SReg out of range");
}
inline void check_i(IReg i) {
  if (i.idx >= 32u) throw std::logic_error("IReg out of range (0..31)");
}
inline void check_ad(AdReg a) {
  if (a.idx >= 8u) throw std::logic_error("AdReg out of range (0..7)");
}
inline void check_sp(SpReg p) {
  if (p.idx >= 16u) throw std::logic_error("SpReg out of range (0..15)");
}
inline void check_vp(VpReg p) {
  if (p.idx >= 16u) throw std::logic_error("VpReg out of range (0..15)");
}
inline void check_tid(uint32_t tid) {
  if (tid >= 16u) throw std::logic_error("Tensor ID out of range (0..15)");
}
inline void check_mask(uint8_t mask) {
  if (mask > 0x1fu) throw std::logic_error("IRF dim mask out of range (0..31)");
}

// --- SPU Builders ---
inline SpuSlot spu_halt() {
  SpuSlot s{};
  s.op = SpuOp::Halt;
  return s;
}

inline SpuSlot spu_alu(SpuOp op, OpType dt, SReg dst, SReg a, SReg b,
                       Pred pred = Pred::always()) {
  check_s(dst, false); check_s(a); check_s(b);
  SpuSlot s{};
  s.op = op; s.dtype = dt; s.dst = dst.idx; s.src_a = a.idx; s.src_b = b.idx; s.pred = pred;
  return s;
}

inline SpuSlot spu_alu_imm(SpuOp op, OpType dt, SReg dst, SReg a, uint32_t imm,
                           Pred pred = Pred::always()) {
  check_s(dst, false); check_s(a);
  SpuSlot s{};
  s.op = op; s.dtype = dt; s.dst = dst.idx; s.src_a = a.idx; s.pred = pred;
  const bool is_shift = (op == SpuOp::Shl || op == SpuOp::Shr);
  const bool is_int = (dt == OpType::I32 || dt == OpType::U32);
  uint8_t inline_code = 0;
  if (imm == 0u) {
    s.src_b = enc::kSpuZero;
  } else if (is_int && enc::try_inline_small_const(imm, is_shift, inline_code)) {
    s.src_b = inline_code;
  } else {
    s.src_b = enc::kSpuImm;
    s.has_imm = true;
    s.imm = imm;
  }
  return s;
}

inline SpuSlot spu_mov(OpType dt, SReg dst, SReg src, Pred pred = Pred::always()) {
  check_s(dst, false); check_s(src);
  SpuSlot s{};
  s.op = SpuOp::Mov; s.dtype = dt; s.dst = dst.idx; s.src_a = src.idx; s.pred = pred;
  return s;
}

inline SpuSlot spu_mov_imm(OpType dt, SReg dst, uint32_t imm, Pred pred = Pred::always()) {
  check_s(dst, false);
  SpuSlot s{};
  s.op = SpuOp::Mov; s.dtype = dt; s.dst = dst.idx; s.pred = pred;
  if (imm == 0u) {
    s.src_a = enc::kSpuZero;
  } else {
    s.src_a = enc::kSpuImm;
    s.has_imm = true;
    s.imm = imm;
  }
  return s;
}

inline SpuSlot spu_cmp(SpuOp cmp_op, OpType dt, SpReg dst, SReg a, SReg b,
                       Pred pred = Pred::always()) {
  check_sp(dst); check_s(a); check_s(b);
  SpuSlot s{};
  s.op = cmp_op; s.dtype = dt;
  s.dst = static_cast<uint8_t>(enc::kSpuSpBase + dst.idx);
  s.src_a = a.idx; s.src_b = b.idx; s.pred = pred;
  return s;
}

inline SpuSlot spu_cmp_imm(SpuOp cmp_op, OpType dt, SpReg dst, SReg a, uint32_t imm,
                           Pred pred = Pred::always()) {
  check_sp(dst); check_s(a);
  SpuSlot s{};
  s.op = cmp_op; s.dtype = dt;
  s.dst = static_cast<uint8_t>(enc::kSpuSpBase + dst.idx);
  s.src_a = a.idx; s.pred = pred;
  if (imm == 0u) {
    s.src_b = enc::kSpuZero;
  } else {
    s.src_b = enc::kSpuImm;
    s.has_imm = true;
    s.imm = imm;
  }
  return s;
}

inline SpuSlot spu_add_irf(IReg dst, IReg a, IReg b, uint8_t mask = 0x1fu,
                           Pred pred = Pred::always()) {
  check_i(dst); check_i(a); check_i(b); check_mask(mask);
  SpuSlot s{};
  s.op = SpuOp::Add; s.dtype = OpType::I32;
  s.dst = static_cast<uint8_t>(enc::kSpuIrfBase + dst.idx);
  s.src_a = static_cast<uint8_t>(enc::kSpuIrfBase + a.idx);
  s.src_b = static_cast<uint8_t>(enc::kSpuIrfBase + b.idx);
  s.switches = static_cast<uint8_t>(mask << 2u);
  s.pred = pred;
  return s;
}

inline SpuSlot spu_mov_irf(IReg dst, IReg src, uint8_t mask = 0x1fu,
                           Pred pred = Pred::always()) {
  check_i(dst); check_i(src); check_mask(mask);
  SpuSlot s{};
  s.op = SpuOp::Mov; s.dtype = OpType::I32;
  s.dst = static_cast<uint8_t>(enc::kSpuIrfBase + dst.idx);
  s.src_a = static_cast<uint8_t>(enc::kSpuIrfBase + src.idx);
  s.switches = static_cast<uint8_t>(mask << 2u);
  s.pred = pred;
  return s;
}

inline SpuSlot spu_mov_irf_dim(SReg dst, IReg src, uint8_t dim,
                               Pred pred = Pred::always()) {
  check_s(dst, false); check_i(src);
  if (dim >= 5u) throw std::logic_error("mov_irf_dim: dim out of range (0..4)");
  SpuSlot s{};
  s.op = SpuOp::MovIrfDim; s.dtype = OpType::F32;
  s.dst = dst.idx;
  s.src_a = static_cast<uint8_t>(enc::kSpuIrfBase + src.idx);
  s.switches = dim;
  s.pred = pred;
  return s;
}

inline SpuSlot spu_set_indx(IReg dst, uint8_t mask, SReg src, Pred pred = Pred::always()) {
  check_i(dst); check_mask(mask); check_s(src);
  SpuSlot s{};
  s.op = SpuOp::SetIndx; s.dtype = OpType::I32;
  s.dst = static_cast<uint8_t>(enc::kSpuIrfBase + dst.idx);
  s.src_a = src.idx;
  s.switches = static_cast<uint8_t>(mask << 2u);
  s.pred = pred;
  return s;
}

inline SpuSlot spu_set_indx_imm(IReg dst, uint8_t mask, uint32_t imm,
                                Pred pred = Pred::always()) {
  check_i(dst); check_mask(mask);
  SpuSlot s{};
  s.op = SpuOp::SetIndx; s.dtype = OpType::I32;
  s.dst = static_cast<uint8_t>(enc::kSpuIrfBase + dst.idx);
  s.switches = static_cast<uint8_t>(mask << 2u);
  s.pred = pred;
  if (imm == 0u) {
    s.src_a = enc::kSpuZero;
  } else {
    s.src_a = enc::kSpuImm;
    s.has_imm = true;
    s.imm = imm;
  }
  return s;
}

inline SpuSlot spu_convert_i32_to_f32(SReg dst, SReg src, Pred pred = Pred::always()) {
  check_s(dst, false); check_s(src);
  SpuSlot s{};
  s.op = SpuOp::Convert; s.dtype = OpType::I32;
  s.dst = dst.idx; s.src_a = src.idx; s.switches = 0x00u; s.pred = pred;
  return s;
}

inline SpuSlot spu_convert_bf16_to_f32(SReg dst, SReg src, Pred pred = Pred::always()) {
  check_s(dst, false); check_s(src);
  SpuSlot s{};
  s.op = SpuOp::Convert; s.dtype = OpType::BF16;
  s.dst = dst.idx; s.src_a = src.idx; s.switches = 0x05u; s.pred = pred;
  return s;
}

inline SpuSlot spu_convert_f16_to_f32(SReg dst, SReg src, Pred pred = Pred::always()) {
  check_s(dst, false); check_s(src);
  SpuSlot s{};
  s.op = SpuOp::Convert; s.dtype = OpType::F16;
  s.dst = dst.idx; s.src_a = src.idx; s.switches = 0x05u; s.pred = pred;
  return s;
}

inline SpuSlot spu_jmpr(int32_t byte_offset, Pred pred = Pred::always()) {
  SpuSlot s{};
  s.op = SpuOp::Jmpr; s.dtype = OpType::F32;
  s.src_a = enc::kSpuImm;
  s.has_imm = true;
  s.imm = static_cast<uint32_t>(byte_offset);
  s.pred = pred;
  return s;
}

// --- VPU Builders ---
inline VpuSlot vpu_halt() {
  VpuSlot v{};
  v.op = VpuOp::Halt;
  return v;
}

inline VpuSlot vpu_bin_vv(VpuOp op, OpType dt, VReg dst, VReg a, VReg b,
                          uint16_t sw = 0, Pred pred = Pred::always()) {
  check_v(dst); check_v(a); check_v(b);
  VpuSlot v{};
  v.op = op; v.dtype = dt; v.dst = dst.idx; v.src_a = a.idx; v.src_b = b.idx;
  v.switches = sw; v.pred = pred;
  return v;
}

inline VpuSlot vpu_bin_vs(VpuOp op, OpType dt, VReg dst, VReg a, SReg b,
                          uint16_t sw = 0, Pred pred = Pred::always()) {
  check_v(dst); check_v(a); check_s(b);
  VpuSlot v{};
  v.op = op; v.dtype = dt; v.dst = dst.idx; v.src_a = a.idx;
  v.src_b = static_cast<uint8_t>(enc::kVecSrfBase + b.idx);
  v.switches = sw; v.pred = pred;
  return v;
}

inline VpuSlot vpu_bin_vi(VpuOp op, OpType dt, VReg dst, VReg a, uint32_t imm,
                          uint16_t sw = 0, Pred pred = Pred::always()) {
  check_v(dst); check_v(a);
  VpuSlot v{};
  v.op = op; v.dtype = dt; v.dst = dst.idx; v.src_a = a.idx;
  v.switches = sw; v.pred = pred;
  const bool is_shift = (op == VpuOp::Shl || op == VpuOp::Shr);
  const bool is_int = (dt == OpType::I32 || dt == OpType::U32);
  uint8_t inline_code = 0;
  if (imm == 0u) {
    v.src_b = enc::kVecZero;
  } else if (is_int && enc::try_inline_small_const(imm, is_shift, inline_code)) {
    v.src_b = inline_code;
  } else {
    v.src_b = enc::kVecImm;
    v.has_imm = true;
    v.imm = imm;
  }
  return v;
}

inline VpuSlot vpu_mul_i32_d_imm(DReg dst, VReg a, uint32_t imm,
                                 Pred pred = Pred::always()) {
  check_d(dst); check_v(a);
  VpuSlot v{};
  v.op = VpuOp::Mul; v.dtype = OpType::I32; v.dst = dst.idx; v.src_a = a.idx;
  v.src_b = enc::kVecImm; v.has_imm = true; v.imm = imm; v.pred = pred;
  return v;
}

inline VpuSlot vpu_abs_f32(VReg dst, VReg a, Pred pred = Pred::always()) {
  check_v(dst); check_v(a);
  VpuSlot v{};
  v.op = VpuOp::Abs; v.dtype = OpType::F32; v.dst = dst.idx; v.src_a = a.idx; v.pred = pred;
  return v;
}

inline VpuSlot vpu_mov_vv(VReg dst, VReg src, Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  VpuSlot v{};
  v.op = VpuOp::Mov; v.dtype = OpType::F32; v.dst = dst.idx; v.src_a = src.idx; v.pred = pred;
  return v;
}

inline VpuSlot vpu_mov_imm(OpType dt, VReg dst, uint32_t imm, Pred pred = Pred::always()) {
  check_v(dst);
  VpuSlot v{};
  v.op = VpuOp::Mov; v.dtype = dt; v.dst = dst.idx; v.pred = pred;
  if (imm == 0u) {
    v.src_a = enc::kVecZero;
  } else {
    v.src_a = enc::kVecImm;
    v.has_imm = true;
    v.imm = imm;
  }
  return v;
}

inline VpuSlot vpu_read_lane_id_32(VReg dst, Pred pred = Pred::always()) {
  check_v(dst);
  VpuSlot v{};
  v.op = VpuOp::Mov; v.dtype = OpType::F32; v.dst = dst.idx;
  v.src_a = enc::kVecLaneId32; v.pred = pred;
  return v;
}

// VPU `mov VP, 0x0` (clears all 64 lanes) or `mov group VP, imm32` (writes 32-bit lane mask to group 0/1).
inline VpuSlot vpu_mov_vp_zero(VpReg dst) {
  check_vp(dst);
  VpuSlot v{};
  v.op = VpuOp::Mov; v.dtype = OpType::U32;
  v.dst = static_cast<uint8_t>(enc::kVecVpBase + dst.idx);
  v.src_a = enc::kVecZero;
  v.src_b = 0x08u;
  return v;
}

inline VpuSlot vpu_mov_vp_group_imm(VpReg dst, uint8_t group, uint32_t imm) {
  check_vp(dst);
  if (group > 1u) throw std::logic_error("vpu_mov_vp_group_imm: group must be 0 or 1");
  VpuSlot v{};
  v.op = VpuOp::Mov; v.dtype = OpType::U32;
  v.dst = static_cast<uint8_t>(enc::kVecVpBase + dst.idx);
  v.src_a = enc::kVecImm;
  v.src_b = group;
  v.has_imm = true;
  v.imm = imm;
  return v;
}

// VPU `sel_<cmp>.<dt> dst, a, b, true_v, false_val`: if (a <cmp> b) true_v else false_val.
inline VpuSlot vpu_sel_vvvv(VpuOp sel_op, OpType dt, VReg dst, VReg a, VReg b,
                            VReg c_true, VReg d_false, Pred pred = Pred::always()) {
  check_v(dst); check_v(a); check_v(b); check_v(c_true); check_v(d_false);
  VpuSlot v{};
  v.op = sel_op; v.dtype = dt; v.dst = dst.idx;
  v.src_a = a.idx; v.src_b = b.idx; v.src_c = c_true.idx; v.src_d = d_false.idx;
  v.pred = pred;
  return v;
}

inline VpuSlot vpu_sel_vsvv(VpuOp sel_op, OpType dt, VReg dst, VReg a, SReg b,
                            VReg c_true, VReg d_false, Pred pred = Pred::always()) {
  check_v(dst); check_v(a); check_s(b); check_v(c_true); check_v(d_false);
  VpuSlot v{};
  v.op = sel_op; v.dtype = dt; v.dst = dst.idx;
  v.src_a = a.idx; v.src_b = static_cast<uint8_t>(enc::kVecSrfBase + b.idx);
  v.src_c = c_true.idx; v.src_d = d_false.idx;
  v.pred = pred;
  return v;
}

inline VpuSlot vpu_sel_vivv(VpuOp sel_op, OpType dt, VReg dst, VReg a, uint32_t b_imm,
                            VReg c_true, VReg d_false, Pred pred = Pred::always()) {
  check_v(dst); check_v(a); check_v(c_true); check_v(d_false);
  VpuSlot v{};
  v.op = sel_op; v.dtype = dt; v.dst = dst.idx;
  v.src_a = a.idx;
  if (b_imm == 0u) {
    v.src_b = enc::kVecZero;
  } else {
    v.src_b = enc::kVecImm;
    v.has_imm = true;
    v.imm = b_imm;
  }
  v.src_c = c_true.idx; v.src_d = d_false.idx;
  v.pred = pred;
  return v;
}

inline VpuSlot vpu_sel_vvvi(VpuOp sel_op, OpType dt, VReg dst, VReg a, VReg b,
                            VReg c_true, uint32_t d_imm, Pred pred = Pred::always()) {
  check_v(dst); check_v(a); check_v(b); check_v(c_true);
  VpuSlot v{};
  v.op = sel_op; v.dtype = dt; v.dst = dst.idx;
  v.src_a = a.idx; v.src_b = b.idx; v.src_c = c_true.idx;
  if (d_imm == 0u) {
    v.src_d = enc::kVecZero;
  } else {
    v.src_d = enc::kVecImm;
    v.has_imm = true;
    v.imm = d_imm;
  }
  v.pred = pred;
  return v;
}

// VPU `convert` (single-vector or all_lanes dual-vector, RHNE rounding).
inline VpuSlot vpu_convert(OpType src_dt, OpType dst_dt, bool all_lanes,
                           uint8_t dst_idx, uint8_t src_idx,
                           uint16_t sw = vpu_sw::kNone, Pred pred = Pred::always()) {
  if (dst_idx >= 32u || src_idx >= 32u) {
    throw std::logic_error("vpu_convert: reg out of range");
  }
  VpuSlot v{};
  v.op = VpuOp::Convert;
  v.dtype = src_dt;
  v.src_a = src_idx;
  v.src_b = static_cast<uint8_t>((all_lanes ? 0x00u : 0x40u) | static_cast<uint8_t>(dst_dt));
  v.dst = dst_idx;
  v.switches = sw;
  v.pred = pred;
  return v;
}

// VPU `pack.<dt> source_group=<0|1> element_stride=2 Vdst, Vsrc`.
inline VpuSlot vpu_pack_stride2(OpType dt, VReg dst, VReg src, uint8_t src_group,
                                Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  if (src_group > 1u) throw std::logic_error("vpu_pack_stride2: src_group must be 0 or 1");
  VpuSlot v{};
  v.op = VpuOp::Pack; v.dtype = dt;
  v.dst = dst.idx; v.src_a = src.idx; v.src_b = src_group;
  v.pred = pred;
  return v;
}

// VPU `unpack.bf16 source_group=<0|1> element_stride=2 group_half=<0|1> unpack_lane=<0|1> Vdst, Vsrc`.
// Exact verified B encoding: half0 = 0x00, half1 = 0x0d.
inline VpuSlot vpu_unpack_bf16_stride2(VReg dst, VReg src, uint8_t half,
                                       Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  if (half > 1u) throw std::logic_error("vpu_unpack_bf16_stride2: half must be 0 or 1");
  VpuSlot v{};
  v.op = VpuOp::Unpack; v.dtype = OpType::BF16;
  v.dst = dst.idx; v.src_a = src.idx;
  v.src_b = (half == 0u) ? 0x00u : 0x0du;
  v.pred = pred;
  return v;
}

// VPU `mov_dg all sdg0..sdg3 weg0..weg3 Vdst, Vsrc, mask32`.
inline VpuSlot vpu_mov_dg_all(VReg dst, VReg src,
                              uint8_t sdg0, uint8_t sdg1, uint8_t sdg2, uint8_t sdg3,
                              uint8_t weg0, uint8_t weg1, uint8_t weg2, uint8_t weg3,
                              uint32_t lane_mask = 0xffffffffu,
                              uint16_t mode_sw = vpu_sw::kMovDgAll,
                              Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  VpuSlot v{};
  v.op = VpuOp::MovDg; v.dtype = OpType::F32;
  v.dst = dst.idx; v.src_a = src.idx;
  v.src_b = static_cast<uint8_t>((sdg0 & 3u) | ((sdg1 & 3u) << 2u) |
                                 ((sdg2 & 3u) << 4u) | ((sdg3 & 3u) << 6u));
  v.src_c = static_cast<uint8_t>((weg0 & 3u) | ((weg1 & 3u) << 2u) |
                                 ((weg2 & 3u) << 4u) | ((weg3 & 3u) << 6u));
  v.switches = mode_sw;
  v.has_imm = true;
  v.imm = lane_mask;
  v.pred = pred;
  return v;
}

// VPU `mov_dg src=<s> dst=<d> wr_lg=<0|1> wr_ug=<0|1> Vdst, Vsrc, mask32`.
inline VpuSlot vpu_mov_dg_single(VReg dst, VReg src, uint8_t src_dg, uint8_t dst_dg,
                                 bool wr_lg, bool wr_ug,
                                 uint32_t lane_mask = 0xffffffffu,
                                 Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  VpuSlot v{};
  v.op = VpuOp::MovDg; v.dtype = OpType::F32;
  v.dst = dst.idx; v.src_a = src.idx;
  v.src_b = static_cast<uint8_t>((src_dg & 3u) | ((dst_dg & 3u) << 2u) |
                                 ((wr_lg ? 1u : 0u) << 4u) | ((wr_ug ? 1u : 0u) << 5u));
  v.switches = vpu_sw::kMovDgSingle;
  v.has_imm = true;
  v.imm = lane_mask;
  v.pred = pred;
  return v;
}

// VPU `mov_g g_en=<2b> dg_en=<4b> Vdst, Vsrc, mask32`.
inline VpuSlot vpu_mov_g(VReg dst, VReg src, uint8_t g_en, uint8_t dg_en,
                         uint32_t lane_mask = 0xffffffffu,
                         Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  VpuSlot v{};
  v.op = VpuOp::MovG; v.dtype = OpType::F32;
  v.dst = dst.idx; v.src_a = src.idx;
  v.src_b = static_cast<uint8_t>((g_en & 3u) | ((dg_en & 0xfu) << 2u));
  v.has_imm = true;
  v.imm = lane_mask;
  v.pred = pred;
  return v;
}

// VPU `shuffle.f32 Vdst, Vsrc, Vidx`.
inline VpuSlot vpu_shuffle_f32(VReg dst, VReg src, VReg idx_vec,
                               Pred pred = Pred::always()) {
  check_v(dst); check_v(src); check_v(idx_vec);
  VpuSlot v{};
  v.op = VpuOp::Shuffle; v.dtype = OpType::F32;
  v.dst = dst.idx; v.src_a = src.idx; v.src_b = idx_vec.idx;
  v.pred = pred;
  return v;
}

// --- LOAD Builders ---
inline LoadSlot ld_event_vpu(uint32_t mask = 0xffu) {
  LoadSlot l{};
  l.op = LoadOp::Event; l.src_a = enc::kVecImm; l.dst = 0u;
  l.sw_hi = 0x01u; l.has_imm = true; l.imm = mask;
  return l;
}

inline LoadSlot ld_mmio(SReg dst, uint32_t mmio_addr, Pred pred = Pred::always()) {
  check_s(dst, false);
  LoadSlot l{};
  l.op = LoadOp::LdL;
  l.src_a = enc::kVecImm;
  l.dst = static_cast<uint8_t>(enc::kVecSrfBase + dst.idx);
  l.sw_lo = 0x001u;  // mmio bit
  l.pred = pred;
  l.has_imm = true;
  l.imm = mmio_addr;
  return l;
}

inline LoadSlot ld_g(SReg dst, AdReg ad, Pred pred = Pred::always()) {
  check_s(dst, false); check_ad(ad);
  LoadSlot l{};
  l.op = LoadOp::LdG;
  l.src_a = static_cast<uint8_t>(enc::kVecAdBase + ad.idx);
  l.dst = static_cast<uint8_t>(enc::kVecSrfBase + dst.idx);
  l.pred = pred;
  return l;
}

inline LoadSlot ld_tnsr(VReg dst, uint32_t tid, IReg coord, uint8_t flags = ld_sw::kNone,
                        Pred pred = Pred::always()) {
  check_v(dst); check_tid(tid); check_i(coord);
  LoadSlot l{};
  l.op = LoadOp::LdTnsr;
  l.src_a = static_cast<uint8_t>(enc::kVecIrfBase + coord.idx);
  l.dst = dst.idx;
  l.sw_lo = static_cast<uint16_t>(tid);
  l.sw_hi = flags;
  l.pred = pred;
  return l;
}

inline LoadSlot ld_l_v_imm(VReg dst, uint32_t vlm_byte_off, Pred pred = Pred::always()) {
  check_v(dst);
  LoadSlot l{};
  l.op = LoadOp::LdLV;
  l.dst = dst.idx;
  l.pred = pred;
  if (vlm_byte_off == 0u) {
    l.src_a = enc::kVecZero;
  } else {
    l.src_a = enc::kVecImm;
    l.has_imm = true;
    l.imm = vlm_byte_off;
  }
  return l;
}

inline LoadSlot ld_gen_addr(AdReg dst, uint32_t tid, IReg coord,
                            Pred pred = Pred::always()) {
  check_ad(dst); check_tid(tid); check_i(coord);
  LoadSlot l{};
  l.op = LoadOp::GenAddr;
  l.src_a = static_cast<uint8_t>(enc::kVecIrfBase + coord.idx);
  l.dst = static_cast<uint8_t>(enc::kVecAdBase + dst.idx);
  l.sw_lo = static_cast<uint16_t>(tid);
  l.pred = pred;
  return l;
}

inline LoadSlot ld_set_indx(IReg dst, uint8_t mask, SReg src,
                            Pred pred = Pred::always()) {
  check_i(dst); check_mask(mask); check_s(src);
  LoadSlot l{};
  l.op = LoadOp::SetIndx;
  l.src_a = static_cast<uint8_t>(enc::kVecSrfBase + src.idx);
  l.dst = static_cast<uint8_t>(enc::kVecIrfBase + dst.idx);
  l.sw_lo = static_cast<uint16_t>(mask << 2u);
  l.pred = pred;
  return l;
}

inline LoadSlot ld_set_indx_imm(IReg dst, uint8_t mask, uint32_t imm,
                                Pred pred = Pred::always()) {
  check_i(dst); check_mask(mask);
  LoadSlot l{};
  l.op = LoadOp::SetIndx;
  l.dst = static_cast<uint8_t>(enc::kVecIrfBase + dst.idx);
  l.sw_lo = static_cast<uint16_t>(mask << 2u);
  l.pred = pred;
  if (imm == 0u) {
    l.src_a = enc::kVecZero;
  } else {
    l.src_a = enc::kVecImm;
    l.has_imm = true;
    l.imm = imm;
  }
  return l;
}

inline LoadSlot ld_mov_vs(OpType dt, VReg dst, SReg src, Pred pred = Pred::always()) {
  check_v(dst); check_s(src);
  LoadSlot l{};
  l.op = LoadOp::Mov;
  l.src_a = static_cast<uint8_t>(enc::kVecSrfBase + src.idx);
  l.dst = dst.idx;
  l.sw_lo = static_cast<uint16_t>(static_cast<uint16_t>(dt) << 4u);
  l.pred = pred;
  return l;
}

inline LoadSlot ld_mov_vi(OpType dt, VReg dst, uint32_t imm, Pred pred = Pred::always()) {
  check_v(dst);
  LoadSlot l{};
  l.op = LoadOp::Mov;
  l.dst = dst.idx;
  l.sw_lo = static_cast<uint16_t>(static_cast<uint16_t>(dt) << 4u);
  l.pred = pred;
  if (imm == 0u) {
    l.src_a = enc::kVecZero;
  } else {
    l.src_a = enc::kVecImm;
    l.has_imm = true;
    l.imm = imm;
  }
  return l;
}

inline LoadSlot ld_mov_vv(VReg dst, VReg src, Pred pred = Pred::always()) {
  check_v(dst); check_v(src);
  LoadSlot l{};
  l.op = LoadOp::Mov; l.src_a = src.idx; l.dst = dst.idx; l.pred = pred;
  return l;
}

inline LoadSlot ld_mov_irf(IReg dst, IReg src, uint8_t mask = 0x1fu,
                           Pred pred = Pred::always()) {
  check_i(dst); check_i(src); check_mask(mask);
  LoadSlot l{};
  l.op = LoadOp::Mov;
  l.src_a = static_cast<uint8_t>(enc::kVecIrfBase + src.idx);
  l.dst = static_cast<uint8_t>(enc::kVecIrfBase + dst.idx);
  l.sw_lo = static_cast<uint16_t>(mask << 2u);
  l.pred = pred;
  return l;
}

inline LoadSlot ld_mov_st_partial_reg(SReg src, Pred pred = Pred::always()) {
  check_s(src);
  LoadSlot l{};
  l.op = LoadOp::Mov;
  l.src_a = static_cast<uint8_t>(enc::kVecSrfBase + src.idx);
  l.dst = 0x00u;
  l.sw_lo = 0x04cu;
  l.sw_hi = 0x01u;
  l.pred = pred;
  return l;
}

// --- STORE Builders ---
inline StoreSlot st_cache_flush() {
  StoreSlot s{};
  s.op = StoreOp::CacheFlush;
  return s;
}

inline StoreSlot st_cache_invalidate_lu() {
  StoreSlot s{};
  s.op = StoreOp::CacheInvalidate;
  s.sw_hi = 0x0004u;
  return s;
}

inline StoreSlot st_mmio(uint32_t mmio_addr, SReg src, Pred pred = Pred::always()) {
  check_s(src, false);
  StoreSlot s{};
  s.op = StoreOp::StL;
  s.src_a = enc::kVecImm;
  s.sw_lo = 0x01u;  // mmio bit
  s.src_b = static_cast<uint8_t>(enc::kVecSrfBase + src.idx);
  s.pred = pred;
  s.has_imm = true;
  s.imm = mmio_addr;
  return s;
}

inline StoreSlot st_tnsr(uint32_t tid, IReg coord, VReg src,
                         uint16_t flags = st_sw::kNone,
                         Pred pred = Pred::always()) {
  check_tid(tid); check_i(coord); check_v(src);
  StoreSlot s{};
  s.op = StoreOp::StTnsr;
  s.src_a = static_cast<uint8_t>(enc::kVecIrfBase + coord.idx);
  s.sw_lo = static_cast<uint8_t>(tid);
  s.src_b = src.idx;
  s.sw_hi = flags;
  s.pred = pred;
  return s;
}

inline StoreSlot st_l_v_imm(uint32_t vlm_byte_off, VReg src,
                            Pred pred = Pred::always()) {
  check_v(src);
  StoreSlot s{};
  s.op = StoreOp::StLV;
  s.src_b = src.idx;
  s.pred = pred;
  if (vlm_byte_off == 0u) {
    s.src_a = enc::kVecZero;
  } else {
    s.src_a = enc::kVecImm;
    s.has_imm = true;
    s.imm = vlm_byte_off;
  }
  return s;
}

inline StoreSlot st_g(AdReg ad, SReg src, Pred pred = Pred::always()) {
  check_ad(ad); check_s(src);
  StoreSlot s{};
  s.op = StoreOp::StG;
  s.src_a = static_cast<uint8_t>(enc::kVecAdBase + ad.idx);
  s.src_b = static_cast<uint8_t>(enc::kVecSrfBase + src.idx);
  s.pred = pred;
  return s;
}

inline StoreSlot st_gen_addr(AdReg dst, uint32_t tid, IReg coord,
                             Pred pred = Pred::always()) {
  check_ad(dst); check_tid(tid); check_i(coord);
  StoreSlot s{};
  s.op = StoreOp::GenAddr;
  s.src_a = static_cast<uint8_t>(enc::kVecIrfBase + coord.idx);
  s.sw_lo = static_cast<uint8_t>(tid);
  s.src_b = static_cast<uint8_t>(enc::kVecAdBase + dst.idx);
  s.pred = pred;
  return s;
}

inline StoreSlot st_set_indx(IReg dst, uint8_t mask, SReg src,
                             Pred pred = Pred::always()) {
  check_i(dst); check_mask(mask); check_s(src);
  StoreSlot s{};
  s.op = StoreOp::SetIndx;
  s.src_a = static_cast<uint8_t>(enc::kVecSrfBase + src.idx);
  s.sw_lo = static_cast<uint8_t>(mask << 2u);
  s.src_b = static_cast<uint8_t>(enc::kVecIrfBase + dst.idx);
  s.pred = pred;
  return s;
}

inline StoreSlot st_set_indx_imm(IReg dst, uint8_t mask, uint32_t imm,
                                 Pred pred = Pred::always()) {
  check_i(dst); check_mask(mask);
  StoreSlot s{};
  s.op = StoreOp::SetIndx;
  s.sw_lo = static_cast<uint8_t>(mask << 2u);
  s.src_b = static_cast<uint8_t>(enc::kVecIrfBase + dst.idx);
  s.pred = pred;
  if (imm == 0u) {
    s.src_a = enc::kVecZero;
  } else {
    s.src_a = enc::kVecImm;
    s.has_imm = true;
    s.imm = imm;
  }
  return s;
}

}  // namespace make

}  // namespace g2m::ops::vliw
