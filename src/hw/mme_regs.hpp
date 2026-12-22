// SPDX-License-Identifier: Apache-2.0
// Gaudi2 MME hardware descriptor register block (0xB008 .. 0xB2DC = 728 B).
// Ported from GaudiRT (Apache-2.0) src/hw/mme_regs.hpp into g2m::hw.
// Kept 100% pure host C++20: ZERO SynapseAI / SCAL / hl-thunk headers so the
// descriptor synthesizer (src/direct_mme_synth.cpp) builds and unit-tests
// without a Gaudi2 device or vendor SDK.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace g2m::hw {

// =============================================================================
// Gaudi2 MME Hardware Descriptor Block (LBW registers 0xB008 .. 0xB2DC = 728 B)
// =============================================================================
// Verified against Gaudi2 silicon and register map (182 DWORDs / 91 QWORDs).
// Every hardware control field is named explicitly with compile-time layout
// assertions (zero unexplained magic constants in direct_mme_synth.cpp).

enum class MmeHwDType : uint8_t {
  FP16    = 8,
  BF16    = 9,
  FP32    = 10,
  FP8_143 = 12,
  FP8_152 = 13,
};

// AXI RMW reduction data type codes (axi_user_data.first bits [4:1]).
// Gaudi2 hardware supports AXI RMW reduction on BF16, FP32, FP16, and FP8_152.
enum class MmeReductionDType : uint8_t {
  BF16    = 6,
  FP32    = 7,
  FP16    = 8,
  FP8_152 = 9,
};

enum class MmeReductionOp : uint8_t {
  Add  = 0,
  Sub  = 1,
  Min  = 2,
  Max  = 3,
  Min0 = 4,
  None = 5,
};

enum class MmeReductionRm : uint8_t {
  RoundNearestEven = 0,
  RoundZero        = 1,
  RoundUp          = 2,
  RoundDown        = 3,
};

// Pure-host element type tag for the MME descriptor synthesizer. Mirrors the
// subset of g2m::DType supported by the MME without pulling in g2m/runtime.hpp
// (which includes <synapse_api.h>).
enum class MmeDType : uint8_t {
  FP32    = 0,
  BF16    = 1,
  FP16    = 2,
  FP8_143 = 3,
  FP8_152 = 4,
};

// Loop bitmask values for MME AGU loop skipping & SB repeat masks.
//   bit 0 (0x01): conv.dim[0]  (M tile loop)
//   bit 1 (0x02): conv.dim[1]  (N tile loop)
//   bit 2 (0x04): conv.dim[2]
//   bit 3 (0x08): conv.dim[3]
//   bit 4 (0x10): spatial loop
//   bit 5 (0x20): outer_loop   (Batch loop)
enum MmeLoopMask : uint8_t {
  kLoopNone    = 0x00u,
  kLoopConv0   = 0x01u,
  kLoopConv1   = 0x02u,
  kLoopConv2   = 0x04u,
  kLoopConv3   = 0x08u,
  kLoopSpatial = 0x10u,
  kLoopOuter   = 0x20u,
};

constexpr uint32_t kMmeUnusedDim = 5u;

#pragma pack(push, 1)

struct MmeBaseAddr {
  uint64_t cout1;  // 0xB008
  uint64_t cout0;  // 0xB010
  uint64_t a;      // 0xB018
  uint64_t b;      // 0xB020
};
static_assert(sizeof(MmeBaseAddr) == 32);

struct MmeBrainUnit {
  union {
    struct {
      uint8_t loop_mask : 6;
      uint8_t master_en : 1;
      uint8_t slave_en  : 1;
    };
    uint8_t raw;
  };
};
static_assert(sizeof(MmeBrainUnit) == 1);

struct MmeBrains {
  MmeBrainUnit agu_a;     // +0x00 (0xB028 byte 0)
  MmeBrainUnit agu_b;     // +0x01 (0xB028 byte 1)
  MmeBrainUnit agu_out0;  // +0x02 (0xB028 byte 2)
  MmeBrainUnit agu_out1;  // +0x03 (0xB028 byte 3)
  MmeBrainUnit eu;        // +0x04 (0xB02C byte 0)
  MmeBrainUnit ap;        // +0x05 (0xB02C byte 1)
  union {                 // +0x06 (0xB02C byte 2)
    struct {
      uint8_t dec_en        : 1;
      uint8_t shuffle_a     : 2;
      uint8_t bgemm         : 1;
      uint8_t clip_fp_eu    : 1;
      uint8_t clip_fp_ap    : 1;
      uint8_t sb_a_cache_en : 1;
      uint8_t sb_b_cache_en : 1;
    };
    uint8_t flags0;
  };
  union {                 // +0x07 (0xB02C byte 3)
    struct {
      uint8_t rounding_mode : 3;
      uint8_t relu_en       : 1;
      uint8_t no_roll_up    : 1;
      uint8_t null_desc     : 1;
      uint8_t reserved_hi   : 2;
    };
    uint8_t flags1;
  };
};
static_assert(sizeof(MmeBrains) == 8);

struct MmeHeader {
  union {
    struct {
      uint32_t trans_a       : 1;  // bit 0
      uint32_t trans_b       : 1;  // bit 1
      uint32_t advance_a     : 1;  // bit 2
      uint32_t advance_b     : 1;  // bit 3
      uint32_t advance_c     : 1;  // bit 4
      uint32_t lower_a       : 1;  // bit 5
      uint32_t lower_b       : 1;  // bit 6
      uint32_t accum_en      : 1;  // bit 7: retain EU FP32 accumulators from prior act
      uint32_t roll_accum    : 3;  // bits 10:8: accumulator bank ring step
      uint32_t agu_reads_a   : 5;  // bits 15:11: 5-bit SB mask read by operand A
      uint32_t agu_reads_b   : 5;  // bits 20:16: 5-bit SB mask read by operand B
      uint32_t double_accums : 1;  // bit 21: 1 => 4 full-size banks (GEMM), 0 => 8 half banks (2x BGEMM)
      uint32_t store_en0     : 1;  // bit 22: enable COUT0 writeback
      uint32_t store_en1     : 1;  // bit 23: enable COUT1 writeback
      uint32_t data_type_in  : 4;  // bits 27:24
      uint32_t data_type_out : 4;  // bits 31:28
    };
    uint32_t dw0;
  };
  union {
    struct {
      uint32_t swap_base_and_offset_a   : 1;  // bit 0
      uint32_t swap_base_and_offset_b   : 1;  // bit 1
      uint32_t swap_base_and_offset_out : 1;  // bit 2
      uint32_t reserved_b3_7            : 5;  // bits 7:3
      uint32_t store_color_set0         : 1;  // bit 8
      uint32_t store_color_set1         : 1;  // bit 9
      uint32_t hx2                      : 1;  // bit 10: 1w4h height-x2 output mode
      uint32_t reserved_b11_15          : 5;  // bits 15:11
      uint32_t partial_height_loop_a    : 6;  // bits 21:16
      uint32_t te_bypass_a              : 1;  // bit 22
      uint32_t te_bypass_b              : 1;  // bit 23
      uint32_t partial_height_loop_b    : 6;  // bits 29:24
      uint32_t reserved_b30_31          : 2;  // bits 31:30
    };
    uint32_t dw1;
  };
};
static_assert(sizeof(MmeHeader) == 8);

// Per-EU-half 5-SB crossbar routing control (0xB038 master, 0xB03C slave).
struct MmeEuCtrl {
  union {
    struct {
      uint32_t sb0_en   : 1;  // bit 0
      uint32_t sb1_en   : 1;  // bit 1
      uint32_t sb2_en   : 1;  // bit 2
      uint32_t sb3_en   : 1;  // bit 3
      uint32_t sb4_en   : 1;  // bit 4
      uint32_t in0_en   : 1;  // bit 5: inter-half crossbar import channel 0
      uint32_t in1_en   : 1;  // bit 6: inter-half crossbar import channel 1
      uint32_t sb0_sel  : 3;  // bits 9:7
      uint32_t sb1_sel  : 3;  // bits 12:10
      uint32_t sb2_sel  : 3;  // bits 15:13
      uint32_t sb3_sel  : 3;  // bits 18:16
      uint32_t sb4_sel  : 3;  // bits 21:19
      uint32_t in0_sel  : 3;  // bits 24:22
      uint32_t in1_sel  : 3;  // bits 27:25
      uint32_t sb0_out  : 1;  // bit 28: export SB0 to peer EU half
      uint32_t sb1_out  : 1;  // bit 29: export SB1/SB2 to peer EU half
      uint32_t sb2_out  : 1;  // bit 30: export SB3 to peer EU half
      uint32_t reserved : 1;  // bit 31
    };
    uint32_t raw;
  };
};
static_assert(sizeof(MmeEuCtrl) == 4);

constexpr uint32_t pack_eu_ctrl(uint8_t sb_en_mask,
                                bool in0_en, bool in1_en,
                                uint8_t sb0_sel, uint8_t sb1_sel,
                                uint8_t sb2_sel, uint8_t sb3_sel,
                                uint8_t sb4_sel,
                                uint8_t in0_sel, uint8_t in1_sel,
                                bool sb0_out, bool sb1_out, bool sb2_out) {
  return (static_cast<uint32_t>(sb_en_mask & 0x1Fu)) |
         (static_cast<uint32_t>(in0_en ? 1u : 0u) << 5) |
         (static_cast<uint32_t>(in1_en ? 1u : 0u) << 6) |
         (static_cast<uint32_t>(sb0_sel & 0x7u) << 7) |
         (static_cast<uint32_t>(sb1_sel & 0x7u) << 10) |
         (static_cast<uint32_t>(sb2_sel & 0x7u) << 13) |
         (static_cast<uint32_t>(sb3_sel & 0x7u) << 16) |
         (static_cast<uint32_t>(sb4_sel & 0x7u) << 19) |
         (static_cast<uint32_t>(in0_sel & 0x7u) << 22) |
         (static_cast<uint32_t>(in1_sel & 0x7u) << 25) |
         (static_cast<uint32_t>(sb0_out ? 1u : 0u) << 28) |
         (static_cast<uint32_t>(sb1_out ? 1u : 0u) << 29) |
         (static_cast<uint32_t>(sb2_out ? 1u : 0u) << 30);
}

// Verified Gaudi2 crossbar encodings for all 3 native systolic geometries:
//   - 2w2h: A uses SB{0,4} local, B uses SB{2,3} shared across Master <-> Slave
//   - 4w1h: A uses SB{0} shared across Master <-> Slave, B uses SB{2,3,4,1} local
//   - 1w4h: A uses SB{2,4,3,1} local, B uses SB{0} shared across Master <-> Slave
constexpr uint32_t kEuCtrl2w2hMaster =
    pack_eu_ctrl(0x1Du, true, true,  0, 0, 4, 5, 1,  6, 7,  false, true, true);
constexpr uint32_t kEuCtrl2w2hSlave =
    pack_eu_ctrl(0x1Du, true, true,  0, 0, 6, 7, 1,  4, 5,  false, true, true);

constexpr uint32_t kEuCtrl4w1hMaster =
    pack_eu_ctrl(0x1Fu, true, false, 0, 7, 4, 5, 6,  1, 0,  true, false, false);
constexpr uint32_t kEuCtrl4w1hSlave =
    pack_eu_ctrl(0x1Fu, true, false, 1, 7, 4, 5, 6,  0, 0,  true, false, false);

constexpr uint32_t kEuCtrl1w4hMaster =
    pack_eu_ctrl(0x1Fu, true, false, 4, 3, 0, 2, 1,  5, 0,  true, false, false);
constexpr uint32_t kEuCtrl1w4hSlave =
    pack_eu_ctrl(0x1Fu, true, false, 5, 3, 0, 2, 1,  4, 0,  true, false, false);

static_assert(kEuCtrl2w2hMaster == 0x6F8D807Du);
static_assert(kEuCtrl2w2hSlave  == 0x6B0FC07Du);
static_assert(kEuCtrl4w1hMaster == 0x10759C3Fu);
static_assert(kEuCtrl4w1hSlave  == 0x10359CBFu);
static_assert(kEuCtrl1w4hMaster == 0x114A0E3Fu);
static_assert(kEuCtrl1w4hSlave  == 0x110A0EBFu);

// Independent-half BGEMM crossbar (both 2x and 4x BGEMM):
//   A uses SB{0,4} local, B uses SB{2,3} local, zero inter-half crossbar sharing.
constexpr uint32_t kEuCtrlBgemm =
    pack_eu_ctrl(0x1Du, false, false,  0, 0, 4, 5, 1,  0, 0,  false, false, false);
static_assert(kEuCtrlBgemm == 0x000D801Du);

struct MmeCtrl {
  MmeEuCtrl eus[2];  // [0]=master (0xB038), [1]=slave (0xB03C)
};
static_assert(sizeof(MmeCtrl) == 8);

struct MmeTensorDesc {
  uint32_t valid_elements[5];
  uint32_t loop_stride[5];
  uint32_t roi_size[4];
  uint32_t spatial_strides[4];
  uint32_t start_offset[4];
};
static_assert(sizeof(MmeTensorDesc) == 88);

struct MmeSyncObjectVal {
  union {
    struct {
      uint32_t value    : 15;
      uint32_t reserved : 15;
      uint32_t perf_en  : 1;
      uint32_t op       : 1;  // 1 => ADD, 0 => SET
    };
    uint32_t raw;
  };
};
static_assert(sizeof(MmeSyncObjectVal) == 4);

struct MmeSyncObject {
  union {
    struct {
      uint32_t signal_mask0        : 6;   // bits 5:0
      uint32_t signal_en0          : 1;   // bit 6
      uint32_t reserved0           : 1;   // bit 7
      uint32_t signal_mask1        : 6;   // bits 13:8
      uint32_t signal_en1          : 1;   // bit 14
      uint32_t master_wait_for_slv : 1;   // bit 15
      uint32_t slave_send_less2m   : 1;   // bit 16
      uint32_t slave_signal_en     : 1;   // bit 17
      uint32_t reserved1           : 14;  // bits 31:18
    };
    uint32_t ctrl;
  };
  uint32_t so0_addr;
  MmeSyncObjectVal so0_val;
  uint32_t so1_addr;
  MmeSyncObjectVal so1_val;
};
static_assert(sizeof(MmeSyncObject) == 20);

struct MmeAguOffset {
  uint32_t roi_base_offset[5];
};
static_assert(sizeof(MmeAguOffset) == 20);

struct MmeAssocDim {
  union {
    struct {
      uint16_t dim_a    : 3;
      uint16_t dim_b    : 3;
      uint16_t dim_out  : 3;
      uint16_t reserved : 7;
    };
    uint16_t raw;
  };
};
static_assert(sizeof(MmeAssocDim) == 2);

constexpr MmeAssocDim make_assoc_dim(uint32_t dim_a, uint32_t dim_b,
                                     uint32_t dim_out) {
  MmeAssocDim d{};
  d.raw = static_cast<uint16_t>((dim_a & 0x7u) | ((dim_b & 0x7u) << 3) |
                                ((dim_out & 0x7u) << 6));
  return d;
}

struct MmeConvDesc {
  uint8_t kernel_size_minus_1[4];  // 0xB280
  MmeAssocDim associated_dims[4];  // 0xB284 .. 0xB28A
};
static_assert(sizeof(MmeConvDesc) == 12);

struct MmeOuterLoop {
  MmeAssocDim associated_dims;  // 0xB28C low 16 bits
  uint8_t size_minus_1;         // 0xB28E
  uint8_t reserved;             // 0xB28F
};
static_assert(sizeof(MmeOuterLoop) == 4);

struct MmeSbRepeat {
  uint8_t repeat_a_minus_1;  // 0xB294
  uint8_t repeat_b_minus_1;  // 0xB295
  union {
    struct {
      uint8_t repeat_a_mask : 6;
      uint8_t reserved_a    : 2;
    };
    uint8_t mask_a_raw;      // 0xB296
  };
  union {
    struct {
      uint8_t repeat_b_mask : 6;
      uint8_t reserved_b    : 2;
    };
    uint8_t mask_b_raw;      // 0xB297
  };
};
static_assert(sizeof(MmeSbRepeat) == 4);

struct MmeFp8Bias {
  union {
    struct {
      uint32_t a        : 4;
      uint32_t b        : 4;
      uint32_t out      : 5;
      uint32_t reserved : 19;
    };
    uint32_t raw;
  };
};
static_assert(sizeof(MmeFp8Bias) == 4);

struct MmeRateLimiter {
  uint8_t agu_a;
  uint8_t agu_b;
  uint8_t agu_out;
  uint8_t eu;
};
static_assert(sizeof(MmeRateLimiter) == 4);

struct MmeAxiUserData {
  union {
    struct {
      uint32_t first    : 10;
      uint32_t steady   : 10;
      uint32_t mask     : 6;
      uint32_t reserved : 6;
    };
    uint32_t raw;
  };
};
static_assert(sizeof(MmeAxiUserData) == 4);

constexpr uint16_t make_reduction_cmd(MmeReductionOp op, MmeReductionRm rm,
                                      MmeReductionDType dt) {
  const uint16_t en = (op != MmeReductionOp::None) ? 1u : 0u;
  const uint16_t op_u = static_cast<uint16_t>(op);
  return static_cast<uint16_t>(
      en |
      ((static_cast<uint16_t>(dt) & 0xFu) << 1) |
      ((op_u & 0x3u) << 5) |
      ((static_cast<uint16_t>(rm) & 0x3u) << 7) |
      (((op_u >> 2) & 0x1u) << 9));
}

struct MmeDescRegs {
  MmeBaseAddr    base_addr;          // +0x000 (0xB008)
  MmeBrains      brains;             // +0x020 (0xB028)
  MmeHeader      header;             // +0x028 (0xB030)
  MmeCtrl        ctrl;               // +0x030 (0xB038)
  MmeTensorDesc  tensor_a;           // +0x038 (0xB040)
  MmeTensorDesc  tensor_b;           // +0x090 (0xB098)
  MmeTensorDesc  tensor_cout;        // +0x0E8 (0xB0F0)
  MmeSyncObject  sync_object;        // +0x140 (0xB148)
  MmeAguOffset   agu_in[5][2];       // +0x154 (0xB15C): [sb_port][master=0/slave=1]
  uint32_t       spatial_size_a;     // +0x21C (0xB224)
  uint32_t       spatial_size_b;     // +0x220 (0xB228)
  MmeAguOffset   agu_cout[2][2];     // +0x224 (0xB22C): [cout_port][master=0/slave=1]
  uint32_t       spatial_size_cout;  // +0x274 (0xB27C)
  MmeConvDesc    conv;               // +0x278 (0xB280)
  MmeOuterLoop   outer_loop;         // +0x284 (0xB28C)
  uint32_t       num_iter_minus_1;   // +0x288 (0xB290)
  MmeSbRepeat    sb_repeat;          // +0x28C (0xB294)
  MmeFp8Bias     fp8_bias;           // +0x290 (0xB298)
  MmeRateLimiter rate_limiter;       // +0x294 (0xB29C)
  MmeAxiUserData axi_user_data;      // +0x298 (0xB2A0)
  uint32_t       perf_evt_in[2];     // +0x29C (0xB2A4): perfEvtIn[0..1]
  uint32_t       pcu[3];             // +0x2A4 (0xB2AC)
  uint32_t       power_loop;         // +0x2B0 (0xB2B8)
  uint32_t       tail_reserved[9];   // +0x2B4 .. +0x2D7 (0xB2BC .. 0xB2DC)
};

#pragma pack(pop)

// Compile-time hardware register map verification (zero silent ABI drift).
static_assert(std::is_trivially_copyable_v<MmeDescRegs>,
              "MmeDescRegs must be trivially copyable for raw descriptor memcpy");
static_assert(sizeof(MmeDescRegs) == 728u, "Gaudi2 MME descriptor must be 728 bytes");
static_assert(offsetof(MmeDescRegs, base_addr)         == 0x000u);
static_assert(offsetof(MmeDescRegs, brains)            == 0x020u);
static_assert(offsetof(MmeDescRegs, header)            == 0x028u);
static_assert(offsetof(MmeDescRegs, ctrl)              == 0x030u);
static_assert(offsetof(MmeDescRegs, tensor_a)          == 0x038u);
static_assert(offsetof(MmeDescRegs, tensor_b)          == 0x090u);
static_assert(offsetof(MmeDescRegs, tensor_cout)       == 0x0E8u);
static_assert(offsetof(MmeDescRegs, sync_object)       == 0x140u);
static_assert(offsetof(MmeDescRegs, agu_in)            == 0x154u);
static_assert(offsetof(MmeDescRegs, spatial_size_a)    == 0x21Cu);
static_assert(offsetof(MmeDescRegs, spatial_size_b)    == 0x220u);
static_assert(offsetof(MmeDescRegs, agu_cout)          == 0x224u);
static_assert(offsetof(MmeDescRegs, spatial_size_cout) == 0x274u);
static_assert(offsetof(MmeDescRegs, conv)              == 0x278u);
static_assert(offsetof(MmeDescRegs, outer_loop)        == 0x284u);
static_assert(offsetof(MmeDescRegs, num_iter_minus_1)  == 0x288u);
static_assert(offsetof(MmeDescRegs, sb_repeat)         == 0x28Cu);
static_assert(offsetof(MmeDescRegs, fp8_bias)          == 0x290u);
static_assert(offsetof(MmeDescRegs, rate_limiter)      == 0x294u);
static_assert(offsetof(MmeDescRegs, axi_user_data)     == 0x298u);
static_assert(offsetof(MmeDescRegs, perf_evt_in)       == 0x29Cu);
static_assert(offsetof(MmeDescRegs, pcu)               == 0x2A4u);
static_assert(offsetof(MmeDescRegs, power_loop)        == 0x2B0u);
static_assert(offsetof(MmeDescRegs, tail_reserved)     == 0x2B4u);

inline MmeHwDType to_mme_hw_dtype(MmeDType dt) {
  switch (dt) {
    case MmeDType::FP16:    return MmeHwDType::FP16;
    case MmeDType::BF16:    return MmeHwDType::BF16;
    case MmeDType::FP32:    return MmeHwDType::FP32;
    case MmeDType::FP8_143: return MmeHwDType::FP8_143;
    case MmeDType::FP8_152: return MmeHwDType::FP8_152;
  }
  throw std::invalid_argument("Unsupported Gaudi2 MME data type");
}

inline MmeReductionDType to_mme_reduction_dtype(MmeDType dt) {
  switch (dt) {
    case MmeDType::BF16:    return MmeReductionDType::BF16;
    case MmeDType::FP32:    return MmeReductionDType::FP32;
    case MmeDType::FP16:    return MmeReductionDType::FP16;
    case MmeDType::FP8_152: return MmeReductionDType::FP8_152;
    default:
      throw std::invalid_argument(
          "Gaudi2 MME hardware accumulate (AXI RMW reduction) supports "
          "BF16, FP32, FP16, and FP8_152 output dtypes only");
  }
}

}  // namespace g2m::hw
