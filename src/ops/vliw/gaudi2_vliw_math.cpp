// SPDX-License-Identifier: Apache-2.0
#include "gaudi2_vliw_math.hpp"

#include <stdexcept>

namespace g2m::ops::vliw {

namespace {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2Hi = 6.9314575195e-01f;
constexpr float kLn2Lo = 1.4286067653e-06f;

// Exact mirror of tpc_exp7_neg_hi_lo_f32 (tpc_math_safe.h lines 406-423).
VId v_exp7_neg_hi_lo(VliwBlock& b, VId hi, VId lo) {
  VId x = b.v_add_f32(hi, lo);
  VId xc = b.v_max_f32_imm(x, -87.33654475f);
  VId ni = b.v_convert_f32_to_i32(b.v_mul_f32_imm(xc, kLog2e));
  VId nf = b.v_convert_i32_to_f32(ni);
  VId r = b.v_mac_f32_imm(hi, nf, -kLn2Hi);
  r = b.v_add_f32(r, lo);
  r = b.v_mac_f32_imm(r, nf, -kLn2Lo);

  VId m = b.v_const_fresh_f32(1.992423640e-04f);
  const float coeffs[7] = {
      1.394858002e-03f, 8.333248086e-03f, 4.166621715e-02f,
      1.666666716e-01f, 5.000000000e-01f, 1.000000000e+00f, 1.000000000e+00f};
  for (float c : coeffs) {
    m = b.v_mac_f32(b.v_const_fresh_f32(c), m, r);
  }
  VId res = b.v_add_i32(m, b.v_shl_i32_imm(ni, 23u));
  return b.v_sel_bi(VpuOp::SelLess, OpType::F32, x, float_to_u32(-87.33654475f),
                    b.v_const_f32(0.0f), res);
}

}  // namespace

// =============================================================================
// Hoisted 0-LUT Horizontal Reduction Shuffle Masks (emitted outside row loop)
// =============================================================================
ReduceMasks emit_reduce_masks_init(VliwProgram& p, VrfPool& pool, bool need_reduce) {
  ReduceMasks m{};
  m.lane_id = pool.alloc_pinned();
  p.v_read_lane_id_32(m.lane_id);
  if (!need_reduce) {
    m.has_reduce_masks = false;
    return m;
  }

  m.shuf1 = pool.alloc_pinned();
  m.shuf2 = pool.alloc_pinned();
  m.shuf4 = pool.alloc_pinned();
  m.has_reduce_masks = true;

  DReg d_tmp = pool.alloc_temp_pair();
  p.v_mov_vp_zero(VpReg{1});
  p.v_mov_vp_zero(VpReg{2});
  p.v_mov_vp_group_imm(VpReg{1}, 1u, 0xffffffffu);
  p.v_mov_vp_group_imm(VpReg{2}, 0u, 0x0000ffffu);
  p.v_mul_i32_d_imm(d_tmp, m.lane_id, 0x01010101u);

  // shuf1 (swap adjacent 1s)
  p.v_xor_u32_imm(m.shuf1, d_tmp.lo(), 0x01010101u);
  p.v_add_i32_imm(m.shuf1, m.shuf1, static_cast<int32_t>(0x80808080u));
  p.v_mov_g(m.shuf1, m.shuf1, 0x2u, 0x1u, 0xffffffffu);
  p.v_add_u32_imm(m.shuf1, m.shuf1, 0x20202020u, Pred::vp(VpReg{1}));
  p.v_mov_dg_all(m.shuf1, m.shuf1, 0, 0, 0, 0, 3, 3, 3, 3, 0xffffffffu);

  // shuf2 (swap pairs of 2s)
  p.v_and_u32_imm(m.shuf2, m.shuf1, 0xfefefefeu);
  p.v_xor_u32_imm(m.shuf2, m.shuf2, 0x02020202u);

  // shuf4 (swap quads of 4s)
  p.mov_vi(m.shuf4, 0x80808080u, OpType::I32);
  p.v_add_u32_imm(m.shuf4, m.shuf4, 0x04040404u, Pred::vp(VpReg{2}));
  p.v_mov_g(m.shuf4, m.shuf4, 0x2u, 0x1u, 0xffffffffu);
  p.v_add_u32_imm(m.shuf4, m.shuf4, 0x20202020u, Pred::vp(VpReg{1}));
  p.v_mov_dg_all(m.shuf4, m.shuf4, 0, 0, 0, 0, 3, 3, 3, 3, 0xffffffffu);

  pool.free_pair(d_tmp);
  return m;
}

VId v_reduce_nolut_add(VliwBlock& b, const ReduceMasks& m, VId src) {
  if (!m.has_reduce_masks) {
    throw std::logic_error("v_reduce_nolut_add: ReduceMasks not initialized for reduction");
  }
  VId v = b.v_add_f32(src, b.v_mov_dg_all(src, 1, 0, 3, 2, 3, 3, 3, 3));
  v = b.v_add_f32(v, b.v_mov_dg_all(v, 2, 3, 0, 1, 3, 3, 3, 3));
  v = b.v_add_f32(v, b.v_mov_g(v, 0x3u, 0xfu));
  v = b.v_add_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf1)));
  v = b.v_add_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf2)));
  v = b.v_add_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf4)));
  return v;
}

VId v_reduce_nolut_max(VliwBlock& b, const ReduceMasks& m, VId src) {
  if (!m.has_reduce_masks) {
    throw std::logic_error("v_reduce_nolut_max: ReduceMasks not initialized for reduction");
  }
  VId v = b.v_max_f32(src, b.v_mov_dg_all(src, 1, 0, 3, 2, 3, 3, 3, 3));
  v = b.v_max_f32(v, b.v_mov_dg_all(v, 2, 3, 0, 1, 3, 3, 3, 3));
  v = b.v_max_f32(v, b.v_mov_g(v, 0x3u, 0xfu));
  v = b.v_max_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf1)));
  v = b.v_max_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf2)));
  v = b.v_max_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf4)));
  return v;
}

VId v_reduce_nolut_min(VliwBlock& b, const ReduceMasks& m, VId src) {
  if (!m.has_reduce_masks) {
    throw std::logic_error("v_reduce_nolut_min: ReduceMasks not initialized for reduction");
  }
  VId v = b.v_min_f32(src, b.v_mov_dg_all(src, 1, 0, 3, 2, 3, 3, 3, 3));
  v = b.v_min_f32(v, b.v_mov_dg_all(v, 2, 3, 0, 1, 3, 3, 3, 3));
  v = b.v_min_f32(v, b.v_mov_g(v, 0x3u, 0xfu));
  v = b.v_min_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf1)));
  v = b.v_min_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf2)));
  v = b.v_min_f32(v, b.v_shuffle_f32(v, b.bind_vreg(m.shuf4)));
  return v;
}

// =============================================================================
// Exact 0-LUT Pure-VPU Single-Vector SSA Math Primitives
// =============================================================================

VId v_exp_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_exp_f32_safe (tpc_math_safe.h lines 13-25).
  VId xc = b.v_min_f32_imm(b.v_max_f32_imm(x, -87.33654475f), 88.37626266f);
  VId ni = b.v_convert_f32_to_i32(b.v_mul_f32_imm(xc, kLog2e));
  VId nf = b.v_convert_i32_to_f32(ni);
  VId r = b.v_mac_f32_imm(xc, nf, -kLn2Hi);
  r = b.v_mac_f32_imm(r, nf, -kLn2Lo);
  VId r2 = b.v_mul_f32(r, r);
  VId r4 = b.v_mul_f32(r2, r2);

  VId q0 = b.v_mac_f32_imm(b.v_const_fresh_f32(4.1667692363e-02f), r, 8.3728292957e-03f);
  q0 = b.v_mac_f32_imm(q0, r2, 1.3875052100e-03f);

  VId q1_hi = b.v_mac_f32_imm(b.v_const_fresh_f32(4.9999994040e-01f), r, 1.6666479409e-01f);
  VId q1 = b.v_mac_f32(b.v_add_f32_imm(r, 1.0f), r2, q1_hi);

  VId mant = b.v_mac_f32(q1, r4, q0);
  VId res = b.v_add_i32(mant, b.v_shl_i32_imm(ni, 23u));
  return b.v_sel_bi(VpuOp::SelLess, OpType::F32, x, float_to_u32(-87.33654475f),
                    b.v_const_f32(0.0f), res);
}

VId v_log_f32_safe(VliwBlock& b, VId x) {
  // Exact 0-LUT IEEE-754 natural logarithm (DAZ-immune subnormal handling via i32->f32
  // bit-cast trick, identical to v_rcp_f32_safe; handles +/-0, <0, +/-inf, NaN):
  // range-reduce mantissa to [sqrt(0.5), sqrt(2)], s = (m - 1) / (m + 1) (|s| <= 0.1716),
  // ln(m) = 2*s*(1 + s^2/3 + s^4/5 + s^6/7 + s^8/9).
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId c_one_i = b.v_const_u32(1u, OpType::I32);
  VId c_zero_i = b.v_const_u32(0u, OpType::I32);
  VId is_sub = b.v_sel_bi(VpuOp::SelLess, OpType::U32, xabs, 0x00800000u, c_one_i, c_zero_i);
  VId sub_safe = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0u, c_one_i, xabs);
  VId sub_f = b.v_convert_i32_to_f32(sub_safe);  // exact m * 2^149 (bypasses Gaudi2 DAZ)
  VId safe_pos = b.v_sel_bi(VpuOp::SelGrt, OpType::F32, x, 0u, x, b.v_const_f32(1.0f));
  VId safe_norm = b.v_sel_bi(VpuOp::SelEq, OpType::I32, is_sub, 1u, sub_f, safe_pos);
  VId adj = b.v_add_i32_imm(safe_norm, 0x004afb0d);
  VId e_raw = b.v_shr_u32_imm(adj, 23u);
  VId e_i = b.v_sub_i32_imm(e_raw, 127);
  VId m = b.v_sub_i32(safe_norm, b.v_shl_i32_imm(e_i, 23u));
  VId e_true = b.v_sel_bi(VpuOp::SelEq, OpType::I32, is_sub, 1u,
                          b.v_sub_i32_imm(e_i, 149), e_i);
  VId s = b.v_mul_f32(b.v_sub_f32_imm(m, 1.0f),
                      v_rcp_nonneg_f32(b, b.v_add_f32_imm(m, 1.0f)));
  VId s2 = b.v_mul_f32(s, s);
  VId p = b.v_const_fresh_f32(1.0f / 9.0f);
  p = b.v_mac_f32(b.v_const_fresh_f32(1.0f / 7.0f), p, s2);
  p = b.v_mac_f32(b.v_const_fresh_f32(1.0f / 5.0f), p, s2);
  p = b.v_mac_f32(b.v_const_fresh_f32(1.0f / 3.0f), p, s2);
  p = b.v_mac_f32(b.v_const_fresh_f32(1.0f), p, s2);
  VId ln_m = b.v_mul_f32(b.v_mul_f32_imm(s, 2.0f), p);
  VId ef = b.v_convert_i32_to_f32(e_true);
  VId res = b.v_mac_f32_imm(ln_m, ef, kLn2Lo);
  res = b.v_mac_f32_imm(res, ef, kLn2Hi);
  // Boundary semantics: +/-0 -> -inf, x < 0 (incl. -inf) -> qNaN, +inf -> +inf, NaN -> NaN.
  res = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0u,
                   b.v_const_u32(0xff800000u, OpType::F32), res);
  res = b.v_sel_bi(VpuOp::SelLess, OpType::F32, x, 0u,
                   b.v_const_u32(0x7fc00000u, OpType::F32), res);
  res = b.v_sel_bi(VpuOp::SelEq, OpType::U32, x, 0x7f800000u, x, res);
  res = b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, res);
  return res;
}

VId v_rcp_nonneg_f32(VliwBlock& b, VId x) {
  // Exact mirror of tpc_rcp_nonneg_f32 (tpc_math_safe.h lines 153-160).
  VId safe = b.v_sel_bi(VpuOp::SelGrt, OpType::F32, x, 0u, x, b.v_const_f32(1.0f));
  VId y = b.v_sub_i32(b.v_const_u32(0x7EF127EAu, OpType::I32), safe);
  for (int iter = 0; iter < 3; ++iter) {
    VId err = b.v_mac_f32(b.v_const_fresh_f32(1.0f), safe, y, /*neg=*/true);
    y = b.v_mac_f32(y, y, err);
  }
  return b.v_sel_bi(VpuOp::SelGrt, OpType::F32, x, 0u, y, b.v_const_f32(0.0f));
}

VId v_rcp_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_rcp_f32_safe (tpc_math_safe.h lines 167-212).
  VId sign = b.v_and_u32_imm(x, 0x80000000u);
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId c1 = b.v_const_u32(1u, OpType::I32);
  VId c0 = b.v_const_u32(0u, OpType::I32);

  VId is_sub = b.v_sel_bi(VpuOp::SelLess, OpType::U32, xabs, 0x00800000u, c1, c0);
  VId sub_safe = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0u, c1, xabs);
  VId sub_f = b.v_convert_i32_to_f32(sub_safe);
  VId norm_bits = b.v_sel_bi(VpuOp::SelLess, OpType::U32, xabs, 0x00800000u, sub_f, xabs);

  VId norm_eb = b.v_shr_u32_imm(norm_bits, 23u);
  VId true_e = b.v_sel_bi(VpuOp::SelEq, OpType::I32, is_sub, 1u,
                          b.v_sub_i32_imm(norm_eb, 276),
                          b.v_sub_i32_imm(norm_eb, 127));

  VId m = b.v_or_u32_imm(b.v_and_u32_imm(norm_bits, 0x007fffffu), 0x3f800000u);
  VId rm = b.v_sub_i32(b.v_const_u32(0x7EF127EAu, OpType::I32), m);
  for (int iter = 0; iter < 3; ++iter) {
    VId err = b.v_mac_f32(b.v_const_fresh_f32(1.0f), m, rm, /*neg=*/true);
    rm = b.v_mac_f32(rm, rm, err);
  }

  VId rm_eb = b.v_shr_u32_imm(rm, 23u);
  VId rm_mant = b.v_and_u32_imm(rm, 0x007fffffu);
  VId out_eb = b.v_sub_i32(rm_eb, true_e);

  VId sig = b.v_or_u32_imm(rm_mant, 0x00800000u);
  VId sub_sh1 = b.v_shr_u32_imm(
      b.v_add_i32(sig, b.v_and_u32_imm(b.v_shr_u32_imm(sig, 1u), 1u)), 1u);
  VId sub_sh2 = b.v_shr_u32_imm(
      b.v_add_i32_imm(b.v_add_i32(sig, b.v_and_u32_imm(b.v_shr_u32_imm(sig, 2u), 1u)), 1), 2u);

  VId sub_out = b.v_sel_bi(VpuOp::SelEq, OpType::I32, out_eb, 0u, sub_sh1, sub_sh2);
  sub_out = b.v_sel_bi(VpuOp::SelLess, OpType::I32, out_eb, static_cast<uint32_t>(-1), c0, sub_out);

  VId normal_out = b.v_or_u32(b.v_shl_i32_imm(out_eb, 23u), rm_mant);
  VId mag_out = b.v_sel_bi(VpuOp::SelLess, OpType::I32, out_eb, 1u, sub_out, normal_out);
  VId c_inf = b.v_const_u32(0x7f800000u, OpType::I32);
  mag_out = b.v_sel_bi(VpuOp::SelGeq, OpType::I32, out_eb, 255u, c_inf, mag_out);

  // IEEE special cases: +/-0 -> +/-Inf, +/-Inf -> +/-0, NaN -> NaN
  mag_out = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0u, c_inf, mag_out);
  mag_out = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0x7f800000u, c0, mag_out);
  VId signed_out = b.v_or_u32(sign, mag_out);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, signed_out);
}

VId v_rsqrt_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_rsqrt_f32_safe (tpc_math_safe.h lines 487-501).
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId c_one = b.v_const_f32(1.0f);
  VId t0 = b.v_sel_bi(VpuOp::SelEq, OpType::U32, x, 0x7f800000u, c_one, x);
  VId safe = b.v_sel_bi(VpuOp::SelGrt, OpType::F32, x, 0u, t0, c_one);

  VId y = b.v_sub_i32(b.v_const_u32(0x5f3759dfu, OpType::I32), b.v_shr_i32_imm(safe, 1u));
  VId nhx = b.v_mul_f32_imm(safe, -0.5f);
  for (int iter = 0; iter < 4; ++iter) {
    VId prod = b.v_mul_f32(nhx, y);
    VId step = b.v_mac_f32(b.v_const_fresh_f32(1.5f), prod, y);
    y = b.v_mul_f32(y, step);
  }

  y = b.v_sel_bi(VpuOp::SelEq, OpType::F32, x, 0u, b.v_const_u32(0x7f800000u, OpType::I32), y);
  y = b.v_sel_bi(VpuOp::SelEq, OpType::U32, x, 0x7f800000u, b.v_const_f32(0.0f), y);
  y = b.v_sel_bi(VpuOp::SelLess, OpType::F32, x, 0u, b.v_const_u32(0x7fc00000u, OpType::I32), y);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, y);
}

VId v_sqrt_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_sqrt_f32_safe (tpc_math_safe.h lines 504-512).
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId s = b.v_mul_f32(x, v_rsqrt_f32_safe(b, x));
  s = b.v_sel_bi(VpuOp::SelEq, OpType::F32, x, 0u, x, s);
  s = b.v_sel_bi(VpuOp::SelEq, OpType::U32, x, 0x7f800000u, x, s);
  s = b.v_sel_bi(VpuOp::SelLess, OpType::F32, x, 0u, b.v_const_u32(0x7fc00000u, OpType::I32), s);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, s);
}

VId v_sigmoid_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_sigmoid_f32_safe (tpc_math_safe.h lines 358-365).
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId neg_ax = b.v_xor_u32_imm(xabs, 0x80000000u);
  VId e = v_exp_f32_safe(b, neg_ax);
  VId inv = v_rcp_nonneg_f32(b, b.v_add_f32_imm(e, 1.0f));
  VId res = b.v_sel_bi(VpuOp::SelGeq, OpType::F32, x, 0u, inv, b.v_mul_f32(e, inv));
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, res);
}

VId v_silu_f32_safe(VliwBlock& b, VId x) {
  return b.v_mul_f32(x, v_sigmoid_f32_safe(b, x));
}

VId v_tanh_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_tanh_f32_safe (tpc_math_safe.h lines 371-392).
  VId sign = b.v_and_u32_imm(x, 0x80000000u);
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);

  VId u = b.v_mul_f32(xabs, xabs);
  VId p = b.v_const_fresh_f32(2.298947191e-03f);
  const float tc[5] = {
      -8.350013755e-03f, 2.177099697e-02f, -5.395955220e-02f,
      1.333330572e-01f, -3.333333433e-01f};
  for (float c : tc) {
    p = b.v_mac_f32(b.v_const_fresh_f32(c), p, u);
  }
  VId t_small = b.v_mac_f32(xabs, b.v_mul_f32(xabs, u), p);

  VId e = v_exp_f32_safe(b, b.v_mul_f32_imm(xabs, -2.0f));
  VId inv = v_rcp_nonneg_f32(b, b.v_add_f32_imm(e, 1.0f));
  VId t_large = b.v_mac_f32_imm(b.v_const_fresh_f32(1.0f), b.v_mul_f32(e, inv), -2.0f);

  VId mag = b.v_sel_bi(VpuOp::SelLess, OpType::F32, xabs, float_to_u32(0.625f), t_small, t_large);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, b.v_or_u32(sign, mag));
}

VId v_gelu_tanh_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_gelu_tanh_f32_safe (tpc_math_safe.h lines 396-402).
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId x2 = b.v_mul_f32(x, x);
  VId inner2 = b.v_mul_f32_imm(b.v_mac_f32(x, b.v_mul_f32_imm(x, 0.044715f), x2), 1.595769167f);
  VId g = b.v_mul_f32(x, v_sigmoid_f32_safe(b, inner2));
  g = b.v_sel_bi(VpuOp::SelLeq, OpType::F32, x, float_to_u32(-15.0f), b.v_const_f32(0.0f), g);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, g);
}

VId v_gelu_erf_f32_safe(VliwBlock& b, VId x) {
  // Exact mirror of tpc_gelu_erf_f32_safe (tpc_math_safe.h lines 428-484).
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);

  // [0, 1.25): g_pos_small = x * mac(0.5, 0.5 * z, P_erf(z^2))
  VId z = b.v_mul_f32_imm(x, 0.7071067811865475f);
  VId z2 = b.v_mul_f32(z, z);
  VId pe = b.v_const_fresh_f32(8.642171451e-05f);
  const float pe_c[6] = {
      -8.204489131e-04f, 5.206267349e-03f, -2.686143108e-02f,
      1.128373072e-01f, -3.761263490e-01f, 1.128379226e+00f};
  for (float c : pe_c) {
    pe = b.v_mac_f32(b.v_const_fresh_f32(c), pe, z2);
  }
  VId g_pos_small = b.v_mul_f32(x, b.v_mac_f32(b.v_const_fresh_f32(0.5f),
                                                b.v_mul_f32_imm(z, 0.5f), pe));

  // (-1.25, 0): g_neg_small = x * P_neg(|x| - 0.625)
  VId u = b.v_sub_f32_imm(xabs, 0.625f);
  VId pn = b.v_const_fresh_f32(2.182397475e-05f);
  const float pn_c[9] = {
      -3.146455565e-04f, -2.099265112e-05f, 3.194629448e-03f,
      -2.212235006e-03f, -2.229810134e-02f, 3.332887590e-02f,
      1.025502458e-01f, -3.281609714e-01f, 2.659855187e-01f};
  for (float c : pn_c) {
    pn = b.v_mac_f32(b.v_const_fresh_f32(c), pn, u);
  }
  VId g_small = b.v_sel_bi(VpuOp::SelGeq, OpType::F32, x, 0u, g_pos_small, b.v_mul_f32(x, pn));

  // |x| >= 1.25: Veltkamp-split exp(-|x|^2/2) * q(1 / (min(|x|, 13.5) + 2))
  VId ax_c = b.v_min_f32_imm(xabs, 13.5f);
  VId t = v_rcp_nonneg_f32(b, b.v_add_f32_imm(ax_c, 2.0f));
  VId q = b.v_const_fresh_f32(2.211819916e+02f);
  const float q_c[9] = {
      -2.786744385e+02f, 9.837424469e+01f, 9.145334244e+00f,
      -4.267615795e+00f, -3.426405668e+00f, -1.606377959e+00f,
      -3.986293077e-01f, -3.422186410e-06f, 3.989422917e-01f};
  for (float c : q_c) {
    q = b.v_mac_f32(b.v_const_fresh_f32(c), q, t);
  }
  VId xh = b.v_and_u32_imm(ax_c, 0xfffff000u);
  VId xl = b.v_sub_f32(ax_c, xh);
  VId lo = b.v_mul_f32_imm(b.v_mul_f32(xl, b.v_add_f32(ax_c, xh)), -0.5f);
  VId hi = b.v_mul_f32_imm(b.v_mul_f32(xh, xh), -0.5f);
  VId e = v_exp7_neg_hi_lo(b, hi, lo);
  VId vzero = b.v_const_f32(0.0f);
  VId corr = b.v_sel_bi(VpuOp::SelGeq, OpType::F32, xabs, float_to_u32(13.25f),
                        vzero, b.v_mul_f32(e, q));
  VId g_tail = b.v_sel_bi(VpuOp::SelGeq, OpType::F32, x, 0u,
                          b.v_sub_f32(x, corr), b.v_xor_u32_imm(corr, 0x80000000u));

  VId g = b.v_sel_bi(VpuOp::SelLess, OpType::F32, xabs, float_to_u32(1.25f), g_small, g_tail);
  g = b.v_sel_bi(VpuOp::SelLeq, OpType::F32, x, float_to_u32(-13.25f), vzero, g);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, g);
}

VId v_softplus_f32_safe(VliwBlock& b, VId x, float beta, float threshold) {
  // Exact mirror of tpc_softplus_f32_safe (tpc_math_safe.h lines 515-536).
  VId z = (beta == 1.0f) ? x : b.v_mul_f32_imm(x, beta);
  VId neg_az = b.v_xor_u32_imm(b.v_and_u32_imm(z, 0x7fffffffu), 0x80000000u);
  VId e = v_exp_f32_safe(b, neg_az);
  VId s = b.v_mul_f32(e, v_rcp_nonneg_f32(b, b.v_add_f32_imm(e, 2.0f)));
  VId s2 = b.v_mul_f32(s, s);

  VId p = b.v_const_fresh_f32(1.0f / 11.0f);
  const float cs[5] = {1.0f / 9.0f, 1.0f / 7.0f, 1.0f / 5.0f, 1.0f / 3.0f, 1.0f};
  for (float c : cs) {
    p = b.v_mac_f32(b.v_const_fresh_f32(c), p, s2);
  }
  VId log1p_e = b.v_mul_f32(b.v_mul_f32_imm(s, 2.0f), p);
  VId sp = b.v_add_f32(b.v_max_f32_imm(z, 0.0f), log1p_e);
  if (beta != 1.0f) {
    sp = b.v_mul_f32_imm(sp, 1.0f / beta);
  }
  return b.v_sel_bi(VpuOp::SelGrt, OpType::F32, z, float_to_u32(threshold), x, sp);
}

namespace {

VId v_sincos_f32_safe(VliwBlock& b, VId x, bool is_cos) {
  // 0-LUT pure-VPU sin/cos with 4-part Cody-Waite pi/2 reduction (5/5/6/23 sig bits):
  //   c0 =  25 / 16            (0x3fc80000)
  //   c1 =  17 / 2048          (0x3c080000)
  //   c2 = -37 / 8388608       (0xb6940000)
  //   c3 = -4.37113882867e-8   (0xb33bbd2e; sum - pi/2 = 1.8e-15)
  // Exact k*c0, k*c1, k*c2 up to |k| < 2^18 (|x| <= 411,774) and <= 2.7 ULP up to 1M.
  constexpr float kTwoOverPi = 0.63661977236758134308f;
  constexpr float kHalfPi0 = 1.5625f;
  constexpr float kHalfPi1 = 8.30078125e-03f;
  constexpr float kHalfPi2 = -4.41074371337890625e-06f;
  constexpr float kHalfPi3 = -4.3711388286737928865e-08f;

  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId xc = b.v_sel_bi(VpuOp::SelLess, OpType::U32, xabs, 0x7f800000u, x, b.v_const_f32(0.0f));

  VId k = b.v_convert_f32_to_i32(b.v_mul_f32_imm(xc, kTwoOverPi));
  VId kf = b.v_convert_i32_to_f32(k);
  VId r = b.v_mac_f32_imm(xc, kf, -kHalfPi0);
  r = b.v_mac_f32_imm(r, kf, -kHalfPi1);
  r = b.v_mac_f32_imm(r, kf, -kHalfPi2);
  r = b.v_mac_f32_imm(r, kf, -kHalfPi3);

  VId r2 = b.v_mul_f32(r, r);
  VId sp = b.v_mac_f32_imm(b.v_const_fresh_f32(8.3321608736e-3f), r2, -1.9515295891e-4f);
  sp = b.v_mac_f32(b.v_const_fresh_f32(-1.6666654611e-1f), sp, r2);
  VId sin_r = b.v_mac_f32(r, b.v_mul_f32(r, r2), sp);

  VId cp = b.v_mac_f32_imm(b.v_const_fresh_f32(-1.3887316255e-3f), r2, 2.4433157118e-5f);
  cp = b.v_mac_f32(b.v_const_fresh_f32(4.1666645683e-2f), cp, r2);
  cp = b.v_mac_f32(b.v_const_fresh_f32(-0.5f), cp, r2);
  VId cos_r = b.v_mac_f32(b.v_const_fresh_f32(1.0f), cp, r2);

  VId k_eff = is_cos ? b.v_add_i32_imm(k, 1) : k;
  VId q0 = b.v_and_u32_imm(k_eff, 1u);
  VId sign = b.v_shl_i32_imm(b.v_and_u32_imm(k_eff, 2u), 30u);
  VId mag = b.v_sel_bi(VpuOp::SelEq, OpType::I32, q0, 0u, sin_r, cos_r);
  VId out = b.v_xor_u32(mag, sign);

  if (!is_cos) {
    out = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0u, x, out);
  }
  out = b.v_sel_bi(VpuOp::SelEq, OpType::U32, xabs, 0x7f800000u,
                   b.v_const_u32(0x7fc00000u, OpType::F32), out);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, out);
}

}  // namespace

VId v_sin_f32_safe(VliwBlock& b, VId x) { return v_sincos_f32_safe(b, x, false); }
VId v_cos_f32_safe(VliwBlock& b, VId x) { return v_sincos_f32_safe(b, x, true); }

VId v_round_f32_to_e4m3(VliwBlock& b, VId x, float max_val) {
  // Exact mirror of tpc_round_f32_to_e4m3 (tpc_math_safe.h lines 218-230).
  VId sign = b.v_and_u32_imm(x, 0x80000000u);
  VId xabs = b.v_and_u32_imm(x, 0x7fffffffu);
  VId mag = b.v_min_f32_imm(xabs, max_val);

  VId lsb = b.v_and_u32_imm(b.v_shr_u32_imm(mag, 20u), 1u);
  VId norm = b.v_and_u32_imm(b.v_add_i32_imm(b.v_add_i32(mag, lsb), 0x7ffff), 0xfff00000u);
  VId sub = b.v_sub_f32_imm(b.v_add_f32_imm(mag, 16384.0f), 16384.0f);

  VId val = b.v_sel_bi(VpuOp::SelLess, OpType::F32, mag, float_to_u32(0.015625f), sub, norm);
  VId signed_val = b.v_or_u32(sign, val);
  signed_val = b.v_sel_bi(VpuOp::SelEq, OpType::F32, val, 0u, b.v_const_f32(0.0f), signed_val);
  return b.v_sel_bi(VpuOp::SelGrt, OpType::U32, xabs, 0x7f800000u, x, signed_val);
}

VPair v_fp8_unpack_to_f32(VliwBlock& b, VId raw_fp8) {
  // Exact 6-op linear F8 (E4M3) -> BF16 -> float128 sequence.
  VId bf = b.v_convert_f8_to_bf16(raw_fp8);
  VId up = b.v_unpack_bf16_stride2(bf, 0u);
  up = b.v_unpack_bf16_stride2(bf, 1u, up);
  VId lin = b.v_mov_dg_all(up, 0, 0, 1, 1, 3, 3, 3, 3, 0x33333333u, vpu_sw::kMovDgUnpack0);
  lin = b.v_mov_dg_all(up, 2, 2, 3, 3, 3, 3, 3, 3, 0xccccccccu, vpu_sw::kMovDgUnpack1, lin);
  return b.v_convert_bf16_to_f32_all(lin);
}

VId v_f32_pair_pack_to_fp8(VliwBlock& b, VId lo, VId hi) {
  // Single-rounding F32 -> E4M3 -> linear BF16 -> linear minifloat256 (0 double-rounding).
  VId rlo = b.v_convert_f32_to_bf16(v_round_f32_to_e4m3(b, lo, 240.0f));
  VId rhi = b.v_convert_f32_to_bf16(v_round_f32_to_e4m3(b, hi, 240.0f));

  VId p0 = b.v_pack_stride2(OpType::BF16, rlo, 0u);
  p0 = b.v_pack_stride2(OpType::BF16, rlo, 1u, p0);
  VId p1 = b.v_pack_stride2(OpType::BF16, rhi, 0u);
  p1 = b.v_pack_stride2(OpType::BF16, rhi, 1u, p1);

  VId b128 = b.v_mov_dg_all(p0, 1, 2, 3, 0, 2, 1, 0, 0, 0xffffffffu, vpu_sw::kMovDgAll, p0);
  b128 = b.v_mov_dg_single(b128, 3, 1, false, true, 0xffffffffu, b128);
  b128 = b.v_mov_dg_all(p1, 1, 3, 0, 2, 0, 0, 1, 1, 0xffffffffu, vpu_sw::kMovDgAll, b128);
  b128 = b.v_mov_dg_all(p1, 0, 2, 1, 3, 0, 0, 2, 2, 0xffffffffu, vpu_sw::kMovDgAll, b128);

  VId f8_raw = b.v_convert_bf16_to_f8(b128, /*clip_fp=*/true);
  VId vz = b.v_const_u32(0u, OpType::I32);
  VId pk = b.v_pack_stride2(OpType::F8_143, f8_raw, 0u);
  pk = b.v_pack_stride2(OpType::F8_143, f8_raw, 1u, pk);
  VId out = b.v_mov_dg_all(pk, 1, 2, 3, 0, 2, 1, 0, 0, 0xffffffffu, vpu_sw::kMovDgAll, pk);
  out = b.v_mov_dg_single(out, 3, 1, false, true, 0xffffffffu, out);
  out = b.v_mov_dg_all(vz, 1, 3, 0, 2, 0, 0, 1, 1, 0xffffffffu, vpu_sw::kMovDgAll, out);
  out = b.v_mov_dg_all(vz, 0, 2, 1, 3, 0, 0, 2, 2, 0xffffffffu, vpu_sw::kMovDgAll, out);
  return out;
}

VPair v_u8_unpack_to_f32(VliwBlock& b, VId raw_u8) {
  // Exact 0..255 byte unpack reusing the verified 8->16 unpack-linear shuffle + BF16 128+n trick.
  VId up = b.v_unpack_bf16_stride2(raw_u8, 0u);
  up = b.v_unpack_bf16_stride2(raw_u8, 1u, up);
  VId lin = b.v_mov_dg_all(up, 0, 0, 1, 1, 3, 3, 3, 3, 0x33333333u, vpu_sw::kMovDgUnpack0);
  lin = b.v_mov_dg_all(up, 2, 2, 3, 3, 3, 3, 3, 3, 0xccccccccu, vpu_sw::kMovDgUnpack1, lin);

  VId lo7_bf = b.v_or_u32_imm(b.v_and_u32_imm(lin, 0x007f007fu), 0x43004300u);
  VId hi1_bf = b.v_or_u32_imm(b.v_shr_u32_imm(b.v_and_u32_imm(lin, 0x00800080u), 7u), 0x43004300u);
  VPair lo7 = b.v_convert_bf16_to_f32_all(lo7_bf);
  VPair hi1 = b.v_convert_bf16_to_f32_all(hi1_bf);
  VId out_lo = b.v_mac_f32_imm(b.v_sub_f32_imm(lo7.lo, 128.0f),
                               b.v_sub_f32_imm(hi1.lo, 128.0f), 128.0f);
  VId out_hi = b.v_mac_f32_imm(b.v_sub_f32_imm(lo7.hi, 128.0f),
                               b.v_sub_f32_imm(hi1.hi, 128.0f), 128.0f);
  return VPair{out_lo, out_hi};
}

VId v_f32_pair_pack_to_u8(VliwBlock& b, VId lo, VId hi) {
  // Exact 0..255 linear byte pack reusing verified 16-bit & 8-bit stride-2 lane packers.
  VId ilo = b.v_convert_f32_to_i32(b.v_min_f32_imm(b.v_max_f32_imm(lo, 0.0f), 255.0f));
  VId ihi = b.v_convert_f32_to_i32(b.v_min_f32_imm(b.v_max_f32_imm(hi, 0.0f), 255.0f));

  VId p0 = b.v_pack_stride2(OpType::BF16, ilo, 0u);
  p0 = b.v_pack_stride2(OpType::BF16, ilo, 1u, p0);
  VId p1 = b.v_pack_stride2(OpType::BF16, ihi, 0u);
  p1 = b.v_pack_stride2(OpType::BF16, ihi, 1u, p1);

  VId u16_128 = b.v_mov_dg_all(p0, 1, 2, 3, 0, 2, 1, 0, 0, 0xffffffffu, vpu_sw::kMovDgAll, p0);
  u16_128 = b.v_mov_dg_single(u16_128, 3, 1, false, true, 0xffffffffu, u16_128);
  u16_128 = b.v_mov_dg_all(p1, 1, 3, 0, 2, 0, 0, 1, 1, 0xffffffffu, vpu_sw::kMovDgAll, u16_128);
  u16_128 = b.v_mov_dg_all(p1, 0, 2, 1, 3, 0, 0, 2, 2, 0xffffffffu, vpu_sw::kMovDgAll, u16_128);

  VId vz = b.v_const_u32(0u, OpType::I32);
  VId pk = b.v_pack_stride2(OpType::F8_143, u16_128, 0u);
  pk = b.v_pack_stride2(OpType::F8_143, u16_128, 1u, pk);
  VId out = b.v_mov_dg_all(pk, 1, 2, 3, 0, 2, 1, 0, 0, 0xffffffffu, vpu_sw::kMovDgAll, pk);
  out = b.v_mov_dg_single(out, 3, 1, false, true, 0xffffffffu, out);
  out = b.v_mov_dg_all(vz, 1, 3, 0, 2, 0, 0, 1, 1, 0xffffffffu, vpu_sw::kMovDgAll, out);
  out = b.v_mov_dg_all(vz, 0, 2, 1, 3, 0, 0, 2, 2, 0xffffffffu, vpu_sw::kMovDgAll, out);
  return out;
}

}  // namespace g2m::ops::vliw
