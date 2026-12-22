// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "g2m/ops/codegen.hpp"

namespace g2m::ops {

// Model-agnostic standard Gaudi2 VLIW glue specifications (zero model names).

// Tensors: a BF16 [N, T], b BF16 [N, T] -> out BF16 [N, T].
// Index space: [ceil(N/128), T, 1, 1, 1], split_dim = 0.
inline CodegenKernelSpec make_bf16_add_spec() {
  PointwiseBuilder b("bf16_add");
  Val a = b.input(DType::BF16, Broadcast::Full2D);
  Val c = b.input(DType::BF16, Broadcast::Full2D);
  b.output(b.add(a, c), DType::BF16);
  return b.build();
}

// Tensors: x BF16 [N, T] -> out BF16 [N, T]. SRF 0: clamp_scale (float32, e.g. 16.0f).
// Computes bf16(bf16(scale * tanh(relu(x) / scale))^2).
// Index space: [ceil(N/128), T, 1, 1, 1], split_dim = 0.
inline CodegenKernelSpec make_bf16_clamped_relu2_spec() {
  PointwiseBuilder b("bf16_clamped_relu2");
  Val x = b.input(DType::BF16, Broadcast::Full2D);
  Val scale = b.scalar_f32();
  Val inv_scale = b.rcp(scale);
  Val z = b.mul(b.relu(x), inv_scale);
  Val c = b.cast(b.mul(scale, b.tanh(z)), DType::BF16);
  b.output(b.mul(c, c), DType::BF16);
  return b.build();
}

// Tensors: x BF16 [H, T], norm_w BF16 [H] (ColVec) -> out BF16 [H, T].
// SRF 0: eps (float32, e.g. 1e-5f).
// Index space: [T, 1, 1, 1, 1], split_dim = 0.
inline CodegenKernelSpec make_bf16_rmsnorm_spec() {
  RowReduceBuilder b("bf16_rmsnorm");
  Val x = b.input(DType::BF16, Broadcast::Full2D);
  Val w = b.input(DType::BF16, Broadcast::ColVec);
  Val eps = b.scalar_f32();
  Val sum_sq = b.reduce_sum_sq(x);
  Val inv_rms = b.rsqrt(b.add(b.mul(sum_sq, b.inv_cols()), eps));
  b.output_2d(b.mul(b.mul(x, inv_rms), w), DType::BF16);
  return b.build();
}

// Tensors: x BF16 [D, T], w BF16 [D] (ColVec), bias BF16 [D] (ColVec) -> out BF16 [D, T].
// SRF 0: eps (float32, e.g. 1e-6f).
// Index space: [T, 1, 1, 1, 1], split_dim = 0.
inline CodegenKernelSpec make_bf16_layernorm_spec() {
  RowReduceBuilder b("bf16_layernorm");
  Val x = b.input(DType::BF16, Broadcast::Full2D);
  Val w = b.input(DType::BF16, Broadcast::ColVec);
  Val bias = b.input(DType::BF16, Broadcast::ColVec);
  Val eps = b.scalar_f32();
  Val inv_c = b.inv_cols();
  Val mean = b.mul(b.reduce_sum(x), inv_c);
  Val centered = b.sub(x, mean);
  Val var = b.mul(b.reduce_sum_sq(centered), inv_c);
  Val inv_std = b.rsqrt(b.add(var, eps));
  b.output_2d(b.add(b.mul(b.mul(centered, inv_std), w), bias), DType::BF16);
  return b.build();
}

// Tensors: gate_up BF16 [2*I, T] (SplitPair) -> out BF16 [I, T].
// Index space: [ceil(I/128), T, 1, 1, 1], split_dim = 0.
inline CodegenKernelSpec make_bf16_silu_mul_spec() {
  PointwiseBuilder b("bf16_silu_mul");
  auto [gate, up] = b.input_split_pair(DType::BF16);
  b.output(b.mul(b.silu(gate), up), DType::BF16);
  return b.build();
}

// Tensors: x BF16 [N, T] -> out F8 (E4M3) [N, T].
// Index space: [ceil(N/128), T, 1, 1, 1], split_dim = 0.
inline CodegenKernelSpec make_bf16_to_f8_spec() {
  PointwiseBuilder b("bf16_to_f8");
  Val x = b.input(DType::BF16, Broadcast::Full2D);
  b.output(x, DType::F8);
  return b.build();
}

}  // namespace g2m::ops
