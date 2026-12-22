// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano Pure Direct-SCAL Engine.
#include "mistral5_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace g2m {
using namespace m5_detail;

namespace {
uint64_t splitmix64_dec(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
}  // namespace

M5CachedDecodeChain& Mistral5Engine::ensure_decode_chain(uint32_t T) {
    const uint32_t bi = decode_bucket_idx(T);
    ScopedM5PlanPin pin(this, grp_bit_idx(kGrpDecode0 + bi));
    if (!decode_chains_[bi]) {
        decode_chains_[bi] = build_decode_chain(T, 1u);
    } else if (!decode_chains_[bi]->gdp_decode_ready) {
        populate_gdp_post_plans(*decode_chains_[bi], 1u);
    }
    return *decode_chains_[bi];
}

M5CachedDecodeChain& Mistral5Engine::ensure_verify_chain(uint32_t B, uint32_t k_steps) {
    if (k_steps != 2u && k_steps != 4u) {
        throw std::invalid_argument("mistral5: unsupported verify k_steps (expected 2 or 4)");
    }
    const uint32_t T = B * k_steps;
    auto table_ready = [k_steps](const M5CachedDecodeChain& c) {
        return (k_steps == 4u) ? c.gdp_verify_ready : c.gdp_verify_k2_ready;
    };
    if (T == 2u || T == 4u || T == 8u) {
        const uint32_t bi = decode_bucket_idx(T);
        ScopedM5PlanPin pin(this, grp_bit_idx(kGrpDecode0 + bi));
        if (!decode_chains_[bi]) {
            decode_chains_[bi] = build_decode_chain(T, k_steps);
        } else if (!table_ready(*decode_chains_[bi])) {
            populate_gdp_post_plans(*decode_chains_[bi], k_steps);
        }
        return *decode_chains_[bi];
    }
    if (T == 16u || T == 20u) {
        ScopedM5PlanPin pin(this, grp_bit(kGrpVerifyLarge));
        if (!verify_large_chain_ || verify_large_chain_->T != T) {
            verify_large_chain_.reset();
            verify_large_chain_ = build_decode_chain(T, k_steps);
        } else if (!table_ready(*verify_large_chain_)) {
            populate_gdp_post_plans(*verify_large_chain_, k_steps);
        }
        return *verify_large_chain_;
    }
    throw std::invalid_argument("mistral5: unsupported verify shape B=" + std::to_string(B) +
                                " k=" + std::to_string(k_steps));
}

void Mistral5Engine::populate_gdp_post_plans(M5CachedDecodeChain& cc, uint32_t k_steps) {
    if (k_steps != 1u && k_steps != 2u && k_steps != 4u) {
        throw std::invalid_argument("mistral5: unsupported k_steps (expected 1, 2, or 4)");
    }
    const uint32_t T = cc.T;
    if (T % k_steps != 0u) {
        throw std::invalid_argument("mistral5: T must be divisible by k_steps");
    }
    const uint32_t B_gdp = T / k_steps;
    const uint32_t num_sb = num_state_banks();
    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    const uint32_t gqkvg_loc = gdp_qkvg_loc();
    const uint32_t gout_loc = gdp_out_dim_loc();
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);
    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_mf[1] = {f32_bits(cfg_.max_forget)};
    const uint32_t s_cv_params[1] = {k_steps};
    const uint32_t r_splits = (B_gdp * gh_loc <= 6u) ? 4u : ((B_gdp * gh_loc <= 12u) ? 2u : 1u);
    const uint32_t s_rc_params[2] = {k_steps, r_splits};

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_lean(true);
        pl->set_mme_merge(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };
    auto emit_mme_tiled = [&](PlanBuilder& pb, auto&& tmpl_for_sub, uint32_t m_tot,
                              uint32_t K, uint32_t N, uint64_t a_addr, uint64_t b_addr,
                              uint64_t c_addr, uint32_t out_elem_bytes,
                              SobHandle w_sob, SobHandle s_sob, uint32_t a_elem_bytes = 2u) {
        if (m_tot <= 8u) {
            pb.mme(require_mme(tmpl_for_sub(m_tot)), a_addr, b_addr, c_addr, w_sob, s_sob);
            return;
        }
        const std::string t32 = tmpl_for_sub(32u);
        if (m_tot <= 32u && mme_.find(t32) != mme_.end()) {
            pb.mme(require_mme(t32), a_addr, b_addr, c_addr, w_sob, s_sob);
            return;
        }
        uint32_t subs[3] = {0u, 0u, 0u};
        uint32_t n_sub = 0u;
        if (m_tot == 16u) {
            subs[0] = 8u; subs[1] = 8u; n_sub = 2u;
        } else if (m_tot == 20u) {
            subs[0] = 8u; subs[1] = 8u; subs[2] = 4u; n_sub = 3u;
        } else {
            throw std::invalid_argument("mistral5: unsupported tiled MME m_tot=" + std::to_string(m_tot));
        }
        uint32_t off = 0u;
        SobHandle cur_w = w_sob;
        for (uint32_t si = 0; si < n_sub; ++si) {
            const uint32_t sub = subs[si];
            const SobHandle cur_s = (si + 1u == n_sub) ? s_sob : pb.alloc_sob();
            pb.mme(require_mme(tmpl_for_sub(sub)),
                   a_addr + uint64_t(off) * uint64_t(K) * uint64_t(a_elem_bytes),
                   b_addr,
                   c_addr + uint64_t(off) * uint64_t(N) * uint64_t(out_elem_bytes),
                   cur_w, cur_s);
            cur_w = cur_s;
            off += sub;
        }
    };
    auto mme_sh = [&](const char* op) {
        return [this, op](uint32_t sub) { return m5_mme_sharded(tp_world_, sub, op); };
    };

    auto& dst = (k_steps == 4u) ? cc.gdp_verify_post_plans
                                : ((k_steps == 2u) ? cc.gdp_verify_k2_post_plans : cc.post_mix_plans);
    dst.resize(cfg_.blocks);
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.mixer_types[b] != M5MixerKind::GDP || dst[b]) continue;
        const auto& w = bw_[b];
        const uint64_t s_in = cc.block_s_in[b];
        const uint64_t s_mid = cc.block_s_mid[b];
        const uint32_t gi = uint32_t(gdp_idx_[b]);
        const uint64_t c_pool = conv_pool_layer_addr(gi);
        const uint64_t s_pool = ssm_pool_layer_addr(gi);

        const std::string tag = (k_steps == 4u) ? "_gdp_ver_post"
                                                : ((k_steps == 2u) ? "_gdp_ver2_post" : "_gdp_post");
        auto pl = make_plan("m5_b" + std::to_string(b) + tag);
        PlanBuilder pb_g(*pl);
        const auto s_cv = pb_g.alloc_sob();
        {
            DirectTpcTensor tc[9] = {
                tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                tpc_tensor_3d(c_pool, DType::BF16, gconv_loc, 3u, num_sb),
                tpc_tensor_2d(w.gdp_conv, DType::BF16, gconv_loc, 4u),
                tpc_tensor_1d(sc_.gdp_in_sb, DType::I32, T),
                tpc_tensor_1d(sc_.gdp_out_sb, DType::I32, T),
                tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                tpc_tensor_3d(c_pool, DType::BF16, gconv_loc, 3u, num_sb),
            };
            const uint32_t g_cv = B_gdp * (gconv_loc / 128u);
            pb_g.tpc(k_.gdp_conv_batch_f8s, tc, s_cv_params, {g_cv, 1, 1, 1, 1}, 0, std::min(g_cv, 24u), SobHandle{}, s_cv);
        }
        const auto s_rc = pb_g.alloc_sob();
        {
            DirectTpcTensor tr[9] = {
                tpc_tensor_4d(s_pool, DType::F32, 128u, 64u, gh_loc, num_sb),
                tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
                tpc_tensor_1d(w.gdp_a_log, DType::F32, gh_loc),
                tpc_tensor_1d(w.gdp_dt_bias, DType::F32, gh_loc),
                tpc_tensor_1d(sc_.gdp_in_sb, DType::I32, T),
                tpc_tensor_1d(sc_.gdp_out_sb, DType::I32, T),
                tpc_tensor_4d(s_pool, DType::F32, 128u, 64u, gh_loc, num_sb),
                tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
            };
            const uint32_t g_rc = B_gdp * gh_loc * r_splits;
            pb_g.tpc(k_.gdp_recur_multi, tr, s_rc_params, {g_rc, 1, 1, 1, 1}, 0, std::min(g_rc, 24u), s_cv, s_rc);
        }
        const auto s_on = pb_g.alloc_sob();
        {
            DirectTpcTensor to[6] = {
                tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                tpc_tensor_1d(w.gdp_o_norm, DType::BF16, gout_loc),
                tpc_tensor_2d(sc_.og_gdp, DType::BF16, gout_loc, T),
            };
            pb_g.tpc(k_.gdp_onorm_f8s, to, s_eps, {gout_loc / 128u, T, 1, 1, 1}, 0, std::min(gout_loc / 128u, 12u), s_rc, s_on);
        }
        if (is_tp) {
            const uint64_t mix_wo_dst =
                inplace_ag ? (cc.mix_ag_buf[b] + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
            emit_mme_tiled(pb_g, mme_sh("gdp_wo"), T, gout_loc, H, sc_.og_gdp, w.gdp_wo, mix_wo_dst, 2u, s_on, SobHandle{});
        } else {
            const auto s_wo = pb_g.alloc_sob();
            emit_mme_tiled(pb_g, mme_sh("gdp_wo"), T, gout_loc, H, sc_.og_gdp, w.gdp_wo, sc_.upd_a, 2u, s_on, s_wo);
            DirectTpcTensor tw[5] = {
                tpc_tensor_2d(s_in, DType::BF16, S3, T),
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                tpc_tensor_2d(s_mid, DType::BF16, S3, T),
            };
            pb_g.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{});
        }
        pl->prepare();
        dst[b] = std::move(pl);
    }
    if (k_steps == 4u) {
        cc.gdp_verify_ready = true;
    } else if (k_steps == 2u) {
        cc.gdp_verify_k2_ready = true;
    } else {
        cc.gdp_decode_ready = true;
    }
}

std::unique_ptr<M5CachedDecodeChain> Mistral5Engine::build_decode_chain(uint32_t T, uint32_t k_steps) {
    if (k_steps != 1u && k_steps != 2u && k_steps != 4u) {
        throw std::invalid_argument("mistral5: unsupported k_steps (expected 1, 2, or 4)");
    }
    if (T % k_steps != 0u) {
        throw std::invalid_argument("mistral5: T must be divisible by k_steps");
    }

    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2;
    const uint32_t V_loc = vocab_loc();
    const uint32_t J = cfg_.topk;
    const uint32_t gqkvg_loc = gdp_qkvg_loc();
    const uint32_t di_loc = dense_inter_loc();
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);

    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_mf[1] = {f32_bits(cfg_.max_forget)};
    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    const uint32_t s_routed[1] = {f32_bits(cfg_.routed_scale)};

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_lean(true);
        pl->set_mme_merge(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };

    auto emit_mme_tiled = [&](PlanBuilder& pb, auto&& tmpl_for_sub, uint32_t m_tot,
                              uint32_t K, uint32_t N, uint64_t a_addr, uint64_t b_addr,
                              uint64_t c_addr, uint32_t out_elem_bytes,
                              SobHandle w_sob, SobHandle s_sob, uint32_t a_elem_bytes = 2u) {
        if (m_tot <= 8u) {
            pb.mme(require_mme(tmpl_for_sub(m_tot)), a_addr, b_addr, c_addr, w_sob, s_sob);
            return;
        }
        // Prefer single t32 template when present (1x weight read, 128B-aligned even for idx_wkw N=132;
        // all trunk scratch buffers hold T=128 rows >= 32).
        const std::string t32 = tmpl_for_sub(32u);
        if (m_tot <= 32u && mme_.find(t32) != mme_.end()) {
            pb.mme(require_mme(t32), a_addr, b_addr, c_addr, w_sob, s_sob);
            return;
        }
        uint32_t subs[3] = {0u, 0u, 0u};
        uint32_t n_sub = 0u;
        if (m_tot == 16u) {
            subs[0] = 8u; subs[1] = 8u; n_sub = 2u;
        } else if (m_tot == 20u) {
            subs[0] = 8u; subs[1] = 8u; subs[2] = 4u; n_sub = 3u;
        } else {
            throw std::invalid_argument("mistral5: unsupported tiled MME m_tot=" + std::to_string(m_tot));
        }
        uint32_t off = 0u;
        SobHandle cur_w = w_sob;
        for (uint32_t si = 0; si < n_sub; ++si) {
            const uint32_t sub = subs[si];
            const SobHandle cur_s = (si + 1u == n_sub) ? s_sob : pb.alloc_sob();
            pb.mme(require_mme(tmpl_for_sub(sub)),
                   a_addr + uint64_t(off) * uint64_t(K) * uint64_t(a_elem_bytes),
                   b_addr,
                   c_addr + uint64_t(off) * uint64_t(N) * uint64_t(out_elem_bytes),
                   cur_w, cur_s);
            cur_w = cur_s;
            off += sub;
        }
    };
    auto mme_sh = [&](const char* op) {
        return [this, op](uint32_t sub) { return m5_mme_sharded(tp_world_, sub, op); };
    };
    auto mme_nm = [](const char* op) {
        return [op](uint32_t sub) { return m5_mme_name(sub, op); };
    };

    auto cc = std::make_unique<M5CachedDecodeChain>();
    cc->T = T;
    cc->block_s_in.resize(cfg_.blocks);
    cc->block_s_mid.resize(cfg_.blocks);
    cc->mix_ag_buf.resize(cfg_.blocks, 0ull);
    cc->ffn_ag_buf.resize(cfg_.blocks, 0ull);
    cc->pre_plans.resize(cfg_.blocks);
    cc->post_mix_plans.resize(cfg_.blocks);
    cc->gdp_verify_post_plans.resize(cfg_.blocks);
    cc->gdp_verify_k2_post_plans.resize(cfg_.blocks);
    cc->post_mix_ar_plans.resize(cfg_.blocks);
    cc->ffn_plans.resize(cfg_.blocks);
    cc->ffn_post_ar_plans.resize(cfg_.blocks);

    // 1. Embed -> streams_a [9216, T]
    {
        auto pl = make_plan("m5_embed");
        PlanBuilder pb(*pl);
        DirectTpcTensor t[3] = {
            tpc_tensor_2d(embed_w_, DType::BF16, H, V),
            tpc_tensor_1d(sc_.tok_ids, DType::I32, T),
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
        };
        pb.tpc(k_.embed_wide, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        pl->prepare();
        cc->embed = std::move(pl);
    }

    uint64_t cur_streams = sc_.streams_a;
    uint64_t alt_streams = sc_.streams_b;

    uint32_t ag_parity = 0u;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const auto& w = bw_[b];
        const uint64_t s_in = cur_streams;
        const uint64_t s_mid = alt_streams;
        cc->block_s_in[b] = s_in;
        cc->block_s_mid[b] = s_mid;

        // Zero-RTR ping-pong AllGather buffers: alternating ag_buf / ag_buf_alt per collective
        // lets the next segment's AG overlap the previous segment's post-AR consumer.
        const uint64_t mix_ag = is_tp ? ((ag_parity == 0u) ? sc_.ag_buf : sc_.ag_buf_alt) : 0ull;
        if (is_tp) ag_parity ^= 1u;
        cc->mix_ag_buf[b] = mix_ag;
        const bool has_ffn = (cfg_.ffn_types[b] != M5FfnKind::None);
        const uint64_t ffn_ag = (is_tp && has_ffn) ? ((ag_parity == 0u) ? sc_.ag_buf : sc_.ag_buf_alt) : 0ull;
        if (is_tp && has_ffn) ag_parity ^= 1u;
        cc->ffn_ag_buf[b] = ffn_ag;

        // In-place (Zero-RTR) AG only for T<=8: emit_mme_tiled would use the t32 MME template
        // (32 output rows) for T=16/20 and overflow the per-rank ag_buf slice.
        const uint64_t mix_wo_dst =
            inplace_ag ? (mix_ag + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
        const uint64_t dense_w2_dst =
            inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
        const uint64_t moe_pack_dst =
            inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(ar_moe_dim) * 2ull) : sc_.ar_send;

        // Pre-mixer plan: optional shortcut wide read + mixer wide read + mixer QKV/db/wkw MMEs.
        {
            auto pl = make_plan("m5_b" + std::to_string(b) +
                                (cfg_.mixer_types[b] == M5MixerKind::GDP ? "_gdp_pre" : "_mqa_pre"));
            PlanBuilder pb(*pl);
            SobHandle s_rsc{};
            if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
                s_rsc = pb.alloc_sob();
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.sc_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.sc_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
                };
                pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rsc);
            }
            const auto s_ra = pb.alloc_sob();
            if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_attn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                };
                pb.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_rsc, s_ra);
                const auto s_qkvg = pb.alloc_sob();
                emit_mme_tiled(pb, mme_sh("gdp_qkvg_f8"), T, H, gqkvg_loc, sc_.x_attn_f8, w.gdp_wqkvg, sc_.qkvg, 2u, s_ra, s_qkvg, 1u);
                emit_mme_tiled(pb, mme_nm("gdp_db"), T, H, 128u, sc_.x_attn, w.gdp_wdb_pad, sc_.db, 2u, s_qkvg, SobHandle{});
            } else {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                };
                pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_rsc, s_ra);
                const auto s_qkv = pb.alloc_sob();
                emit_mme_tiled(pb, mme_sh("mqa_qkv"), T, H, mqa_qkv_loc(), sc_.x_attn, w.mqa_wqkv, sc_.mqa_qkv, 2u, s_ra, s_qkv);
                emit_mme_tiled(pb, mme_nm("idx_wkw"), T, H, 132u, sc_.x_attn, w.idx_wkw, sc_.idx_ikw, 2u, s_qkv, SobHandle{});
            }
            pl->prepare();
            cc->pre_plans[b] = std::move(pl);
        }

        // Post-mixer plan (and post-AR fused tp_ag_wide_write plan when TP > 1).
        // GDP post_mix_plans / gdp_verify_post_plans are built lazily via populate_gdp_post_plans().
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            if (is_tp) {
                auto pl_w = make_plan("m5_b" + std::to_string(b) + "_mix_post_ar");
                PlanBuilder pb_w(*pl_w);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_3d(mix_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_w.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                pl_w->prepare();
                cc->post_mix_ar_plans[b] = std::move(pl_w);
            }
        } else {
            auto pl = make_plan("m5_b" + std::to_string(b) + "_mqa_wo");
            PlanBuilder pb_o(*pl);
            if (is_tp) {
                emit_mme_tiled(pb_o, mme_sh("mqa_wo"), T, mqa_q_loc(), H, sc_.mqa_o, w.mqa_wo, mix_wo_dst, 2u, SobHandle{}, SobHandle{});
                pl->prepare();
                cc->post_mix_plans[b] = std::move(pl);

                auto pl_w = make_plan("m5_b" + std::to_string(b) + "_mix_post_ar");
                PlanBuilder pb_w(*pl_w);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_3d(mix_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_w.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                pl_w->prepare();
                cc->post_mix_ar_plans[b] = std::move(pl_w);
            } else {
                const auto s_wo = pb_o.alloc_sob();
                emit_mme_tiled(pb_o, mme_sh("mqa_wo"), T, mqa_q_loc(), H, sc_.mqa_o, w.mqa_wo, sc_.upd_a, 2u, SobHandle{}, s_wo);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_o.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{});
                pl->prepare();
                cc->post_mix_plans[b] = std::move(pl);
            }
        }

        // FFN plan (0 patches).
        if (cfg_.ffn_types[b] == M5FfnKind::None) {
            cur_streams = s_mid;
            alt_streams = s_in;
        } else if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
            auto pf = make_plan("m5_b" + std::to_string(b) + "_dense");
            PlanBuilder pbf(*pf);
            const auto s_rf = pbf.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                };
                pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rf);
            }
            const auto s_a1 = pbf.alloc_sob();
            const auto s_w1 = pbf.alloc_sob();
            emit_mme_tiled(pbf, mme_sh("dense_w1_f8"), T, H, di_loc, sc_.x_ffn_f8, w.ffn_w1, sc_.dense_h1, 2u, s_rf, s_w1, 1u);
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.dense_h1, DType::BF16, di_loc, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                tpc_tensor_1d(w.ffn_w1_sc, DType::BF16, di_loc),
                tpc_tensor_2d(sc_.dense_a1, DType::BF16, di_loc, T),
            };
            pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {di_loc / 128u, T, 1, 1, 1},
                    (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(di_loc / 128u, 24u), s_w1, s_a1);
            if (is_tp) {
                emit_mme_tiled(pbf, mme_sh("dense_w2"), T, di_loc, H, sc_.dense_a1, w.ffn_w2, dense_w2_dst, 2u, s_a1, SobHandle{});
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);

                auto pf_w = make_plan("m5_b" + std::to_string(b) + "_dense_post_ar");
                PlanBuilder pbf_w(*pf_w);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_3d(ffn_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf_w.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                pf_w->prepare();
                cc->ffn_post_ar_plans[b] = std::move(pf_w);
            } else {
                const auto s_w2 = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_sh("dense_w2"), T, di_loc, H, sc_.dense_a1, w.ffn_w2, sc_.upd_a, 2u, s_a1, s_w2);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_w2, SobHandle{});
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        } else {
            auto pf = make_plan("m5_b" + std::to_string(b) + "_moe");
            PlanBuilder pbf(*pf);
            const auto s_rf = pbf.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                };
                pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rf);
            }
            const auto s_gt = pbf.alloc_sob();
            emit_mme_tiled(pbf, mme_nm("moe_gate"), T, H, cfg_.experts, sc_.x_sc, w.moe_gate_bf16, sc_.rlogits_f32, 4u, s_rf, s_gt);
            const auto s_dn = pbf.alloc_sob();
            emit_mme_tiled(pbf, mme_nm("moe_down"), T, H, cfg_.moe_latent, sc_.x_sc, w.moe_down, sc_.moe_lat, 2u, s_gt, s_dn);
            const auto s_rt = pbf.alloc_sob();
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.rlogits_f32, DType::F32, cfg_.experts, T),
                    tpc_tensor_1d(w.moe_bias, DType::F32, cfg_.experts),
                    tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                };
                pbf.tpc(k_.route512, t, s_routed, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_dn, s_rt);
            }
            const uint32_t ks = (T <= 4u) ? ((tp_world_ == 1) ? 4u : 2u) : 1u;
            const auto s_md = pbf.alloc_sob();
            if (T == 1u) {
                const auto s_mu = pbf.alloc_sob();
                {
                    DirectTpcTensor t[5] = {
                        tpc_tensor_2d(sc_.moe_lat, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                    };
                    const uint32_t g_up = (mi_loc / 256u) * J * T;
                    pbf.tpc(k_.moe_up_mxfp4, t, s_clamp, {g_up, 1, 1, 1, 1}, 0, std::min(g_up, 24u), s_rt, s_mu);
                }
                DirectTpcTensor t[5] = {
                    tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                    tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                    tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                    tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                };
                const uint32_t g_dn = (cfg_.moe_latent / 256u) * ks * J * T;
                pbf.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), s_mu, s_md);
            } else {
                const uint32_t s_e512[1] = {cfg_.experts};
                const auto s_pl = pbf.alloc_sob();
                {
                    DirectTpcTensor t_pl[3] = {
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 512u, 4u),
                        tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                    };
                    pbf.tpc(k_.moe_plan, t_pl, s_e512, {1u, 1, 1, 1, 1}, 0, 1u, s_rt, s_pl);
                }
                const auto s_mu = pbf.alloc_sob();
                {
                    DirectTpcTensor t_vu[6] = {
                        tpc_tensor_2d(sc_.moe_lat, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 512u, 4u),
                        tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                        tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                    };
                    pbf.tpc(k_.moe_vup_mxfp4, t_vu, s_clamp, {24u, 1, 1, 1, 1}, 0, 24u, s_pl, s_mu);
                }
                DirectTpcTensor t_vd[6] = {
                    tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                    tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 512u, 4u),
                    tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                    tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                    tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                };
                pbf.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_mu, s_md);
            }
            if (is_tp) {
                const auto s_sha = pbf.alloc_sob();
                const auto s_sh1 = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_sh("sh_w1_f8"), T, H, si_loc, sc_.x_ffn_f8, w.sh_w1, sc_.sh_h1, 2u, s_md, s_sh1, 1u);
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, si_loc, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                    tpc_tensor_1d(w.sh_w1_sc, DType::BF16, si_loc),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, si_loc, T),
                };
                pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u), s_sh1, s_sha);
                const auto s_sh2 = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_sh("sh_w2"), T, si_loc, H, sc_.sh_a1, w.sh_w2, sc_.upd_b, 2u, s_sha, s_sh2);
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(moe_pack_dst, DType::BF16, ar_moe_dim, T),
                    };
                    pbf.tpc(k_.moe_pack_ar, t, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, SobHandle{});
                }
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);

                auto pf_p = make_plan("m5_b" + std::to_string(b) + "_moe_post_ar");
                PlanBuilder pbf_p(*pf_p);
                const auto s_agr = pbf_p.alloc_sob();
                {
                    DirectTpcTensor ta[2] = {
                        tpc_tensor_3d(ffn_ag, DType::BF16, ar_moe_dim, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                    };
                    pbf_p.tpc(k_.tp_ag_reduce, ta, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, std::min(ar_moe_dim / 128u, 24u), SobHandle{}, s_agr);
                }
                const auto s_un = pbf_p.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                        tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                        tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    };
                    pbf_p.tpc(k_.moe_unpack_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_agr, s_un);
                }
                const auto s_up = pbf_p.alloc_sob();
                emit_mme_tiled(pbf_p, mme_nm("moe_up"), T, cfg_.moe_latent, H, sc_.moe_comb, w.moe_up, sc_.upd_a, 2u, s_un, s_up);
                const auto s_add = pbf_p.alloc_sob();
                {
                    DirectTpcTensor t[3] = {
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    };
                    pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf_p.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{});
                pf_p->prepare();
                cc->ffn_post_ar_plans[b] = std::move(pf_p);
            } else {
                const auto s_cb = pbf.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                        tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                        tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                    };
                    pbf.tpc(k_.moe_combine_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_md, s_cb);
                }
                const auto s_up = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_nm("moe_up"), T, cfg_.moe_latent, H, sc_.moe_comb, w.moe_up, sc_.upd_a, 2u, s_cb, s_up);
                const auto s_sha = pbf.alloc_sob();
                const auto s_sh1 = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_nm("sh_w1_f8"), T, H, cfg_.shared_inter, sc_.x_ffn_f8, w.sh_w1, sc_.sh_h1, 2u, s_up, s_sh1, 1u);
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, cfg_.shared_inter, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                    tpc_tensor_1d(w.sh_w1_sc, DType::BF16, cfg_.shared_inter),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, cfg_.shared_inter, T),
                };
                pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {cfg_.shared_inter / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(cfg_.shared_inter / 128u, 24u), s_sh1, s_sha);
                const auto s_sh2 = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_nm("sh_w2"), T, cfg_.shared_inter, H, sc_.sh_a1, w.sh_w2, sc_.upd_b, 2u, s_sha, s_sh2);
                const auto s_add = pbf.alloc_sob();
                {
                    DirectTpcTensor t[3] = {
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    };
                    pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, s_add);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{});
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        }
    }

    // 3. Final Wide Readout + BF16 target LM Head + exact 1-pass streaming Top-K/Min-P certificate.
    {
        auto ph = make_plan("m5_lmhead");
        PlanBuilder pbh(*ph);
        const auto s_hn = pbh.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(cur_streams, DType::BF16, S3, T),
                tpc_tensor_1d(readout_logit_, DType::F32, 3),
                tpc_tensor_1d(final_norm_w_, DType::BF16, H),
                tpc_tensor_2d(sc_.h_final, DType::BF16, H, T),
            };
            pbh.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_hn);
        }
        const uint64_t lm_hi = lm_head_w_ + uint64_t(VH) * H * 2ull;
        SobHandle s_l_done{};
        if (is_tp) {
            s_l_done = pbh.alloc_sob();
            emit_mme_tiled(pbh, [this](uint32_t sub) { return m5_mme_lmhead(tp_world_, sub); },
                           T, H, V_loc, sc_.h_final, lm_head_w_, sc_.logits_lo, 4u, s_hn, s_l_done);
        } else if (T == 1u) {
            const auto s_l0 = pbh.alloc_sob();
            s_l_done = pbh.alloc_sob();
            pbh.mme(require_mme("m5_t1_lmhead_h"), sc_.h_final, lm_head_w_, sc_.logits_full, s_hn, s_l0);
            pbh.mme(require_mme("m5_t1_lmhead_h"), sc_.h_final, lm_hi, sc_.logits_full + uint64_t(VH) * 4ull, s_l0, s_l_done);
        } else {
            const auto s_l0 = pbh.alloc_sob();
            s_l_done = pbh.alloc_sob();
            emit_mme_tiled(pbh, mme_nm("lmhead_h"), T, H, VH, sc_.h_final, lm_head_w_, sc_.logits_lo, 4u, s_hn, s_l0);
            emit_mme_tiled(pbh, mme_nm("lmhead_h"), T, H, VH, sc_.h_final, lm_hi, sc_.logits_hi, 4u, s_l0, s_l_done);
        }
        emit_logits_topk_stages(pbh, T, /*use_wsc=*/false, 0u, s_l_done, SobHandle{});
        ph->prepare();
        cc->lmhead_plans.push_back(std::move(ph));
    }

    populate_gdp_post_plans(*cc, k_steps);
    return cc;
}

M5CachedMqaTok& Mistral5Engine::ensure_mqa_tok_plan(uint32_t mi, uint32_t t, uint32_t Sb) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpMqaTok));
    const uint32_t bkt = mqa_bkt_idx(Sb);
    const size_t key = (t < 4u) ? ((size_t(mi) * 4u + size_t(t)) * 4u + size_t(bkt))
                                : (size_t(9u * 4u * 4u) + size_t(mi) * size_t(kMaxVerifyTokens - 4u) + size_t(t - 4u));
    if (mqa_tok_cache_[key] && mqa_tok_cache_[key]->sb == Sb) return *mqa_tok_cache_[key];
    mqa_tok_cache_[key].reset();

    const auto& w = mqa_layer_weights(mi);
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t s_sm_causal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 1u};
    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;

    auto entry = std::make_unique<M5CachedMqaTok>();
    entry->sb = Sb;
    entry->plan = std::make_unique<DirectPlan>(*rt_);
    if (rt_->device_tick_enabled()) {
        entry->plan->set_prof_tag("m5_mqa_tok_m" + std::to_string(mi) + "_t" + std::to_string(t));
    }
    PlanBuilder pbm(*entry->plan);
    entry->h_k = pbm.alloc_addr_patch();
    entry->h_v = pbm.alloc_addr_patch();
    entry->h_ik = pbm.alloc_addr_patch();

    const uint64_t k_init = k_slice_addr(dummy_slot_, mi);
    const uint64_t v_init = v_slice_addr(dummy_slot_, mi);
    const uint64_t ik_init = ik_slice_addr(dummy_slot_, mi);

    const auto s_cm = pbm.alloc_sob();
    DirectTpcTensor t_cm[5] = {
        tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 1u),
        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
        tpc_tensor_2d(sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 1u),
        tpc_tensor_2d(k_init, DType::BF16, D, kv_cap_),
        tpc_tensor_2d(v_init, DType::BF16, D, kv_cap_),
    };
    const AddrPatchHandle cm_h[5] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, entry->h_k, entry->h_v};
    const uint32_t s_cm_nv[1] = {0u};
    pbm.tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 1, 1, 1, 1}, 0, std::min(mqkv_loc / 128u, 24u), SobHandle{}, s_cm, 0xa, cm_h);

    const auto s_ik = pbm.alloc_sob();
    DirectTpcTensor t_ik[4] = {
        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 128u, 1u),
        tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
        tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
        tpc_tensor_2d(ik_init, DType::BF16, 128u, 1u),
    };
    const AddrPatchHandle ik_h[4] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, entry->h_ik};
    pbm.tpc(k_.layernorm, t_ik, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_cm, s_ik, 0xa, ik_h);

    const auto s_qk = pbm.alloc_sob();
    const std::array<AddrPatchHandle, 4> qk_h = {AddrPatchHandle{}, entry->h_k, AddrPatchHandle{}, AddrPatchHandle{}};
    pbm.mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", Sb)),
            sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, k_init, sc_.mqa_scores_f32, s_ik, s_qk, qk_h);

    const auto s_sm = pbm.alloc_sob();
    DirectTpcTensor t_sm[3] = {
        tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, Sb, NH_loc, 1u),
        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
        tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, Sb, NH_loc, 1u),
    };
    pbm.tpc(k_.mqa_softmax, t_sm, s_sm_causal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm);

    const std::array<AddrPatchHandle, 4> pv_h = {AddrPatchHandle{}, entry->h_v, AddrPatchHandle{}, AddrPatchHandle{}};
    pbm.mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", Sb)),
            sc_.mqa_probs_bf16, v_init, sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{}, pv_h);

    entry->plan->prepare();
    mqa_tok_cache_[key] = std::move(entry);
    return *mqa_tok_cache_[key];
}

void Mistral5Engine::emit_mqa_tok_dsa(uint32_t sl, uint32_t mi, uint32_t t, uint32_t pos,
                                      std::vector<DirectPlan*>& cur_seg, std::vector<TpSegment>& segs) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpDsaTok));
    const auto& w = mqa_layer_weights(mi);
    const uint32_t H = cfg_.hidden;
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t avail = pos + 1u;
    const auto chunks = idx_chunks_for(avail);
    uint32_t off_k_total = 0;
    for (uint32_t csz : chunks) off_k_total += csz;

    if (!dsa_tok_shared_) dsa_tok_shared_ = std::make_unique<M5CachedDsaTok>();
    auto& entry = *dsa_tok_shared_;
    if (entry.chunks_sig != off_k_total) {
        // Free old code_pool BEFORE allocating the new multi-plan set.
        entry.plans.clear();
        entry.h_ikw_plan.clear();
        entry.h_pos_plan.clear();
        entry.h_ik_chunks.clear();
        entry.h_ik_plan_idx.clear();
        entry.h_qkv = AddrPatchHandle{};
        entry.h_pos_0 = AddrPatchHandle{};
        entry.h_q_0 = AddrPatchHandle{};
        entry.h_k_0 = AddrPatchHandle{};
        entry.h_v_0 = AddrPatchHandle{};
        entry.h_ikw_0 = AddrPatchHandle{};
        entry.h_kn_w = AddrPatchHandle{};
        entry.h_kn_b = AddrPatchHandle{};
        entry.h_ik_0 = AddrPatchHandle{};
        entry.h_x_attn = AddrPatchHandle{};
        entry.h_qn_w = AddrPatchHandle{};
        entry.h_qn_b = AddrPatchHandle{};
        entry.h_wq = AddrPatchHandle{};
        entry.h_k_tail = AddrPatchHandle{};
        entry.h_v_tail = AddrPatchHandle{};
        entry.h_q_tail = AddrPatchHandle{};
        entry.h_pos_tail = AddrPatchHandle{};
        entry.h_o_tail = AddrPatchHandle{};
        entry.chunks_sig = off_k_total;
        entry.h_ik_chunks.reserve(chunks.size());

        const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
        const float idx_ws = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
        const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};
        const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;
        const uint64_t k_base = k_slice_addr(sl, mi);
        const uint64_t v_base = v_slice_addr(sl, mi);
        const uint64_t ik_base = ik_slice_addr(sl, mi);

        auto sp = std::make_unique<DirectPlan>(*rt_);
        auto pbm = std::make_unique<PlanBuilder>(*sp);
        entry.h_qkv = pbm->alloc_addr_patch();
        entry.h_pos_0 = pbm->alloc_addr_patch();
        entry.h_q_0 = pbm->alloc_addr_patch();
        entry.h_k_0 = pbm->alloc_addr_patch();
        entry.h_v_0 = pbm->alloc_addr_patch();
        entry.h_ikw_0 = pbm->alloc_addr_patch();
        entry.h_kn_w = pbm->alloc_addr_patch();
        entry.h_kn_b = pbm->alloc_addr_patch();
        entry.h_ik_0 = pbm->alloc_addr_patch();
        entry.h_x_attn = pbm->alloc_addr_patch();
        entry.h_qn_w = pbm->alloc_addr_patch();
        entry.h_qn_b = pbm->alloc_addr_patch();
        entry.h_wq = pbm->alloc_addr_patch();

        const auto s_cm = pbm->alloc_sob();
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 1u),
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle cm_h[5] = {entry.h_qkv, entry.h_pos_0, entry.h_q_0, entry.h_k_0, entry.h_v_0};
        const uint32_t s_cm_nv[1] = {0u};
        pbm->tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 1, 1, 1, 1}, 0, std::min(mqkv_loc / 128u, 24u), SobHandle{}, s_cm, 0xa, cm_h);

        const auto s_ik = pbm->alloc_sob();
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 128u, 1u),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_base + uint64_t(pos) * 128ull * 2ull, DType::BF16, 128u, 1u),
        };
        const AddrPatchHandle ik_h[4] = {entry.h_ikw_0, entry.h_kn_w, entry.h_kn_b, entry.h_ik_0};
        pbm->tpc(k_.layernorm, t_ik, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_cm, s_ik, 0xa, ik_h);

        const auto s_qin = pbm->alloc_sob();
        DirectTpcTensor t_qin[4] = {
            tpc_tensor_2d(sc_.x_attn + uint64_t(t) * H * 2ull, DType::BF16, H, 1u),
            tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
            tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
            tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 1u),
        };
        const AddrPatchHandle qin_h[4] = {entry.h_x_attn, entry.h_qn_w, entry.h_qn_b, AddrPatchHandle{}};
        pbm->tpc(k_.layernorm, t_qin, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_ik, s_qin, 0xa, qin_h);
        const auto s_iq = pbm->alloc_sob();
        const std::array<AddrPatchHandle, 4> wq_h = {AddrPatchHandle{}, entry.h_wq, AddrPatchHandle{}, AddrPatchHandle{}};
        pbm->mme(require_mme("m5_t1_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq, wq_h);

        uint32_t off_k = 0;
        uint32_t mme_in_plan = 1u;  // m5_t1_idx_wq already emitted in plan 0
        SobHandle s_cur = s_iq;
        AddrPatchHandle cur_h_ikw{};
        AddrPatchHandle cur_h_pos{};
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const uint32_t csz = chunks[ci];
            if (!cur_h_ikw.valid()) {
                cur_h_ikw = pbm->alloc_addr_patch();
                cur_h_pos = pbm->alloc_addr_patch();
            }
            const auto h_c = pbm->alloc_addr_patch();
            entry.h_ik_chunks.push_back(h_c);
            entry.h_ik_plan_idx.push_back(entry.plans.size());
            const auto s_raw = pbm->alloc_sob();
            const std::array<AddrPatchHandle, 4> sc_h = {AddrPatchHandle{}, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
            pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                     sc_.idx_iq, ik_base + uint64_t(off_k) * 128ull * 2ull,
                     sc_.idx_raw_f32, s_cur, s_raw, sc_h);
            ++mme_in_plan;
            const bool split_after = (mme_in_plan >= 16u);
            const SobHandle s_sc = split_after ? SobHandle{} : pbm->alloc_sob();
            const uint32_t s_idx_p[2] = {f32_bits(idx_ws), off_k};
            DirectTpcTensor t_is[5] = {
                tpc_tensor_3d(sc_.idx_raw_f32, DType::F32, csz, cfg_.index_heads, 1u),
                tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(off_k) * 2ull, DType::I16, csz, 1u),
                tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(off_k / 128u) * 2ull, DType::I16, csz / 128u, 1u),
            };
            const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
            pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc, 0xa, ish);
            off_k += csz;
            if (split_after) {
                entry.h_ikw_plan.push_back(cur_h_ikw);
                entry.h_pos_plan.push_back(cur_h_pos);
                pbm.reset();
                sp->prepare();
                entry.plans.push_back(std::move(sp));
                sp = std::make_unique<DirectPlan>(*rt_);
                pbm = std::make_unique<PlanBuilder>(*sp);
                cur_h_ikw = AddrPatchHandle{};
                cur_h_pos = AddrPatchHandle{};
                s_cur = SobHandle{};
                mme_in_plan = 0u;
            } else {
                s_cur = s_sc;
            }
        }
        entry.h_ikw_plan.push_back(cur_h_ikw);
        entry.h_pos_plan.push_back(cur_h_pos);

        // 24-TPC Decode Top-2048: 4x VPU radix (lo -> hist -> lo -> hist -> lo) -> bm -> emit
        SobHandle s_tk_prev = s_cur;
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            const uint64_t part_in = (pass & 1u) ? sc_.idx_topk_hist : sc_.idx_topk_lo;
            const uint64_t part_out = (pass & 1u) ? sc_.idx_topk_lo : sc_.idx_topk_hist;
            const auto s_next = pbm->alloc_sob();
            DirectTpcTensor t_r[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k_total, 1u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k_total / 128u, 1u),
                tpc_tensor_3d(part_in, DType::I32, 64u, 24u, 1u),
                tpc_tensor_3d(part_out, DType::I32, 64u, 24u, 1u),
            };
            const uint32_t s_pass[1] = {pass};
            pbm->tpc(k_.idx_topk2048_dec_vpu_radix, t_r, s_pass, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_next);
            s_tk_prev = s_next;
        }
        const auto s_bm = pbm->alloc_sob();
        {
            DirectTpcTensor t_bm[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k_total, 1u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k_total / 128u, 1u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k_total / 16u, 1u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_bm);
        }
        const auto s_tk = pbm->alloc_sob();
        {
            DirectTpcTensor t_em[4] = {
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k_total / 128u, 1u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k_total / 16u, 1u),
                tpc_tensor_1d(sc_.idx_sel_i32, DType::I32, 2048u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_bm, s_tk);
        }

        const auto s_gt = pbm->alloc_sob();
        entry.h_k_tail = pbm->alloc_addr_patch();
        entry.h_v_tail = pbm->alloc_addr_patch();
        const AddrPatchHandle gt_h[5] = {entry.h_k_tail, entry.h_v_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        DirectTpcTensor t_gt[5] = {
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 1u),
            tpc_tensor_3d(sc_.mqa_k_sel, DType::BF16, D, 2048u, 1u),
            tpc_tensor_3d(sc_.mqa_v_sel, DType::BF16, D, 2048u, 1u),
        };
        pbm->tpc(k_.mqa_gather_kv, t_gt, {}, {128u, 1, 1, 1, 1}, 0, 24u, s_tk, s_gt, 0xa, gt_h);
        const auto s_qk = pbm->alloc_sob();
        entry.h_q_tail = pbm->alloc_addr_patch();
        const std::array<AddrPatchHandle, 4> qk_h = {entry.h_q_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", 2048u)),
                 sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                 sc_.mqa_k_sel, sc_.mqa_scores_f32, s_gt, s_qk, qk_h);
        const auto s_sm = pbm->alloc_sob();
        entry.h_pos_tail = pbm->alloc_addr_patch();
        DirectTpcTensor t_sm[3] = {
            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc, 1u),
        };
        const AddrPatchHandle smh[3] = {AddrPatchHandle{}, entry.h_pos_tail, AddrPatchHandle{}};
        pbm->tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm, 0xa, smh);
        entry.h_o_tail = pbm->alloc_addr_patch();
        const std::array<AddrPatchHandle, 4> pv_h = {AddrPatchHandle{}, AddrPatchHandle{}, entry.h_o_tail, AddrPatchHandle{}};
        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", 2048u)),
                 sc_.mqa_probs_bf16, sc_.mqa_v_sel,
                 sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{}, pv_h);
        pbm.reset();
        sp->prepare();
        entry.plans.push_back(std::move(sp));
    }

    // Patch ALL dynamic addresses for this (sl, mi, t, pos) call.
    const uint64_t k_base = k_slice_addr(sl, mi);
    const uint64_t v_base = v_slice_addr(sl, mi);
    const uint64_t ik_base = ik_slice_addr(sl, mi);
    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;

    patch_addr(*entry.plans[0], entry.h_qkv, sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_pos_0, p_tok_addr);
    patch_addr(*entry.plans[0], entry.h_q_0, sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_k_0, k_base);
    patch_addr(*entry.plans[0], entry.h_v_0, v_base);
    patch_addr(*entry.plans[0], entry.h_ikw_0, sc_.idx_ikw + uint64_t(t) * 132ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_kn_w, w.idx_k_norm_w);
    patch_addr(*entry.plans[0], entry.h_kn_b, w.idx_k_norm_b);
    patch_addr(*entry.plans[0], entry.h_ik_0, ik_base + uint64_t(pos) * 128ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_x_attn, sc_.x_attn + uint64_t(t) * H * 2ull);
    patch_addr(*entry.plans[0], entry.h_qn_w, w.idx_q_norm_w);
    patch_addr(*entry.plans[0], entry.h_qn_b, w.idx_q_norm_b);
    patch_addr(*entry.plans[0], entry.h_wq, w.idx_wq);

    for (size_t si = 0; si < entry.plans.size(); ++si) {
        if (entry.h_ikw_plan[si].valid()) {
            patch_addr(*entry.plans[si], entry.h_ikw_plan[si], sc_.idx_ikw + uint64_t(t) * 132ull * 2ull);
            patch_addr(*entry.plans[si], entry.h_pos_plan[si], p_tok_addr);
        }
    }
    uint32_t off_k = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        patch_addr(*entry.plans[entry.h_ik_plan_idx[ci]], entry.h_ik_chunks[ci],
                   ik_base + uint64_t(off_k) * 128ull * 2ull);
        off_k += chunks[ci];
    }
    patch_addr(*entry.plans.back(), entry.h_k_tail, k_base);
    patch_addr(*entry.plans.back(), entry.h_v_tail, v_base);
    patch_addr(*entry.plans.back(), entry.h_q_tail, sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans.back(), entry.h_pos_tail, p_tok_addr);
    patch_addr(*entry.plans.back(), entry.h_o_tail, sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull);

    if (rt_->device_tick_enabled()) {
        const std::string tag = "m5_mqa_dsa_m" + std::to_string(mi) + "_t" + std::to_string(t);
        for (auto& pl : entry.plans) pl->rebind_tick_slots(tag);
    }

    for (auto& pl : entry.plans) cur_seg.push_back(pl.get());
    if (tp_world_ > 1) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        cur_seg.clear();
        run_tp_segments(segs);
        segs.clear();
    } else {
        rt_->run_chain(cur_seg);
        cur_seg.clear();
    }
}

void Mistral5Engine::emit_mqa_verify4_dsa(uint32_t sl, uint32_t mi, uint32_t t_base, uint32_t pos0,
                                          std::vector<DirectPlan*>& cur_seg, std::vector<TpSegment>& segs) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpDsaVerify4));
    const auto& w = mqa_layer_weights(mi);
    const uint32_t H = cfg_.hidden;
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t avail_last = pos0 + 4u;
    const auto chunks = idx_chunks_for(avail_last);
    uint32_t S_total = 0;
    for (uint32_t csz : chunks) S_total += csz;

    if (!dsa_verify4_shared_) dsa_verify4_shared_ = std::make_unique<M5CachedDsaVerify4>();
    auto& entry = *dsa_verify4_shared_;
    if (entry.chunks_sig != S_total) {
        // Free old code_pool BEFORE allocating the new multi-plan set.
        entry.plans.clear();
        entry.h_ikw_plan.clear();
        entry.h_pos_plan.clear();
        entry.h_ik_chunks.clear();
        entry.h_ik_plan_idx.clear();
        entry.h_qkv = AddrPatchHandle{};
        entry.h_pos_0 = AddrPatchHandle{};
        entry.h_q_0 = AddrPatchHandle{};
        entry.h_k_0 = AddrPatchHandle{};
        entry.h_v_0 = AddrPatchHandle{};
        entry.h_ikw_0 = AddrPatchHandle{};
        entry.h_kn_w = AddrPatchHandle{};
        entry.h_kn_b = AddrPatchHandle{};
        entry.h_ik_0 = AddrPatchHandle{};
        entry.h_x_attn = AddrPatchHandle{};
        entry.h_qn_w = AddrPatchHandle{};
        entry.h_qn_b = AddrPatchHandle{};
        entry.h_wq = AddrPatchHandle{};
        entry.h_k_tail = AddrPatchHandle{};
        entry.h_v_tail = AddrPatchHandle{};
        entry.h_pos_tail = AddrPatchHandle{};
        entry.h_q_tail = AddrPatchHandle{};
        entry.h_o_tail = AddrPatchHandle{};
        entry.chunks_sig = S_total;
        entry.h_ik_chunks.reserve(chunks.size());

        const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
        const float idx_ws = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
        const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};
        const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t_base) * 256ull;
        const uint64_t k_base = k_slice_addr(sl, mi);
        const uint64_t v_base = v_slice_addr(sl, mi);
        const uint64_t ik_base = ik_slice_addr(sl, mi);

        auto sp = std::make_unique<DirectPlan>(*rt_);
        auto pbm = std::make_unique<PlanBuilder>(*sp);
        entry.h_qkv = pbm->alloc_addr_patch();
        entry.h_pos_0 = pbm->alloc_addr_patch();
        entry.h_q_0 = pbm->alloc_addr_patch();
        entry.h_k_0 = pbm->alloc_addr_patch();
        entry.h_v_0 = pbm->alloc_addr_patch();
        entry.h_ikw_0 = pbm->alloc_addr_patch();
        entry.h_kn_w = pbm->alloc_addr_patch();
        entry.h_kn_b = pbm->alloc_addr_patch();
        entry.h_ik_0 = pbm->alloc_addr_patch();
        entry.h_x_attn = pbm->alloc_addr_patch();
        entry.h_qn_w = pbm->alloc_addr_patch();
        entry.h_qn_b = pbm->alloc_addr_patch();
        entry.h_wq = pbm->alloc_addr_patch();

        const auto s_cm = pbm->alloc_sob();
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t_base) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 4u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 4u),
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle cm_h[5] = {entry.h_qkv, entry.h_pos_0, entry.h_q_0, entry.h_k_0, entry.h_v_0};
        const uint32_t s_cm_nv[1] = {0u};
        pbm->tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 4u, 1, 1, 1}, 0, 24u, SobHandle{}, s_cm, 0xa, cm_h);

        const auto s_ik = pbm->alloc_sob();
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_strided(sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull, DType::BF16, 2,
                               {128u, 4u, 1, 1, 1}, {1u, 132u, 0, 0, 0}),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_base + uint64_t(pos0) * 128ull * 2ull, DType::BF16, 128u, 4u),
        };
        const AddrPatchHandle ik_h[4] = {entry.h_ikw_0, entry.h_kn_w, entry.h_kn_b, entry.h_ik_0};
        pbm->tpc(k_.layernorm, t_ik, s_idx_eps, {4u, 1, 1, 1, 1}, 0, 4u, s_cm, s_ik, 0xa, ik_h);

        const auto s_qin = pbm->alloc_sob();
        DirectTpcTensor t_qin[4] = {
            tpc_tensor_2d(sc_.x_attn + uint64_t(t_base) * H * 2ull, DType::BF16, H, 4u),
            tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
            tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
            tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 4u),
        };
        const AddrPatchHandle qin_h[4] = {entry.h_x_attn, entry.h_qn_w, entry.h_qn_b, AddrPatchHandle{}};
        pbm->tpc(k_.layernorm, t_qin, s_idx_eps, {4u, 1, 1, 1, 1}, 0, 4u, s_ik, s_qin, 0xa, qin_h);
        const auto s_iq = pbm->alloc_sob();
        const std::array<AddrPatchHandle, 4> wq_h = {AddrPatchHandle{}, entry.h_wq, AddrPatchHandle{}, AddrPatchHandle{}};
        pbm->mme(require_mme("m5_t4_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq, wq_h);

        uint32_t off_k = 0;
        uint32_t mme_in_plan = 1u;  // m5_t4_idx_wq already emitted in plan 0
        SobHandle s_cur = s_iq;
        AddrPatchHandle cur_h_ikw{};
        AddrPatchHandle cur_h_pos{};
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const uint32_t csz = chunks[ci];
            if (!cur_h_ikw.valid()) {
                cur_h_ikw = pbm->alloc_addr_patch();
                cur_h_pos = pbm->alloc_addr_patch();
            }
            const auto h_c = pbm->alloc_addr_patch();
            entry.h_ik_chunks.push_back(h_c);
            entry.h_ik_plan_idx.push_back(entry.plans.size());
            const auto s_raw = pbm->alloc_sob();
            const std::array<AddrPatchHandle, 4> sc_h = {AddrPatchHandle{}, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
            pbm->mme(require_mme("m5_t4_idx_sc_" + std::to_string(csz)),
                     sc_.idx_iq, ik_base + uint64_t(off_k) * 128ull * 2ull,
                     sc_.idx_raw_f32, s_cur, s_raw, sc_h);
            ++mme_in_plan;
            const bool split_after = (mme_in_plan >= 16u);
            const SobHandle s_sc = split_after ? SobHandle{} : pbm->alloc_sob();
            const uint32_t s_idx_p[2] = {f32_bits(idx_ws), off_k};
            DirectTpcTensor t_is[5] = {
                tpc_tensor_3d(sc_.idx_raw_f32, DType::F32, csz, cfg_.index_heads, 4u),
                tpc_tensor_2d(sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull, DType::BF16, 132u, 4u),
                tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(off_k) * 2ull, DType::I16, 2,
                                   {csz, 4u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(off_k / 128u) * 2ull, DType::I16, 2,
                                   {csz / 128u, 4u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
            };
            const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
            pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 4u, 1, 1, 1}, 0, 24u, s_raw, s_sc, 0xa, ish);
            off_k += csz;
            if (split_after) {
                entry.h_ikw_plan.push_back(cur_h_ikw);
                entry.h_pos_plan.push_back(cur_h_pos);
                pbm.reset();
                sp->prepare();
                entry.plans.push_back(std::move(sp));
                sp = std::make_unique<DirectPlan>(*rt_);
                pbm = std::make_unique<PlanBuilder>(*sp);
                cur_h_ikw = AddrPatchHandle{};
                cur_h_pos = AddrPatchHandle{};
                s_cur = SobHandle{};
                mme_in_plan = 0u;
            } else {
                s_cur = s_sc;
            }
        }
        entry.h_ikw_plan.push_back(cur_h_ikw);
        entry.h_pos_plan.push_back(cur_h_pos);

        // Tail: 1 batched QK + 1 batched PV (Wave V2.1b, 2 MMEs). Keep the conservative 8-MME
        // split guard so the trailing plan still has headroom for the tail activations.
        if (mme_in_plan + 8u > 16u) {
            pbm.reset();
            sp->prepare();
            entry.plans.push_back(std::move(sp));
            sp = std::make_unique<DirectPlan>(*rt_);
            pbm = std::make_unique<PlanBuilder>(*sp);
            entry.h_ikw_plan.push_back(AddrPatchHandle{});
            entry.h_pos_plan.push_back(AddrPatchHandle{});
            s_cur = SobHandle{};
        }

        // Batched T=4, W=6 pure-VPU top-2048: 4x radix (lo -> hist -> lo -> hist -> lo) -> bm -> emit
        SobHandle s_tk_prev = s_cur;
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            const uint64_t part_in = (pass & 1u) ? sc_.idx_topk_hist : sc_.idx_topk_lo;
            const uint64_t part_out = (pass & 1u) ? sc_.idx_topk_lo : sc_.idx_topk_hist;
            const auto s_next = pbm->alloc_sob();
            DirectTpcTensor t_r[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, S_total, 4u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, S_total / 128u, 4u),
                tpc_tensor_3d(part_in, DType::I32, 64u, 6u, 4u),
                tpc_tensor_3d(part_out, DType::I32, 64u, 6u, 4u),
            };
            const uint32_t s_pass[1] = {pass};
            pbm->tpc(k_.idx_topk2048_dec_vpu_radix, t_r, s_pass, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_next);
            s_tk_prev = s_next;
        }
        const auto s_bm = pbm->alloc_sob();
        {
            DirectTpcTensor t_bm[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, S_total, 4u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, S_total / 128u, 4u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 6u, 4u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, S_total / 16u, 4u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_bm);
        }
        const auto s_tk = pbm->alloc_sob();
        {
            DirectTpcTensor t_em[4] = {
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, S_total / 128u, 4u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 6u, 4u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, S_total / 16u, 4u),
                tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 4u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_bm, s_tk);
        }

        const auto s_gt = pbm->alloc_sob();
        entry.h_k_tail = pbm->alloc_addr_patch();
        entry.h_v_tail = pbm->alloc_addr_patch();
        const AddrPatchHandle gt_h[5] = {entry.h_k_tail, entry.h_v_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        DirectTpcTensor t_gt[5] = {
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 4u),
            tpc_tensor_3d(sc_.mqa_k_sel, DType::BF16, D, 2048u, 4u),
            tpc_tensor_3d(sc_.mqa_v_sel, DType::BF16, D, 2048u, 4u),
        };
        pbm->tpc(k_.mqa_gather_kv, t_gt, {}, {128u * 4u, 1, 1, 1, 1}, 0, 24u, s_tk, s_gt, 0xa, gt_h);

        // Wave V2.1b: one 3D batched QK (B=4 tokens) replaces the 4 per-token MMEs.
        entry.h_q_tail = pbm->alloc_addr_patch();
        const auto s_qk = pbm->alloc_sob();
        pbm->mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 4u, "qk", 2048u)),
                 sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull,
                 sc_.mqa_k_sel, sc_.mqa_scores_f32, s_gt, s_qk,
                 {entry.h_q_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_sm = pbm->alloc_sob();
        entry.h_pos_tail = pbm->alloc_addr_patch();
        DirectTpcTensor t_sm[3] = {
            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc * 4u, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc * 4u, 1u),
        };
        const AddrPatchHandle smh[3] = {AddrPatchHandle{}, entry.h_pos_tail, AddrPatchHandle{}};
        pbm->tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc * 4u, 1, 1, 1, 1}, 0, std::min(NH_loc * 4u, 24u), s_qk, s_sm, 0xa, smh);
        // Wave V2.1b: one 3D batched PV (B=4 tokens) replaces the 4 per-token MMEs.
        entry.h_o_tail = pbm->alloc_addr_patch();
        pbm->mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 4u, "pv", 2048u)),
                 sc_.mqa_probs_bf16, sc_.mqa_v_sel,
                 sc_.mqa_o + uint64_t(t_base) * uint64_t(mq_loc) * 2ull,
                 s_sm, SobHandle{},
                 {AddrPatchHandle{}, AddrPatchHandle{}, entry.h_o_tail, AddrPatchHandle{}});
        pbm.reset();
        sp->prepare();
        entry.plans.push_back(std::move(sp));
    }

    // Patch ALL dynamic addresses for this (sl, mi, t_base, pos0) call.
    const uint64_t k_base = k_slice_addr(sl, mi);
    const uint64_t v_base = v_slice_addr(sl, mi);
    const uint64_t ik_base = ik_slice_addr(sl, mi);
    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t_base) * 256ull;

    patch_addr(*entry.plans[0], entry.h_qkv, sc_.mqa_qkv + uint64_t(t_base) * uint64_t(mqkv_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_pos_0, p_tok_addr);
    patch_addr(*entry.plans[0], entry.h_q_0, sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_k_0, k_base);
    patch_addr(*entry.plans[0], entry.h_v_0, v_base);
    patch_addr(*entry.plans[0], entry.h_ikw_0, sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_kn_w, w.idx_k_norm_w);
    patch_addr(*entry.plans[0], entry.h_kn_b, w.idx_k_norm_b);
    patch_addr(*entry.plans[0], entry.h_ik_0, ik_base + uint64_t(pos0) * 128ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_x_attn, sc_.x_attn + uint64_t(t_base) * H * 2ull);
    patch_addr(*entry.plans[0], entry.h_qn_w, w.idx_q_norm_w);
    patch_addr(*entry.plans[0], entry.h_qn_b, w.idx_q_norm_b);
    patch_addr(*entry.plans[0], entry.h_wq, w.idx_wq);

    for (size_t si = 0; si < entry.plans.size(); ++si) {
        if (entry.h_ikw_plan[si].valid()) {
            patch_addr(*entry.plans[si], entry.h_ikw_plan[si], sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull);
            patch_addr(*entry.plans[si], entry.h_pos_plan[si], p_tok_addr);
        }
    }
    uint32_t off_k = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        patch_addr(*entry.plans[entry.h_ik_plan_idx[ci]], entry.h_ik_chunks[ci],
                   ik_base + uint64_t(off_k) * 128ull * 2ull);
        off_k += chunks[ci];
    }
    patch_addr(*entry.plans.back(), entry.h_k_tail, k_base);
    patch_addr(*entry.plans.back(), entry.h_v_tail, v_base);
    patch_addr(*entry.plans.back(), entry.h_pos_tail, p_tok_addr);
    patch_addr(*entry.plans.back(), entry.h_q_tail, sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans.back(), entry.h_o_tail, sc_.mqa_o + uint64_t(t_base) * uint64_t(mq_loc) * 2ull);

    if (rt_->device_tick_enabled()) {
        const std::string tag = "m5_mqa_dsa4_m" + std::to_string(mi) + "_t" + std::to_string(t_base);
        for (auto& pl : entry.plans) pl->rebind_tick_slots(tag);
    }

    for (auto& pl : entry.plans) cur_seg.push_back(pl.get());
    if (tp_world_ > 1) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        cur_seg.clear();
        run_tp_segments(segs);
        segs.clear();
    } else {
        rt_->run_chain(cur_seg);
        cur_seg.clear();
    }
}

void Mistral5Engine::run_cached_decode(std::span<const uint32_t> slots_pad,
                                       std::span<const int32_t> tokens_pad,
                                       uint32_t n_real,
                                       std::vector<int32_t>* out_next,
                                       std::vector<float>* out_logits_batch) {
    const uint32_t T = uint32_t(tokens_pad.size());
    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2;
    const uint32_t V_loc = vocab_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);

    // 1. Single-call PDMA scatter upload for tokens_pad, pos_vals, and unified GDP state-bank indices.
    std::array<uint32_t, kMaxBatch> pos_vals{};
    std::array<int32_t, kMaxBatch> in_sb{};
    std::array<int32_t, kMaxBatch> out_sb{};
    std::vector<int> b_layer(max_slots_ + 1u, 0);
    for (uint32_t s = 0; s < max_slots_; ++s) b_layer[s] = slots_[s].state_bank;
    for (uint32_t t = 0; t < T; ++t) {
        pos_vals[t] = slots_[slots_pad[t]].pos;
        if (t < n_real) {
            const uint32_t sl = slots_pad[t];
            const int b_in = b_layer[sl];
            const int b_out = (b_in + 1) % M5SlotState::kStateBanks;
            in_sb[t] = int32_t(sb_index(sl, b_in));
            out_sb[t] = int32_t(sb_index(sl, b_out));
            b_layer[sl] = b_out;
        } else {
            in_sb[t] = int32_t(sb_index(dummy_slot_, 0));
            out_sb[t] = int32_t(sb_index(dummy_slot_, 1 + int(t % 4u)));
        }
    }
    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(3u + size_t(T));
    xfers.push_back({tokens_pad.data(), sc_.tok_ids, T * 4u});
    xfers.push_back({in_sb.data(), sc_.gdp_in_sb, T * 4u});
    xfers.push_back({out_sb.data(), sc_.gdp_out_sb, T * 4u});
    for (uint32_t t = 0; t < T; ++t) {
        xfers.push_back({&pos_vals[t], sc_.pos0 + uint64_t(t) * 256ull, 4u});
    }
    rt_->pdma_h2d_scatter_sync(xfers);

    // 2. Ensure cached chain, patch dynamic MQA KV addresses, assemble chain/segments (0 GDP patches!).
    ScopedM5PlanPin dec_pin(this, grp_bit_idx(kGrpDecode0 + decode_bucket_idx(T)) | grp_bit(kGrpMqaTok) | grp_bit(kGrpDsaTok));
    auto& cc = ensure_decode_chain(T);
    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> segs;
    cur_seg.reserve(2u + cfg_.blocks * 3u + n_mqa_ * T);

    cur_seg.push_back(cc.embed.get());

    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        cur_seg.push_back(cc.pre_plans[b].get());
        if (cfg_.mixer_types[b] == M5MixerKind::SparseMQA) {
            const uint32_t mi = uint32_t(mqa_idx_[b]);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t sl = slots_pad[t];
                const uint32_t p = pos_vals[t];
                const uint32_t avail = p + 1u;
                if (avail <= cfg_.index_topk) {
                    auto& mp = ensure_mqa_tok_plan(mi, t, mqa_kv_bucket(avail));
                    patch_addr(*mp.plan, mp.h_k, k_slice_addr(sl, mi));
                    patch_addr(*mp.plan, mp.h_v, v_slice_addr(sl, mi));
                    patch_addr(*mp.plan, mp.h_ik, ik_slice_addr(sl, mi) + uint64_t(p) * 128ull * 2ull);
                    cur_seg.push_back(mp.plan.get());
                } else {
                    emit_mqa_tok_dsa(sl, mi, t, p, cur_seg, segs);
                }
            }
        }
        cur_seg.push_back(cc.post_mix_plans[b].get());
        if (is_tp) {
            const uint64_t mix_ag = cc.mix_ag_buf[b];
            const uint64_t mix_send = inplace_ag ? (mix_ag + uint64_t(tp_rank_) * size_t(T) * H * 2ull) : sc_.upd_a;
            segs.push_back(TpSegment{std::move(cur_seg), mix_send, sc_.ar_recv, size_t(T) * H, true, mix_ag});
            cur_seg.clear();
            cur_seg.push_back(cc.post_mix_ar_plans[b].get());
        }
        if (cc.ffn_plans[b]) {
            cur_seg.push_back(cc.ffn_plans[b].get());
            if (is_tp) {
                const uint64_t ffn_ag = cc.ffn_ag_buf[b];
                if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
                    const uint64_t dense_send = inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * size_t(T) * H * 2ull) : sc_.upd_a;
                    segs.push_back(TpSegment{std::move(cur_seg), dense_send, sc_.ar_recv, size_t(T) * H, true, ffn_ag});
                } else {
                    const uint64_t moe_send = inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * size_t(T) * ar_moe_dim * 2ull) : sc_.ar_send;
                    segs.push_back(TpSegment{std::move(cur_seg), moe_send, sc_.ar_recv, size_t(T) * ar_moe_dim, true, ffn_ag});
                }
                cur_seg.clear();
                cur_seg.push_back(cc.ffn_post_ar_plans[b].get());
            }
        }
    }
    for (const auto& lp : cc.lmhead_plans) cur_seg.push_back(lp.get());

    // 3. Execute entire 40-layer pass (TP=1 zero-comm chain, TP>1 Tier-2 HCL AG segments).
    if (is_tp) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        run_tp_segments(segs);
    } else {
        rt_->run_chain(cur_seg);
    }

    // 4. Advance ONLY real slots 0..n_real-1 (never mutate dummy_slot_!).
    for (uint32_t i = 0; i < n_real; ++i) {
        const uint32_t sl = slots_pad[i];
        slots_[sl].state_bank = (slots_[sl].state_bank + 1) % M5SlotState::kStateBanks;
        slots_[sl].pos += 1u;
        slots_[sl].has_last_h = false;
    }

    // 5. Download requested outputs.
    if (is_tp) {
        if (out_logits_batch) {
            if (n_real == 1u) {
                comm_->all_gather(sc_.logits_lo, sc_.logits_full, V_loc, hcclFloat32);
                comm_->synchronize();
                out_logits_batch->resize(V);
                rt_->download_sync(sc_.logits_full, out_logits_batch->data(), size_t(V) * 4u);
            } else {
                comm_->all_gather(sc_.logits_lo, sc_.logits_gather, size_t(n_real) * V_loc, hcclFloat32);
                comm_->synchronize();
                std::vector<float> gat(size_t(tp_world_) * size_t(n_real) * V_loc);
                rt_->download_sync(sc_.logits_gather, gat.data(), gat.size() * 4u);
                out_logits_batch->resize(size_t(n_real) * V);
                for (int r = 0; r < tp_world_; ++r) {
                    for (uint32_t b = 0; b < n_real; ++b) {
                        const float* src = gat.data() + (size_t(r) * n_real + b) * V_loc;
                        std::memcpy(out_logits_batch->data() + size_t(b) * V + size_t(r) * V_loc,
                                    src, size_t(V_loc) * 4u);
                    }
                }
            }
        }
        if (out_next) {
            extract_argmax_from_topk(T, n_real, *out_next);
        }
    } else if (T == 1u) {
        if (out_logits_batch) {
            out_logits_batch->resize(V);
            rt_->download_sync(sc_.logits_full, out_logits_batch->data(), size_t(V) * 4u);
        }
        if (out_next) {
            extract_argmax_from_topk(T, n_real, *out_next);
        }
    } else if (out_logits_batch) {
        std::vector<float> lo(size_t(n_real) * VH), hi(size_t(n_real) * VH);
        rt_->download_sync(sc_.logits_lo, lo.data(), size_t(n_real) * VH * 4u);
        rt_->download_sync(sc_.logits_hi, hi.data(), size_t(n_real) * VH * 4u);
        out_logits_batch->resize(size_t(n_real) * V);
        for (uint32_t b = 0; b < n_real; ++b) {
            std::memcpy(out_logits_batch->data() + size_t(b) * V, lo.data() + size_t(b) * VH, size_t(VH) * 4u);
            std::memcpy(out_logits_batch->data() + size_t(b) * V + VH, hi.data() + size_t(b) * VH, size_t(VH) * 4u);
        }
        if (out_next) {
            out_next->resize(n_real);
            for (uint32_t b = 0; b < n_real; ++b) {
                const float* row_lo = lo.data() + size_t(b) * VH;
                const float* row_hi = hi.data() + size_t(b) * VH;
                float best_v = row_lo[0];
                int32_t best_i = 0;
                for (uint32_t v = 1; v < VH; ++v) {
                    if (row_lo[v] > best_v) { best_v = row_lo[v]; best_i = int32_t(v); }
                }
                for (uint32_t v = 0; v < VH; ++v) {
                    if (row_hi[v] > best_v) { best_v = row_hi[v]; best_i = int32_t(VH + v); }
                }
                (*out_next)[b] = best_i;
            }
        }
    } else if (out_next) {
        extract_argmax_from_topk(T, n_real, *out_next);
    }
}

void Mistral5Engine::decode_batch_sampled(std::span<const uint32_t> slots,
                                          std::span<const int32_t> tokens,
                                          std::span<const M5MtpSampleConfig> sample_cfgs,
                                          std::vector<int32_t>& out_next) {
    const uint32_t B = uint32_t(slots.size());
    if (B == 0u || B != uint32_t(tokens.size()) || B != uint32_t(sample_cfgs.size()) || B > kMaxBatch) {
        throw std::invalid_argument("mistral5: decode_batch_sampled invalid batch size");
    }
    for (uint32_t i = 0; i < B; ++i) {
        if (slots[i] >= max_slots_) throw std::out_of_range("mistral5: decode_batch_sampled slot out of range");
        if (slots_[slots[i]].pos + 1u > kv_cap_) throw std::runtime_error("mistral5: decode_batch_sampled exceeds kv_cap");
        ensure_slot_kv_cap(slots[i], slots_[slots[i]].pos + 1u);
    }
    const uint32_t T_pad = pad_decode_batch(B);
    std::vector<uint32_t> s_pad(T_pad, dummy_slot_);
    std::vector<int32_t> t_pad(T_pad, tokens[0]);
    for (uint32_t i = 0; i < B; ++i) {
        s_pad[i] = slots[i];
        t_pad[i] = tokens[i];
    }
    run_cached_decode(std::span<const uint32_t>(s_pad.data(), T_pad),
                      std::span<const int32_t>(t_pad.data(), T_pad),
                      B, nullptr, nullptr);

    std::vector<M5TopKCert> certs;
    download_topk_certs(T_pad, B, certs);
    const bool is_tp = (tp_world_ > 1);
    const uint32_t V = cfg_.vocab;
    out_next.assign(B, 0);

    std::vector<uint8_t> need_fb(B, 0u);
    std::vector<std::vector<std::pair<float, int32_t>>> dists;
    std::vector<double> sums;
    std::vector<size_t> keeps;
    int32_t any_fb = 0;
    if (tp_rank_ == 0) {
        dists.resize(B);
        sums.assign(B, 0.0);
        keeps.assign(B, 0u);
        for (uint32_t i = 0; i < B; ++i) {
            const auto& scfg = sample_cfgs[i];
            if (scfg.temperature <= 1e-4f) {
                out_next[i] = argmax_from_cert(certs[i]);
                continue;
            }
            if (!build_filtered_dist_from_cert(certs[i], size_t(V), scfg.temperature,
                                               int(scfg.top_k), scfg.top_p,
                                               dists[i], sums[i], keeps[i], scfg.min_p)) {
                need_fb[i] = 1u;
                any_fb = 1;
            }
        }
    }
    if (is_tp) {
        coord_->bcast_i32(tp_rank_, &any_fb, 1u);
    }
    if (any_fb != 0) {
        std::vector<float> fb_logits;
        download_batch_logits(T_pad, B, fb_logits);
        if (tp_rank_ == 0) {
            for (uint32_t i = 0; i < B; ++i) {
                if (!need_fb[i]) continue;
                const auto& scfg = sample_cfgs[i];
                build_filtered_dist_from_logits(fb_logits.data() + size_t(i) * size_t(V), size_t(V),
                                                scfg.temperature, int(scfg.top_k), scfg.top_p,
                                                dists[i], sums[i], keeps[i], scfg.min_p);
            }
        }
    }
    if (tp_rank_ == 0) {
        for (uint32_t i = 0; i < B; ++i) {
            const auto& scfg = sample_cfgs[i];
            if (scfg.temperature <= 1e-4f) continue;
            std::mt19937_64 rng(splitmix64_dec(scfg.seed));
            out_next[i] = sample_filtered_dist(dists[i], sums[i], keeps[i], rng);
        }
    }
    if (is_tp) {
        coord_->bcast_i32(tp_rank_, out_next.data(), B);
    }
}

}  // namespace g2m
