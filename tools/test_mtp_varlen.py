#!/usr/bin/env python3
"""Offline CPU verification suite for A6 (Zero-repack mtp2.conf.proj + 4-card discrete-bucket MTPVarlen).

Verifies without Gaudi2 hardware:
1. mtp2.conf.proj confidence math (BF16 h_before_norm + markov_w1 dot product, scalar/tuple
   G2M_MTP_CONF_TEMP scaling, [-60, 60] clamping, sigmoid) and g2m_sigmoid approximation bounds.
2. Greedy cumprod(p_i) prefix scheduling against discrete 4-card verify buckets {32,48,64,80,96}.
3. DP4 shm sync algorithms (complex, simple, max, disable), including idle & prefill-heavy ranks.
4. Lossless speculative sampling distribution invariance across truncated prefixes K_s in {0..5}.
5. Static guard check on tpc/kernels/dsv41_conf_head_gaudi2.c (table-free) and tpc/CMakeLists.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
import random
import re
import struct
import sys
from typing import Sequence


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_bf16_rne(x: float) -> int:
    b = f32_to_bits(x)
    if (b & 0x7FFFFFFF) > 0x7F800000:
        return ((b >> 16) | 0x0040) & 0xFFFF
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_quant(x: float) -> float:
    return bits_to_f32((f32_to_bf16_rne(x) & 0xFFFF) << 16)


def g2m_expf_ref(x: float) -> float:
    # Matches tpc/kernels/g2m_math_gaudi2.h polynomial Cody-Waite expf
    xc = max(-88.0, min(88.0, float(x)))
    inv_ln2 = 1.4426950408889634
    kf = math.floor(xc * inv_ln2 + 0.5)
    k = int(kf)
    r = xc - kf * 0.693145751953125 - kf * 1.428606765330187e-6
    poly = 1.0 + r * (
        1.0 + r * (
            0.5 + r * (
                0.1666666716337204 + r * (
                    0.0416666679084301 + r * (
                        0.008333333767950535 + r * 0.0013888889225199819
                    )
                )
            )
        )
    )
    return math.ldexp(poly, k)


def g2m_sigmoid_ref(x: float) -> float:
    return 1.0 / (1.0 + g2m_expf_ref(-x))


def compute_conf_prob(
    h_streams: Sequence[Sequence[float]],  # [4][5120]
    pre_mix: Sequence[float],              # [4]
    markov_emb: Sequence[float],           # [256]
    conf_w: Sequence[float],               # [5376]
    temp: float,
    use_hw_sigmoid: bool = True,
) -> float:
    assert len(h_streams) == 4 and len(pre_mix) == 4
    assert len(markov_emb) == 256 and len(conf_w) == 5376
    assert temp > 0.0
    acc = 0.0
    for d in range(5120):
        s = (
            pre_mix[0] * h_streams[0][d]
            + pre_mix[1] * h_streams[1][d]
            + pre_mix[2] * h_streams[2][d]
            + pre_mix[3] * h_streams[3][d]
        )
        hb = bf16_quant(s)
        acc += hb * bf16_quant(conf_w[d])
    for m in range(256):
        acc += bf16_quant(markov_emb[m]) * bf16_quant(conf_w[5120 + m])
    scaled = acc * (1.0 / temp)
    clamped = max(-60.0, min(60.0, scaled))
    return g2m_sigmoid_ref(clamped) if use_hw_sigmoid else (1.0 / (1.0 + math.exp(-clamped)))


def parse_conf_temps(raw: str | None) -> list[float]:
    if not raw:
        return [1.0] * 5
    if "," not in raw:
        t = float(raw)
        if not math.isfinite(t) or t <= 0.0:
            raise ValueError("G2M_MTP_CONF_TEMP must be > 0")
        return [max(t, 1e-6)] * 5
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 5 or any(not math.isfinite(x) or x <= 0.0 for x in parts):
        raise ValueError("G2M_MTP_CONF_TEMP tuple must have 5 positive elements")
    return [max(x, 1e-6) for x in parts]


DEFAULT_4CARD_CURVE: list[tuple[int, float]] = [
    (32, 67.0),
    (48, 74.5),
    (64, 82.0),
    (80, 89.5),
    (96, 97.1),
]


@dataclass
class RankProposal:
    min_required_q: int
    local_max_q: int
    local_best_q: int
    expected: list[float]
    times: list[float]
    cum_queue: list[tuple[float, int]]


class PyMTPVarlenScheduler:
    """Exact Python mirror of include/g2m/mtp_varlen.hpp."""

    def __init__(
        self,
        curve: list[tuple[int, float]] | None = None,
        dp_sync: str = "complex",
    ) -> None:
        self.curve = list(curve or DEFAULT_4CARD_CURVE)
        self.dp_sync = dp_sync

    @staticmethod
    def _select_best_index(benefits: Sequence[float], costs: Sequence[float]) -> int:
        best_tp = 0.0
        best = 0
        for i, (b, c) in enumerate(zip(benefits, costs)):
            if c <= 0.0 or not math.isfinite(c):
                continue
            tp = b / c
            if tp > best_tp:
                best_tp = tp
                best = i
        return best

    def prepare_rank(
        self,
        b_local: int,
        active_mask: Sequence[int] | None,
        is_prefill: Sequence[int] | None,
        fixed_len: Sequence[int] | None,
        conf_probs: Sequence[float] | None,
    ) -> RankProposal:
        min_req = 0
        queue: list[tuple[float, int]] = []
        for s in range(b_local):
            if active_mask is not None and not active_mask[s]:
                continue
            if is_prefill is not None and is_prefill[s]:
                take = max(1, min(6, int(fixed_len[s]))) if fixed_len is not None else 6
                min_req += take
                continue
            min_req += 1
            cum = 1.0
            for k in range(5):
                p = 1.0 if conf_probs is None else max(0.0, min(1.0, float(conf_probs[s * 5 + k])))
                cum *= p
                queue.append((cum, s))

        # Python Timsort is stable; sort descending by cum, ascending by slot tie-break
        queue.sort(key=lambda item: (-item[0], item[1]))
        local_max = min_req + len(queue)
        cur_exp = float(min_req)
        local_q = min_req
        graph_idx = 0
        expected: list[float] = []
        times: list[float] = []

        for target_q, base_ms in self.curve:
            if min_req == 0:
                expected.append(0.0)
                times.append(float(base_ms))
                continue
            if target_q < min_req:
                expected.append(0.0)
                times.append(float("inf"))
                continue
            capped_q = min(target_q, local_max)
            while local_q < capped_q:
                cur_exp += float(queue[local_q - min_req][0])
                local_q += 1
            while graph_idx + 1 < len(self.curve) and local_q > self.curve[graph_idx][0]:
                graph_idx += 1
            expected.append(cur_exp)
            times.append(float(self.curve[graph_idx][1]))

        best_idx = self._select_best_index(expected, times)
        return RankProposal(
            min_required_q=min_req,
            local_max_q=local_max,
            local_best_q=self.curve[best_idx][0],
            expected=expected,
            times=times,
            cum_queue=queue,
        )

    def _round_up_bucket(self, q: int) -> int:
        for bq, _ in self.curve:
            if bq >= q:
                return bq
        return max(q, self.curve[-1][0])

    def sync_target_q(self, all_ranks: Sequence[RankProposal]) -> int:
        if len(all_ranks) <= 1 or self.dp_sync == "disable":
            return max(all_ranks[0].local_best_q, all_ranks[0].min_required_q)
        max_min_q = max(r.min_required_q for r in all_ranks)
        min_best_q = min(r.local_best_q for r in all_ranks)
        max_best_q = max(r.local_best_q for r in all_ranks)

        if self.dp_sync == "max":
            return self._round_up_bucket(max(max_best_q, max_min_q))
        if self.dp_sync == "simple":
            choices = sorted(r.local_best_q for r in all_ranks)
            mid = choices[len(choices) // 2]
            return self._round_up_bucket(max(mid, max_min_q))

        min_q = max(min_best_q, max_min_q)
        max_q = max(min_q, max_best_q)
        indices = [i for i, (bq, _) in enumerate(self.curve) if min_q <= bq <= max_q]
        if not indices:
            return self._round_up_bucket(max(max_best_q, max_min_q))
        sum_exp = [sum(r.expected[i] for r in all_ranks) for i in indices]
        max_t = [max(r.times[i] for r in all_ranks) for i in indices]
        rel = self._select_best_index(sum_exp, max_t)
        return self.curve[indices[rel]][0]

    @staticmethod
    def assign_verify_lens(
        b_local: int,
        active_mask: Sequence[int] | None,
        is_prefill: Sequence[int] | None,
        fixed_len: Sequence[int] | None,
        prop: RankProposal,
        target_q: int,
    ) -> list[int]:
        vlen = []
        for s in range(b_local):
            if active_mask is not None and not active_mask[s]:
                vlen.append(0)
            elif is_prefill is not None and is_prefill[s]:
                vlen.append(max(1, min(6, int(fixed_len[s]))) if fixed_len is not None else 6)
            else:
                vlen.append(1)
        best_bsz = min(target_q, prop.local_max_q)
        extra = max(0, min(best_bsz - prop.min_required_q, len(prop.cum_queue)))
        for i in range(extra):
            s = prop.cum_queue[i][1]
            if vlen[s] < 6:
                vlen[s] += 1
        return vlen


def test_confidence_projection_math() -> None:
    rng = random.Random(42)
    h = [[bf16_quant(rng.uniform(-1.5, 1.5)) for _ in range(5120)] for _ in range(4)]
    pre_mix = [0.25, -0.5, 1.25, 0.5]
    mk = [bf16_quant(rng.uniform(-1.0, 1.0)) for _ in range(256)]
    conf_w = [bf16_quant(rng.uniform(-0.08, 0.08)) for _ in range(5376)]

    # Scalar & tuple temperature parsing
    assert parse_conf_temps(None) == [1.0] * 5
    assert parse_conf_temps("1.25") == [1.25] * 5
    assert parse_conf_temps("0.5,0.8,1.0,1.5,2.0") == [0.5, 0.8, 1.0, 1.5, 2.0]
    for bad in ("0", "-1.0", "1,2,3"):
        try:
            parse_conf_temps(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    p_hw = compute_conf_prob(h, pre_mix, mk, conf_w, temp=1.0, use_hw_sigmoid=True)
    p_exact = compute_conf_prob(h, pre_mix, mk, conf_w, temp=1.0, use_hw_sigmoid=False)
    assert abs(p_hw - p_exact) < 1e-6, f"sigmoid drift {abs(p_hw - p_exact)}"

    # Zero weights -> dot=0 -> p=0.5 exactly
    p_zero = compute_conf_prob(h, pre_mix, mk, [0.0] * 5376, temp=0.7, use_hw_sigmoid=True)
    assert abs(p_zero - 0.5) < 1e-6

    # Clamping bounds [-60, 60] at extreme dots (never overflows/underflows to NaN)
    huge_w = [1.0] * 5120 + [0.0] * 256
    const_h = [[10.0] * 5120, [0.0] * 5120, [0.0] * 5120, [0.0] * 5120]
    p_pos = compute_conf_prob(const_h, [1.0, 0.0, 0.0, 0.0], [0.0] * 256, huge_w, temp=0.1)
    p_neg = compute_conf_prob(const_h, [-1.0, 0.0, 0.0, 0.0], [0.0] * 256, huge_w, temp=0.1)
    assert math.isfinite(p_pos) and 1.0 - 1e-12 <= p_pos <= 1.0
    assert math.isfinite(p_neg) and 0.0 <= p_neg <= 1e-12

    # Monotonicity wrt temperature when dot > 0
    pos_h = [[0.01] * 5120, [0.0] * 5120, [0.0] * 5120, [0.0] * 5120]
    p_cold = compute_conf_prob(pos_h, [1.0, 0, 0, 0], [0.0] * 256, huge_w, temp=10.0)
    p_hot = compute_conf_prob(pos_h, [1.0, 0, 0, 0], [0.0] * 256, huge_w, temp=100.0)
    assert p_cold > p_hot > 0.5


def test_greedy_cumprod_and_bucket_selection() -> None:
    sched = PyMTPVarlenScheduler()

    # Workload A: 4 very high confidence slots + 12 low confidence slots on B_local=16
    probs_mixed: list[float] = []
    for s in range(16):
        if s < 4:
            probs_mixed.extend([0.97, 0.96, 0.95, 0.94, 0.92])
        else:
            probs_mixed.extend([0.25, 0.20, 0.15, 0.10, 0.05])
    prop = sched.prepare_rank(16, None, None, None, probs_mixed)
    assert prop.min_required_q == 16
    assert prop.local_max_q == 96
    # High-confidence slots yield ~5 extra tokens each -> optimal bucket strictly < 96!
    assert prop.local_best_q in (32, 48), f"Unexpected bucket {prop.local_best_q}"
    vlen = sched.assign_verify_lens(16, None, None, None, prop, prop.local_best_q)
    assert sum(vlen) == prop.local_best_q
    assert all(vlen[s] == 6 for s in range(4)), f"High-conf slots not max: {vlen[:4]}"
    assert all(1 <= vlen[s] <= 2 for s in range(4, 16)), f"Low-conf slots bloated: {vlen[4:]}"

    # Verify throughput beats full static T_ver=96 on mixed workload
    idx_best = [b for b, _ in DEFAULT_4CARD_CURVE].index(prop.local_best_q)
    tp_varlen = prop.expected[idx_best] / prop.times[idx_best]
    tp_full96 = prop.expected[-1] / prop.times[-1]
    assert tp_varlen > tp_full96 * 1.15, f"Expected >15% speedup, got {tp_varlen/tp_full96:.3f}x"

    # Workload B: uniformly very high confidence -> selects bucket 96, all slots get vlen=6
    probs_high = [0.95, 0.93, 0.90, 0.88, 0.85] * 16
    prop_hi = sched.prepare_rank(16, None, None, None, probs_high)
    assert prop_hi.local_best_q == 96
    vlen_hi = sched.assign_verify_lens(16, None, None, None, prop_hi, 96)
    assert vlen_hi == [6] * 16

    # Prefix ordering check on random confidence probabilities with ties
    rng = random.Random(7)
    probs_rand = [rng.choice([0.1, 0.5, 0.5, 0.9]) for _ in range(16 * 5)]
    prop_r = sched.prepare_rank(16, None, None, None, probs_rand)
    for bq in (32, 48, 64, 80, 96):
        vr = sched.assign_verify_lens(16, None, None, None, prop_r, bq)
        assert sum(vr) == bq and all(1 <= v <= 6 for v in vr)
        # Check cumprod monotonicity across queue
        for i in range(1, len(prop_r.cum_queue)):
            assert prop_r.cum_queue[i - 1][0] >= prop_r.cum_queue[i][0]


def test_dp4_sync_consensus_and_edges() -> None:
    sched_complex = PyMTPVarlenScheduler(dp_sync="complex")
    sched_simple = PyMTPVarlenScheduler(dp_sync="simple")
    sched_max = PyMTPVarlenScheduler(dp_sync="max")

    hi = [0.95, 0.94, 0.93, 0.92, 0.90] * 16
    mid = [0.90, 0.70, 0.50, 0.30, 0.10] * 16
    lo = [0.15, 0.10, 0.05, 0.05, 0.05] * 16

    # Heterogeneous DP4 ranks: 1 moderate (best=64) + 3 low (best=32) -> complex finds global optimum 48
    ranks = [
        sched_complex.prepare_rank(16, None, None, None, mid),
        sched_complex.prepare_rank(16, None, None, None, lo),
        sched_complex.prepare_rank(16, None, None, None, lo),
        sched_complex.prepare_rank(16, None, None, None, lo),
    ]
    assert ranks[0].local_best_q == 64
    assert ranks[1].local_best_q == 32
    q_complex = sched_complex.sync_target_q(ranks)
    q_simple = sched_simple.sync_target_q(ranks)
    q_max = sched_max.sync_target_q(ranks)
    assert q_simple == 32
    assert q_complex == 48
    assert q_max == 64
    assert q_simple <= q_complex < q_max

    # Idle rank + prefill-heavy rank edge case (prefill raises min_required_q to 48)
    act_idle = [0] * 16
    pf_flags = [1] * 8 + [0] * 8
    pf_len = [6] * 8 + [0] * 8  # min_req = 48 + 8 = 56 -> rounds up to >= 64
    r0 = sched_complex.prepare_rank(16, act_idle, None, None, hi)
    r1 = sched_complex.prepare_rank(16, [1] * 16, pf_flags, pf_len, mid)
    r2 = sched_complex.prepare_rank(16, [1] * 16, None, None, lo)
    r3 = sched_complex.prepare_rank(16, [1] * 16, None, None, lo)
    assert r0.min_required_q == 0 and r1.min_required_q == 56
    q_pf = sched_complex.sync_target_q([r0, r1, r2, r3])
    assert q_pf >= 64
    v_idle = sched_complex.assign_verify_lens(16, act_idle, None, None, r0, q_pf)
    v_pf = sched_complex.assign_verify_lens(16, [1] * 16, pf_flags, pf_len, r1, q_pf)
    assert v_idle == [0] * 16
    assert v_pf[:8] == [6] * 8 and sum(v_pf) <= q_pf


def test_lossless_spec_sampling_varlen() -> None:
    rng = random.Random(2026)
    vocab = 16
    # Non-uniform target distribution at pos 0..5
    p_dist = []
    for _ in range(6):
        w = [rng.random() ** 2 + 0.02 for _ in range(vocab)]
        s = sum(w)
        p_dist.append([x / s for x in w])
    draft_probs = [rng.random() ** 1.5 + 0.02 for _ in range(vocab)]
    ds = sum(draft_probs)
    draft_probs = [x / ds for x in draft_probs]

    def sample_from(dist: Sequence[float]) -> int:
        r = rng.random()
        acc = 0.0
        for i, p in enumerate(dist):
            acc += p
            if r <= acc:
                return i
        return len(dist) - 1

    trials = 120_000
    for max_draft in (0, 1, 3, 5):
        counts_pos0 = [0] * vocab
        for _ in range(trials):
            draft5 = [sample_from(draft_probs) for _ in range(5)]
            emitted = []
            for k in range(max_draft):
                dk = draft5[k]
                p_dk = p_dist[k][dk]
                if rng.random() < p_dk:
                    emitted.append(dk)
                    continue
                rem = max(0.0, 1.0 - p_dk)
                t = rng.random() * rem
                picked = 0
                for v in range(vocab):
                    if v == dk:
                        continue
                    picked = v
                    t -= p_dist[k][v]
                    if t <= 0.0:
                        break
                emitted.append(picked)
                break
            else:
                emitted.append(sample_from(p_dist[max_draft]))
            assert 1 <= len(emitted) <= max_draft + 1
            counts_pos0[emitted[0]] += 1

        max_err = max(abs(counts_pos0[v] / trials - p_dist[0][v]) for v in range(vocab))
        assert max_err < 0.006, f"max_draft={max_draft} broke marginal distribution: err={max_err:.5f}"


def test_tpc_kernel_static_guards() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    kpath = root / "tpc" / "kernels" / "dsv41_conf_head_gaudi2.c"
    cpath = root / "tpc" / "CMakeLists.txt"
    ksrc = kpath.read_text(encoding="utf-8")
    cm = cpath.read_text(encoding="utf-8")
    assert "dsv41_conf_head_gaudi2" in cm
    for banned in ("lookup", "CALC_FP_SPECIAL", "__tan", "v_f32_sin", "v_f32_cos", "v_f32_log2"):
        assert not re.search(rf"\b{banned}\b", ksrc, re.IGNORECASE), f"Banned op {banned} in {kpath}"
    assert "g2m_sigmoid" in ksrc
    assert "-60.0f" in ksrc and "60.0f" in ksrc


def main() -> int:
    tests = [
        ("confidence_projection_math", test_confidence_projection_math),
        ("greedy_cumprod_and_bucket_selection", test_greedy_cumprod_and_bucket_selection),
        ("dp4_sync_consensus_and_edges", test_dp4_sync_consensus_and_edges),
        ("lossless_spec_sampling_varlen", test_lossless_spec_sampling_varlen),
        ("tpc_kernel_static_guards", test_tpc_kernel_static_guards),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"All {len(tests)}/{len(tests)} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
