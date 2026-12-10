"""Implicit invariants of the training code: proved (by exhaustion or by a short argument checked
here) or refuted with a concrete counterexample.

    ..\\alphamaster\\.venv\\Scripts\\python.exe tests\\check_invariants.py

Writes work\\invariants.json; INVARIANTS.md explains each result. Reference code: ref/src.
"""
from __future__ import annotations

import json
import os
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = Path(os.environ["AMT_SRC"]).resolve() if os.environ.get("AMT_SRC") else HERE / "ref" / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import setup_ref as S  # noqa: E402
from model_core import ops as OPS  # noqa: E402
from model_core.backtest import MT5Backtest  # noqa: E402
from model_core.config import ModelConfig  # noqa: E402
from model_core.engine import AlphaEngine, ConstrainedSampler, _build_walk_forward_folds  # noqa: E402
from model_core.vm import StackVM  # noqa: E402
from model_core.vocab import FORMULA_VOCAB  # noqa: E402

NAMES = list(FORMULA_VOCAB.token_names)
OFF = FORMULA_VOCAB.operator_offset
RESULTS: dict[str, dict] = {}


def record(key, verdict, claim, evidence):
    RESULTS[key] = {"verdict": verdict, "claim": claim, "evidence": evidence}
    print(f"[{verdict}] {key}: {claim}\n    {evidence}")


# ── I1 / I2: the generation masks, by exhaustion over the sampler's state space ─

def sampler_state_space(block: bool):
    ConstrainedSampler.BANNED = frozenset()
    ConstrainedSampler.INFORMATIVE = None
    ConstrainedSampler.MIN_DISTINCT = 0
    if block:
        banned = {i for i, n in enumerate(NAMES) if n in ("SCALE", "JUMP")} | {NAMES.index("WILLR_14")}
        ConstrainedSampler.BANNED = frozenset(banned)
        ConstrainedSampler.INFORMATIVE = frozenset(set(range(OFF)) - banned)
        ConstrainedSampler.MIN_DISTINCT = 2
    vm = StackVM()
    s = ConstrainedSampler(FORMULA_VOCAB.size, OFF, vm.arity_map, vm.positive_only_ids)
    L = ModelConfig.MAX_FORMULA_LEN
    inf_list = sorted(s.INFORMATIVE) if s.INFORMATIVE is not None else []
    track = block
    # abstract state: (step, depth, infected chain capped at 3, distinct informative used capped at 2)
    start = (0, 0, 0, 0)
    seen, frontier = {start}, [start]
    fallback_states, bad_ends, finals = [], [], 0
    example = {}
    while frontier:
        nxt = []
        for st in frontier:
            si, depth, icl, u = st
            if si == L:
                finals += 1
                if depth != 1 or (track and u < 2):
                    bad_ends.append(st)
                continue
            used = set(inf_list[:u]) if track else None   # u distinct informative features used
            m = s.valid_mask(depth, si, L, torch.device("cpu"), infected_chain_len=icl, used=used)
            regular = m.clone()
            # valid_mask already applied the fallback if nothing fit; detect it by recomputing
            # the regular conditions: fallback == "every token keeping depth >= 1, not banned"
            fb = torch.tensor([depth + s.delta[t] >= 1 and t not in s.BANNED for t in range(s.vocab_size)])
            if bool(torch.equal(regular, fb)):
                # could also be a genuine regular mask equal to the fallback; re-check by hand
                rem = L - si
                any_regular = False
                for t in range(s.vocab_size):
                    nd = depth + s.delta[t]
                    if nd < 1 or t in s.BANNED:
                        continue
                    if 1 < nd - 2 * (rem - 1) or 1 > nd + (rem - 1):
                        continue
                    if icl >= 2 and t in s.infected_propagating_ids:
                        continue
                    if icl >= 3 and (t in s.infected_propagating_ids or t in s.positive_only_ids):
                        continue
                    if track:
                        short = 2 - len(used)
                        if short > 0:
                            k = short - (1 if (t in s.INFORMATIVE and t not in used) else 0)
                            if k > 0 and rem - 1 < k + max(0, -(-(nd + k - 1) // 2)):
                                continue
                    any_regular = True
                    break
                if not any_regular:
                    fallback_states.append(st)
            for t in range(s.vocab_size):
                if not bool(m[t]):
                    continue
                icl2 = min(3, s.update_infection(t, icl))
                if track and t in s.INFORMATIVE:
                    # informative features differ only in whether they are already used: one
                    # representative of each kind (inf_list[u] is new, inf_list[0] is used)
                    if t == inf_list[u]:
                        variants = [min(2, u + 1)]
                    elif u > 0 and t == inf_list[0]:
                        variants = [u]
                    else:
                        continue
                else:
                    variants = [u]
                for u2 in variants:
                    nst = (si + 1, depth + s.delta[t], icl2, u2)
                    if nst not in seen:
                        seen.add(nst)
                        nxt.append(nst)
                        example.setdefault(nst, (st, NAMES[t]))
        frontier = nxt
    return {"states": len(seen), "final_states": finals, "fallback_states": fallback_states[:5],
            "n_fallback": len(fallback_states), "bad_final_states": bad_ends[:5], "n_bad": len(bad_ends)}


def inv_sampler():
    for block in (False, True):
        r = sampler_state_space(block)
        cfg = "masks of --block-gen (SCALE/JUMP/WILLR_14 banned, >= 2 inputs)" if block else "original masks"
        ok = r["n_fallback"] == 0 and r["n_bad"] == 0
        record(f"I1_sampler_{'blockgen' if block else 'plain'}",
               "PROVED" if ok else "COUNTEREXAMPLE",
               f"[{cfg}] every sampled formula is a complete program (one value left)"
               + (" with >= 2 different informative inputs and no banned token" if block else "")
               + "; the 'nothing fits' fallback is never reached",
               f"exhaustive search over all {r['states']} reachable sampler states "
               f"(step, stack depth, infection chain, inputs used): fallback states {r['n_fallback']} "
               f"{r['fallback_states']}, bad final states {r['n_bad']} {r['bad_final_states']}")


# ── I3: scores depend on the output only (what the turbo cache relies on) ─────

def inv_output_only():
    g = torch.Generator().manual_seed(5)
    ok = True
    for name in ("ADD", "MUL", "TS_CORR_10", "COVARIANCE_10"):
        fn = dict((n, f) for n, f, _ in OPS.OPS_CONFIG)[name]
        for _ in range(50):
            a = torch.randn(1, 400, generator=g) * 10 ** float(torch.randint(-3, 4, (1,), generator=g))
            b = torch.randn(1, 400, generator=g).cumsum(1)
            ok &= torch.equal(fn(a, b), fn(b, a))
    record("I3_score_is_function_of_output", "PROVED" if ok else "COUNTEREXAMPLE",
           "a formula's reward and validation score depend only on its output series (plus the "
           "token-based repetition penalty and logic screen); ADD, MUL, TS_CORR_10, COVARIANCE_10 "
           "are bit-for-bit commutative",
           "by reading _eval_formula_task: fml is used only by _repetition_penalty and the screen, "
           "everything else is a function of vm.execute(fml); IEEE + and * commute, and the four "
           f"operators gave identical bits with swapped arguments on 200 random pairs: {ok}")


# ── I4-I6: score components that are constant or degenerate ──────────────────

def _outputs(n=400, T=6000, seed=3):
    b = S.load_bundle("EURUSD_H1")
    feat, ret = b["feat"][:, :, :T].contiguous(), b["target_ret"][:, :T].contiguous()
    S.configure(b, screen=False, block=False, dedupe=False)
    e = S.make_engine(dict(b, feat=feat, target_ret=ret))
    rng = random.Random(seed)
    V = FORMULA_VOCAB.size
    outs, fmls = [], []
    while len(outs) < n:
        toks, depth = [], 0
        for i in range(8):
            ch = [t for t in range(V) if 1 <= depth + e.sampler.delta[t] <= 8 - i]
            if i == 7:
                ch = [t for t in ch if depth + e.sampler.delta[t] == 1]
            t = rng.choice(ch)
            toks.append(t)
            depth += e.sampler.delta[t]
        r = e.vm.execute(toks, feat)
        if r is not None and float(r.std()) >= 1e-4:
            outs.append(r)
            fmls.append(toks)
    return e, feat, ret, outs, fmls


def inv_score_components(ctx):
    e, feat, ret, outs, fmls = ctx
    bt = e.bt
    tq = {bt._turnover_quality(torch.tanh(r).where(torch.tanh(r).abs() >= 0.05, torch.zeros_like(r))) for r in outs}
    mx = max(float(r.abs().max()) for r in outs)
    record("I4_turnover_quality_constant", "COUNTEREXAMPLE" if tq == {-2.0} else "HOLDS",
           "the 'trade frequency quality' term rewards about one trade a day (docstring)",
           f"it is -2.0 for every evaluated formula: outputs are clipped to |x| <= 3 (max seen {mx:.3f}), "
           f"so |position| = |tanh(x)| <= tanh(3) = {math.tanh(3):.5f} < 1 and int(position) is always 0, "
           f"so no 'trade' is ever counted. Values over {len(outs)} random formulas: {sorted(tq)}. "
           "In 'ftmo' scoring this is a constant -0.04 (0.02 x -2), never a signal.")
    ics = []
    for r in outs:
        v = bt._ts_ic_stability(r, ret)
        ics.append(v)
    share = sum(1 for v in ics if abs(abs(v) - 3.0) < 1e-12) / len(ics)
    record("I5_ts_ic_is_sign", "COUNTEREXAMPLE",
           "ts_ic_stability measures how stable the IC is (IC mean / IC std over symbols)",
           f"with one symbol the std of one IC is 0, so the value is IC / 1e-6 clipped to +-3: "
           f"{share:.1%} of {len(ics)} random formulas got exactly +-3 (the rest had |IC| < 3e-6 or a "
           "flat side). The term is 3 x sign(IC), a bonus/penalty of +-0.09 in 'ftmo'.")
    stab = {float(AlphaEngine._compute_ic(r, ret)[1].reshape(-1)[0]) for r in outs[:100]}
    record("I6_ic_stability_logged_zero", "COUNTEREXAMPLE" if stab == {0.0} else "HOLDS",
           "the 'ic_stability' series in the training history says something about the formulas",
           f"_compute_ic returns stability 0 when there are fewer than 2 symbols: values over 100 "
           f"formulas {sorted(stab)}")


# ── I7-I9: multiplicative gates on scores that can be negative ────────────────

def inv_multiplicative_gates(ctx):
    e, feat, ret, outs, fmls = ctx
    T = ret.shape[1]
    folds = _build_walk_forward_folds(T, 5, gap=20)
    neg_gate, oos_pairs, examples = 0, [], []
    for r in outs[:200]:
        f = folds[1]
        tr, vl = e.bt.evaluate_fold(r, ret, f["train_start"], f["train_end"], f["val_start"], f["val_end"])
        ic, _ = AlphaEngine._compute_ic(r[:, f["train_start"]:f["train_end"]], ret[:, f["train_start"]:f["train_end"]])
        if float(tr) < 0 and float(ic) > ModelConfig.IC_GATE_THRESH:
            neg_gate += 1
            if len(examples) < 2:
                examples.append((round(float(tr), 4), round(float(ic), 4), round(float(AlphaEngine._apply_ic_gate(tr, ic)), 4)))
    record("I7_ic_gate_rewards_predictive", "COUNTEREXAMPLE",
           "the IC gate rewards formulas whose IC is positive and punishes negative IC",
           f"it multiplies the score (x1.15 for IC > 0.01, x0.75 for IC < -0.01). Scores are mostly "
           f"negative early in training, and a negative score x1.15 gets worse: {neg_gate} of 200 random "
           f"formulas had a negative training score and positive IC, e.g. (score, IC, gated) {examples}. "
           "With equal negative scores a negative-IC formula outranks a positive-IC one.")
    bt = e.bt
    base = -2.0
    m_loss = max(0.1, 0.5 + (-1.0) * 0.4)
    m_win = min(1.2, 1.0 + 1.0 * 0.1)
    record("I8_oos_gate_punishes_losers", "COUNTEREXAMPLE",
           "the out-of-sample gate makes a formula that loses on the validation slice score lower",
           f"val = base x mult, mult = max(0.1, 0.5 + 0.4 OOS) if OOS Sortino <= 0 else min(1.2, 1 + 0.1 OOS). "
           f"For a negative base the order flips: base {base}, OOS Sortino -1 -> {base * m_loss:.2f}; "
           f"same base, OOS Sortino +1 -> {base * m_win:.2f}. The loser scores higher.")
    record("I9_corr_penalty_punishes_copies", "COUNTEREXAMPLE",
           "a formula correlated > 0.85 with the factor pool is penalised (x0.8)",
           "for a negative reward x0.8 is a bonus: -1.0 becomes -0.8. While scores are negative the "
           "penalty favours copies of pool factors, the opposite of its purpose.")


# ── I10: walk-forward gap ─────────────────────────────────────────────────────

def inv_gap():
    gaps = {}
    for T in range(10, 200_001):
        fs = _build_walk_forward_folds(T, 5, gap=20)
        g = fs[0]["gap"]
        gaps[g] = gaps.get(g, 0) + 1
    record("I10_walk_forward_gap", "COUNTEREXAMPLE",
           "train and validation slices are separated by WF_GAP = 20 bars (config P2-6: gap must cover "
           "the target horizon of 2 bars)",
           f"the gap is shrunk to (T - 5 floor(T/5)) // 5 when 5f + 80 > T, and T - 5f <= 4 always, so the "
           f"gap is 0 for every T: gaps seen for T = 10..200,000: {gaps}. Validation starts on the bar after "
           "training ends, while the target at the last training bar uses the next 2 bars' opens.")


# ── I11: the entropy floor ────────────────────────────────────────────────────

def inv_entropy_floor():
    torch.manual_seed(0)
    w = torch.randn(10, requires_grad=True)
    ent = -(torch.softmax(w, 0) * torch.log_softmax(w, 0)).sum()
    ent_val = ent.item()
    floor = ModelConfig.ENTROPY_FLOOR_LAMBDA * torch.tensor(ModelConfig.ENTROPY_FLOOR_THRESH - ent_val + 5.0)
    g1 = torch.autograd.grad(-0.5 * ent, w, retain_graph=True)[0]
    g2 = torch.autograd.grad(-0.5 * ent + floor, w)[0]
    record("I11_entropy_floor_pushes_exploration", "COUNTEREXAMPLE" if torch.equal(g1, g2) else "HOLDS",
           "'Fix 1': below entropy 1.0 a floor penalty lambda x (thresh - H) keeps exploration pressure",
           "the penalty is built with torch.tensor(float) from H.item(): a constant with no gradient, so the "
           f"update is bit-for-bit the same with or without it (gradients equal: {torch.equal(g1, g2)}). It only "
           "shifts the loss value, which nothing reads.")


# ── I12: output dedupe after a resume ─────────────────────────────────────────

def inv_dedupe_resume():
    ConstrainedSampler.BANNED, ConstrainedSampler.INFORMATIVE, ConstrainedSampler.MIN_DISTINCT = frozenset(), None, 0
    eng = AlphaEngine.__new__(AlphaEngine)
    vm = StackVM()
    eng.sampler = ConstrainedSampler(FORMULA_VOCAB.size, OFF, vm.arity_map, vm.positive_only_ids)
    eng.DEDUPE_OUTPUT = True
    out = torch.randn(1, 200)
    a = [3, 7, OFF + NAMES[OFF:].index("MAX")]
    b = [7, 3, OFF + NAMES[OFF:].index("MAX")]
    # state after load_checkpoint: the pool comes back, fingerprints are reset to {}
    eng._elite_pool, eng._elite_counter, eng._elite_fp, eng._elite_twins = [(1.0, 0, a, 0)], 1, {}, 0
    eng._update_elite_pool(1.2, b, 5, out)
    both = len(eng._elite_pool) == 2
    record("I12_dedupe_holds_after_resume", "COUNTEREXAMPLE" if both else "HOLDS",
           "with --dedupe no two elite formulas have the same output",
           "load_checkpoint resets the fingerprints, and a pool member is only fingerprinted when it is "
           f"scored again. MAX(3,7) restored from a checkpoint, then MAX(7,3) inserted: pool size "
           f"{len(eng._elite_pool)} (both kept: {both}). Also, a run that switched --dedupe on mid-way "
           "keeps the twins it already had (one long run did, 12-05).")


# ── I13: the normaliser's causality after the 12-05 O(T) change ───────────────

def inv_normalize_causal():
    g = torch.Generator().manual_seed(11)
    worst = 0.0
    for _ in range(200):
        T = 3000
        x = torch.randn(1, T, generator=g).cumsum(1) * (10 ** float(torch.randint(-2, 4, (1,), generator=g)))
        t = int(torch.randint(600, T - 2, (1,), generator=g))
        y = x.clone()
        y[:, t + 1:] = y[:, t + 1:] * 50 + 1e3
        d = (StackVM._normalize_output(x)[:, :t + 1] - StackVM._normalize_output(y)[:, :t + 1]).abs().max().item()
        worst = max(worst, d)
    record("I13_normalize_exactly_causal", "COUNTEREXAMPLE" if worst > 0 else "PROVED",
           "the final z-score at bar t uses bars <= t only (P2-8)",
           f"exactly causal in the original unfold version; the 12-05 O(T) version subtracts the whole "
           f"series' mean before its running sums, so later bars move earlier values by rounding only: "
           f"max change {worst:.2e} over 200 random series (z-scores are in [-3, 3]). Not a look-ahead "
           "that carries information, but not bit-exact causality either.")


# ── I14: every evaluated reward is finite ─────────────────────────────────────

def inv_finite():
    worst = []
    for mag in (1e30, 1e35, 1e36, 5e36, 1e37, 1e38):
        for flat in (True, False):
            x = torch.randn(1, 3000) * 1e-3
            x[0, 1500:1800] = mag if flat else mag * torch.rand(300)
            z = StackVM._normalize_output(x)
            worst.append(bool(torch.isfinite(z).all()))
    ok = all(worst)
    record("I14_normalize_finite", "HOLDS" if ok else "COUNTEREXAMPLE",
           "a finite formula output always normalises to finite z-scores (a NaN would reach the reward, "
           "the advantage and then every weight of the policy)",
           f"tested, not proved: windows of values up to 1e38 (flat and noisy), all finite: {ok}. DIV can "
           "reach ~1e13 x its input when y + 1e-6 is a few ulps from 0, and an infinite result is mapped to "
           "+-1 by the VM, so huge but finite outputs do occur.")


def main():
    torch.set_num_threads(4)
    inv_sampler()
    inv_output_only()
    ctx = _outputs()
    inv_score_components(ctx)
    inv_multiplicative_gates(ctx)
    inv_gap()
    inv_entropy_floor()
    inv_dedupe_resume()
    inv_normalize_causal()
    inv_finite()
    out = HERE / "work" / "invariants.json"
    out.write_text(json.dumps(RESULTS, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
