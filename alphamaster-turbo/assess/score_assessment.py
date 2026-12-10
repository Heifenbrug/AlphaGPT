"""How much do the scoring problems of INVARIANTS.md (I6-I9) matter? Original vs corrected scoring,
judged by what the formulas then do on the held-out months the training never saw.

    python assess\\score_assessment.py EURUSD_M1 --steps 500 --sample 6000

1. Train with turbo (graph policy, GPU) for --steps steps, farm switches, real cost; every formula
   the training evaluated is recorded with the step it first appeared.
2. For a sample of them, on the training file:
     V0  original:  IC gate x1.15 / x0.75, OOS gate x mult, on scores that may be negative
     V1  sign-aware: the same multipliers applied to |score| (s + (m - 1)|s|): identical for
         positive scores, and for negative ones a "reward" really raises the score
     V2  V1 with the 20-bar gap between training and validation slices that WF_GAP intends
   (the correlation penalty has the same sign problem but depends on the factor pool at the
   time; it is left out of the comparison).
3. On the full file (training + held-out months), each formula's held-out return and Sharpe at
   the real cost and at no cost.
4. Which scoring orders formulas more like their held-out results, both for selection (val
   score: best formula and elite pool) and for the learning signal (train score = reward).
Writes work/assess_<NAME>.json.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import contextlib
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))
import setup_ref as S  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))


def boot_diff(x, y0, y1, n=500, seed=0):
    """95 % interval of spearman(y1, x) - spearman(y0, x) by resampling formulas."""
    rng = np.random.default_rng(seed)
    x, y0, y1 = map(np.asarray, (x, y0, y1))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        d.append(spearman(y1[i], x[i]) - spearman(y0[i], x[i]))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def folds_with_gap(T, n_folds=5, gap=20):
    f = (T - gap * (n_folds - 1)) // n_folds
    out = []
    for k in range(1, n_folds):
        ts = (k - 1) * (f + gap)
        out.append({"train_start": ts, "train_end": ts + f, "val_start": ts + f + gap, "val_end": ts + 2 * f + gap, "gap": gap})
    return out


def components(sc, res, folds):
    """Per fold: training score before the IC gate, IC on train / val, validation base score,
    OOS Sortino. Same arithmetic as BatchScorer / MT5Backtest.evaluate_fold."""
    ret = sc.ret
    pos = torch.tanh(res)
    pos = torch.where(pos.abs() >= sc.min_abs, pos, torch.zeros_like(pos))
    prev = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, :-1]], dim=1)
    turnover = (pos - prev).abs()
    pnl = pos * ret - turnover * sc.cost
    rows = {k: [] for k in ("tr", "ic_t", "mo_v", "oos", "ic_v")}
    for f in folds:
        s, e, vs, ve = f["train_start"], f["train_end"], f["val_start"], f["val_end"]
        mo_t, _ = sc._multi_objective(res[:, s:e], ret[s:e], pnl[:, s:e], pos[:, s:e])
        tr = mo_t - torch.clamp((turnover[:, s:e].mean(-1) - 0.2) * 3.0, min=0.0, max=3.0)
        mo_v, oos = sc._multi_objective(res[:, vs:ve], ret[vs:ve], pnl[:, vs:ve], pos[:, vs:ve])
        rows["tr"].append(tr.double())
        rows["ic_t"].append(sc._ic(res[:, s:e], ret[s:e]).double())
        rows["mo_v"].append(mo_v.double())
        rows["oos"].append(oos.double())
        rows["ic_v"].append(sc._ic(res[:, vs:ve], ret[vs:ve]).double())
    return {k: torch.stack(v).cpu().numpy() for k, v in rows.items()}       # [folds, U]


def scores(c, sign_aware: bool):
    def apply(s, m):
        return s + (m - 1.0) * np.abs(s) if sign_aware else s * m

    def ic_mult(ic):
        return np.where(ic > 0.01, 1.15, np.where(ic < -0.01, 0.75, 1.0))
    oos = c["oos"]
    mult = np.where(oos <= 0, np.maximum(0.1, 0.5 + oos * 0.4), np.minimum(1.2, 1.0 + oos * 0.1))
    train = apply(c["tr"], ic_mult(c["ic_t"])).mean(0)
    val = apply(apply(c["mo_v"], mult), ic_mult(c["ic_v"])).mean(0)
    return train, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--sample", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cost", type=float, default=0.00004)
    a = ap.parse_args()
    dev = "cuda"
    bundle = S.load_bundle(a.name)
    full = S.load_bundle(a.name.replace("EURUSD_", "EURUSDFULL_"))
    fails = S.configure(bundle, cost=a.cost, steps=a.steps)
    from model_core.config import ModelConfig
    from model_core.backtest import estimate_periods_per_year
    from turbo.engine import TurboEngine
    from turbo.fasteval import BatchScorer, ExprCache, normalize_rows
    ModelConfig.DEVICE = torch.device(dev)

    # 1. a training run, recording when each formula first appears
    out_dir = HERE / "work" / "assess" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)
    S.seed_all(a.seed)
    eng = TurboEngine(data_manager=S.BundleData(bundle, dev), target_symbol="EURUSD", policy="graph",
                      screen=fails, history_every=10 ** 9, ckpt_every=10 ** 9)
    first_seen: dict[tuple, int] = {}
    orig_eval = None

    def train():
        nonlocal orig_eval
        eng.train(0, 1, verbose_header=False)                 # builds the evaluator
        orig_eval = eng.evaluator.evaluate

        def recording(fmls, pool):
            step = len(eng.training_history["step"])
            for f in fmls:
                first_seen.setdefault(tuple(int(t) for t in f), step)
            return orig_eval(fmls, pool)
        eng.evaluator.evaluate = recording
        eng.train(1, a.steps, verbose_header=False)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        train()
    t_train = time.perf_counter() - t0

    # 2. sample of evaluated, non-screened formulas with a valid, non-constant output
    ev = eng.evaluator
    cand = [f for f in first_seen if not fails(list(f))]
    ok = []
    for f in cand:
        r = ev.cache.compile(list(f))
        s = ev.scores.get(r) if r is not None else None
        if s and s[0] == "ok":
            ok.append(f)
    rng = random.Random(a.seed)
    sample = ok if len(ok) <= a.sample else rng.sample(ok, a.sample)
    roots = [ev.cache.compile(list(f)) for f in sample]
    T = bundle["target_ret"].shape[1]
    sc = ev.scorer
    comp0, comp2 = {}, {}
    for i in range(0, len(roots), 256):
        res = ev.normalized(roots[i:i + 256]).float()
        for store, folds in ((comp0, ev.folds), (comp2, folds_with_gap(T))):
            c = components(sc, res, folds)
            for k, v in c.items():
                store.setdefault(k, []).append(v)
    comp0 = {k: np.concatenate(v, 1) for k, v in comp0.items()}
    comp2 = {k: np.concatenate(v, 1) for k, v in comp2.items()}
    tr0, val0 = scores(comp0, False)
    tr1, val1 = scores(comp0, True)
    tr2, val2 = scores(comp2, True)

    # 3. held-out months: the same formulas on the full file
    feat_f = full["feat"].to(dev)
    ret_f = full["target_ret"].to(dev)[0]
    Tf = ret_f.shape[0]
    ppy = estimate_periods_per_year(full["time"])
    cache_f = ExprCache(feat_f, budget_bytes=2 << 30)
    hold = {"real": [], "none": [], "sharpe_real": [], "long_share": []}
    for i in range(0, len(sample), 128):
        rts = [cache_f.compile(list(f)) for f in sample[i:i + 128]]
        cache_f.ensure(rts)
        res = normalize_rows(torch.stack([cache_f.value(r) for r in rts]))
        pos = torch.tanh(res)
        pos = torch.where(pos.abs() >= 0.05, pos, torch.zeros_like(pos))
        prev = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, :-1]], 1)
        to = (pos - prev).abs()
        h = slice(T, Tf - 2)                                   # held-out bars (last two have no target)
        gross = pos[:, h] * ret_f[h]
        net = gross - to[:, h] * a.cost
        hold["real"] += (net.sum(1) * 100).tolist()
        hold["none"] += (gross.sum(1) * 100).tolist()
        hold["sharpe_real"] += (net.mean(1) / net.std(1).clamp(min=1e-12) * math.sqrt(ppy)).tolist()
        hold["long_share"] += (pos[:, h] > 0).float().mean(1).tolist()
    H = np.array(hold["sharpe_real"])
    R = np.array(hold["real"])
    G = np.array(hold["none"])                                  # no cost: direction only

    # 4. how often the gates act on negative scores, and what each scoring would pick
    neg_tr = comp0["tr"] < 0
    ic_t = comp0["ic_t"]
    gated_t = np.abs(ic_t) > 0.01
    neg_v = comp0["mo_v"] < 0
    report = {
        "data": a.name, "steps": a.steps, "train_seconds": round(t_train, 1), "cost": a.cost,
        "formulas_evaluated": len(first_seen), "valid_sampled": len(sample), "holdout_bars": Tf - T - 2,
        "share_negative_train_fold_scores": round(float(neg_tr.mean()), 3),
        "share_ic_gate_on_negative_score": round(float((neg_tr & gated_t).mean()), 3),
        "share_ic_gate_inverted_reward_vs_punish": round(float((neg_tr & (ic_t > 0.01)).mean()), 3),
        "share_negative_val_base": round(float(neg_v.mean()), 3),
        "share_oos_gate_on_negative_val": round(float((neg_v & (comp0["oos"] <= 0)).mean()), 3),
        "rank_agreement_val_V0_V1": round(spearman(val0, val1), 3),
        "rank_agreement_train_V0_V1": round(spearman(tr0, tr1), 3),
        "holdout_median_sharpe_all": round(float(np.median(H)), 3),
        "holdout_share_positive_all": round(float((R > 0).mean()), 3),
        "holdout_share_positive_no_cost": round(float((G > 0).mean()), 3),
        "holdout_median_return_no_cost_%": round(float(np.median(G)), 3),
    }
    for nm, tr, vl in (("V0", tr0, val0), ("V1", tr1, val1), ("V2", tr2, val2)):
        o = np.argsort(-vl)
        report[f"{nm}_spearman_val_vs_holdout_sharpe"] = round(spearman(vl, H), 4)
        report[f"{nm}_spearman_train_vs_holdout_sharpe"] = round(spearman(tr, H), 4)
        neg = tr < 0
        report[f"{nm}_spearman_train_vs_holdout_among_negative"] = round(spearman(tr[neg], H[neg]), 4)
        report[f"{nm}_spearman_val_vs_holdout_no_cost"] = round(spearman(vl, G), 4)
        report[f"{nm}_spearman_train_vs_holdout_no_cost"] = round(spearman(tr, G), 4)
        for k in (1, 10, 60):
            report[f"{nm}_top{k}_by_val_holdout_no_cost_mean_%"] = round(float(G[o[:k]].mean()), 3)
            report[f"{nm}_top{k}_by_val_holdout_sharpe_mean"] = round(float(H[o[:k]].mean()), 3)
            report[f"{nm}_top{k}_by_val_holdout_return_mean_%"] = round(float(R[o[:k]].mean()), 3)
        report[f"{nm}_top60_val_overlap_with_V0"] = len(set(o[:60]) & set(np.argsort(-val0)[:60]))
    report["ci95_spearman_val_V1_minus_V0"] = boot_diff(H, val0, val1)
    report["ci95_spearman_val_V2_minus_V0"] = boot_diff(H, val0, val2)
    report["ci95_spearman_train_V1_minus_V0"] = boot_diff(H, tr0, tr1)
    report["ci95_spearman_val_V1_minus_V0_no_cost"] = boot_diff(G, val0, val1)
    report["ci95_spearman_train_V1_minus_V0_no_cost"] = boot_diff(G, tr0, tr1)
    (HERE / "work" / f"assess_{a.name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
