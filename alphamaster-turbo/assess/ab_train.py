"""End-to-end A/B: train with the original scoring and with sign-aware gates (INVARIANTS.md I6-I8),
same seeds, then judge what each training picked on the held-out months it never saw.

    python assess\\ab_train.py EURUSD_M1 --steps 1000 --seeds 0 1 2 3

Per run: the best formula and the 60 elite formulas at the end; their held-out return with no
cost and at the real cost (0.4 bp a side), and held-out Sharpe. Writes work/ab_<NAME>.json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))
import setup_ref as S  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def holdout(formulas, full, T, cost, dev="cuda"):
    from model_core.backtest import estimate_periods_per_year
    from turbo.fasteval import ExprCache, normalize_rows
    feat = full["feat"].to(dev)
    ret = full["target_ret"].to(dev)[0]
    Tf = ret.shape[0]
    ppy = estimate_periods_per_year(full["time"])
    c = ExprCache(feat, budget_bytes=1 << 30)
    roots = [c.compile(list(f)) for f in formulas]
    c.ensure([r for r in roots if r is not None])
    res = normalize_rows(torch.stack([c.value(r) for r in roots]))
    pos = torch.tanh(res)
    pos = torch.where(pos.abs() >= 0.05, pos, torch.zeros_like(pos))
    prev = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, :-1]], 1)
    to = (pos - prev).abs()
    h = slice(T, Tf - 2)
    gross = pos[:, h] * ret[h]
    net = gross - to[:, h] * cost
    return {"none_%": (gross.sum(1) * 100).tolist(), "real_%": (net.sum(1) * 100).tolist(),
            "sharpe_real": (net.mean(1) / net.std(1).clamp(min=1e-12) * math.sqrt(ppy)).tolist(),
            "turnover": to[:, h].mean(1).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--cost", type=float, default=0.00004)
    a = ap.parse_args()
    bundle = S.load_bundle(a.name)
    full = S.load_bundle(a.name.replace("EURUSD_", "EURUSDFULL_"))
    T = bundle["target_ret"].shape[1]
    fails = S.configure(bundle, cost=a.cost, steps=a.steps)
    from model_core.config import ModelConfig
    from turbo.engine import TurboEngine
    ModelConfig.DEVICE = torch.device("cuda")
    runs = []
    for seed in a.seeds:
        for sign_aware in (False, True):
            d = HERE / "work" / "ab" / f"{a.name}_s{seed}_{'fixed' if sign_aware else 'orig'}"
            d.mkdir(parents=True, exist_ok=True)
            os.chdir(d)
            S.seed_all(seed)
            eng = TurboEngine(data_manager=S.BundleData(bundle, "cuda"), target_symbol="EURUSD", policy="graph",
                              screen=fails, history_every=10 ** 9, ckpt_every=10 ** 9, sign_aware=sign_aware)
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                eng.train(0, a.steps, verbose_header=False)
            elite = [e[2] for e in sorted(eng._elite_pool, reverse=True)]
            fmls = ([eng.best_formula] if eng.best_formula else []) + elite
            h = holdout(fmls, full, T, a.cost)
            nb = 1 if eng.best_formula else 0
            run = {"seed": seed, "scoring": "fixed" if sign_aware else "original", "seconds": round(time.perf_counter() - t0, 1),
                   "best_formula": eng.best_formula, "best_score": float(eng.best_score), "restarts": eng._restart_count}
            if nb:
                run.update({f"best_{k}": round(v[0], 3) for k, v in h.items()})
            for k, v in h.items():
                el = np.array(v[nb:])
                run[f"elite_mean_{k}"] = round(float(el.mean()), 3) if len(el) else None
            run["elite_share_positive_none"] = round(float((np.array(h["none_%"][nb:]) > 0).mean()), 3)
            runs.append(run)
            print(json.dumps(run), flush=True)
    summ = {}
    for sc in ("original", "fixed"):
        rs = [r for r in runs if r["scoring"] == sc]
        summ[sc] = {k: round(float(np.mean([r[k] for r in rs if r.get(k) is not None])), 3)
                    for k in ("best_none_%", "best_real_%", "best_sharpe_real", "elite_mean_none_%",
                              "elite_mean_real_%", "elite_mean_sharpe_real", "elite_share_positive_none")}
    out = {"data": a.name, "steps": a.steps, "seeds": a.seeds, "runs": runs, "mean": summ}
    (HERE / "work" / f"ab_{a.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
