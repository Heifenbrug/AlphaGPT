"""A/B of scoring variants over several symbols and seeds, judged on held-out months.

    python assess\\ab_multi.py EURUSD_M1 GBPUSD_M1 USDJPY_M1 --steps 1000 --seeds 0 1 2 3 \\
        --variants V0 V1 V1T V1T2 V0T2 V1T2E

Each run trains from scratch with the fast version (GPU, CUDA graphs) the way the farm's 1-minute
lanes run (logic screen, generation masks, dedupe, real cost 0.4 bp a side), then the best
formula and the elite pool are scored on the held-out months the training never saw (no cost
and real cost). Runs are appended to work/abm/runs.jsonl as they finish, so the script can be
stopped and started again; the summary goes to work/abm/summary.json.

Variants (all experiments; V0 is the scoring in use):
  V0     the original scoring
  V1     gates act on |score| (INVARIANTS I6-I8): a "reward" raises a negative score, a penalty lowers it
  T      turnover penalty from mean turnover 0.003 a bar, slope 30, on the training AND the
         validation score (the reference: from 0.2, slope 3, training score only)
  T2     the same from 0.001, slope 100 (stronger)
  E      the entropy floor with a gradient (INVARIANTS I10): LAMBDA * relu(1.0 - entropy)
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "assess"))
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))
import setup_ref as S  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ab_train import holdout  # noqa: E402

REAL_COST = {"EURUSD": 0.00004, "GBPUSD": 0.00004, "USDJPY": 0.00004, "AUDUSD": 0.00005, "GBPCHF": 0.00007}
T_MILD = (0.003, 30.0, True)
T_STRONG = (0.001, 100.0, True)
VARIANTS = {
    "V0": {},
    "V1": {"sign_aware": True},
    "V1T": {"sign_aware": True, "turnover": T_MILD},
    "V1T2": {"sign_aware": True, "turnover": T_STRONG},
    "V0T2": {"turnover": T_STRONG},
    "V1T2E": {"sign_aware": True, "turnover": T_STRONG, "ent_floor_grad": True},
    "V1E": {"sign_aware": True, "ent_floor_grad": True},
    "V0E": {"ent_floor_grad": True},
}
KEYS = ("best_none_%", "best_real_%", "best_turnover", "elite_mean_none_%", "elite_mean_real_%",
        "elite_share_positive_real", "elite_share_positive_none", "elite_mean_turnover", "restarts",
        "entropy_below_1_share")


def one_run(name, bundle, full, variant, seed, steps, cost):
    from model_core.config import ModelConfig
    from turbo.engine import TurboEngine
    sym = name.split("_")[0]
    T = bundle["target_ret"].shape[1]
    d = HERE / "work" / "abm" / f"{name}_{variant}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    os.chdir(d)
    fails = S.configure(bundle, cost=cost, steps=steps)
    ModelConfig.DEVICE = torch.device("cuda")
    S.seed_all(seed)
    eng = TurboEngine(data_manager=S.BundleData(bundle, "cuda"), target_symbol=sym, policy="graph",
                      screen=fails, history_every=10 ** 9, ckpt_every=10 ** 9, **VARIANTS[variant])
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        eng.train(0, steps, verbose_header=False)
    secs = time.perf_counter() - t0
    elite = [e[2] for e in sorted(eng._elite_pool, reverse=True)]
    fmls = ([eng.best_formula] if eng.best_formula else []) + elite
    h = holdout(fmls, full, T, cost)
    nb = 1 if eng.best_formula else 0
    ent = np.array(eng.training_history.get("entropy", []), dtype=float)
    run = {"data": name, "variant": variant, "seed": seed, "steps": steps, "seconds": round(secs, 1),
           "best_formula": eng.best_formula, "best_score": float(eng.best_score), "restarts": eng._restart_count,
           "entropy_below_1_share": round(float((ent < 1.0).mean()), 3) if len(ent) else None,
           "entropy_mean": round(float(ent.mean()), 3) if len(ent) else None}
    if nb:
        run.update({f"best_{k}": round(v[0], 4) for k, v in h.items()})
    for k, v in h.items():
        el = np.array(v[nb:])
        run[f"elite_mean_{k}"] = round(float(el.mean()), 4) if len(el) else None
    run["elite_share_positive_none"] = round(float((np.array(h["none_%"][nb:]) > 0).mean()), 3)
    run["elite_share_positive_real"] = round(float((np.array(h["real_%"][nb:]) > 0).mean()), 3)
    run["elite"] = {"formulas": elite, "none_%": [round(x, 4) for x in h["none_%"][nb:]],
                    "real_%": [round(x, 4) for x in h["real_%"][nb:]],
                    "turnover": [round(x, 5) for x in h["turnover"][nb:]]}
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return run


def summarize(runs, variants):
    out = {"by_variant": {}, "by_symbol": {}, "vs_V0": {}}
    for v in variants:
        rs = [r for r in runs if r["variant"] == v]
        if rs:
            out["by_variant"][v] = {"runs": len(rs), **{k: round(float(np.mean([r[k] for r in rs if r.get(k) is not None])), 4)
                                                       for k in KEYS if any(r.get(k) is not None for r in rs)}}
    for name in sorted({r["data"] for r in runs}):
        out["by_symbol"][name] = {}
        for v in variants:
            rs = [r for r in runs if r["variant"] == v and r["data"] == name]
            if rs:
                out["by_symbol"][name][v] = {k: round(float(np.mean([r[k] for r in rs if r.get(k) is not None])), 4)
                                             for k in ("best_real_%", "elite_mean_real_%", "elite_mean_none_%",
                                                       "elite_mean_turnover", "restarts")}
    base = {(r["data"], r["seed"]): r for r in runs if r["variant"] == "V0"}
    for v in variants:
        if v == "V0":
            continue
        pairs = [(r, base[(r["data"], r["seed"])]) for r in runs if r["variant"] == v and (r["data"], r["seed"]) in base]
        if not pairs:
            continue
        res = {"pairs": len(pairs)}
        for k in ("elite_mean_real_%", "best_real_%", "elite_mean_none_%"):
            dd = np.array([a[k] - b[k] for a, b in pairs if a.get(k) is not None and b.get(k) is not None])
            if len(dd):
                rng = np.random.default_rng(0)
                boot = [rng.choice(dd, len(dd)).mean() for _ in range(4000)]
                res[k] = {"mean_diff": round(float(dd.mean()), 4), "wins": int((dd > 0).sum()), "of": len(dd),
                          "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}
        out["vs_V0"][v] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--variants", nargs="+", default=["V0", "V1", "V1T", "V1T2", "V0T2", "V1T2E"])
    ap.add_argument("--out", default="abm")
    a = ap.parse_args()
    outdir = HERE / "work" / a.out
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / "runs.jsonl"
    runs = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    done = {(r["data"], r["variant"], r["seed"], r["steps"]) for r in runs}
    for name in a.names:
        sym, tf = name.split("_")
        bundle = S.load_bundle(name)
        full = S.load_bundle(f"{sym}FULL_{tf}")
        for seed in a.seeds:
            for v in a.variants:
                if (name, v, seed, a.steps) in done:
                    continue
                run = one_run(name, bundle, full, v, seed, a.steps, REAL_COST[sym])
                runs.append(run)
                with log.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(run) + "\n")
                print(json.dumps({k: run.get(k) for k in ("data", "variant", "seed", "seconds", "restarts",
                                                           "best_real_%", "elite_mean_real_%", "elite_mean_none_%",
                                                           "elite_mean_turnover", "entropy_below_1_share")}), flush=True)
        del bundle, full
        gc.collect()
    runs = [r for r in runs if r["steps"] == a.steps and r["variant"] in a.variants]
    summ = summarize(runs, a.variants)
    (outdir / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ["by_variant"], indent=1))
    print(json.dumps(summ["vs_V0"], indent=1))


if __name__ == "__main__":
    main()
