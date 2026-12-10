"""Before a real training starts: does turbo still behave like the code it runs against?

The research code keeps changing (12-05 alone: L5 in the masks). turbo re-implements three
things, so each run checks them against the live code first and refuses to start on a mismatch:
  - the masks (VecSampler and the CUDA-graph version vs ConstrainedSampler.valid_mask),
  - allows() (the elite-pool check),
  - the scores (TurboEvaluator vs AlphaEngine._eval_formula_task, with whatever screens
    run_core put on it), on formulas sampled under the masks from random logits, on this run's
    data and device, with the factor pool as it stands.
"""
from __future__ import annotations

import random

import torch

from . import REF_SRC  # noqa: F401


def run(engine, n_states: int = 600, n_formulas: int = 48, seed: int = 0, tol: float = 1e-4) -> dict:
    from model_core.config import ModelConfig
    from model_core.engine import _build_walk_forward_folds
    from .graphs import _mask
    from .sampler import VecSampler

    rng = random.Random(seed)
    s = engine.sampler
    cpu = torch.device("cpu")
    vs = VecSampler(s, cpu)
    L = ModelConfig.MAX_FORMULA_LEN
    inf = sorted(s.INFORMATIVE) if s.INFORMATIVE else []
    tracks = s._tracks() if hasattr(s, "_tracks") else (s.INFORMATIVE is not None and s.MIN_DISTINCT > 0)
    for _ in range(n_states):
        si, depth, icl = rng.randrange(L), rng.randrange(0, L + 1), rng.randrange(0, 5)
        used = set(rng.sample(inf, rng.randrange(0, 4))) if inf else set()
        ref = s.valid_mask(depth, si, L, cpu, infected_chain_len=icl, used=used if tracks else None)
        u = torch.zeros(1, s.vocab_size, dtype=torch.bool)
        for t in used:
            u[0, t] = True
        d, c = torch.tensor([depth]), torch.tensor([icl])
        if not torch.equal(ref, vs.mask(d, si, L, c, u)[0]) or not torch.equal(ref, _mask(vs, d, si, L, c, u)[0]):
            raise RuntimeError(f"turbo selfcheck: masks differ from the live code at step {si}, depth {depth}, "
                               f"chain {icl}, used {sorted(used)}")

    # formulas the live masks would produce, from random logits
    g = torch.Generator().manual_seed(seed)
    fmls = [[] for _ in range(n_formulas)]
    depth = [0] * n_formulas
    icl = [0] * n_formulas
    for si in range(L):
        lg = s.apply_mask_to_logits(torch.randn(n_formulas, s.vocab_size, generator=g) * 3, depth, si, L,
                                    infected_chain_lens=icl, histories=[f[:] for f in fmls])
        a = torch.multinomial(torch.softmax(lg, -1), 1, generator=g).squeeze(1)
        for b in range(n_formulas):
            t = int(a[b])
            fmls[b].append(t)
            depth[b] += s.delta[t]
            icl[b] = s.update_infection(t, icl[b])
    junk = [[rng.randrange(s.vocab_size) for _ in range(L)] for _ in range(n_formulas // 4)]
    for f in fmls + junk:
        if s.allows(f) != vs.allows(f):
            raise RuntimeError(f"turbo selfcheck: allows() differs from the live code on {f}")

    dev = getattr(engine, "eval_device", ModelConfig.DEVICE)
    # the live code runs on the same device, except on an Apple GPU (no float64): there on the CPU
    rdev = torch.device("cpu") if dev.type == "mps" else dev
    feat = engine.data_manager.feat_tensor.to(dev)
    ret = engine.data_manager.target_ret.to(dev)
    feat_r, ret_r = feat.to(rdev), ret.to(rdev)
    T = ret.shape[1]
    folds = _build_walk_forward_folds(T, engine.n_folds, gap=getattr(ModelConfig, "WF_GAP", 20))
    if engine.evaluator is None:
        from model_core.backtest import estimate_periods_per_year
        from .evaluator import TurboEvaluator
        try:
            engine.bt.periods_per_year = estimate_periods_per_year(engine.data_manager.raw_dict["time"])
        except Exception:
            pass
        engine.evaluator = TurboEvaluator(feat, ret, folds, True, engine.bt.cost_rate, engine.bt.periods_per_year,
                                          getattr(engine, "reward_mode", ModelConfig.REWARD_MODE),
                                          targets=getattr(engine, "targets", None), screen=engine.screen,
                                          budget_bytes=engine.cache_bytes, sign_aware=engine.sign_aware,
                                          turnover=getattr(engine, "turnover", None))
        engine.evaluator.want_fp = bool(engine.DEDUPE_OUTPUT)
    if getattr(engine, "reward_mode", "ftmo") == "volrisk":
        return _check_volrisk(engine, fmls, folds, n_states, tol)
    if engine.sign_aware or getattr(engine, "turnover", None):
        return {"masks": n_states, "formulas": len(fmls), "scores": "skipped (scoring experiment)"}
    pool = list(engine.factor_pool)
    got = engine.evaluator.evaluate(fmls, pool)
    pool_r = [(a, b, t.to(rdev)) for a, b, t in pool]
    gpu_got = None
    if dev.type == "mps":
        # Apple GPU: turbo's logic is checked on its CPU twin against the live code (strictly, as
        # everywhere); the GPU is checked against the twin: same statuses, and rounding-size
        # differences in most scores (12-06: 2.5 % of formulas beyond 1e-4; the best formula is
        # always re-scored on the CPU in training, TurboEngine._verify_best)
        engine._cpu_twin(feat, ret, folds)
        gpu_got, got = got, engine.verify.evaluate(fmls, pool_r)
    worst = 0.0
    saved_pool = engine.factor_pool        # the live code reads its correlation pool from the engine:
    engine.factor_pool = pool_r            # on the CPU with the data when the GPU is Apple's
    saved_cost = engine.bt.cost_rate       # and a per-bar cost (--price-cost) from its backtest
    if torch.is_tensor(saved_cost):
        engine.bt.cost_rate = saved_cost.to(rdev)
    try:
        with torch.no_grad():
            got_ref = [engine._eval_formula_task(i, f, feat_r, ret_r, folds, True, pool_r) for i, f in enumerate(fmls)]
    finally:
        engine.factor_pool = saved_pool
        engine.bt.cost_rate = saved_cost
    with torch.no_grad():
        for i, (f, gr) in enumerate(zip(fmls, got)):
            r = got_ref[i]
            if r["status"] != gr["status"]:
                raise RuntimeError(f"turbo selfcheck: status {gr['status']} vs live {r['status']} for {f}")
            if r["status"] == "ok":
                d = max(abs(float(r["reward"]) - gr["reward"]), abs(float(r["val_score"]) - gr["val_score"]))
                worst = max(worst, d)
                if d > tol:
                    raise RuntimeError(f"turbo selfcheck: score differs by {d:.2e} from the live code for {f}")
    out = {"masks": n_states, "formulas": len(fmls), "max_score_difference": worst}
    if gpu_got is not None:
        far, gworst = 0, 0.0
        for f, c, gg in zip(fmls, got, gpu_got):
            if c["status"] != gg["status"]:
                raise RuntimeError(f"turbo selfcheck: status {gg['status']} on the Apple GPU vs {c['status']} on the CPU for {f}")
            if c["status"] == "ok":
                d = max(abs(c["reward"] - gg["reward"]), abs(c["val_score"] - gg["val_score"]))
                gworst = max(gworst, d)
                far += d > tol
        if far > max(2, len(fmls) // 6):
            raise RuntimeError(f"turbo selfcheck: {far} of {len(fmls)} scores differ by more than {tol} "
                               f"between the Apple GPU and the CPU (more than rounding)")
        out.update({"reference_on": "cpu (turbo's CPU twin)", "gpu_vs_cpu_over_tol": far,
                    "gpu_vs_cpu_max_difference": gworst})
    return out


def _check_volrisk(engine, fmls, folds, n_states, tol) -> dict:
    """volrisk: the live engine has no such mode, so turbo's scores (before the per-step penalties) are
    compared with research/volforecast/factor_target.score_one on the same normalised outputs; on an Apple
    GPU that is the CPU twin's, and the GPU is then compared with the twin as for "ftmo"."""
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "volforecast"))
    import factor_target as ft
    gpu = engine.evaluator
    if gpu.cache.device.type == "mps":
        engine._cpu_twin(gpu.cache.feat, gpu.scorer.ret.unsqueeze(0), folds)
    ev = engine.verify if engine.verify is not None else gpu
    got = ev.evaluate(fmls, [])
    tg = engine.targets
    y, m, f = (np.asarray(tg[k].cpu().numpy() if hasattr(tg[k], "cpu") else tg[k]) for k in ("targets", "mask", "baseline"))
    kn = tg.get("known")
    kn = None if kn is None else np.asarray(kn.cpu().numpy() if hasattr(kn, "cpu") else kn)
    worst, n_ok = 0.0, 0
    for fml, g in zip(fmls, got):
        if g["status"] != "ok":
            continue
        _, tr, vl, *_ = ev.scores[g["root"]]
        out = ev.output(g["root"])[0].float().cpu().numpy()
        r_tr, r_vl = ft.score_one(out, y, m, f, folds, kn)
        d = max(abs(float(tr) - r_tr), abs(float(vl) - r_vl))
        worst = max(worst, d)
        n_ok += 1
        if d > tol:
            raise RuntimeError(f"turbo selfcheck (volrisk): score differs by {d:.2e} from factor_target.score_one for {fml}")
    res = {"masks": n_states, "formulas": len(fmls), "scored": n_ok, "volrisk_max_difference": worst,
           "reference": "volforecast/factor_target.score_one"}
    if ev is not gpu:
        gtol = tol * 100      # volrisk rewards are 100 x a correlation: 1e-4 of a correlation
        gg = gpu.evaluate(fmls, [])
        far, gworst = 0, 0.0
        for fml, c, x in zip(fmls, got, gg):
            if c["status"] != x["status"]:
                raise RuntimeError(f"turbo selfcheck: status {x['status']} on the Apple GPU vs {c['status']} on the CPU for {fml}")
            if c["status"] == "ok":
                d = max(abs(c["reward"] - x["reward"]), abs(c["val_score"] - x["val_score"]))
                gworst = max(gworst, d)
                far += d > gtol
        if far > max(2, len(fmls) // 6):
            raise RuntimeError(f"turbo selfcheck: {far} of {len(fmls)} volrisk scores differ by more than {gtol} "
                               f"between the Apple GPU and the CPU")
        res.update({"gpu_vs_cpu_over_tol": far, "gpu_vs_cpu_max_difference": gworst})
    return res
