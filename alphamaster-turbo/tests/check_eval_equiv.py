"""Does turbo score formulas exactly like the reference? (equivalence check, not a unit test)

    python tests\\check_eval_equiv.py EURUSD_H1 --n 1500 --device cpu|cuda

Formulas: what the reference ConstrainedSampler (block-gen on) produces from random logits,
plus raw random token strings (mostly invalid). Each is scored by the reference
AlphaEngine._eval_formula_task (logic screen on), one by one on the CPU, and by
turbo.evaluator in batches on --device. A factor pool of 6 outputs is used for the second
half, so the correlation penalty is exercised.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))
import setup_ref as S  # noqa: E402
import torch  # noqa: E402


def sample_formulas(eng, n, seed, length=8):
    g = torch.Generator().manual_seed(seed)
    out = []
    smp = eng.sampler
    V = smp.vocab_size
    while len(out) < n:
        B = min(256, n - len(out))
        inp = [[] for _ in range(B)]
        depth = [0] * B
        icl = [0] * B
        for si in range(length):
            logits = torch.randn(B, V, generator=g) * 3.0
            hist = [h[:] for h in inp]
            lg = smp.apply_mask_to_logits(logits, depth, si, length, prev_tokens=None,
                                          infected_chain_lens=icl, histories=hist)
            a = torch.distributions.Categorical(logits=lg).sample()
            for b in range(B):
                t = int(a[b])
                inp[b].append(t)
                depth[b] += smp.delta[t]
                icl[b] = smp.update_infection(t, icl[b])
        out.extend(inp)
    rnd = random.Random(seed)
    junk = [[rnd.randrange(V) for _ in range(length)] for _ in range(n // 10)]
    return out + junk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ref-device", default="cpu", help="device the reference runs on")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    from model_core.backtest import estimate_periods_per_year
    from model_core.engine import _build_walk_forward_folds
    from model_core.config import ModelConfig
    from turbo.evaluator import TurboEvaluator

    bundle = S.load_bundle(a.name)
    fails = S.configure(bundle)
    S.seed_all(a.seed)
    eng = S.make_engine(bundle, a.ref_device)
    ppy = estimate_periods_per_year(bundle["time"])
    eng.bt.periods_per_year = ppy
    T = bundle["target_ret"].shape[1]
    folds = _build_walk_forward_folds(T, eng.n_folds, gap=ModelConfig.WF_GAP)
    feat, ret = bundle["feat"].to(a.ref_device), bundle["target_ret"].to(a.ref_device)

    fmls = sample_formulas(eng, a.n, a.seed)
    half = len(fmls) // 2

    # reference, one by one
    t0 = time.perf_counter()
    ref = [eng._eval_formula_task(i, f, feat, ret, folds, True, []) for i, f in enumerate(fmls[:half])]
    pool_src = [r for r in ref if r["status"] == "ok"][:6]
    for r in pool_src:
        eng._update_factor_pool(r["val_score"], r["res"])
    ref += [eng._eval_formula_task(i, f, feat, ret, folds, True, []) for i, f in enumerate(fmls[half:], half)]
    t_ref = time.perf_counter() - t0

    # turbo, in batches of 192 (a training step), cache warm across batches
    dev = torch.device(a.device)
    warm = TurboEvaluator(feat.to(dev), ret.to(dev), folds, True, eng.bt.cost_rate, ppy,
                          ModelConfig.REWARD_MODE, screen=fails)
    for i in range(0, len(fmls), 192):  # warm-up: loads every CUDA kernel once (not timed)
        warm.evaluate(fmls[i:i + 192], [])
    del warm
    ev = TurboEvaluator(feat.to(dev), ret.to(dev), folds, True, eng.bt.cost_rate, ppy,
                        ModelConfig.REWARD_MODE, screen=fails)
    t0 = time.perf_counter()
    got = []
    for i in range(0, half, 192):
        got += ev.evaluate(fmls[i:min(i + 192, half)], [])
    pool = [(sc, c, f.to(dev)) for sc, c, f in eng.factor_pool]
    for i in range(half, len(fmls), 192):
        got += ev.evaluate(fmls[i:i + 192], pool)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
    t_turbo = time.perf_counter() - t0

    worst = {"reward": 0.0, "val_score": 0.0, "ic_full": 0.0}
    status_diff, big, over4 = 0, [], set()
    for i, (r, g) in enumerate(zip(ref, got)):
        if r["status"] != g["status"]:
            status_diff += 1
            big.append((i, fmls[i], r["status"], g["status"], r.get("val_score"), g.get("val_score")))
            continue
        for k in worst:
            if k in r and k in g:
                d = abs(float(r[k]) - float(g[k]))
                worst[k] = max(worst[k], d)
                if d > 1e-4 and k != "ic_full":
                    over4.add(i)
                if d > 1e-3:
                    big.append((i, fmls[i], k, float(r[k]), float(g[k])))
    st = {}
    for r in ref:
        st[r["status"]] = st.get(r["status"], 0) + 1
    report = {"data": a.name, "device": a.device, "ref_device": a.ref_device, "formulas": len(fmls), "ref_status": st,
              "status_mismatch": status_diff, "max_abs_diff": worst, "diffs_over_1e-3": len(big), "formulas_over_1e-4": len(over4),
              "ref_seconds": round(t_ref, 2), "turbo_seconds": round(t_turbo, 3),
              "speedup_eval": round(t_ref / t_turbo, 1), "turbo_stats": ev.stats, "cache": ev.cache.stats,
              "torch": torch.__version__}
    print(json.dumps(report, indent=1))
    for b in big[:12]:
        print("DIFF", b)


if __name__ == "__main__":
    main()
