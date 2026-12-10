"""Time the turbo engine for a few training steps (same settings as bench_ref.py).

    python bench\bench_turbo.py EURUSD_H1 --steps 50 --device cuda --policy fast
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup_ref as S  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--policy", default="fast", choices=["fast", "exact", "graph"])
    ap.add_argument("--history-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--tag", default="")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    bundle = S.load_bundle(a.name)
    fails = S.configure(bundle, steps=a.steps)
    from model_core.config import ModelConfig
    from turbo.engine import TurboEngine
    ModelConfig.DEVICE = torch.device(a.device)
    out = S.HERE / "work" / "bench" / f"turbo_{a.name}_{a.device}_{a.policy}_{a.seed}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    S.seed_all(a.seed)
    eng = TurboEngine(data_manager=S.BundleData(bundle, a.device), target_symbol=bundle["name"].split("_")[0],
                      policy=a.policy, screen=fails, history_every=a.history_every, ckpt_every=a.ckpt_every)
    t0 = time.perf_counter()
    if a.profile:
        import cProfile, pstats
        prof = cProfile.Profile(); prof.enable()
    eng.train(0, a.steps, verbose_header=True)
    if a.device == "cuda":
        torch.cuda.synchronize()
    if a.profile:
        prof.disable()
    dt = time.perf_counter() - t0
    h = eng.training_history
    summary = {"name": a.name, "device": a.device, "policy": a.policy, "steps": a.steps, "seconds": dt,
               "s_per_step": dt / a.steps,
               "steady_ms_median": round(1000 * sorted(eng.step_times[10:])[len(eng.step_times[10:]) // 2], 2) if len(eng.step_times) > 20 else None,
               "steady_ms_mean": round(1000 * sum(eng.step_times[10:]) / max(1, len(eng.step_times[10:])), 2),
               "best": float(eng.best_score), "best_formula": eng.best_formula,
               "timing": {k: round(v, 3) for k, v in eng.timing.items()},
               "eval_stats": eng.evaluator.stats, "eval_t": {k: round(v, 3) for k, v in eng.evaluator.t.items()}, "cache": eng.evaluator.cache.stats,
               "avg_reward": h["avg_reward"], "torch": torch.__version__}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "avg_reward"}))
    if a.profile:
        pstats.Stats(prof, stream=sys.stdout).sort_stats("cumulative").print_stats(40)


if __name__ == "__main__":
    main()
