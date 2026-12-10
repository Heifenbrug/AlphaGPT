"""Time the reference engine (unchanged AlphaMaster code) for a few training steps.

    ..\\alphamaster\\.venv\\Scripts\\python.exe bench\\bench_ref.py EURUSD_H1 --steps 20 --threads 8

Writes work\\bench\\ref_<NAME>_<seed>\\ (checkpoints, history) and a profile summary.
"""
import argparse
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_ref as S  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    bundle = S.load_bundle(a.name)
    S.configure(bundle, steps=a.steps)
    out = S.HERE / "work" / "bench" / f"ref_{a.name}_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    S.seed_all(a.seed)
    eng = S.make_engine(bundle)
    t0 = time.perf_counter()
    if a.profile:
        prof = cProfile.Profile()
        prof.enable()
    eng.train(0, a.steps, verbose_header=False)
    if a.profile:
        prof.disable()
    dt = time.perf_counter() - t0
    h = eng.training_history
    summary = {"name": a.name, "steps": a.steps, "threads": a.threads, "seconds": dt,
               "s_per_step": dt / a.steps, "best": eng.best_score, "best_formula": eng.best_formula,
               "avg_reward": h["avg_reward"], "torch": torch.__version__}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "avg_reward"}))
    if a.profile:
        st = pstats.Stats(prof, stream=sys.stdout)
        st.sort_stats("cumulative").print_stats(45)


if __name__ == "__main__":
    main()
