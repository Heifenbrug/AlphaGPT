"""Can the reference engine (CPU) resume from a checkpoint the turbo engine wrote (GPU, graph mode)?

    ..\\alphamaster\\.venv\\Scripts\\python.exe tests\\check_ckpt_compat.py work\\bench\\<run>\\checkpoints\\<ckpt>.pt

Loads it with AlphaEngine.load_checkpoint on the CPU, then trains 2 more steps.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "bench"))
import setup_ref as S  # noqa: E402
import torch  # noqa: E402


def main():
    ck = Path(sys.argv[1]).resolve()
    name = sys.argv[2] if len(sys.argv) > 2 else "EURUSD_H1"
    bundle = S.load_bundle(name)
    S.configure(bundle, steps=10_000)
    eng = S.make_engine(bundle, "cpu")
    step = eng.load_checkpoint(str(ck))
    d = HERE / "work" / "ckpt_compat"
    d.mkdir(parents=True, exist_ok=True)
    os.chdir(d)
    eng.train(step, step + 2, verbose_header=False)
    print(f"OK: resumed at step {step} on the CPU and trained 2 steps; best {eng.best_score:.4f}, "
          f"elite pool {len(eng._elite_pool)}, optimizer groups capturable="
          f"{[g.get('capturable') for g in eng.opt.param_groups]}")


if __name__ == "__main__":
    main()
