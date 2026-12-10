"""The "volrisk" reward mode (experimental) against its reference, research/volforecast/factor_target.py.

    <python with torch> tests/check_volrisk.py [--device cpu|cuda|mps] [--fixture PATH] [--formulas N]

1. A fixture (volforecast/fixtures/volrisk_eurusd_m15_4h.npz): six normalised outputs
   (past vol, its negative, noise, the vol residual itself, the trend target itself, a constant) and their
   expected (train, val) for the targets vol, trend and both; turbo's BatchScorer must give the same.
2. With --formulas N (needs alphamaster/work/EURUSD_M15.parquet and the live code): N formulas sampled
   under the live masks, computed and normalised by turbo, scored by turbo and by factor_target.score_one.
Tolerance 1e-4 on the reward (its scale is 100 x a correlation). Read-only.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
RESEARCH = HERE.parent
AM = RESEARCH / "alphamaster"
os.environ.setdefault("AMT_SRC", str(AM / "src"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RESEARCH / "volforecast"))
import torch  # noqa: E402
import turbo  # noqa: E402,F401
from turbo.fasteval import BatchScorer  # noqa: E402

TOL = 1e-4


def scorer(T, folds, dev, targets):
    return BatchScorer(torch.zeros(1, T, device=dev), folds, 0.0, 1, "volrisk", targets=targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fixture", default=str(RESEARCH / "volforecast" / "fixtures" / "volrisk_eurusd_m15_4h.npz"))
    ap.add_argument("--formulas", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    z = np.load(a.fixture)
    names = [str(n) for n in z["names"]]
    folds = [{"train_start": int(r[0]), "train_end": int(r[1]), "val_start": int(r[2]), "val_end": int(r[3])} for r in z["folds"]]
    out = torch.tensor(z["out"]).to(dev)
    T = out.shape[1]
    worst, fails = 0.0, 0
    for tag in ("vol", "trend", "both"):
        tg = {"targets": z[f"targets_{tag}"], "mask": z[f"mask_{tag}"], "baseline": z[f"baseline_{tag}"],
              "known": z[f"known_{tag}"] if f"known_{tag}" in z.files else None}
        s = scorer(T, folds, dev, tg).score(out)
        got = torch.stack([s["train"], s["val"]], 1).cpu().double().numpy()
        exp = z[f"expected_{tag}"]
        d = np.abs(got - exp)
        worst = max(worst, float(d.max()))
        fails += int((d > TOL).sum())
        print(f"fixture {tag:5s}: " + "  ".join(f"{n} {g[0]:+.3f}/{g[1]:+.3f}" for n, g in zip(names, got))
              + f"   largest difference {d.max():.2e}")
    if a.formulas:
        import pandas as pd
        import factor_target as ft
        from model_core.engine import AlphaEngine
        from turbo.fasteval import ExprCache, normalize_rows
        sys.path.insert(0, str(HERE / "tests"))
        from check_eval_equiv import sample_formulas
        df = pd.read_parquet(AM / "work" / "EURUSD_M15.parquet")
        if len(df) != T:
            sys.exit("the fixture is not EURUSD_M15.parquet's length")
        from data_pipeline.parquet_manager import ParquetDataManager
        tmp = HERE / "work" / "_volrisk_check" / "EURUSD_M15.parquet"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(tmp, index=False)
        m = ParquetDataManager(tmp)
        m.load()
        feat = m.feat_tensor.to(dev)
        eng = AlphaEngine(data_manager=m, target_symbol="EURUSD")
        fmls = sample_formulas(eng, a.formulas, 11)
        cache = ExprCache(feat)
        roots = [cache.compile(f) for f in fmls]
        live = [r for r in roots if r is not None]
        cache.ensure(live)
        rows = [r for r in dict.fromkeys(live) if cache.value(r) is not None]
        raw = torch.stack([cache.value(r) for r in rows])
        res = normalize_rows(raw)
        keep = (res.std(dim=1) >= 1e-4).cpu().numpy()
        res = res[torch.tensor(keep, device=res.device)]
        b = ft.build(df, 4.0)
        for kinds in (("vol",), ("trend",)):
            y, mk, f, kn = ft.engine_arrays(b, kinds)
            s = scorer(T, folds, dev, {"targets": y, "mask": mk, "baseline": f, "known": kn}).score(res)
            got = torch.stack([s["train"], s["val"]], 1).cpu().double().numpy()
            r_np = res.float().cpu().numpy()
            ref = np.array([ft.score_one(r_np[i], y, mk, f, folds, kn) for i in range(r_np.shape[0])])
            d = np.abs(got - ref)
            worst = max(worst, float(d.max()))
            fails += int((d > TOL).sum())
            print(f"{len(ref)} sampled formulas, {kinds[0]}: largest difference {d.max():.2e}; "
                  f"reward range {ref[:, 0].min():+.1f} .. {ref[:, 0].max():+.1f}")
        for p in tmp.parent.glob("*"):
            p.unlink()
        tmp.parent.rmdir()
    print(f"{'PASS' if not fails else 'FAILED'}: largest difference {worst:.2e} (tolerance {TOL}) on {a.device}")
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
