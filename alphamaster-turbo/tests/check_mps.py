"""Apple GPU (MPS) vs CPU, operator by operator, then normalisation and scoring (Mac only).

    ../alphamaster/.venv/bin/python tests/check_mps.py RUN_FOLDER [--formula 28,59,71,...]

RUN_FOLDER holds a turbo_bundle.pt (any run_turbo.py run). For every operator: 24 feature rows
(pairs for binary ones) on both devices, the largest difference relative to the row's scale.
With --formula: every node of that formula on both devices, then the normalised output and the
scores. Read-only; nothing is trained.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
AM = HERE.parent / "alphamaster"
os.environ.setdefault("AMT_SRC", str(AM / "src"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(HERE))
import torch  # noqa: E402
import turbo  # noqa: E402,F401  (puts the live code on sys.path)


def setup(bundle):
    import model_core.features as features
    from model_core.registry import FeatureSpec
    have = list(features.FEATURE_REGISTRY.feature_names)
    for nm in bundle["feature_names"][len(have):]:
        features.FEATURE_REGISTRY.register_feature(FeatureSpec(name=nm, category="reversal", compute=lambda raw: None))
    features.MT5FeatureEngineer.INPUT_DIM = len(features.FEATURE_REGISTRY.feature_names)


def rel(a, b):
    a, b = a.cpu().double(), b.cpu().double()
    scale = b.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return float(((a - b).abs() / scale).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--formula", default="")
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--norm", action="store_true", help="compare the normalisation only")
    ap.add_argument("--score", action="store_true", help="time the scorer only")
    a = ap.parse_args()
    b = torch.load(Path(a.folder) / "turbo_bundle.pt", weights_only=False)
    setup(b)
    from turbo import fasteval as fe
    feat = b["feat"].float()
    F, T = feat.shape[1], feat.shape[2]
    mps = torch.device("mps")
    table = fe.batched_op_table()
    g = torch.Generator().manual_seed(0)
    if a.score:
        # the scorer on 150 rows: whole call and its parts, GPU vs CPU
        import time
        from model_core.engine import _build_walk_forward_folds
        from model_core.backtest import estimate_periods_per_year
        folds = _build_walk_forward_folds(T, 5, gap=20)
        ppy = estimate_periods_per_year(b["time"])
        res = torch.randn(150, T, generator=g).clamp(-3, 3)
        for dev in ("mps", "cpu"):
            sc = fe.BatchScorer(b["target_ret"].float().to(dev), folds, 6e-5, ppy, "ftmo")
            x = res.to(dev)
            timing = {}
            for nm in ("_sortino", "_calmar", "_ic", "_turnover_quality", "_multi_objective"):
                orig = getattr(sc, nm)
                def wrap(*args, _o=orig, _n=nm):
                    fe._sync(torch.device(dev)); t0 = time.perf_counter()
                    out = _o(*args)
                    fe._sync(torch.device(dev)); timing[_n] = timing.get(_n, 0.0) + time.perf_counter() - t0
                    return out
                setattr(sc, nm, wrap)
            sc._score(x)
            timing.clear()
            fe._sync(torch.device(dev)); t0 = time.perf_counter()
            for _ in range(3):
                sc._score(x)
            fe._sync(torch.device(dev)); tt = (time.perf_counter() - t0) / 3
            print(dev, f"_score {tt * 1000:.1f} ms;", ", ".join(f"{k} {v / 3 * 1000:.1f}" for k, v in timing.items()))
        return
    if a.norm:
        # normalisation: every feature and one operator applied to each, CPU float64 vs the GPU path
        import time
        rows = [feat[0]]
        for tok, (name, fn, arity) in sorted(table.items()):
            if name in fe.MPS_ON_CPU:
                continue
            idx = [torch.randint(0, F, (8,), generator=g) for _ in range(arity)]
            try:
                rows.append(torch.nan_to_num(fn(*[feat[0, i] for i in idx]), nan=0.0, posinf=1.0, neginf=-1.0))
            except Exception:  # noqa: BLE001
                pass
        # step functions (late in a run most outputs are): constant windows, the GPU path's lookup
        steps = [torch.sign(feat[0]), torch.round(feat[0] * 2) / 2,
                 torch.sign(feat[0]).cumsum(1).div(400).floor() * 0.37]
        rows += steps
        x = torch.cat(rows)
        x = x[x.std(dim=1) >= 1e-6]
        c = fe.normalize_rows(x)
        xm = x.to(mps)
        fe.normalize_rows(xm[:4]); torch.mps.synchronize()
        t0 = time.perf_counter(); m = fe.normalize_rows(xm); torch.mps.synchronize(); tg = time.perf_counter() - t0
        t0 = time.perf_counter(); fe.normalize_rows(x); tc = time.perf_counter() - t0
        diff = (m.cpu() - c).abs()
        per_row = diff.amax(dim=1)
        print(f"rows {x.shape[0]} x {T}: max |z diff| {float(diff.max()):.2e}, rows over 1e-4: "
              f"{int((per_row > 1e-4).sum())}, over 1e-3: {int((per_row > 1e-3).sum())}, "
              f"cells over 1e-4: {int((diff > 1e-4).sum())} of {diff.numel()}; GPU {tg * 1000:.0f} ms, CPU {tc * 1000:.0f} ms; "
              f"direct windows {fe._NORM_STATS}")
        bad = (per_row > 1e-4).nonzero(as_tuple=True)[0][:5]
        for r in bad.tolist():
            j = int(diff[r].argmax())
            print(f"  row {r}: worst at t={j}: cpu {float(c[r, j]):.5f} gpu {float(m[r, j]):.5f}; "
                  f"window std {float(x[r, max(0, j - 499):j + 1].std()):.3e} mean {float(x[r, max(0, j - 499):j + 1].mean()):.3e}")
        return
    if not a.formula:
        rows = []
        for tok, (name, fn, arity) in sorted(table.items()):
            idx = [torch.randint(0, F, (a.rows,), generator=g) for _ in range(arity)]
            args = [feat[0, i] for i in idx]
            try:
                c = fn(*args)
            except Exception as e:  # noqa: BLE001
                rows.append((name, "cpu error " + type(e).__name__, ""))
                continue
            try:
                m = fn(*(x.to(mps) for x in args))      # as turbo runs it (MPS_ON_CPU on the CPU)
                d = rel(torch.nan_to_num(m.cpu(), nan=0.0, posinf=1.0, neginf=-1.0),
                        torch.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0))
                rows.append((name, f"{d:.2e}", "runs on cpu" if name in fe.MPS_ON_CPU else ""))
            except Exception as e:  # noqa: BLE001
                rows.append((name, "mps error " + type(e).__name__ + ": " + str(e)[:80], ""))
        rows.sort(key=lambda r: -float(r[1]) if r[1][0].isdigit() else -1e9)
        for r in rows:
            print(f"{r[0]:<20} {r[1]:<12} {r[2]}")
        return
    toks = [int(t) for t in a.formula.split(",")]
    names = list(b["token_names"])
    print("formula:", [names[t] for t in toks])
    caches = {d: fe.ExprCache(feat.to(d)) for d in ("cpu", "mps")}
    roots = {d: c.compile(toks) for d, c in caches.items()}
    for d, c in caches.items():
        c.ensure([roots[d]])
    cc, cm = caches["cpu"], caches["mps"]
    for nid in range(len(cc.nodes)):
        op = cc.nodes[nid][0]
        if op == -1:
            continue
        vc, vm = cc.value(nid), cm.value(nid)
        print(f"node {nid:>2} h{cc.height[nid]} {table[op][0]:<18}", "None" if vc is None or vm is None else f"{rel(vm, vc):.2e}")
    rc, rm = cc.value(roots["cpu"]), cm.value(roots["mps"])
    nc = fe.normalize_rows(rc.unsqueeze(0))
    nm = fe.normalize_rows(rm.unsqueeze(0))
    print("normalised:", f"{rel(nm, nc):.2e}", "max abs", float((nm.cpu() - nc).abs().max()))
    from model_core.engine import _build_walk_forward_folds
    from model_core.backtest import estimate_periods_per_year
    folds = _build_walk_forward_folds(T, 5, gap=20)
    ppy = estimate_periods_per_year(b["time"])
    for label, x in (("cpu scorer, cpu output", nc), ("cpu scorer, mps output", nm.cpu()),
                     ("mps scorer, mps output", nm)):
        dev = x.device
        sc = fe.BatchScorer(b["target_ret"].float().to(dev), folds, 6e-5, ppy, "ftmo")
        s = sc._score(x)
        print(f"{label:<24}", {k: round(float(v[0]), 7) for k, v in s.items()})


if __name__ == "__main__":
    main()
