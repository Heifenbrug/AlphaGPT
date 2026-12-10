"""slim/src must behave bit for bit like ref/src on everything our tools use.

    ..\\alphamaster\\.venv\\Scripts\\python.exe tests\\check_slim.py

Runs the same work twice in separate processes (AMT_SRC = ref/src, then slim/src) and compares:
features (H1 and 1-minute files), the formula machine on 600 formulas (also on a 300-bar file,
the < 500-bar path), walk-forward and plain scores, parquet file checks, 20 training steps
through train_file.train_from_file with the training-run switches (logic screen, generation masks,
dedupe, real cost), the checkpoint it writes, and loading a reference checkpoint into slim.
"""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
WORK = HERE / "work" / "slimcheck"


def worker(side: str) -> None:
    sys.path.insert(0, str(HERE / "bench"))
    import setup_ref as S
    import torch
    torch.set_num_threads(8)
    from data_pipeline.parquet_manager import ParquetDataManager, inspect_parquet_file
    from model_core.features import MT5FeatureEngineer
    from model_core.vm import StackVM
    from model_core.backtest import MT5Backtest
    from model_core.vocab import FORMULA_VOCAB
    from strategy_manager.signal import compute_target_positions_stateless
    out = {}
    d = WORK / side
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for name in ("EURUSD_H1", "EURUSD_M1"):
        shutil.copyfile(HERE / "work" / f"{name}.parquet", d / f"{name}.parquet")
        m = ParquetDataManager(d / f"{name}.parquet")
        m.load()
        out[f"feat_{name}"] = MT5FeatureEngineer.compute_features(m.raw_dict)
        out[f"ret_{name}"] = m.target_ret
        out[f"inspect_{name}"] = {k: v for k, v in inspect_parquet_file(d / f"{name}.parquet").items() if k != "data_file"}
    feat = out["feat_EURUSD_H1"]
    ret = out["ret_EURUSD_H1"]
    vm = StackVM()
    rng = random.Random(4)
    V = FORMULA_VOCAB.size
    from model_core.engine import ConstrainedSampler
    delta = ConstrainedSampler(V, FORMULA_VOCAB.operator_offset, vm.arity_map, vm.positive_only_ids).delta
    fmls = []
    for _ in range(600):
        toks, depth = [], 0
        for i in range(8):
            ch = [t for t in range(V) if 1 <= depth + delta[t] <= 8 - i]
            if i == 7:
                ch = [t for t in ch if depth + delta[t] == 1]
            t = rng.choice(ch)
            toks.append(t)
            depth += delta[t]
        fmls.append(toks)
    outs, short = [], []
    for f in fmls:
        r = vm.execute(f, feat)
        outs.append(r)
        short.append(vm.execute(f, feat[:, :, :300]))
    out["vm"] = outs
    out["vm_short"] = short
    bt = MT5Backtest()
    sc = []
    for r in outs[:200]:
        if r is None or float(r.std()) < 1e-4:
            sc.append(None)
            continue
        a = bt.evaluate_fold(r, ret, 0, 2378, 2378, 4756)
        b = bt.evaluate(r, {}, ret)
        sc.append((a[0], a[1], b[0], b[1], compute_target_positions_stateless(r)))
    out["scores"] = sc
    out["vocab"] = (list(FORMULA_VOCAB.token_names), FORMULA_VOCAB.version)

    # 20 training steps the way run_core trains (train_file.train_from_file, auto-resume)
    bundle = S.load_bundle("EURUSD_H1")
    S.configure(bundle, cost=0.00004, steps=20)
    os.chdir(d)
    S.seed_all(0)
    import train_file
    eng = train_file.train_from_file(str(d / "EURUSD_H1.parquet"), from_scratch=False)
    out["history"] = eng.training_history
    out["best"] = (eng.best_score, eng.best_formula)
    out["elite"] = sorted(eng._elite_pool)
    ck = torch.load(d / "checkpoints" / "ckpt_EURUSD_step_0020.pt", weights_only=False)
    out["ckpt_model"] = ck["model_state_dict"]
    out["ckpt_opt"] = ck["optimizer_state_dict"]["state"]
    out["strategy"] = json.loads((d / "strategies" / "best_EURUSD.json").read_text(encoding="utf-8"))
    # a reference checkpoint must load into this side's engine
    ref_ck = WORK / "ref" / "checkpoints" / "ckpt_EURUSD_step_0020.pt"
    if side == "slim" and ref_ck.exists():
        e2 = S.make_engine(bundle)
        step = e2.load_checkpoint(str(ref_ck))
        out["cross_load"] = (step, e2.best_score, sorted(e2._elite_pool))
    torch.save(out, WORK / f"{side}.pt")


def same(a, b, path="") -> list:
    import torch
    diffs = []
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
                and torch.equal(a, b)):
            diffs.append(path)
    elif isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            diffs.append(path + " keys")
        for k in a.keys() & b.keys():
            diffs += same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            diffs.append(path + " length")
        for i, (x, y) in enumerate(zip(a, b)):
            diffs += same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        pass
    elif a != b:
        diffs.append(path)
    return diffs


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
        return
    import torch
    for side, src in (("ref", "ref/src"), ("slim", "slim/src")):
        env = dict(os.environ, AMT_SRC=str(HERE / src), PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, __file__, "--worker", side], env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:])
            sys.exit(1)
    a = torch.load(WORK / "ref.pt", weights_only=False)
    b = torch.load(WORK / "slim.pt", weights_only=False)
    report = {}
    for k in a:
        d = same(a[k], b[k], k)
        report[k] = "identical" if not d else f"{len(d)} differences, e.g. {d[:3]}"
    cl = b.get("cross_load")
    report["cross_load"] = ("reference checkpoint loads into slim: step %d, best %.4f, elite pool identical: %s"
                            % (cl[0], cl[1], cl[2] == a["elite"])) if cl else "not run"
    report["vm_formulas"] = f"{sum(o is not None for o in a['vm'])} of {len(a['vm'])} valid"
    report["steps"] = len(a["history"]["step"])
    print(json.dumps(report, indent=1, ensure_ascii=False))
    (HERE / "work" / "slim_check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
