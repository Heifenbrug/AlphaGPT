"""run_core.py train, with the turbo engine. Same arguments, same run folder, same files.

    <CUDA python> run_turbo.py train NAME --symbol EURUSD --timeframe M1 --cost 0.00004 --steps 3000 \\
        --logic-screen --block-gen --dedupe [--l5] [--ah] [--min-features 2] [--reset-best] \\
        [--device cuda --policy graph] [--threads 8] [--work DIR]
    <CUDA python> run_turbo.py eval NAME [--work DIR]

<CUDA python> = <CUDA python> (torch with
CUDA). Reading parquet needs pyarrow, which only AlphaMaster's own venv has, so the data step runs
there in a subprocess (run_core's own functions: AH features, constant inputs, holdout date) and
hands over a feature file (turbo_bundle.pt in the run folder). Training then runs here against the
live code in alphamaster\\src (switches set by run_core's functions), after turbo.selfcheck has
compared masks, allows() and scores with that code. Output in WORK\\NAME exactly as run_core writes
it: settings.json (plus "engine": "turbo"), checkpoints\\, strategies\\best_SYMBOL.json,
training_history_SYMBOL.json, and the same log lines on stdout, so the lanes, the monitor page and
`run_core.py eval` work unchanged. Resumes from the newest checkpoint like run_core.

--policy: graph (CUDA graphs, fastest), fast (CPU or GPU), exact (the reference's random-number
order); default graph on CUDA, fast elsewhere. WORK defaults to alphamaster\\work, as run_core.

Mac (Apple silicon, 12-06): --device mps computes and scores the formulas on the Apple GPU and keeps
the policy network there too (--policy-device cpu to move it). The Mac's own AlphaMaster venv has torch with MPS
and pyarrow, so it serves both steps:
    ../alphamaster/.venv/bin/python run_turbo.py train NAME ... --device mps --threads 2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AM = HERE.parent / "alphamaster"
VENV_PY = AM / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")   # Mac: also has torch (MPS)


def _run_core(work: str | None):
    sys.path.insert(0, str(AM))
    import run_core
    if work:
        run_core.WORK = Path(work).resolve()
    return run_core


def prep(args) -> None:
    """In AlphaMaster's venv: the run folder, its data copy, features (with AH if asked), constants."""
    rc = _run_core(args.work)
    if args.ah:
        rc.add_owner_features(args.timeframe)
    import torch
    from data_pipeline.parquet_manager import ParquetDataManager
    from model_core.vocab import FORMULA_VOCAB
    constant = (sorted(rc.run_constant_inputs(args.symbol, args.timeframe, args.history))
                if (args.logic_screen or args.block_gen) else [])
    folder = rc.WORK / args.name
    # the run's own training file: IB, or the long history (--history long); cut to --window (12-06)
    data, holdout, hist = rc.prepare_run_data(args.name, args.symbol, args.timeframe, args.window, args.history)
    price = price_cost_on(args)
    m = ParquetDataManager(data)
    m.load()
    names = list(FORMULA_VOCAB.token_names)
    volrisk = (volrisk_targets(rc, args, m.raw_dict["time"][0].numpy(), m.feat_tensor, constant)
               if args.reward == "volrisk" else None)
    torch.save({"feat": m.feat_tensor.contiguous(), "target_ret": m.target_ret.contiguous(),
                "time": m.raw_dict["time"].clone(), "token_names": names,
                "feature_names": names[:FORMULA_VOCAB.feature_count], "constant": constant,
                "holdout_from": str(holdout), "data_file": str(data.resolve()), "history": hist,
                "price_factor": (torch.tensor(rc.price_cost_factor(args.symbol, data), dtype=torch.float64)
                                 if price else None), "volrisk": volrisk}, folder / "turbo_bundle.pt")
    print(f"[turbo prep] {args.name}: {m.raw_dict['close'].shape[1]} bars, {FORMULA_VOCAB.feature_count} features, "
          f"constant {constant}", flush=True)


VR_KINDS = {"vol": ("vol",), "trend": ("trend",), "both": ("vol", "trend")}


def volrisk_targets(rc, args, times, features, constant) -> dict:
    """--reward volrisk (12-06, research plan 5.0 item 4): targets, mask and baseline from
    research/volforecast/factor_target.py. build() runs on the whole training file (IB, or the long history
    with --history long) and the run's rows (--window) are taken afterwards: the baseline uses the past only,
    so cutting after is honest and spares the window the fit and slot-table warm-up (research, 12-06).
    known = factor_target's columns, then every non-constant engine input feature normalised as a formula
    output on the run's own bars (run_core.volrisk_engine_known, 12-06)."""
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0, str(AM.parent / "volforecast"))
    import factor_target as ft
    src = rc.WORK / (rc.hist_name(args.symbol, args.timeframe) if args.history else rc.data_name(args.symbol, args.timeframe))
    df = pd.read_parquet(src)
    b = ft.build(df, args.hours)
    y, mk, f, kn = ft.engine_arrays(b, VR_KINDS[args.target])
    t_all = df["time"].to_numpy("int64")
    idx = np.searchsorted(t_all, times)
    if (idx >= len(t_all)).any() or not np.array_equal(t_all[np.minimum(idx, len(t_all) - 1)], times):
        raise SystemExit("volrisk: the run's bars are not all in the training file")
    out = {"targets": torch.tensor(y[:, idx]), "mask": torch.tensor(mk[:, idx]), "baseline": torch.tensor(f[:, idx]),
           # 12-06: the score is the partial correlation given these: factor_target's known columns, then the
           # engine's own input features as formula outputs (run_core.volrisk_engine_known)
           "known": torch.tensor(np.concatenate([kn[:, idx], rc.volrisk_engine_known(features, constant)[0]])),
           "kinds": list(VR_KINDS[args.target]), "hours": args.hours, "H": int(b["H"]), "source": src.name,
           "scored_rows": [int(v) for v in mk[:, idx].sum(1)]}
    print(f"[turbo prep] volrisk {args.target}, {args.hours:g} h = {b['H']} bars; rows scored {out['scored_rows']} "
          f"of {len(times)}; known columns {out['known'].shape[0]}", flush=True)
    return out


def price_cost_on(args) -> bool:
    """--price-cost, or --history long on SPY/QQQ (run_core.train does the same)."""
    rc = _run_core(args.work)
    return bool(args.price_cost or (args.history and args.symbol in rc.STOCKS))


class _Data:
    def __init__(self, b, device):
        import torch
        self.feat_tensor = b["feat"].to(device)
        self.target_ret = b["target_ret"].to(device)
        self.raw_dict = {"time": b["time"]}


def train(args) -> None:
    if not args.skip_prep:
        cmd = [str(VENV_PY), str(Path(__file__).resolve()), "_prep"] + sys.argv[2:]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run(cmd, env=env)
        if r.returncode:
            sys.exit(r.returncode)
    os.environ["AMT_SRC"] = str(AM / "src")          # turbo runs against the live code
    if args.device.startswith("mps"):     # an operator MPS lacks runs on the CPU instead of failing
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if args.policy is None:
        args.policy = "graph" if args.device.startswith("cuda") else "fast"
    pdev = args.policy_device or args.device      # Mac 12-06: policy on MPS 74 ms a step, on 2 CPU threads 140
    sys.path.insert(0, str(HERE))
    rc = _run_core(args.work)
    import torch
    folder = rc.WORK / args.name
    b = torch.load(folder / "turbo_bundle.pt", weights_only=False)
    # the same vocabulary as the data step: extra (AH) features registered by name before it is built
    import model_core.features as features
    from model_core.registry import FeatureSpec
    have = list(features.FEATURE_REGISTRY.feature_names)
    for nm in b["feature_names"][len(have):]:
        features.FEATURE_REGISTRY.register_feature(FeatureSpec(name=nm, category="reversal", compute=lambda raw: None))
    features.MT5FeatureEngineer.INPUT_DIM = len(features.FEATURE_REGISTRY.feature_names)
    from model_core.vocab import FORMULA_VOCAB
    if list(FORMULA_VOCAB.token_names) != b["token_names"]:
        sys.exit("vocabulary differs from the data step; not training")
    n_feat = FORMULA_VOCAB.feature_count
    constant = set(b["constant"])
    if args.min_features > 1:
        rc.require_features(args.min_features)             # also on the class, for the selfcheck
    exclude = [x for x in args.exclude.split(",") if x]  # 12-05: run_core train --exclude
    require = [x for x in args.require.split(",") if x]  # and --require
    fails = rc.logic_screen(constant, args.l5, exclude, require, args.min_inputs) if args.logic_screen else None
    blocked = rc.block_generation(constant, args.min_inputs, l5=args.l5, exclude=exclude, require=require) if args.block_gen else None
    if args.dedupe:
        rc.dedupe_output()
    if args.reset_best:
        rc.reset_best_once(folder, args.symbol, fails)

    def screen(f) -> bool:
        if args.min_features > 1 and len({int(t) for t in f if int(t) < n_feat}) < args.min_features:
            return True
        return bool(fails and fails(f))

    from config import Config
    from model_core.config import ModelConfig
    from model_core.vocab import VOCAB_VERSION
    from turbo.engine import TurboEngine
    from turbo import selfcheck
    ModelConfig.REWARD_MODE = "ftmo"
    if args.steps:
        ModelConfig.TRAIN_STEPS = args.steps
    if args.cost is not None:
        Config.COST_RATE = args.cost
    ModelConfig.DEVICE = Config.DEVICE = torch.device(pdev)      # the policy network
    os.chdir(folder)
    torch.set_num_threads(args.threads)
    settings = {"symbol": args.symbol, "timeframe": args.timeframe, "features": n_feat,
                "owner_features": args.ah, "operators": FORMULA_VOCAB.size - n_feat,
                "steps": ModelConfig.TRAIN_STEPS, "batch": ModelConfig.BATCH_SIZE,
                "cost_per_side": Config.COST_RATE, "reward": ModelConfig.REWARD_MODE,
                "device": args.device, "policy_device": pdev, "min_features": args.min_features, "logic_screen": args.logic_screen,
                "block_generation": blocked, "dedupe_output": args.dedupe, "l5": args.l5, "exclude": sorted(exclude), "require": sorted(require), "min_inputs": args.min_inputs,
                "holdout_from": b["holdout_from"], "window": args.window, "engine": "turbo", "policy": args.policy,
                "speedups": "turbo (alphamaster-turbo): batched cached scoring, table masks, "
                            + ("CUDA graphs" if args.policy == "graph" else args.policy + " policy")
                            + (", formulas on the Apple GPU (MPS)" if args.device.startswith("mps") else "")}
    if b.get("history"):
        settings["history"] = b["history"]
    if b.get("volrisk"):
        vr = b["volrisk"]
        settings["reward"] = "volrisk"
        settings["volrisk"] = {k: vr[k] for k in ("kinds", "hours", "H", "source", "scored_rows")}
        settings["volrisk"]["reference"] = "research/volforecast/factor_target.py (score_one); no cost, no position rule"
    if b.get("price_factor") is not None:
        settings["price_cost"] = {"ref_price": rc.REF_PRICE[args.symbol],
                                  "rule": f"每边 = cost_per_side × {rc.REF_PRICE[args.symbol]:.0f} / 当根收盘价"}
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(settings, flush=True)

    # 12-05: the expression cache's budget, GB. 2 suits the main PC; the second
    # 10 GB RTX 3080 (with its desktop on the same card) filled up and crawled, so its lane sets less
    cache_gb = float(os.environ.get("TURBO_CACHE_GB", "2"))
    print(f"[turbo] expression cache {cache_gb} GB", flush=True)
    vr = b.get("volrisk")
    eng = TurboEngine(data_manager=_Data(b, args.device), target_symbol=args.symbol, policy=args.policy,
                      reward_mode="volrisk" if vr else None, targets=vr,
                      screen=screen if (fails or args.min_features > 1) else None,
                      cache_bytes=int(cache_gb * (1 << 30)), eval_device=args.device)
    eng.timeframe, eng.data_file, eng.mode, eng.train_steps = args.timeframe, b["data_file"], "parquet_file", ModelConfig.TRAIN_STEPS
    if b.get("price_factor") is not None:   # cost a side per bar, as run_core.use_price_cost sets it
        eng.bt.cost_rate = (float(Config.COST_RATE) * b["price_factor"]).float().view(1, -1).to(ModelConfig.DEVICE)
    start = 0
    ckpts = sorted(glob.glob(str(pathlib.Path("checkpoints") / f"ckpt_{args.symbol}_step_*.pt")))
    if ckpts:
        start = eng.load_checkpoint(ckpts[-1])
        print(f"  [续训] 从 {ckpts[-1]} 恢复，起始步={start}", flush=True)
    chk = selfcheck.run(eng)
    print(f"[turbo selfcheck] {chk}", flush=True)
    started = time.time()
    if start < ModelConfig.TRAIN_STEPS:
        if start == 0:
            pathlib.Path(f"training_history_{args.symbol}.json").unlink(missing_ok=True)
            print("  [新训] 从第 0 步开始", flush=True)
        else:
            eng._save_training_history_live()
        eng.train(start_step=start)
    # train_file._save_strategy: keep a better result already on disk
    path = pathlib.Path("strategies") / f"best_{args.symbol}.json"
    path.parent.mkdir(exist_ok=True)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not (old.get("best_score") is not None and eng.best_formula is not None
            and float(old["best_score"]) > float(eng.best_score)):
        data = {"vocab_version": VOCAB_VERSION, "symbol": args.symbol, "timeframe": args.timeframe,
                "data_file": b["data_file"], "mode": "parquet_file", "formula": eng.best_formula,
                "formula_decoded": eng._decode_formula(eng.best_formula) if eng.best_formula else None,
                "best_score": eng.best_score, "train_steps": ModelConfig.TRAIN_STEPS}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    t = eng.step_times
    print(f"done in {(time.time() - started) / 3600:.2f} h; best {eng.best_score}; "
          f"median step {1000 * sorted(t)[len(t) // 2]:.1f} ms" if t else f"best {eng.best_score}", flush=True)
    if eng.verify is not None:
        print(f"[turbo] best-formula candidates re-scored on the CPU: {eng.verify_stats['checked']}, "
              f"GPU score off by more than 1e-4: {eng.verify_stats['corrected']}", flush=True)
    if os.environ.get("TURBO_PROFILE") and t:
        n = len(t)
        print("[turbo profile] step parts, ms/step: " + ", ".join(f"{k} {1000 * v / n:.1f}" for k, v in eng.timing.items())
              + " | eval parts: " + ", ".join(f"{k} {1000 * v / n:.1f}" for k, v in eng.evaluator.t.items()), flush=True)
        ops = sorted(eng.evaluator.cache.op_time.items(), key=lambda kv: -kv[1][0])[:12]
        from turbo.fasteval import _NORM_STATS
        if _NORM_STATS["cells"]:
            print(f"[turbo profile] Apple GPU normalisation, windows: {_NORM_STATS}", flush=True)
        print("[turbo profile] operators, ms/step (rows): " + ", ".join(f"{k} {1000 * v[0] / n:.1f} ({v[1]})" for k, v in ops), flush=True)
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        print(f"[turbo] GPU memory peak: allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
              f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)


def evaluate(args) -> None:
    """run_core.evaluate on the run folder (AlphaMaster's venv; the files are in its format)."""
    if Path(sys.executable).resolve() != VENV_PY.resolve():
        r = subprocess.run([str(VENV_PY), str(Path(__file__).resolve())] + sys.argv[1:],
                           env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1"))
        sys.exit(r.returncode)
    rc = _run_core(args.work)
    rc.evaluate(args.name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("train", "_prep"):
        t = sub.add_parser(cmd)
        t.add_argument("name")
        t.add_argument("--symbol", default="EURUSD")
        t.add_argument("--timeframe", default="H1")
        t.add_argument("--ah", action="store_true")
        t.add_argument("--steps", type=int)
        t.add_argument("--threads", type=int, default=8)
        t.add_argument("--cost", type=float)
        t.add_argument("--device", default="cuda", help="cuda, cpu, or mps (Apple GPU)")
        t.add_argument("--policy-device", help="device of the policy network (default: the same as --device)")
        t.add_argument("--min-features", type=int, default=0)
        t.add_argument("--logic-screen", action="store_true")
        t.add_argument("--reset-best", action="store_true")
        t.add_argument("--block-gen", action="store_true")
        t.add_argument("--dedupe", action="store_true")
        t.add_argument("--l5", action="store_true")
        t.add_argument("--exclude", default="", help="comma-separated input names the run may not use (as run_core)")
        t.add_argument("--require", default="", help="comma-separated input names; every formula contains one (as run_core)")
        t.add_argument("--min-inputs", type=int, default=2, help="L1 threshold (as run_core)")
        t.add_argument("--policy", default=None, choices=["graph", "fast", "exact"], help="default graph on CUDA, else fast")
        t.add_argument("--work", help="folder with the training files and runs (default alphamaster\\work)")
        t.add_argument("--window", help="FROM:TO, train on these days only (run_core.cut_window)")
        t.add_argument("--history", choices=["long"], help="train on the long history, IB only as a check (run_core)")
        t.add_argument("--price-cost", action="store_true", help="cost a side x REF_PRICE / close per bar (run_core)")
        t.add_argument("--reward", default="ftmo", choices=["ftmo", "volrisk"],
                       help="volrisk: forecast the next hours' volatility / one-way move (research/volforecast/factor_target.py)")
        t.add_argument("--target", default="vol", choices=list(VR_KINDS), help="volrisk target")
        t.add_argument("--hours", type=float, default=4.0, help="volrisk horizon in hours")
        t.add_argument("--skip-prep", action="store_true", help="reuse turbo_bundle.pt already in the run folder")
    e = sub.add_parser("eval")
    e.add_argument("name")
    e.add_argument("--work")
    args = p.parse_args()
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"train": train, "_prep": prep, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
