"""Cost a side per bar (12-06, plan 5.0 item 2): three checks on a run folder's turbo_bundle.pt.

    <CUDA python> tests/check_price_cost.py RUN_FOLDER [--n 96] [--device cpu]

1. The live code with a [1, T] cost that is constant c scores every formula exactly as with the plain
   number c: the per-bar path changes nothing by itself, so old runs (plain number) reproduce.
2. With the run's own per-bar cost (bundle "price_factor" x c), turbo matches the live code (as selfcheck).
3. The per-bar cost is really used: scores differ from the plain-number ones.
Formulas: sampled from random logits under the live masks, as tests/check_eval_equiv.py. Read-only.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
AM = HERE.parent / "alphamaster"
os.environ.setdefault("AMT_SRC", str(AM / "src"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import torch  # noqa: E402
import turbo  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--cost", type=float, default=0.00003)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    b = torch.load(Path(a.folder) / "turbo_bundle.pt", weights_only=False)
    if b.get("price_factor") is None:
        sys.exit("this run has no per-bar cost (price_factor)")
    import model_core.features as features
    from model_core.registry import FeatureSpec
    have = list(features.FEATURE_REGISTRY.feature_names)
    for nm in b["feature_names"][len(have):]:
        features.FEATURE_REGISTRY.register_feature(FeatureSpec(name=nm, category="reversal", compute=lambda raw: None))
    features.MT5FeatureEngineer.INPUT_DIM = len(features.FEATURE_REGISTRY.feature_names)
    from config import Config
    from model_core.backtest import estimate_periods_per_year
    from model_core.config import ModelConfig
    from model_core.engine import AlphaEngine, _build_walk_forward_folds
    from turbo.evaluator import TurboEvaluator
    from check_eval_equiv import sample_formulas

    class Data:
        def __init__(self):
            self.feat_tensor, self.target_ret, self.raw_dict = b["feat"], b["target_ret"], {"time": b["time"]}

    ModelConfig.REWARD_MODE = "ftmo"
    Config.COST_RATE = a.cost
    eng = AlphaEngine(data_manager=Data(), target_symbol="X")
    eng.bt.periods_per_year = estimate_periods_per_year(b["time"])
    feat, ret = b["feat"], b["target_ret"]
    T = ret.shape[1]
    folds = _build_walk_forward_folds(T, eng.n_folds, gap=ModelConfig.WF_GAP)
    fmls = sample_formulas(eng, a.n, 3)

    def live(cost):
        eng.bt.cost_rate = cost
        with torch.no_grad():
            return [eng._eval_formula_task(i, f, feat, ret, folds, True, []) for i, f in enumerate(fmls)]

    plain = live(a.cost)
    flat = live(torch.full((1, T), a.cost, dtype=torch.float32))
    vec = (a.cost * b["price_factor"]).float().view(1, -1)
    per_bar = live(vec)
    d1 = max(abs(float(p["val_score"]) - float(q["val_score"])) + abs(float(p["reward"]) - float(q["reward"]))
             for p, q in zip(plain, flat) if p["status"] == "ok")
    dev = torch.device(a.device)
    ev = TurboEvaluator(feat.to(dev), ret.to(dev), folds, True, vec, eng.bt.periods_per_year, "ftmo")
    got = ev.evaluate(fmls, [])
    d2 = max(abs(float(p["val_score"]) - g["val_score"]) + abs(float(p["reward"]) - g["reward"])
             for p, g in zip(per_bar, got) if p["status"] == "ok")
    st = sum(p["status"] != g["status"] for p, g in zip(per_bar, got))
    moved = sum(abs(float(p["val_score"]) - float(q["val_score"])) > 1e-4 for p, q in zip(plain, per_bar) if p["status"] == "ok")
    ok = sum(p["status"] == "ok" for p in plain)
    print(f"1. constant [1,T] cost vs plain number, live code: largest difference {d1:.2e}")
    print(f"2. per-bar cost, turbo ({a.device}) vs live code: status differences {st}, largest score difference {d2:.2e}")
    print(f"3. per-bar vs plain-number cost: {moved} of {ok} scores moved by more than 1e-4 "
          f"(price factor {float(b['price_factor'].min()):.2f}..{float(b['price_factor'].max()):.2f})")
    if d1 != 0.0 or st or d2 > 1e-4 or moved == 0:
        sys.exit("FAILED")
    print("PASS")


if __name__ == "__main__":
    main()
