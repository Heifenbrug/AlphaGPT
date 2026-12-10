"""Configure the reference engine (ref/src, a copy of alphamaster/src) the way the training runs used it.

Same switches as run_core.py train for the 1-minute lanes: "ftmo" scoring, a real IB cost a
side, --logic-screen, --block-gen, --dedupe. No AH features. Data comes from a .pt bundle
written by bench/prep_data.py.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
# AMT_SRC=slim/src runs everything against the slim copy instead of the reference
REF_SRC = Path(os.environ["AMT_SRC"]).resolve() if os.environ.get("AMT_SRC") else HERE / "ref" / "src"
if str(REF_SRC) not in sys.path:
    sys.path.insert(0, str(REF_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402

START_DEPENDENT_OPS = ("SCALE", "JUMP")


class BundleData:
    """What AlphaEngine.train reads from a data manager."""

    def __init__(self, bundle: dict, device: str = "cpu"):
        self.feat_tensor = bundle["feat"].to(device)
        self.target_ret = bundle["target_ret"].to(device)
        self.raw_dict = {"time": bundle["time"]}
        self.symbols = [bundle["name"].split("_")[0]]


def load_bundle(name: str) -> dict:
    return torch.load(HERE / "work" / f"{name}.pt", weights_only=False)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def screen_fails(bundle: dict):
    """run_core.logic_screen's test: fewer than 2 informative inputs, or SCALE / JUMP."""
    names = bundle["token_names"]
    n_feat = bundle["feature_count"]
    banned = {i for i, n in enumerate(names) if n in START_DEPENDENT_OPS}
    useless = {i for i in range(n_feat) if names[i] in set(bundle["constant"])}

    def fails(fml) -> bool:
        toks = [int(t) for t in fml]
        return len({t for t in toks if t < n_feat and t not in useless}) < 2 or any(t in banned for t in toks)

    return fails


def configure(bundle: dict, cost: float = 0.00004, screen: bool = True, block: bool = True,
              dedupe: bool = True, steps: int | None = None):
    """Set the same class-level switches run_core.train sets. Returns the logic-screen test."""
    from config import Config
    from model_core.config import ModelConfig
    from model_core.engine import AlphaEngine, ConstrainedSampler

    ModelConfig.REWARD_MODE = "ftmo"
    Config.COST_RATE = cost
    if steps:
        ModelConfig.TRAIN_STEPS = steps
    names = bundle["token_names"]
    n_feat = bundle["feature_count"]
    useless = {i for i in range(n_feat) if names[i] in set(bundle["constant"])}
    fails = screen_fails(bundle)
    if screen and not getattr(AlphaEngine, "_screened", False):
        original = AlphaEngine._eval_formula_task

        def screened(self, idx, fml, *args, **kwargs):
            if fails(fml):
                return {"idx": idx, "status": "const", "reward": -2.0, "val_score": -2.0, "fml": fml}
            return original(self, idx, fml, *args, **kwargs)

        AlphaEngine._eval_formula_task = screened
        AlphaEngine._screened = True
    if block:
        ConstrainedSampler.BANNED = frozenset(
            {i for i, n in enumerate(names) if n in START_DEPENDENT_OPS} | useless)
        ConstrainedSampler.INFORMATIVE = frozenset(set(range(n_feat)) - useless)
        ConstrainedSampler.MIN_DISTINCT = 2
    AlphaEngine.DEDUPE_OUTPUT = dedupe
    return fails


def make_engine(bundle: dict, device: str = "cpu"):
    from model_core.config import ModelConfig
    from model_core.engine import AlphaEngine

    ModelConfig.DEVICE = torch.device(device)
    eng = AlphaEngine(data_manager=BundleData(bundle, device), target_symbol=bundle["name"].split("_")[0])
    return eng
