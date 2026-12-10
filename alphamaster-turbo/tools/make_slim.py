"""Build slim/src from ref/src: the reference minus what our use of it can never reach.

    python tools\\make_slim.py

"Our use" = run_core.py (data, train, eval), long_history.py, formula_check.py, factor_anatomy.py,
reference_test.py, excluded_book.py, tests_speed/*, and this experiment. Removed:
  - code nothing refers to (tools/dead_defs.py: _ema placeholder, GT/LT/AND/OR helpers left after
    those operators were dropped, validate_formula_structure, target_to_direction, ...);
  - the MetaTrader 5 / live-data / web-log side: data_manager.py, fetcher.py, kline_cache.py,
    utils/, the MT5, risk and lot settings in config.py, the timeframe alias table;
  - branches the configuration rules out: parallel evaluation (PARALLEL_EVAL = False), islands /
    migration hooks (N_ISLANDS = 1), the non-walk-forward path (folds exist for every file with
    the minimum 300 bars), multi-symbol scoring (every run is one symbol), the "forex" and
    "standard" reward modes (run_core always sets "ftmo"), train_file's --from-scratch and CLI;
  - QKNorm (the model never instantiates it), the active_features.json allowlist (no such file).
What is left behaves bit for bit like the reference on everything the tools call:
tests/check_slim.py checks that.
"""
from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REF, SLIM = HERE / "ref" / "src", HERE / "slim" / "src"


def drop_defs(path: Path, names: set[str]) -> None:
    """Remove functions / classes / methods with these names (with their decorators)."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cut = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            cut.append((start, node.end_lineno))
    lines = src.splitlines(keepends=True)
    for a, b in sorted(cut, reverse=True):
        del lines[a - 1:b]
    path.write_text("".join(lines), encoding="utf-8")


def sub(path: Path, old: str, new: str, count: int = 1) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(old) == count, f"{path.name}: expected {count} x {old[:60]!r}, found {s.count(old)}"
    path.write_text(s.replace(old, new), encoding="utf-8")


def cut_between(path: Path, start: str, end: str, keep_end: bool = True, new: str = "") -> None:
    s = path.read_text(encoding="utf-8")
    a = s.index(start)
    b = s.index(end, a + len(start))
    path.write_text(s[:a] + new + (s[b:] if keep_end else s[b + len(end):]), encoding="utf-8")


def main() -> None:
    if SLIM.exists():
        shutil.rmtree(SLIM)
    shutil.copytree(REF, SLIM, ignore=shutil.ignore_patterns("__pycache__", ".env"))
    for p in ("data_pipeline/data_manager.py", "data_pipeline/fetcher.py", "data_pipeline/kline_cache.py"):
        (SLIM / p).unlink()
    shutil.rmtree(SLIM / "utils")
    mc = SLIM / "model_core"

    # ── config.py: only what the code reads ──────────────────────────────
    (SLIM / "config.py").write_text('''"""Global settings the research core reads (slim: MT5, risk and live settings removed)."""
import torch


class Config:
    MIN_BARS = 300               # inspect_parquet_file refuses shorter files
    DEVICE = torch.device("cpu")  # model_core.config.ModelConfig.DEVICE is the one training uses
    COST_RATE = 0.0003           # cost a side; run_core train --cost overrides it
    MIN_TRADE_EXPOSURE = 0.05    # |tanh(factor)| below this is a flat position
    STRATEGY_FILE = "best_mt5_strategy.json"   # strategy file when no symbol is given
''', encoding="utf-8")

    # ── data_pipeline/parquet_manager.py ─────────────────────────────────
    pm = SLIM / "data_pipeline" / "parquet_manager.py"
    sub(pm, "from data_pipeline.data_manager import MT5DataManager\n", "")
    cut_between(pm, "_TF_ALIASES: dict[str, str] = {", "\n}\n", keep_end=False,
                new="_TF_ALIASES: dict[str, str] = {}  # slim: canonical names only (SYMBOL_H1.parquet ...)")
    sub(pm, "MT5DataManager._compute_target_ret(", "_compute_target_ret(")
    s = (REF / "data_pipeline" / "data_manager.py").read_text(encoding="utf-8")
    fn = ast.parse(s)
    for node in ast.walk(fn):
        if isinstance(node, ast.FunctionDef) and node.name == "_compute_target_ret":
            body = "".join(s.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
    body = re.sub(r"^    ", "", body, flags=re.M)
    sub(pm, "\nclass ParquetDataManager:", "\n" + body + "\n\nclass ParquetDataManager:")

    # ── train_file.py ─────────────────────────────────────────────────────
    tf = SLIM / "train_file.py"
    sub(tf, "from utils.train_logging import configure_train_stdio\n\nconfigure_train_stdio()\n", '''for _stream in (sys.stdout, sys.stderr):   # UTF-8 logs, plain loguru lines (was utils.train_logging)
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
from loguru import logger as _logger

_logger.remove()
_logger.add(sys.stdout, format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} - {message}",
            colorize=False, level="INFO")
''')
    s = tf.read_text(encoding="utf-8")
    a = s.index("    if from_scratch:")
    b = s.index("    elif ckpt_files:")
    s = s[:a] + "    if from_scratch:\n        raise NotImplementedError(\"slim: --from-scratch removed (run_core never uses it)\")\n" + s[b:]
    s = s[:s.index('\nif __name__ == "__main__":')] + "\n"
    tf.write_text(s, encoding="utf-8")
    drop_defs(tf, {"_seed_best_from_strategy"})

    # ── strategy_manager/signal.py ────────────────────────────────────────
    sg = SLIM / "strategy_manager" / "signal.py"
    s = sg.read_text(encoding="utf-8")
    s = s[:s.index("# ── 动作常量")]
    s = s.replace("ENTRY_THRESHOLD: float = 0.3\nEXIT_THRESHOLD:  float = 0.1\n", "")
    sg.write_text(s, encoding="utf-8")
    drop_defs(sg, {"target_to_direction"})

    # ── model_core/alphagpt.py, vm.py, ops.py, features.py ────────────────
    drop_defs(mc / "alphagpt.py", {"QKNorm"})
    drop_defs(mc / "vm.py", {"validate_formula_structure", "is_positive_only_op", "is_infected_propagating",
                             "is_sign_restoring"})
    cut_between(mc / "vm.py", "# ── 扩展后词表规模说明", "class StackVM:", new="")
    ops = mc / "ops.py"
    drop_defs(ops, {"_ema", "_gt", "_lt", "_and", "_or"})
    s = ops.read_text(encoding="utf-8")
    s = re.sub(r"\n# 动态断言：导出视图与注册表严格一致.*?\n(?=\n\n# ── Task 3\.3)", "\n", s, flags=re.S)
    s = re.sub(r"\n# Task 3\.3：新增算子必须全部在册.*?\n(?=\n\n# ── Task 3\.4)", "\n", s, flags=re.S)
    s = re.sub(r"\n# Task 3\.4：新增算子必须全部在册.*\Z", "\n", s, flags=re.S)
    ops.write_text(s, encoding="utf-8")
    ft = mc / "features.py"
    drop_defs(ft, {"_ret20", "_load_active_feature_allowlist"})
    s = ft.read_text(encoding="utf-8")
    s = re.sub(r"_ACTIVE_FEATURES = _load_active_feature_allowlist\(\)\n", "", s)
    s = s.replace("    if _ACTIVE_FEATURES is not None and _name not in _ACTIVE_FEATURES:\n        continue\n", "")
    ft.write_text(s, encoding="utf-8")

    # ── model_core/backtest.py: one symbol, "ftmo" ────────────────────────
    bt = mc / "backtest.py"
    drop_defs(bt, {"_symbol_consistency", "_cost_stress", "_reversal_bonus", "_symmetry_check"})
    s = bt.read_text(encoding="utf-8")
    a = s.index("        if N == 1:\n            beta_pen = self._beta_neutral_penalty(position)")
    b = s.index("    # ──────────────────────────────────────────────────────────────────────\n    # 公开接口")
    s = s[:a] + '''        if N != 1 or ModelConfig.REWARD_MODE != "ftmo":
            raise NotImplementedError("slim: one symbol and REWARD_MODE 'ftmo' only (what run_core trains)")
        beta_pen = self._beta_neutral_penalty(position)
        consist = self._half_consistency_bonus(pnl)
        return (
            0.80 * ann_ret           # 主目标：年化绝对收益（FTMO 加权）
            + 0.05 * port_sortino    # 风险调整辅助（降权）
            + 0.10 * port_calmar     # 回撤控制（保持，对齐 10% Max Loss）
            + 0.03 * ts_ic           # IC 预测方向（降权）
            + 0.02 * tq              # 交易频率质量（降权）
            + exp_pen                # 稀疏惩罚
            + beta_pen               # Beta 中性惩罚
            + consist                # 前后一致性奖惩
        )

''' + s[b:]
    bt.write_text(s, encoding="utf-8")

    # ── model_core/engine.py ──────────────────────────────────────────────
    en = mc / "engine.py"
    drop_defs(en, {"_fallback_data_file_for_symbol", "_init_parallel_eval"})
    sub(en, '''        # ── 并行评估线程池（CPU 利用率优化）──────────────────────────────
        self._eval_pool = None
        self._eval_workers = 1
        if ModelConfig.PARALLEL_EVAL:
            self._init_parallel_eval()
''', "")
    s = en.read_text(encoding="utf-8")
    a = s.index("                else:\n                    T_total = res.shape[1]")
    b = s.index("                ic_full, ic_stab_full = AlphaEngine._compute_ic(res, t_ret)")
    s = s[:a] + s[b:]
    s = s.replace("                if use_wf:\n                    fold_tr, fold_vl, fold_ic = [], [], []",
                  "                if not use_wf:\n                    raise NotImplementedError(\"slim: walk-forward folds only\")\n"
                  "                if True:\n                    fold_tr, fold_vl, fold_ic = [], [], []", 1)
    a = s.index("            # 并行提交所有公式评估任务")
    b = s.index("            # ── 串行后处理")
    s = s[:a] + '''            results = [
                self._eval_formula_task(i, fml, feat, t_ret, folds, use_wf, factor_pool_snapshot)
                for i, fml in enumerate(all_fmls)
            ]

''' + s[b:]
    a = s.index("            # ── Part F: Migration hook")
    b = s.index("            # ── Part G: Entropy collapse")
    s = s[:a] + s[b:]
    s = s.replace("              migration_hook=None, verbose_header: bool = True):",
                  "              verbose_header: bool = True):")
    a = s.index("            if not strategy_data.get(\"data_file\") and self.target_symbol:")
    b = s.index("            # 原子写入：先写 tmp，再 os.replace 覆盖")
    s = s[:a] + s[b:]
    en.write_text(s, encoding="utf-8")

    # ── model_core/config.py: switches that no longer exist ───────────────
    cfg = mc / "config.py"
    s = cfg.read_text(encoding="utf-8")
    a = s.index("    # ── 多起点并行（Island）")
    b = s.index("    # ── 因子去相关参数")
    s = s[:a] + s[b:]
    a = s.index("    # ── 并行评估（已实测关闭）")
    s = s[:a].rstrip() + "\n"
    cfg.write_text(s, encoding="utf-8")
    print("slim/src written")


if __name__ == "__main__":
    main()
