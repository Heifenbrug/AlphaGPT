"""Report every training run on this machine as JSON on stdout.

Read-only, standard library only (any Python 3.9+), so it can run on a machine that only has the
training environment. The monitor page (monitor/server.py) calls it locally, or over ssh on other
machines:

    python monitor/collect_status.py [--runs RUNS_DIR]

A run is a folder in RUNS_DIR (default: runs/ next to this repo's model_core/). In it the
collector looks for, all optional:

    run.json              what you started: {"desc": "...", "steps": 1000}
    progress.json         written by a training script: {"step", "total", "best", "curve", "formula", "done"}
    train.log             stdout/stderr of the training (tqdm bars and "[12/1000]" are both understood)
    training_history.json and best_meme_strategy.json
                          written by model_core/engine.py when training ends: the run is finished
    evaluation.json       results on data the training never saw (schema in monitor/README.md)

progress.json wins over the log; the history file wins over both for the best-score curve.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POINTS = 80  # curve points sent to the page
TAIL = 65536  # bytes of log read from the end

# tqdm: " 12%|#2   | 120/1000 [01:23<10:00, ...]"; plain logs: "[120/1000]"
STEP_PATTERNS = (re.compile(rb"(\d+)/(\d+)\s*\["), re.compile(rb"\[(\d+)/(\d+)\]"))
BEST_PATTERNS = (re.compile(rb"BestScore=([-+0-9.eE]+)"), re.compile(rb"\bbest[=:]\s*([-+0-9.eE]+)", re.I))
KING = re.compile(rb"New King: Score ([-+0-9.eE]+).*?Formula (\[[^\]\r\n]*\])")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing, or being rewritten right now
        return None


def number(value):
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def thin(values: list, n: int = POINTS) -> list:
    values = [v for v in (number(x) for x in values) if v is not None]
    if len(values) <= n:
        return values
    k = len(values) / n
    return [values[min(len(values) - 1, int(i * k))] for i in range(n)] + [values[-1]]


def tail(path: Path) -> bytes:
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - TAIL))
        return f.read()


def from_log(log: Path) -> dict:
    if not log.exists():
        return {}
    text = tail(log)
    out: dict = {}
    for pattern in STEP_PATTERNS:
        found = pattern.findall(text)
        if found:
            out["step"], out["total"] = int(found[-1][0]), int(found[-1][1])
            break
    for pattern in BEST_PATTERNS:
        found = pattern.findall(text)
        if found:
            out["best"] = number(found[-1].decode())
            break
    king = KING.findall(text)
    if king:
        out.setdefault("best", number(king[-1][0].decode()))
        out["formula"] = king[-1][1].decode("utf-8", "replace")
    return out


def from_history(folder: Path) -> dict:
    h = read_json(folder / "training_history.json")
    if not isinstance(h, dict) or not h.get("best_score"):
        return {}
    best = h["best_score"]
    return {"best": number(best[-1]), "curve": thin(best), "step": len(best)}


def evaluation(folder: Path):
    path = folder / "evaluation.json"
    e = read_json(path)
    if not isinstance(e, dict):
        return None
    return {**e, "at": path.stat().st_mtime}


def latest_mtime(*paths: Path):
    times = [p.stat().st_mtime for p in paths if p.exists()]
    return max(times) if times else None


def run_status(folder: Path) -> dict:
    settings = read_json(folder / "run.json") or {}
    log, progress_path = folder / "train.log", folder / "progress.json"
    run = {"name": folder.name, "settings": settings if isinstance(settings, dict) else {},
           "started": latest_mtime(folder / "run.json"), "updatedAt": latest_mtime(log, progress_path)}
    run.update(from_log(log))
    progress = read_json(progress_path)
    if isinstance(progress, dict):
        run.update({k: progress[k] for k in ("step", "total", "best", "curve", "formula", "done") if k in progress})
        if "curve" in run:
            run["curve"] = thin(run["curve"])
    history = from_history(folder)
    if history:  # engine.py writes it at the very end
        run.update(history)
        run["total"] = run.get("total") or history["step"]
        run["done"] = True
    strategy = read_json(folder / "best_meme_strategy.json")
    if strategy is not None:
        run["done"] = True
        run["formula"] = json.dumps(strategy) if not isinstance(strategy, str) else strategy
    run["evaluation"] = evaluation(folder)
    return run


def collect(runs_dir: Path) -> list:
    if not runs_dir.is_dir():
        return []
    return [run_status(p) for p in sorted(runs_dir.iterdir()) if p.is_dir() and not p.name.startswith(".")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=str(ROOT / "runs"), help="folder with one sub-folder per run")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"now": time.time(), "runs": collect(Path(args.runs).expanduser())}, ensure_ascii=False))
