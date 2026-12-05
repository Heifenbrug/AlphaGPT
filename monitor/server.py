"""Training monitor: one local page showing how far every factor-mining run has got, on this
machine and on others reached over ssh. Replaces the Streamlit dashboard (see monitor/README.md).

    python monitor/server.py [--port 8713] [--config monitor/machines.json]

Every POLL seconds it runs monitor/collect_status.py on each machine (directly here, over ssh
elsewhere; read-only), keeps (time, step, best) samples to work out speed and finish times, and
serves the page at http://127.0.0.1:PORT/.

Standard library only. Binds 127.0.0.1 only. Needs no keys, wallets, databases or exchange
accounts, and never starts, stops or changes a run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SAMPLES = HERE / "samples.json"
FRESH = 15 * 60  # a run whose log has not changed for longer is not moving
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
DEFAULT_CONFIG = {"machines": [{"id": "local", "name": "This computer", "runs": "runs"}]}

config: dict = {}
state: dict = {"machines": {}, "at": None}
samples: dict = {}  # "machine/run" -> [[t, step, best], ...]
lock = threading.Lock()


def load_config(path: Path) -> dict:
    if not path.exists():
        print(f"no {path.name}: watching ./runs on this computer only "
              f"(copy machines.example.json to machines.json to add machines)", flush=True)
        return DEFAULT_CONFIG
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for i, m in enumerate(cfg.get("machines", [])):
        m.setdefault("id", f"m{i}")
        m.setdefault("name", m["id"])
        if not any(k in m for k in ("runs", "ssh", "cmd")):
            raise SystemExit(f"machine {m['id']}: give runs (this computer), ssh + remote, or cmd")
    return cfg


def command(m: dict) -> tuple[list, str | None]:
    """The command that prints this machine's status, and the folder to run it in."""
    if "cmd" in m:
        return list(m["cmd"]), m.get("cwd")
    if "ssh" in m:
        remote = m.get("remote") or "cd ~/AlphaGPT && python3 monitor/collect_status.py"
        return SSH + [m["ssh"], remote], None
    runs = Path(m["runs"]).expanduser()
    if not runs.is_absolute():
        runs = ROOT / runs
    return [sys.executable, str(HERE / "collect_status.py"), "--runs", str(runs)], str(ROOT)


def collect(m: dict) -> dict:
    try:
        cmd, cwd = command(m)
        out = subprocess.run(cmd, capture_output=True, timeout=45, cwd=cwd)
        if out.returncode != 0:
            msg = (out.stderr or out.stdout).decode("utf-8", "replace").strip().splitlines()
            return {"ok": False, "error": (msg[-1] if msg else f"exit {out.returncode}")[:200]}
        return {"ok": True, **json.loads(out.stdout.decode("utf-8"))}
    except Exception as exc:  # unreachable, timeout, bad output: show it, keep polling
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def since_restart(pts: list) -> list:
    """Samples after the last time the step went back (a resumed run starts from a checkpoint)."""
    start = 0
    for i in range(1, len(pts)):
        if pts[i][1] < pts[i - 1][1]:
            start = i
    return pts[start:]


def speed(key: str, run: dict, now: float):
    """Seconds per step over the last 15 minutes since the last restart; else since the run began.
    A long window mixes in old speeds (after a code change, say) and shows the run slower than it is."""
    seg = since_restart(samples.get(key, []))
    recent = [p for p in seg if now - p[0] <= 15 * 60]
    for pts, rough in ((recent, False), (seg, True)):
        if len(pts) >= 2 and pts[-1][1] - pts[0][1] >= 3:
            return (pts[-1][0] - pts[0][0]) / (pts[-1][1] - pts[0][1]), rough
    step = run.get("step") or 0
    if step >= 3 and run.get("started"):
        return max(0.01, (now - run["started"]) / step), True
    return None, True


def speed_curve(key: str) -> list:
    """Seconds per step over 5-sample stretches, skipping restarts."""
    pts = samples.get(key, [])
    out = []
    for i in range(5, len(pts)):
        stretch = pts[i - 5: i + 1]
        if any(b[1] < a[1] for a, b in zip(stretch, stretch[1:])):
            continue
        steps = stretch[-1][1] - stretch[0][1]
        if steps > 0:
            out.append([round(stretch[-1][0]), round((stretch[-1][0] - stretch[0][0]) / steps, 3)])
    return out[-120:]


def poll_once() -> None:
    now = time.time()
    machines = config["machines"]
    with ThreadPoolExecutor(max(1, len(machines))) as pool:
        results = dict(zip([m["id"] for m in machines], pool.map(collect, machines)))
    with lock:
        for m in machines:
            r = results[m["id"]]
            old = state["machines"].get(m["id"], {})
            if r.get("ok"):
                r["lastOk"] = now
                for run in r.get("runs", []):
                    if run.get("step") is not None:
                        pts = samples.setdefault(f"{m['id']}/{run['name']}", [])
                        if not pts or pts[-1][1] != run["step"]:
                            pts.append([now, run["step"], run.get("best")])
                        del pts[:-300]  # about five hours at one sample a minute
            else:  # keep the last good data, mark it stale
                r = {**{k: v for k, v in old.items() if k not in ("ok", "error")}, **r}
            state["machines"][m["id"]] = r
        state["at"] = now
        SAMPLES.write_text(json.dumps(samples), encoding="utf-8")


def poller(every: int) -> None:
    while True:
        try:
            poll_once()
        except Exception as exc:  # never let the page die
            print("poll failed:", exc, flush=True)
        time.sleep(every)


def row(m: dict, run: dict | None, plan: dict | None, now: float) -> dict:
    s = (run or {}).get("settings") or {}
    total = (run or {}).get("total") or s.get("steps") or (plan or {}).get("steps") or 0
    step = (run or {}).get("step") or 0
    key = f"{m['id']}/{(run or plan)['name']}"
    curve = (run or {}).get("curve") or [p[2] for p in samples.get(key, []) if len(p) > 2 and p[2] is not None]
    out = {"name": (run or plan)["name"], "desc": s.get("desc") or (plan or {}).get("desc") or "",
           "step": step, "total": total, "left": max(0, total - step),
           "best": (run or {}).get("best"), "formula": (run or {}).get("formula"), "curve": curve[-80:],
           "updatedAt": (run or {}).get("updatedAt"), "evaluation": (run or {}).get("evaluation"),
           "spp": None, "rough": False, "eta": None}
    if run is None:
        out["status"] = "queued"
    elif run.get("done") or out["evaluation"]:
        out["status"] = "done"
    elif run.get("updatedAt") and now - run["updatedAt"] < FRESH:
        out["status"] = "running"
        out["spp"], out["rough"] = speed(key, run, now)
        out["speedCurve"] = speed_curve(key)
    else:
        out["status"] = "stopped"
    return out


def view() -> dict:
    now = time.time()
    with lock:
        machines_out, results = [], []
        counts = {"running": 0, "queued": 0, "done": 0, "stopped": 0}
        next_done = None
        for m in config["machines"]:
            r = state["machines"].get(m["id"], {})
            have = {run["name"]: run for run in r.get("runs", [])}
            placed, queues_out = set(), []
            for queue_name, plan in (m.get("queues") or {}).items():
                rows = [row(m, have.get(p["name"]), p, now) for p in plan]
                placed.update(p["name"] for p in plan)
                # runs in a queue go one after another: chain finish times at the running run's speed
                clock, rate = now, None
                for x in rows:
                    if x["status"] == "running" and x["spp"]:
                        rate = x["spp"]
                        clock = now + x["left"] * rate
                        x["eta"] = clock
                    elif x["status"] == "queued" and rate:
                        clock += x["total"] * rate
                        x["eta"] = clock
                queues_out.append({"name": queue_name, "rows": rows,
                                   "eta": clock if rate and clock > now else None})
            others = [row(m, run, None, now) for name, run in sorted(have.items()) if name not in placed]
            for x in others:
                if x["status"] == "running" and x["spp"]:
                    x["eta"] = now + x["left"] * x["spp"]
            for x in [x for q in queues_out for x in q["rows"]] + others:
                counts[x["status"]] += 1
                if x["status"] == "running" and x.get("eta") and (next_done is None or x["eta"] < next_done["eta"]):
                    next_done = {"name": x["name"], "machine": m["name"], "eta": x["eta"]}
                if x.get("evaluation"):
                    results.append({"machine": m["name"], **x})
            machines_out.append({"id": m["id"], "name": m["name"], "desc": m.get("desc", ""),
                                 "ok": r.get("ok", False), "error": r.get("error"), "lastOk": r.get("lastOk"),
                                 "queues": queues_out, "others": others})
        return {"now": now, "polledAt": state["at"], "machines": machines_out, "counts": counts,
                "next": next_done, "results": results}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/data.json":
            body, kind = json.dumps(view(), ensure_ascii=False).encode("utf-8"), "application/json"
        elif path in ("/", "/index.html"):
            body, kind = (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # quiet
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local page with the progress of every training run.")
    parser.add_argument("--port", type=int, default=8713)
    parser.add_argument("--config", default=str(HERE / "machines.json"))
    args = parser.parse_args()
    config = load_config(Path(args.config))
    if SAMPLES.exists():
        try:
            samples.update(json.loads(SAMPLES.read_text(encoding="utf-8")))
        except ValueError:
            pass
    threading.Thread(target=poller, args=(int(config.get("pollSeconds", 60)),), daemon=True).start()
    print(f"training monitor on http://127.0.0.1:{args.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
