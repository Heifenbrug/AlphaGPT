"""Turn work/final_bench.txt (one JSON line per run) into the README's results table.

    python tools/results_table.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def main():
    rows = [json.loads(l) for l in (HERE / "work" / "final_bench.txt").read_text(encoding="utf-8").splitlines()
            if l.startswith("{")]
    ref = {r["name"]: r["s_per_step"] for r in rows if "policy" not in r}
    out = ["| 数据 | 版本 | 设备 | 步数 | 每步（稳态中位数） | 每步（含开头录图，平均） | 比原版快 |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        name = r["name"].replace("EURUSD_", "EUR ")
        if "policy" not in r:
            out.append(f"| {name} | 原版 | CPU 8 线程 | {r['steps']} | — | {r['s_per_step'] * 1000:,.0f} 毫秒 | 1× |")
            continue
        med = r.get("steady_ms_median")
        base = ref.get(r["name"])
        sp_med = f"{base * 1000 / med:.0f}×" if (base and med) else "—"
        sp_avg = f"{base / r['s_per_step']:.0f}×" if base else "—"
        dev = "GPU（RTX 5090 笔记本）" if r["device"] == "cuda" else "CPU 8 线程"
        out.append(f"| {name} | 极速版 `{r['policy']}` | {dev} | {r['steps']} | "
                   f"{med:,.1f} 毫秒 | {r['s_per_step'] * 1000:,.1f} 毫秒 | {sp_med}（平均 {sp_avg}） |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
