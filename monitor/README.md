# 训练监控页 / Training monitor

一个本机网页，显示每台机器上每个因子训练跑到哪一步、多快、大约什么时候跑完、最优分怎么变，以及跑完以后的留出期结果。它替代了原来的 `dashboard/`（Streamlit 看板），原因见仓库根目录的 README。

*A local page that shows, for every training run on every machine, the step reached, the speed, the expected finish time, the best-score curve and, once done, the held-out results. It replaces the old Streamlit `dashboard/`; the root README says why.*

- 只用 Python 标准库，不装任何依赖。 / Standard library only, nothing to install.
- 只监听 `127.0.0.1`。 / Binds `127.0.0.1` only.
- 只读：不需要私钥、钱包、数据库或交易所账号，不启动、不停止、不修改任何训练。 / Read-only: needs no private key, wallet, database or exchange account, and never starts, stops or changes a run.

## 用法 / Usage

1. 每个训练放在 `runs/` 下自己的文件夹里，并把输出写进 `train.log`。原版 `model_core/engine.py` 不用改：

   *Give every run its own folder under `runs/` and send its output to `train.log`. The original `model_core/engine.py` works unchanged:*

   ```bash
   mkdir -p runs/btc_h1 && cd runs/btc_h1
   echo '{"desc": "BTC · 1h", "steps": 1000}' > run.json      # optional
   PYTHONPATH=../.. python -m model_core.engine > train.log 2>&1
   ```

   训练结束时 `engine.py` 把 `training_history.json` 和 `best_meme_strategy.json` 写在当前文件夹里，监控页据此判断“已完成”。

   *When training ends, `engine.py` writes `training_history.json` and `best_meme_strategy.json` into the current folder; the page then shows the run as done.*

2. 启动监控页： / *Start the page:*

   ```bash
   python monitor/server.py              # http://127.0.0.1:8713/
   python monitor/server.py --port 8800
   ```

   没有 `monitor/machines.json` 时，只看本机的 `runs/`。 / *Without `monitor/machines.json` it watches this computer's `runs/` only.*

3. 多台机器：把 `machines.example.json` 复制成 `machines.json`（已在 `.gitignore` 里，不会被提交）再改。别的机器经 ssh 读取，要求能免密登录（`BatchMode=yes`），对方机器上也有这个仓库。

   *More machines: copy `machines.example.json` to `machines.json` (git-ignored) and edit it. Other machines are read over ssh with key login (`BatchMode=yes`); each needs a copy of this repo.*

   | 字段 / Field | 意思 / Meaning |
   |---|---|
   | `runs` | 本机的训练文件夹，相对仓库根目录 / runs folder on this computer, relative to the repo root |
   | `ssh`, `remote` | ssh 主机别名，和在对方机器上运行的命令 / ssh host alias, and the command to run there |
   | `cmd` | 或者直接给一条命令（列表），输出同样的 JSON / or any command (a list) that prints the same JSON |
   | `queues` | 可选：按顺序排队的训练，用来推算整条队列的完成时间 / optional: runs queued one after another, for finish-time estimates |
   | `pollSeconds` | 多久收一次，默认 60 / how often to poll, default 60 |

   在别的电脑上看这个页面，用 ssh 端口转发，不要把监听地址改成 `0.0.0.0`：

   *To view it from another computer, forward the port over ssh rather than binding `0.0.0.0`:*

   ```bash
   ssh -L 8713:127.0.0.1:8713 <the machine running server.py>
   ```

## 训练文件夹里认哪些文件 / Files read in a run folder

都是可选的。 / *All optional.*

| 文件 / File | 内容 / Content |
|---|---|
| `run.json` | `{"desc": "...", "steps": 1000}`：页面上的说明和总步数 / description and total steps |
| `train.log` | 训练输出。认 tqdm 进度条（`120/1000 [...]`、`BestScore=`）、`[120/1000]` 和 `best=`，以及 `New King: ... Formula [...]` / training output |
| `progress.json` | 自己的训练脚本可以写这个，优先于日志 / your own script may write this; it wins over the log: `{"step": 120, "total": 1000, "best": 0.42, "curve": [...], "formula": "...", "done": false}` |
| `training_history.json`, `best_meme_strategy.json` | `engine.py` 跑完时写的，表示已完成 / written by `engine.py` at the end: the run is done |
| `evaluation.json` | 留出期结果，进“结果”表 / held-out results, shown in the results table |

`evaluation.json` 的格式（百分数用 % 值，例如 -1.25 表示 −1.25%）： / *Format (percentages as % values):*

```json
{
  "formula": "ADD(ret, DECAY(pressure))",
  "heldOut":        {"returnPct": -1.25, "sharpe": -0.3, "noCostPct": 2.1, "holdPct": 5.5, "turnover": 0.12},
  "trainingPeriod": {"returnPct": 12.5}
}
```

`returnPct` 是扣掉真实成本以后的收益，`noCostPct` 是不扣成本的，`holdPct` 是同期买入持有。原版仓库没有生成这个文件的脚本，要自己写。

*`returnPct` is after real costs, `noCostPct` before costs, `holdPct` buy-and-hold over the same period. The original repo has no script that writes this file; write your own.*

## 速度和完成时间怎么算 / How speed and finish times are worked out

- 每次收集记下（时间，步数，最优分），存在 `monitor/samples.json`（不提交）。 / *Each poll keeps (time, step, best) in `monitor/samples.json` (git-ignored).*
- 速度只用最近 15 分钟、而且是最近一次从检查点重启之后的采样。窗口太长会混进以前的速度（例如改代码提速之前），显示得比实际慢。 / *Speed uses only the last 15 minutes since the last restart; a longer window mixes in older speeds.*
- 队列里排着的训练，按正在跑的那个的速度依次推算，只是粗估：不同数据的每步耗时不一样。 / *Queued runs are chained at the running run's speed: a rough guess, since step times differ by data.*
- 日志 15 分钟没动，就显示“已停”。 / *A log untouched for 15 minutes shows as stopped.*
