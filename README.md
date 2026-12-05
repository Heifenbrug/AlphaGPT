# AlphaGPT

> ## 本分叉的改动 / Changes in this fork
>
> 这是 [imbue-bit/AlphaGPT](https://github.com/imbue-bit/AlphaGPT) 的分叉，用于因子提炼的研究。和原版相比只改了三处：
>
> 1. **删掉了 `dashboard/`（Streamlit 看板“MemeAlpha Commander”）。** 它在网页进程里读取 `SOLANA_PRIVATE_KEY`（只为了算出钱包地址、显示余额），还要连 Postgres 和 Solana RPC。一个看进度的网页不该拿着钱包私钥；而且我们只用因子训练，不用链上执行。删掉以后，看板上的“EMERGENCY STOP”按钮也没了：`strategy_manager` 仍然认 `STOP_SIGNAL` 文件，需要时在运行目录里执行 `echo STOP > STOP_SIGNAL`。
> 2. **新增 `monitor/`：训练监控页。** 显示每台机器上每个训练跑到哪一步、多快、大约什么时候跑完、最优分怎么变，以及跑完以后的留出期结果。只用 Python 标准库，只监听 `127.0.0.1`，只读文件，不需要任何私钥、钱包、数据库或交易所账号。原版 `model_core/engine.py` 不用改就能被它监控。用法见 [monitor/README.md](monitor/README.md)。
> 3. **新增 [docs/PERFORMANCE_NOTES.md](docs/PERFORMANCE_NOTES.md)：训练提速笔记。** 我们在一个同类项目上把训练每步提速约 13 倍的三处改法（只有思路，没有代码），以及读 AlphaGPT 代码时注意到的几点：每步逐个计算 8192 个公式；特征标准化和 `JUMP` 用了整段数据的统计量，也就是用到了未来数据。
>
> `model_core/`、`data_pipeline/`、`strategy_manager/`、`execution/` 都没有改。`requirements.txt` 去掉了只有看板才用的 `streamlit`、`plotly`。
>
> 快速开始： / *Quick start:*
>
> ```bash
> python monitor/server.py        # then open http://127.0.0.1:8713/
> ```
>
> ---
>
> *This is a fork of [imbue-bit/AlphaGPT](https://github.com/imbue-bit/AlphaGPT) used for factor-mining research. Three changes:*
>
> 1. ***Removed `dashboard/`*** *(the Streamlit "MemeAlpha Commander" page). It loads `SOLANA_PRIVATE_KEY` into the web process just to derive the wallet address and show a balance, and connects to Postgres and a Solana RPC. A progress page should not hold a wallet's private key, and we use only the factor training, not the on-chain execution. Its EMERGENCY STOP button is gone with it: `strategy_manager` still honours a `STOP_SIGNAL` file, so run `echo STOP > STOP_SIGNAL` in its working folder when needed.*
> 2. ***Added `monitor/`, a training monitor:*** *step, speed, expected finish time and best-score curve of every run on every machine, plus held-out results once done. Python standard library only, binds `127.0.0.1` only, reads files only, needs no keys, wallet, database or exchange account. It watches the original `model_core/engine.py` unchanged. See [monitor/README.md](monitor/README.md).*
> 3. ***Added [docs/PERFORMANCE_NOTES.md](docs/PERFORMANCE_NOTES.md):*** *three rewrites that made each training step about 13 times faster in a similar project (ideas only, no code), and what we noticed in AlphaGPT's code: 8192 formulas evaluated one by one per step, and feature normalisation and `JUMP` using whole-series statistics, i.e. future data.*
>
> *`model_core/`, `data_pipeline/`, `strategy_manager/` and `execution/` are unchanged. `streamlit` and `plotly`, used only by the dashboard, are dropped from `requirements.txt`.*
>
> 下面是原版 README。 / *Below is the original README.*

![](showcase.png)

*在 AlphaGPT 开源后，社区曾使用开源版本管理了 1.66 亿人民币规模资金。*

[时隔数月后，项目作者再次受到了人身安全威胁。](https://github.com/imbue-bit/fuck_all_tian)

也许金融真的是一个意外死亡率很高的行业🤔

---

如果您觉得 AlphaGPT 很有用，可以通过以下渠道捐助作者：

![](helpme.jpg)

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=imbue-bit/AlphaGPT&type=date&legend=top-left)](https://www.star-history.com/#imbue-bit/AlphaGPT&type=date&legend=top-left)
