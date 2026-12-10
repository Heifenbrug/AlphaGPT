# alphamaster-turbo：因子训练极速版（参考实现和优化说明）

> **这是什么。** 2026-12 我们给 AlphaMaster 写的 GPU 极速训练引擎。AlphaMaster 是在 AlphaGPT 思路上做的因子提炼项目（AGPL-3.0），这里收的是代码和实测说明，供用 AlphaGPT 或类似“公式生成 + 回测打分”框架的人参考。
>
> **不能直接运行。** 这份引擎要对着 AlphaMaster 研究核心（提交 `32b5c60`，见 [docs/ALPHAMASTER_COMMIT.txt](docs/ALPHAMASTER_COMMIT.txt)）和我们自己的训练入口 `run_core.py` 跑，这两样都**不在本仓库**。AlphaMaster 的代码不是我们的，不随本目录发布。所以这里是参考实现和说明，不是开箱即用的工具。
>
> **许可证。** 本目录的代码按 AlphaMaster 的算法逐位复现，属于它的衍生作品，按 **AGPL-3.0** 发布，见 [LICENSE](LICENSE)。仓库根目录的 Apache-2.0 只管 AlphaGPT 原有的文件，不管本目录。
>
> *English summary: a GPU training engine we wrote in 2026-12 for AlphaMaster, a factor-mining project built on AlphaGPT's ideas (AGPL-3.0). On an RTX 5090 laptop GPU a training step on 1-minute data went from 4.6 s to 47 ms (about 99×), and on hourly data from 2.4 s to 43 ms (about 56×). The gains come from batched scoring of all formulas and folds at once, a cross-step cache of sub-expressions, table-driven sampling masks, a gradient-free sampling pass, and CUDA Graphs. An `exact` mode reproduces the original bit for bit on CPU. The folder also holds 23 property tests, a list of implicit invariants with proofs or counterexamples (docs/INVARIANTS.md), and an assessment of the scoring problems found (docs/SCORING_ASSESSMENT.md). It needs the AlphaMaster research core at commit 32b5c60 and our own `run_core.py` wrapper, neither of which is included, so it is a reference, not a drop-in tool. Licensed AGPL-3.0 as a derivative of AlphaMaster.*

## 1. 目标

当时给自己定了四条：
1. 训练快 100 倍；
2. 删掉一半代码，不破坏任何结果；
3. 把修过的每个 bug 写成属性测试；
4. 找出代码里默认成立、却没人写明的条件，逐条证明或找反例。

做的时候在用的训练代码一个字节没改，极速版是独立的实验。

## 2. 速度

同一台电脑（Core Ultra 9 290HX 笔记本，RTX 5090 笔记本版），同样的训练设置：ftmo 打分，每边成本 0.00004，开着逻辑筛、生成掩码和输出去重。

| 数据 | 版本 | 设备 | 步数 | 每步（稳态中位数） | 每步（含开头录图，平均） | 比原版快 |
|---|---|---|---|---|---|---|
| EUR H1 | 原版 | CPU 8 线程 | 60 | — | 2,385 毫秒 | 1× |
| EUR M1 | 原版 | CPU 8 线程 | 30 | — | 4,617 毫秒 | 1× |
| EUR H1 | 极速版 `graph` | GPU | 500 | 42.6 毫秒 | 51.0 毫秒 | 56×（平均 47×） |
| EUR M1 | 极速版 `graph` | GPU | 500 | 46.8 毫秒 | 61.0 毫秒 | 99×（平均 76×） |
| EUR H1 | 极速版 `fast` | CPU 8 线程 | 60 | 378.2 毫秒 | 384.8 毫秒 | 6× |
| EUR M1 | 极速版 `fast` | CPU 8 线程 | 30 | 1,660.7 毫秒 | 1,638.6 毫秒 | 3× |
| EUR H1 | 极速版 `exact` | CPU 8 线程 | 60 | 844.1 毫秒 | 838.0 毫秒 | 3× |

- “稳态中位数”不含开头几步：录 CUDA Graph 一次要约 3–4 秒。
- 原版步数少，是因为它太慢。各次运行都从头开始，种子相同。
- H1 没到 100 倍：数据小，每步约 100 组小运算的调度开销成了下限。
- CPU 上只有 3–6 倍：CPU 上的大头是算子本身的计算量。

## 3. 怎么做到的

| 改动 | 原来的耗时 | 现在 | 结果是否不变 |
|---|---|---|---|
| **批量打分**：所有公式、所有折一起算；仓位和盈亏每条公式只算一次（原来每折重算一遍）；相邻两折共用的那段只算一次 | 每步时间的 61–77% | GPU 上 1 分钟数据约 10 毫秒 | CPU 上逐位相同或最多差 2.4e-7；GPU 上和原版放在 GPU 上跑相比，最多差 4e-6 |
| **子式缓存**：公式拆成子式，同样的子式整个训练只算一次（跨步缓存，ADD/MUL 等按交换律合并）；分数按输出缓存（精英回放的 48 条每步都在重算） | — | 500 步里 52–59% 的公式直接命中缓存 | 逐位相同（依据：不变量 I2） |
| **按层批算**：同一层、同一算子的子式一次算一批 | 每个子式一次调用 | 每层每种算子一次调用 | 每行就是原来的单条计算 |
| **查表掩码**：采样掩码从“每条公式 × 每个符号”的 Python 循环改成查表 | 约 8% | 不到 1 毫秒 | 逐位相同（6000 个状态全查） |
| **采样不建梯度图**：之后一次前向算全部 192 条的对数概率（原来是 16 次带梯度的前向） | 约 27% | 见下 | 梯度的期望相同，dropout 噪声不同（`fast`） |
| **CUDA Graph**：采样 8 步、整次参数更新（前向、反向、裁剪、AdamW、LoRD）、整段打分，各录成一张图，每步只发一次 | Windows 上每个小内核启动几十微秒 | 采样约 6 毫秒，更新约 6 毫秒 | 同 `fast`；采样用 Gumbel 最大值法（与原分布相同） |
| **去重指纹上 GPU**：精英池去重的输出指纹在 GPU 上批量算；历史文件每 20 步写一次 | 1 分钟数据约 17 毫秒/步 | 约 2 毫秒 | 判重结果相同 |

代码入口：`turbo/engine.py`（训练循环）、`turbo/fasteval.py`（批量打分、子式缓存）、`turbo/sampler.py`（查表掩码）、`turbo/graphs.py`（CUDA Graph）、`turbo/selfcheck.py`（开训前和参考代码比对）。各文件开头有详细说明。

**三种模式**（`--policy`）：
- `exact`：保留原版的逐步前向和随机数顺序。CPU 上同种子对比，采出的公式、最优分序列和最优公式逐位相同；检查点就是原版格式，两边可以互相续训（`tests/check_ckpt_compat.py`）。
- `fast`：采样不建梯度图。CPU、GPU 都能用。
- `graph`：`fast` 加 CUDA Graph，只能用在 NVIDIA GPU 上，最快。

`fast` 和 `graph` 的训练轨迹和原版不同（随机数用法和 dropout 噪声不同）。它们优化的是同一个目标，最优分走势和原版同一量级，但“同样步数、同样质量”没有用完整训练对比过。

## 4. 删一半代码：只删到 21.5%

`tools/make_slim.py` 从 AlphaMaster 研究核心生成精简版：代码行 4418 → 3470（不含空行、注释、文档字符串，`tools/count_lines.py` 统计）。精简版本身是 AlphaMaster 的代码，不在本目录。

**没删到一半的原因：**
- `tools/dead_defs.py` 查出完全没人引用的函数只有 155 行。
- 能删的大块是我们走不到的功能：MT5 实时取数、多品种打分、并行评估和多岛、另外两种打分模式、命令行入口、风控和手数配置。
- 剩下的每一行都在实际训练里执行，再删就会改变训练结果。

**不破坏的证据**（`tests/check_slim.py`，原版和精简版逐位比较）：65 个特征、600 条公式的输出、滚动验证分、20 步训练的完整历史和精英池、检查点里的权重和优化器状态，全部逐位相同。

## 5. 修过的 bug 写成属性测试

`tests/test_properties.py`，共 23 个，对大量随机输入检查“修过的 bug 不再出现”。随机输入专挑难的：平段、并列值、尖峰、极小和极大的数值、常数序列。

| 来源 | 性质 |
|---|---|
| 防未来数据 | 62 个算子都不看未来；最终标准化不看未来；65 个特征用前 t 根算和用全段算结果相同；第一折训练分与最后一根无关（AlphaGPT 的 `torch.roll` 回绕） |
| 三处提速（见本仓库 [docs/PERFORMANCE_NOTES.md](../docs/PERFORMANCE_NOTES.md)） | EMA 倍增扫描 = 原来的逐根循环；O(T) 滚动 z 分数 = unfold 写法；换手计数 = 原来的循环 |
| 训练开关 | 掩码采出的公式合法、不含禁用符号、至少 2 个有效输入；`allows()` 与掩码完全一致；逻辑筛；输出去重；精英池大小、无重复、堆序 |
| 原作者标注的修复 | JUMP 预热期为 0；DECAY/WMA 保持常数；分位数与排名一致；EMA 前缀一致；标准化只看最近 500 根；Sortino 分母下限；相关惩罚只看训练段；成本单一来源；原子写文件；稀疏品种算不活跃 |
| 极速版本身 | 批量打分 = 原版逐条打分 |

## 6. 隐含不变量和打分问题

- [docs/INVARIANTS.md](docs/INVARIANTS.md)：14 条“代码默认成立”的条件，3 条成立（2 条证明、1 条只测试），11 条有反例。影响打分的几条：
  - “交易频率”分项对所有公式恒为 −2；
  - 训练段和验证段之间的间隔永远是 0；
  - IC 门控、样本外门控、相关惩罚都是乘法，分数为负时奖惩反了；
  - “熵下限”惩罚没有梯度，等于没加；
  - 续训后输出去重会漏。
- [docs/SCORING_ASSESSMENT.md](docs/SCORING_ASSESSMENT.md)：这些问题实际多常见、改了是否更好。结论：
  - 负分时奖惩反了很常见（训练分 79–81% 是负的），但修正版没有全面更好；
  - 1 分钟数据上真正卡脖子的是成本：两种打分选出的公式，扣真实成本后在留出期都亏钱。

这些问题是在 AlphaMaster 上查出来的。AlphaGPT 的打分写法不同（`MemeBacktest`），有没有同样的问题没查过；凡是“用乘法给可能为负的分数加奖惩”的写法，都值得自查。AlphaGPT 自己的几点观察见本仓库 `docs/PERFORMANCE_NOTES.md` 最后一节。

## 7. 其他平台

**显存小的显卡**（10 GB RTX 3080 实测）：设下面的环境变量，不设时行为不变。
- `TURBO_CACHE_GB=1`：公式缓存上限。
- `TURBO_SCORE_ROWS=48`：每个打分图最多 48 行，多的分块算（192 行的图约占 5 GB）。
- `TURBO_WORK_GB=0.5`：算子和标准化按行分块。
- `TURBO_MEM_FRACTION=0.8`：本进程的显存上限，超了就回收缓存或报内存不足，不会被 Windows 换到内存里慢慢爬。
- 3 分钟数据（12.29 万根）3,000 步，每步中位 79 毫秒，峰值 5.11 GB，全程不变慢。

**苹果芯片（MPS，Mac mini M4 实测）**：`--device mps`，`--policy` 自动用 `fast`。
- 苹果 GPU 没有 float64：滚动 z 分数改用分块 float32 算法，接近常数的窗口放回 CPU；每个算子开训前和 CPU 比对，差超过 2e-5 的固定在 CPU 上算（JUMP、TS_ZSCORE_10/20、TS_SKEW_10）。
- 比较和排名类算子会放大末位舍入差，所以 GPU 只负责搜索：要刷新最优的公式，先由 CPU 上的同一套代码重打一遍分。
- EURUSD 5 分钟 73,740 根：GPU 每步中位 160 毫秒，CPU 2 线程 909 毫秒。

**按价格折算的成本、长历史**：`--price-cost` 让每边成本按根随价格变；`--history long` 只用长历史训练。打分器的成本可以是一个数，也可以是长度为 T 的向量。

**volrisk 打分模式（实验）**：预测未来几小时的波动和单边幅度，用偏相关打分。它的参考实现（`factor_target.py`）和测试样例不在本目录，`tests/check_volrisk.py` 无法单独运行。

## 8. 目录

| 路径 | 内容 |
|---|---|
| `turbo/` | 极速引擎 |
| `run_turbo.py` | 训练入口，参数同我们的 `run_core.py train`（未包含） |
| `tests/` | 属性测试、和参考代码的等价比对、检查点互通、显存、MPS |
| `bench/` | 测速脚本 |
| `tools/` | 精简版生成、死代码查找、行数统计 |
| `assess/` | 打分问题的 A/B 实验 |
| `docs/` | 不变量、打分评估、AlphaMaster 提交号 |

## 9. 结局

用这套引擎，我们在三台机器上跑了大量外汇和美股 ETF 的因子训练。按事先写死的检验门槛（20 年长历史、多重检验校正 DSR/PBO/SPA、真实成本），**没有一个公式能留用**。随机公式挖掘在我们的场景里被评为低可靠，项目已停止。引擎本身的提速方法和找到的打分问题，仍然值得同类项目参考。
