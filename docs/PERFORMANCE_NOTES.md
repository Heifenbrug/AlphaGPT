# 因子训练提速笔记

> **这份笔记是什么。** 2026-12 写给 AlphaMaster（一个在 AlphaGPT 思路上做的因子提炼项目，AGPL-3.0）作者的性能建议，原样收在这里，供用 AlphaGPT 或类似“公式生成 + 回测打分”框架的人参考。全文只描述问题和改法的思路，**不含 AlphaMaster 的代码**。
>
> **和本仓库的关系。** 下面三处慢写法在 AlphaGPT 的 `model_core` 里都不存在（没有逐根循环的 EMA、没有 500 根滚动标准化、没有 `_turnover_quality`），所以本分叉**没有改 `model_core`**。最后一节“在 AlphaGPT 上的观察”是对本仓库代码的阅读笔记，同样没有改代码、没有实测。
>
> *English summary: performance notes first written for AlphaMaster, a factor-mining project built on AlphaGPT's ideas (AGPL-3.0). Ideas only, no AlphaMaster code. Three hot spots (a per-bar Python EMA loop, a 500-bar rolling z-score built with `unfold`, a per-element turnover loop) took about 90% of each training step; rewriting them as a doubling scan, cumulative sums with an exact fallback, and whole-array counting made a step about 13 times faster, with positions unchanged on 27.8 million bars. AlphaGPT's `model_core` has none of these three, so this fork leaves it untouched. The last section lists what we noticed while reading AlphaGPT's own code; nothing there is changed or measured.*

## 结论

在 1 分钟 K 线（约 9.4 万根）上运行 `train_file` 时，有三处实现占了每步约 90% 的时间。按下面的思路改写后，每步从约 50 秒降到约 4 秒，快约 13 倍，结果只有浮点精度级的差异。本文只描述问题和思路，不附代码。

剖析方法：用 cProfile 跑 3 步训练（共 576 个公式），按函数统计耗时。环境为 PyTorch 2.15 CPU 版、8 线程。

| 部分 | 占每步耗时 |
| --- | --- |
| `ops.py` 的 `_ema_simple`（EMA_5、EMA_20 算子） | 46% |
| `vm.py` 的 `_normalize_output`（每个公式最后的 500 根滚动标准化） | 36% |
| `backtest.py` 的 `evaluate_fold`（4 折回测，其中 `_turnover_quality` 是大头） | 10% |
| 特征计算、IC、相关性惩罚、策略网络 | 各不到 5% |

前两处改完后，第三处成为最大的耗时，所以三处都列在下面。

## 热点一：`ops.py` 的 `_ema_simple`

**问题**：EMA 的递推 out[t] = α·x[t] + (1−α)·out[t−1] 用 Python 逐根循环。9.4 万根时每调用一次约 1 秒，公式里只要有一个 EMA_5 或 EMA_20，评估这个公式就慢 1 秒。

**思路**：同一个递推可以写成加权和 out[t] = Σ (1−α)^k · z[t−k]，其中 z = α·x，且 z[0] = x[0]（和原代码的初值一致）。这个和可以用倍增扫描（Hillis–Steele）整列算出：

- 初始 y = z；
- 第 j 轮，对所有 t ≥ s，令 y[t] 加上 (1−α)^s · y[t−s]，其中 s = 2^j；
- s 每轮翻倍，共 log2(T) 轮（9.4 万根约 17 轮）。

每轮都是一次整列运算，没有逐根循环。累加用 float64，最后转回原来的精度。

**效果**：每次 2–5 毫秒，约快 300 倍；和原循环的差异不超过 2×10⁻⁶（单精度舍入的量级）。

另外：`features.py` 里的 `_ema_simple` 默认走的是向量化路径，不受影响。

## 热点二：`vm.py` 的 `_normalize_output`

**问题**：每个公式的结果最后都要做 500 根的滚动 z-score。现在的做法是先 `unfold` 成 [N, T, 500] 的窗口张量，再对每个窗口求均值和标准差，计算量是 500×T。9.4 万根时每个公式约 36 毫秒，每步要算近 200 个公式。

**思路**：窗口和可以由累计和相减得到，计算量降到 T。

- 先把序列转成 float64，并减去全序列均值，缩小累计和的量级；
- 求 x 和 x² 的累计和，相邻 500 根相减得到窗口和 s1、s2；
- 窗口均值 = s1 / 500，无偏方差 = (s2 − s1² / 500) / 499，和 `Tensor.std` 的定义一致；
- 前 499 根照原代码置 0。

**要注意的地方**：累计和相减在两种窗口里不可靠。

- 近乎平坦的窗口：真实方差接近 0，相减留下的舍入误差除以 1e-8 后会被放大到 ±3；
- 前面出现过极大尖峰的序列（例如 POWER 产生的 1e9 级数值）：累计和太大，相减丢失精度。

对这两类窗口（判据：方差相对窗口平方和、或相对全局累计平方和小到一定程度），逐个用原来的方法重算。这类窗口通常很少，结果和原代码一致。

**效果**：公式机整体快约 16 倍。我的第一版没有回退，在平坦段和尖峰处差到满量程 3.0；加了回退之后，300 个随机公式里没有一根仓位方向改变。

## 热点三：`backtest.py` 的 `_turnover_quality`

**问题**：为了数“同方向的连续段”，先把仓位 `tolist()` 成 Python 列表，再逐个元素判断。每个公式、每一折都要跑一遍，1 分钟数据一折就有几万根。

**思路**：这个函数最后只用到两个数，段数和平均持有长度，都可以整列算出。

- 令 d = trunc(position)，和原代码里的 int(p) 一样向零取整；
- 段起点 = d 不为 0，且和前一根不同（第一根的“前一根”按 0 算）；
- 段数 = 起点的个数；
- 平均持有长度 = d 不为 0 的根数 ÷ 段数。

全是整数运算，结果和原代码完全相同。原代码遇到 NaN、无穷大时 int() 会报错，改写时保留同样的报错。

**效果**：前两处改完后，这里是剩下的最大耗时；改写后整体每步再快约 25%。

## 怎样确认结果不变

改写前后各算一遍，逐项比较，标准是“只差浮点精度，仓位方向一根都不变”。

| 核对 | 做法 | 结果 |
| --- | --- | --- |
| 公式输出、仓位、训练分 | 300 个随机生成的合法公式，在真实 1 分钟数据上用新旧两版各算一遍 | 295/296 个公式差异小于 1e-3；2,780 万根 K 线里仓位方向没有一根改变；训练分最多差 0.0066 |
| 唯一差到 0.05 的公式 | 再用 float64 版的原算法当参考 | 新旧两版相对参考都差 0.12：输入数值大、波动小，原算法本身就受单精度限制 |
| `_turnover_quality` | 600 种仓位：各种随机仓位加 200 个真实公式的仓位，长度 1 到 6 万根 | 返回值全部相同 |
| 整体速度 | 1 分钟数据，8 线程，连续跑几步 | 每步约 50 秒降到约 4 秒 |

建议合入前也按这个办法核对：同一批公式，新旧两版的输出和训练分逐个比较。

## 另外一点观察：SCALE 算子依赖数据起点

SCALE 的分母是从序列第一根开始的 |x| 累计和，所以同一个公式在同一时刻的值，会随数据从哪天开始而变。训练时的“前后数据一致”检查只比较末尾一段，发现不了这一点。

实际例子：一个含 SCALE、后面又接 POWER 的公式，放到 20 年的 H1 数据上一次算完，从第 8 年左右起仓位全部变成 0；把数据切成和训练文件一样长的几段、每段重新开始算，仓位就正常。长期实盘运行时，这类公式的信号会随时间慢慢变弱，可能需要留意，或者改用滚动窗口的分母。

## 在 AlphaGPT 上的观察（只读代码，没有改，没有实测）

1. **每步在 Python 里逐个算 8192 个公式。** `model_core/engine.py` 每一步对 `BATCH_SIZE = 8192` 个公式逐个调用 `StackVM.execute` 和 `MemeBacktest.evaluate`。训练后期策略收敛时，同一步里抽到的公式会大量重复。按 token 序列去重、每个不同的公式只算一次，再把分数发回各个样本，结果完全不变。改之前建议按上面“怎样确认结果不变”的办法核对。
2. **特征标准化用到了未来数据。** `model_core/factors.py` 的 `robust_norm` 用整段数据（`dim=1` 是时间）的中位数和 MAD 做标准化；`model_core/ops.py` 的 `JUMP` 也用整段数据的均值和标准差。所以某一根 K 线上的特征值和信号，取决于它之后的行情，回测分数会偏乐观，换一段数据重算时同一时刻的值也会变。这和上一节 SCALE 依赖数据起点是同一类问题，可以改用只看过去的滚动窗口。
3. **第一根的收益率取到了最后一根。** `ret = log(c / roll(c, 1))` 里 `torch.roll` 是循环移位，第一根 K 线的“前一根”是序列的最后一根。影响只有一根，但会进入上面的整段中位数。
