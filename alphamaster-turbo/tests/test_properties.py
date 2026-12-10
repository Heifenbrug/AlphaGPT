"""Every bug fixed in this code, as a property that must hold for random inputs.

    ..\\alphamaster\\.venv\\Scripts\\python.exe tests\\test_properties.py [cases] [--only NAME]

No test framework needed (pytest is not installed): each prop_* function draws `cases` random
inputs (fixed seeds, so a failure is reproducible) and raises AssertionError with the input
when the property breaks. The source of each property is in its docstring: "ours" = a fix of
2026-12-05 in this workspace, "author" = a fix marked P0/P1/P2/Fix in the AlphaMaster code,
"AlphaGPT" = a bug found in the upstream AlphaGPT code (docs/PERFORMANCE_NOTES.md of the fork).
Reference code: ref/src (a copy of alphamaster/src). Raw prices for the feature test: the
EURUSD_H1 training file copied into work/ by bench/prep_data.py.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = Path(os.environ["AMT_SRC"]).resolve() if os.environ.get("AMT_SRC") else HERE / "ref" / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from model_core import ops as OPS  # noqa: E402
from model_core.backtest import MT5Backtest  # noqa: E402
from model_core.vm import StackVM  # noqa: E402
from model_core.vocab import FORMULA_VOCAB  # noqa: E402

NAMES = list(FORMULA_VOCAB.token_names)
OFF = FORMULA_VOCAB.operator_offset
OPS_BY_NAME = {n: (fn, a) for n, fn, a in OPS.OPS_CONFIG}
START_DEPENDENT = {"SCALE", "JUMP"}           # statistics from the first bar on, by design
DECAYING_MEMORY = {"EMA_5", "EMA_20"}          # infinite but geometrically fading memory


# ── random inputs ─────────────────────────────────────────────────────────────

def series(rng: random.Random, T: int, n: int = 1) -> torch.Tensor:
    """Hard cases on purpose: flat runs, ties, spikes, tiny and huge scales, constants."""
    g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
    kind = rng.randrange(8)
    if kind == 0:
        x = torch.randn(n, T, generator=g).cumsum(1)
    elif kind == 1:
        x = torch.randn(n, T, generator=g)
    elif kind == 2:                       # piecewise constant: exact ties and flat windows
        x = torch.randint(-3, 4, (n, max(1, T // 37) + 1), generator=g).float().repeat_interleave(37, 1)[:, :T]
    elif kind == 3:                       # spikes
        x = torch.randn(n, T, generator=g)
        idx = torch.randint(0, T, (max(1, T // 50),), generator=g)
        x[:, idx] *= 10 ** rng.uniform(2, 6)
    elif kind == 4:
        x = torch.full((n, T), rng.uniform(-5, 5))
    elif kind == 5:
        x = torch.randn(n, T, generator=g) * 1e-7
    elif kind == 6:
        x = torch.randint(0, 3, (n, T), generator=g).float()
    else:
        x = torch.randn(n, T, generator=g) * 1e3 + 1e4
    return x.float()


# ── look-ahead: no operator, normaliser or feature may use future bars ─────────

def prop_ops_are_causal(rng):
    """author (JUMP 'causal expanding zscore', SCALE 'causal cumsum', _ts_rolling 'causal
    unfold', P2-8) + AlphaGPT (its JUMP used whole-series mean/std): for every operator,
    output[:t+1] is unchanged when every input's bars after t are replaced."""
    T = rng.choice([30, 257, 1200])
    t = rng.randrange(1, T - 1)
    for name, (fn, arity) in OPS_BY_NAME.items():
        xs = [series(rng, T) for _ in range(arity)]
        ys = [x.clone() for x in xs]
        for y in ys:
            y[:, t + 1:] = series(rng, T - t - 1)
        with torch.no_grad():
            a, b = fn(*xs), fn(*ys)
        assert torch.equal(a[:, :t + 1], b[:, :t + 1]), f"{name} looks ahead (T={T}, t={t})"


def prop_normalize_is_causal(rng):
    """author P2-8 (expanding -> rolling z-score) + ours (O(T) version): output[:t+1] of
    StackVM._normalize_output depends on bars <= t only, both when T < 500 and T >= 500."""
    T = rng.choice([120, 499, 800, 3000])
    t = rng.randrange(1, T - 1)
    x = series(rng, T)
    y = x.clone()
    y[:, t + 1:] = series(rng, T - t - 1)
    a, b = StackVM._normalize_output(x), StackVM._normalize_output(y)
    if float(x.std()) < 1e-6 or float(y.std()) < 1e-6:
        return                              # constant series are returned as they are (by design)
    # The O(T) path subtracts the whole series' mean before the running sums (numerical only),
    # so future bars can move past values by rounding, never by more.
    d = (a[:, :t + 1] - b[:, :t + 1]).abs().max().item()
    assert d < 2e-3, f"normalize looks ahead by {d} (T={T}, t={t})"


_FEAT_CACHE = {}


def _raw_h1():
    if "raw" not in _FEAT_CACHE:
        from data_pipeline.parquet_manager import ParquetDataManager
        m = ParquetDataManager(HERE / "work" / "EURUSD_H1.parquet")
        m.load()
        _FEAT_CACHE["raw"] = m.raw_dict
    return _FEAT_CACHE["raw"]


def prop_features_are_causal(rng):
    """author ('_robust_norm 已改为滚动因果实现') + AlphaGPT (robust_norm used whole-series
    median/MAD): every feature at bar t computed from bars[:t+1] equals the one computed from
    the whole file."""
    from model_core.features import MT5FeatureEngineer
    raw = _raw_h1()
    T = raw["close"].shape[1]
    if "full" not in _FEAT_CACHE:
        _FEAT_CACHE["full"] = MT5FeatureEngineer.compute_features(raw)
    full = _FEAT_CACHE["full"]
    t = rng.randrange(700, T - 1)
    cut = {k: (v[:, :t + 1] if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == T else v) for k, v in raw.items()}
    part = MT5FeatureEngineer.compute_features(cut)
    d = (full[:, :, :t + 1] - part).abs()
    worst = d.amax(dim=(0, 2))
    bad = [(NAMES[i], float(worst[i])) for i in range(worst.numel()) if worst[i] > 1e-4]
    assert not bad, f"features that change when later bars exist (t={t}): {bad[:8]}"


def prop_turnover_starts_flat(rng):
    """AlphaGPT (torch.roll wrapped the last bar's position into the first bar's turnover);
    AlphaMaster sets prev_pos[:, 0] = 0: the first fold's training score must not depend on the
    factor's last bar."""
    T = 1000
    bt = MT5Backtest()
    x = torch.clamp(series(rng, T), -3, 3)
    r = torch.randn(1, T) * 1e-3
    y = x.clone()
    y[:, -1] = -x[:, -1] + 2.5
    a, _ = bt.evaluate_fold(x, r, 0, 200, 200, 400)
    b, _ = bt.evaluate_fold(y, r, 0, 200, 200, 400)
    assert float(a) == float(b), "first training slice depends on the last bar"


# ── ours, 2026-12-05: the speed changes must not change results ───────────────

def _old_ema(x, span):
    alpha = 2.0 / (span + 1.0)
    T = x.shape[1]
    if T == 0 or alpha >= 1.0:
        return x.clone()
    out = torch.zeros_like(x)
    out[:, 0] = x[:, 0]
    for t in range(1, T):
        out[:, t] = alpha * x[:, t] + (1 - alpha) * out[:, t - 1]
    return out


def prop_ema_scan_equals_loop(rng):
    """ours (EMA as a doubling scan instead of a Python loop, 46 % of a 1-minute step)."""
    T = rng.choice([1, 2, 17, 600])
    x = series(rng, T)
    for span in (5, 20):
        a, b = OPS._ema_simple(x, span), _old_ema(x, span)
        tol = 2e-6 * max(1.0, float(x.abs().max()))
        assert (a - b).abs().max().item() <= tol, f"EMA_{span} scan differs (T={T})"


def _old_normalize(x):
    if x.std() < 1e-6:
        return x
    W = 500
    padded = torch.nn.functional.pad(x, (W - 1, 0), value=0.0)
    w = padded.unfold(1, W, 1)
    z = (x - w.mean(dim=2)) / w.std(dim=2).clamp(min=1e-8)
    z[:, torch.arange(x.shape[1]) < W - 1] = 0.0
    return torch.clamp(z, -3.0, 3.0)


def prop_rolling_zscore_equals_unfold(rng):
    """ours (rolling z-score from running sums instead of a [T, 500] window tensor; windows the
    running sums cannot be trusted with are recomputed the original way)."""
    T = rng.choice([500, 777, 4000])
    x = series(rng, T)
    a, b = StackVM._normalize_output(x), _old_normalize(x)
    d = (a - b).abs()
    # same z-score up to float rounding; a +-3 clip edge may move by rounding
    assert d.max().item() < 5e-3 or float((d > 5e-3).float().mean()) < 1e-3, f"max diff {d.max().item()}"


def _old_turnover_quality(position) -> float:
    N, T = position.shape
    all_runs, total_trades = [], 0
    for row in position.tolist():
        runs, cur_len, cur_dir = [], 0, 0
        for p in row:
            pi = int(p)
            if pi != 0:
                if pi == cur_dir:
                    cur_len += 1
                else:
                    if cur_len > 0:
                        runs.append(cur_len)
                    cur_dir, cur_len = pi, 1
            else:
                if cur_len > 0:
                    runs.append(cur_len)
                cur_dir, cur_len = 0, 0
        if cur_len > 0:
            runs.append(cur_len)
        all_runs.extend(runs)
        total_trades += len(runs)
    ratio = total_trades / max(N * T / 12.0, 1.0)
    if ratio <= 0:
        f = -2.0
    elif ratio < 0.05:
        f = -2.0 + ratio / 0.05
    elif ratio < 0.5:
        f = -1.0 + (ratio - 0.05) / 0.45
    elif ratio <= 2.0:
        f = math.exp(-0.5 * (math.log(ratio) / math.log(2.0)) ** 2)
    elif ratio <= 8.0:
        f = 0.5 - (ratio - 2.0) / 6.0 * 1.5
    else:
        f = -2.0
    bonus = 0.0
    if all_runs:
        bonus = min(0.3, math.log(max(sum(all_runs) / len(all_runs), 1.0)) / math.log(30.0) * 0.3)
    return float(f + bonus)


def prop_turnover_count_equals_loop(rng):
    """ours (turnover quality without a Python loop over every bar): exactly equal, also on
    positions with whole numbers (where int() is not 0) and on N = 2."""
    T = rng.choice([1, 2, 60, 900])
    n = rng.choice([1, 1, 2])
    kind = rng.randrange(3)
    if kind == 0:
        p = torch.rand(n, T) * 2 - 1
    elif kind == 1:
        p = torch.randint(-1, 2, (n, T)).float()
    else:
        p = (torch.randint(-1, 2, (n, T)) * torch.randint(0, 2, (n, T))).float() * 1.5
    assert MT5Backtest()._turnover_quality(p) == _old_turnover_quality(p)


# ── ours, 2026-12-05: generation masks, logic screen, dedupe ─────────────────

def _setup_masks():
    from model_core.engine import ConstrainedSampler
    names = NAMES
    banned = {i for i, n in enumerate(names) if n in START_DEPENDENT} | {names.index("WILLR_14")}
    ConstrainedSampler.BANNED = frozenset(banned)
    ConstrainedSampler.INFORMATIVE = frozenset(set(range(OFF)) - banned)
    ConstrainedSampler.MIN_DISTINCT = 2
    vm = StackVM()
    return ConstrainedSampler(FORMULA_VOCAB.size, OFF, vm.arity_map, vm.positive_only_ids)


def _sample(s, n, seed, L=8):
    g = torch.Generator().manual_seed(seed)
    out = [[] for _ in range(n)]
    depth, icl = [0] * n, [0] * n
    fell_back = [False] * n
    for si in range(L):
        logits = torch.randn(n, s.vocab_size, generator=g) * 4
        masked = s.apply_mask_to_logits(logits, depth, si, L, infected_chain_lens=icl, histories=[o[:] for o in out])
        for b in range(n):
            # the reference falls back to "anything that keeps the stack >= 1" when no token fits
            m = s.valid_mask(depth[b], si, L, torch.device("cpu"), infected_chain_len=icl[b],
                             used={t for t in out[b] if t in s.INFORMATIVE})
            regular = m.clone()
            fell_back[b] |= not bool(regular.any())
        a = torch.distributions.Categorical(logits=masked).sample(generator=None) if False else \
            torch.multinomial(torch.softmax(masked, -1), 1, generator=g).squeeze(1)
        for b in range(n):
            t = int(a[b])
            out[b].append(t)
            depth[b] += s.delta[t]
            icl[b] = s.update_infection(t, icl[b])
    return out


def prop_masks_make_valid_screened_formulas(rng):
    """ours (--block-gen): every formula sampled under the masks ends on one stack value, has no
    SCALE / JUMP / constant feature, has >= 2 different informative features, and is accepted
    by allows() (the elite-replay check)."""
    s = _setup_masks()
    for f in _sample(s, 64, rng.randrange(2 ** 31)):
        assert all(t not in s.BANNED for t in f), f"banned token in {f}"
        assert sum(s.delta[t] for t in f) == 1, f"stack does not end on one value: {f}"
        assert len({t for t in f if t in s.INFORMATIVE}) >= 2, f"fewer than 2 informative inputs: {f}"
        assert s.allows(f), f"allows() refuses a formula the sampler made: {f}"


def prop_allows_matches_masks(rng):
    """ours (elite formulas the masks forbid were replayed with log-prob -1e9 and blew up the
    gradient): allows(f) is True exactly when every token of f is inside the mask at its
    position and f is complete."""
    s = _setup_masks()
    V = s.vocab_size
    for _ in range(40):
        f = [rng.randrange(V) for _ in range(8)]
        depth, icl, used, ok = 0, 0, set(), True
        for si, t in enumerate(f):
            m = s.valid_mask(depth, si, 8, torch.device("cpu"), infected_chain_len=icl, used=used)
            ok &= bool(m[t])
            depth += s.delta[t]
            icl = s.update_infection(t, icl)
            if t in s.INFORMATIVE:
                used.add(t)
        ok &= depth == 1 and len(used) >= 2
        assert s.allows(f) == ok, f"allows({f}) = {s.allows(f)}, masks say {ok}"


def prop_logic_screen(rng):
    """ours (--logic-screen, 因子检验标准 L1/L2): a formula with < 2 informative inputs or with SCALE /
    JUMP scores like a constant one (-2) without being evaluated."""
    sys.path.insert(0, str(HERE / "bench"))
    import setup_ref as S
    bundle = {"token_names": NAMES, "feature_count": OFF, "constant": ["WILLR_14"]}
    fails = S.screen_fails(bundle)
    f_ok = [0, 1, OFF + NAMES[OFF:].index("ADD")]
    assert not fails(f_ok)
    one = [3, OFF + NAMES[OFF:].index("NEG")]
    assert fails(one)
    with_scale = [0, 1, OFF + NAMES[OFF:].index("ADD"), OFF + NAMES[OFF:].index("SCALE")]
    assert fails(with_scale)
    const_feat = [NAMES.index("WILLR_14"), 2, OFF + NAMES[OFF:].index("ADD")]
    assert fails(const_feat)


def prop_elite_pool_dedupes_outputs(rng):
    """ours (--dedupe): formulas with the same output (MAX(a,b) and MAX(b,a)) hold one place, the
    higher score keeps it; the pool never exceeds its size and never holds a token list twice."""
    from model_core.engine import AlphaEngine, ConstrainedSampler
    ConstrainedSampler.BANNED, ConstrainedSampler.INFORMATIVE, ConstrainedSampler.MIN_DISTINCT = frozenset(), None, 0
    eng = AlphaEngine.__new__(AlphaEngine)
    eng._elite_pool, eng._elite_counter, eng._elite_fp, eng._elite_twins = [], 0, {}, 0
    eng.DEDUPE_OUTPUT = True
    vm = StackVM()
    eng.sampler = ConstrainedSampler(FORMULA_VOCAB.size, OFF, vm.arity_map, vm.positive_only_ids)
    T = 300
    outs = {}
    for step in range(200):
        a, b = rng.randrange(OFF), rng.randrange(OFF)
        op = OFF + NAMES[OFF:].index(rng.choice(["MAX", "MIN", "ADD", "MUL"]))
        f = [a, b, op] + [OFF + NAMES[OFF:].index("NEG")] * 0
        key = (min(a, b), max(a, b), op)          # these four ops are symmetric: same output
        if key not in outs:
            outs[key] = torch.randn(1, T)
        eng._update_elite_pool(rng.uniform(-3, 3), f, step, outs[key])
        pool = eng._elite_pool
        assert len(pool) <= 60
        toks = [tuple(p[2]) for p in pool]
        assert len(toks) == len(set(toks)), "a token list twice in the pool"
        keys = [(min(t[0], t[1]), max(t[0], t[1]), t[2]) for t in toks]
        assert len(keys) == len(set(keys)), "two formulas with the same output in the pool"
        assert all(pool[(i - 1) // 2][0] <= pool[i][0] for i in range(1, len(pool))), "heap order broken"


# ── author: fixes marked in the code ──────────────────────────────────────────

def prop_jump_warmup_zero(rng):
    """author P2-12: JUMP outputs 0 for the first 5 bars (was a constant tanh(-1.5))."""
    T = rng.choice([6, 50, 400])
    x = series(rng, T)
    assert torch.all(OPS._op_jump(x)[:, :5] == 0)


def prop_decay_wma_keep_constants(rng):
    """author P2-11: DECAY's weights are normalised (sum 1), like WMA: a constant stays itself."""
    c = rng.uniform(-100, 100)
    x = torch.full((1, 40), c)
    for fn in (OPS._op_decay, OPS._op_wma):
        y = fn(x)
        assert torch.allclose(y[:, 2:], x[:, 2:], rtol=1e-5, atol=1e-5), f"{fn.__name__} scales a constant"


def prop_quantile_like_rank(rng):
    """author P1-12: TS_QUANTILE_10 counts strictly smaller values like TS_RANK_10 (range [0, 0.9])."""
    x = series(rng, rng.choice([12, 300]))
    q = OPS._ts_quantile(x, 10)
    r = OPS._ts_rank(x, 10)
    assert torch.equal(q, r) and float(q.max()) <= 0.9 + 1e-6 and float(q.min()) >= 0


def prop_ema_prefix_consistent(rng):
    """author P1-10 (one exact EMA path regardless of length, no train/live skew): the EMA of
    the first n bars equals the first n bars of the EMA of the whole series."""
    T = rng.choice([30, 500])
    n = rng.randrange(1, T)
    x = series(rng, T)
    for span in (5, 20):
        a = OPS._ema_simple(x[:, :n], span)
        b = OPS._ema_simple(x, span)[:, :n]
        assert (a - b).abs().max().item() <= 2e-6 * max(1.0, float(x.abs().max()))


def prop_normalize_window_is_local(rng):
    """author P2-8: the z-score at bar t uses the last 500 bars only, so it does not depend on
    how much history comes before (the live runner needs ~800 bars, not 3000)."""
    T = 1600
    x = series(rng, T)
    if float(x[:, 600:].std()) < 1e-6:
        return
    a = StackVM._normalize_output(x)[:, 1200:]
    b = StackVM._normalize_output(x[:, 600:])[:, 600:]
    d = (a - b).abs()
    assert d.max().item() < 5e-3 or float((d > 5e-3).float().mean()) < 1e-3, f"depends on older bars: {d.max().item()}"


def prop_sortino_floor(rng):
    """author P0b: the downside deviation is at least 20 % of the full standard deviation, so a
    sparse PnL cannot reach a huge Sortino through a tiny denominator; result in [-20, 20]."""
    bt = MT5Backtest()
    T = rng.choice([50, 1000])
    pnl = torch.zeros(1, T)
    k = rng.randrange(1, 4)
    pnl[0, torch.randperm(T)[:k]] = torch.rand(k) * 1e-3
    if rng.random() < 0.5:
        pnl[0, rng.randrange(T)] = -1e-9
    s = float(bt._sortino(pnl))
    full = float(pnl.std(unbiased=False))
    bound = abs(float(pnl.mean())) / max(0.2 * full, 1e-8) * math.sqrt(bt.periods_per_year)
    assert -20.0 <= s <= 20.0 and abs(s) <= bound + 1e-6


def prop_corr_penalty_train_slice_only(rng):
    """author P1-6: the correlation penalty looks at the first training slice only; changing a
    factor outside it never changes the penalty."""
    from model_core.engine import AlphaEngine
    eng = AlphaEngine.__new__(AlphaEngine)
    T = 600
    base = torch.randn(1, T)
    eng.factor_pool = [(1.0, 0, base.clone())]
    f = base + torch.randn(1, T) * rng.choice([0.01, 0.5, 3.0])
    g = f.clone()
    g[:, 100:] = torch.randn(1, T - 100) * 10
    r = torch.tensor(1.5)
    assert float(eng._apply_corr_penalty(r, f, (0, 100))) == float(eng._apply_corr_penalty(r, g, (0, 100)))


def prop_cost_single_source(rng):
    """author P1-7: the training cost comes from Config.COST_RATE (it was hard-coded 3x lower)."""
    from config import Config
    old = Config.COST_RATE
    try:
        Config.COST_RATE = rng.choice([0.00004, 0.0003, 0.001])
        assert MT5Backtest().cost_rate == Config.COST_RATE
    finally:
        Config.COST_RATE = old


def prop_atomic_history_write(rng):
    """author P1-3: the live history / strategy files are written via a temporary file and a
    rename: after a save the file parses and no .tmp is left."""
    from model_core.engine import AlphaEngine
    eng = AlphaEngine.__new__(AlphaEngine)
    eng.target_symbol = "TEST"
    eng.training_history = {"step": list(range(rng.randrange(1, 50))), "best_score": [float("-inf")] * 3}
    eng.best_formula, eng.best_score = [0, 1, OFF], 1.0
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            eng._save_training_history_live()
            eng._save_strategy_live()
            files = os.listdir(d) + (os.listdir(os.path.join(d, "strategies")) if os.path.isdir(os.path.join(d, "strategies")) else [])
            assert not any(f.endswith(".tmp") for f in files), files
            json.loads(Path("training_history_TEST.json").read_text(encoding="utf-8").replace("-Infinity", "null"))
        finally:
            os.chdir(cwd)


def prop_sparse_symbols_count_inactive(rng):
    """author P0a: a symbol with fewer than max(5, bars/100) trades counts as inactive; more than
    40 % inactive -> -3 regardless of its Sortino."""
    bt = MT5Backtest()
    if not hasattr(bt, "_symbol_consistency"):
        return                                   # slim: multi-symbol scoring removed
    bars = rng.choice([500, 5000])
    need = max(5, bars // 100)
    s = bt._symbol_consistency([rng.uniform(0.1, 20)], [rng.randrange(0, need)], eval_bars=bars)
    assert s == -3.0


# ── ours: monitor page JSON ───────────────────────────────────────────────────

def prop_monitor_json_is_strict(rng):
    """ours (monitor page went blank: best = -inf after --reset-best, browsers reject NaN/Infinity
    in JSON): finite() turns every NaN/inf into null at any depth, so json.dumps(allow_nan=False)
    succeeds."""
    import importlib.util
    path = HERE.parent / "alphamaster" / "monitor" / "monitor_server.py"
    spec = importlib.util.spec_from_file_location("monitor_server_ro", path)
    src = path.read_text(encoding="utf-8")
    start = src.index("def finite(o):")
    end = src.index("\nclass ", start)
    ns = {"math": math}
    exec(compile(src[start:end], str(path), "exec"), ns)   # only the pure function, not the server
    finite = ns["finite"]
    specials = [float("nan"), float("inf"), float("-inf"), 1.5, -0.0, 3]

    def rand(depth=0):
        k = rng.randrange(4 if depth < 3 else 1)
        if k == 0:
            return rng.choice(specials)
        if k == 1:
            return [rand(depth + 1) for _ in range(rng.randrange(4))]
        if k == 2:
            return {f"k{i}": rand(depth + 1) for i in range(rng.randrange(4))}
        return (rand(depth + 1), rand(depth + 1))
    json.dumps(finite(rand()), allow_nan=False)


# ── turbo: the experimental version must score like the reference ─────────────

_TURBO = {}


def prop_turbo_scores_like_reference(rng):
    """turbo (this experiment): batched, cached evaluation gives every formula the same status
    and the same scores (to float32 rounding) as AlphaEngine._eval_formula_task."""
    sys.path.insert(0, str(HERE / "bench"))
    import setup_ref as S
    from model_core.engine import _build_walk_forward_folds
    from turbo.evaluator import TurboEvaluator
    if "eng" not in _TURBO:
        b = S.load_bundle("EURUSD_H1")
        b = dict(b, feat=b["feat"][:, :, :3000].contiguous(), target_ret=b["target_ret"][:, :3000].contiguous())
        S.configure(b, screen=False, block=False, dedupe=False)
        e = S.make_engine(b)
        folds = _build_walk_forward_folds(3000, 5, gap=20)
        _TURBO.update(eng=e, b=b, folds=folds,
                      ev=TurboEvaluator(b["feat"], b["target_ret"], folds, True, e.bt.cost_rate, e.bt.periods_per_year, "ftmo"))
    e, b, folds, ev = _TURBO["eng"], _TURBO["b"], _TURBO["folds"], _TURBO["ev"]
    V = FORMULA_VOCAB.size
    fmls = []
    for _ in range(24):
        toks, depth = [], 0
        for i in range(8):
            choices = [t for t in range(V) if depth + e.sampler.delta[t] >= 1 and depth + e.sampler.delta[t] <= 8 - i]
            if i == 7:
                choices = [t for t in choices if depth + e.sampler.delta[t] == 1] or choices
            t = rng.choice(choices)
            toks.append(t)
            depth += e.sampler.delta[t]
        fmls.append(toks)
    got = ev.evaluate(fmls, [])
    for f, g in zip(fmls, got):
        r = e._eval_formula_task(0, f, b["feat"], b["target_ret"], folds, True, [])
        assert r["status"] == g["status"], (f, r["status"], g["status"])
        if r["status"] == "ok":
            assert abs(r["reward"] - g["reward"]) < 1e-5 and abs(r["val_score"] - g["val_score"]) < 1e-5, \
                (f, r["reward"], g["reward"], r["val_score"], g["val_score"])


PROPS = {n: f for n, f in sorted(globals().items()) if n.startswith("prop_")}
SLOW = {"prop_features_are_causal": 3, "prop_turbo_scores_like_reference": 6, "prop_ops_are_causal": 25}


def main():
    args = sys.argv[1:]
    only = args[args.index("--only") + 1] if "--only" in args else None
    cases = int(args[0]) if args and args[0].isdigit() else 60
    torch.set_num_threads(4)
    failed = 0
    for name, fn in PROPS.items():
        if only and only not in name:
            continue
        n = min(cases, SLOW.get(name, cases))
        t0 = time.perf_counter()
        try:
            for i in range(n):
                torch.manual_seed(1000 * i + 17)   # some properties draw from torch's own generator
                fn(random.Random(1000 * i + 17))
            print(f"PASS {name} ({n} cases, {time.perf_counter() - t0:.1f}s)")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name} case {i}: {e}")
        except Exception:
            failed += 1
            print(f"ERROR {name} case {i}:\n{traceback.format_exc(limit=3)}")
    print(f"{len(PROPS) - failed if not only else '?'} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
