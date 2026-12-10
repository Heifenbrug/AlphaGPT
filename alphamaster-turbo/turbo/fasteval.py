"""Batched, cached formula evaluation: the reference StackVM + _eval_formula_task, many at once.

Three ideas, none of which changes what a formula scores:

1. Formulas become trees of shared sub-expressions. The value of a sub-expression depends only
   on the sub-expression, so it is computed once per training run (kept in a byte-limited LRU
   cache across steps). ADD, MUL, TS_CORR_10 and COVARIANCE_10 are written in canonical order
   (IEEE + and * are commutative, so ADD(a,b) and ADD(b,a) are bit-for-bit the same series).
2. All sub-expressions of the same height and operator are computed in one call on a [k, T]
   tensor (rows are formulas). Every operator works row by row (time runs along dim 1), so a
   row of the batch equals the reference [1, T] call; the cross-sectional ones (CS_*) take the
   reference's N = 1 branch, which is what a single-symbol run always does.
3. The walk-forward scoring (positions, PnL, the "ftmo" multi-objective on 4 folds x
   train/val, IC gates, OOS gate) is done for all formulas and folds at once, and the
   position/PnL series is computed once instead of once per fold.

Scores depend only on the output series, so they are cached by root sub-expression too; the
per-step parts (repetition penalty from the tokens, correlation penalty against the factor
pool as it stands at the start of the step) are applied afterwards.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict

import torch

from . import REF_SRC  # noqa: F401  (puts ref/src on sys.path)
from model_core.ops import OPS_CONFIG
from model_core.vocab import FORMULA_VOCAB

COMMUTATIVE = {"ADD", "MUL", "TS_CORR_10", "COVARIANCE_10"}
QUANTILE_LIMIT = 16_000_000  # torch.quantile refuses inputs above 2**24 elements


# ── operators on [k, T] ────────────────────────────────────────────────────────

def _cs_identity_half(x):
    return torch.nan_to_num(x, nan=0.5, posinf=0.5, neginf=0.5)


def _cs_identity_zero(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _chunk_rows(fn, window: int):
    """Call fn on row blocks small enough for torch.quantile (WINSORIZE)."""
    def call(*args):
        k, T = args[0].shape
        rows = max(1, QUANTILE_LIMIT // max(1, T * window))
        if k <= rows:
            return fn(*args)
        return torch.cat([fn(*(a[i:i + rows] for a in args)) for i in range(0, k, rows)], dim=0)
    return call


# Operators that run on the CPU when the formulas are on an Apple GPU (MPS). Measured 12-06 on the
# Mac mini (tests/check_mps.py): these come out differently on the GPU, by far more than rounding,
# because the reference divides one rounding residue by another (a constant window's z-score with
# eps 1e-9, the skew's s**3 with s ~ 1e-6) or runs a float32 cumulative sum over the whole series
# (JUMP), so the answer depends on the order of the additions. On the CPU they are the reference's
# numbers. Operators that need float64 (the EMA scan) join the set the first time they fail.
MPS_ON_CPU: set[str] = {"JUMP", "TS_ZSCORE_10", "TS_ZSCORE_20", "TS_SKEW_10"}


def _mps_safe(name: str, fn):
    """Apple GPUs (MPS) have no float64; some live operators compute in float64 (12-05: the EMA
    scan). On an MPS tensor such an operator runs on the CPU, on copies, and the result goes back:
    the same numbers as the CPU reference. Learned once per operator (MPS_ON_CPU). Any other error
    is raised again on the CPU too, so a formula fails exactly where the reference's fails."""
    def call(*args):
        if args[0].device.type != "mps":
            return fn(*args)
        if name not in MPS_ON_CPU:
            try:
                return fn(*args)
            except (TypeError, RuntimeError, NotImplementedError) as e:
                if "float64" not in str(e) and "MPS" not in str(e):
                    raise
                MPS_ON_CPU.add(name)
        return fn(*(a.cpu() for a in args)).to(args[0].device)
    return call


# Apple GPU: each live operator is compiled (torch.compile, mps_compiled) the first time it runs on
# MPS. 12-06 on the Mac mini, 40 rows of 73,740 bars: COVARIANCE_10 59 -> 2.4 ms, TS_CORR_10 81 -> 2.1,
# TS_STD_20 44 -> 1.8, PRODUCT_5 24 -> 1.1, TS_RANK_20 19 -> 1.7 (strided window reductions are slow
# in eager MPS); results within 7e-6 of eager, compile 0.1-1.4 s an operator (cached on disk).
# Replacements, used only on MPS tensors:
_MPS_FAST: dict = {}


def _ema_scan_f32(x: torch.Tensor, span: int) -> torch.Tensor:
    """ops._ema_simple's doubling scan (12-05), in float32 for Apple GPUs (the live one is float64,
    which MPS lacks, so it would run on the CPU: 30 ms a step on 12-06). Same recursion; float32
    rounding over log2(T) steps. audit_mps compares it with the live operator before each run."""
    alpha = 2.0 / (span + 1.0)
    T = x.shape[1]
    if T == 0 or alpha >= 1.0:
        return x.clone()
    z = x * alpha
    z[:, 0] = x[:, 0]
    out, coef, shift = z, 1.0 - alpha, 1
    while shift < T:
        nxt = out.clone()
        nxt[:, shift:] += coef * out[:, :-shift]
        out, coef, shift = nxt, coef * coef, shift * 2
    return out


_MPS_FAST.update({f"EMA_{s}": (lambda x, s=s: _ema_scan_f32(x, s)) for s in (5, 20)})


def audit_mps(table: dict, feat: torch.Tensor, rows: int = 24, tol: float = 2e-5) -> dict:
    """Before an Apple-GPU run: every operator on real input rows, GPU vs the live operator on the
    CPU. One whose largest difference (relative to the row's scale) exceeds tol runs on the CPU
    for this run (MPS_ON_CPU), so a GPU replacement that no longer matches the live code, or a new
    operator the GPU computes differently, cannot drift the search. 12-06: the operators left on
    the GPU differ by <= 3e-6; TS_SKEW_10 differed by 1.3e-4, TS_ZSCORE_* and JUMP by 0.2-1.9."""
    cpu = feat[0].cpu().float()
    dev = feat.device
    F = cpu.shape[0]
    g = torch.Generator().manual_seed(20261206)
    moved, worst = [], {}
    for tok, (name, fn, arity) in sorted(table.items()):
        idx = [torch.randint(0, F, (rows,), generator=g) for _ in range(arity)]
        if name in MPS_ON_CPU:
            continue
        args = [cpu[i] for i in idx]
        try:
            with torch.no_grad():
                c = torch.nan_to_num(fn(*args), nan=0.0, posinf=1.0, neginf=-1.0)
        except Exception:  # noqa: BLE001  (fails on the CPU too: the formula is None either way)
            continue
        try:
            with torch.no_grad():
                m = torch.nan_to_num(fn(*(a.to(dev) for a in args)), nan=0.0, posinf=1.0, neginf=-1.0).cpu()
            scale = c.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            d = float(((m.double() - c.double()).abs() / scale).max())
        except Exception:  # noqa: BLE001
            d = float("inf")
        worst[name] = d
        if not d <= tol:
            MPS_ON_CPU.add(name)
            moved.append(name)
    return {"on_cpu": sorted(MPS_ON_CPU), "moved_by_audit": moved,
            "largest_gpu_difference": max((v for k, v in worst.items() if k not in MPS_ON_CPU), default=0.0)}


def _on_mps(name: str, fn):
    """fn on CPU/CUDA tensors; on MPS the replacement (if any), compiled."""
    gpu = mps_compiled(_MPS_FAST.get(name, fn), name)

    def call(*args):
        return gpu(*args) if args[0].device.type == "mps" else fn(*args)
    return call


def batched_op_table() -> dict[int, tuple[str, callable, int]]:
    """token id -> (name, function on [k, T] rows, arity)."""
    off = FORMULA_VOCAB.operator_offset
    table = {}
    for i, (name, fn, arity) in enumerate(OPS_CONFIG):
        if name in ("CS_RANK", "CS_SCALE"):
            fn = _cs_identity_half          # reference N = 1 branch
        elif name == "CS_NEUTRALIZE":
            fn = _cs_identity_zero
        elif name == "WINSORIZE":
            fn = _chunk_rows(fn, 20)
        table[off + i] = (name, _mps_safe(name, _on_mps(name, fn)), arity)
    return table


def mps_compiled(fn, label: str):
    """torch.compile for Apple GPUs (TURBO_MPS_COMPILE=0 turns it off). Fuses the many elementwise
    passes of the scorer or the normalisation into a few Metal kernels: 12-06 on the Mac mini the
    scorer went from 86 to 13 ms for 150 rows, its scores within 1e-6 of eager. dynamic=True: one
    compile serves every batch size. If compiling fails, the eager function is used."""
    if os.environ.get("TURBO_MPS_COMPILE", "1") == "0":
        return fn
    import logging
    logging.getLogger("torch._inductor.codegen.mps").setLevel(logging.ERROR)   # float64-cast notes
    state = {"fn": None}

    def call(*args):
        if state["fn"] is None:
            try:
                f = torch.compile(fn, dynamic=True)
                out = f(*args)
                state["fn"] = f
                return out
            except Exception as e:  # noqa: BLE001
                print(f"[turbo] torch.compile of {label} failed on MPS ({type(e).__name__}); eager", flush=True)
                state["fn"] = fn
        return state["fn"](*args)
    return call


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def work_rows(T: int, bytes_per_cell: int) -> int | None:
    """Rows per block under TURBO_WORK_GB (GPU working memory of one operator or normalisation
    call; 12-05 for a 10 GB card). None (the default) = no blocks. Rows are independent, so
    working in blocks changes no value."""
    gb = os.environ.get("TURBO_WORK_GB")
    if not gb:
        return None
    return max(1, int(float(gb) * 2**30) // max(1, T * bytes_per_cell))


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    """StackVM._normalize_output for each row as its own [1, T] series (N = 1 branch)."""
    if x.device.type == "mps" and os.environ.get("TURBO_MPS_NORM") == "cpu":   # float64 on the CPU
        return normalize_rows(x.cpu()).to(x.device)
    rows = work_rows(x.shape[1], 96)      # ~12 float64 temporaries a cell
    if rows is not None and x.shape[0] > rows:
        return torch.cat([normalize_rows(x[i:i + rows]) for i in range(0, x.shape[0], rows)], dim=0)
    const = x.std(dim=1) < 1e-6           # reference returns such a series unchanged
    if bool(const.any()):
        out = x.clone()
        live = (~const).nonzero(as_tuple=True)[0]
        if live.numel():
            out[live] = _normalize_live(x[live])
        return out
    return _normalize_live(x)


_NORM_STATS = {"cells": 0, "gpu": 0, "cpu": 0, "const": 0}   # Apple GPU path: windows computed directly, where


def _normalize_live_blocked(x: torch.Tensor, W: int = 500) -> torch.Tensor:
    """The rolling z-score of _normalize_live in float32, for Apple GPUs (no float64), T >= W.

    A float32 cumulative sum over the whole series loses the window variance (error grows with
    T). Here the series is cut into blocks of W bars; sums run only inside a block, around the
    block's own mean, and a window (the tail of block b-1 plus the head of block b) moves the
    tail's sums to block b's centre exactly (S + n*delta, S2 + 2*delta*S + n*delta**2). Every sum
    has at most W terms of local size. Windows where the variance is a small part of the
    centred sum of squares (cancellation), or zero, are recomputed directly from their 500 bars,
    as the reference does; tests/check_mps.py measures the result against the CPU float64 path."""
    B, T = x.shape
    z, tiny, cancel = _blocked_core(x, W)
    return _direct_windows(x, W, z, tiny, cancel)


def _blocked_core_eager(x: torch.Tensor, W: int):
    B, T = x.shape
    nb = -(-T // W)
    xp = torch.nn.functional.pad(x, (0, nb * W - T))
    xb = xp.view(B, nb, W)
    c = xb.median(-1, keepdim=True).values      # block centres [B, nb, 1]; the median, not the mean:
    #                                             a spike would pull a mean centre off (12-06: 14 of 504 rows off)
    d = xb - c
    d2 = d * d
    P1, P2 = d.cumsum(-1), d2.cumsum(-1)                           # head sums: bars 0..j of a block
    # tail sums: bars j+1..W-1 of the previous block, summed from the block's end so they hold only
    # the window's bars (a total minus a prefix would carry a spike outside the window)
    Q1, Q2 = d.flip(-1).cumsum(-1).flip(-1), d2.flip(-1).cumsum(-1).flip(-1)
    zq = torch.zeros_like(Q1[..., :1])
    Q1, Q2 = torch.cat([Q1[..., 1:], zq], -1), torch.cat([Q2[..., 1:], zq], -1)
    zc = torch.zeros_like(c[:, :1])                                # a zero block before the first
    zp = torch.zeros_like(Q1[:, :1])
    cp, S1t_, S2t_ = torch.cat([zc, c[:, :-1]], 1), torch.cat([zp, Q1[:, :-1]], 1), torch.cat([zp, Q2[:, :-1]], 1)
    n_t = (W - 1 - torch.arange(W, device=x.device, dtype=x.dtype)).view(1, 1, W)
    delta = cp - c
    s1 = P1 + S1t_ + n_t * delta                                   # sum of (x - c_b) over the window
    s2 = P2 + S2t_ + 2.0 * delta * S1t_ + n_t * delta * delta
    ss = s2 - s1 * s1 / W
    z = (d - s1 / W) / (ss.clamp(min=0.0) / (W - 1)).sqrt().clamp(min=1e-8)
    m = c + s1 / W                                                 # window means
    zero = (s2 == 0) & (c == 0)                                    # all-zero window: z = 0, as the reference
    tiny = ((ss <= 1e-4 * W * m * m) | (ss <= 0)) & ~zero          # spread <= 1% of the level: the
    #   reference's own float32 rounding of the mean is then visible in z (eps * |m| / std > 6e-6)
    cancel = (ss <= 1e-2 * s2) & ~tiny & ~zero                     # variance cancelled out of the sums
    z = torch.where(zero, torch.zeros_like(z), z)
    return tuple(v.reshape(B, nb * W)[:, :T].contiguous() for v in (z, tiny, cancel))


_blocked_core = mps_compiled(_blocked_core_eager, "the normalisation")


def _rolling_equal(x: torch.Tensor, W: int) -> torch.Tensor:
    """[B, T] bool: the zero-padded window of W bars ending at t holds one value only (max == min),
    from log2(W) whole-array max/min steps (exact)."""
    xp = torch.nn.functional.pad(x, (W - 1, 0))
    T = x.shape[1]
    hi, lo, k = xp, xp, 1
    while 2 * k <= W:
        hi = torch.maximum(hi[:, :-k], hi[:, k:])
        lo = torch.minimum(lo[:, :-k], lo[:, k:])
        k *= 2
    hi = torch.maximum(hi[:, :T], hi[:, W - k:W - k + T])
    lo = torch.minimum(lo[:, :T], lo[:, W - k:W - k + T])
    return hi == lo


def _direct_windows(x, W, z, tiny, cancel):
    B, T = x.shape
    ts_z = z.clone()
    tiny[:, :W - 1] = False
    cancel[:, :W - 1] = False
    # Exactly constant windows (late in a run most outputs are step functions: 12-06, 600 ms a step
    # went here). The reference's z there is (v - mean) / std of 500 copies of v, a pure function of
    # v (its rounding), so the CPU computes it once per distinct value. Such a window can land in
    # any group (around a far-off block centre the sums are rounding noise): every window is tested.
    const = _rolling_equal(x, W)
    const[:, :W - 1] = False
    if bool(const.any()):
        n_idx, t_idx = const.nonzero(as_tuple=True)
        uniq, inv = torch.unique(x[n_idx, t_idx], return_inverse=True)
        u = uniq.cpu()
        win = u.view(-1, 1).expand(-1, W).contiguous()
        zc = ((u - win.mean(dim=1)) / win.std(dim=1).clamp(min=1e-8)).to(x.device)
        ts_z[n_idx, t_idx] = zc[inv]
        tiny, cancel = tiny & ~const, cancel & ~const
        _NORM_STATS["const"] += n_idx.numel()
    padded = torch.nn.functional.pad(x, (W - 1, 0), value=0.0)
    windows = padded.unfold(1, W, 1)
    # cancelled windows: their own 500 bars, on the GPU (well-conditioned: the spread is not tiny)
    # (near-)constant windows: the reference divides one rounding residue by another there, so
    # only the CPU's own float32 reductions give its numbers
    for mask, on_cpu in ((cancel, False), (tiny, True)):
        if not bool(mask.any()):
            continue
        n_all, t_all = mask.nonzero(as_tuple=True)
        for i in range(0, n_all.numel(), 50_000):
            n_idx, t_idx = n_all[i:i + 50_000], t_all[i:i + 50_000]
            win, cur = windows[n_idx, t_idx], x[n_idx, t_idx]
            if on_cpu:
                win, cur = win.cpu(), cur.cpu()
            ts_z[n_idx, t_idx] = ((cur - win.mean(dim=1)) / win.std(dim=1).clamp(min=1e-8)).to(x.device)
        _NORM_STATS["cpu" if on_cpu else "gpu"] += n_all.numel()
    _NORM_STATS["cells"] += B * T
    ts_z[:, :W - 1] = 0.0
    return torch.clamp(ts_z, -3.0, 3.0)


def _normalize_live(x: torch.Tensor) -> torch.Tensor:
    B, T = x.shape
    W = 500
    if x.device.type == "mps" and T >= W:
        return _normalize_live_blocked(x, W)
    if T < W:
        cnt = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T)
        ts_mean = x.cumsum(dim=1) / cnt
        ts_var = ((x * x).cumsum(dim=1) / cnt) - ts_mean * ts_mean
        ts_z = (x - ts_mean) / ts_var.clamp(min=1e-8).sqrt()
        out = torch.clamp(ts_z, -3.0, 3.0)
    else:
        xd = x.double()
        xd = xd - xd.mean(dim=1, keepdim=True)
        zero = torch.zeros(B, 1, dtype=xd.dtype, device=xd.device)
        c1 = torch.cat([zero, xd.cumsum(dim=1)], dim=1)
        c2 = torch.cat([zero, (xd * xd).cumsum(dim=1)], dim=1)
        s1 = c1[:, W:] - c1[:, :T - W + 1]
        s2 = c2[:, W:] - c2[:, :T - W + 1]
        ss = s2 - s1 * s1 / W
        unsure = (ss <= 1e-6 * s2) | (ss <= 1e-9 * c2[:, W:])
        tail = (xd[:, W - 1:] - s1 / W) / (ss.clamp(min=0.0) / (W - 1)).sqrt().clamp(min=1e-8)
        ts_z = torch.zeros_like(x)
        ts_z[:, W - 1:] = tail.to(x.dtype)
        if bool(unsure.any()):
            n_all, j_all = unsure.nonzero(as_tuple=True)
            padded = torch.nn.functional.pad(x, (W - 1, 0), value=0.0)
            windows = padded.unfold(1, W, 1)
            CH = 200_000 if work_rows(T, 96) is None else 50_000   # windows per block (bounded memory)
            for c in range(0, n_all.numel(), CH):
                n_idx, t_idx = n_all[c:c + CH], j_all[c:c + CH] + (W - 1)
                win = windows[n_idx, t_idx]
                exact = (x[n_idx, t_idx] - win.mean(dim=1)) / win.std(dim=1).clamp(min=1e-8)
                ts_z[n_idx, t_idx] = exact
        ts_z[:, :W - 1] = 0.0
        out = torch.clamp(ts_z, -3.0, 3.0)
    return out


# ── formulas as shared sub-expression trees ───────────────────────────────────

class ExprCache:
    """Interns sub-expressions and keeps their values (LRU, byte budget) on one device."""

    def __init__(self, feat: torch.Tensor, budget_bytes: int = 2 << 30):
        # feat: [1, F, T] as the reference engine has it (single symbol)
        if feat.shape[0] != 1:
            raise ValueError("turbo handles single-symbol runs (N = 1), like every run_core training")
        self.feat = feat
        self.device = feat.device
        self.T = feat.shape[2]
        self.n_feat = feat.shape[1]
        self.ops = batched_op_table()
        self.off = FORMULA_VOCAB.operator_offset
        self.nodes: list[tuple] = []          # id -> (op token or -1, children ids, feature)
        self.height: list[int] = []
        self.intern: dict[tuple, int] = {}
        self.values: OrderedDict[int, torch.Tensor | None] = OrderedDict()   # None = failed
        self.row_bytes = self.T * feat.element_size()
        self.budget_rows = max(256, budget_bytes // self.row_bytes)
        self.compiled: dict[tuple, int | None] = {}
        self.stats = {"op_calls": 0, "rows_computed": 0, "fallback_rows": 0}
        self.profile = False                  # TURBO_PROFILE: seconds and rows by operator
        self.op_time: dict[str, list] = {}

    # parsing ---------------------------------------------------------------
    def _node(self, key: tuple, height: int) -> int:
        nid = self.intern.get(key)
        if nid is None:
            nid = len(self.nodes)
            self.intern[key] = nid
            self.nodes.append(key)
            self.height.append(height)
        return nid

    def compile(self, tokens) -> int | None:
        """Root node id, or None where StackVM.execute returns None."""
        key = tuple(int(t) for t in tokens)
        if key in self.compiled:
            return self.compiled[key]
        stack: list[int] = []
        root = None
        ok = True
        for t in key:
            if t < self.off:
                if t >= self.n_feat or t < -self.n_feat:
                    ok = False
                    break
                f = t % self.n_feat
                stack.append(self._node((-1, (), f), 0))
            elif t in self.ops:
                name, _, arity = self.ops[t]
                if len(stack) < arity:
                    ok = False
                    break
                args = stack[-arity:]
                del stack[-arity:]
                if name in COMMUTATIVE:
                    args = sorted(args)
                h = 1 + max(self.height[a] for a in args)
                stack.append(self._node((t, tuple(args), -1), h))
            else:
                ok = False
                break
        if ok and len(stack) == 1:
            root = stack[0]
        self.compiled[key] = root
        return root

    # values ----------------------------------------------------------------
    def value(self, nid: int) -> torch.Tensor | None:
        op, _, f = self.nodes[nid]
        if op == -1:
            return self.feat[0, f]
        v = self.values.get(nid, "missing")
        if isinstance(v, str):
            raise KeyError(nid)
        self.values.move_to_end(nid)
        return v

    def _have(self, nid: int) -> bool:
        return self.nodes[nid][0] == -1 or nid in self.values

    def ensure(self, roots: list[int]) -> None:
        """Compute every sub-expression the roots need that is not cached."""
        need: dict[int, None] = {}
        stack = [r for r in roots if r is not None]
        while stack:
            n = stack.pop()
            if n in need or self._have(n):
                continue
            need[n] = None
            stack.extend(c for c in self.nodes[n][1] if not self._have(c) and c not in need)
        if not need:
            for r in roots:
                if r is not None and self.nodes[r][0] != -1:
                    self.values.move_to_end(r)
            return
        by_level: dict[int, dict[int, list[int]]] = {}
        for n in need:
            by_level.setdefault(self.height[n], {}).setdefault(self.nodes[n][0], []).append(n)
        for h in sorted(by_level):
            for op, group in by_level[h].items():
                self._compute_group(op, group)
        self._evict(protect=set(roots) | set(need))

    def _row(self, nid: int):
        node = self.nodes[nid]
        return self.feat[0, node[2]] if node[0] == -1 else self.values[nid]

    def _arg(self, ids: list[int]) -> torch.Tensor:
        """[k, T] rows for these nodes."""
        return torch.stack([self._row(c) for c in ids])   # no host->device copy: keeps the GPU queue full

    def _compute_group(self, op: int, group: list[int]) -> None:
        name, fn, arity = self.ops[op]
        children = [self.nodes[n][1] for n in group]
        failed = [any(self._row(c) is None for c in ch) for ch in children]
        live = [i for i, bad in enumerate(failed) if not bad]
        for i, bad in enumerate(failed):
            if bad:
                self.values[group[i]] = None
        if not live:
            return
        args = [self._arg([children[i][j] for i in live]) for j in range(arity)]
        self.stats["op_calls"] += 1
        if self.profile:
            import time as _t
            _sync(self.device)
            t0 = _t.perf_counter()
        rows = work_rows(self.T, 256)   # rolling windows can materialise [rows, T, ~60] float32
        try:
            with torch.no_grad():
                if rows is not None and len(live) > rows:
                    out = torch.cat([fn(*(a[i:i + rows] for a in args)) for i in range(0, len(live), rows)], dim=0)
                else:
                    out = fn(*args)
            out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
            for row, i in enumerate(live):
                self.values[group[i]] = out[row]
            self.stats["rows_computed"] += len(live)
            if self.profile:
                _sync(self.device)
                rec = self.op_time.setdefault(name, [0.0, 0])
                rec[0] += _t.perf_counter() - t0
                rec[1] += len(live)
        except Exception:  # what one bad row does in the reference: that formula is None
            for row, i in enumerate(live):
                try:
                    with torch.no_grad():
                        o = fn(*(a[row:row + 1] for a in args))
                    self.values[group[i]] = torch.nan_to_num(o, nan=0.0, posinf=1.0, neginf=-1.0)[0]
                except Exception:
                    self.values[group[i]] = None
                self.stats["fallback_rows"] += 1

    def _evict(self, protect: set) -> None:
        excess = len(self.values) - self.budget_rows
        if excess <= 0:
            return
        for nid in list(self.values.keys()):
            if excess <= 0:
                break
            if nid in protect:
                continue
            del self.values[nid]
            excess -= 1


# ── scoring: MT5Backtest.evaluate_fold + AlphaEngine._eval_formula_task, batched ─

class BatchScorer:
    """Walk-forward "ftmo" (or "standard") score of many N = 1 factor series at once."""

    def __init__(self, target_ret: torch.Tensor, folds: list[dict], cost: float, ppy: int,
                 reward_mode: str, min_abs: float = 0.05, ic_thresh: float = 0.01,
                 ic_mult: float = 1.15, ic_neg_mult: float = 0.75, reward_alpha: float = 1.0,
                 sign_aware: bool = False, turnover: tuple | None = None, targets: dict | None = None):
        if reward_mode not in ("ftmo", "standard", "volrisk"):
            raise NotImplementedError(f"turbo scorer: reward mode {reward_mode}")
        self.ret = target_ret[0]
        # float64 for the per-row statistics, as the reference's Python floats; Apple GPUs (MPS)
        # have no float64, so float32 there (selfcheck still compares against the CPU reference)
        self.wide = torch.float32 if self.ret.device.type == "mps" else torch.float64
        self.folds = folds
        # cost a side: a number, or (12-06, plan 5.0 item 2, SPY/QQQ on 2004-2020 prices) one per bar, [T] or
        # [1, T], as the live MT5Backtest.cost_rate then is; pnl broadcasts it per bar either way
        if torch.is_tensor(cost):
            self.cost = cost.detach().reshape(-1).to(self.ret.device, torch.float32)
            if self.cost.numel() != self.ret.numel():
                raise ValueError(f"cost per bar: {self.cost.numel()} values for {self.ret.numel()} bars")
        else:
            self.cost = float(cost)
        self.ppy = ppy
        self.mode = reward_mode
        if reward_mode == "volrisk":
            self._init_volrisk(targets)
        self.min_abs = min_abs
        self.ic_t, self.ic_m, self.ic_n = ic_thresh, ic_mult, ic_neg_mult
        self.alpha = reward_alpha
        # sign_aware (experiment, not the reference): the IC and OOS multipliers act on |score|,
        # s + (m - 1)|s|, so a "reward" raises a negative score too (INVARIANTS.md I6, I7)
        self.sign_aware = sign_aware
        # turnover (experiment, not the reference): (start, slope, on_val). The reference penalises
        # the training score by clamp((mean turnover - 0.2) * 3, 0, 3); here start and slope are
        # chosen, and with on_val the validation score (which picks the best and elite formulas)
        # carries the same penalty. None = the reference.
        self.to_start, self.to_slope, self.to_val = turnover if turnover else (0.2, 3.0, False)
        lens = {f["train_end"] - f["train_start"] for f in folds} | {f["val_end"] - f["val_start"] for f in folds}
        self.same_len = len(lens) == 1
        # Adjacent equal blocks: fold k trains on block k-1 and validates on block k. With 5 folds
        # _build_walk_forward_folds always ends up with gap 0 (see INVARIANTS.md), so this is the
        # normal case: the multi-objective of a block is the same whether it is a fold's
        # validation slice or the next fold's training slice, and is computed once, on views.
        f0 = folds[0]["train_end"] - folds[0]["train_start"]
        self.blocks = self.same_len and all(
            fd["train_start"] == k * f0 and fd["train_end"] == (k + 1) * f0 and
            fd["val_start"] == (k + 1) * f0 and fd["val_end"] == (k + 2) * f0 for k, fd in enumerate(folds))
        self.f0 = f0
        self.graphs: dict[int, tuple] = {}   # rows -> (CUDA graph, input, outputs)
        # GPU memory (12-05, a 10 GB RTX 3080 slowed ~10x on 3-minute data): every bucket's graph
        # used to get its own memory pool, so four working sets stayed reserved at once. Now the
        # graphs share one pool and one input buffer (they are replayed one at a time and their
        # outputs are read at once), and TURBO_SCORE_ROWS caps the rows per graph; more rows are
        # scored in chunks. Rows are independent, so the scores do not change.
        top = int(os.environ.get("TURBO_SCORE_ROWS", "192"))
        self.buckets = tuple(b for b in (48, 96, 144, 192) if b <= top) or (max(1, top),)
        self.use_graph = True
        self._mps_score = mps_compiled(self._score, "the scorer") if self.ret.device.type == "mps" else None
        self._pool = None
        self._g_in = None

    # helpers on [..., L] (last dim = time) -----------------------------------
    def _sortino(self, pnl):
        mean = pnl.mean(-1)
        neg = pnl < 0
        cnt = neg.sum(-1)
        cntf = cnt.clamp(min=1).to(pnl.dtype)
        dmean = torch.where(neg, pnl, torch.zeros_like(pnl)).sum(-1) / cntf
        dev = torch.where(neg, pnl - dmean.unsqueeze(-1), torch.zeros_like(pnl))
        raw = ((dev * dev).sum(-1) / cntf).sqrt()
        raw = torch.where(cnt > 0, raw, torch.zeros_like(raw))
        full = pnl.std(-1, unbiased=False).clamp(min=1e-8)
        floor = torch.clamp(full * 0.2, min=1e-8)
        down = torch.maximum(raw, floor)
        s = mean / down * math.sqrt(self.ppy)
        return torch.clamp(s, -20.0, 20.0)

    def _calmar(self, pnl):
        ann = pnl.mean(-1) * self.ppy
        cum = torch.cumsum(pnl, dim=-1)
        peak = torch.cummax(cum, dim=-1).values
        dd = (peak - cum).max(dim=-1).values.clamp(min=1e-8)
        return torch.clamp(ann / dd, -10.0, 10.0)

    @staticmethod
    def _ic(f, r):
        """factor[t] vs ret[t+1] correlation per row; 0 where a side is flat (as _compute_ic)."""
        if f.shape[-1] < 2:
            return torch.zeros(f.shape[:-1], device=f.device, dtype=f.dtype)
        x, y = f[..., :-1], r[..., 1:]
        xm = x - x.mean(-1, keepdim=True)
        ym = y - y.mean(-1, keepdim=True)
        sx = (xm * xm).mean(-1).sqrt()
        sy = (ym * ym).mean(-1).sqrt()
        ic = (xm * ym).mean(-1) / (sx * sy + 1e-8)
        ok = (sx >= 1e-6) & (sy >= 1e-6)
        return torch.where(ok, ic, torch.zeros_like(ic))

    def _turnover_quality(self, pos):
        d = torch.trunc(pos).to(torch.int64)
        prev = torch.cat([torch.zeros_like(d[..., :1]), d[..., :-1]], dim=-1)
        trades = ((d != 0) & (d != prev)).sum(-1).to(self.wide)
        held = (d != 0).sum(-1).to(self.wide)
        L = pos.shape[-1]
        ratio = trades / max(L / 12.0, 1.0)
        lr = torch.log(ratio.clamp(min=1e-300 if self.wide == torch.float64 else 1e-30)) / math.log(2.0)
        freq = torch.full_like(ratio, -2.0)
        freq = torch.where((ratio > 0) & (ratio < 0.05), -2.0 + ratio / 0.05, freq)
        freq = torch.where((ratio >= 0.05) & (ratio < 0.5), -1.0 + (ratio - 0.05) / 0.45, freq)
        freq = torch.where((ratio >= 0.5) & (ratio <= 2.0), torch.exp(-0.5 * lr * lr), freq)
        freq = torch.where((ratio > 2.0) & (ratio <= 8.0), 0.5 - (ratio - 2.0) / 6.0 * 1.5, freq)
        avg = held / trades.clamp(min=1)
        bonus = torch.clamp(torch.log(avg.clamp(min=1.0)) / math.log(30.0) * 0.3, max=0.3)
        bonus = torch.where(trades > 0, bonus, torch.zeros_like(bonus))
        return freq + bonus

    def _multi_objective(self, f, r, pnl, pos):
        """MT5Backtest._multi_objective for N = 1, last dim = time. Returns float32 [...]."""
        L = pnl.shape[-1]
        ann = pnl.mean(-1) * self.ppy
        sor = self._sortino(pnl)
        cal = self._calmar(pnl)
        if L < 10:
            ts_ic = torch.zeros_like(ann, dtype=self.wide)
        else:
            ic = self._ic(f, r).to(self.wide)
            ts_ic = torch.clamp(ic / 1e-6, -3.0, 3.0)
        tq = self._turnover_quality(pos)
        exposure = pos.abs().mean(-1).to(self.wide)
        exp_pen = torch.where(exposure < 0.10, (exposure / 0.10 - 1.0) * 2.0, torch.zeros_like(exposure))
        lr_ = (pos > 0.05).float().mean(-1).to(self.wide)
        sr_ = (pos < -0.05).float().mean(-1).to(self.wide)
        mx = torch.maximum(lr_, sr_)
        beta = torch.where(mx > 0.85, -2.0 * (mx - 0.85) / 0.15,
                           torch.where(mx > 0.70, -0.5 * (mx - 0.70) / 0.15, torch.zeros_like(mx)))
        if L < 20:
            consist = torch.zeros_like(mx)
        else:
            h = L // 2
            s1 = self._sortino(pnl[..., :h]).to(self.wide)
            s2 = self._sortino(pnl[..., h:]).to(self.wide)
            consist = torch.where((s1 > 0) & (s2 > 0), torch.full_like(s1, 0.5),
                                  torch.where(s1 * s2 < 0, torch.full_like(s1, -1.0), torch.zeros_like(s1)))
        if self.mode == "ftmo":
            w = (0.80, 0.05, 0.10, 0.03, 0.02)
        else:
            w = (0.60, 0.15, 0.10, 0.10, 0.05)
        out = w[0] * ann + w[1] * sor
        out = out + w[2] * cal
        out = out + (w[3] * ts_ic).float()
        out = out + (w[4] * tq).float()
        out = out + exp_pen.float()
        out = out + beta.float()
        out = out + consist.float()
        return out, sor

    def _to_pen(self, to):
        """MT5Backtest._turnover_penalty (start 0.2, slope 3, at most 3) or the experiment's."""
        return -torch.clamp((to - self.to_start) * self.to_slope, min=0.0, max=3.0)

    def _scale(self, x, m):
        return x + (m - 1.0) * x.abs() if self.sign_aware else x * m

    def _gate(self, x, ic):
        return torch.where(ic > self.ic_t, self._scale(x, self.ic_m),
                           torch.where(ic < -self.ic_t, self._scale(x, self.ic_n), x))

    def score(self, res: torch.Tensor) -> dict:
        """res: [U, T] normalised outputs (non-constant). Per-row tensors (float32 / float64)."""
        U = res.shape[0]
        if self._mps_score is not None:
            return self._mps_score(res)
        if not (res.is_cuda and self.same_len and self.use_graph):
            return self._score(res)
        top = self.buckets[-1]
        if U > top:      # in chunks; each chunk's outputs copied before the graph runs again
            parts = []
            for i in range(0, U, top):
                parts.append({k: v.clone() for k, v in self.score(res[i:i + top]).items()})
            return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        rows = next(b for b in self.buckets if b >= U)
        if rows not in self.graphs:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
                self._g_in = torch.zeros((top, res.shape[1]), dtype=res.dtype, device=res.device)
            g_in = self._g_in[:rows]
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    self._score(g_in)
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                g_out = self._score(g_in)
            self.graphs[rows] = (g, g_in, g_out)
        g, g_in, g_out = self.graphs[rows]
        g_in[:U].copy_(res)
        if U < rows:
            g_in[U:].zero_()
        g.replay()
        return {k: v[:U] for k, v in g_out.items()}

    # ── "volrisk" (12-06, research plan 5.0 item 4): forecast the next hours' volatility / one-way move ──
    # The reference is research/volforecast/factor_target.py (score_one). targets: {"targets", "mask",
    # "baseline"} [K, T] (float32, bool, float32; rows the mask leaves out hold 0), from its build() and
    # engine_arrays(). Per target k and per fold, separately on the train and the val rows: the Pearson
    # correlation of the formula's normalised output and the residual target - baseline over the rows the
    # mask keeps (NaN = left out when fewer than VR_MIN_ROWS; 0 when a side is flat); then over the folds
    # (mean - VR_K_STD x population std) x VR_SCALE; train and val = the mean over the K targets. With
    # targets["known"] [k, T] (12-06) the correlation is partial: the output's part that an intercept and the
    # known features explain (least squares, per range) is taken out first. No
    # position rule, no cost, no IC or OOS gate, no turnover penalty (a forecast does not trade).
    # The output at bar t is matched with the target of bar t (it uses bars t+1 .. t+H only): no shift.
    VR_MIN_ROWS, VR_K_STD, VR_SCALE = 200, 0.5, 100.0

    def _init_volrisk(self, targets: dict | None) -> None:
        if not targets:
            raise ValueError('reward mode "volrisk" needs targets (factor_target.engine_arrays)')
        dev = self.ret.device
        y = torch.as_tensor(targets["targets"]).double()
        f = torch.as_tensor(targets["baseline"]).double()
        m = torch.as_tensor(targets["mask"]).bool()
        if y.dim() == 1:
            y, f = y.unsqueeze(0), f.unsqueeze(0)
        m = torch.broadcast_to(m if m.dim() == 2 else m.unsqueeze(0), y.shape)
        if y.shape[1] != self.ret.numel():
            raise ValueError(f"volrisk targets: {y.shape[1]} bars, the data has {self.ret.numel()}")
        # the residual as the reference forms it (float64 from the float32 inputs), then rounded once
        e = torch.where(m, y - f, torch.zeros_like(y))
        known = targets.get("known")
        known = None if known is None else torch.as_tensor(known).double()          # [k, T] or None
        # per target and per range (each fold's train and val part): the scored rows, and with `known` an
        # orthonormal basis of [1, known] over them (factor_target 12-06: partial correlation). The basis is
        # computed once, on the CPU in float64, from the SVD with numpy lstsq's rank cut (rcond = eps x
        # max(L, k+1)), so collinear known columns in a range project exactly what lstsq would.
        self.vr_parts = []
        for k in range(e.shape[0]):
            per = []
            for a, b, c, d in [(fd["train_start"], fd["train_end"], fd["val_start"], fd["val_end"]) for fd in self.folds]:
                for lo, hi in ((a, b), (c, d)):
                    idx = lo + torch.nonzero(m[k, lo:hi]).flatten()
                    q = None
                    if known is not None and len(idx) >= self.VR_MIN_ROWS:
                        A = torch.cat([torch.ones(len(idx), 1, dtype=torch.float64), known[:, idx].T], 1)
                        U, sv, _ = torch.linalg.svd(A, full_matrices=False)
                        keep = sv > sv.max() * torch.finfo(torch.float64).eps * max(A.shape)
                        q = U[:, keep].to(dev, self.wide).contiguous()
                    per.append((idx.to(dev), e[k, idx].to(dev, self.wide), q, len(idx) >= self.VR_MIN_ROWS))
            self.vr_parts.append(per)      # [train_0, val_0, train_1, val_1, ...]

    VR_PARTIAL_MIN = 1e-3   # factor_target.PARTIAL_MIN: less than this share of the spread left = nothing left

    def _vr_corr(self, x, part):
        """Correlation per row of x [U, T] with the residual over one range's scored rows; with the known
        basis, of what is left of x after [1, known] (least squares) -- factor_target._masked_corr.
        NaN below VR_MIN_ROWS; 0 for a flat side or nothing left."""
        idx, e, q, enough = part
        if not enough:
            return torch.full((x.shape[0],), float("nan"), dtype=x.dtype, device=x.device)
        xs = x.index_select(1, idx)
        xc = xs - xs.mean(-1, keepdim=True)
        sx0 = (xc * xc).mean(-1).sqrt()
        if q is not None:
            xc = xs - (xs @ q) @ q.T
            xc = xc - xc.mean(-1, keepdim=True)
        ec = e - e.mean()
        sx = (xc * xc).mean(-1).sqrt()
        sy = (ec * ec).mean().sqrt()
        ic = (xc * ec).mean(-1) / (sx * sy).clamp(min=1e-300 if x.dtype == torch.float64 else 1e-30)
        flat = (sx0 < 1e-6) | (sx < self.VR_PARTIAL_MIN * sx0) | (sy < 1e-12)
        return torch.where(flat, torch.zeros_like(ic), ic)

    def _vr_combine(self, ics):
        """ics [S, U] (NaN = left out) -> (mean - K_STD x population std) x SCALE per row; 0 with none."""
        ok = torch.isfinite(ics)
        cnt = ok.sum(0)
        v = torch.where(ok, ics, torch.zeros_like(ics))
        c = cnt.clamp(min=1).to(ics.dtype)
        mean = v.sum(0) / c
        var = (torch.where(ok, ics - mean, torch.zeros_like(ics)) ** 2).sum(0) / c
        out = (mean - self.VR_K_STD * var.clamp(min=0).sqrt()) * self.VR_SCALE
        return torch.where(cnt > 0, out, torch.zeros_like(out))

    def _score_volrisk(self, res: torch.Tensor) -> dict:
        x = res.to(self.wide)
        tr, vl = [], []
        for per in self.vr_parts:
            ic_t = torch.stack([self._vr_corr(x, p) for p in per[0::2]])
            ic_v = torch.stack([self._vr_corr(x, p) for p in per[1::2]])
            tr.append(self._vr_combine(ic_t))
            vl.append(self._vr_combine(ic_v))
        train = torch.stack(tr).mean(0).float()
        val = torch.stack(vl).mean(0).float()
        zero = torch.zeros_like(train)
        # exposure 1: the engine's "too sparse to be the best" check is about positions, which volrisk has none of
        return {"train": train, "val": val, "ic_i": zero.to(self.wide), "ic_full": zero, "exposure": torch.ones_like(train)}

    def _score(self, res: torch.Tensor) -> dict:
        if self.mode == "volrisk":
            return self._score_volrisk(res)
        ret = self.ret
        pos = torch.tanh(res)
        pos = torch.where(pos.abs() >= self.min_abs, pos, torch.zeros_like(pos))
        prev = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, :-1]], dim=1)
        turnover = (pos - prev).abs()
        pnl = pos * ret - turnover * self.cost

        tr_list, vl_list, ic_list = [], [], []
        if self.blocks:
            U, nb, f = res.shape[0], len(self.folds) + 1, self.f0

            def blk(x):
                return x[:, :nb * f].reshape(x.shape[0], nb, f).transpose(0, 1)     # [nb, U, f] view
            Rb = ret[:nb * f].reshape(nb, 1, f)
            Fb = blk(res)
            mo, sor = self._multi_objective(Fb, Rb, blk(pnl), blk(pos))
            to = blk(turnover).mean(-1)
            ic = self._ic(Fb, Rb)
            tr = mo[:-1] + self._to_pen(to[:-1])
            oos = sor[1:].to(self.wide)
            mult = torch.where(oos <= 0, torch.clamp(0.5 + oos * 0.4, min=0.1), torch.clamp(1.0 + oos * 0.1, max=1.2))
            vl = self._scale(mo[1:], mult.float())
            if self.to_val:
                vl = vl + self._to_pen(to[1:])
            train = (self.alpha * self._gate(tr, ic[:-1])).mean(0)
            val = self._gate(vl, ic[1:]).mean(0)
            ic_i = ic[:-1].to(self.wide).mean(0)
        elif self.same_len:
            def stack(x, which):
                a, b = ("train_start", "train_end") if which == "t" else ("val_start", "val_end")
                return torch.stack([x[..., f[a]:f[b]] for f in self.folds])     # [S, U, L]
            F_t, F_v = stack(res, "t"), stack(res, "v")
            P_t, P_v = stack(pos, "t"), stack(pos, "v")
            N_t, N_v = stack(pnl, "t"), stack(pnl, "v")
            R_t = stack(ret.unsqueeze(0), "t")
            R_v = stack(ret.unsqueeze(0), "v")
            mo_t, _ = self._multi_objective(F_t, R_t, N_t, P_t)
            to_t = stack(turnover, "t").mean(-1)
            tr = mo_t + self._to_pen(to_t)
            mo_v, oos = self._multi_objective(F_v, R_v, N_v, P_v)
            oos = oos.to(self.wide)
            mult = torch.where(oos <= 0, torch.clamp(0.5 + oos * 0.4, min=0.1), torch.clamp(1.0 + oos * 0.1, max=1.2))
            vl = self._scale(mo_v, mult.float())
            if self.to_val:
                vl = vl + self._to_pen(stack(turnover, "v").mean(-1))
            ic_t = self._ic(F_t, R_t)
            ic_v = self._ic(F_v, R_v)
            fold_tr = self.alpha * self._gate(tr, ic_t)
            fold_vl = self._gate(vl, ic_v)
            train = fold_tr.mean(0)
            val = fold_vl.mean(0)
            ic_i = ic_t.to(self.wide).mean(0)
        else:
            for f in self.folds:
                s, e, vs, ve = f["train_start"], f["train_end"], f["val_start"], f["val_end"]
                mo_t, _ = self._multi_objective(res[:, s:e], ret[s:e], pnl[:, s:e], pos[:, s:e])
                to_t = turnover[:, s:e].mean(-1)
                tr = mo_t + self._to_pen(to_t)
                mo_v, oos = self._multi_objective(res[:, vs:ve], ret[vs:ve], pnl[:, vs:ve], pos[:, vs:ve])
                oos = oos.to(self.wide)
                mult = torch.where(oos <= 0, torch.clamp(0.5 + oos * 0.4, min=0.1), torch.clamp(1.0 + oos * 0.1, max=1.2))
                vl = self._scale(mo_v, mult.float())
                if self.to_val:
                    vl = vl + self._to_pen(turnover[:, vs:ve].mean(-1))
                ic_t = self._ic(res[:, s:e], ret[s:e])
                ic_v = self._ic(res[:, vs:ve], ret[vs:ve])
                tr_list.append(self.alpha * self._gate(tr, ic_t))
                vl_list.append(self._gate(vl, ic_v))
                ic_list.append(ic_t.to(self.wide))
            train = torch.stack(tr_list).mean(0)
            val = torch.stack(vl_list).mean(0)
            ic_i = torch.stack(ic_list).mean(0)
        ic_full = self._ic(res, ret.unsqueeze(0).expand_as(res))
        exposure = pos.abs().mean(-1)
        return {"train": train, "val": val, "ic_i": ic_i, "ic_full": ic_full, "exposure": exposure}


def repetition_penalty(formula) -> float:
    """engine._repetition_penalty."""
    penalty, count = 0.0, 1
    for i in range(1, len(formula)):
        if formula[i] == formula[i - 1]:
            count += 1
            if count >= 2:
                penalty += 0.3
        else:
            count = 1
    return penalty
