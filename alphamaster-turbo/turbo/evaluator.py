"""Evaluate a step's formulas the way AlphaEngine._eval_formula_task does, all at once.

Returns, per formula, the same fields the reference returns (status, reward, val_score,
ic_full, ic_stab, ic_i) plus the exposure the best-formula check needs. Scores are cached by
root sub-expression for the whole run; the repetition and correlation penalties are applied
per step, in float32 like the reference.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from .fasteval import BatchScorer, ExprCache, normalize_rows, repetition_penalty

F32 = np.float32


class TurboEvaluator:
    def __init__(self, feat, target_ret, folds, use_wf, cost, ppy, reward_mode,
                 screen=None, budget_bytes: int = 2 << 30, corr_threshold=0.85, corr_penalty=0.8,
                 sign_aware: bool = False, turnover: tuple | None = None, targets: dict | None = None):
        if not use_wf:
            raise NotImplementedError("turbo needs walk-forward folds (every run_core training has them)")
        self.cache = ExprCache(feat, budget_bytes)
        if self.cache.device.type == "mps":       # Apple GPU: operators that do not match go to the CPU
            from .fasteval import audit_mps
            print(f"[turbo] Apple GPU operator audit: {audit_mps(self.cache.ops, feat)}", flush=True)
        self.scorer = BatchScorer(target_ret, folds, cost, ppy, reward_mode, sign_aware=sign_aware,
                                  turnover=turnover, targets=targets)
        # Scores set by size (12-06 for "volrisk", whose scores are 100 x a correlation):
        # a constant (or screened) formula and one that cannot be computed score CONST/NONE; the reference's
        # -2/-5 for ftmo, -5/-10 for volrisk (below noise, about -1 .. -3, and weak negative correlations,
        # small enough not to squash the spread of the rest). The repetition penalty (0.3 per repeated token
        # pair in ftmo) is x5 in volrisk: on the same 1,500 formulas (EURUSD M15) the spread of volrisk scores
        # was 5.3 (vol) / 2.8 (trend) times ftmo's, so 0.3 there is 1.5 here (a correlation of 0.015).
        if reward_mode == "volrisk":
            self.CONST, self.NONE, self.rep_mult = -5.0, -10.0, 5.0
        else:
            self.CONST, self.NONE, self.rep_mult = -2.0, -5.0, 1.0
        self.sign_aware = sign_aware
        self.folds = folds
        self.screen = screen
        self.scores: dict[int, tuple] = {}            # root -> ("const",) | ("ok", train, val, ic_i, ic_full, exposure)
        self.norm: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.norm_budget = max(64, budget_bytes // 2 // self.cache.row_bytes)
        self.corr_t, self.corr_p = corr_threshold, F32(corr_penalty)
        self.rp_cache: dict[tuple, float] = {}
        self.fp_cache: dict[int, str] = {}
        self.want_fp = False          # set by the engine when the elite pool dedupes by output
        g = torch.Generator().manual_seed(20261205)
        T = self.cache.T
        # the hash runs where float64 and int64 sums are native: the device, or the CPU for MPS
        self._fp_dev = torch.device("cpu") if self.cache.device.type == "mps" else self.cache.device
        self._fp_w = torch.randint(-(2 ** 62), 2 ** 62, (2, T), generator=g, dtype=torch.int64).to(self._fp_dev)
        self._pool_dev: tuple = ((), None, [])    # factor pool on this device, kept while the pool is unchanged
        self.profile = False
        self.t = {"ensure": 0.0, "normalize": 0.0, "score": 0.0, "corr": 0.0, "rest": 0.0}
        self.stats = {"formulas": 0, "screened": 0, "none": 0, "score_hits": 0, "scored": 0}

    # outputs -------------------------------------------------------------------
    def normalized(self, roots: list[int]) -> torch.Tensor:
        """[len(roots), T] normalised outputs (recomputed where the LRU dropped them)."""
        missing = [r for r in roots if r not in self.norm]
        if missing:
            uniq = list(dict.fromkeys(missing))
            self.cache.ensure(uniq)
            raw = torch.stack([self.cache.value(r) for r in uniq])
            out = normalize_rows(raw)
            for i, r in enumerate(uniq):
                self.norm[r] = out[i]
        for r in roots:
            self.norm.move_to_end(r)
        rows = torch.stack([self.norm[r] for r in roots])
        while len(self.norm) > self.norm_budget:
            self.norm.popitem(last=False)
        return rows

    def _fingerprints(self, roots: list[int], res: torch.Tensor) -> None:
        """Output fingerprints for many outputs at once, on the device. The reference hashes the
        output rounded to 1e-5 (blake2b); this hashes the same rounded integers with two random
        64-bit linear hashes: equal outputs always match, different ones collide with
        probability ~2**-64. Only equality between fingerprints is ever used."""
        q = torch.round(res.to(self._fp_dev).double() * 1e5).to(torch.int64)
        h = torch.stack([(q * self._fp_w[0]).sum(1), (q * self._fp_w[1]).sum(1)], 1).cpu().tolist()
        for r, (a, b) in zip(roots, h):
            self.fp_cache[r] = f"{a & 0xFFFFFFFFFFFFFFFF:016x}{b & 0xFFFFFFFFFFFFFFFF:016x}"

    def fingerprint(self, root: int) -> str:
        fp = self.fp_cache.get(root)
        if fp is None:
            self._fingerprints([root], self.normalized([root]))
            fp = self.fp_cache[root]
        return fp

    def output(self, root: int) -> torch.Tensor:
        """[1, T], as StackVM.execute returns it."""
        return self.normalized([root])[0].unsqueeze(0)

    # scoring -------------------------------------------------------------------
    def _tick(self, key, t0):
        if self.profile:
            if self.cache.device.type == "cuda":
                torch.cuda.synchronize()
            elif self.cache.device.type == "mps":
                torch.mps.synchronize()
            import time as _t
            now = _t.perf_counter()
            self.t[key] += now - t0
            return now
        return t0

    def _score_new(self, roots: list[int]) -> None:
        if not roots:
            return
        import time as _t
        t0 = _t.perf_counter() if self.profile else 0.0
        self.cache.ensure(roots)
        t0 = self._tick("ensure", t0)
        failed = [r for r in roots if self.cache.value(r) is None]
        for r in failed:
            self.scores[r] = ("none",)
        live = [r for r in roots if r not in self.scores]
        if not live:
            return
        res = self.normalized(live)
        t0 = self._tick("normalize", t0)
        std = res.std(dim=1)
        const = (std < 1e-4).tolist()
        ok_idx = [i for i, c in enumerate(const) if not c]
        for i, c in enumerate(const):
            if c:
                self.scores[live[i]] = ("const",)
        if not ok_idx:
            return
        sel = res[ok_idx] if len(ok_idx) < len(live) else res
        if self.want_fp:
            self._fingerprints([live[i] for i in ok_idx], sel)
        s = self.scorer.score(sel)
        cols = [s["train"].float(), s["val"].float(), s["ic_i"], s["ic_full"].float(), s["exposure"].float()]
        vals = torch.stack([c.to(self.scorer.wide) for c in cols], dim=1).cpu().tolist()
        for j, i in enumerate(ok_idx):
            tr, vl, ic_i, ic_full, expo = vals[j]
            self.scores[live[i]] = ("ok", F32(tr), F32(vl), ic_i, F32(ic_full), expo)
        self.stats["scored"] += len(ok_idx)
        self._tick("score", t0)

    def _rp(self, key: tuple) -> float:
        v = self.rp_cache.get(key)
        if v is None:
            v = self.rp_cache[key] = repetition_penalty(list(key))
        return v

    def evaluate(self, formulas: list[list[int]], factor_pool: list) -> list[dict]:
        n = len(formulas)
        self.stats["formulas"] += n
        out: list[dict | None] = [None] * n
        roots: list[int | None] = [None] * n
        for i, f in enumerate(formulas):
            if self.screen is not None and self.screen(f):
                out[i] = {"idx": i, "status": "const", "reward": self.CONST, "val_score": self.CONST, "fml": f}
                self.stats["screened"] += 1
                continue
            r = self.cache.compile(f)
            if r is None:
                out[i] = {"idx": i, "status": "none", "reward": self.NONE, "val_score": self.NONE, "fml": f}
                self.stats["none"] += 1
                continue
            roots[i] = r
        todo = list(dict.fromkeys(r for r in roots if r is not None and r not in self.scores))
        self.stats["score_hits"] += sum(1 for r in roots if r is not None) - len(todo)
        self._score_new(todo)

        ok = []
        for i, r in enumerate(roots):
            if r is None:
                continue
            s = self.scores[r]
            if s[0] == "none":
                out[i] = {"idx": i, "status": "none", "reward": self.NONE, "val_score": self.NONE, "fml": formulas[i]}
            elif s[0] == "const":
                out[i] = {"idx": i, "status": "const", "reward": self.CONST, "val_score": self.CONST, "fml": formulas[i]}
            else:
                ok.append(i)

        import time as _t
        t0 = _t.perf_counter() if self.profile else 0.0
        penal = self._corr_flags([roots[i] for i in ok], factor_pool) if (ok and factor_pool) else [False] * len(ok)
        self._tick("corr", t0)
        for j, i in enumerate(ok):
            _, tr, vl, ic_i, ic_full, expo = self.scores[roots[i]]
            reward, val = tr, vl
            rp = self._rp(tuple(int(t) for t in formulas[i])) * self.rep_mult
            if rp > 0:
                reward = F32(reward - F32(rp))
                val = F32(val - F32(rp))
            if penal[j]:
                if self.sign_aware:      # experiment: the penalty lowers negative scores too (I8)
                    reward = F32(reward - (1 - self.corr_p) * abs(reward))
                    val = F32(val - (1 - self.corr_p) * abs(val))
                else:
                    reward = F32(reward * self.corr_p)
                    val = F32(val * self.corr_p)
            out[i] = {"idx": i, "status": "ok", "reward": float(reward), "val_score": float(val),
                      "ic_full": float(ic_full), "ic_stab": 0.0, "ic_i": ic_i, "root": roots[i],
                      "exposure": expo, "fml": formulas[i]}
        return out

    def _corr_flags(self, roots: list[int], factor_pool: list) -> list[bool]:
        """AlphaEngine._apply_corr_penalty on the first fold's training slice, for many at once."""
        s, e = self.folds[0]["train_start"], self.folds[0]["train_end"]
        uniq = list(dict.fromkeys(roots))
        F = self.normalized(uniq)[:, s:e].float()
        key = tuple(id(pf) for _, _, pf in factor_pool)
        if self._pool_dev[0] != key:        # the pool lives on the policy's device (CPU on a Mac)
            P = torch.stack([pf.detach().reshape(-1)[s:e] if pf.shape[-1] >= self.cache.T else pf.detach().reshape(-1)
                             for _, _, pf in factor_pool]).float().to(F.device)
            self._pool_dev = (key, P, [pf for _, _, pf in factor_pool])   # refs keep the ids unique
        P = self._pool_dev[1]
        f_std = F.std(dim=1)
        f_c = F - F.mean(dim=1, keepdim=True)
        p_c = P - P.mean(dim=1, keepdim=True)
        cov = f_c @ p_c.T                                        # [U, P]
        sx = f_c.norm(dim=1, keepdim=True) + 1e-8
        sy = p_c.norm(dim=1).unsqueeze(0) + 1e-8
        corr = (cov / (sx * sy)).abs()
        flag = ((corr > self.corr_t).any(dim=1) & ~(f_std < 1e-4)).tolist()
        by_root = dict(zip(uniq, flag))
        return [by_root[r] for r in roots]
