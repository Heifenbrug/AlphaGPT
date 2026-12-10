"""TurboEngine: AlphaEngine with the same training loop, made fast.

What is the same as the reference (ref/src/model_core/engine.py, AlphaEngine.train):
  the policy network, the masks, REINFORCE with the EMA baseline, entropy terms, elite replay
  and its decay, the elite pool (with --dedupe), the factor pool and its correlation penalty,
  the best-formula gates, restarts, checkpoints and their format, the log lines.

What is faster:
  - Part C (scoring) runs in turbo.evaluator: batched, cached, on the GPU if there is one.
  - Masks come from turbo.sampler (table lookups instead of a Python loop per token).
  - No per-formula .item() / Python loops in sampling.
  - policy="fast" (default): sample without building a graph, then ONE forward pass with
    gradients over all new and replayed formulas (teacher forcing on the causal model)
    instead of 16 incremental forward passes with gradients. Same model, same masks, same
    loss; only the dropout noise of the gradient pass differs from the sampling pass.
    policy="exact" keeps the reference's incremental passes (and its random-number order).
  - The live history file is written every `history_every` steps (and at the end), not
    every step; the strategy file only when the best formula changes.
"""
from __future__ import annotations

import copy
import heapq
import json
import math
import os
import pathlib
import random
import time

import torch
import torch.nn as nn
from torch.distributions import Categorical
from tqdm import tqdm

from . import REF_SRC  # noqa: F401
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine, _build_walk_forward_folds, _strategy_file_for_symbol
from model_core.backtest import estimate_periods_per_year
from model_core.vocab import FORMULA_VOCAB

from .evaluator import TurboEvaluator
from .sampler import VecSampler


def forward_all(model, idx):
    """AlphaGPT.forward, but logits at every position: [B, L] -> [B, L, V]."""
    B, L = idx.shape
    x = model.token_emb(idx) + model.pos_emb[:, :L, :]
    mask = nn.Transformer.generate_square_subsequent_mask(L).to(idx.device)
    x = model.blocks(x, mask=mask, is_causal=True)
    x = model.ln_f(x)
    logits, _ = model.mtp_head(x)
    return logits


class TurboEngine(AlphaEngine):
    def __init__(self, *args, policy: str = "fast", screen=None, history_every: int = 20,
                 ckpt_every: int = 20, cache_bytes: int = 2 << 30, sign_aware: bool = False,
                 turnover: tuple | None = None, ent_floor_grad: bool = False, eval_device=None,
                 reward_mode: str | None = None, targets: dict | None = None, **kw):
        super().__init__(*args, **kw)
        # "volrisk" (12-06, plan 5.0 item 4): scored by turbo only (the live engine has no such mode), against
        # research/volforecast/factor_target.py; targets from its build()/engine_arrays() (run_turbo --reward)
        self.reward_mode = reward_mode or ModelConfig.REWARD_MODE
        self.targets = targets
        # thresholds on the size of a score (12-06 audit, README "volrisk"): a new best is refused as
        # overfitted when train > OVERFIT_MIN and val < train / 2 (reference 0.5; volrisk 2.5, a correlation
        # of 0.025, x5 as the spread of its scores); the advantage divides by max(batch std, STD_FLOOR)
        # (reference 0.1; volrisk 0.5). Everything else compares scores with each other (scale-free).
        vr = self.reward_mode == "volrisk"
        self.OVERFIT_MIN, self.STD_FLOOR = (2.5, 0.5) if vr else (0.5, 0.1)
        # where formulas are computed and scored; the policy network stays on ModelConfig.DEVICE.
        # Default: the same device (on a Mac both on "mps": 12-06, the policy took 74 ms a step on
        # the Apple GPU, 140 ms on two CPU threads).
        self.eval_device = torch.device(eval_device) if eval_device else ModelConfig.DEVICE
        # On an Apple GPU, rounding differs from the CPU reference and comparison operators (ranks,
        # quantiles, signs of residues) can amplify it: 12-06, 38 of 1,500 formulas differed by more
        # than 1e-4 (largest 0.22), all statuses equal. So the GPU drives the search, and every formula
        # that would become the new best is scored again by a CPU twin (the reference's numbers to
        # ~1e-7) before it counts: best score, best formula, factor pool and strategy file are exact.
        self.verify: TurboEvaluator | None = None
        self.verify_stats = {"checked": 0, "corrected": 0}
        self.policy = policy
        self.screen = screen
        self.history_every = history_every
        self.ckpt_every = ckpt_every
        self.cache_bytes = cache_bytes
        self.sign_aware = sign_aware          # experiment only; False = the reference scoring
        # experiments only (None / False = the reference): turbo.fasteval.BatchScorer's turnover
        # (start, slope, on_val); ent_floor_grad: the entropy floor as a loss with a gradient,
        # LAMBDA * relu(THRESH - entropy), instead of the reference's constant (INVARIANTS I10)
        self.turnover = turnover
        self.ent_floor_grad = ent_floor_grad
        self._fp_pending = False              # I11: fingerprint the loaded elite pool in train()
        # TURBO_MEM_FRACTION (e.g. 0.8): cap this process's share of the GPU's memory, so the
        # allocator recycles cached blocks (or fails with an out-of-memory error a lane can retry
        # from a checkpoint) instead of Windows paging GPU memory to RAM and the run crawling
        # TURBO_MEM_LOG=N: every N steps, the median step time of the last N and the GPU memory in use
        self.mem_log = int(os.environ.get("TURBO_MEM_LOG", "0") or 0)
        frac = os.environ.get("TURBO_MEM_FRACTION")
        if frac and self.eval_device.type == "cuda":
            idx = self.eval_device.index
            torch.cuda.set_per_process_memory_fraction(float(frac), torch.cuda.current_device() if idx is None else idx)
        elif frac and self.eval_device.type == "mps":    # share of the Mac's recommended GPU working set
            torch.mps.set_per_process_memory_fraction(float(frac))
        self.vs = VecSampler(self.sampler, ModelConfig.DEVICE)
        self.vs_cpu = VecSampler(self.sampler, torch.device("cpu"))
        self.sampler.allows = self.vs_cpu.allows      # memoised, same answers
        self.evaluator: TurboEvaluator | None = None
        self.timing = {"sample": 0.0, "replay": 0.0, "eval": 0.0, "post": 0.0, "update": 0.0, "log": 0.0}
        self._roots: dict[tuple, int] = {}
        self.gp = None                                  # turbo.graphs.GraphedPolicy (policy="graph")
        self.step_times: list[float] = []

    # ── sampling ──────────────────────────────────────────────────────────────
    def _sample_exact(self, n, L):
        dev = ModelConfig.DEVICE
        inp = torch.zeros((n, 1), dtype=torch.long, device=dev)
        depth, icl, used = self.vs.start(n)
        lps, toks, ents = [], [], []
        for si in range(L):
            lg, _, _ = self.model(inp)
            lg = self.vs.apply(lg, self.vs.mask(depth, si, L, icl, used))
            d = Categorical(logits=lg)
            a = d.sample()
            lps.append(d.log_prob(a)); toks.append(a); ents.append(d.entropy())
            inp = torch.cat([inp, a.unsqueeze(1)], dim=1)
            depth, icl, used = self.vs.advance(depth, icl, used, a)
        return torch.stack(toks, 1), lps, ents

    def _replay_exact(self, seqs, L):
        dev = ModelConfig.DEVICE
        ne = seqs.shape[0]
        inp = torch.zeros((ne, 1), dtype=torch.long, device=dev)
        depth, icl, used = self.vs.start(ne)
        lps, ents = [], []
        for si in range(L):
            lg, _, _ = self.model(inp)
            lg = self.vs.apply(lg, self.vs.mask(depth, si, L, icl, used))
            d = Categorical(logits=lg)
            tk = seqs[:, si]
            lps.append(d.log_prob(tk)); ents.append(d.entropy())
            inp = torch.cat([inp, tk.unsqueeze(1)], dim=1)
            depth, icl, used = self.vs.advance(depth, icl, used, tk)
        return lps, ents

    @torch.no_grad()
    def _sample_nograd(self, n, L):
        dev = ModelConfig.DEVICE
        inp = torch.zeros((n, 1), dtype=torch.long, device=dev)
        depth, icl, used = self.vs.start(n)
        for si in range(L):
            lg, _, _ = self.model(inp)
            lg = self.vs.apply(lg, self.vs.mask(depth, si, L, icl, used))
            a = Categorical(logits=lg).sample()
            inp = torch.cat([inp, a.unsqueeze(1)], dim=1)
            depth, icl, used = self.vs.advance(depth, icl, used, a)
        return inp[:, 1:]

    def _teacher(self, seqs, L):
        """log-probs and entropies of given formulas at every position, one forward pass."""
        B = seqs.shape[0]
        inp = torch.cat([torch.zeros((B, 1), dtype=torch.long, device=seqs.device), seqs[:, :L - 1]], 1)
        logits = forward_all(self.model, inp)                       # [B, L, V]
        masks = self.vs.replay_masks(seqs)
        d = Categorical(logits=self.vs.apply(logits, masks))
        return d.log_prob(seqs), d.entropy()                       # [B, L] each

    # ── elite pool, lazy output ────────────────────────────────────────────────
    def _update_elite_pool_lazy(self, val_score, formula, step, root):
        """AlphaEngine._update_elite_pool with the same decisions, cheaper bookkeeping: the output
        fingerprint is fetched only when the dedupe needs it (and once per output per run), and
        fingerprints of formulas that left the pool are dropped only when the pool changed."""
        k = ModelConfig.ELITE_POOL_SIZE
        formula = [int(t) for t in formula]
        if self.sampler.constrained() and not self.sampler.allows(formula):
            return
        pool = self._elite_pool
        key = tuple(formula)
        changed = False
        if self.DEDUPE_OUTPUT and root is not None:
            in_pool = any(toks == formula for _, _, toks, _ in pool)
            if in_pool or len(pool) < k or val_score > pool[0][0]:
                fp = self._elite_fp.get(key) or self.evaluator.fingerprint(root)
                for idx, (sc, _, toks, _) in enumerate(pool):
                    if toks != formula and self._elite_fp.get(tuple(toks)) == fp:
                        self._elite_twins += 1
                        if sc >= val_score:
                            if in_pool:
                                self._elite_pool = [e for e in pool if e[2] != formula]
                                heapq.heapify(self._elite_pool)
                                self._prune_fp()
                            return
                        pool.pop(idx)
                        heapq.heapify(pool)
                        changed = True
                        break
                self._elite_fp[key] = fp
        for idx, (sc, cnt, toks, birth) in enumerate(pool):
            if toks == formula:
                if val_score <= sc:
                    if changed:
                        self._prune_fp()
                    return
                pool[idx] = pool[-1]
                pool.pop()
                heapq.heapify(pool)
                changed = True
                break
        entry = (val_score, self._elite_counter, list(formula), step)
        self._elite_counter += 1
        if len(pool) < k:
            heapq.heappush(pool, entry)
            changed = True
        elif val_score > pool[0][0]:
            heapq.heapreplace(pool, entry)
            changed = True
        if changed:
            self._prune_fp()

    def _prune_fp(self):
        if self._elite_fp:
            keep = {tuple(toks) for _, _, toks, _ in self._elite_pool}
            self._elite_fp = {key: v for key, v in self._elite_fp.items() if key in keep}

    def _distribution_stats(self, prev_dist=None):
        """As the reference (its mask call passes no histories, so no MIN_DISTINCT rule)."""
        import torch.nn.functional as F
        vocab_size = FORMULA_VOCAB.size
        dev = ModelConfig.DEVICE
        with torch.no_grad():
            inp = torch.zeros((1, 1), dtype=torch.long, device=dev)
            logits, _, _ = self.model(inp)
            depth, icl, used = self.vs.start(1)
            logits = self.vs.apply(logits, self.vs.mask(depth, 0, ModelConfig.MAX_FORMULA_LEN, icl, used, track=False))
            dist = F.softmax(logits, dim=-1).squeeze(0)
            ent_t = -(dist * torch.log(dist + 1e-12)).sum()
            top = dist.topk(5, dim=-1).values
            kl_prev_t = (dist * (torch.log(dist + 1e-12) - torch.log(prev_dist.to(dev) + 1e-12))).sum() \
                if prev_dist is not None else torch.zeros((), device=dev)
            vals = torch.stack([ent_t, top[0], top.sum(), dist.std(unbiased=False), kl_prev_t]).tolist()
        ent, top1, top5, prob_std, kl_prev = vals
        log_v = math.log(vocab_size)
        return {"dist": dist, "entropy": ent, "kl_uniform": log_v - ent, "top1_prob": top1,
                "top5_prob": top5, "eff_vocab": math.exp(ent), "prob_std": prob_std, "kl_prev": kl_prev}

    # ── main loop ──────────────────────────────────────────────────────────────
    def train(self, start_step: int = 0, end_step: int | None = None,
              migration_hook=None, verbose_header: bool = True):
        if self.data_manager is None:
            raise RuntimeError("AlphaEngine requires a data_manager.")
        if end_step is None:
            end_step = ModelConfig.TRAIN_STEPS
        dev = ModelConfig.DEVICE
        L = ModelConfig.MAX_FORMULA_LEN

        T = self.data_manager.target_ret.shape[1]
        folds = _build_walk_forward_folds(T, self.n_folds, gap=getattr(ModelConfig, "WF_GAP", 20))
        use_wf = len(folds) > 1 and not (folds[0]["train_start"] == 0 and folds[0]["train_end"] == T)
        edev = self.eval_device
        feat = self.data_manager.feat_tensor.to(edev)
        t_ret = self.data_manager.target_ret.to(edev)
        _dm_time = (getattr(self.data_manager, "raw_dict", None) or {}).get("time", None)
        if _dm_time is not None:
            try:
                self.bt.periods_per_year = estimate_periods_per_year(_dm_time)
            except Exception:
                pass
        self._cpu_twin(feat, t_ret, folds)
        if self.evaluator is None:
            self.evaluator = TurboEvaluator(feat, t_ret, folds, use_wf, self.bt.cost_rate,
                                            self.bt.periods_per_year, self.reward_mode, targets=self.targets,
                                            screen=self.screen, budget_bytes=self.cache_bytes,
                                            sign_aware=self.sign_aware, turnover=self.turnover)
            self.evaluator.want_fp = bool(self.DEDUPE_OUTPUT)
        self.evaluator.profile = bool(os.environ.get("TURBO_PROFILE"))   # also when selfcheck made it
        self.evaluator.cache.profile = self.evaluator.profile
        if self._fp_pending:
            self._fingerprint_pool_turbo()
        if verbose_header:
            print(f"[turbo] device={edev}{'' if edev == dev else f' (policy on {dev})'} policy={self.policy} bars={T} folds={len(folds)} "
                  f"history_every={self.history_every} ckpt_every={self.ckpt_every}")

        bs = ModelConfig.BATCH_SIZE
        n_elite = max(1, int(bs * ModelConfig.ELITE_REPLAY_FRAC))
        n_new = bs - n_elite
        if end_step - start_step <= 0:
            print(f"[训练] 起始步 {start_step} 已达目标步 {end_step}，无需继续训练。")
            return
        low_entropy_streak = 0
        prev_init_dist = None
        tm = self.timing
        if self.policy == "graph":
            if dev.type != "cuda":
                raise ValueError('policy="graph" needs a CUDA device')
            if self.gp is None:
                from .graphs import GraphedPolicy
                self.gp = GraphedPolicy(self, n_new, n_elite, L)
        if "cuda" in (dev.type, edev.type):
            sync = lambda: torch.cuda.synchronize()     # noqa: E731
        elif edev.type == "mps":     # only for the timings; .tolist() waits for the GPU anyway
            sync = lambda: torch.mps.synchronize()      # noqa: E731
        else:
            sync = lambda: None                         # noqa: E731

        for step in range(start_step, end_step):
            t0 = time.perf_counter()
            # ── Part A: sample n_new formulas ───────────────────────────────
            if self.policy == "exact":
                seqs_new, lp_new, ent_new = self._sample_exact(n_new, L)
            elif self.policy == "graph":
                seqs_new = self.gp.sample().clone()
                dist_vals = self.gp.stats.tolist()
            else:
                seqs_new = self._sample_nograd(n_new, L)
            new_list = seqs_new.tolist()
            sync(); t1 = time.perf_counter(); tm["sample"] += t1 - t0

            # ── Part B: elite replay (choice exactly as the reference) ───────
            if self._elite_pool and n_elite > 0:
                ps, pt, weights = [], [], []
                for sc, cnt, toks, birth in self._elite_pool:
                    age = max(0, step - birth)
                    decay = 1.0
                    if ModelConfig.ELITE_DECAY:
                        half = max(1, ModelConfig.ELITE_DECAY_HALF_LIFE)
                        decay = 0.5 ** (age / half)
                    ps.append(sc); pt.append(toks); weights.append(decay)
                ps_min, ps_max = min(ps), max(ps)
                normalized = [(s - ps_min) / (ps_max - ps_min + 1e-8) for s in ps] if ps_max > ps_min else [1.0] * len(ps)
                exp_s = [weights[i] * (2.0 ** (normalized[i] / 0.5)) for i in range(len(ps))]
                tot_s = sum(exp_s)
                idx_e = random.choices(range(len(self._elite_pool)), weights=[e / tot_s for e in exp_s], k=n_elite)
                elite_formulas = [pt[i] for i in idx_e]
                if step % 100 == 0:
                    avg_decay = sum(weights) / len(weights)
                    max_age = max(max(0, step - b) for _, _, _, b in self._elite_pool)
                    age_list = sorted(max(0, step - b) for _, _, _, b in self._elite_pool)
                    tqdm.write(f"[精英回放 @ 第{step}步] 池大小={len(self._elite_pool)} "
                               f"同输出挡掉={self._elite_twins} 平均衰减={avg_decay:.3f} 最大龄期={max_age} "
                               f"龄期列表={age_list} 抽样分数=[{', '.join(f'{ps[i]:.3f}' for i in idx_e[:3])}...]")
            else:
                elite_formulas = new_list[:n_elite]
            ne = len(elite_formulas)
            seqs_e = torch.tensor(elite_formulas, dtype=torch.long, device=dev) if ne else None
            if self.policy == "exact":
                lp_elite, ent_elite = self._replay_exact(seqs_e, L) if ne else ([], [])
            elif self.policy == "graph":
                both = torch.cat([seqs_new, seqs_e], 0) if ne else seqs_new
            else:
                both = torch.cat([seqs_new, seqs_e], 0) if ne else seqs_new
                lp_all, ent_all = self._teacher(both, L)                     # [bs, L]
            sync(); t2 = time.perf_counter(); tm["replay"] += t2 - t1

            # ── Part C: evaluate everything (batched, cached) ─────────────────
            all_fmls = new_list + elite_formulas
            tot = len(all_fmls)
            results = self.evaluator.evaluate(all_fmls, self.factor_pool)
            if self.verify is not None:
                self._verify_best(results)
            sync(); t3 = time.perf_counter(); tm["eval"] += t3 - t2

            rewards_l = [0.0] * tot
            vals_l = [0.0] * tot
            ok_cnt = none_cnt = const_cnt = 0
            bic, bis, bsor = [], [], []
            ok_fmls = [r["fml"] for r in results if r["status"] == "ok"]
            if self.sampler.constrained():
                self.vs_cpu.allows_many(ok_fmls)
            for r in results:
                i = r["idx"]
                status = r["status"]
                rewards_l[i] = r["reward"]
                vals_l[i] = r["val_score"]
                if status != "ok":
                    if status == "const":
                        const_cnt += 1
                    else:
                        none_cnt += 1
                    bic.append(0.0); bis.append(0.0); bsor.append(r["val_score"])
                    continue
                ok_cnt += 1
                bic.append(r["ic_full"]); bis.append(r["ic_stab"]); bsor.append(r["val_score"])
                fml, final_val, ic_i = r["fml"], r["val_score"], r.get("ic_i", 0.0)
                if final_val > self.best_score:
                    train_val = r["reward"]
                    if train_val > self.OVERFIT_MIN and final_val < train_val * 0.5:
                        tqdm.write(f"[过拟合跳过 @ 第{step}步] 验证={final_val:.3f} "
                                   f"训练={train_val:.3f} 比值={final_val/train_val:.2f} | 样本外表现过差")
                    else:
                        exposure = r["exposure"]
                        if exposure < 0.05:
                            tqdm.write(f"[稀疏跳过 @ 第{step}步] 验证={final_val:.3f} "
                                       f"IC={ic_i:.4f} 暴露度={exposure:.1%} | 仓位过稀疏，不更新最优")
                        else:
                            old_best = self.best_score
                            self.best_score = final_val
                            self.best_formula = fml
                            self._best_snapshot = copy.deepcopy(self.model.state_dict())
                            self._best_update_step = step
                            self._stagnation_steps = 0
                            self._update_factor_pool(final_val, (self.verify.output(r["cpu_root"]) if "cpu_root" in r
                                                                 else self.evaluator.output(r["root"])).to(dev))
                            self._save_strategy_live()
                            tqdm.write(f"[!] 新最优 @ 第{step}步: 验证={final_val:.3f} "
                                       f"(原 {old_best:.3f}，+{final_val-old_best:.3f}) "
                                       f"IC={ic_i:.4f} 暴露度={exposure:.1%} | "
                                       f"{fml}\n    {self._decode_formula(fml)}")
                self._update_elite_pool_lazy(final_val, fml, step, r["root"])
            t4 = time.perf_counter(); tm["post"] += t4 - t3

            # ── Part D: REINFORCE update (as the reference) ──────────────────
            rewards = torch.tensor(rewards_l, device=dev)
            val_scores = torch.tensor(vals_l, device=dev)
            batch_mean, avg_val = torch.stack([rewards.mean(), val_scores.mean()]).tolist()
            batch_std = rewards.std().clamp(min=self.STD_FLOOR)
            if ModelConfig.REWARD_EMA_BASELINE and self._reward_ema_step >= ModelConfig.REWARD_EMA_WARMUP:
                adv = (rewards - self._reward_ema) / (batch_std + 1e-5)
            else:
                adv = (rewards - batch_mean) / (batch_std + 1e-5)
            if self._reward_ema is None:
                self._reward_ema = batch_mean
            else:
                self._reward_ema = ModelConfig.REWARD_EMA_DECAY * self._reward_ema + (1.0 - ModelConfig.REWARD_EMA_DECAY) * batch_mean
            self._reward_ema_step += 1
            adv_new, adv_elite = adv[:n_new], adv[n_new:]

            if self.policy == "graph":
                ent_val = self.gp.update(both, adv).item()
                ent_coeff = ModelConfig.ENTROPY_COEFF_MAX / ((1.0 + ent_val) ** ModelConfig.ENTROPY_COEFF_POWER)
            elif self.policy == "exact":
                policy_loss = torch.zeros(1, device=dev)
                for ti in range(len(lp_new)):
                    policy_loss += (-lp_new[ti] * adv_new).mean()
                if lp_elite and adv_elite.shape[0] > 0:
                    for ti in range(len(lp_elite)):
                        if lp_elite[ti].shape[0] == adv_elite.shape[0]:
                            policy_loss += (-lp_elite[ti] * adv_elite * ModelConfig.ELITE_REWARD_SCALE).mean()
                mean_ent_new = torch.stack(ent_new).mean()
                mean_ent = ((mean_ent_new * n_new + torch.stack(ent_elite).mean() * n_elite) / (n_new + n_elite)
                            if ent_elite else mean_ent_new)
            else:
                lp_n, lp_e = lp_all[:n_new], lp_all[n_new:]
                policy_loss = (-lp_n * adv_new.unsqueeze(1)).mean(0).sum().reshape(1)
                if ne:
                    policy_loss = policy_loss + (-lp_e * adv_elite.unsqueeze(1) * ModelConfig.ELITE_REWARD_SCALE).mean(0).sum()
                    mean_ent = (ent_all[:n_new].mean() * n_new + ent_all[n_new:].mean() * n_elite) / (n_new + n_elite)
                else:
                    mean_ent = ent_all[:n_new].mean()
            if self.policy != "graph":
                ent_val = mean_ent.item()
                ent_coeff = ModelConfig.ENTROPY_COEFF_MAX / ((1.0 + ent_val) ** ModelConfig.ENTROPY_COEFF_POWER)
                ent_floor_loss = torch.zeros(1, device=dev)
                if ModelConfig.ENTROPY_FLOOR and ent_val < ModelConfig.ENTROPY_FLOOR_THRESH:
                    if self.ent_floor_grad:      # experiment (I10): the same size, with a gradient
                        ent_floor_loss = ModelConfig.ENTROPY_FLOOR_LAMBDA * (ModelConfig.ENTROPY_FLOOR_THRESH - mean_ent)
                    else:
                        ent_floor_loss = ModelConfig.ENTROPY_FLOOR_LAMBDA * torch.tensor(
                            ModelConfig.ENTROPY_FLOOR_THRESH - ent_val, device=dev, dtype=mean_ent.dtype)
                loss = policy_loss - ent_coeff * mean_ent + ent_floor_loss
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.opt.step()
                if self.use_lord:
                    self.lord_opt.step()
                dst = self._distribution_stats(prev_init_dist)
                prev_init_dist = dst["dist"]
            else:   # first-position distribution, taken at the start of this step's sampling
                ent0, top1, top5, pstd, klp = dist_vals
                dst = {"entropy": ent0, "kl_uniform": math.log(FORMULA_VOCAB.size) - ent0, "top1_prob": top1,
                       "top5_prob": top5, "eff_vocab": math.exp(ent0), "prob_std": pstd,
                       "kl_prev": klp if step > start_step else 0.0}
            uniq_tokens = len({t for f in new_list for t in f})
            uniq_fmls = len({tuple(f) for f in new_list})
            fml_div = uniq_fmls / max(1, n_new)
            sync(); t5 = time.perf_counter(); tm["update"] += t5 - t4

            # ── Part E: logging, history, checkpoints ─────────────────────────
            avg_rew = batch_mean
            bim = sum(bic) / len(bic) if bic else 0.0
            bis_ = sum(bis) / len(bis) if bis else 0.0
            bsor_ = sum(bsor) / len(bsor) if bsor else 0.0
            self._stagnation_steps = step - self._best_update_step
            tqdm.write(f"[{step+1}/{end_step}] 新公式={n_new} 精英={n_elite} | "
                       f"有效={ok_cnt} 无效={none_cnt} 常数={const_cnt} | "
                       f"奖励={avg_rew:.3f} 验证={avg_val:.3f} | IC={bim:.4f} | 熵={ent_val:.3f}(系数={ent_coeff:.3f}) | "
                       f"最优={self.best_score:.3f} 停滞={self._stagnation_steps} "
                       f"精英池={len(self._elite_pool)} 重启={self._restart_count}")
            tqdm.write(f"   分布: 初始熵={dst['entropy']:.3f} KL均匀={dst['kl_uniform']:.3f} "
                       f"KL上步={dst['kl_prev']:.4f} 最高概率={dst['top1_prob']:.3f} "
                       f"前五概率={dst['top5_prob']:.3f} 有效词汇={dst['eff_vocab']:.2f} "
                       f"标准差={dst['prob_std']:.4f} | 本批: 唯一符号={uniq_tokens}/{FORMULA_VOCAB.size} "
                       f"唯一公式={uniq_fmls}/{n_new} 多样性={fml_div:.2f}")
            if self.use_lord and step % 10 == 0:
                self.training_history["stable_rank"].append(self._stable_rank())
            h = self.training_history
            h["step"].append(step); h["avg_reward"].append(avg_rew); h["val_score"].append(avg_val)
            h["best_score"].append(self.best_score)
            for k, v in (("entropy", ent_val), ("ic_mean", bim), ("ic_stability", bis_), ("sortino", bsor_),
                         ("elite_pool_size", len(self._elite_pool)), ("init_entropy", dst["entropy"]),
                         ("kl_uniform", dst["kl_uniform"]), ("kl_prev", dst["kl_prev"]),
                         ("top1_prob", dst["top1_prob"]), ("eff_vocab", dst["eff_vocab"]),
                         ("batch_uniq_tokens", uniq_tokens), ("batch_uniq_fmls", uniq_fmls),
                         ("batch_fml_div", fml_div)):
                h.setdefault(k, []).append(v)
            if (step + 1) % self.history_every == 0 or (step + 1) == end_step:
                self._save_training_history_live()
            if (step + 1) % self.ckpt_every == 0 or (step + 1) == end_step:
                ckpt = self.save_checkpoint(step + 1)
                tqdm.write(f"[检查点] → {ckpt} (最优={self.best_score:.3f})")
            if migration_hook is not None and (step + 1) % ModelConfig.MIGRATION_INTERVAL == 0:
                migration_hook(self, step + 1)
            t6 = time.perf_counter(); tm["log"] += t6 - t5
            self.step_times.append(t6 - t0)
            if self.mem_log and (step + 1) % self.mem_log == 0:
                last = sorted(self.step_times[-self.mem_log:])
                if edev.type == "cuda":
                    mem = (f", GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB, reserved "
                           f"{torch.cuda.memory_reserved() / 2**30:.2f} GB")
                elif edev.type == "mps":
                    mem = (f", GPU allocated {torch.mps.current_allocated_memory() / 2**30:.2f} GB, driver "
                           f"{torch.mps.driver_allocated_memory() / 2**30:.2f} GB")
                else:
                    mem = ""
                tqdm.write(f"[turbo] step {step + 1}: median {1000 * last[len(last) // 2]:.0f} ms over the last "
                           f"{len(last)} steps{mem}")

            # ── Part G: entropy collapse & restart (as the reference) ─────────
            low_entropy_streak = low_entropy_streak + 1 if ent_val < ModelConfig.ENTROPY_COLLAPSE_THRESH else 0
            if low_entropy_streak >= ModelConfig.ENTROPY_COLLAPSE_STEPS:
                low_entropy_streak = self._restart(step, ent_val)

        if end_step == ModelConfig.TRAIN_STEPS:
            self._finish()

    def _restart(self, step, ent_val) -> int:
        self._stagnation_steps = step - self._best_update_step
        stagnation_ratio = self._stagnation_steps / max(1, ModelConfig.STAGNATION_WINDOW)
        base_noise = ModelConfig.RESTART_NOISE
        if ModelConfig.ADAPTIVE_NOISE:
            raw = base_noise + ModelConfig.NOISE_BOOST_FACTOR * 0.1 * min(stagnation_ratio, 3.0)
            noise = max(ModelConfig.NOISE_MIN, min(ModelConfig.NOISE_MAX, raw))
        else:
            noise = base_noise
        max_r = ModelConfig.MAX_RESTARTS
        if self._restart_count < max_r:
            self._restart_count += 1
            full = self._restart_count % ModelConfig.FULL_RESET_EVERY == 0 or ent_val < 0.3
            if full:
                for layer in self.model.modules():
                    if hasattr(layer, "reset_parameters"):
                        layer.reset_parameters()
                tqdm.write(f"[重启 {self._restart_count}/{max_r} @ 第{step}步] 模式=完全重置（脱离最优快照吸引子） "
                           f"停滞={self._stagnation_steps} 熵={ent_val:.3f}")
            elif self._best_snapshot is not None:
                self.model.load_state_dict(self._best_snapshot)
                with torch.no_grad():
                    n_layers = 0
                    for nm, p in self.model.named_parameters():
                        if ModelConfig.PARTIAL_RESET:
                            hit = any(k in nm for k in ModelConfig.PARTIAL_RESET_LAYERS)
                        else:
                            hit = "ffn" in nm or "attention" in nm or nm.startswith("blocks")
                        if hit:
                            p.add_(torch.randn_like(p) * noise)
                            n_layers += 1
                tqdm.write(f"[重启 {self._restart_count}/{max_r} @ 第{step}步] "
                           f"模式={'部分层' if ModelConfig.PARTIAL_RESET else 'FFN/注意力'} "
                           f"噪声={noise:.4f}(基准={base_noise:.3f}，比率={stagnation_ratio:.2f}) "
                           f"停滞={self._stagnation_steps} 熵={ent_val:.3f} 扰动层数={n_layers}")
            else:
                with torch.no_grad():
                    for p in self.model.parameters():
                        p.add_(torch.randn_like(p) * noise)
                tqdm.write(f"[重启 {self._restart_count}/{max_r} @ 第{step}步] 模式=全参数 "
                           f"噪声={noise:.4f}(基准={base_noise:.3f}，比率={stagnation_ratio:.2f}) "
                           f"停滞={self._stagnation_steps} 熵={ent_val:.3f} | 无最优快照")
            self._new_optimizer()
        else:
            hard = min(ModelConfig.NOISE_MAX, noise * 2.0)
            if self._best_snapshot is not None:
                self.model.load_state_dict(self._best_snapshot)
            with torch.no_grad():
                for p in self.model.parameters():
                    p.add_(torch.randn_like(p) * hard)
            self._new_optimizer()
            tqdm.write(f"[强重启 @ 第{step}步] 已达最大重启次数={max_r} 熵={ent_val:.3f} 强噪声={hard:.4f} 继续训练，不提前停止")
        return 0

    # ── resume: fingerprint the loaded elite pool (INVARIANTS I11) ─────────────
    def load_checkpoint(self, path: str) -> int:
        """The reference's load. Fingerprints are not in the checkpoint, so with DEDUPE_OUTPUT the
        loaded pool is fingerprinted in train(), once the evaluator exists (the live code does the
        same in load_checkpoint with its own fingerprints, since 12-05 13:4x; the reference copy
        did not, and twins of loaded formulas could get in)."""
        step = super().load_checkpoint(path)
        self._elite_fp = {}
        self._fp_pending = bool(self.DEDUPE_OUTPUT and self._elite_pool)
        return step

    def _fingerprint_elite_pool(self) -> None:
        """The live code's I11 step, called from its load_checkpoint: done in train() instead, with
        turbo's fingerprints (its _elite_fp keys are tuples, the reference's strings)."""
        self._fp_pending = True

    def _stable_rank(self) -> float:
        """alphagpt.StableRankMonitor.compute, with the SVD on the CPU when the policy is on an Apple GPU: MPS's
        SVD kernel does not fit these matrices (threadgroup memory 110,592 > 32,768 bytes, 12-06 on the Mac) and
        falls back to the CPU anyway, with a warning, every 10 steps. Same numbers either way."""
        mon = self.rank_monitor
        if ModelConfig.DEVICE.type != "mps":
            return mon.compute()
        ranks = []
        with torch.no_grad():
            for name, param in mon.model.named_parameters():
                if param.ndim != 2 or not any(k in name for k in mon.target_keywords):
                    continue
                S = torch.linalg.svdvals(param.detach().float().cpu())
                ranks.append(((S.norm() ** 2) / (S[0] ** 2 + 1e-9)).item())
        avg = sum(ranks) / len(ranks) if ranks else 0.0
        mon.history.append(avg)
        return avg

    def _cpu_twin(self, feat, t_ret, folds) -> None:
        """The CPU evaluator that re-scores candidates for the best formula (Apple GPU only)."""
        if self.eval_device.type != "mps" or self.verify is not None:
            return
        self.verify = TurboEvaluator(feat.cpu(), t_ret.cpu(), folds, True, self.bt.cost_rate,
                                     self.bt.periods_per_year, self.reward_mode, targets=self.targets, screen=self.screen,
                                     budget_bytes=256 << 20, sign_aware=self.sign_aware, turnover=self.turnover)

    def _verify_best(self, results) -> None:
        """Formulas whose GPU score beats the best: score them on the CPU twin and use those numbers."""
        cand = [r for r in results if r["status"] == "ok" and r["val_score"] > self.best_score]
        if not cand:
            return
        got = self.verify.evaluate([r["fml"] for r in cand], self.factor_pool)
        for r, g in zip(cand, got):
            self.verify_stats["checked"] += 1
            if g["status"] != "ok" or abs(g["val_score"] - r["val_score"]) > 1e-4 or abs(g["reward"] - r["reward"]) > 1e-4:
                self.verify_stats["corrected"] += 1
            for k in ("status", "reward", "val_score", "ic_full", "ic_i", "exposure"):
                if k in g:
                    r[k] = g[k]
            if g["status"] == "ok":
                r["cpu_root"] = g["root"]

    def _fingerprint_pool_turbo(self) -> None:
        """One formula per output in the elite pool, the higher score (on a tie the older one), as
        _update_elite_pool_lazy decides during training; fingerprints kept for the ones that stay."""
        ev = self.evaluator
        kept: dict[str, tuple] = {}
        others = []
        for e in sorted(self._elite_pool, key=lambda e: (-e[0], e[1])):
            r = ev.cache.compile(list(e[2]))
            if r is None:
                others.append(e)
                continue
            fp = ev.fingerprint(r)
            if fp in kept:
                self._elite_twins += 1
                continue
            kept[fp] = e
        before = len(self._elite_pool)
        self._elite_pool = list(kept.values()) + others
        heapq.heapify(self._elite_pool)
        self._elite_fp = {tuple(e[2]): fp for fp, e in kept.items()}
        self._fp_pending = False
        tqdm.write(f"[IB] dedupe: elite pool fingerprinted after resume, {before} -> {len(self._elite_pool)}")

    def save_checkpoint(self, step: int, path: str | None = None) -> str:
        """The reference format. A capturable (CUDA-graph) AdamW is saved as a plain one, with its
        step counters on the CPU, so the reference engine can resume from it on any machine."""
        if not any(g.get("capturable") for g in self.opt.param_groups):
            return super().save_checkpoint(step, path)
        sd = self.opt.state_dict()
        plain = {"state": {k: {n: (v.detach().cpu().clone() if n == "step" else v)
                               for n, v in st.items()} for k, st in sd["state"].items()},
                 "param_groups": [dict(g, capturable=False) for g in sd["param_groups"]]}

        class _Saved:
            def state_dict(self_inner):
                return plain
        real = self.opt
        self.opt = _Saved()
        try:
            return super().save_checkpoint(step, path)
        finally:
            self.opt = real

    def _new_optimizer(self):
        if self.gp is not None:
            self.gp.new_optimizer()
        else:
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def _finish(self):
        from model_core.vocab import VOCAB_VERSION
        save_path = _strategy_file_for_symbol(self.target_symbol)
        if self.best_formula is not None:
            data = {"vocab_version": VOCAB_VERSION, "symbol": self.target_symbol,
                    "formula": self.best_formula, "best_score": self.best_score}
            pathlib.Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            tmp = save_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fp:
                json.dump(data, fp, indent=2, ensure_ascii=False)
            os.replace(tmp, save_path)
        hist_path = f"training_history_{self.target_symbol}.json" if self.target_symbol else "training_history.json"
        tmp = hist_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump({k: v for k, v in self.training_history.items() if k != "_low_entropy_streak"}, fp)
        os.replace(tmp, hist_path)
        print(f"\n[完成] 训练结束！最优验证分数 : {self.best_score:.4f}  最优公式令牌 : {self.best_formula}")
        print(f"  可读公式     : {self._decode_formula(self.best_formula)}")
