"""CUDA-graph versions of the two policy halves of a training step (policy="graph", GPU only).

On a laptop GPU under Windows each kernel launch costs tens of microseconds, and one forward
pass of the looped transformer is ~300 small kernels. Recording a whole pass once and
replaying it removes that overhead:

  sample graph : 8 masked forward passes + Gumbel-max sampling of n_new formulas, plus the
                 first-position distribution the reference logs every step
  update graph : one teacher-forced forward over all new + replayed formulas, masks,
                 REINFORCE loss with the entropy term, backward, grad clipping, AdamW, LoRD

The maths is the fast policy's (turbo.engine, policy="fast"). Differences from the reference
that do not change what is optimised: sampling by Gumbel-max (same distribution as
Categorical.sample), attention computed without the discarded attention-weight output, and the
entropy-floor term left out of the graph because it is a constant (it has no gradient; see
INVARIANTS.md). AdamW runs with capturable=True (same update rule).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import REF_SRC  # noqa: F401
from model_core.config import ModelConfig


def _causal(L, device):
    return torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)


def forward_logits(model, idx, masks, last_only):
    """AlphaGPT.forward without host->device copies; need_weights=False (the weights are discarded)."""
    B, L = idx.shape
    x = model.token_emb(idx) + model.pos_emb[:, :L, :]
    m = masks[L]
    for layer in model.blocks.layers:
        for _ in range(layer.num_loops):
            xn = layer.norm1(x)
            a, _ = layer.attention(xn, xn, xn, attn_mask=m, need_weights=False, is_causal=True)
            x = x + layer.dropout(a)
            xn = layer.norm2(x)
            x = x + layer.dropout(layer.ffn(xn))
    x = model.ln_f(x)
    if last_only:
        x = x[:, -1, :]
    return model.mtp_head(x)[0]


def _mask(vs, depth, step_idx, total, icl, used, track=True):
    """VecSampler.mask without the host sync (the empty-mask fallback is always applied)."""
    track = track and vs.track
    remaining = total - step_idx
    nd = depth.unsqueeze(1) + vs.delta.unsqueeze(0)
    m = (nd >= 1) & ~vs.banned
    if track:
        k = vs._pushes_needed(used)
        need = torch.clamp(torch.div(nd + k, 2, rounding_mode="floor"), min=0)
        m = m & ~((k > 0) & (remaining - 1 < k + need))
    m = m & ~((nd - 2 * (remaining - 1) > 1) | (nd + (remaining - 1) < 1))
    ic = icl.unsqueeze(1)
    m = m & ~((ic >= 2) & vs.prop)
    m = m & ~((ic >= 3) & (vs.prop | vs.pos_only))
    empty = ~m.any(1, keepdim=True)
    return torch.where(empty, (nd >= 1) & ~vs.banned, m)


def _advance(vs, depth, icl, used, tok):
    depth = depth + vs.delta[tok]
    pos, res, prop = vs.pos_only[tok], vs.restore[tok], vs.prop[tok]
    icl = torch.where(pos, icl + 1, torch.where(res, torch.zeros_like(icl),
                      torch.where(prop, torch.where(icl > 0, icl + 1, torch.zeros_like(icl)), icl)))
    if vs.track:
        used = used | (F.one_hot(tok, vs.V).bool() & vs.informative[tok].unsqueeze(1))
    return depth, icl, used


class GraphedPolicy:
    def __init__(self, engine, n_new: int, n_elite: int, L: int):
        self.e = engine
        self.dev = ModelConfig.DEVICE
        self.n_new, self.n_elite, self.L = n_new, n_elite, L
        self.bs = n_new + n_elite
        self.masks = {l: _causal(l, self.dev) for l in range(1, L + 2)}
        vs = engine.vs
        # static buffers
        self.inp = torch.zeros((n_new, L + 1), dtype=torch.long, device=self.dev)
        self.dist = torch.zeros(vs.V, device=self.dev)
        self.prev_dist = torch.full((vs.V,), 1.0 / vs.V, device=self.dev)
        self.stats = torch.zeros(5, device=self.dev)
        self.seqs = torch.zeros((self.bs, L), dtype=torch.long, device=self.dev)
        self.adv = torch.zeros(self.bs, device=self.dev)
        self.ent = torch.zeros((), device=self.dev)
        self.g_sample = None
        self.g_update = None

    # ── sample ──────────────────────────────────────────────────────────────
    def _sample_body(self):
        vs, L, n = self.e.vs, self.L, self.n_new
        model = self.e.model
        z = torch.zeros(n, dtype=torch.long, device=self.dev)
        depth, icl = z, z
        used = torch.zeros(n, vs.V, dtype=torch.bool, device=self.dev)
        self.inp[:, 0] = 0
        for si in range(L):
            lg = forward_logits(model, self.inp[:, :si + 1], self.masks, last_only=True)
            if si == 0:   # what _distribution_stats logs: first position, no MIN_DISTINCT rule
                lg0 = lg[:1].masked_fill(~_mask(vs, z[:1], 0, L, z[:1], used[:1], track=False), -1e9)
                d = torch.softmax(lg0, -1)[0]
                ent = -(d * torch.log(d + 1e-12)).sum()
                top = d.topk(5).values
                kl = (d * (torch.log(d + 1e-12) - torch.log(self.prev_dist + 1e-12))).sum()
                self.stats.copy_(torch.stack([ent, top[0], top.sum(), d.std(unbiased=False), kl]))
                self.prev_dist.copy_(d)
            lg = lg.masked_fill(~_mask(vs, depth, si, L, icl, used), -1e9)
            gumbel = -torch.log(-torch.log(torch.rand_like(lg).clamp(min=1e-20)))
            a = (lg + gumbel).argmax(-1)
            self.inp[:, si + 1] = a
            depth, icl, used = _advance(vs, depth, icl, used, a)

    def sample(self):
        if self.g_sample is None:
            with torch.no_grad():
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._sample_body()
                torch.cuda.current_stream().wait_stream(s)
                self.g_sample = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g_sample):
                    self._sample_body()
        self.g_sample.replay()
        return self.inp[:, 1:]

    # ── update ──────────────────────────────────────────────────────────────
    def _update_body(self):
        e, vs, L = self.e, self.e.vs, self.L
        n = self.n_new
        seqs = self.seqs
        inp = torch.cat([torch.zeros((self.bs, 1), dtype=torch.long, device=self.dev), seqs[:, :L - 1]], 1)
        logits = forward_logits(e.model, inp, self.masks, last_only=False)          # [bs, L, V]
        z = torch.zeros(self.bs, dtype=torch.long, device=self.dev)
        depth, icl = z, z
        used = torch.zeros(self.bs, vs.V, dtype=torch.bool, device=self.dev)
        ms = []
        for si in range(L):
            ms.append(_mask(vs, depth, si, L, icl, used))
            depth, icl, used = _advance(vs, depth, icl, used, seqs[:, si])
        logp = torch.log_softmax(logits.masked_fill(~torch.stack(ms, 1), -1e9), -1)
        lp = logp.gather(2, seqs.unsqueeze(2)).squeeze(2)                           # [bs, L]
        ent = -(logp.exp() * logp).sum(-1)
        adv = self.adv
        loss = (-lp[:n] * adv[:n].unsqueeze(1)).mean(0).sum()
        if self.n_elite:
            loss = loss + (-lp[n:] * adv[n:].unsqueeze(1) * ModelConfig.ELITE_REWARD_SCALE).mean(0).sum()
            mean_ent = (ent[:n].mean() * n + ent[n:].mean() * self.n_elite) / self.bs
        else:
            mean_ent = ent[:n].mean()
        coeff = ModelConfig.ENTROPY_COEFF_MAX / (1.0 + mean_ent.detach()) ** ModelConfig.ENTROPY_COEFF_POWER
        loss = loss - coeff * mean_ent
        if e.ent_floor_grad and ModelConfig.ENTROPY_FLOOR:
            # experiment (I10): LAMBDA * (THRESH - H) when H < THRESH, with its gradient. The
            # reference adds the same amount as a constant, which changes nothing in the update.
            loss = loss + ModelConfig.ENTROPY_FLOOR_LAMBDA * torch.relu(ModelConfig.ENTROPY_FLOOR_THRESH - mean_ent)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(e.model.parameters(), max_norm=1.0, foreach=True)
        e.opt.step()
        if e.use_lord:
            e.lord_opt.step()
        self.ent.copy_(mean_ent.detach())

    def new_optimizer(self):
        """A fresh AdamW (lr 1e-3), as the reference creates on every restart. When the update
        graph exists its optimizer state is zeroed in place instead (step 0, zero moments: what a
        new AdamW starts from), so the graph stays valid and is not recorded again."""
        if self.g_update is not None and any(g.get("capturable") for g in self.e.opt.param_groups):
            with torch.no_grad():
                for st in self.e.opt.state.values():
                    for v in st.values():
                        if torch.is_tensor(v):
                            v.zero_()
            return
        self.e.opt = torch.optim.AdamW(self.e.model.parameters(), lr=1e-3, capturable=True)
        self.g_update = None

    def _capture_update(self):
        e = self.e
        if not any(g.get("capturable") for g in e.opt.param_groups):
            # e.g. after load_checkpoint into the reference-style optimizer: keep its moments
            old = e.opt.state_dict()
            e.opt = torch.optim.AdamW(e.model.parameters(), lr=1e-3, capturable=True)
            if old["state"]:
                for g in old["param_groups"]:
                    g["capturable"] = True
                e.opt.load_state_dict(old)
        model_state = {k: v.detach().clone() for k, v in e.model.state_dict().items()}
        opt_state = e.opt.state_dict()
        had_state = len(e.opt.state) > 0
        saved = [{k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                 for st in e.opt.state.values()] if had_state else None
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                e.opt.zero_grad(set_to_none=True)
                self._update_body()
        torch.cuda.current_stream().wait_stream(s)
        self.g_update = torch.cuda.CUDAGraph()
        e.opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.g_update):
            self._update_body()
        # undo the warm-up steps: same parameters and optimizer moments as before
        with torch.no_grad():
            for k, v in e.model.state_dict().items():
                v.copy_(model_state[k])
            if had_state:
                for st, old in zip(e.opt.state.values(), saved):
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            v.copy_(old[k])
            else:
                for st in e.opt.state.values():
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            v.zero_()
        del opt_state

    def update(self, seqs_all: torch.Tensor, adv: torch.Tensor):
        self.seqs.copy_(seqs_all)
        self.adv.copy_(adv)
        if self.g_update is None:
            self._capture_update()
        self.g_update.replay()
        return self.ent
