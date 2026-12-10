"""ConstrainedSampler's masks for a whole batch in a handful of tensor operations.

The reference builds each formula's mask with a Python loop over the ~130-token vocabulary
(valid_mask), for every formula at every position: ~300,000 Python iterations a step. This
computes exactly the same boolean masks from lookup tables. tests/check_sampler_equiv.py
compares the two on random states.
"""
from __future__ import annotations

import torch

from . import REF_SRC  # noqa: F401


class VecSampler:
    def __init__(self, ref, device):
        V = ref.vocab_size
        self.ref = ref
        self.V = V
        self.device = device
        self.delta = torch.tensor([ref.delta[t] for t in range(V)], dtype=torch.long, device=device)
        self.banned = torch.zeros(V, dtype=torch.bool, device=device)
        for t in ref.BANNED:
            if 0 <= t < V:
                self.banned[t] = True
        directional = getattr(ref, "DIRECTIONAL", None)     # L5 (engine change of 12-05 11:44)
        self.track = ref.INFORMATIVE is not None and (ref.MIN_DISTINCT > 0 or directional is not None)
        self.min_distinct = int(ref.MIN_DISTINCT)
        self.directional = None
        if directional is not None:
            self.directional = torch.zeros(V, dtype=torch.bool, device=device)
            for t in directional:
                if 0 <= t < V:
                    self.directional[t] = True
        self.informative = torch.zeros(V, dtype=torch.bool, device=device)
        if ref.INFORMATIVE is not None:
            for t in ref.INFORMATIVE:
                if 0 <= t < V:
                    self.informative[t] = True
        self.prop = torch.zeros(V, dtype=torch.bool, device=device)
        self.pos_only = torch.zeros(V, dtype=torch.bool, device=device)
        self.restore = torch.zeros(V, dtype=torch.bool, device=device)
        for t in ref.infected_propagating_ids:
            self.prop[t] = True
        for t in ref.positive_only_ids:
            self.pos_only[t] = True
        for t in ref.sign_restore_ids:
            self.restore[t] = True
        self._allows: dict[tuple, bool] = {}

    # state ----------------------------------------------------------------
    def start(self, B):
        z = torch.zeros(B, dtype=torch.long, device=self.device)
        used = torch.zeros(B, self.V, dtype=torch.bool, device=self.device)
        return z.clone(), z.clone(), used      # depth, infected chain, used informative features

    def advance(self, depth, icl, used, tok):
        depth = depth + self.delta[tok]
        pos, res, prop = self.pos_only[tok], self.restore[tok], self.prop[tok]
        icl = torch.where(pos, icl + 1,
              torch.where(res, torch.zeros_like(icl),
              torch.where(prop, torch.where(icl > 0, icl + 1, torch.zeros_like(icl)), icl)))
        if self.track:
            used = used.clone()
            used[torch.arange(tok.shape[0], device=tok.device), tok] |= self.informative[tok]
        return depth, icl, used

    # masks ----------------------------------------------------------------
    def mask(self, depth, step_idx: int, total: int, icl, used, track: bool | None = None):
        """[B, V] bool, = ConstrainedSampler.valid_mask for each row."""
        track = self.track if track is None else (track and self.track)
        remaining = total - step_idx
        nd = depth.unsqueeze(1) + self.delta.unsqueeze(0)                       # [B, V]
        m = (nd >= 1) & ~self.banned
        if track:
            k = self._pushes_needed(used)
            need = torch.clamp(torch.div(nd + k, 2, rounding_mode="floor"), min=0)
            m &= ~((k > 0) & (remaining - 1 < k + need))
        m &= ~((nd - 2 * (remaining - 1) > 1) | (nd + (remaining - 1) < 1))
        ic = icl.unsqueeze(1)
        m &= ~((ic >= 2) & self.prop)
        m &= ~((ic >= 3) & (self.prop | self.pos_only))
        empty = ~m.any(1)
        if bool(empty.any()):
            fb = (nd >= 1) & ~self.banned
            m = torch.where(empty.unsqueeze(1), fb, m)
        return m

    def _pushes_needed(self, used):
        """[B, V]: inputs still to push after each token (ConstrainedSampler.valid_mask's k)."""
        distinct = used.sum(1, keepdim=True) + (self.informative.unsqueeze(0) & ~used).long()
        k = self.min_distinct - distinct
        if self.directional is not None:
            has_dir = (used & self.directional).any(1, keepdim=True)
            need_dir = (~has_dir & ~self.directional.unsqueeze(0)).long()
            k = torch.maximum(k, need_dir)
        return k

    @staticmethod
    def apply(logits, m):
        return logits.masked_fill(~m, -1e9)

    def replay_masks(self, seqs: torch.Tensor):
        """Masks at every position of given formulas [B, L] -> [B, L, V] (teacher forcing)."""
        B, L = seqs.shape
        depth, icl, used = self.start(B)
        out = []
        for si in range(L):
            out.append(self.mask(depth, si, L, icl, used))
            depth, icl, used = self.advance(depth, icl, used, seqs[:, si])
        return torch.stack(out, dim=1)

    # ConstrainedSampler.allows, memoised and batched ----------------------
    def allows_many(self, formulas: list[list[int]]) -> list[bool]:
        todo = [tuple(f) for f in formulas if tuple(f) not in self._allows]
        if todo:
            by_len: dict[int, list[tuple]] = {}
            for f in dict.fromkeys(todo):
                by_len.setdefault(len(f), []).append(f)
            for L, fs in by_len.items():
                seqs = torch.tensor(fs, dtype=torch.long, device=self.device)
                if L == 0:
                    for f in fs:
                        self._allows[f] = False
                    continue
                masks = self.replay_masks(seqs)                                  # [B, L, V]
                hit = masks.gather(2, seqs.unsqueeze(2)).squeeze(2).all(1)
                depth = self.delta[seqs].sum(1)
                ok = hit & (depth == 1)
                if self.track:
                    used = torch.zeros(len(fs), self.V, dtype=torch.bool, device=self.device)
                    used.scatter_(1, seqs, self.informative[seqs])
                    ok &= used.sum(1) >= self.min_distinct
                    if self.directional is not None:
                        ok &= (used & self.directional).any(1)
                for f, v in zip(fs, ok.tolist()):
                    self._allows[f] = bool(v)
        return [self._allows[tuple(f)] for f in formulas]

    def allows(self, tokens) -> bool:
        return self.allows_many([[int(t) for t in tokens]])[0]
