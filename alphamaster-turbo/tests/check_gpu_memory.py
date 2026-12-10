"""GPU memory of the scorer's CUDA graphs, and that sharing one pool / scoring in chunks changes
no score (12-05: a 10 GB RTX 3080 slowed ~10x on 3-minute data as memory filled).

    python tests\\check_gpu_memory.py EURUSDFULL_M1 --bars 122900

1. Scores of U = 1..400 rows, through the graphs (shared pool, chunks above the largest bucket,
   with TURBO_SCORE_ROWS 192 and 48), equal the plain (no graph) computation exactly.
2. Memory reserved after all four buckets are captured: one pool per graph (the old way) against
   one shared pool, on --bars bars.
"""
import argparse
import gc
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))
import setup_ref as S  # noqa: E402
import torch  # noqa: E402


def folds_for(T):
    from model_core.engine import _build_walk_forward_folds
    return _build_walk_forward_folds(T, 4, gap=20)


def make(ret, rows_env):
    from turbo import fasteval
    os.environ["TURBO_SCORE_ROWS"] = str(rows_env)
    T = ret.shape[1]
    return fasteval.BatchScorer(ret, folds_for(T), 0.00004, 370000, "ftmo")


def old_score(self, res):
    """The scorer before 12-05 14:xx: a separate pool and input per bucket, no chunks."""
    U = res.shape[0]
    if U > self.buckets[-1]:
        return self._score(res)
    rows = next(b for b in self.buckets if b >= U)
    if rows not in self.graphs:
        g_in = torch.zeros((rows, res.shape[1]), dtype=res.dtype, device=res.device)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                self._score(g_in)
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_out = self._score(g_in)
        self.graphs[rows] = (g, g_in, g_out)
    g, g_in, g_out = self.graphs[rows]
    g_in[:U].copy_(res)
    if U < rows:
        g_in[U:].zero_()
    g.replay()
    return {k: v[:U] for k, v in g_out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--bars", type=int, default=0)
    a = ap.parse_args()
    from turbo.fasteval import normalize_rows
    b = S.load_bundle(a.name)
    ret = b["target_ret"]
    if a.bars:
        ret = ret[:, :a.bars]
    ret = ret.cuda()
    T = ret.shape[1]
    g = torch.Generator(device="cuda").manual_seed(0)
    print(f"bars {T}")

    # 1. equality
    for rows_env in (192, 48):
        sc = make(ret, rows_env)
        for U in (1, 5, 47, 48, 50, 100, 150, 192, 250, 400):
            x = torch.randn(U, T, device="cuda", generator=g).cumsum(1)
            res = normalize_rows(x)
            got = sc.score(res)
            ref = sc._score(res)
            for k in ref:
                assert torch.equal(got[k], ref[k]), (rows_env, U, k)
        # a second call on a different bucket must not change what an earlier call returned
        r1 = normalize_rows(torch.randn(40, T, device="cuda", generator=g).cumsum(1))
        r2 = normalize_rows(torch.randn(140, T, device="cuda", generator=g).cumsum(1))
        a1 = {k: v.clone() for k, v in sc.score(r1).items()}
        sc.score(r2)
        b1 = sc.score(r1)
        assert all(torch.equal(a1[k], b1[k]) for k in a1)
        print(f"TURBO_SCORE_ROWS={rows_env}: graph scores equal the plain computation (U 1..400, chunks, shared pool)")
        del sc
        gc.collect()
        torch.cuda.empty_cache()

    # 2. memory
    from turbo import fasteval
    for label, patch in (("one pool per graph (old)", True), ("shared pool (new)", False)):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_reserved()
        sc = make(ret, 192)
        if patch:
            sc.score = old_score.__get__(sc)
        for U in (40, 90, 140, 190):
            sc.score(normalize_rows(torch.randn(U, T, device="cuda", generator=g).cumsum(1)))
        torch.cuda.synchronize()
        print(f"{label}: reserved after 4 buckets {(torch.cuda.memory_reserved() - base) / 2**30:.2f} GB, "
              f"peak reserved {(torch.cuda.max_memory_reserved() - base) / 2**30:.2f} GB")
        del sc
        gc.collect()
        torch.cuda.empty_cache()
    for rows_env in (96, 48):
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_reserved()
        sc = make(ret, rows_env)
        for U in (40, 90, 140, 190):
            sc.score(normalize_rows(torch.randn(U, T, device="cuda", generator=g).cumsum(1)))
        torch.cuda.synchronize()
        print(f"shared pool, TURBO_SCORE_ROWS={rows_env}: reserved {(torch.cuda.memory_reserved() - base) / 2**30:.2f} GB, "
              f"peak {(torch.cuda.max_memory_reserved() - base) / 2**30:.2f} GB")
        del sc
        gc.collect()
        torch.cuda.empty_cache()
    print("OK")


if __name__ == "__main__":
    main()
