"""turbo's vectorised masks must equal ConstrainedSampler.valid_mask exactly.

    ..\\alphamaster\\.venv\\Scripts\\python.exe tests\\check_sampler_equiv.py

Random sampler states (step, stack depth, infection chain, informative features used), with
the original masks and with --block-gen's; VecSampler.mask, the graph version (graphs._mask)
and VecSampler.allows_many are compared with the reference on every token.
"""
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(os.environ["AMT_SRC"]).resolve() if os.environ.get("AMT_SRC") else HERE / "ref" / "src"))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from model_core.engine import ConstrainedSampler  # noqa: E402
from model_core.vm import StackVM  # noqa: E402
from model_core.vocab import FORMULA_VOCAB  # noqa: E402

NAMES = list(FORMULA_VOCAB.token_names)
OFF = FORMULA_VOCAB.operator_offset


def non_directional() -> set[str]:
    """run_core.NON_DIRECTIONAL, read from the file (importing run_core would put its src first)."""
    import ast
    src = (HERE.parent / "alphamaster" / "run_core.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "NON_DIRECTIONAL":
            return set(ast.literal_eval(node.value.args[0]))
    return set()


def make(block, l5=False):
    ConstrainedSampler.BANNED, ConstrainedSampler.INFORMATIVE, ConstrainedSampler.MIN_DISTINCT = frozenset(), None, 0
    if hasattr(ConstrainedSampler, "DIRECTIONAL"):
        ConstrainedSampler.DIRECTIONAL = None
    if block:
        banned = {i for i, n in enumerate(NAMES) if n in ("SCALE", "JUMP")} | {NAMES.index("WILLR_14")}
        ConstrainedSampler.BANNED = frozenset(banned)
        ConstrainedSampler.INFORMATIVE = frozenset(set(range(OFF)) - banned)
        ConstrainedSampler.MIN_DISTINCT = 2
        if l5:
            nd = non_directional()
            ConstrainedSampler.DIRECTIONAL = frozenset(i for i in ConstrainedSampler.INFORMATIVE if NAMES[i] not in nd)
    vm = StackVM()
    return ConstrainedSampler(FORMULA_VOCAB.size, OFF, vm.arity_map, vm.positive_only_ids)


def main():
    from turbo.graphs import _mask
    from turbo.sampler import VecSampler
    rng = random.Random(9)
    checked = 0
    configs = [(False, False), (True, False)] + ([(True, True)] if hasattr(ConstrainedSampler, "DIRECTIONAL") else [])
    for block, l5 in configs:
        s = make(block, l5)
        vs = VecSampler(s, torch.device("cpu"))
        for _ in range(3000):
            L = 8
            si = rng.randrange(L)
            depth = rng.randrange(0, 9)
            icl = rng.randrange(0, 5)
            inf = sorted(s.INFORMATIVE) if s.INFORMATIVE else []
            used = set(rng.sample(inf, rng.randrange(0, 4))) if inf else set()
            track = rng.random() < 0.8
            ref = s.valid_mask(depth, si, L, torch.device("cpu"), infected_chain_len=icl,
                               used=used if (track and block) else None)
            u = torch.zeros(1, s.vocab_size, dtype=torch.bool)
            for t in used:
                u[0, t] = True
            d = torch.tensor([depth])
            c = torch.tensor([icl])
            got = vs.mask(d, si, L, c, u, track=track)[0]
            got_g = _mask(vs, d, si, L, c, u, track=track)[0]
            assert torch.equal(ref, got), (block, si, depth, icl, used, track)
            assert torch.equal(ref, got_g), ("graph", block, si, depth, icl, used, track)
            checked += 1
        fmls = [[rng.randrange(s.vocab_size) for _ in range(8)] for _ in range(1500)]
        fmls += [[rng.randrange(OFF), rng.randrange(OFF), OFF + NAMES[OFF:].index("ADD")] + [OFF + NAMES[OFF:].index("NEG")] * 5
                 for _ in range(200)]
        got = vs.allows_many(fmls)
        for f, g in zip(fmls, got):
            assert s.allows(f) == g, (block, f)
        print(f"masks {'block-gen + L5' if l5 else 'block-gen' if block else 'original'}: 3000 random states x {s.vocab_size} tokens identical "
              f"(vectorised and graph versions); allows() identical on {len(fmls)} formulas "
              f"({sum(got)} allowed)")
    print("OK", checked)


if __name__ == "__main__":
    main()
