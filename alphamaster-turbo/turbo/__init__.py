"""AlphaMaster turbo: an experimental, much faster training step (local experiment only).

The reference code is ref/src (a copy of alphamaster/src), or slim/src when AMT_SRC points at it;
it must be importable as `model_core`, `config`, `strategy_manager`. See README.md.
"""
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
REF_SRC = Path(os.environ["AMT_SRC"]).resolve() if os.environ.get("AMT_SRC") else _HERE / "ref" / "src"
if str(REF_SRC) not in sys.path:
    sys.path.insert(0, str(REF_SRC))
