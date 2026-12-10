"""Turn a training parquet into a .pt bundle the experiment can load without pyarrow.

Run with AlphaMaster's own venv (it has pyarrow and loguru):

    ..\\alphamaster\\.venv\\Scripts\\python.exe bench\\prep_data.py EURUSD_H1 EURUSD_M1

Reads alphamaster\\work\\<NAME>.parquet (read-only), copies it into work\\, and writes
work\\<NAME>.pt with the exact feat_tensor / target_ret the reference engine trains on, plus
the vocabulary and the features that never move (the --block-gen / --logic-screen input).
No AH (owner) features: those are private and not needed to measure speed.
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "ref" / "src"))
SRC = HERE.parent / "alphamaster" / "work"
WORK = HERE / "work"

import torch  # noqa: E402
from data_pipeline.parquet_manager import ParquetDataManager  # noqa: E402
from model_core.vocab import FORMULA_VOCAB  # noqa: E402
from model_core.ops import OPS_CONFIG  # noqa: E402


def main(names):
    WORK.mkdir(exist_ok=True)
    for name in names:
        src_name, _, name = name.partition("=") if "=" in name else (name, "", name)
        dst = WORK / f"{name}.parquet"        # SRC=DST renames (a .full file needs a SYMBOL_TF name)
        shutil.copyfile(SRC / f"{src_name}.parquet", dst)
        m = ParquetDataManager(dst)
        m.load()
        feat = m.feat_tensor.contiguous()
        names_ = list(FORMULA_VOCAB.token_names)
        nf = FORMULA_VOCAB.feature_count
        constant = [names_[i] for i in range(nf) if float(feat[0, i, 500:].std()) < 1e-6]
        bundle = {
            "name": name, "feat": feat, "target_ret": m.target_ret.contiguous(),
            "time": m.raw_dict["time"].clone(), "token_names": names_, "feature_count": nf,
            "ops": [(n, a) for n, _, a in OPS_CONFIG], "constant": constant,
        }
        torch.save(bundle, WORK / f"{name}.pt")
        print(name, tuple(feat.shape), feat.dtype, "constant:", constant)


if __name__ == "__main__":
    main(sys.argv[1:])
