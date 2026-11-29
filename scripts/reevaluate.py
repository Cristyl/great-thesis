"""Recompute the metrics of finished runs from their saved synthetic rows.

Rebuilds each run's split from its saved configuration, runs the current
Evaluator and rewrites metrics.json, the DCR files and summary.csv.

    python scripts/reevaluate.py results/multirun/dryrun_1seed/credit_g/none/tvae/1
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from DataLoader import DataLoader  # noqa: E402
from Evaluator import Evaluator  # noqa: E402
from run import generation_summary  # noqa: E402


def reevaluate(folder: Path) -> None:
    cfg = OmegaConf.load(folder / ".hydra" / "config.yaml")
    if "holdout_fraction" in cfg.data:
        # The current DataLoader cannot rebuild the old train / validation / test / holdout split.
        raise ValueError(f"{folder}: run made with the old four-way split, cannot be re-evaluated")
    rows = []
    for seed_dir in sorted(folder.glob("seed*")):
        seed = int(seed_dir.name.removeprefix("seed"))
        data = DataLoader(cfg.dataset, cfg.data, cfg.training.n_rows, seed).load()
        synthetic = pd.read_csv(seed_dir / "synthetic.csv", keep_default_na=False,
                                dtype={c: str for c in data.categorical_columns})
        metrics = Evaluator(cfg.evaluation, seed, seed_dir).evaluate(data, synthetic)
        (seed_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        report = json.loads((seed_dir / "generation.json").read_text(encoding="utf-8"))
        rows.append({"seed": seed, **generation_summary(report), **Evaluator.summary(metrics)})
    table = pd.DataFrame(rows).set_index("seed")
    numeric = table.select_dtypes("number")
    table.loc["mean"] = numeric.mean()
    table.loc["std"] = numeric.std()
    table.to_csv(folder / "summary.csv")
    print(f"re-evaluated: {folder}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        reevaluate(Path(path))
