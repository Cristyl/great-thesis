"""Train one SDV baseline (CTGAN, TVAE, CopulaGAN) and sample rows.

Runs in the SDV environment (environment_sdv.yml), launched by src/Generator.py:

    python src/sdv_baseline.py --train t.csv --columns c.json --synthesizer ctgan \
        --epochs 200 --seed 42 --rows 550 --out s.csv --report r.json
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sdv.metadata import Metadata
from sdv.single_table import CopulaGANSynthesizer, CTGANSynthesizer, TVAESynthesizer

SYNTHESIZERS = {"ctgan": CTGANSynthesizer, "tvae": TVAESynthesizer, "copulagan": CopulaGANSynthesizer}

TABLE = "table"


def main(args):
    columns = json.loads(open(args.columns, encoding="utf-8").read())
    train = pd.read_csv(args.train, dtype={c: str for c in columns["categorical"]},
                        keep_default_na=False)
    # Use the DataLoader's column types instead of SDV's guesses.
    metadata = Metadata.detect_from_dataframes({TABLE: train})
    for c in columns["numeric"]:
        metadata.update_column(c, table_name=TABLE, sdtype="numerical")
    for c in columns["categorical"]:
        metadata.update_column(c, table_name=TABLE, sdtype="categorical")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # SDV defaults except the number of epochs; CPU (the GPU may be busy with an LLM).
    synthesizer = SYNTHESIZERS[args.synthesizer](metadata, epochs=args.epochs, enable_gpu=False)
    t0 = time.monotonic()
    synthesizer.fit({TABLE: train})
    fit_seconds = time.monotonic() - t0
    t0 = time.monotonic()
    rows = synthesizer.sample(num_rows=args.rows)
    if isinstance(rows, dict):
        rows = rows[TABLE]
    sample_seconds = time.monotonic() - t0
    rows.to_csv(args.out, index=False)

    import sdv
    report = {"synthesizer": args.synthesizer, "epochs": args.epochs, "seed": args.seed,
              "rows": len(rows), "fit_seconds": round(fit_seconds, 1),
              "sample_seconds": round(sample_seconds, 1),
              "versions": {"sdv": sdv.__version__, "torch": torch.__version__, "pandas": pd.__version__}}
    open(args.report, "w", encoding="utf-8").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train one SDV baseline and sample rows.")
    p.add_argument("--train", required=True)
    p.add_argument("--columns", required=True)
    p.add_argument("--synthesizer", required=True, choices=sorted(SYNTHESIZERS))
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--report", required=True)
    main(p.parse_args())
