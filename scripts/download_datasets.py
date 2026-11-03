"""Download the datasets of conf/dataset/ from OpenML into data/<name>/<name>.csv.

Also writes data/<name>/<name>.columns.json with OpenML's column types and
prints the CSV's sha256, to be written in the dataset's yaml file.

    python scripts/download_datasets.py                    # all datasets
    python scripts/download_datasets.py credit_g           # only some
    python scripts/download_datasets.py --cache data/openml  # reuse a sklearn OpenML cache
"""
import argparse
import contextlib
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(names: list[str], cache_dir: str | None) -> None:
    configs = sorted((ROOT / "conf" / "dataset").glob("*.yaml"))
    configs = [c for c in configs if not names or c.stem in names]
    cache_ctx = (contextlib.nullcontext(str(ROOT / cache_dir)) if cache_dir
                 else tempfile.TemporaryDirectory())
    with cache_ctx as cache:
        for path in configs:
            cfg = OmegaConf.load(path)
            if "openml_id" not in cfg:
                print(f"{cfg.name}: no openml_id, skipped")
                continue
            # data_id pins one version of the dataset.
            frame = fetch_openml(data_id=int(cfg.openml_id), as_frame=True,
                                 parser="pandas", data_home=cache).frame
            out = ROOT / "data" / cfg.name / f"{cfg.name}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(out, index=False)
            # The CSV loses OpenML's types: numeric features are numbers, nominal ones category/text.
            columns = {c: "numeric" if pd.api.types.is_numeric_dtype(frame[c]) else "categorical"
                       for c in frame.columns}
            meta = {"source": "openml", "openml_id": int(cfg.openml_id), "column_types": columns}
            meta_path = out.with_name(f"{cfg.name}.columns.json")
            meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            n_cat = sum(t == "categorical" for t in columns.values())
            print(f"{cfg.name}: {len(frame)} rows x {frame.shape[1]} columns "
                  f"({len(columns) - n_cat} numeric, {n_cat} categorical per OpenML) -> "
                  f"{out.relative_to(ROOT).as_posix()}  sha256={sha256(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--cache", default=None)
    args = parser.parse_args()
    main(args.names, args.cache)
