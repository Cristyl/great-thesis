"""Reads one dataset from CSV and splits it into train / test (80/20 by default)."""
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]

# Columns that only number the rows (id, index, a saved pandas index "Unnamed: 0").
INDEX_COLUMN = re.compile(r"(?i)(id|index|unnamed:?\s*\d*)")


@dataclass
class DataSplit:
    train: pd.DataFrame       # rows the generator learns from
    test: pd.DataFrame        # unseen real rows: score the ML utility, reference of the other metrics
    target: str               # always the last column
    task: str                 # "classification" or "regression"
    numeric_columns: list[str]
    categorical_columns: list[str]
    name: str = ""            # dataset name and description, for the prompt context
    description: str = ""


class DataLoader:
    def __init__(self, dataset_cfg: DictConfig, data_cfg: DictConfig, n_train_rows: int | None,
                 seed: int):
        self.dataset = dataset_cfg
        self.data = data_cfg
        self.n_train_rows = n_train_rows   # None = the whole train set
        self.seed = int(seed)

    def load(self) -> DataSplit:
        df = self._read()
        df = self._drop_index_columns(df)
        numeric, categorical = self._column_types(df)
        df = self._cast(df, numeric, categorical)
        # GReaT starts every generated row from the last column.
        target = self.dataset.target
        df = df[[c for c in df.columns if c != target] + [target]]
        numeric = [c for c in df.columns if c in numeric]
        categorical = [c for c in df.columns if c in categorical]
        parts = self._split(df)
        train, test = self._fill_missing(parts, numeric, categorical)
        train = self._sample_train(train)
        log.info("Dataset %s: train %d, test %d rows; %d numeric, %d categorical columns",
                 self.dataset.name, len(train), len(test), len(numeric), len(categorical))
        return DataSplit(train, test, target, self.dataset.task, numeric, categorical,
                         name=str(self.dataset.name),
                         description=str(self.dataset.get("description", None) or ""))

    def _read(self) -> pd.DataFrame:
        path = ROOT / self.dataset.path
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/download_datasets.py first")
        expected = self.dataset.get("sha256")
        if expected:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"{path}: sha256 {actual} differs from the configured {expected}")
        df = pd.read_csv(path)
        if self.dataset.target not in df.columns:
            raise KeyError(f"target {self.dataset.target!r} not in {list(df.columns)}")
        return df

    def _drop_index_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        listed = list(self.dataset.get("drop_columns", None) or [])
        drop = [c for c in df.columns
                if (INDEX_COLUMN.fullmatch(str(c)) or c in listed) and c != self.dataset.target]
        if drop:
            log.info("Dropping index columns: %s", drop)
        return df.drop(columns=drop)

    def _column_types(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        # Priority: categorical_columns in the config > OpenML metadata > pandas dtype.
        forced = set(self.dataset.get("categorical_columns", None) or [])
        meta_path = (ROOT / self.dataset.path).with_name(f"{self.dataset.name}.columns.json")
        meta = (json.loads(meta_path.read_text(encoding="utf-8"))["column_types"]
                if meta_path.exists() else {})
        numeric, categorical = [], []
        for c in df.columns:
            if c in forced:
                kind = "categorical"
            elif c in meta:
                kind = meta[c]
            else:
                kind = "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical"
            if c == self.dataset.target and self.dataset.task == "classification":
                kind = "categorical"
            (numeric if kind == "numeric" else categorical).append(c)
        return numeric, categorical

    @staticmethod
    def _cast(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
        df = df.copy()
        for c in numeric:
            df[c] = pd.to_numeric(df[c], errors="raise")
        for c in categorical:
            s = df[c]
            # Integer codes read as floats because of missing values: "3", not "3.0".
            if pd.api.types.is_float_dtype(s) and (s.dropna() % 1 == 0).all():
                s = s.astype("Int64")
            # Missing values stay None (never the string "nan"); filled after the split.
            df[c] = s.map(lambda v: _strip_quotes(str(v)) if pd.notna(v) else None)
        return df

    def _split(self, df: pd.DataFrame):
        """Stratified train / test split; test_fraction is a share of the whole dataset."""
        target = self.dataset.target
        classification = self.dataset.task == "classification"
        train, test = train_test_split(df, test_size=float(self.data.test_fraction),
                                       random_state=self.seed,
                                       stratify=df[target] if classification else None)
        # A non-default index would become a column of GReaT's training text.
        return [part.reset_index(drop=True) for part in (train, test)]

    def _fill_missing(self, parts, numeric, categorical):
        """Missing categorical values become a category of their own; missing numbers stay NaN."""
        placeholder = str(self.data.missing_placeholder)
        filled = []
        for name, part in zip(("train", "test"), parts):
            part = part.copy()
            n_cat = int(part[categorical].isna().sum().sum())
            n_num = int(part[numeric].isna().sum().sum())
            part[categorical] = part[categorical].fillna(placeholder)
            filled.append(part)
            if n_cat or n_num:
                log.info("Missing values in %s (%d rows): %d categorical -> %r, %d numeric kept as NaN",
                         name, len(part), n_cat, placeholder, n_num)
        return filled

    def _sample_train(self, train: pd.DataFrame) -> pd.DataFrame:
        n = self.n_train_rows
        if n is None or n >= len(train):
            return train
        return train.sample(n=int(n), random_state=self.seed).reset_index(drop=True)


def _strip_quotes(value: str) -> str:
    """Remove the quotes OpenML's ARFF format puts around some values: 'Coffee House' -> Coffee House."""
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1]
    return value
