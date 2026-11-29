"""Scores synthetic rows against the real data of the same seed.

Five measures, each with a reference from real data:
  1. ML utility     logistic regression, decision tree, random forest trained
                    on the rows, scored on the real test rows
                    (reference: the same models trained on the training rows)
  2. DCR            distance of each row to its closest training row (+ histogram)
  3. discriminator  random forest telling training rows from the rows
  4. MMD            distance between the two distributions, all columns together
                    (2-4, reference: as many real test rows, never seen by the generator)
  5. correctness    categorical values never seen in the training rows
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import DictConfig  # noqa: E402
from scipy.stats import ks_2samp, wasserstein_distance  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

from DataLoader import DataSplit  # noqa: E402

log = logging.getLogger(__name__)

# A missing categorical value in the synthetic rows (the model wrote "None").
MISSING = "<NA>"

# Grid search of the discriminator: the same grid as be_great's DiscriminatorMetric.
GRID = {
    "n_estimators": [100],
    "max_features": ["sqrt"],
    "max_depth": [10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [2, 3, 4],
    "bootstrap": [True, False],
}


class Evaluator:
    def __init__(self, evaluation_cfg: DictConfig, seed: int, output_dir: Path):
        self.cfg = evaluation_cfg
        self.seed = int(seed)
        self.output_dir = Path(output_dir)

    def evaluate(self, data: DataSplit, synthetic: pd.DataFrame) -> dict:
        self.data = data
        self.enc = _Encoding(data.train, data.numeric_columns, data.categorical_columns)
        synthetic = self.enc.clean(synthetic.reset_index(drop=True))
        n = len(synthetic)
        results = {"synthetic_rows": n,
                   "correctness": self._correctness(synthetic) if n else None}
        if n < int(self.cfg.min_rows):
            results["note"] = f"metrics 1-4 not computed: {n} synthetic rows (< min_rows)"
            log.info("Evaluate: %s", results["note"])
            return results

        # Reference of DCR, discriminator and MMD: as many test rows as synthetic rows
        # (all of them if fewer).
        reference = self.data.test.sample(n=min(n, len(self.data.test)), random_state=self.seed)
        reference = self.enc.clean(reference.reset_index(drop=True))
        results["reference_rows"] = len(reference)
        train = self.enc.clean(self.data.train)

        results["ml_utility"] = self._ml_utility(synthetic, train)
        results["dcr"] = self._dcr(synthetic, reference, train)
        results["discriminator"] = {name: self._discriminator(train, rows)
                                    for name, rows in (("synthetic", synthetic), ("test", reference))}
        results["mmd"] = {name: self._mmd(train, rows)
                          for name, rows in (("synthetic", synthetic), ("test", reference))}
        log.info("Evaluate: discriminator %.3f (test %.3f), MMD² %.4f (test %.4f), "
                 "invalid categorical values %.1f%%",
                 results["discriminator"]["synthetic"]["accuracy"],
                 results["discriminator"]["test"]["accuracy"],
                 results["mmd"]["synthetic"]["mmd2"], results["mmd"]["test"]["mmd2"],
                 100 * results["correctness"]["invalid_share"])
        return results

    @staticmethod
    def summary(results: dict) -> dict:
        """The main numbers of one seed as a flat row of summary.csv."""
        row = {"synthetic_rows": results["synthetic_rows"]}
        if results.get("correctness"):
            row["invalid_categorical_share"] = results["correctness"]["invalid_share"]
        if "ml_utility" in results:
            for model, scores in results["ml_utility"]["models"].items():
                for source in ("synthetic", "train"):
                    value = (scores.get(source) or {}).get(results["ml_utility"]["main_score"])
                    row[f"ml_{model}_{source}"] = value
            for source in ("synthetic", "test"):
                row[f"dcr_mean_{source}"] = results["dcr"][source]["mean"]
                row[f"discriminator_{source}"] = results["discriminator"][source]["accuracy"]
                row[f"mmd2_{source}"] = results["mmd"][source]["mmd2"]
            row["dcr_exact_copies"] = results["dcr"]["synthetic"]["exact_copies"]
        return row

    def _ml_utility(self, synthetic, train) -> dict:
        """Train each model on the synthetic and on the training rows; score it on the test rows.

        Classification: accuracy and F1 macro (main score); regression: R² and RMSE.
        """
        d = self.data
        classification = d.task == "classification"
        test = self.enc.clean(d.test)
        X_test, y_test = self._xy(test)
        models = {}
        for model in self.cfg.ml_utility.models:
            models[model] = {}
            for source, rows in (("synthetic", synthetic), ("train", train)):
                X, y = self._xy(rows)
                if classification and len(set(y)) < 2:
                    # One class only (collapsed generator): any model predicts that class.
                    pred = np.full(len(y_test), y[0])
                    models[model][source] = {
                        "accuracy": float(accuracy_score(y_test, pred)),
                        "f1_macro": float(f1_score(y_test, pred, average="macro")),
                        "training_rows": len(X), "single_class": True}
                    continue
                scores = []
                # Linear models are deterministic: one run; trees: one per metric seed.
                seeds = [0] if model == "logistic_regression" else list(self.cfg.metric_seeds)
                for s in seeds:
                    m = self._model(model, s, classification)
                    m.fit(X, y)
                    pred = m.predict(X_test)
                    if classification:
                        scores.append({"accuracy": accuracy_score(y_test, pred),
                                       "f1_macro": f1_score(y_test, pred, average="macro")})
                    else:
                        scores.append({"r2": r2_score(y_test, pred),
                                       "rmse": float(np.sqrt(mean_squared_error(y_test, pred)))})
                models[model][source] = {k: float(np.mean([sc[k] for sc in scores])) for k in scores[0]}
                models[model][source]["training_rows"] = len(X)
        return {"main_score": "f1_macro" if classification else "r2",
                "test_rows": len(test), "models": models}

    def _xy(self, rows):
        target = self.data.target
        if self.data.task == "regression":
            rows = rows[rows[target].notna()]
            y = rows[target].to_numpy(float)
        else:
            y = rows[target].astype(str).to_numpy()
        return self.enc.one_hot(rows, exclude=target), y

    def _model(self, name, seed, classification):
        cfg = self.cfg.ml_utility
        if name == "logistic_regression":
            return (LogisticRegression(max_iter=int(cfg.max_iter)) if classification
                    else LinearRegression())
        if name == "decision_tree":
            return (DecisionTreeClassifier(random_state=seed) if classification
                    else DecisionTreeRegressor(random_state=seed))
        if name == "random_forest":
            cls = RandomForestClassifier if classification else RandomForestRegressor
            return cls(n_estimators=int(cfg.n_trees), random_state=seed, n_jobs=-1)
        raise ValueError(f"unknown model {name!r}")

    def _dcr(self, synthetic, reference, train) -> dict:
        """Distance of each row to its closest training row, synthetic vs real test rows.

        L1 on the numeric columns scaled to [0, 1] plus the number of differing
        categorical columns; 0 = exact copy. Read against the test rows.
        """
        max_rows = int(self.cfg.dcr.max_rows)
        if len(synthetic) > max_rows:
            synthetic = synthetic.sample(n=max_rows, random_state=self.seed)
        values = {"synthetic": self._distances(synthetic, train),
                  "test": self._distances(reference, train)}
        out = {}
        for name, v in values.items():
            out[name] = {"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()),
                         "exact_copies": int((v == 0).sum()), "copy_share": float((v == 0).mean()),
                         "rows": len(v)}
        out["ks_statistic"] = float(ks_2samp(values["synthetic"], values["test"]).statistic)
        out["wasserstein"] = float(wasserstein_distance(values["synthetic"], values["test"]))
        out["plot"] = self._dcr_plot(values)
        # Per-row distances, for the comparison figure of scripts/summarize_results.py.
        pd.concat([pd.DataFrame({"source": name, "dcr": v}) for name, v in values.items()]) \
            .to_csv(self.output_dir / "dcr_distances.csv", index=False)
        return out

    def _distances(self, rows, train) -> np.ndarray:
        """Distance to the closest training row, computed in blocks of 64 rows.

        A missing number against a present one counts 1 (the largest scaled
        difference), two missing numbers count 0.
        """
        rn, rc = self.enc.scaled(train), train[self.enc.cat].to_numpy(str)
        sn, sc = self.enc.scaled(rows), rows[self.enc.cat].to_numpy(str)
        minima = np.empty(len(rows))
        for i in range(0, len(rows), 64):
            diff = np.abs(sn[i:i + 64, None, :] - rn[None, :, :])
            one_missing = np.isnan(sn[i:i + 64, None, :]) != np.isnan(rn[None, :, :])
            d = np.where(one_missing, 1.0, np.nan_to_num(diff)).sum(axis=2)
            d = d + (sc[i:i + 64, None, :] != rc[None, :, :]).sum(axis=2)
            minima[i:i + 64] = d.min(axis=1)
        return minima

    def _dcr_plot(self, values) -> str:
        """Histograms of the test and synthetic distances, side by side.

        The axis stops at the largest 99th percentile of the two sides: absurd
        generated numbers (e.g. 1e16) would otherwise ask for billions of bins.
        Larger distances are counted in the last bar; at most 100 bars, wider
        than bin_width when needed.
        """
        top = max(np.quantile(v, 0.99) for v in values.values())
        width = max(float(self.cfg.dcr.bin_width), top / 100)
        values = {name: np.minimum(v, top) for name, v in values.items()}
        bins = np.arange(0, top + 2 * width, width)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, sharex=True)
        styles = (("test", "Real data (test): benchmark", "#8a8a85"),
                  ("synthetic", "Synthetic", "#2a78d6"))
        for ax, (name, title, color) in zip(axes, styles):
            v = values[name]
            counts, _ = np.histogram(v, bins=bins)
            assert counts.sum() == len(v)
            ax.bar(bins[:-1], 100 * counts / len(v), width=width * 0.85, align="edge", color=color)
            ax.set_title(f"{title} ({len(v)} rows)", loc="left", fontsize=10)
            ax.set_xlabel("DCR (distance to closest train row)")
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("share of rows (%)")
        path = self.output_dir / "dcr_histogram.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path.name

    def _discriminator(self, train, rows) -> dict:
        """Accuracy of a random forest telling training rows (label 0) from `rows` (label 1).

        0.5 = indistinguishable. Balanced classes, grid search on the training
        part, mean of n_repeats forests on the held-out part.
        """
        cfg = self.cfg.discriminator
        n = min(len(train), len(rows))
        real = train.sample(n=n, random_state=self.seed).assign(label=0)
        other = rows.sample(n=n, random_state=self.seed + 1).assign(label=1)
        both = pd.concat([real, other], ignore_index=True)
        X = self.enc.ordinal(both)
        y = both["label"].to_numpy()
        # Stratified held-out part.
        rng = np.random.default_rng(self.seed)
        test = np.zeros(len(both), dtype=bool)
        for label in (0, 1):
            idx = np.flatnonzero(y == label)
            test[rng.choice(idx, size=int(round(len(idx) * float(cfg.test_fraction))), replace=False)] = True
        search = GridSearchCV(RandomForestClassifier(random_state=0), GRID, cv=int(cfg.cv_folds), n_jobs=-1)
        search.fit(X[~test], y[~test])
        scores = []
        for i in range(int(cfg.n_repeats)):
            clf = RandomForestClassifier(**search.best_params_, random_state=i * 42, n_jobs=-1)
            clf.fit(X[~test], y[~test])
            scores.append(accuracy_score(y[test], clf.predict(X[test])))
        return {"accuracy": float(np.mean(scores)), "rows_per_class": n,
                "best_params": search.best_params_}

    def _mmd(self, train, rows) -> dict:
        """Unbiased MMD² with a Gaussian kernel (median heuristic) and a permutation p-value."""
        cfg = self.cfg.mmd
        m = min(len(train), len(rows), int(cfg.max_rows))
        x = self.enc.one_hot(train.sample(n=m, random_state=self.seed))
        y = self.enc.one_hot(rows.sample(n=m, random_state=self.seed + 1))
        z = np.vstack([x, y])
        sq = np.sum(z ** 2, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0)
        sigma2 = float(np.median(d2[:m, :m][np.triu_indices(m, k=1)])) or 1.0
        k = np.exp(-d2 / (2 * sigma2))
        observed = _mmd2(k, np.r_[np.ones(m), np.zeros(m)].astype(bool))
        rng = np.random.default_rng(self.seed)
        n_perm = int(cfg.n_permutations)
        null = [_mmd2(k, rng.permutation(np.r_[np.ones(m), np.zeros(m)].astype(bool)))
                for _ in range(n_perm)]
        p = (1 + sum(v >= observed for v in null)) / (1 + n_perm)
        return {"mmd2": float(observed), "p_value": float(p), "sigma2": sigma2, "rows_per_side": m}

    def _correctness(self, synthetic) -> dict:
        """Categorical values not in the training rows (and whether other real rows have them);
        numeric values outside the training range."""
        d = self.data
        real_elsewhere = d.test
        n_max = int(self.cfg.correctness.max_listed_values)
        columns, invalid_cells, any_invalid = {}, 0, pd.Series(False, index=synthetic.index)
        for c in d.categorical_columns:
            known = set(d.train[c].astype(str))
            values = synthetic[c]
            missing = values == MISSING
            invalid = ~values.isin(known) & ~missing
            counts = values[invalid].value_counts()
            elsewhere = set(real_elsewhere[c].astype(str))
            columns[c] = {
                "invalid": int(invalid.sum()), "invalid_share": float(invalid.mean()),
                "missing": int(missing.sum()),
                "values": [{"value": v, "count": int(k), "in_other_real_rows": v in elsewhere}
                           for v, k in counts.head(n_max).items()],
            }
            invalid_cells += int(invalid.sum())
            any_invalid |= invalid
        numeric = {}
        for c in d.numeric_columns:
            low, high = d.train[c].min(), d.train[c].max()
            out = (synthetic[c] < low) | (synthetic[c] > high)
            numeric[c] = {"out_of_train_range": int(out.sum()), "share": float(out.mean())}
        n_cells = len(synthetic) * max(1, len(d.categorical_columns))
        return {"invalid_cells": invalid_cells, "invalid_share": invalid_cells / n_cells,
                "rows_with_invalid_value": int(any_invalid.sum()),
                "categorical": columns, "numeric_range": numeric}


class _Encoding:
    """How the columns become numbers for the metrics, learned on the training rows."""

    def __init__(self, train: pd.DataFrame, numeric: list[str], categorical: list[str]):
        self.num, self.cat = list(numeric), list(categorical)
        self.low = train[self.num].min()
        self.width = (train[self.num].max() - self.low).replace(0, 1.0)
        self.median = train[self.num].median()
        # A value never seen in training gets no one-hot column (all zeros).
        self.categories = {c: sorted(train[c].astype(str).unique()) for c in self.cat}

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Same types for real and synthetic rows: numbers as float, categories as text."""
        df = df.copy()
        for c in self.num:
            df[c] = pd.to_numeric(df[c]).astype(float)
        for c in self.cat:
            df[c] = df[c].astype(object).where(df[c].notna(), MISSING).astype(str)
        return df

    def scaled(self, df: pd.DataFrame) -> np.ndarray:
        """Numeric columns in [0, 1] (missing stay NaN)."""
        return ((df[self.num] - self.low) / self.width).to_numpy(float)

    def one_hot(self, df: pd.DataFrame, exclude: str | None = None) -> np.ndarray:
        """Numbers in [0, 1] (missing -> train median), one 0/1 column per known category."""
        num = [c for c in self.num if c != exclude]
        parts = [((df[num].fillna(self.median[num]) - self.low[num]) / self.width[num]).to_numpy(float)]
        for c in self.cat:
            if c != exclude:
                parts.append((df[c].to_numpy(str)[:, None] == np.array(self.categories[c])[None, :]).astype(float))
        return np.hstack(parts)

    def ordinal(self, df: pd.DataFrame) -> np.ndarray:
        """Numbers as they are, categories as their index (-1 if never seen in training)."""
        parts = [df[self.num].to_numpy(float)]
        for c in self.cat:
            index = {v: i for i, v in enumerate(self.categories[c])}
            parts.append(df[c].map(lambda v: index.get(v, -1)).to_numpy(float)[:, None])
        return np.hstack(parts)


def _mmd2(k: np.ndarray, is_x: np.ndarray) -> float:
    """Unbiased MMD² from the pooled kernel matrix and a mask "row belongs to x"."""
    a, b = is_x.astype(float), (~is_x).astype(float)
    m, n = a.sum(), b.sum()
    diag = np.diag(k)
    kxx = (a @ k @ a - a @ diag) / (m * (m - 1))
    kyy = (b @ k @ b - b @ diag) / (n * (n - 1))
    kxy = (a @ k @ b) / (m * n)
    return float(kxx + kyy - 2 * kxy)
