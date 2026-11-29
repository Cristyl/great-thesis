"""Collect the runs of a results folder into tables and DCR figures.

Writes in the folder: results_table.md / .csv (mean ± std over the seeds),
results_excel.tsv (tab-separated, decimal comma, for Excel) and one
dcr_<dataset>.png per dataset (one panel per model and method, seeds pooled,
real test rows as benchmark).

Runs made before the 80/20 split used holdout rows as the reference: their
discriminator, MMD and DCR references are shown in the "test" columns, and
their ML utility trained on the holdout is not shown.

    python scripts/summarize_results.py results/multirun/dryrun_1seed
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

# Columns of summary.csv in the tables, with their short header.
COLUMNS = {
    "synthetic_rows": "rows",
    "ml_logistic_regression_synthetic": "ML LR",
    "ml_decision_tree_synthetic": "ML DT",
    "ml_random_forest_synthetic": "ML RF",
    # The same models trained on the real training rows.
    "ml_logistic_regression_train": "ML LR train",
    "ml_decision_tree_train": "ML DT train",
    "ml_random_forest_train": "ML RF train",
    # References from real test rows the generator never saw.
    "discriminator_synthetic": "discr.",
    "discriminator_test": "discr. test",
    "mmd2_synthetic": "MMD²",
    "mmd2_test": "MMD² test",
    "dcr_mean_synthetic": "DCR",
    "dcr_mean_test": "DCR test",
    "dcr_exact_copies": "copies",
    "invalid_categorical_share": "invalid cat.",
    "epochs_done": "epochs done",
    "fit_seconds": "fit s",
    "sample_seconds": "sample s",
}


def runs(root: Path):
    """Every run under root: its folder, dataset, model and method label."""
    for summary in sorted(root.rglob("summary.csv")):
        folder = summary.parent
        cfg = OmegaConf.load(folder / ".hydra" / "config.yaml")
        report = json.loads(next(folder.glob("seed*/generation.json")).read_text(encoding="utf-8"))
        method = str(cfg.method.name)
        label = f"great {report.get('epochs')} ep" if method == "great" else method
        yield folder, str(cfg.dataset.name), str(cfg.model.name), label, report


def main(root: Path) -> None:
    rows, numbers, dcr = [], [], {}
    for folder, dataset, model, label, report in runs(root):
        table = pd.read_csv(folder / "summary.csv", index_col=0)
        # Runs before the 80/20 split: holdout reference -> test columns.
        table = table.rename(columns={f"{m}_holdout": f"{m}_test"
                                      for m in ("discriminator", "mmd2", "dcr_mean")})
        # Older runs have no epochs_done: they always did all their epochs.
        if "epochs_done" not in table.columns:
            table["epochs_done"] = report.get("epochs")
            table.loc["std", "epochs_done"] = float("nan")
        mean, std = table.loc["mean"], table.loc["std"]
        row = {"dataset": dataset, "model": model, "method": label}
        # Plain numbers for Excel (std only with more than one seed).
        number = dict(row)
        for col, header in COLUMNS.items():
            m = mean.get(col) if col in table.columns else None
            number[header] = float(m) if pd.notna(m) else None
            if col in table.columns and pd.notna(std.get(col)):
                number[f"{header} std"] = float(std[col])
        numbers.append(number)
        for col, header in COLUMNS.items():
            if col in table.columns and pd.notna(mean.get(col)):
                m, s = float(mean[col]), float(std[col])
                whole = header in ("rows", "copies", "fit s", "sample s") or abs(m) >= 100
                fmt = ".0f" if whole else ".3f"
                row[header] = f"{m:{fmt}}" if pd.isna(s) else f"{m:{fmt}} ± {s:{fmt}}"
            else:
                row[header] = "–"
        rows.append(row)
        parts = [pd.read_csv(f) for f in folder.glob("seed*/dcr_distances.csv")]
        if parts:
            d = pd.concat(parts)
            reference = d[d.source.isin(["test", "holdout"])].dcr.to_numpy()
            dcr.setdefault(dataset, {"reference": reference, "panels": {}})
            dcr[dataset]["panels"][f"{model} · {label}"] = d[d.source == "synthetic"].dcr.to_numpy()

    out = pd.DataFrame(rows).sort_values(["dataset", "model", "method"])
    out.to_csv(root / "results_table.csv", index=False)
    markdown = _markdown(out)
    (root / "results_table.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    # utf-8-sig so that Excel reads "²" correctly.
    excel = pd.DataFrame(numbers).sort_values(["dataset", "model", "method"])
    excel.to_csv(root / "results_excel.tsv", sep="\t", decimal=",", index=False,
                 encoding="utf-8-sig", float_format="%.4f")
    print(f"Excel table: {root / 'results_excel.tsv'}")
    for dataset, d in dcr.items():
        print(f"DCR figure: {_dcr_figure(root, dataset, d)}")


def _markdown(df: pd.DataFrame) -> str:
    """A Markdown table (pandas' to_markdown would need the extra package tabulate)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _dcr_figure(root: Path, dataset: str, d: dict) -> Path:
    """Real-data benchmark first, then one panel per (model, method); same bins and axes."""
    panels = {"Real data (test): benchmark": d["reference"], **d["panels"]}
    # Axis up to the 99.5th percentile; the rows beyond it go into the last bar.
    top = float(np.quantile(np.concatenate([v for v in panels.values() if len(v)]), 0.995))
    bins = np.arange(0, top + 0.5, 0.25)
    panels = {t: np.minimum(v, bins[-1] - 1e-9) for t, v in panels.items()}
    n_cols = 3
    n_rows = int(np.ceil(len(panels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (title, v) in zip(axes.flat, panels.items()):
        benchmark = title.startswith("Real")
        if len(v):
            counts, _ = np.histogram(v, bins=bins)
            assert counts.sum() == len(v)
            ax.bar(bins[:-1], 100 * counts / len(v), width=0.21, align="edge",
                   color="#8a8a85" if benchmark else "#2a78d6")
        ax.set_title(f"{title} ({len(v)} rows)", loc="left", fontsize=9,
                     fontweight="bold" if benchmark else "normal")
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of rows (%)")
    for ax in axes[-1, :]:
        ax.set_xlabel("DCR (distance to closest train row)")
    fig.suptitle(f"{dataset}: DCR distribution, all seeds pooled "
                 "(the closer a shape is to the real data's, the better)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / n_rows))
    path = root / f"dcr_{dataset}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main(Path(sys.argv[1]))
