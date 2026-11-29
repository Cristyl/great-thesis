"""Write the run list of a grid, one run per line, for the Slurm job array.

Each line holds the Hydra overrides of one run with a fixed output folder, so
resubmitting the array skips complete runs.

    python scripts/slurm/make_grid.py --name grid1 --datasets credit_g in_vehicle_coupon
        --models qwen3_06b tinyllama --great-epochs 20 1 --methods zero_shot few_shot
        --baselines ctgan tvae copulagan
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(a) -> None:
    out_root = f"results/{a.name}"
    lines = []
    for dataset in a.datasets:
        base = f"dataset={dataset} n_seeds={a.n_seeds} training=cluster sampling=cluster"
        for model in a.models:
            for epochs in a.great_epochs:
                lines.append(f"{base} model={model} method=great training.epochs={epochs} "
                             f"hydra.run.dir={out_root}/{dataset}/{model}/great_{epochs}ep")
            for method in a.methods:
                lines.append(f"{base} model={model} method={method} "
                             f"hydra.run.dir={out_root}/{dataset}/{model}/{method}")
        for method in a.baselines:
            lines.append(f"{base} model=none method={method} "
                         f"hydra.run.dir={out_root}/{dataset}/none/{method}")
    grid = ROOT / out_root / "grid.txt"
    grid.parent.mkdir(parents=True, exist_ok=True)
    grid.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} runs -> {grid.relative_to(ROOT).as_posix()}  (sbatch --array=1-{len(lines)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Write the run list of a grid for the Slurm job array.")
    p.add_argument("--name", required=True, help="grid name: outputs go to results/<name>/")
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--great-epochs", nargs="*", type=int, default=[20])
    p.add_argument("--methods", nargs="*", default=[
        f"{base}{info}" for base in ("zero_shot", "few_shot") for info in ("", "_stats", "_context", "_both")])
    p.add_argument("--baselines", nargs="*", default=["ctgan", "tvae", "copulagan"])
    p.add_argument("--n-seeds", type=int, default=5)
    main(p.parse_args())
