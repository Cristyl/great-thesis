"""One experiment run: DataLoader -> Generator -> Evaluator, repeated for each seed."""
import json
import logging
from pathlib import Path

import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from DataLoader import DataLoader
from Generator import Generator
from Evaluator import Evaluator

log = logging.getLogger(__name__)

# Each seed fixes the data split, the training rows, the LoRA initialisation
# and the sampling. The same seed gives every model the same split.
SEEDS = [42, 43, 44, 45, 46]


def run(cfg: DictConfig):
    OmegaConf.resolve(cfg)
    OmegaConf.set_readonly(cfg, True)
    seeds = SEEDS[:int(cfg.n_seeds)]
    log.info("Run: dataset=%s model=%s method=%s seeds=%s",
             cfg.dataset.name, cfg.model.name, cfg.method.name, seeds)

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    # summary.csv is written last: if it exists the run is complete (resuming a grid).
    if (output_dir / "summary.csv").exists():
        log.info("Already complete, skipped: %s", output_dir)
        return

    summary = []
    for seed in seeds:
        seed_dir = output_dir / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        log.info("Seed %d -> %s", seed, seed_dir)

        data = DataLoader(cfg.dataset, cfg.data, cfg.training.n_rows, seed).load()

        generator = Generator(cfg.model, cfg.lora, cfg.training, cfg.sampling, cfg.method,
                              seed, seed_dir)
        try:
            generator.fit(data)
            n = cfg.sampling.n_synthetic
            synthetic = generator.sample(len(data.train) if n == "train" else int(n))
        finally:
            generator.close()
        synthetic.to_csv(seed_dir / "synthetic.csv", index=False)
        (seed_dir / "generation.json").write_text(json.dumps(generator.report, indent=1),
                                                  encoding="utf-8")

        metrics = Evaluator(cfg.evaluation, seed, seed_dir).evaluate(data, synthetic)
        (seed_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        summary.append({"seed": seed, **generation_summary(generator.report),
                        **Evaluator.summary(metrics)})

    table = pd.DataFrame(summary).set_index("seed")
    numeric = table.select_dtypes("number")
    table.loc["mean"] = numeric.mean()
    table.loc["std"] = numeric.std()
    table.to_csv(output_dir / "summary.csv")
    log.info("Summary of %d seeds -> %s", len(seeds), output_dir / "summary.csv")


def generation_summary(report: dict) -> dict:
    """The generation numbers that go into summary.csv."""
    return {"rows_requested": report.get("rows_requested"),
            "texts": report.get("texts"),
            "fit_seconds": report.get("fit_seconds"),
            "epochs_done": report.get("epochs_done", report.get("epochs")),
            "training_timed_out": report.get("training_timed_out"),
            "sample_seconds": report.get("sample_seconds"),
            "timed_out": report.get("timed_out")}
