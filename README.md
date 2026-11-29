# Extending GReaT to open-weight LLMs

Master's thesis code. [GReaT](https://github.com/tabularis-ai/be_great)
(Borisov et al., *Language Models are Realistic Tabular Data Generators*,
ICLR 2023) writes each table row as a sentence (`age is 39, job is ...`),
fine-tunes a causal language model on those sentences and samples new rows.
This repository runs GReaT with recent open-weight LLMs (Qwen 2.5/3, TinyLlama,
Llama 3.2, Gemma 3, Mistral, GPT-2) and compares them with classical
generators (CTGAN, TVAE, CopulaGAN) on the same data splits and metrics.

## Layout

| Path | What |
|---|---|
| `src/main.py`, `src/run.py` | entry point (Hydra) and the steps of one run, repeated for 5 seeds |
| `src/DataLoader.py` | CSV -> train / test (80/20), split per seed |
| `src/Generator.py` | training and sampling: methods `great`, `zero_shot`, `few_shot` (each prompt method also with a header of column statistics, dataset context or both), SDV baselines |
| `src/CorrectedGReaT.py`, `src/FewShotStart.py` | subclass of GReaT with the corrections (be_great itself is not modified) |
| `src/sdv_baseline.py` | CTGAN / TVAE / CopulaGAN, run in the SDV environment |
| `src/Evaluator.py` | ML utility, DCR, discriminator, MMD, correctness of categorical values |
| `conf/` | Hydra configuration (dataset, model, method, lora, training, sampling, evaluation) |
| `scripts/` | dataset download, result tables and DCR plots, re-evaluation, Slurm (`scripts/slurm/`) |
| `deliverables/` | results of the experiments run so far: tables (Markdown, CSV, Excel TSV) and DCR plots |

## Setup

```bash
conda env create -f environment.yml        # main environment (exact versions: requirements.lock.txt)
conda env create -f environment_sdv.yml    # SDV baselines (requirements_sdv.lock.txt)
conda activate great-thesis
python scripts/slurm/prefetch.py           # be_great at the pinned commit + model weights
# datasets: unzip great_thesis_datasets.zip in the project root,
# or rebuild them with: python scripts/download_datasets.py
```

be_great is used at commit `616b2e74b396fa1f9c7ab4412b9928eec849159a`, cloned
into `third_party/be_great` (not part of this repository).

## Running

```bash
python src/main.py dataset=credit_g model=qwen3_06b method=great
python src/main.py dataset=credit_g model=none method=ctgan          # baseline
python scripts/summarize_results.py results/<folder>                  # tables + DCR plots
```

On a Slurm cluster: see [scripts/slurm/README.md](scripts/slurm/README.md).
