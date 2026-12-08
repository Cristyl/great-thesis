# Running the experiments on a Slurm cluster (Cineca Leonardo)

One Slurm **array task = one run** = one (dataset, model, method), repeated
for every seed inside the run (`SEEDS` in `src/run.py`). Each run writes to a
fixed folder; a run whose `summary.csv` exists is skipped, so an interrupted
array can simply be submitted again.

Partition, account and limits below are the usual ones of Leonardo Booster
(A100 64 GB, 24 h per job): check them against the project's allocation.

## 1. Once, on the login node

```bash
# code
git clone <this repository> great-thesis && cd great-thesis

# datasets: unzip the archive so that data/<name>/<name>.csv exists
unzip great_thesis_datasets.zip            # creates data/...

# two conda environments (main + SDV baselines)
conda env create -f environment.yml        # -> great-thesis
conda env create -f environment_sdv.yml    # -> great-thesis-sdv
conda activate great-thesis

# Everything the offline compute nodes need: be_great at the pinned commit and
# the weights of the ten models (about 33 GB, of which 14.5 GB Mistral-7B) into
# $HF_HOME, which defaults to $WORK/hf_home like run_grid.sbatch.
export HF_TOKEN=hf_...                     # an account that accepted the Llama 3.2 and Gemma 3 licences
python scripts/slurm/prefetch.py

mkdir -p logs
```

`prefetch.py` ends with an **offline check** (network switched off, as on a
compute node): every model, dataset, be_great and the SDV environment must be
`[ok]`; it then prints the `sbatch` command with the right `CONDA_ROOT` and
`HF_HOME`. Run the check alone with `python scripts/slurm/prefetch.py --check`.
A job that does not find a model in the cache stops with a message pointing
here. If a download is interrupted, run the script again: it resumes.

`scripts/download_datasets.py` rebuilds `data/` from OpenML instead of the
zip (needs internet; the SHA-256 in `conf/dataset/*.yaml` must match).

## 2. A quick test (a few minutes)

```bash
python scripts/slurm/make_grid.py --name smoke --datasets credit_g \
    --models qwen3_06b --great-epochs 1 --methods --baselines ctgan --n-seeds 1
sbatch --account=<PROJECT> --array=1-2 --time=01:00:00 \
       --export=ALL,GRID=results/smoke/grid.txt scripts/slurm/run_grid.sbatch
```

## 3. A grid

```bash
python scripts/slurm/make_grid.py --name grid1 \
    --datasets credit_g in_vehicle_coupon steel_plates credit_card_default credit_g_coded \
    --models distilgpt2 gpt2 qwen25_05b qwen3_06b tinyllama llama32_1b gemma3_1b \
             qwen25_15b qwen3_17b mistral7b \
    --great-epochs 20 1 --baselines ctgan tvae copulagan
# --methods defaults to the 8 prompt methods: zero_shot and few_shot, each with no
# header and with _stats, _context, _both (see conf/method/).
# prints "515 runs -> results/grid1/grid.txt  (sbatch --array=1-515)"

sbatch --account=<PROJECT> --array=1-515%8 \
       --export=ALL,GRID=results/grid1/grid.txt scripts/slurm/run_grid.sbatch
```

`%8` = at most 8 runs at the same time. Logs: `logs/great-grid_<job>_<task>.out`.

## 4. Results

```bash
python scripts/summarize_results.py results/grid1
```

writes `results_table.md/.csv`, `results_excel.tsv` and one `dcr_<dataset>.png`
per dataset in `results/grid1/`.

## Settings used on the cluster

`training=cluster` and `sampling=cluster` (in every grid line):
whole train set, as many synthetic rows as training rows, 5 seeds,
training limit 20 h and sampling limit 3 h per seed, up to 95% of the GPU
memory. Everything else is the same configuration as the local runs.
