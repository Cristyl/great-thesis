#!/bin/bash
# scripts/slurm/run_grid.sbatch - one Slurm array task = one line of a grid file = one run.
#
# Submit from the project root (see scripts/slurm/README.md):
#   sbatch --account=<PROJECT> --array=1-<N>%<K> \
#          --export=ALL,GRID=results/grid1/grid.txt scripts/slurm/run_grid.sbatch
# <N> = lines of the grid file, <K> = how many runs at the same time.
# Resubmitting the same command is safe: complete runs are skipped (src/run.py).
#
# Defaults for Cineca Leonardo Booster (to be checked against the project's
# allocation): one A100 64 GB, 8 CPU cores, 24 h, partition boost_usr_prod.
#SBATCH --job-name=great-grid
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.out

set -euo pipefail

# The run of this task: line number SLURM_ARRAY_TASK_ID of the grid file.
: "${GRID:?set GRID to a grid file, e.g. --export=ALL,GRID=results/grid1/grid.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$GRID")
echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date '+%F %T'): $LINE"

# Conda environments (environment.yml, environment_sdv.yml). CONDA_ROOT can be
# overridden, e.g. --export=ALL,GRID=...,CONDA_ROOT=$WORK/miniconda3
CONDA_ROOT=${CONDA_ROOT:-$HOME/miniconda3}
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate great-thesis
# Python of the SDV environment, used by src/Generator.py for the baselines.
export SDV_PYTHON=${SDV_PYTHON:-$CONDA_ROOT/envs/great-thesis-sdv/bin/python}

# Compute nodes have no internet: models are read from the cache filled on the
# login node by scripts/slurm/prefetch.py. HF_HOME must be the same folder.
export HF_HOME=${HF_HOME:-$WORK/hf_home}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONIOENCODING=utf-8
# CPU threads for the metrics (random forests) = the cores Slurm gave us.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# $LINE unquoted on purpose: it holds several Hydra overrides.
python src/main.py $LINE
echo "task ${SLURM_ARRAY_TASK_ID} done at $(date '+%F %T')"
