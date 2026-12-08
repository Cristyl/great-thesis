"""Prepare on the login node (it has internet) everything the offline compute nodes need.

1. be_great at the pinned commit            -> third_party/be_great
2. weights and tokenizer of every model     -> $HF_HOME (about 33 GB for all ten)
3. offline check, as a job would run it (HF_HUB_OFFLINE=1): every model found in
   the cache with config, tokenizer and weights; every dataset CSV present with
   its SHA-256; be_great at the right commit; the SDV environment present.
   Exit code 1 if anything is missing.

    conda activate great-thesis
    export HF_TOKEN=hf_...      # an account that accepted the Llama 3.2 and Gemma 3 licences
    python scripts/slurm/prefetch.py                    # everything
    python scripts/slurm/prefetch.py qwen3_06b gpt2     # only these models
    python scripts/slurm/prefetch.py --check            # only the offline check

HF_HOME: if it is not set, $WORK/hf_home, the same default as run_grid.sbatch.
The jobs must read the folder this script writes, so pass the same HF_HOME to
sbatch if you change it. The script prints the sbatch command to use.
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Before huggingface_hub is imported: it reads HF_HOME once, at import time.
if "HF_HOME" not in os.environ and "WORK" in os.environ:
    os.environ["HF_HOME"] = str(Path(os.environ["WORK"]) / "hf_home")
sys.path.insert(0, str(ROOT / "src"))

from omegaconf import OmegaConf  # noqa: E402

BE_GREAT_URL = "https://github.com/tabularis-ai/be_great"
BE_GREAT_COMMIT = "616b2e74b396fa1f9c7ab4412b9928eec849159a"
BE_GREAT = ROOT / "third_party" / "be_great"


def model_configs(names: list[str]) -> list:
    configs = [OmegaConf.load(p) for p in sorted((ROOT / "conf" / "model").glob("*.yaml"))]
    configs = [c for c in configs if "repo" in c and (not names or c.name in names)]
    unknown = set(names) - {c.name for c in configs}
    if unknown:
        sys.exit(f"unknown models: {sorted(unknown)} (see conf/model/)")
    return configs


def be_great() -> None:
    if not BE_GREAT.exists():
        subprocess.run(["git", "clone", BE_GREAT_URL, str(BE_GREAT)], check=True)
    subprocess.run(["git", "-C", str(BE_GREAT), "checkout", "--quiet", BE_GREAT_COMMIT], check=True)
    print(f"be_great @ {BE_GREAT_COMMIT[:10]} -> {BE_GREAT}")


def download(configs) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    # Imported here: Generator imports be_great, cloned just before.
    from Generator import FILES_BY_FORMAT
    for c in configs:
        try:
            local = snapshot_download(repo_id=c.repo, revision=c.revision,
                                      allow_patterns=FILES_BY_FORMAT[c.weights],
                                      ignore_patterns=list(c.get("ignore_files", None) or []) or None)
        except GatedRepoError:
            sys.exit(f"{c.name}: {c.repo} is gated. Accept its licence on huggingface.co with the "
                     f"account of HF_TOKEN, then run this script again.")
        print(f"{c.name:12} {c.repo} @ {c.revision[:10]} -> {local}")


def check(configs) -> bool:
    """What a compute node will find, with the network switched off (HF_HUB_OFFLINE=1)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    from Generator import FILES_BY_FORMAT
    ok = True

    def report(good: bool, what: str) -> None:
        nonlocal ok
        ok &= good
        print(f"  [{'ok' if good else 'MISSING'}] {what}")

    print(f"offline check, HF_HOME = {os.environ.get('HF_HOME', '(default ~/.cache/huggingface)')}")
    head = subprocess.run(["git", "-C", str(BE_GREAT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip() if BE_GREAT.exists() else ""
    report(head == BE_GREAT_COMMIT, f"be_great at {BE_GREAT_COMMIT[:10]} ({head[:10] or 'not cloned'})")
    for c in configs:
        try:
            local = Path(snapshot_download(repo_id=c.repo, revision=c.revision,
                                           allow_patterns=FILES_BY_FORMAT[c.weights],
                                           ignore_patterns=list(c.get("ignore_files", None) or []) or None))
            AutoConfig.from_pretrained(local)
            AutoTokenizer.from_pretrained(local)
            weights = list(local.glob(f"*.{c.weights}"))
            report(bool(weights), f"model {c.name}: config, tokenizer, {len(weights)} weight file(s)")
        except Exception as e:  # noqa: BLE001 - any failure means the job would fail too
            report(False, f"model {c.name}: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
    for p in sorted((ROOT / "conf" / "dataset").glob("*.yaml")):
        d = OmegaConf.load(p)
        csv = ROOT / d.path
        good = csv.exists() and hashlib.sha256(csv.read_bytes()).hexdigest() == d.sha256
        report(good, f"dataset {d.name}: {d.path}" + ("" if csv.exists() else " (unzip great_thesis_datasets.zip)"))
    # Where run_grid.sbatch (conda env next to this one) or Generator (.venv_sdv) look for it.
    candidates = [os.environ.get("SDV_PYTHON"),
                  str(Path(sys.prefix).parent / "great-thesis-sdv" / "bin" / "python"),
                  str(ROOT / ".venv_sdv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))]
    sdv = next((p for p in candidates if p and Path(p).exists()), None)
    report(sdv is not None, f"SDV environment: {sdv or 'conda env great-thesis-sdv not found'}")
    return ok


def sbatch_hint() -> None:
    conda_exe = os.environ.get("CONDA_EXE")
    conda_root = str(Path(conda_exe).parents[1]) if conda_exe else "<Miniconda folder>"
    hf_home = os.environ.get("HF_HOME", "<HF_HOME>")
    print("\nNext (from the project root):\n"
          "  python scripts/slurm/make_grid.py --name grid1 ...   # see scripts/slurm/README.md\n"
          f"  sbatch --account=<PROJECT> --array=1-<N>%8 --export=ALL,GRID=results/grid1/grid.txt,"
          f"CONDA_ROOT={conda_root},HF_HOME={hf_home} scripts/slurm/run_grid.sbatch")


if __name__ == "__main__":
    args = sys.argv[1:]
    only_check = "--check" in args
    configs = model_configs([a for a in args if a != "--check"])
    if not only_check:
        be_great()
        download(configs)
    # The check runs in a new process: HF_HUB_OFFLINE is read when huggingface_hub is imported.
    if not only_check:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
        code = subprocess.run([sys.executable, __file__, "--check", *[c.name for c in configs]], env=env).returncode
        sys.exit(code)
    sys.path.insert(0, str(BE_GREAT))
    good = check(configs)
    if good:
        sbatch_hint()
    else:
        print("\nSomething the jobs need is missing: fix it on the login node before submitting.")
    sys.exit(0 if good else 1)
