"""Download on the login node what the offline compute nodes need.

be_great at the pinned commit (third_party/be_great) and the weights of every
model in conf/model/ into $HF_HOME. Gated models need HF_TOKEN.

    export HF_HOME=$WORK/hf_home HF_TOKEN=hf_...
    python scripts/slurm/prefetch.py                # every model
    python scripts/slurm/prefetch.py qwen3_06b      # only some
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

BE_GREAT_URL = "https://github.com/tabularis-ai/be_great"
BE_GREAT_COMMIT = "616b2e74b396fa1f9c7ab4412b9928eec849159a"


def be_great() -> None:
    target = ROOT / "third_party" / "be_great"
    if not target.exists():
        subprocess.run(["git", "clone", BE_GREAT_URL, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", BE_GREAT_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    assert head == BE_GREAT_COMMIT, head
    print(f"be_great @ {head}")


def models(names: list[str]) -> None:
    # Imported here: Generator imports be_great, which be_great() has just cloned.
    from Generator import FILES_BY_FORMAT
    for path in sorted((ROOT / "conf" / "model").glob("*.yaml")):
        cfg = OmegaConf.load(path)
        if "repo" not in cfg or (names and cfg.name not in names):
            continue
        local = snapshot_download(repo_id=cfg.repo, revision=cfg.revision,
                                  allow_patterns=FILES_BY_FORMAT[cfg.weights],
                                  ignore_patterns=list(cfg.get("ignore_files", None) or []) or None)
        print(f"{cfg.name}: {cfg.repo} @ {cfg.revision[:10]} -> {local}")


if __name__ == "__main__":
    be_great()
    models(sys.argv[1:])
