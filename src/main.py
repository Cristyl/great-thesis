"""Entry point: Hydra builds the configuration from conf/ and hands it to run().

    python src/main.py dataset=credit_g model=tinyllama method=great
    python src/main.py -m dataset=credit_g model=gpt2,tinyllama method=great,few_shot
"""
import hydra
from omegaconf import DictConfig

from run import run


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    return run(cfg)


if __name__ == "__main__":
    main()
