"""Trains (or prompts) one LLM with GReaT and samples synthetic rows; also runs the SDV baselines.

Methods (conf/method/): `great` (LoRA fine-tuning), `zero_shot` (no training),
`few_shot` (no training, real rows in the prompt), each also with a prompt
header of statistics, context or both (`zero_shot_stats`, `few_shot_both`, ...),
and the SDV baselines `ctgan`, `tvae`, `copulagan`.
be_great is used unmodified through CorrectedGReaT.
"""
import gc
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# Windows does not allow the symlinks huggingface_hub creates; must be set before importing it.
if os.name == "nt":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from transformers import set_seed

# be_great is not installed with pip: use the pinned clone in third_party/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "be_great"))
from be_great.great_utils import _convert_text_to_tabular_data  # noqa: E402

from CorrectedGReaT import CorrectedGReaT  # noqa: E402
from DataLoader import DataSplit  # noqa: E402
from FewShotStart import prompt_header  # noqa: E402

log = logging.getLogger(__name__)

# LoRA on the four attention projections of every model, never on the MLP.
# GPT-2 also has a c_proj in its MLP, hence ".attn.".
ATTENTION_MODULES = {
    "gpt2": r".*\.attn\.(c_attn|c_proj)",
    "llama_like": r".*\.(q_proj|k_proj|v_proj|o_proj)",
}

FILES_BY_FORMAT = {
    "safetensors": ["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "*.tiktoken"],
    "bin": ["*.json", "*.bin", "*.model", "*.txt", "tokenizer*", "*.tiktoken"],
}

# GReaT's parser splits columns on "," and name/value on " is ": such text
# inside a value is replaced before training and restored after sampling.
UNSAFE_TEXT = {",": ";", " is ": " IS "}

# Values with a special meaning for be_great's parser and filters.
RESERVED_VALUES = {"None", "placeholder"}

N_EXAMPLES = 3   # generated texts copied into the report


class Generator:
    def __init__(self, model_cfg: DictConfig, lora_cfg: DictConfig, training_cfg: DictConfig,
                 sampling_cfg: DictConfig, method_cfg: DictConfig, seed: int, output_dir: Path):
        self.model_cfg = model_cfg
        self.lora_cfg = lora_cfg
        self.training_cfg = training_cfg     # epochs come from method_cfg, not from here
        self.sampling_cfg = sampling_cfg
        self.method_cfg = method_cfg
        self.seed = int(seed)
        self.output_dir = Path(output_dir)
        self.report: dict = {"method": str(method_cfg.name), "seed": self.seed}

        self.great = None              # CorrectedGReaT (tokenizer + model)
        self.train = None              # training rows with safe values
        self.target = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.restore = {}              # {column: {safe value: original value}}

    def fit(self, data: DataSplit) -> None:
        """Prepare the model and, if the method has epochs, fine-tune it on data.train."""
        epochs = int(self.method_cfg.epochs)
        n_examples = int(self.method_cfg.n_prompt_examples)

        set_seed(self.seed)

        if self.method_cfg.get("kind", "great") == "sdv":
            # Baselines: training and sampling both happen in _sample_sdv.
            self.target = data.target
            self.numeric_columns = list(data.numeric_columns)
            self.categorical_columns = list(data.categorical_columns)
            self.train = data.train.copy()
            self.restore = {}
            self.report.update(epochs=epochs, train_rows=len(self.train),
                               synthesizer=str(self.method_cfg.synthesizer))
            return

        model_path = self._download()

        if not data.train.index.equals(pd.RangeIndex(len(data.train))):
            raise ValueError("data.train must have a 0..n-1 index (reset_index)")
        self.target = data.target
        self.numeric_columns = list(data.numeric_columns)
        self.categorical_columns = list(data.categorical_columns)
        self.train = self._make_safe(data.train)

        if torch.cuda.is_available():
            # Fail with out-of-memory instead of spilling into (much slower) system memory.
            torch.cuda.set_per_process_memory_fraction(float(self.training_cfg.gpu_memory_fraction))
            torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        self.great = CorrectedGReaT(
            # be_great cannot take a revision: pass the local folder of the pinned checkpoint.
            llm=model_path,
            experiment_dir=str(self.output_dir / "trainer"),
            epochs=epochs,
            batch_size=int(self.model_cfg.batch_size),
            # With 0 epochs LoRA would change nothing: use the pretrained model as it is.
            efficient_finetuning="lora" if epochs > 0 else "",
            lora_config=self._lora_config(),
            # The keywords below go through GReaT to transformers' TrainingArguments.
            learning_rate=float(self.training_cfg.learning_rate),
            bf16=bool(self.training_cfg.bf16),
            logging_steps=int(self.training_cfg.logging_steps),
            save_strategy="no",
            # Without these the Trainer re-seeds itself with 42 for every run.
            seed=self.seed,
            data_seed=self.seed,
        )
        if epochs > 0:
            self.report["lora"] = self._check_lora()

        if epochs > 0:
            # random_conditional_col must go to fit(), not to the constructor;
            # otherwise the start column changes at every epoch.
            trainer, limit = self.great.fit_with_time_limit(
                self.training_cfg.get("timeout_seconds"), data=self.train,
                conditional_col=self.target, random_conditional_col=False)
            self.report.update(training_timed_out=limit.stopped, training_steps=limit.step,
                               epochs_done=round(limit.epoch, 2))
            if limit.stopped:
                log.warning("Training stopped by the time limit after %.2f of %d epochs",
                            limit.epoch, epochs)
            self.report["loss_history"] = [
                {"step": h["step"], "epoch": round(h["epoch"], 3), "loss": h["loss"]}
                for h in trainer.state.log_history if "loss" in h]
        else:
            # No training: only the metadata that fit() stores for sampling.
            self.great._update_column_information(self.train)
            self.great._update_conditional_information(self.train, self.target)
        self.great.prompt_examples = self.train
        self.great.n_prompt_examples = n_examples
        # Statistics and/or context (task, format, metadata) in front of every prompt.
        info = str(self.method_cfg.get("prompt_info", "none"))
        header = prompt_header(info, data.name, data.description, self.train, self.numeric_columns,
                               self.categorical_columns, self.target, data.task)
        self.great.prompt_header = header

        self.report.update(
            prompt_info=info, prompt_header=header or None,
            prompt_header_tokens=len(self.great.tokenizer(header)["input_ids"]) if header else 0,
            epochs=epochs, n_prompt_examples=n_examples, train_rows=len(self.train),
            model=str(self.model_cfg.name), revision=str(self.model_cfg.revision),
            fit_seconds=round(time.monotonic() - t0, 1), fit_peak_vram_gb=_peak_vram())
        log.info("Fit: method=%s epochs=%d examples=%d, %.0fs", self.method_cfg.name,
                 epochs, n_examples, self.report["fit_seconds"])

    def _download(self) -> str:
        """Local folder of the checkpoint at the pinned revision (downloaded if needed)."""
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
        try:
            path = snapshot_download(
                repo_id=str(self.model_cfg.repo),
                revision=str(self.model_cfg.revision),
                allow_patterns=FILES_BY_FORMAT[str(self.model_cfg.weights)],
                ignore_patterns=list(self.model_cfg.get("ignore_files", None) or []) or None,
            )
        except (LocalEntryNotFoundError, OfflineModeIsEnabled) as e:
            # Offline compute node and the checkpoint is not in the cache.
            raise RuntimeError(
                f"{self.model_cfg.repo} @ {str(self.model_cfg.revision)[:10]} is not in the Hugging Face "
                f"cache {os.environ.get('HF_HOME', '~/.cache/huggingface')}: run "
                f"scripts/slurm/prefetch.py on the login node with the same HF_HOME") from e
        log.info("Checkpoint %s @ %s -> %s", self.model_cfg.repo, str(self.model_cfg.revision)[:10], path)
        return path

    def _make_safe(self, train: pd.DataFrame) -> pd.DataFrame:
        """Replace "," and " is " inside categorical values, remembering how to undo it."""
        for c in train.columns:
            if any(u in c for u in UNSAFE_TEXT):
                raise ValueError(f"column name {c!r} contains ',' or ' is ': rename it")
        train = train.copy()
        self.restore = {}
        for c in self.categorical_columns:
            values = set(train[c].unique())
            reserved = values & RESERVED_VALUES
            if reserved:
                raise ValueError(f"column {c!r} contains values reserved by be_great: {reserved}")
            mapping = {}
            for v in values:
                safe = v
                for unsafe, replacement in UNSAFE_TEXT.items():
                    safe = safe.replace(unsafe, replacement)
                if safe != v:
                    if safe in values:
                        raise ValueError(f"column {c!r}: {v!r} -> {safe!r} already exists")
                    mapping[v] = safe
            if mapping:
                train[c] = train[c].replace(mapping)
                self.restore[c] = {s: v for v, s in mapping.items()}
                log.info("Column %s: %d values made safe for GReaT's parser", c, len(mapping))
        self.report["safe_replacements"] = {c: len(m) for c, m in self.restore.items()}
        return train

    def _lora_config(self) -> dict:
        try:
            regex = ATTENTION_MODULES[str(self.model_cfg.architecture)]
        except KeyError:
            raise ValueError(f"architecture {self.model_cfg.architecture!r} not in "
                             f"{sorted(ATTENTION_MODULES)}") from None
        return {"r": int(self.lora_cfg.r), "lora_alpha": int(self.lora_cfg.lora_alpha),
                "lora_dropout": float(self.lora_cfg.lora_dropout), "bias": str(self.lora_cfg.bias),
                "target_modules": regex, "task_type": "CAUSAL_LM"}

    def _check_lora(self) -> dict:
        """Stop the run if LoRA did not adapt exactly the attention projections."""
        names = sorted(self.great.model.base_model.targeted_module_names)
        if not names:
            raise RuntimeError("LoRA adapted no layer")
        if any(".mlp." in n for n in names):
            raise RuntimeError("LoRA adapted MLP layers")
        trainable = sum(p.numel() for p in self.great.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.great.model.parameters())
        by_type = {}
        for n in names:
            key = ".".join(n.split(".")[-2:])
            by_type[key] = by_type.get(key, 0) + 1
        log.info("LoRA: %d layers %s, %d/%d trainable parameters", len(names), by_type, trainable, total)
        return {"layers": len(names), "by_type": by_type,
                "trainable_parameters": trainable, "total_parameters": total}

    def sample(self, n_rows: int) -> pd.DataFrame:
        """Generate n_rows synthetic rows (fewer if generation fails or times out)."""
        if self.method_cfg.get("kind", "great") == "sdv":
            return self._sample_sdv(n_rows)
        if self.great is None:
            raise RuntimeError("call fit() before sample()")
        cfg = self.sampling_cfg
        n_examples = int(self.method_cfg.n_prompt_examples)
        # Re-seed: sampling must not depend on how much randomness training consumed.
        set_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Token length of the training rows, written as GReaT writes them.
        rng = random.Random(self.seed)
        lengths = []
        for row in self.train.to_dict(orient="records"):
            columns = rng.sample(list(row), len(row))
            text = ", ".join(f"{c} is {str(row[c]).strip()}" for c in columns)
            lengths.append(len(self.great.tokenizer(text)["input_ids"]))
        max_new_tokens = cfg.max_new_tokens
        if max_new_tokens == "auto":
            # GReaT models never learn to stop, so allow the longest row plus a margin.
            max_new_tokens = math.ceil(max(lengths) * float(cfg.max_new_tokens_margin))
        max_new_tokens = int(max_new_tokens)
        # Longer prompts (examples, header) take more memory: shrink the batch in proportion,
        # counting the header as as many rows as its tokens make.
        header_rows = self.report.get("prompt_header_tokens", 0) / (sum(lengths) / len(lengths))
        k = max(1, int(int(cfg.k) // (1 + n_examples + header_rows)))

        # Prompt + generation must fit in the model's context (GPT-2: 1 024 tokens).
        config = self.great.model.config
        context = getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None)
        self.great.max_prompt_tokens = context - max_new_tokens if context else None

        # be_great catches every error of its sampling loop and returns no rows: check here
        # that the header and the longest start fit, and say so in the report if not.
        header = self.great.prompt_header
        if header and self.great.max_prompt_tokens:
            longest = max(len(self.great.tokenizer(f"{header}{self.target} is {v},")["input_ids"])
                          for v in self.train[self.target].astype(str).unique()[:100])
            if longest > self.great.max_prompt_tokens:
                log.warning("Prompt context of %d tokens does not fit the %d the context leaves: "
                            "no rows generated", longest, self.great.max_prompt_tokens)
                self.report.update(rows_requested=n_rows, rows_returned=0, prompt_too_long=True,
                                   prompt_tokens=longest, max_prompt_tokens=self.great.max_prompt_tokens,
                                   max_new_tokens=max_new_tokens)
                return pd.DataFrame(columns=self.train.columns)

        t0 = time.monotonic()
        synthetic, decoder = self.great.sample_corrected(
            n_samples=n_rows, k=k, max_new_tokens=max_new_tokens,
            temperature=float(cfg.temperature), top_k=int(cfg.top_k), top_p=float(cfg.top_p),
            timeout_seconds=float(cfg.timeout_seconds), fix_decoding=bool(cfg.fix_decoding))
        seconds = round(time.monotonic() - t0, 1)

        synthetic = self._restore(synthetic.reset_index(drop=True))

        self.report.update(
            rows_requested=n_rows, rows_returned=len(synthetic), batches=decoder.calls,
            batch_size=k, max_new_tokens=max_new_tokens,
            row_tokens_max=max(lengths), row_tokens_mean=round(sum(lengths) / len(lengths), 1),
            timed_out=decoder.timed_out, sample_seconds=seconds, sample_peak_vram_gb=_peak_vram(),
            decoding="fixed" if cfg.fix_decoding else "original",
            prompt_examples_mean=(round(float(np.mean(self.great.few_shot_start.examples_used)), 2)
                                  if n_examples and self.great.few_shot_start else None),
            prompt_example=self._prompt_example(),
            examples=decoder.texts[:N_EXAMPLES], **self._discard_counts(decoder.texts))
        log.info("Sample: %d/%d rows, %d batches of %d, %.0fs%s", len(synthetic), n_rows,
                 decoder.calls, k, seconds, " (TIMED OUT)" if decoder.timed_out else "")
        return synthetic

    def _prompt_example(self) -> str | None:
        """One prompt built like those of the sampling (None for the great method), for the report."""
        start = self.great.few_shot_start
        if start is None:
            return None
        return start.header + "".join(start._example_lines()) + start._start_texts(1)[0]

    def _discard_counts(self, texts: list[str]) -> dict:
        """Re-apply be_great's parser and filters to count why texts were discarded."""
        df = _convert_text_to_tabular_data(texts, list(self.train.columns))
        missing = (df == "placeholder").any(axis=1)
        df = df[~missing]
        bad = pd.Series(False, index=df.index)
        for c in self.numeric_columns:
            bad |= pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
        return {"texts": len(texts), "discarded_missing_column": int(missing.sum()),
                "discarded_bad_number": int(bad.sum())}

    def _restore(self, df: pd.DataFrame) -> pd.DataFrame:
        """Undo the safe replacement and give every column its train type."""
        df = df.copy()
        for c in self.numeric_columns:
            df[c] = pd.to_numeric(df[c]).astype(float)
            # Back to integers only if no generated value has decimals.
            if pd.api.types.is_integer_dtype(self.train[c]) and (df[c].dropna() % 1 == 0).all():
                df[c] = df[c].astype("Int64")
        for c in self.categorical_columns:
            df[c] = df[c].astype("string").replace(self.restore.get(c, {}))
        return df

    def _sample_sdv(self, n_rows: int) -> pd.DataFrame:
        """Train an SDV baseline and sample n_rows in the SDV environment (src/sdv_baseline.py)."""
        folder = self.output_dir / "sdv"
        folder.mkdir(parents=True, exist_ok=True)
        files = {name: folder / name for name in ("train.csv", "columns.json", "synthetic.csv", "report.json")}
        self.train.to_csv(files["train.csv"], index=False)
        files["columns.json"].write_text(json.dumps(
            {"numeric": self.numeric_columns, "categorical": self.categorical_columns}), encoding="utf-8")
        command = [_sdv_python(), str(ROOT / "src" / "sdv_baseline.py"),
                   "--train", str(files["train.csv"]), "--columns", str(files["columns.json"]),
                   "--synthesizer", str(self.method_cfg.synthesizer),
                   "--epochs", str(int(self.method_cfg.epochs)), "--seed", str(self.seed),
                   "--rows", str(int(n_rows)),
                   "--out", str(files["synthetic.csv"]), "--report", str(files["report.json"])]
        t0 = time.monotonic()
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        files["train.csv"].unlink()
        if done.returncode != 0:
            raise RuntimeError(f"sdv_baseline.py failed:\n{done.stderr[-3000:]}")
        sdv_report = json.loads(files["report.json"].read_text(encoding="utf-8"))
        rows = pd.read_csv(files["synthetic.csv"], keep_default_na=False,
                           dtype={c: str for c in self.categorical_columns})
        synthetic = self._restore(rows[list(self.train.columns)])
        self.report.update(rows_requested=n_rows, rows_returned=len(synthetic),
                           fit_seconds=sdv_report["fit_seconds"],
                           sample_seconds=sdv_report["sample_seconds"],
                           total_seconds=round(time.monotonic() - t0, 1),
                           sdv_versions=sdv_report["versions"])
        log.info("SDV %s: %d epochs, %d rows, fit %.0fs", self.method_cfg.synthesizer,
                 int(self.method_cfg.epochs), len(synthetic), sdv_report["fit_seconds"])
        return synthetic

    def close(self) -> None:
        """Free the GPU memory before the next seed."""
        self.great = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _sdv_python() -> str:
    """Python of the SDV environment: $SDV_PYTHON, else .venv_sdv in the project root."""
    path = os.environ.get("SDV_PYTHON") or str(
        ROOT / ".venv_sdv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    if not Path(path).exists():
        raise FileNotFoundError(f"SDV environment not found: {path} (set SDV_PYTHON)")
    return path


def _peak_vram() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
