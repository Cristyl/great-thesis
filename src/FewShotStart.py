"""Start sampler for the prompt methods (few_shot, zero_shot): an optional header
and real training rows in front of every prompt.

    Task: generate new realistic rows ...           <- header (method.prompt_info)
    Format: ...                                        context: task, format, metadata
    Columns:                                           stats: per-column statistics
    - duration (numeric): min 4, max 72, mean 20.9, median 18
    - purpose (categorical, 10 values): business, car (new), ...
    Rows:
    duration is 12, class is good, age is 41, ...   <- example 1
    ...                                             <- example n
    class is bad,                                   <- the start, as be_great writes it
"""
import random

import numpy as np
import pandas as pd

from be_great.great_start import CategoricalStart, ContinuousStart, GReaTStart, _pad_tokens

# Categories listed per column in the header; the rest are only counted.
MAX_LISTED_CATEGORIES = 50


class FewShotStart(GReaTStart):
    """Wraps one of be_great's start samplers; prepends the header and n_examples training rows."""

    def __init__(self, base: GReaTStart, examples: pd.DataFrame, n_examples: int,
                 max_prompt_tokens: int | None = None, header: str = ""):
        super().__init__(base.tokenizer)
        self.base = base
        self.examples = examples.to_dict(orient="records")
        self.n_examples = int(n_examples)
        self.max_prompt_tokens = max_prompt_tokens
        self.header = header           # "" or text ending with a newline
        self.examples_used = []        # examples really in each prompt
        self.lines_before = []         # prompt lines before the generated row, for the decoder

    def get_start_tokens(self, n_samples):
        ids = []
        for start in self._start_texts(n_samples):
            lines = self._example_lines()
            prompt = self._encode(lines, start)
            # Drop examples from the end until the prompt fits the context.
            while self._too_long(prompt) and lines:
                lines = lines[:-1]
                prompt = self._encode(lines, start)
            if self._too_long(prompt):
                raise ValueError(f"the prompt context alone is {len(prompt)} tokens, more than the "
                                 f"{self.max_prompt_tokens} the model's context leaves for it")
            self.examples_used.append(len(lines))
            self.lines_before.append(self.header.count("\n") + len(lines))
            ids.append(prompt)
        pad_id = (self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                  else self.tokenizer.eos_token_id)
        return _pad_tokens(ids, pad_value=pad_id)

    def _encode(self, lines: list[str], start: str) -> list[int]:
        return self.tokenizer(self.header + "".join(lines) + start)["input_ids"]

    def _too_long(self, prompt: list[int]) -> bool:
        return bool(self.max_prompt_tokens) and len(prompt) > self.max_prompt_tokens

    def _start_texts(self, n):
        """The start of each row, as the wrapped be_great sampler writes it."""
        b = self.base
        if isinstance(b, CategoricalStart):
            return [f"{b.start_col} is {s}," for s in random.choices(b.population, b.weights, k=n)]
        if isinstance(b, ContinuousStart):
            return [f"{b.start_col} is {format(s, f'.{b.decimal_places}f')},"
                    for s in random.choices(b.start_col_dist, k=n)]
        raise TypeError(f"start sampler {type(b).__name__} not supported with prompt examples")

    def _example_lines(self) -> list[str]:
        """n distinct training rows, one per line: start column first, the others shuffled."""
        start_col = self.base.start_col
        lines = []
        for row in random.sample(self.examples, self.n_examples):
            others = [c for c in row if c != start_col]
            random.shuffle(others)
            lines.append(", ".join(f"{c} is {_value(row[c])}" for c in [start_col] + others) + "\n")
        return lines


def _value(value) -> str:
    """A value as GReaT writes it in its training text: a missing number is "None"."""
    if isinstance(value, float) and np.isnan(value):
        return "None"
    return str(value).strip()


PROMPT_INFO = ("none", "stats", "context", "both")


def prompt_header(info: str, name: str, description: str, train: pd.DataFrame, numeric: list[str],
                  categorical: list[str], target: str, task: str) -> str:
    """The header of every prompt; "" for info = "none".

    stats    per-column statistics of the training rows: minimum, maximum, mean
             and median of each numeric column; the possible values of each
             categorical column
    context  task, row format and dataset metadata (name, description, size,
             target, task type, the columns and their types)
    both     context, with the statistics in the list of columns
    """
    if info not in PROMPT_INFO:
        raise ValueError(f"prompt_info {info!r} not in {PROMPT_INFO}")
    if info == "none":
        return ""
    with_context = info in ("context", "both")
    with_stats = info in ("stats", "both")
    lines = []
    if with_context:
        lines += [
            f'Task: generate new realistic rows of the tabular dataset "{name}", one row per line, '
            "following the format and the column information below.",
            'Format: each row lists every column as "column is value", separated by ", ".',
            f"Dataset: {name}." + (f" {description.strip()}" if description.strip() else ""),
            f"The real data has {len(train)} rows and {len(train.columns)} columns; "
            f'the target column is "{target}" ({task}).',
            "Columns:",
        ]
    else:
        lines.append("Column statistics:")
    for c in train.columns:
        kind = "numeric" if c in numeric else "categorical" if c in categorical else None
        if kind is None:
            continue
        if not with_stats:
            lines.append(f"- {c} ({kind})")
        elif kind == "numeric":
            s = train[c].astype(float)
            n_missing = int(s.isna().sum())
            lines.append(f"- {c} (numeric): min {_number(s.min())}, max {_number(s.max())}, "
                         f"mean {_short(s.mean())}, median {_short(s.median())}"
                         + (f", missing (None) in {n_missing} rows" if n_missing else ""))
        else:
            values = sorted(train[c].astype(str).unique(), key=_natural)
            shown = values[:MAX_LISTED_CATEGORIES]
            more = f", ... ({len(values) - len(shown)} more)" if len(values) > len(shown) else ""
            lines.append(f"- {c} (categorical, {len(values)} values): {', '.join(shown)}{more}")
    lines.append("Rows:")
    return "\n".join(lines) + "\n"


def _number(value) -> str:
    """12 for integers, 0.0435 for floats (no exponent, no trailing zeros)."""
    if float(value).is_integer():
        return str(int(value))
    return np.format_float_positional(float(value), trim="-")


def _short(value) -> str:
    """A mean or median with 4 significant digits: 3271.258 -> 3271, 0.012345 -> 0.01235."""
    if float(value).is_integer():
        return str(int(value))
    return np.format_float_positional(float(value), precision=4, unique=False, fractional=False,
                                      trim="-")


def _natural(value: str):
    """Numbers in numeric order ("2" before "10"), then text in alphabetical order."""
    try:
        return (0, float(value), value)
    except ValueError:
        return (1, 0.0, value)
