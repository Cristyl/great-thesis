"""Start sampler for the few-shot method: real training rows in front of every prompt.

    duration is 12, class is good, age is 41, ...   <- example 1
    ...                                             <- example n
    class is bad,                                   <- the start, as be_great writes it
"""
import random

import pandas as pd

from be_great.great_start import CategoricalStart, ContinuousStart, GReaTStart, _pad_tokens


class FewShotStart(GReaTStart):
    """Wraps one of be_great's start samplers and prepends n_examples training rows."""

    def __init__(self, base: GReaTStart, examples: pd.DataFrame, n_examples: int,
                 max_prompt_tokens: int | None = None):
        super().__init__(base.tokenizer)
        self.base = base
        self.examples = examples.to_dict(orient="records")
        self.n_examples = int(n_examples)
        self.max_prompt_tokens = max_prompt_tokens
        self.examples_used = []    # examples really in each prompt

    def get_start_tokens(self, n_samples):
        ids = []
        for start in self._start_texts(n_samples):
            lines = self._example_lines()
            prompt = self.tokenizer("".join(lines) + start)["input_ids"]
            # Drop examples from the end until the prompt fits the context.
            while self.max_prompt_tokens and len(prompt) > self.max_prompt_tokens and lines:
                lines = lines[:-1]
                prompt = self.tokenizer("".join(lines) + start)["input_ids"]
            self.examples_used.append(len(lines))
            ids.append(prompt)
        pad_id = (self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                  else self.tokenizer.eos_token_id)
        return _pad_tokens(ids, pad_value=pad_id)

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
            lines.append(", ".join(f"{c} is {str(row[c]).strip()}" for c in [start_col] + others) + "\n")
        return lines
