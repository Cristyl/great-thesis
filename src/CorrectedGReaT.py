"""GReaT subclass with the corrections the experiments need; be_great's files are not modified.

- prompt methods: _get_start_sampler wraps be_great's start sampler in FewShotStart,
  which adds the context header and the example rows;
- decoding without special tokens (BOS of Llama/Gemma/TinyLlama), and a time
  limit on the sampling loop: be_great's _convert_tokens_to_text is swapped
  for _Decoder during sample_corrected();
- top_k, top_p and max_new_tokens equal for every model: set in the model's
  generation_config, which generate() reads for what be_great does not pass;
- a time limit on training: a Trainer callback added during fit_with_time_limit().
"""
import contextlib
import time

import be_great.great as great_module
from be_great import GReaT
from transformers import TrainerCallback

from FewShotStart import FewShotStart

ORIGINAL_DECODE = great_module._convert_tokens_to_text


class SamplingTimeout(RuntimeError):
    """Raised inside be_great's sampling loop when the time limit expires."""


class CorrectedGReaT(GReaT):
    # Set by the Generator after fit().
    prompt_examples = None       # training rows the few-shot examples are drawn from
    n_prompt_examples = 0        # example rows per prompt
    prompt_header = ""           # context header ("" = none)
    max_prompt_tokens = None     # context length minus the room for the generation
    few_shot_start = None        # last FewShotStart, to read what each prompt contained

    @property
    def uses_prompt(self) -> bool:
        """False = be_great's own start sampler, as in the great method."""
        return self.n_prompt_examples > 0 or bool(self.prompt_header)

    def _get_start_sampler(self, start_col, start_col_dist):
        start = super()._get_start_sampler(start_col, start_col_dist)
        if not self.uses_prompt:
            return start
        self.few_shot_start = FewShotStart(start, self.prompt_examples, self.n_prompt_examples,
                                           self.max_prompt_tokens, self.prompt_header)
        return self.few_shot_start

    def fit_with_time_limit(self, timeout_seconds: float | None, **fit_kwargs):
        """be_great's fit(), stopped after timeout_seconds; returns (trainer, _TimeLimit).

        fit() builds its own GReaTTrainer and takes no callbacks, so the module's
        GReaTTrainer is replaced by a subclass that adds one, then restored.
        """
        limit = _TimeLimit(timeout_seconds)
        original = great_module.GReaTTrainer

        class _LimitedTrainer(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(limit)

        great_module.GReaTTrainer = _LimitedTrainer
        try:
            trainer = self.fit(**fit_kwargs)
        finally:
            great_module.GReaTTrainer = original
        return trainer, limit

    def sample_corrected(self, n_samples: int, k: int, max_new_tokens: int, temperature: float,
                         top_k: int, top_p: float, timeout_seconds: float, fix_decoding: bool):
        """be_great's sample() with the corrections; returns the rows and the _Decoder record."""
        if not fix_decoding and self.uses_prompt:
            raise ValueError("fix_decoding=false is only defined without prompt context or examples")
        decoder = _Decoder(fix_decoding, self, timeout_seconds)
        with _replace_decoding(decoder), _generation_settings(self.model, max_new_tokens, top_k,
                                                              top_p, timeout_seconds):
            # max_new_tokens in the generation_config takes precedence over max_length.
            rows = self.sample(n_samples=n_samples, k=k, max_length=max_new_tokens,
                               temperature=temperature)
        return rows, decoder


class _TimeLimit(TrainerCallback):
    """Stops training after timeout_seconds (None = no limit); the model keeps what it learned."""

    def __init__(self, timeout_seconds: float | None):
        self.timeout_seconds = float(timeout_seconds) if timeout_seconds else None
        self.start = None
        self.stopped = False
        self.step = 0
        self.epoch = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        self.step, self.epoch = state.global_step, float(state.epoch or 0)
        if self.timeout_seconds and time.monotonic() - self.start > self.timeout_seconds:
            self.stopped = True
            control.should_training_stop = True
        return control


class _Decoder:
    """Replaces _convert_tokens_to_text while sample_corrected() runs; records every text."""

    def __init__(self, fix_decoding: bool, great: "CorrectedGReaT", timeout_seconds: float):
        self.fix_decoding = fix_decoding
        self.great = great
        self.deadline = time.monotonic() + float(timeout_seconds)
        self.texts = []
        self.calls = 0         # = generate() batches
        self.timed_out = False

    def __call__(self, tokens, tokenizer):
        if time.monotonic() > self.deadline:
            self.timed_out = True
            # be_great catches it and returns the rows collected so far.
            raise SamplingTimeout("sampling time limit reached")
        self.calls += 1
        if not self.fix_decoding:
            texts = ORIGINAL_DECODE(tokens, tokenizer)
        else:
            texts = [tokenizer.decode(t, skip_special_tokens=True).replace("\r", "") for t in tokens]
            if self.great.uses_prompt:
                # Skip the header and example lines of each prompt; keep only the generated row.
                before = self.great.few_shot_start.lines_before[-len(texts):]
                texts = [(t.split("\n") + [""])[n] for t, n in zip(texts, before)]
            else:
                texts = [t.replace("\n", " ") for t in texts]
        self.texts.extend(texts)
        return texts


@contextlib.contextmanager
def _replace_decoding(decoder: _Decoder):
    great_module._convert_tokens_to_text = decoder
    try:
        yield
    finally:
        great_module._convert_tokens_to_text = ORIGINAL_DECODE


@contextlib.contextmanager
def _generation_settings(model, max_new_tokens, top_k, top_p, timeout_seconds):
    """Set the generation values be_great does not pass; restore them afterwards."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = base.generation_config
    keys = ("max_new_tokens", "top_k", "top_p", "max_time")
    saved = {key: getattr(config, key) for key in keys}
    config.max_new_tokens = int(max_new_tokens)
    config.top_k = int(top_k)
    config.top_p = float(top_p)
    config.max_time = float(timeout_seconds)
    try:
        yield
    finally:
        for key, value in saved.items():
            setattr(config, key, value)
