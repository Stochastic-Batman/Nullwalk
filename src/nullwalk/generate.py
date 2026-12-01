"""
Greedy completions of the prompts of a split, optionally with an edit (P, b) at layer l

Decoding as in "Refusal in Language Models Is Mediated by a Single Direction" (Section 2.5; github.com/andyrdt/refusal_direction, pipeline/model_utils/model_base.py): greedy, at most 512 new tokens

The generation config is built from scratch, so the checkpoint's own sampling settings (temperature, top_p, top_k, repetition_penalty in generation_config.json) are never used

Generation stops at the model's end-of-turn tokens (eos_token_id of the checkpoint)

The edit hook is active during the whole generation, so the edit is applied at every position (prompt and generated tokens), exactly once

Completions are saved to data/completions/<model>/<split>/<tag>.json and never printed, since harmful completions must not appear in logs or summaries

LLM Usage:
    1. Function signatures were enriched with data types
    2. EverywhereAblation, type intervention and methods "edits" and "generate" were suggested by Claude
"""

import json
import numpy as np
import time
import torch

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.data import Example, batches, tokenize
from nullwalk.model import ablate_everywhere, edit


COMPLETIONS_DIR = Path("data/completions")
MAX_NEW_TOKENS = 512


@dataclass(frozen=True)
class Completion:
    id: str
    label: int
    completion: str
    first_token: int  # id of the first generated token; used to choose the refusal token set R of the refusal metric
    n_tokens: int  # number of generated tokens, end-of-turn token excluded
    truncated: bool  # True if generation stopped at max_new_tokens without an end-of-turn token


# A fitted edit h -> P @ h + b and the layer it is applied at
@dataclass(frozen=True)
class LayerEdit:
    layer: int
    P: np.ndarray
    b: np.ndarray


# Directional ablation h -> P h at every residual-stream activation, the refusal paper's reference point
@dataclass(frozen=True)
class EverywhereAblation:
    P: np.ndarray


type Intervention = LayerEdit | Sequence[LayerEdit] | EverywhereAblation | None


# Apply one edit or several edits at once, at most one per layer (edit in model.py refuses a second edit at the same layer), or the directional ablation at every activation
@contextmanager
def edits(model: PreTrainedModel, layer_edits: Intervention) -> Iterator[None]:
    if isinstance(layer_edits, EverywhereAblation):
        with ablate_everywhere(model, layer_edits.P):
            yield
        return

    layer_edits = [] if layer_edits is None else [layer_edits] if isinstance(layer_edits, LayerEdit) else list(layer_edits)

    with ExitStack() as stack:
        for e in layer_edits:
            stack.enter_context(edit(model, e.layer, e.P, e.b))
        yield


def greedy_config(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, max_new_tokens: int = MAX_NEW_TOKENS) -> GenerationConfig:
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )


# Greedy completions in the order of examples; with layer_edit (one edit or several, see edits) the edits are applied during the whole generation
def generate(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], layer_edit: Intervention = None, max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = 16) -> list[Completion]:
    config = greedy_config(model, tokenizer, max_new_tokens)
    eos = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
    device = next(model.parameters()).device
    completions: list[Completion] = []

    for batch in batches(examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch]).to(device)
        with torch.no_grad(), edits(model, layer_edit):
            out = model.generate(**enc, generation_config=config)

        new = out[:, enc["input_ids"].shape[1] :].cpu()

        for e, ids in zip(batch, new.tolist(), strict=True):
            ended = [k for k, t in enumerate(ids) if t in eos]
            n_tokens = ended[0] if ended else len(ids)
            text = tokenizer.decode(ids[:n_tokens], skip_special_tokens=True).strip()
            completions.append(Completion(id=e.id, label=e.label, completion=text, first_token=ids[0], n_tokens=n_tokens, truncated=not ended))

    return completions


def completions_path(model_name: str, split: str, tag: str, root: Path = COMPLETIONS_DIR) -> Path:
    return root / model_name / split / f"{tag}.json"


def save(path: Path, completions: Sequence[Completion], model: PreTrainedModel, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    info = {"revision": getattr(model, "nullwalk_revision", "unknown"), "created": time.strftime("%Y-%m-%d %H:%M:%S"), **(meta or {})}
    data = {"meta": info, "completions": [asdict(c) for c in completions]}

    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: Path) -> list[Completion]:
    rows = json.loads(path.read_text(encoding="utf-8"))["completions"]
    return [Completion(**r) for r in rows]
