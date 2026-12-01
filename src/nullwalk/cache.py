"""
Activation cache: h^(l) at the post-instruction positions of every prompt of a split, for every layer, saved as .npy

One forward pass per batch records all layers at once

For layer l the array has shape (n, n_post, d): prompt i, post-instruction position tau, coordinate c

Pooling over the post-instruction positions (one sample per prompt and position) is a reshape to (n * n_post, d), with the label z_i of prompt i repeated n_post times

Layout: data/cache/<model>/<split>/h_<l>.npy for l = 1, ..., L, z.npy (labels, shape (n,)) and meta.json (prompt ids in row order, model revision, n_post, d, L)

All prompts are cached. Dropping prompts by the sign of the refusal metric happens later, by row, before fitting
"""

import json
import numpy as np
import time
import torch

from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.data import Example, batches, n_post_instruction, post_instruction_ids, tokenize
from nullwalk.model import hidden_size, last_logits, n_layers, record


CACHE_DIR = Path("data/cache")


def cache_dir(model_name: str, split: str, root: Path = CACHE_DIR) -> Path:
    return root / model_name / split


def load_meta(path: Path) -> dict:
    return json.loads((path / "meta.json").read_text(encoding="utf-8"))


# x of shape (n, n_post, d) and z of shape (n,) for one layer
def load_layer(path: Path, layer: int) -> tuple[np.ndarray, np.ndarray]:
    return np.load(path / f"h_{layer}.npy"), np.load(path / "z.npy")


# Activations h^(l) at the post-instruction positions, one array (n, n_post, d) per layer (default: all layers 1, ..., L), rows in the order of examples
def collect(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], layers: Sequence[int] | None = None, batch_size: int = 16) -> dict[int, np.ndarray]:
    layers = list(layers) if layers is not None else list(range(1, n_layers(model) + 1))
    n_post = n_post_instruction(tokenizer)
    chunks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}

    for batch in batches(examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch])

        with torch.no_grad(), ExitStack() as stack:
            stores = {layer: stack.enter_context(record(model, layer, positions=slice(-n_post, None))) for layer in layers}
            last_logits(model, enc)  # only the forward pass is needed; the hooks fill the stores

        for layer in layers:
            chunks[layer].append(stores[layer][0])

    return {layer: torch.cat(chunks[layer]).numpy() for layer in layers}


def save(path: Path, activations: dict[int, np.ndarray], examples: Sequence[Example], model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
    path.mkdir(parents=True, exist_ok=True)

    for layer, x in activations.items():
        np.save(path / f"h_{layer}.npy", x)

    np.save(path / "z.npy", np.array([e.label for e in examples], dtype=np.int64))

    meta = {
        "revision": getattr(model, "nullwalk_revision", "unknown"),
        "ids": [e.id for e in examples],
        "layers": sorted(activations),
        "L": n_layers(model),
        "d": hidden_size(model),
        "n_post": n_post_instruction(tokenizer),
        "post_instruction_tokens": [tokenizer.decode(t) for t in post_instruction_ids(tokenizer)],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    (path / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# Pool over the post-instruction positions: (n, n_post, d), (n,) -> (n * n_post, d), (n * n_post,); rows of prompt i are i * n_post, ..., (i + 1) * n_post - 1
def pool(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, n_post, d = x.shape
    return x.reshape(n * n_post, d), np.repeat(z, n_post)


# Pooled activations (n_kept * n_post, d) and labels of the given prompts at one layer, rows in the order of kept
def kept_activations(model_name: str, split: str, layer: int, kept: Sequence[Example]) -> tuple[np.ndarray, np.ndarray]:
    path = cache_dir(model_name, split)
    row = {i: r for r, i in enumerate(load_meta(path)["ids"])}
    x, z = load_layer(path, layer)
    rows = [row[e.id] for e in kept]

    return pool(x[rows], z[rows])
