"""
Loading a model from models/<name>/ and the three things we do with its residual stream at layer l:

- read: record(model, layer, positions) -> collects h^(l) at the given positions
- write: edit(model, layer, P, b) -> replaces h^(l) by P @ h + b at every position, exactly once per forward pass
- differentiate: leaf(model, layer) -> makes h^(l) a float32 leaf tensor with requires_grad, for torch.autograd.grad

Layer convention (as in the paper): blocks are numbered 1, ..., L, and h^(l) is the residual stream after block l (the output of model.model.layers[l - 1])

h^(L) is the pre-norm residual stream after the last block, but Hugging Face's output_hidden_states[-1] has the final norm applied and is not h^(L)

Hooks are context managers, so they are always removed, even after an exception. If several are active at the same layer, they run in the order they were entered, each seeing the output of the previous one.

LLM Usage:
    1. I used Claude to add data types to the function signature
    2. "ablate_everywhere" was written by Claude
"""

import numpy as np
import torch

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.data import prepare_tokenizer


MODELS_DIR = Path("models")


def default_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


# Load the model and its tokenizer from root/<name>/ (must first be installed via scripts/download_models.py). The model is in eval mode and all its parameters are frozen
def load_model(name: str, root: Path = MODELS_DIR, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    device = torch.device(device) if device is not None else default_device()
    path = root / name

    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{path} is not installed; run `uv run python scripts/download_models.py --install {name}`")

    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
    model.eval()
    model.requires_grad_(False)

    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(path))
    revision = (path / "REVISION").read_text().strip() if (path / "REVISION").is_file() else "unknown"
    model.nullwalk_revision = revision  # e.g. "Qwen/Qwen2.5-0.5B-Instruct@7ae5576..."; written into result files

    return model, tokenizer


def blocks(model: PreTrainedModel) -> nn.ModuleList:
    return model.model.layers


def n_layers(model: PreTrainedModel) -> int:
    return len(blocks(model))


def hidden_size(model: PreTrainedModel) -> int:
    return model.config.hidden_size


def unembedding(model: PreTrainedModel) -> torch.Tensor:
    return model.lm_head.weight


def block(model: PreTrainedModel, layer: int) -> nn.Module:
    return blocks(model)[layer - 1]


# Private functions

# A decoder block returns either the hidden states or a tuple whose first element they are, depending on the transformers version
def _get_h(output: torch.Tensor | tuple) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _compute_dtype(h: torch.Tensor) -> torch.dtype:
    return torch.promote_types(h.dtype, torch.float32)


def _set_h(output: torch.Tensor | tuple, h: torch.Tensor) -> torch.Tensor | tuple:
    return (h, *output[1:]) if isinstance(output, tuple) else h


@contextmanager
def record(model: PreTrainedModel, layer: int, positions: slice | None = None, keep_graph: bool = False) -> Iterator[list[torch.Tensor]]:
    """
    Collect h^(l)[:, positions, :] once per forward pass into the yielded list, one tensor (batch, positions, d) per call
    With keep_graph=True the tensors stay in the graph (needed to differentiate through them)
    """
    store: list[torch.Tensor] = []
    idx = positions if positions is not None else slice(None)

    def hook(module: nn.Module, args: tuple, output: torch.Tensor | tuple) -> None:
        h = _get_h(output) if positions is None else _get_h(output)[:, idx, :]  # without positions, h itself (not a view), so autograd can differentiate with respect to it
        store.append(h if keep_graph else h.detach().float().cpu())

    handle = block(model, layer).register_forward_hook(hook)

    try:
        yield store
    finally:
        handle.remove()


@contextmanager
def edit(model: PreTrainedModel, layer: int, P: np.ndarray, b: np.ndarray) -> Iterator[None]:
    """
    Apply h -> P @ h + b to h^(l) at every position, exactly once per forward pass (also during generation with the KV cache: every new token passes through block l once, and cached positions were edited when they were computed)
    Only one edit may be active per layer
    """
    d = hidden_size(model)
    if P.shape != (d, d) or b.shape != (d,):
        raise ValueError(f"expected P of shape ({d}, {d}) and b of shape ({d},), got {P.shape} and {b.shape}")

    target = block(model, layer)
    if getattr(target, "nullwalk_edit_active", False):
        raise RuntimeError(f"an edit is already active at layer {layer}; an edit must be applied exactly once")

    device = next(model.parameters()).device

    P_t = torch.as_tensor(P, dtype=torch.float64, device=device)
    b_t = torch.as_tensor(b, dtype=torch.float64, device=device)

    def hook(module: nn.Module, args: tuple, output: torch.Tensor | tuple) -> torch.Tensor | tuple:
        h = _get_h(output)
        dtype = _compute_dtype(h)
        h_new = h.to(dtype) @ P_t.T.to(dtype) + b_t.to(dtype)
        return _set_h(output, h_new.to(h.dtype))

    handle = target.register_forward_hook(hook)
    target.nullwalk_edit_active = True

    try:
        yield
    finally:
        handle.remove()
        target.nullwalk_edit_active = False


@contextmanager  # Normally PyTorch differentiates with respect to weights. We want derivatives with respect to h^(l)
def leaf(model: PreTrainedModel, layer: int) -> Iterator[dict[str, torch.Tensor]]:
    """
    Replace h^(l) by a leaf tensor x with requires_grad=True (cast back to the model's dtype for the later blocks)
    After a forward pass, activation["x"] has shape (batch, T, d), and torch.autograd.grad(scalar, activation["x"]) gives the gradient of the scalar with respect to h^(l) at every position, from one backward pass
    Use one forward pass per context
    """
    activation: dict[str, torch.Tensor] = {}

    def hook(module: nn.Module, args: tuple, output: torch.Tensor | tuple) -> torch.Tensor | tuple:
        h = _get_h(output)
        x = h.detach().to(_compute_dtype(h)).requires_grad_(True)
        activation["x"] = x
        return _set_h(output, x.to(h.dtype))

    handle = block(model, layer).register_forward_hook(hook)

    try:
        with torch.enable_grad():
            yield activation
    finally:
        handle.remove()


@contextmanager
def ablate_everywhere(model: PreTrainedModel, P: np.ndarray) -> Iterator[None]:
    """
    Directional ablation as in "Refusal in Language Models Is Mediated by a Single Direction" (Section 2.4): h -> P @ h with P = I - r_hat r_hat^T, at every residual-stream activation of every layer and position
    As in its code (github.com/andyrdt/refusal_direction, Apache-2.0), hooks on the input of every block and on the output of every attention and MLP module, so nothing written to the residual stream keeps the r_hat component
    Not combinable with edit at the same time (the per-layer once-only guard does not cover these hooks)
    """
    device = next(model.parameters()).device
    P_t = torch.as_tensor(P, dtype=torch.float64, device=device)

    def project(h: torch.Tensor) -> torch.Tensor:
        dtype = _compute_dtype(h)
        return (h.to(dtype) @ P_t.T.to(dtype)).to(h.dtype)

    def pre_hook(module: nn.Module, args: tuple) -> tuple:
        return (project(args[0]), *args[1:])

    def hook(module: nn.Module, args: tuple, output: torch.Tensor | tuple) -> torch.Tensor | tuple:
        return _set_h(output, project(_get_h(output)))

    handles = []
    for b in blocks(model):
        handles.append(b.register_forward_pre_hook(pre_hook))
        handles.append(b.self_attn.register_forward_hook(hook))
        handles.append(b.mlp.register_forward_hook(hook))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


# Logits o at the last prompt position T, shape (batch, |V|). The batch must be padded on the left
def last_logits(model: PreTrainedModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(**batch, logits_to_keep=1, use_cache=False)
    o = out.logits[:, -1, :]

    return o.to(_compute_dtype(o))
