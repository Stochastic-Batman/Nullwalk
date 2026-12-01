"""
Readouts on the torch side: gradients of the refusal metric and J-lens vectors

Gradients: g_{i, tau} = gradient of m_i (the refusal metric s at the last prompt position T) with respect to h^(l)_tau, for every post-instruction position tau, from one backward pass per batch

Several layers in one backward pass: the first requested layer becomes a leaf (leaf in model.py) and the later ones are recorded inside the graph; torch.autograd.grad then returns the gradient at all of them

Prompts in a batch do not interact, so the gradient of the sum of s over the batch gives every prompt's own gradient

J-lens ("Verbalizable Representations Form a Global Workspace in Language Models"), restricted to the last prompt position: j_t = E_i[(d h^(L)_T / d h^(l)_T)^T u_t], the average over prompts of the gradient of u_t^T h^(L)_T with respect to h^(l)_T

h^(L) is the pre-norm residual stream after the last block (the final norm is not part of the J-lens)

One backward pass per token and batch, no d x d Jacobian is ever formed

Arrays are returned in NumPy. all eraser math happens on them in NumPy

LLM Usage:
    1. I used Claude to add the data types to the function signatures
    2. For method "gradients", with ExitStack() as stack part was written by Claude, but once I figured out how it works, I wrote the corresponding part in "jlens_vectors"
"""

import numpy as np
import torch

from collections.abc import Sequence
from contextlib import ExitStack
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.data import Example, batches, n_post_instruction, tokenize
from nullwalk.model import last_logits, leaf, n_layers, record, unembedding
from nullwalk.scores import refusal_metric


# g_{i, tau} at the post-instruction positions for each requested layer: one array (n, n_post, d) per layer, rows in the order of examples
def gradients(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], layers: Sequence[int], R: Sequence[int], batch_size: int = 8) -> dict[int, np.ndarray]:
    layers = sorted(layers)
    n_post = n_post_instruction(tokenizer)
    chunks: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}

    for batch in batches(examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch])

        with ExitStack() as stack:
            activation = stack.enter_context(leaf(model, layers[0]))
            stores = {layer: stack.enter_context(record(model, layer, keep_graph=True)) for layer in layers[1:]}
            s_o = refusal_metric(last_logits(model, enc), R)
            hs = [activation["x"]] + [stores[layer][0] for layer in layers[1:]]
            gs = torch.autograd.grad(s_o.sum(), hs)

        for layer, g in zip(layers, gs, strict=True):
            chunks[layer].append(g[:, -n_post:, :].float().cpu().numpy())

    return {layer: np.concatenate(chunks[layer]) for layer in layers}


# J-lens vectors j_t at layer l for the given tokens, shape (len(tokens), d), averaged over the examples at the last prompt position
def jlens_vectors(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], layer: int, tokens: Sequence[int], batch_size: int = 8) -> np.ndarray:
    L = n_layers(model)
    U = unembedding(model)
    j_sum = np.zeros((len(tokens), model.config.hidden_size))

    for batch in batches(examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch])

        with ExitStack() as stack:
            activation = stack.enter_context(leaf(model, layer))
            store = stack.enter_context(record(model, L, positions=slice(-1, None), keep_graph=True)) if layer < L else None
            last_logits(model, enc)
            h_L = store[0][:, 0, :] if store is not None else activation["x"][:, -1, :]

            for k, t in enumerate(tokens):
                (g,) = torch.autograd.grad((h_L.float() @ U[t].float()).sum(), activation["x"], retain_graph=k < len(tokens) - 1)
                j_sum[k] += g[:, -1, :].double().sum(dim=0).cpu().numpy()

    return j_sum / len(examples)
