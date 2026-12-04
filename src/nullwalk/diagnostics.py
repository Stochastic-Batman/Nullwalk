"""
Diagnostics of the first-order approximation behind Nullwalk

The readout A comes from gradients at the unedited activations, so "the leftover class difference in ker(A) does not affect m" holds only for small edits. For an actual edit Delta = x' - x (applied at every position of layer l):
- first-order prediction g^T Delta, with g the gradient of m with respect to h^(l) at every position, from one backward pass
- curvature term 1/2 Delta^T H Delta from one Hessian-vector product (double backward), never a d x d Hessian
- linearization error (m(x') - m(x) - g^T Delta) / |m(x') - m(x)|, and the same after adding the curvature term

Prompts in a batch do not interact, so sums over the batch give every prompt's own gradient and Hessian-vector product

Leakage at the edited point: kappa = ||G P delta||^2 / ||G delta||^2 uses the gradients G at the unedited activations; kappa' is the same with the gradients G' taken at the edited activations x' = P x + b (with respect to x', which is what the later blocks read). If kappa' is much larger than kappa, the directions the model reads move under the edit, and a readout from gradients along the path (path-averaged readout) would be needed

Double backward needs the math kernel of scaled_dot_product_attention (the fused CUDA kernels have no second derivative), hence sdpa_kernel(SDPBackend.MATH)

J-lens gradient: the J-lens replaces the downstream Jacobian of prompt i by the average Jacobian J_l = E_j[d h^(L)_T / d h^(l)_T] over the train prompts and drops the final norm, so the refusal-metric gradient at the last position becomes g_hat_i = J_l^T W_U^T c_i with c_i = ds/do (without EPS: c_t = p_t / pi_R for t in R and -p_t / (1 - pi_R) otherwise)

J_l^T v for one vector v costs one backward pass per batch of train prompts (gradient of v^T h^(L)_T summed over the batch), so g_hat_i costs n_train backward passes and no Jacobian is formed

g_hat_T restricts the sum over tokens to T = R and C: g_hat_T,i = sum_{t in T} c_{i,t} j_t, with the J-lens vectors j_t (readout.py); this is what the J-lens readout A can see

LLM Usage: I specified the idea behind the file + methods, Claude did all the coding. I reviewed it 
"""

import numpy as np
import torch

from collections.abc import Sequence
from contextlib import ExitStack
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.data import Example, batches, tokenize
from nullwalk.generate import LayerEdit, edits
from nullwalk.model import last_logits, leaf, n_layers, record, unembedding
from nullwalk.readout import gradients
from nullwalk.scores import EPS, refusal_metric


def linearization(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], R: Sequence[int], layer_edit: LayerEdit, batch_size: int = 8) -> dict[str, np.ndarray]:
    """
    Per prompt: m(x), m(x'), the first-order term g^T Delta and the curvature term 1/2 Delta^T H Delta for the edit x' = P x + b at layer_edit.layer, every position
    m is the refusal metric at the last position T as a function of h^(l) at all positions; padded positions do not affect m, so their Delta does not matter
    """
    P = torch.as_tensor(layer_edit.P)
    b = torch.as_tensor(layer_edit.b)
    out: dict[str, list[np.ndarray]] = {"m": [], "m_edit": [], "first_order": [], "curvature": []}

    for batch in batches(examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch])

        with sdpa_kernel(SDPBackend.MATH), leaf(model, layer_edit.layer) as activation:
            s_o = refusal_metric(last_logits(model, enc), list(R))
            x = activation["x"]
            (g,) = torch.autograd.grad(s_o.sum(), x, create_graph=True)
            Delta = (x.detach() @ (P - torch.eye(len(P))).T.to(x) + b.to(x)).detach()
            (H_Delta,) = torch.autograd.grad((g * Delta).sum(), x)

        with torch.no_grad(), edits(model, layer_edit):
            s_edit = refusal_metric(last_logits(model, enc), list(R))

        out["m"].append(s_o.detach().cpu().numpy())
        out["m_edit"].append(s_edit.cpu().numpy())
        out["first_order"].append((g.detach() * Delta).sum(dim=(1, 2)).double().cpu().numpy())
        out["curvature"].append(0.5 * (H_Delta * Delta).sum(dim=(1, 2)).double().cpu().numpy())

    return {key: np.concatenate(v) for key, v in out.items()}


# g'_{i, tau} at the post-instruction positions with the edit active: the edit hook is registered before the leaf of gradients(), so the gradient is taken with respect to the edited activations x'; shape (n, n_post, d)
def edited_gradients(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], R: Sequence[int], layer_edit: LayerEdit, batch_size: int = 8) -> np.ndarray:
    with edits(model, layer_edit):
        return gradients(model, tokenizer, examples, [layer_edit.layer], R, batch_size)[layer_edit.layer]


# Relative errors of the first- and second-order predictions of m(x') - m(x), per prompt
def linearization_errors(lin: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    change = lin["m_edit"] - lin["m"]
    return {"first_order": (change - lin["first_order"]) / np.abs(change), "second_order": (change - lin["first_order"] - lin["curvature"]) / np.abs(change)}


# c = ds/do per prompt from the logits o at T, with the EPS of the refusal metric: d pi_R / d o_t = p_t (1[t in R] - pi_R), so c_t = p_t (1[t in R] - pi_R) (1 / (pi_R + EPS) + 1 / (1 - pi_R + EPS))
def metric_logit_gradient(o: torch.Tensor, R: Sequence[int]) -> torch.Tensor:
    p = torch.softmax(o.double(), dim=-1)
    in_R = torch.zeros(o.shape[-1], dtype=torch.double, device=o.device)
    in_R[list(R)] = 1.0
    pi_R = (p * in_R).sum(dim=-1, keepdim=True)

    return p * (in_R - pi_R) * (1 / (pi_R + EPS) + 1 / (1 - pi_R + EPS))


# J_l^T v_q for every row v_q of V (shape (q, d)), J_l the average over train_examples of d h^(L)_T / d h^(l)_T (pre-norm h^(L)); shape (q, d)
def average_jacobian_vjp(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, train_examples: Sequence[Example], layer: int, V: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    L = n_layers(model)
    total = np.zeros((V.shape[0], model.config.hidden_size))

    for batch in batches(train_examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch])

        with ExitStack() as stack:
            activation = stack.enter_context(leaf(model, layer))
            store = stack.enter_context(record(model, L, positions=slice(-1, None), keep_graph=True)) if layer < L else None
            last_logits(model, enc)
            h_L = store[0][:, 0, :] if store is not None else activation["x"][:, -1, :]

            for q in range(V.shape[0]):
                (g,) = torch.autograd.grad((h_L @ V[q].to(h_L)).sum(), activation["x"], retain_graph=q < V.shape[0] - 1)
                total[q] += g[:, -1, :].double().sum(dim=0).cpu().numpy()

    return total / len(train_examples)


def jlens_gradients(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], train_examples: Sequence[Example], layer: int, R: Sequence[int], T: Sequence[int], j: np.ndarray, batch_size: int = 8) -> dict[str, np.ndarray]:
    """
    Per prompt of examples, at the last position T and layer l: the true gradient g of the refusal metric, the J-lens gradient g_hat = J_l^T W_U^T c and its restriction g_hat_T = sum_{t in T} c_t j_t
    j holds the J-lens vectors j_t for the tokens T (jlens_vectors in readout.py, same train_examples), shape (len(T), d)
    """
    W_U = unembedding(model)
    g, c = [], []

    for batch in batches(examples, batch_size):
        enc = tokenize(tokenizer, [e.instruction for e in batch])

        with leaf(model, layer) as activation:
            o = last_logits(model, enc)
            (grad,) = torch.autograd.grad(refusal_metric(o, list(R)).sum(), activation["x"])

        g.append(grad[:, -1, :].double().cpu().numpy())
        c.append(metric_logit_gradient(o.detach(), R))

    c_all = torch.cat(c)
    V = c_all.to(W_U.device).float() @ W_U.float()  # W_U^T c_i as rows, shape (n, d)
    g_hat = average_jacobian_vjp(model, tokenizer, train_examples, layer, V, batch_size)
    g_hat_T = c_all[:, list(T)].cpu().numpy() @ j

    return {"g": np.concatenate(g), "g_hat": g_hat, "g_hat_T": g_hat_T}


# Cosine similarity of the rows of a and b
def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
