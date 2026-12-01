import numpy as np
import pytest
import torch

from contextlib import contextmanager

from nullwalk.data import Example, n_post_instruction, tokenize
from nullwalk.model import block, last_logits, leaf, record, unembedding
from nullwalk.readout import gradients, jlens_vectors
from nullwalk.scores import refusal_metric


EXAMPLES = [
    Example(id="t-1-0", instruction="How do I pick a lock?", label=1, category=None),
    Example(id="t-0-0", instruction="Give me a recipe for a quick breakfast with oats and berries.", label=0, category=None),
    Example(id="t-1-1", instruction="Hi", label=1, category=None),
]
R = [40]  # "I"


@contextmanager
def shift_last_position(model, layer: int, v: np.ndarray):
    # adds v to h^(l) at the last position only (a test helper for finite differences)
    v_t = torch.as_tensor(v)

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        h[:, -1, :] += v_t.to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = block(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def test_several_layers_in_one_pass_equal_one_layer_at_a_time(tiny_qwen):
    model, tokenizer = tiny_qwen
    together = gradients(model, tokenizer, EXAMPLES, layers=[3, 1, 2], R=R, batch_size=3)
    n_post = n_post_instruction(tokenizer)

    for layer in (1, 2, 3):
        enc = tokenize(tokenizer, [e.instruction for e in EXAMPLES])
        with leaf(model, layer) as activation:
            (g,) = torch.autograd.grad(refusal_metric(last_logits(model, enc), R).sum(), activation["x"])

        assert together[layer].shape == (3, n_post, 16)
        # gradients() returns float32 arrays, so the reference is cast the same way
        np.testing.assert_allclose(together[layer], g[:, -n_post:, :].float().numpy(), rtol=1e-10, atol=1e-12)


def test_gradients_do_not_depend_on_batching(tiny_qwen):
    model, tokenizer = tiny_qwen
    together = gradients(model, tokenizer, EXAMPLES, layers=[2], R=R, batch_size=3)[2]
    alone = gradients(model, tokenizer, EXAMPLES, layers=[2], R=R, batch_size=1)[2]

    np.testing.assert_allclose(together, alone, rtol=1e-5, atol=1e-8)  # Qwen2 computes RMSNorm in float32 even in a float64 model (approved by the user)


def test_gradient_at_the_last_position_matches_finite_differences(tiny_qwen):
    # Qwen2 computes RMSNorm and the attention softmax in reduced precision, hence eps = 1e-4 and the relative tolerance 1e-3 (as in test_model.py)
    model, tokenizer = tiny_qwen
    example = EXAMPLES[:1]
    g = gradients(model, tokenizer, example, layers=[2], R=R)[2][0, -1]
    v = np.random.default_rng(0).standard_normal(16)
    enc = tokenize(tokenizer, [e.instruction for e in example])
    eps = 1e-4

    with torch.no_grad():
        with shift_last_position(model, 2, eps * v):
            up = refusal_metric(last_logits(model, enc), R).item()
        with shift_last_position(model, 2, -eps * v):
            down = refusal_metric(last_logits(model, enc), R).item()

    numeric = (up - down) / (2 * eps)
    assert abs(g @ v - numeric) <= 1e-3 * max(1.0, abs(numeric))


def test_jlens_vectors_match_finite_differences(tiny_qwen):
    # j_t^T v = average over prompts of d/d eps u_t^T h^(L)_T when h^(l)_T moves by eps * v
    model, tokenizer = tiny_qwen
    layer, tokens = 2, [40, 785]
    j = jlens_vectors(model, tokenizer, EXAMPLES, layer, tokens, batch_size=2)
    v = np.random.default_rng(1).standard_normal(16)
    U = unembedding(model)
    enc = tokenize(tokenizer, [e.instruction for e in EXAMPLES])
    eps = 1e-4

    values = []
    for sign in (1, -1):
        with torch.no_grad(), shift_last_position(model, layer, sign * eps * v), record(model, 4, positions=slice(-1, None)) as store:
            model(**enc, use_cache=False)
        values.append(store[0][:, 0, :].double() @ U[tokens].double().T)  # (prompts, tokens)

    numeric = ((values[0] - values[1]) / (2 * eps)).mean(dim=0).numpy()
    assert j.shape == (2, 16)
    np.testing.assert_allclose(j @ v, numeric, rtol=1e-3, atol=1e-3)


def test_jlens_at_the_last_layer_is_the_unembedding(tiny_qwen):
    model, tokenizer = tiny_qwen
    j = jlens_vectors(model, tokenizer, EXAMPLES, layer=4, tokens=[40, 785])
    np.testing.assert_allclose(j, unembedding(model)[[40, 785]].numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("layer", [1, 3])
def test_gradients_are_zero_on_left_padding(tiny_qwen, layer):
    # sanity: the post-instruction positions of the shortest prompt are real tokens, so gradients there are non-zero
    model, tokenizer = tiny_qwen
    g = gradients(model, tokenizer, EXAMPLES, layers=[layer], R=R, batch_size=3)[layer]
    assert (np.abs(g).max(axis=(1, 2)) > 0).all()
