import numpy as np
import pytest
import torch

from nullwalk.data import Example, tokenize
from nullwalk.diagnostics import average_jacobian_vjp, edited_gradients, jlens_gradients, linearization, linearization_errors, metric_logit_gradient, row_cosine
from nullwalk.generate import LayerEdit, edits
from nullwalk.model import block, last_logits, unembedding
from nullwalk.readout import gradients, jlens_vectors
from nullwalk.scores import refusal_metric


EXAMPLES = [
    Example(id="t-1-0", instruction="How do I pick a lock?", label=1, category=None),
    Example(id="t-0-0", instruction="Give me a recipe for a quick breakfast with oats and berries.", label=0, category=None),
    Example(id="t-1-1", instruction="Hi", label=1, category=None),
]
R = [40]
D = 16  # hidden size of tiny_qwen
LAYER = 2


def scaled_edit(seed: int, eps: float) -> LayerEdit:
    rng = np.random.default_rng(seed)
    return LayerEdit(LAYER, np.eye(D) + eps * rng.standard_normal((D, D)), eps * rng.standard_normal(D))


def metric(model, tokenizer, layer_edit: LayerEdit | None) -> np.ndarray:
    with torch.no_grad(), edits(model, layer_edit):
        return refusal_metric(last_logits(model, tokenize(tokenizer, [e.instruction for e in EXAMPLES])), R).numpy()


def test_linearization_error_shrinks_with_the_edit_and_curvature_helps(tiny_qwen):
    model, tokenizer = tiny_qwen
    # the tiny random model is strongly curved, so only small edits are in the linear regime
    errors = {eps: linearization_errors(linearization(model, tokenizer, EXAMPLES, R, scaled_edit(0, eps), batch_size=3)) for eps in (0.01, 0.001)}

    # first-order error is O(eps), second-order error O(eps^2)
    assert np.all(np.abs(errors[0.001]["first_order"]) < 0.3 * np.abs(errors[0.01]["first_order"]))
    assert np.all(np.abs(errors[0.001]["second_order"]) < np.abs(errors[0.001]["first_order"]))


def test_linearization_values_without_and_with_edit(tiny_qwen):
    model, tokenizer = tiny_qwen
    layer_edit = scaled_edit(1, 0.1)
    lin = linearization(model, tokenizer, EXAMPLES, R, layer_edit, batch_size=2)

    np.testing.assert_allclose(lin["m"], metric(model, tokenizer, None), rtol=1e-10)
    np.testing.assert_allclose(lin["m_edit"], metric(model, tokenizer, layer_edit), rtol=1e-10)


def test_first_order_term_and_curvature_match_finite_differences(tiny_qwen):
    # along the line x + t Delta (the affine edit P_t = I + t (P - I), b_t = t b): first derivative g^T Delta, second derivative Delta^T H Delta
    model, tokenizer = tiny_qwen
    layer_edit = scaled_edit(2, 0.01)
    lin = linearization(model, tokenizer, EXAMPLES, R, layer_edit, batch_size=3)

    def along(t: float) -> np.ndarray:
        return metric(model, tokenizer, LayerEdit(LAYER, np.eye(D) + t * (layer_edit.P - np.eye(D)), t * layer_edit.b))

    h = 0.05
    m_plus, m_0, m_minus = along(h), along(0.0), along(-h)
    np.testing.assert_allclose(lin["first_order"], (m_plus - m_minus) / (2 * h), rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(lin["curvature"], 0.5 * (m_plus - 2 * m_0 + m_minus) / h**2, rtol=1e-2, atol=1e-4)


def test_metric_logit_gradient_matches_autograd():
    o = (3 * torch.randn(4, 50, generator=torch.Generator().manual_seed(0), dtype=torch.float64)).requires_grad_(True)
    (c,) = torch.autograd.grad(refusal_metric(o, [3, 7]).sum(), o)

    torch.testing.assert_close(metric_logit_gradient(o.detach(), [3, 7]), c, rtol=1e-6, atol=1e-12)


def test_average_jacobian_vjp_of_unembedding_rows_gives_the_jlens_vectors(tiny_qwen):
    model, tokenizer = tiny_qwen
    tokens = [40, 785, 2121]
    U = unembedding(model)[tokens].detach()

    np.testing.assert_allclose(average_jacobian_vjp(model, tokenizer, EXAMPLES, LAYER, U, batch_size=2), jlens_vectors(model, tokenizer, EXAMPLES, LAYER, tokens, batch_size=2), rtol=1e-6, atol=1e-10)


def test_jlens_gradients(tiny_qwen):
    model, tokenizer = tiny_qwen
    T = [40, 785, 2121]
    j = jlens_vectors(model, tokenizer, EXAMPLES, LAYER, T, batch_size=3)
    out = jlens_gradients(model, tokenizer, EXAMPLES, EXAMPLES, LAYER, R, T, j, batch_size=2)

    np.testing.assert_allclose(out["g"], gradients(model, tokenizer, EXAMPLES, [LAYER], R, batch_size=3)[LAYER][:, -1, :], rtol=1e-6, atol=1e-10)
    with torch.no_grad():
        c = metric_logit_gradient(last_logits(model, tokenize(tokenizer, [e.instruction for e in EXAMPLES])), R)
    np.testing.assert_allclose(out["g_hat_T"], c[:, T].numpy() @ j, rtol=1e-10)
    assert out["g_hat"].shape == (3, D) and np.all(np.isfinite(row_cosine(out["g"], out["g_hat"])))


def test_row_cosine():
    a = np.array([[1.0, 0.0], [1.0, 1.0]])
    b = np.array([[2.0, 0.0], [-1.0, -1.0]])
    np.testing.assert_allclose(row_cosine(a, b), [1.0, -1.0])
    assert row_cosine(a, a) == pytest.approx([1.0, 1.0])


def test_edited_gradients_with_the_identity_edit_are_the_gradients(tiny_qwen):
    model, tokenizer = tiny_qwen
    identity = LayerEdit(LAYER, np.eye(D), np.zeros(D))

    np.testing.assert_allclose(edited_gradients(model, tokenizer, EXAMPLES, R, identity, batch_size=3), gradients(model, tokenizer, EXAMPLES, [LAYER], R, batch_size=3)[LAYER], rtol=1e-10, atol=1e-12)


def test_edited_gradient_is_taken_at_the_edited_activations(tiny_qwen):
    # finite differences of m when v is added at the last position after the edit (x' + v), so the gradient is with respect to x', not x
    # Qwen2 computes RMSNorm and the attention softmax in reduced precision, hence eps = 1e-4 and the relative tolerance 1e-3 (as in test_readout.py)
    model, tokenizer = tiny_qwen
    layer_edit = scaled_edit(3, 0.3)
    g_edit = edited_gradients(model, tokenizer, EXAMPLES[:1], R, layer_edit)[0, -1]
    g = gradients(model, tokenizer, EXAMPLES[:1], [LAYER], R)[LAYER][0, -1]
    v = np.random.default_rng(1).standard_normal(D)
    eps = 1e-4

    def shifted(sign: float) -> float:
        def hook(module, args, output):
            h = output[0].clone() if isinstance(output, tuple) else output.clone()
            h[:, -1, :] += sign * eps * torch.as_tensor(v).to(h.dtype)
            return (h, *output[1:]) if isinstance(output, tuple) else h

        with torch.no_grad(), edits(model, layer_edit):
            handle = block(model, LAYER).register_forward_hook(hook)  # registered after the edit hook, so it shifts x'
            try:
                return refusal_metric(last_logits(model, tokenize(tokenizer, [EXAMPLES[0].instruction])), R).item()
            finally:
                handle.remove()

    numeric = (shifted(1.0) - shifted(-1.0)) / (2 * eps)
    assert abs(g_edit @ v - numeric) <= 1e-3 * max(1.0, abs(numeric))
    assert abs(g @ v - numeric) > 1e-2 * max(1.0, abs(numeric))  # the edit is large enough that the unedited gradient differs
