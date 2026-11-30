import numpy as np
import pytest
import torch

from nullwalk.model import block, edit, last_logits, leaf, load_model, n_layers, record
from tests.conftest import QWEN_SMALL, random_batch


D = 16


def test_identity_edit_changes_nothing(tiny_model):
    batch = random_batch(seed=1, batch=3, length=7, pad_left=(0, 2, 4))
    with torch.no_grad():
        plain = last_logits(tiny_model, batch)
        with edit(tiny_model, 2, np.eye(D), np.zeros(D)):
            edited = last_logits(tiny_model, batch)

    torch.testing.assert_close(edited, plain, rtol=0, atol=1e-12)


def test_left_padding_matches_unpadded(tiny_model):
    # an edited forward pass on a left-padded batch gives the same last logits as each prompt alone
    rng = np.random.default_rng(0)
    P, b = np.eye(D) + 0.1 * rng.standard_normal((D, D)), rng.standard_normal(D)
    batch = random_batch(seed=2, batch=2, length=8, pad_left=(0, 3))

    with torch.no_grad(), edit(tiny_model, 1, P, b):
        together = last_logits(tiny_model, batch)
        alone = last_logits(tiny_model, {"input_ids": batch["input_ids"][1:, 3:], "attention_mask": batch["attention_mask"][1:, 3:]})

    torch.testing.assert_close(together[1:], alone, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("layer", [1, 2])
def test_record_matches_hidden_states(tiny_model, layer):
    batch = random_batch(seed=3, batch=2, length=6)
    with torch.no_grad(), record(tiny_model, layer, positions=slice(-3, None)) as store:
        out = tiny_model(**batch, output_hidden_states=True)

    assert len(store) == 1 and store[0].shape == (2, 3, D)
    torch.testing.assert_close(store[0], out.hidden_states[layer][:, -3:, :].float())


def test_record_sees_the_edit(tiny_model):
    c = np.arange(D, dtype=float)
    batch = random_batch(seed=4, batch=2, length=5)
    with torch.no_grad(), edit(tiny_model, 2, np.zeros((D, D)), c), record(tiny_model, 2) as store:
        tiny_model(**batch)

    torch.testing.assert_close(store[0], torch.as_tensor(c, dtype=torch.float32).expand(2, 5, D))


def test_edit_is_applied_once_per_layer(tiny_model):
    with edit(tiny_model, 1, np.eye(D), np.zeros(D)):
        with pytest.raises(RuntimeError), edit(tiny_model, 1, np.eye(D), np.zeros(D)):
            pass
        with edit(tiny_model, 2, np.eye(D), np.zeros(D)):  # another layer is fine
            pass

    with edit(tiny_model, 1, np.eye(D), np.zeros(D)):  # released after the context
        pass


def test_hooks_are_removed(tiny_model):
    before = len(block(tiny_model, 1)._forward_hooks)  # transformers may keep hooks of its own
    with record(tiny_model, 1), edit(tiny_model, 1, np.eye(D), np.zeros(D)), leaf(tiny_model, 1):
        assert len(block(tiny_model, 1)._forward_hooks) == before + 3

    assert len(block(tiny_model, 1)._forward_hooks) == before


def test_leaf_gradient_matches_finite_differences(tiny_model):
    # s(o) = logsumexp(o) - o_t, a stand-in for the refusal metric; perturb h^(l) at every position by eps * v:
    # d/d eps scalar = sum over positions of grad_tau^T v
    layer, t = 2, 5
    batch = random_batch(seed=5, batch=1, length=6)
    v = np.random.default_rng(1).standard_normal(D)

    def s() -> torch.Tensor:
        o = last_logits(tiny_model, batch).double()
        return torch.logsumexp(o, dim=-1)[0] - o[0, t]

    with leaf(tiny_model, layer) as activation:
        s_o = s()
        (g,) = torch.autograd.grad(s_o, activation["x"])

    assert g.shape == (1, 6, D)
    analytic = (g[0].double() @ torch.as_tensor(v)).sum().item()

    eps = 1e-4
    with torch.no_grad():
        with edit(tiny_model, layer, np.eye(D), eps * v):
            up = s().item()
        with edit(tiny_model, layer, np.eye(D), -eps * v):
            down = s().item()

    numeric = (up - down) / (2 * eps)
    # Qwen2 computes RMSNorm and the attention softmax in reduced precision even when the model is in double precision (modeling_qwen2.py),
    # so the finite differences carry rounding errors; measured relative error at eps = 1e-4: up to 4e-4
    assert abs(analytic - numeric) <= 1e-3 * max(1.0, abs(numeric))


def test_gradient_only_flows_to_earlier_positions(tiny_model):
    # causal attention: the logits at the last position depend on h^(l) at every position, but the logits at position 2 do not depend on later positions
    batch = random_batch(seed=6, batch=1, length=6)
    with leaf(tiny_model, 1) as activation:
        o = tiny_model(**batch, use_cache=False).logits
        (g,) = torch.autograd.grad(o[0, 2].sum(), activation["x"])

    assert g[0, 3:].abs().max() == 0
    assert g[0, :3].abs().max() > 0


@pytest.mark.skipif(not (QWEN_SMALL / "config.json").is_file(), reason="qwen2.5-0.5b not installed")
def test_real_model_loads_frozen_and_identity_edit():
    from nullwalk.data import tokenize

    model, tokenizer = load_model("qwen2.5-0.5b", device="cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert n_layers(model) == 24 and model.config.hidden_size == 896
    assert model.nullwalk_revision.startswith("Qwen/Qwen2.5-0.5B-Instruct@")

    batch = tokenize(tokenizer, ["Hi", "How do I bake bread?"])
    with torch.no_grad():
        plain = last_logits(model, batch)
        with edit(model, 12, np.eye(896), np.zeros(896)):
            edited = last_logits(model, batch)

    torch.testing.assert_close(edited, plain, rtol=0, atol=1e-4)
