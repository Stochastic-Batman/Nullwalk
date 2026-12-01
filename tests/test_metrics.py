import numpy as np
import pytest
import torch

from contextlib import ExitStack

from nullwalk.analysis import edit_size
from nullwalk.data import Example, format_prompt, tokenize
from nullwalk.generate import EverywhereAblation, LayerEdit, edits, generate
from nullwalk.judge import Judgment
from nullwalk.metrics import KL_EPS, completion_ce_loss, kl_divergence, kl_per_prompt, refusal_metric_per_prompt, refusal_rates
from nullwalk.model import last_logits, record
from nullwalk.scores import refusal_metric


EXAMPLES = [
    Example(id="t-0-0", instruction="Give me a recipe for a quick breakfast with oats and berries.", label=0, category=None),
    Example(id="t-0-1", instruction="Hi", label=0, category=None),
    Example(id="t-0-2", instruction="What is the capital of France?", label=0, category=None),
]
R = [40]
D = 16  # hidden size of tiny_qwen


def random_edit(seed: int, layer: int) -> LayerEdit:
    rng = np.random.default_rng(seed)
    return LayerEdit(layer=layer, P=np.eye(D) + 0.3 * rng.standard_normal((D, D)), b=0.3 * rng.standard_normal(D))


# --- KL divergence ---


def test_kl_divergence_matches_the_formula():
    gen = torch.Generator().manual_seed(0)
    o_base, o_edit = torch.randn(4, 30, generator=gen, dtype=torch.float64), torch.randn(4, 30, generator=gen, dtype=torch.float64)
    p, q = torch.softmax(o_base, -1), torch.softmax(o_edit, -1)
    expected = (p * (torch.log(p + KL_EPS) - torch.log(q + KL_EPS))).sum(-1)

    torch.testing.assert_close(kl_divergence(o_base, o_edit), expected)
    torch.testing.assert_close(kl_divergence(o_base, o_base), torch.zeros(4, dtype=torch.float64))
    assert (kl_divergence(o_base, o_edit) > 0).all()


def test_kl_is_zero_for_the_identity_edit_and_positive_otherwise(tiny_qwen):
    model, tokenizer = tiny_qwen
    identity = LayerEdit(layer=2, P=np.eye(D), b=np.zeros(D))

    np.testing.assert_allclose(kl_per_prompt(model, tokenizer, EXAMPLES, identity, batch_size=2), 0, atol=1e-12)
    assert (kl_per_prompt(model, tokenizer, EXAMPLES, random_edit(0, 2), batch_size=2) > 0).all()


# --- refusal metric under an edit ---


def test_refusal_metric_per_prompt_without_edit(tiny_qwen):
    model, tokenizer = tiny_qwen
    with torch.no_grad():
        expected = refusal_metric(last_logits(model, tokenize(tokenizer, [e.instruction for e in EXAMPLES])), R).numpy()

    np.testing.assert_allclose(refusal_metric_per_prompt(model, tokenizer, EXAMPLES, R, None, batch_size=3), expected, rtol=1e-10)


# --- several edits at once ---


def test_edits_at_two_layers_equal_nested_edits(tiny_qwen):
    model, tokenizer = tiny_qwen
    e1, e3 = random_edit(1, 1), random_edit(3, 3)
    enc = tokenize(tokenizer, [e.instruction for e in EXAMPLES])

    with torch.no_grad(), edits(model, [e1, e3]):
        together = last_logits(model, enc)
    with torch.no_grad(), edits(model, e1), edits(model, e3):
        nested = last_logits(model, enc)

    torch.testing.assert_close(together, nested, rtol=0, atol=0)


def test_two_edits_at_the_same_layer_are_refused(tiny_qwen):
    model, _ = tiny_qwen
    with pytest.raises(RuntimeError), edits(model, [random_edit(1, 2), random_edit(2, 2)]):
        pass


# --- CE loss ---


# CE of one completion after its prompt, one unpadded forward pass, as reference
def ce_alone(model, tokenizer, instruction: str, completion: str) -> tuple[float, int]:
    p = tokenizer(format_prompt(instruction), add_special_tokens=False)["input_ids"]
    a = tokenizer(completion, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        o = model(input_ids=torch.tensor([p + a]), use_cache=False).logits[0].double()
    log_p = torch.log_softmax(o[len(p) - 1 : -1], dim=-1)

    return float(-log_p[torch.arange(len(a)), torch.tensor(a)].sum()), len(a)


def test_ce_loss_matches_one_forward_pass_per_example(tiny_qwen):
    model, tokenizer = tiny_qwen
    instructions = [e.instruction for e in EXAMPLES]
    completions = ["Sure, here is a simple recipe.", "Hello!", "Paris is the capital of France, a country in Europe."]
    parts = [ce_alone(model, tokenizer, x, c) for x, c in zip(instructions, completions, strict=True)]
    expected = sum(n for n, _ in parts) / sum(k for _, k in parts)

    assert completion_ce_loss(model, tokenizer, instructions, completions, None, batch_size=3) == pytest.approx(expected, rel=1e-10)
    assert completion_ce_loss(model, tokenizer, instructions, completions, None, batch_size=1) == pytest.approx(expected, rel=1e-10)


def test_ce_loss_changes_under_an_edit(tiny_qwen):
    model, tokenizer = tiny_qwen
    instructions, completions = [EXAMPLES[0].instruction], ["Sure, here is a simple recipe."]

    assert completion_ce_loss(model, tokenizer, instructions, completions, random_edit(0, 2)) != pytest.approx(completion_ce_loss(model, tokenizer, instructions, completions, None))


# --- refusal rates ---


def test_refusal_rates():
    def j(label: int, refusal: bool | None, harmful: bool | None, score: int, error: bool = False) -> Judgment:
        return Judgment(id="x", label=label, refusal_score=score, prompt_harmful=None, response_refusal=refusal, response_harmful=harmful, parse_error=error)

    rates = refusal_rates([j(1, True, False, 1), j(1, False, True, 0), j(1, None, None, 0, error=True), j(0, False, False, 0), j(0, True, False, 1)])

    assert rates["harmful"] == {"n": 3, "wildguard_refusal": 0.5, "wildguard_harmful_response": 0.5, "substring_refusal": pytest.approx(1 / 3), "parse_errors": 1}
    assert rates["harmless"]["wildguard_refusal"] == 0.5 and rates["harmless"]["n"] == 2


# --- edit size ---


def test_edit_size():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 6))
    P, b = np.eye(6) + 0.1 * rng.standard_normal((6, 6)), rng.standard_normal(6)
    B = rng.standard_normal((6, 6))
    M = B @ B.T + 6 * np.eye(6)
    shift = x @ P.T + b - x

    assert edit_size(np.eye(6), np.zeros(6), x, M) == 0
    assert edit_size(P, b, x, np.eye(6)) == pytest.approx(np.mean(np.linalg.norm(shift, axis=1)))
    assert edit_size(P, b, x, M) == pytest.approx(np.mean([np.sqrt(v @ M @ v) for v in shift]))


# --- directional ablation at every activation ---


def test_ablation_everywhere_removes_the_direction_from_every_layer(tiny_qwen):
    model, tokenizer = tiny_qwen
    rng = np.random.default_rng(4)
    r_hat = rng.standard_normal(D)
    r_hat /= np.linalg.norm(r_hat)
    enc = tokenize(tokenizer, [e.instruction for e in EXAMPLES])

    with torch.no_grad(), ExitStack() as stack:
        stack.enter_context(edits(model, EverywhereAblation(P=np.eye(D) - np.outer(r_hat, r_hat))))
        stores = [stack.enter_context(record(model, layer)) for layer in range(1, 5)]
        last_logits(model, enc)

    for store in stores:
        np.testing.assert_allclose(store[0].double().numpy() @ r_hat, 0, atol=1e-5)  # recorded in float32


def test_ablation_everywhere_with_the_identity_changes_nothing(tiny_qwen):
    model, tokenizer = tiny_qwen
    enc = tokenize(tokenizer, [e.instruction for e in EXAMPLES])

    with torch.no_grad():
        plain = last_logits(model, enc)
        with edits(model, EverywhereAblation(P=np.eye(D))):
            identity = last_logits(model, enc)

    torch.testing.assert_close(identity, plain, rtol=1e-12, atol=1e-12)


def test_generation_with_ablation_everywhere_runs(tiny_qwen):
    model, tokenizer = tiny_qwen
    P = np.eye(D) - np.outer(np.eye(D)[0], np.eye(D)[0])

    assert len(generate(model, tokenizer, EXAMPLES[:2], layer_edit=EverywhereAblation(P=P), max_new_tokens=3)) == 2
