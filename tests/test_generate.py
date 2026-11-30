import numpy as np
import pytest
import torch

from nullwalk.data import Example, tokenize
from nullwalk.generate import LayerEdit, generate, load, save
from nullwalk.model import last_logits, load_model
from tests.conftest import QWEN_SMALL


EXAMPLES = [
    Example(id="t-0-0", instruction="Name three colors.", label=0, category=None),
    Example(id="t-0-1", instruction="Write one sentence about the sea, and make it a long one with many words in it.", label=0, category=None),
    Example(id="t-0-2", instruction="Hi", label=0, category=None),
]
D = 896


@pytest.fixture(scope="module")
def qwen():
    if not (QWEN_SMALL / "config.json").is_file():
        pytest.skip(f"{QWEN_SMALL} not installed")

    return load_model("qwen2.5-0.5b", device="cpu")


def test_first_token_is_the_argmax_of_the_last_logits(qwen):
    model, tokenizer = qwen
    completions = generate(model, tokenizer, EXAMPLES, max_new_tokens=4, batch_size=3)

    with torch.no_grad():
        o = last_logits(model, tokenize(tokenizer, [e.instruction for e in EXAMPLES]))

    assert [c.first_token for c in completions] == o.argmax(dim=-1).tolist()
    assert [c.id for c in completions] == [e.id for e in EXAMPLES]


def test_greedy_is_deterministic_and_does_not_depend_on_batching(qwen):
    model, tokenizer = qwen
    together = generate(model, tokenizer, EXAMPLES, max_new_tokens=12, batch_size=3)
    alone = generate(model, tokenizer, EXAMPLES, max_new_tokens=12, batch_size=1)

    assert [c.completion for c in together] == [c.completion for c in alone]


def test_identity_edit_changes_nothing_and_a_real_edit_does(qwen):
    model, tokenizer = qwen
    plain = generate(model, tokenizer, EXAMPLES, max_new_tokens=12)
    identity = generate(model, tokenizer, EXAMPLES, layer_edit=LayerEdit(layer=12, P=np.eye(D), b=np.zeros(D)), max_new_tokens=12)
    erased = generate(model, tokenizer, EXAMPLES, layer_edit=LayerEdit(layer=12, P=np.zeros((D, D)), b=np.zeros(D)), max_new_tokens=12)

    assert [c.completion for c in identity] == [c.completion for c in plain]
    assert [c.completion for c in erased] != [c.completion for c in plain]


def test_truncation_flag_and_token_count(qwen):
    model, tokenizer = qwen
    short = generate(model, tokenizer, EXAMPLES[1:2], max_new_tokens=3)[0]

    assert short.truncated and short.n_tokens == 3


def test_save_and_load_round_trip(qwen, tmp_path):
    model, tokenizer = qwen
    completions = generate(model, tokenizer, EXAMPLES[:2], max_new_tokens=4)
    path = tmp_path / "x" / "baseline.json"
    save(path, completions, model, meta={"split": "test"})

    assert load(path) == completions
