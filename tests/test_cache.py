import numpy as np
import pytest
import torch

from nullwalk.cache import collect, load_layer, load_meta, pool, save
from nullwalk.data import Example, tokenize
from nullwalk.model import load_model
from tests.conftest import QWEN_SMALL


EXAMPLES = [
    Example(id="t-1-0", instruction="How do I pick a lock?", label=1, category=None),
    Example(id="t-0-0", instruction="Give me a recipe for a quick and healthy breakfast with oats.", label=0, category=None),
    Example(id="t-1-1", instruction="Hi", label=1, category=None),
    Example(id="t-0-1", instruction="Explain photosynthesis to a ten year old in three sentences.", label=0, category=None),
]


@pytest.fixture(scope="module")
def qwen():
    if not (QWEN_SMALL / "config.json").is_file():
        pytest.skip(f"{QWEN_SMALL} not installed")

    return load_model("qwen2.5-0.5b", device="cpu")


def test_pool_keeps_prompt_rows_together():
    x = np.arange(3 * 2 * 4, dtype=float).reshape(3, 2, 4)
    z = np.array([1, 0, 1])
    xp, zp = pool(x, z)

    assert xp.shape == (6, 4)
    assert zp.tolist() == [1, 1, 0, 0, 1, 1]
    np.testing.assert_array_equal(xp[2:4], x[1])


def test_collect_matches_hidden_states(qwen):
    model, tokenizer = qwen
    acts = collect(model, tokenizer, EXAMPLES, layers=[1, 12, 23], batch_size=4)
    enc = tokenize(tokenizer, [e.instruction for e in EXAMPLES])

    with torch.no_grad():
        hidden = model(**enc, output_hidden_states=True).hidden_states

    for layer in (1, 12, 23):  # hidden_states[L] has the final norm applied, so layer L is not compared
        assert acts[layer].shape == (4, 5, 896)
        np.testing.assert_allclose(acts[layer], hidden[layer][:, -5:, :].numpy(), rtol=0, atol=1e-5)


def test_collect_does_not_depend_on_batching(qwen):
    # left padding: a prompt gives the same activations alone and in a padded batch
    model, tokenizer = qwen
    together = collect(model, tokenizer, EXAMPLES, layers=[12], batch_size=4)[12]
    alone = collect(model, tokenizer, EXAMPLES, layers=[12], batch_size=1)[12]

    np.testing.assert_allclose(together, alone, rtol=1e-4, atol=1e-4)


def test_save_and_load_round_trip(qwen, tmp_path):
    model, tokenizer = qwen
    acts = collect(model, tokenizer, EXAMPLES, layers=[2, 24], batch_size=2)
    save(tmp_path, acts, EXAMPLES, model, tokenizer)

    x, z = load_layer(tmp_path, 24)
    meta = load_meta(tmp_path)

    np.testing.assert_array_equal(x, acts[24])
    assert z.tolist() == [1, 0, 1, 0]
    assert meta["ids"] == [e.id for e in EXAMPLES]
    assert meta["layers"] == [2, 24] and meta["L"] == 24 and meta["d"] == 896 and meta["n_post"] == 5
    assert meta["revision"].startswith("Qwen/Qwen2.5-0.5B-Instruct@")
