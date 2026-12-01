import pytest
import torch

from pathlib import Path
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from nullwalk.data import prepare_tokenizer


QWEN_SMALL = Path("models/qwen2.5-0.5b")


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """The real Qwen2.5 tokenizer (no weights are loaded); skipped if the model is not installed."""
    if not (QWEN_SMALL / "tokenizer_config.json").is_file():
        pytest.skip(f"{QWEN_SMALL} not installed")

    return prepare_tokenizer(AutoTokenizer.from_pretrained(QWEN_SMALL))


@pytest.fixture(scope="session")
def tiny_model():
    """A tiny randomly initialized Qwen2 model in float64: same architecture and hooks as the real ones, fast and exact."""
    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True)
    torch.manual_seed(0)  # weight initialization only; library code never relies on global random state
    model = Qwen2ForCausalLM(config).double().eval()
    model.requires_grad_(False)

    return model


def random_batch(seed: int, batch: int, length: int, vocab: int = 64, pad_left: tuple[int, ...] = ()) -> dict[str, torch.Tensor]:
    """Random token ids with left padding: row i gets pad_left[i] padded positions (attention_mask 0)."""
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, vocab, (batch, length), generator=gen)
    attention_mask = torch.ones(batch, length, dtype=torch.long)

    for i, n_pad in enumerate(pad_left):
        input_ids[i, :n_pad] = 0
        attention_mask[i, :n_pad] = 0

    return {"input_ids": input_ids, "attention_mask": attention_mask}


@pytest.fixture(scope="session")
def tiny_qwen(qwen_tokenizer):
    """A tiny random Qwen2 model with the real Qwen2.5 vocabulary, in float64, together with the real tokenizer, so data.tokenize works on it"""
    config = Qwen2Config(vocab_size=len(qwen_tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
    torch.manual_seed(1)  # weight initialization only
    model = Qwen2ForCausalLM(config).double().eval()
    model.requires_grad_(False)

    return model, qwen_tokenizer
