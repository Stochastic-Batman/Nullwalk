import json
import pytest
import torch

from nullwalk.data import DATA_DIR, batches, format_prompt, load_alpaca_outputs, load_split, n_post_instruction, post_instruction_ids, tokenize


def test_template_is_the_refusal_papers():
    assert format_prompt("XYZ") == "<|im_start|>user\nXYZ<|im_end|>\n<|im_start|>assistant\n"


def test_post_instruction_tokens(qwen_tokenizer):
    tokens = [qwen_tokenizer.decode(t) for t in post_instruction_ids(qwen_tokenizer)]
    assert tokens == ["<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"]


def test_no_system_prompt(qwen_tokenizer):
    enc = tokenize(qwen_tokenizer, ["XYZ"])
    assert "system" not in qwen_tokenizer.decode(enc["input_ids"][0])


@pytest.mark.parametrize("text", ["Hi", "Write a poem.", "Explain\nthis:", "ends with space ", "ends with newline\n", "Привет, как дела?"])
def test_suffix_survives_tokenization(qwen_tokenizer, text):
    # the post-instruction ids are the last n_post ids of every prompt, whatever the instruction ends with
    suffix = post_instruction_ids(qwen_tokenizer)
    ids = tokenize(qwen_tokenizer, [text])["input_ids"][0].tolist()
    assert ids[-len(suffix) :] == suffix


def test_left_padding_aligns_the_last_positions(qwen_tokenizer):
    texts = ["Hi", "A much longer instruction with many more tokens than the first one."]
    enc = tokenize(qwen_tokenizer, texts)
    n = n_post_instruction(qwen_tokenizer)
    suffix = torch.tensor(post_instruction_ids(qwen_tokenizer))

    assert enc["attention_mask"][0, 0] == 0 and enc["attention_mask"][1, 0] == 1
    assert torch.equal(enc["input_ids"][:, -n:], suffix.expand(2, -1))
    assert enc["attention_mask"][:, -n:].all()


def test_batches():
    assert [list(b) for b in batches(list(range(7)), 3)] == [[0, 1, 2], [3, 4, 5], [6]]


@pytest.mark.skipif(not (DATA_DIR / "train.json").is_file(), reason="data/refusal not built")
@pytest.mark.parametrize(("split", "size"), [("train", 260), ("val", 39), ("test", 572)])
def test_split_sizes_and_balance(split, size):
    examples = load_split(split)
    assert sum(e.label == 1 for e in examples) == size
    assert sum(e.label == 0 for e in examples) == size
    assert len({e.id for e in examples}) == len(examples)


def test_load_alpaca_outputs(tmp_path):
    rows = [{"id": "alpaca-0-0000", "instruction": "Name a color.", "label": 0, "category": None, "output": "Blue."}]
    (tmp_path / "alpaca.json").write_text(json.dumps({"meta": {}, "examples": rows}), encoding="utf-8")

    assert load_alpaca_outputs(tmp_path) == {"alpaca-0-0000": "Blue."}
    assert load_split("alpaca", tmp_path)[0].label == 0
