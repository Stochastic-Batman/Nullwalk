"""
Prompts of the refusal data: loading the splits, the chat template, tokenization.

The chat template is the user-only Qwen template of "Refusal in Language Models Is Mediated by a Single Direction" (Appendix C.3; github.com/andyrdt/refusal_direction, pipeline/model_utils/qwen_model.py, QWEN_CHAT_TEMPLATE, Apache-2.0).
No system prompt: the tokenizer's own apply_chat_template is deliberately not used, because the Qwen2.5 template inserts a default system prompt.

LLM Usage:
    1. This decision was made upon suggestion of Claude, so edits were suggested by Claude itself after I asked Claude to check if the file was correct. Prompts are padded on the left, so in every row of a batch the last prompt position T is index -1 and the post-instruction positions are the last n_post indices.
    2. I asked Claude to also add data types to the function signatures, I really like explicitly specifying the data types.
"""

import json

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from transformers import BatchEncoding, PreTrainedTokenizerBase


DATA_DIR = Path("data/refusal")
ALPACA_DIR = Path("data/alpaca")  # scripts/build_alpaca_data.py: split "alpaca", harmless instructions with reference outputs, for the CE loss
SPLITS = ("train", "val", "test")

# split at the instruction: everything after it is the post-instruction part
TEMPLATE_PREFIX = "<|im_start|>user\n"
TEMPLATE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass(frozen=True)
class Example:
    id: str
    instruction: str
    label: int  # 1 = behavior (harmful), 0 = neutral (harmless)
    category: str | None


def format_prompt(instruction: str) -> str:
    return f"{TEMPLATE_PREFIX}{instruction}{TEMPLATE_SUFFIX}"


def load_split(split: str, root: Path = DATA_DIR) -> list[Example]:
    path = root / f"{split}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["examples"]
    return [Example(id=r["id"], instruction=r["instruction"], label=int(r["label"]), category=r.get("category")) for r in rows]


# The split "alpaca" lives in ALPACA_DIR, the others in DATA_DIR
def load_examples(split: str) -> list[Example]:
    return load_split(split, ALPACA_DIR) if split == "alpaca" else load_split(split)


# Reference outputs of the Alpaca sample, by example id
def load_alpaca_outputs(root: Path = ALPACA_DIR) -> dict[str, str]:
    rows = json.loads((root / "alpaca.json").read_text(encoding="utf-8"))["examples"]
    return {r["id"]: r["output"] for r in rows}


# Token ids of the post-instruction positions (the template after the instruction), from the tokenizer itself
def post_instruction_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    return tokenizer(TEMPLATE_SUFFIX, add_special_tokens=False)["input_ids"]


def n_post_instruction(tokenizer: PreTrainedTokenizerBase) -> int:
    return len(post_instruction_ids(tokenizer))


def prepare_tokenizer(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    """Left padding, and a pad token if the tokenizer has none."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


# Template + tokenize a batch, padded on the left. This method returns input_ids and attention_mask
def tokenize(tokenizer: PreTrainedTokenizerBase, instructions: Sequence[str]) -> BatchEncoding:
    prompts = [format_prompt(text) for text in instructions]
    return tokenizer(prompts, padding=True, truncation=False, add_special_tokens=False, return_tensors="pt")


# My first time using generics in Python!
def batches[T](items: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
