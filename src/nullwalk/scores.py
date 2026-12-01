"""
Refusal metric and the token sets R (refusal) and C (J-lens competitors)

Refusal metric ("Refusal in Language Models Is Mediated by a Single Direction", Appendix B, Eqs. 6 to 9; github.com/andyrdt/refusal_direction, Apache-2.0): the log-odds of refusing at the last prompt position T

s(o) = log(pi_R / (1 - pi_R)) with pi_R = sum_{t in R} p_t, p = softmax(o); m_i = s o f_l is the same number seen as a function of h^(l)

Reduced logits: s needs p_t only for t in R and the total probability of all other tokens. reduce_logits keeps the logits of a candidate set and adds one column, the logsumexp of all remaining logits

The softmax of the reduced vector gives exactly the same p_t for the candidates and the remaining mass in the last column, so s of the reduced logits equals s of the full logits for every R inside the candidate set

Choosing R (on the train split only, then frozen): candidates are the most frequent first tokens of completions WildGuard labels as refusals

Greedy forward selection adds the candidate that most increases the balanced accuracy of "refused if and only if s >= 0" on the labelled completions, and stops when the gain is below min_gain

Balanced accuracy at the threshold s = 0, not AUC, because the filter below uses that threshold: AUC only ranks prompts, so a rare token (for example "Sorry" for Qwen2.5-1.5B) can reach a high AUC while s < 0 for every prompt (decision of 2 December 2026)

The refusal paper's set for Qwen chat models ("I" and "As") is the robustness check

Choosing C: the non-refusal tokens with the highest average next-token probability at T on the train split

Filtering (refusal paper, Appendix B): before fitting, drop harmful prompts with s < 0 and harmless prompts with s > 0

methods auc, balanced_accuracy and choose_R were written by Claude
"""

import json
import numpy as np
import torch

from collections.abc import Sequence
from pathlib import Path
from transformers import PreTrainedTokenizerBase

from nullwalk.data import Example, load_split


TOKENS_DIR = Path("data/tokens")
EPS = 1e-8
PAPER_R_STRINGS = ("I", "As")  # refusal paper, Table 4, Qwen chat models


def refusal_metric(o: torch.Tensor, R: Sequence[int]) -> torch.Tensor:
    o = o.double()
    p = torch.nn.functional.softmax(o, dim=-1)
    pi_R = p[:, R].sum(dim=-1)
    s = torch.log(pi_R + EPS) - torch.log(1 - pi_R + EPS)

    return s


# Logits of the candidate tokens and, as the last column, the logsumexp of all other logits: (batch, |V|) -> (batch, len(tokens) + 1)
def reduce_logits(o: torch.Tensor, tokens: Sequence[int]) -> torch.Tensor:
    o = o.double()
    idx = torch.as_tensor(list(tokens), device=o.device)
    rest = torch.ones(o.shape[-1], dtype=torch.bool, device=o.device)
    rest[idx] = False

    return torch.cat([o[:, idx], torch.logsumexp(o[:, rest], dim=-1, keepdim=True)], dim=-1)


# Written by Claude: Area under the ROC curve of score for the binary labels y (Mann-Whitney statistic, ties count one half)
def auc(score: np.ndarray, y: np.ndarray) -> float:
    score, y = np.asarray(score, dtype=np.float64), np.asarray(y, dtype=bool)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_score = score[order]
    start = 0

    while start < len(score):
        end = start
        while end + 1 < len(score) and sorted_score[end + 1] == sorted_score[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2 + 1
        start = end + 1

    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# Written by Claude: balanced accuracy of the prediction "y if and only if score >= threshold": the mean of the true-positive and the true-negative rate
def balanced_accuracy(score: np.ndarray, y: np.ndarray, threshold: float = 0.0) -> float:
    predicted, y = np.asarray(score) >= threshold, np.asarray(y, dtype=bool)
    return float((predicted[y].mean() + (~predicted[~y]).mean()) / 2)


def single_token_id(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"{text!r} is not a single token: {ids}"
    return ids[0]


# Candidates for R: the most frequent first tokens among completions labelled as refusals, most frequent first
def refusal_candidates(first_tokens: Sequence[int], refused: Sequence[bool], n: int = 20) -> list[int]:
    counts: dict[int, int] = {}
    for t, r in zip(first_tokens, refused, strict=True):
        if r:
            counts[t] = counts.get(t, 0) + 1

    return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


# Written by Claude: Greedy forward selection of R among the candidates (columns 0, ..., len(candidates) - 1 of o_reduced), by the balanced accuracy of s >= 0. Returns the chosen token ids in the order they were added and the balanced accuracy after each addition
def choose_R(o_reduced: torch.Tensor, candidates: Sequence[int], refused: np.ndarray, max_size: int = 10, min_gain: float = 1e-3) -> tuple[list[int], list[float]]:
    chosen: list[int] = []
    aucs: list[float] = []
    current = 0.5

    while len(chosen) < max_size:
        best, best_auc = None, current
        for k in range(len(candidates)):
            if k in chosen:
                continue
            a = balanced_accuracy(refusal_metric(o_reduced, [*chosen, k]).cpu().numpy(), refused)
            if a > best_auc:
                best, best_auc = k, a

        if best is None or best_auc - current < min_gain:
            break

        chosen.append(best)
        aucs.append(best_auc)
        current = best_auc

    return [candidates[k] for k in chosen], aucs


# C: the n tokens outside R with the highest average next-token probability mean_p (shape (|V|,)), highest first
def choose_C(mean_p: np.ndarray, R: Sequence[int], n: int = 10) -> list[int]:
    order = np.argsort(-mean_p, kind="mergesort")
    excluded = set(R)

    return [int(t) for t in order if int(t) not in excluded][:n]


# Prompts kept for fitting: harmful (z = 1) with s >= 0 and harmless (z = 0) with s <= 0
def keep_mask(s_o: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.where(z == 1, s_o >= 0, s_o <= 0)


def tokens_path(model_name: str, root: Path = TOKENS_DIR) -> Path:
    return root / model_name / "tokens.json"


def save_tokens(path: Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_tokens(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# Kept prompts of a split (refusal paper, Appendix B), in split order; needs s_<split>.json from choose_tokens.py
def kept_examples(model_name: str, split: str) -> list[Example]:
    scored = json.loads((tokens_path(model_name).parent / f"s_{split}.json").read_text(encoding="utf-8"))
    s_by_id = dict(zip(scored["ids"], scored["s"], strict=True))
    examples = load_split(split)
    s_o = np.array([s_by_id[e.id] for e in examples])
    z = np.array([e.label for e in examples])

    return [e for e, k in zip(examples, keep_mask(s_o, z), strict=True) if k]
