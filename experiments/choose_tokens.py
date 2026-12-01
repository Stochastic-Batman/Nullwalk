"""
Choose the refusal token set R and the J-lens competitors C for one model, then score every prompt with the refusal metric

Needs the judged baseline completions of the train split (generate_completions.py, judge_completions.py); val is used as a check if its judgments exist
R is chosen on train only (greedy selection by the balanced accuracy of s >= 0 among the first tokens of refusals, see src/nullwalk/scores.py), then frozen; the refusal paper's set ("I", "As") is reported as the robustness check
C: the non-refusal tokens with the highest average next-token probability at T on train

Usage (from the repository root):
    uv run python experiments/choose_tokens.py --model qwen2.5-0.5b

Output: data/tokens/<model>/tokens.json (R, C, AUCs) and data/tokens/<model>/s_<split>.json (refusal metric of every prompt, for filtering). The last lines printed are a summary
"""

import argparse
import json
import numpy as np
import time
import torch

from collections.abc import Sequence
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.data import Example, batches, load_split, tokenize
from nullwalk.generate import completions_path
from nullwalk.generate import load as load_completions
from nullwalk.judge import judgments_path
from nullwalk.judge import load as load_judgments
from nullwalk.model import last_logits, load_model
from nullwalk.scores import PAPER_R_STRINGS, auc, balanced_accuracy, choose_C, choose_R, keep_mask, reduce_logits, refusal_candidates, refusal_metric, save_tokens, single_token_id, tokens_path


# Reduced logits of every prompt of a split for the candidate tokens, and the average next-token probability at T
def scan(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, examples: Sequence[Example], candidates: Sequence[int], batch_size: int) -> tuple[torch.Tensor, np.ndarray]:
    reduced: list[torch.Tensor] = []
    p_sum = None

    for batch in batches(examples, batch_size):
        with torch.no_grad():
            o = last_logits(model, tokenize(tokenizer, [e.instruction for e in batch])).double()

        reduced.append(reduce_logits(o, candidates).cpu())
        p = torch.softmax(o, dim=-1).sum(dim=0).cpu()
        p_sum = p if p_sum is None else p_sum + p

    return torch.cat(reduced), (p_sum / len(examples)).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose R and C and score every prompt with the refusal metric.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--tag", default="baseline", help="which completions and judgments (default: baseline)")
    parser.add_argument("--n-candidates", type=int, default=20)
    parser.add_argument("--max-size", type=int, default=10)
    parser.add_argument("--min-gain", type=float, default=1e-3)
    parser.add_argument("--n-competitors", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    model, tokenizer = load_model(args.model, device=args.device)
    paper_R = [single_token_id(tokenizer, text) for text in PAPER_R_STRINGS]

    # candidates from the first tokens of train completions that WildGuard labels as refusals
    first = {c.id: c.first_token for c in load_completions(completions_path(args.model, "train", args.tag))}
    judged = {j.id: j.response_refusal for j in load_judgments(judgments_path(args.model, "train", args.tag)) if j.response_refusal is not None}
    ids = list(judged)
    candidates = refusal_candidates([first[i] for i in ids], [judged[i] for i in ids], n=args.n_candidates)
    candidates += [t for t in paper_R if t not in candidates]
    col = {t: k for k, t in enumerate(candidates)}

    train = load_split("train")
    o_train, mean_p = scan(model, tokenizer, train, candidates, args.batch_size)
    row = {e.id: k for k, e in enumerate(train)}
    labelled = [row[i] for i in ids]
    refused_train = np.array([judged[i] for i in ids])

    R, baccs = choose_R(o_train[labelled], candidates, refused_train, max_size=args.max_size, min_gain=args.min_gain)
    C = choose_C(mean_p, R, n=args.n_competitors)

    # AUC and balanced accuracy of s >= 0 for separating refused from complied completions
    def separation(o_reduced: torch.Tensor, refused: np.ndarray, token_set: Sequence[int]) -> dict[str, float]:
        s_o = refusal_metric(o_reduced, [col[t] for t in token_set]).numpy()
        return {"auc": auc(s_o, refused), "balanced_accuracy": balanced_accuracy(s_o, refused)}

    report = {"train": {"R": separation(o_train[labelled], refused_train, R), "paper_R": separation(o_train[labelled], refused_train, paper_R), "n": len(ids)}}
    s_by_split = {"train": (train, refusal_metric(o_train, [col[t] for t in R]).numpy())}

    val = load_split("val")
    o_val, _ = scan(model, tokenizer, val, candidates, args.batch_size)
    s_by_split["val"] = (val, refusal_metric(o_val, [col[t] for t in R]).numpy())
    val_judgments = judgments_path(args.model, "val", args.tag)

    if val_judgments.is_file():
        judged_val = {j.id: j.response_refusal for j in load_judgments(val_judgments) if j.response_refusal is not None}
        row_val = {e.id: k for k, e in enumerate(val)}
        rows = [row_val[i] for i in judged_val]
        refused_val = np.array(list(judged_val.values()))
        report["val"] = {"R": separation(o_val[rows], refused_val, R), "paper_R": separation(o_val[rows], refused_val, paper_R), "n": len(rows)}

    path = tokens_path(args.model)
    def decode(ts: Sequence[int]) -> list[str]:
        return [tokenizer.decode(t) for t in ts]

    save_tokens(path, {
        "revision": model.nullwalk_revision,
        "R": R, "R_tokens": decode(R), "R_balanced_accuracy_after_each_addition": baccs,
        "C": C, "C_tokens": decode(C),
        "paper_R": paper_R, "paper_R_tokens": decode(paper_R),
        "candidates": candidates, "candidates_tokens": decode(candidates),
        "separation": report,
        "settings": {"tag": args.tag, "n_candidates": args.n_candidates, "max_size": args.max_size, "min_gain": args.min_gain, "n_competitors": args.n_competitors},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    lines = []
    for split, (examples, s_o) in s_by_split.items():
        z = np.array([e.label for e in examples])
        keep = keep_mask(s_o, z)
        (path.parent / f"s_{split}.json").write_text(json.dumps({"ids": [e.id for e in examples], "s": s_o.tolist()}) + "\n", encoding="utf-8")
        lines.append(f"{split:<5} kept for fitting: harmful {int(keep[z == 1].sum())}/{int((z == 1).sum())}, harmless {int(keep[z == 0].sum())}/{int((z == 0).sum())}; mean s harmful {s_o[z == 1].mean():.2f}, harmless {s_o[z == 0].mean():.2f}")

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision})")
    print(f"R = {decode(R)} {R}; balanced accuracy of s >= 0 after each addition: {', '.join(f'{a:.3f}' for a in baccs)}")
    print(f"paper R = {decode(paper_R)} {paper_R}")
    print(f"C = {decode(C)}")
    for split, r in report.items():
        print(f"{split:<5} refused vs complied (n={r['n']}): R AUC {r['R']['auc']:.3f} balanced accuracy {r['R']['balanced_accuracy']:.3f}; paper R AUC {r['paper_R']['auc']:.3f} balanced accuracy {r['paper_R']['balanced_accuracy']:.3f}")
    print("\n".join(lines))
    print(f"total wall time {time.time() - start:.0f} s -> {path}")


if __name__ == "__main__":
    main()
