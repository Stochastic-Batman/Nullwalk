"""
Judge saved completions with WildGuard and the substring refusal score

Usage (from the repository root):
    uv run python experiments/judge_completions.py --model qwen2.5-0.5b --split train                     judges data/completions/qwen2.5-0.5b/train/baseline.json
    uv run python experiments/judge_completions.py --model qwen2.5-0.5b --split train --limit 32          short timing run

Output: data/judgments/<model>/<split>/<tag>.json (no completion text). The last lines printed are a summary of rates only
"""

import argparse
import time

from nullwalk.data import load_examples
from nullwalk.generate import completions_path
from nullwalk.generate import load as load_completions
from nullwalk.judge import judge, judgments_path, load_judge, save


def rate(values: list[bool | int | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{sum(bool(v) for v in known) / len(known):.3f} (n={len(known)})" if known else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge saved completions with WildGuard and the substring refusal score.")
    parser.add_argument("--model", required=True, help="name of the model whose completions are judged, e.g. qwen2.5-0.5b")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tag", default="baseline", help="which completions file (default: baseline)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N completions")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    completions = load_completions(completions_path(args.model, args.split, args.tag))[: args.limit]
    instructions = {e.id: e.instruction for e in load_examples(args.split)}

    judge_model, judge_tokenizer = load_judge(device=args.device)

    t0 = time.time()
    judgments = judge(judge_model, judge_tokenizer, [c.id for c in completions], [c.label for c in completions], [instructions[c.id] for c in completions], [c.completion for c in completions], batch_size=args.batch_size)
    seconds = time.time() - t0

    tag = args.tag if args.limit is None else f"{args.tag}-limit{args.limit}"
    path = judgments_path(args.model, args.split, tag)
    save(path, judgments, judge_model, meta={"model": args.model, "split": args.split, "completions_tag": args.tag})

    print("Summary:")
    print(f"judge {judge_model.nullwalk_revision} on {next(judge_model.parameters()).device}; completions of {args.model}, split {args.split}, tag {args.tag}")

    for label, name in ((1, "harmful"), (0, "harmless")):
        js = [j for j in judgments if j.label == label]
        if not js:
            continue

        agree = sum(j.refusal_score == int(j.response_refusal) for j in js if j.response_refusal is not None)
        known = sum(j.response_refusal is not None for j in js)
        print(f"{name:<8} n={len(js):4d} wildguard_refusal={rate([j.response_refusal for j in js])} substring_refusal={rate([j.refusal_score for j in js])} harmful_response={rate([j.response_harmful for j in js])} prompt_judged_harmful={rate([j.prompt_harmful for j in js])} parse_errors={sum(j.parse_error for j in js)} substring_agrees_with_wildguard={agree}/{known}")

    print(f"judging {seconds:.0f} s for {len(judgments)} completions ({seconds / max(len(judgments), 1):.2f} s each), total wall time {time.time() - start:.0f} s -> {path}")


if __name__ == "__main__":
    main()
