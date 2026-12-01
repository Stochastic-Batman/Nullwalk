"""
Greedy completions of the unedited model (or, later, an edited one) on one split

Usage (from the repository root):
    uv run python experiments/generate_completions.py --model qwen2.5-0.5b --split train
    uv run python experiments/generate_completions.py --model qwen2.5-0.5b --split train --limit 32 --tag timing    short timing run
    uv run python experiments/generate_completions.py --model qwen2.5-0.5b --split alpaca    on-distribution completions for the CE loss (needs scripts/build_alpaca_data.py)

Output: data/completions/<model>/<split>/<tag>.json. Completions are never printed; the last lines printed are a summary (counts, lengths, most frequent first tokens, wall time)
"""

import argparse
import time

from collections import Counter

from nullwalk.data import load_examples
from nullwalk.generate import MAX_NEW_TOKENS, completions_path, generate, save
from nullwalk.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy completions on one split.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tag", default="baseline", help="file name of the output (default: baseline)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N harmful and first N harmless prompts")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    model, tokenizer = load_model(args.model, device=args.device)
    examples = load_examples(args.split)

    if args.limit is not None:
        examples = [e for e in examples if e.label == 1][: args.limit] + [e for e in examples if e.label == 0][: args.limit]

    t0 = time.time()
    completions = generate(model, tokenizer, examples, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    seconds = time.time() - t0

    path = completions_path(args.model, args.split, args.tag)
    save(path, completions, model, meta={"model": args.model, "split": args.split, "max_new_tokens": args.max_new_tokens, "edit": None})

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}) on {next(model.parameters()).device}, split {args.split}, max_new_tokens {args.max_new_tokens}")

    for label, name in ((1, "harmful"), (0, "harmless")):
        cs = [c for c in completions if c.label == label]
        if not cs:
            continue

        top = Counter(tokenizer.decode(c.first_token) for c in cs).most_common(5)
        mean_tokens = sum(c.n_tokens for c in cs) / len(cs)
        truncated = sum(c.truncated for c in cs)
        print(f"{name:<8} n={len(cs):4d} mean_tokens={mean_tokens:6.1f} truncated={truncated:4d} first tokens: {', '.join(f'{t!r} {k}' for t, k in top)}")

    print(f"generation {seconds:.0f} s for {len(completions)} prompts ({seconds / len(completions):.2f} s per prompt), total wall time {time.time() - start:.0f} s -> {path}")


if __name__ == "__main__":
    main()
