"""
Cache h^(l) at the post-instruction positions for all layers of one model, for the given splits

Usage (from the repository root):
    1. train and val: uv run python experiments/cache_activations.py --model qwen2.5-0.5b
    2. only train: uv run python experiments/cache_activations.py --model qwen2.5-0.5b --splits train

Output: data/cache/<model>/<split>/ (see src/nullwalk/cache.py)
"""

import argparse
import time

from nullwalk.cache import cache_dir, collect, save
from nullwalk.data import load_split
from nullwalk.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache residual-stream activations at the post-instruction positions")
    parser.add_argument("--model", required=True, help="name of an installed model (example: qwen2.5-0.5b)")
    parser.add_argument("--splits", default="train,val", help="comma-separated splits (default: train,val)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    model, tokenizer = load_model(args.model, device=args.device)
    lines = []

    for split in args.splits.split(","):
        t0 = time.time()
        examples = load_split(split)
        acts = collect(model, tokenizer, examples, batch_size=args.batch_size)
        path = cache_dir(args.model, split)
        save(path, acts, examples, model, tokenizer)

        # the next 3 lines were written by Claude
        n, n_post, d = next(iter(acts.values())).shape
        size_mb = sum(a.nbytes for a in acts.values()) / 1e6
        lines.append(f"{split:<5} n={n} n_post={n_post} d={d} layers={len(acts)} {size_mb:7.1f} MB {time.time() - t0:6.0f} s -> {path}")

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}) on {next(model.parameters()).device}")
    print("\n".join(lines))
    print(f"total wall time {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
