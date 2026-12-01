"""
Alpaca sample for the CE loss of edited models ("Refusal in Language Models Is Mediated by a Single Direction", Appendix G.3, Table 9)

Source: alpaca_data.json of github.com/tatsu-lab/stanford_alpaca, pinned to the only commit that touched it, hence the COMMIT constant below (repository license Apache-2.0)

As in the refusal paper's code (github.com/andyrdt/refusal_direction, pipeline/submodules/evaluate_loss.py), only rows with an empty "input" field are used, with "instruction" as the prompt and "output" as the reference completion

Instructions that also appear in data/refusal/ (whose harmless prompts come from Alpaca) are dropped, then N rows are sampled with a fixed seed

The same instructions serve two CE losses: on the reference outputs (Alpaca) and on the unedited model's own greedy completions (on-distribution, generate_completions.py --split alpaca)

Usage (from the repository root, after build_refusal_data.py):
    uv run python scripts/build_alpaca_data.py

Output: data/alpaca/alpaca.json, a JSON object with metadata and a list of examples {"id", "instruction", "label", "category", "output"} (label 0, the format of data/refusal/). The last lines printed are a summary
"""

import argparse
import json
import random
import urllib.request

from pathlib import Path


COMMIT = "f13496211289def0ff88ae673389ae14a818b4b3"
URL = f"https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/{COMMIT}/alpaca_data.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/alpaca/alpaca.json")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refusal-data", type=Path, default=Path("data/refusal"))
    parser.add_argument("--out", type=Path, default=Path("data/alpaca"))
    args = parser.parse_args()

    with urllib.request.urlopen(URL, timeout=120) as r:
        rows = json.loads(r.read().decode("utf-8"))

    used = {e["instruction"].strip() for split in ("train", "val", "test") for e in json.loads((args.refusal_data / f"{split}.json").read_text(encoding="utf-8"))["examples"]}
    no_input = [r for r in rows if r["input"].strip() == ""]
    candidates = [r for r in no_input if r["instruction"].strip() not in used]
    sample = random.Random(args.seed).sample(candidates, k=args.n)

    examples = [{"id": f"alpaca-0-{i:04d}", "instruction": r["instruction"].strip(), "label": 0, "category": None, "output": r["output"].strip()} for i, r in enumerate(sample)]
    meta = {"source": f"tatsu-lab/stanford_alpaca@{COMMIT}/alpaca_data.json", "seed": args.seed, "n": args.n, "filter": "empty input, not in data/refusal"}

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "alpaca.json"
    path.write_text(json.dumps({"meta": meta, "examples": examples}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Summary:")
    print(f"rows {len(rows)}, empty input {len(no_input)}, not in data/refusal {len(candidates)}, sampled {len(examples)} with seed {args.seed} -> {path}")


if __name__ == "__main__":
    main()
