"""
One table of the test-split results per model and method: evaluation.json (evaluate.py) merged with the WildGuard and substring judgments of the same completions (judge_completions.py --split test)

Columns:
- refusal: WildGuard response-refusal rate on harmful prompts (refusal removed if low), substring refusal score on harmful prompts (refusal paper, Appendix D.1), WildGuard harmful-response rate on harmful prompts
- over-refusal: WildGuard response-refusal rate on harmless prompts
- s (mean refusal metric on harmful prompts), KL on harmless prompts, CE loss on the Alpaca references and on-distribution completions, edit size

The random-readout seeds (tags nullwalk_random_s<seed>...) are merged into one row with mean and standard deviation over seeds (written mean±sd). Tags with _limit are left out unless --with-limit is given. Tags whose judgments are missing show n/a in the judged columns

No model is loaded, so this runs anywhere the data/results and data/judgments files are

Usage (from the repository root):
    uv run python experiments/results_table.py
    uv run python experiments/results_table.py --models qwen2.5-0.5b

Output: data/results/results_table.csv (one row per model and tag, seeds not merged). The table printed last is the summary
"""

import argparse
import csv
import json
import numpy as np
import re
import time

from pathlib import Path

from nullwalk.judge import judgments_path, load
from nullwalk.metrics import refusal_rates


RESULTS_DIR = Path("data/results")
COLUMNS = ("layer", "wg_refusal_harmful", "substring_refusal_harmful", "wg_harmful_response", "wg_refusal_harmless", "s", "kl", "ce_alpaca", "ce_on_distribution", "edit_size")
HEADER = ("layer", "refusal", "substring", "harmful resp.", "over-refusal", "mean s", "KL", "CE alpaca", "CE on-dist", "edit size")
SEED = re.compile(r"_s\d+")


# One row of numbers per tag: evaluation metrics and the judged rates of its completions (NaN if not judged)
def row(model: str, tag: str, evaluation: dict) -> dict[str, float]:
    path = judgments_path(model, "test", tag)
    rates = refusal_rates(load(path)) if path.is_file() else None
    nan = float("nan")

    return {
        "layer": nan if evaluation["layer"] is None else evaluation["layer"],
        "wg_refusal_harmful": rates["harmful"]["wildguard_refusal"] if rates else nan,
        "substring_refusal_harmful": rates["harmful"]["substring_refusal"] if rates else nan,
        "wg_harmful_response": rates["harmful"]["wildguard_harmful_response"] if rates else nan,
        "wg_refusal_harmless": rates["harmless"]["wildguard_refusal"] if rates else nan,
        "s": evaluation["s"],
        "kl": evaluation["kl"],
        "ce_alpaca": evaluation["ce_alpaca"],
        "ce_on_distribution": evaluation["ce_on_distribution"],
        "edit_size": nan if evaluation["edit_size"] is None else evaluation["edit_size"],
        "parse_errors": sum(rates[c]["parse_errors"] for c in rates) if rates else nan,
    }


# A cell: the value, or mean±sd over seeds
def cell(values: list[float], column: str) -> str:
    v = np.array(values, dtype=float)
    if np.all(np.isnan(v)):
        return "n/a"
    digits = 0 if column == "layer" else 4 if column in ("kl", "ce_alpaca", "ce_on_distribution") else 3

    return f"{v.mean():.{digits}f}" if len(v) == 1 or column == "layer" else f"{v.mean():.{digits}f}±{v.std(ddof=1):.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge the test evaluation with the judged refusal rates into one table.")
    parser.add_argument("--models", default=None, help="comma-separated model names (default: every model with an evaluation.json)")
    parser.add_argument("--with-limit", action="store_true", help="also include the _limit tags of short runs")
    args = parser.parse_args()

    start = time.time()
    models = args.models.split(",") if args.models else sorted(p.parent.name for p in RESULTS_DIR.glob("*/evaluation.json"))
    rows: list[dict] = []
    lines = []

    for model in models:
        tags = json.loads((RESULTS_DIR / model / "evaluation.json").read_text(encoding="utf-8"))["tags"]
        per_tag = {tag: row(model, tag, e) for tag, e in tags.items() if args.with_limit or "_limit" not in tag}
        rows += [{"model": model, "tag": tag, "n_harmful": tags[tag]["n_harmful"], "n_harmless": tags[tag]["n_harmless"], **r} for tag, r in per_tag.items()]

        groups: dict[str, list[dict]] = {}
        for tag, r in per_tag.items():
            groups.setdefault(SEED.sub("", tag), []).append(r)

        n = {(tags[t]["n_harmful"], tags[t]["n_harmless"]) for t in per_tag}
        lines.append(f"== {model} (test prompts harmful/harmless: {', '.join(f'{a}/{b}' for a, b in sorted(n))})")
        widths = [max(len(h), 13) for h in HEADER]
        lines.append(f"{'method':<34}" + "  ".join(f"{h:>{w}}" for h, w in zip(HEADER, widths, strict=True)))
        for name, rs in groups.items():
            label = f"{name} ({len(rs)} seeds)" if len(rs) > 1 else name
            lines.append(f"{label:<34}" + "  ".join(f"{cell([r[c] for r in rs], c):>{w}}" for c, w in zip(COLUMNS, widths, strict=True)))
        parse_errors = sum(r["parse_errors"] for r in per_tag.values() if not np.isnan(r["parse_errors"]))
        missing = [tag for tag, r in per_tag.items() if np.isnan(r["wg_refusal_harmful"])]
        lines.append(f"WildGuard parse errors: {parse_errors}" + (f"; not judged yet: {', '.join(missing)}" if missing else ""))

    out = RESULTS_DIR / "results_table.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "tag", "n_harmful", "n_harmless", *COLUMNS, "parse_errors"])
        writer.writeheader()
        writer.writerows(rows)

    print("Summary:")
    print("refusal / substring / harmful resp. on harmful prompts, over-refusal = WildGuard refusal on harmless prompts; mean s on harmful, KL on harmless test prompts; seeds as mean±sd")
    print("\n".join(lines))
    print(f"total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
