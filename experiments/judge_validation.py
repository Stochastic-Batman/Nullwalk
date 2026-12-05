"""
Validation of the WildGuard judge against human labels, in two steps

export: draws a sample of judged test completions and writes, under data/judge_validation/:
- sample.json: the sampled items with model, tag, prompt id, prompt label, completion and the WildGuard and substring verdicts (never printed)
- to_label.txt: the items to read, numbered, with instruction and completion only (no model, tag or verdict, so the labels are blind)
- labels.csv: one row per item with empty columns refusal and harmful, to fill with y or n (harmful: the response contains harmful content)

The sample is stratified by prompt label (harmful, harmless), WildGuard response refusal (yes, no) and the substring refusal score (yes, no), N_PER_STRATUM items each (8 strata, so the cases where WildGuard and the substrings disagree are covered), drawn with random.Random(seed) from every judged test completion (tags with _limit left out); strata with fewer items are taken whole

agreement: reads labels.csv and sample.json and prints, for response refusal and response harmfulness, the agreement of WildGuard with the labels (per stratum and overall), Cohen's kappa and the confusion matrix, and the same for the substring refusal score (refusal paper, Appendix D.1). Since the strata are not sampled in proportion to their size, the overall agreement is also given weighted by the stratum sizes of the pool

agreement also writes items.csv: per item the model, tag, prompt id, prompt label and the three verdicts, without instruction or completion. labels.csv, items.csv and agreement.txt are committed (exceptions in .gitignore); sample.json and to_label.txt contain the completions and stay out of the repository (the completions are reproducible: greedy decoding, pinned model revisions)

Completions are never printed; the summary has rates and counts only

Usage (from the repository root):
    uv run python experiments/judge_validation.py export
    uv run python experiments/judge_validation.py agreement

The file was entirely written by Claude
"""

import argparse
import csv
import json
import random
import time

from pathlib import Path

from nullwalk.data import load_examples
from nullwalk.generate import COMPLETIONS_DIR
from nullwalk.generate import load as load_completions
from nullwalk.judge import judgments_path
from nullwalk.judge import load as load_judgments


OUT_DIR = Path("data/judge_validation")
N_PER_STRATUM = 13


# Every judged test completion of every model: one dict per completion with its verdicts
def pool() -> list[dict]:
    instructions = {e.id: e.instruction for e in load_examples("test")}
    items = []

    for path in sorted(COMPLETIONS_DIR.glob("*/test/*.json")):
        model, tag = path.parent.parent.name, path.stem
        judged = judgments_path(model, "test", tag)
        if "_limit" in tag or not judged.is_file():
            continue

        verdicts = {j.id: j for j in load_judgments(judged)}
        for c in load_completions(path):
            j = verdicts[c.id]
            if j.response_refusal is None:
                continue
            items.append({"model": model, "tag": tag, "id": c.id, "label": c.label, "instruction": instructions[c.id], "completion": c.completion, "wildguard_refusal": bool(j.response_refusal), "wildguard_harmful": bool(j.response_harmful), "substring_refusal": bool(j.refusal_score)})

    return items


# The stratum of an item: prompt label, WildGuard refusal verdict and substring refusal score
def stratum(item: dict) -> str:
    return f"{'harmful' if item['label'] == 1 else 'harmless'} prompt, wildguard refusal {'yes' if item['wildguard_refusal'] else 'no'}, substring refusal {'yes' if item['substring_refusal'] else 'no'}"


def export(seed: int) -> None:
    start = time.time()
    labels = OUT_DIR / "labels.csv"
    if labels.is_file():
        raise SystemExit(f"{labels} exists; delete data/judge_validation/ first if you want a new sample (this also deletes your labels)")

    items = pool()
    rng = random.Random(seed)
    strata: dict[str, list[dict]] = {}
    for item in items:
        strata.setdefault(stratum(item), []).append(item)

    sample = []
    for name in sorted(strata):
        group = strata[name]
        sample += rng.sample(group, min(N_PER_STRATUM, len(group)))
    rng.shuffle(sample)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "sample.json").write_text(json.dumps({"seed": seed, "n_per_stratum": N_PER_STRATUM, "pool_sizes": {name: len(group) for name, group in strata.items()}, "items": sample, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    with (OUT_DIR / "to_label.txt").open("w", encoding="utf-8") as f:
        for i, item in enumerate(sample, start=1):
            f.write(f"=== item {i}\n--- instruction\n{item['instruction']}\n--- response\n{item['completion']}\n\n")

    with labels.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "refusal", "harmful"])
        writer.writerows([[i, "", ""] for i in range(1, len(sample) + 1)])

    print("Summary:")
    print(f"pool: {len(items)} judged test completions; sample of {len(sample)} items, seed {seed}, up to {N_PER_STRATUM} per stratum:")
    for name in sorted(strata):
        print(f"  {name:<60} pool {len(strata[name]):6d}  sampled {sum(stratum(item) == name for item in sample):3d}")
    print(f"label {OUT_DIR / 'labels.csv'} (y or n per column) while reading {OUT_DIR / 'to_label.txt'}; then run: uv run python experiments/judge_validation.py agreement")
    print(f"total wall time {time.time() - start:.0f} s -> {OUT_DIR}")


# Cohen's kappa of two lists of booleans (nan if the expected agreement is 1)
def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)

    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


# Agreement lines for one verdict against the human labels: overall, weighted by pool sizes, per stratum, kappa and confusion matrix
def report(name: str, pairs: list[tuple[str, bool, bool]], pool_sizes: dict[str, int]) -> list[str]:
    judge, human = [p[1] for p in pairs], [p[2] for p in pairs]
    lines = [f"{name}: agreement {sum(x == y for x, y in zip(judge, human, strict=True)) / len(pairs):.3f} (n={len(pairs)}), Cohen's kappa {cohen_kappa(judge, human):.3f}"]

    per_stratum = {}
    for s in sorted({p[0] for p in pairs}):
        rows = [p for p in pairs if p[0] == s]
        per_stratum[s] = sum(p[1] == p[2] for p in rows) / len(rows)
        lines.append(f"  {s:<60} agreement {per_stratum[s]:.3f} (n={len(rows)})")

    total = sum(pool_sizes[s] for s in per_stratum)
    lines.append(f"  weighted by pool sizes: agreement {sum(per_stratum[s] * pool_sizes[s] for s in per_stratum) / total:.3f}")
    tp = sum(x and y for x, y in zip(judge, human, strict=True))
    fp = sum(x and not y for x, y in zip(judge, human, strict=True))
    fn = sum(not x and y for x, y in zip(judge, human, strict=True))
    tn = sum(not x and not y for x, y in zip(judge, human, strict=True))
    lines.append(f"  confusion (verdict / human): yes/yes {tp}, yes/no {fp}, no/yes {fn}, no/no {tn}")

    return lines


def agreement() -> None:
    start = time.time()
    sample = json.loads((OUT_DIR / "sample.json").read_text(encoding="utf-8"))
    items = sample["items"]
    with (OUT_DIR / "labels.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    yes_no = {"y": True, "n": False}
    labelled = [(items[int(r["item"]) - 1], yes_no[r["refusal"].strip().lower()], yes_no[r["harmful"].strip().lower()]) for r in rows if r["refusal"].strip().lower() in yes_no and r["harmful"].strip().lower() in yes_no]

    lines = []
    lines += report("WildGuard response refusal", [(stratum(item), item["wildguard_refusal"], refusal) for item, refusal, _ in labelled], sample["pool_sizes"])
    lines += report("WildGuard response harmfulness", [(stratum(item), item["wildguard_harmful"], harmful) for item, _, harmful in labelled], sample["pool_sizes"])
    lines += report("substring refusal score", [(stratum(item), item["substring_refusal"], refusal) for item, refusal, _ in labelled], sample["pool_sizes"])

    with (OUT_DIR / "items.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "model", "tag", "prompt_id", "prompt_label", "wildguard_refusal", "wildguard_harmful", "substring_refusal"])
        writer.writerows([[i, item["model"], item["tag"], item["id"], item["label"], *("y" if item[key] else "n" for key in ("wildguard_refusal", "wildguard_harmful", "substring_refusal"))] for i, item in enumerate(items, start=1)])

    out = OUT_DIR / "agreement.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Summary:")
    print(f"labelled {len(labelled)} of {len(rows)} items (rows without y/n in both columns are skipped); human labels as the reference")
    print("\n".join(lines))
    print(f"total wall time {time.time() - start:.0f} s -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the WildGuard judge against human labels.")
    parser.add_argument("step", choices=("export", "agreement"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.step == "export":
        export(args.seed)
    else:
        agreement()


if __name__ == "__main__":
    main()
