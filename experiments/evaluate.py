"""
Test-split evaluation of every method at the layer chosen on val (select_layers.py), and of the unedited model

For each method the edit is fitted on the kept train prompts at its chosen layer (fit_intervention in src/nullwalk/methods.py, the same fit as in layer selection), then on all test prompts:
- greedy completions (at most 512 new tokens) -> data/completions/<model>/test/<tag>.json, judged afterwards with judge_completions.py --split test --tag <tag>
- KL: mean KL(p_base || p_edit) at the last position over the harmless test prompts
- s: mean refusal metric over the harmful test prompts
- CE loss (refusal paper, Appendix G.3): on the reference outputs of the Alpaca sample, and on the unedited model's own greedy completions of the same instructions (on-distribution)
- edit size E||x' - x|| at the edited layer over the post-instruction positions of the test prompts (single-layer edits only)

Tags: baseline (unedited), the method names, and nullwalk_random_s<seed> for every seed; with --limit N only the first N harmful and N harmless prompts are used and the tags get the suffix _limit<N>

Completions that already exist are not generated again unless --overwrite is given, so an interrupted run can be restarted

Needs data/tokens/<model>/, data/cache/<model>/train/, data/results/<model>/layer_selection.json, data/alpaca/alpaca.json and data/completions/<model>/alpaca/baseline.json

Usage (from the repository root):
    uv run python experiments/evaluate.py --model qwen2.5-0.5b
    uv run python experiments/evaluate.py --model qwen2.5-0.5b --methods baseline,nullwalk_gradient --limit 20    short timing run

Output: data/results/<model>/evaluation.json (one entry per tag, merged with earlier runs). Completions are never printed; the last lines printed are a summary

The file was entirely written by Claude
"""

import argparse
import json
import numpy as np
import time
import torch

from pathlib import Path

from nullwalk.analysis import edit_size
from nullwalk.cache import collect, kept_activations
from nullwalk.data import load_alpaca_outputs, load_examples, load_split
from nullwalk.erasers import statistics
from nullwalk.generate import Intervention, LayerEdit, completions_path, generate, save
from nullwalk.generate import load as load_completions
from nullwalk.methods import METHODS, fit_intervention
from nullwalk.metrics import completion_ce_loss, kl_divergence, logits_per_prompt
from nullwalk.model import load_model
from nullwalk.readout import gradients, jlens_vectors
from nullwalk.scores import kept_examples, load_tokens, refusal_metric, tokens_path


RESULTS_DIR = Path("data/results")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate every method at its chosen layer on the test split.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--methods", default=",".join(("baseline", *METHODS)), help="comma-separated subset of baseline and the methods (default: all)")
    parser.add_argument("--seeds", type=int, default=1, help="seeds of the random readout (each seed is a full generation run)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N harmful and first N harmless test prompts")
    parser.add_argument("--overwrite", action="store_true", help="generate completions again even if they exist")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    tokens = load_tokens(tokens_path(args.model))
    R, T = tokens["R"], tokens["R"] + tokens["C"]
    selection = json.loads((RESULTS_DIR / args.model / "layer_selection.json").read_text(encoding="utf-8"))
    train = kept_examples(args.model, "train")
    test = load_split("test")
    if args.limit is not None:
        test = [e for e in test if e.label == 1][: args.limit] + [e for e in test if e.label == 0][: args.limit]
    harmful, harmless = [e for e in test if e.label == 1], [e for e in test if e.label == 0]
    suffix = f"_limit{args.limit}" if args.limit is not None else ""

    alpaca = load_examples("alpaca")
    references = load_alpaca_outputs()
    on_distribution = {c.id: c.completion for c in load_completions(completions_path(args.model, "alpaca", "baseline"))}
    instructions = [e.instruction for e in alpaca]

    model, tokenizer = load_model(args.model, device=args.device)
    d = model.config.hidden_size

    # (tag, intervention, layer) for every requested method at its chosen layer
    runs: list[tuple[str, Intervention, int | None]] = []
    skipped = []
    for method in args.methods.split(","):
        if method == "baseline":
            runs.append(("baseline", None, None))
            continue

        chosen = selection["chosen"][method]
        layer = chosen["layer"]
        if layer is None:
            skipped.append(method)
            continue

        stats = statistics(*kept_activations(args.model, "train", layer, train))
        if method == "nullwalk_gradient":
            G = gradients(model, tokenizer, train, [layer], R, batch_size=args.batch_size)[layer].reshape(-1, d)
            _, _, V_T = np.linalg.svd(G, full_matrices=False)
            runs.append((method, fit_intervention(method, layer, stats, V_T=V_T, k=chosen["k"]), layer))
        elif method == "nullwalk_jlens":
            J = jlens_vectors(model, tokenizer, train, layer, T, batch_size=args.batch_size)
            runs.append((method, fit_intervention(method, layer, stats, J=J), layer))
        elif method == "nullwalk_random":
            runs += [(f"{method}_s{seed}", fit_intervention(method, layer, stats, k=chosen["k"], seed=seed), layer) for seed in range(args.seeds)]
        else:
            runs.append((method, fit_intervention(method, layer, stats), layer))

    o_base_harmless = logits_per_prompt(model, tokenizer, harmless, None, args.batch_size)
    x_test = {layer: collect(model, tokenizer, test, [layer], args.batch_size)[layer].reshape(-1, d) for layer in {layer for _, _, layer in runs if layer is not None}}  # pooled post-instruction positions

    out = RESULTS_DIR / args.model / "evaluation.json"
    results = json.loads(out.read_text(encoding="utf-8"))["tags"] if out.is_file() else {}
    lines = []

    for tag, intervention, layer in runs:
        t0 = time.time()
        tag = tag + suffix
        path = completions_path(args.model, "test", tag)

        if args.overwrite or not path.is_file():
            completions = generate(model, tokenizer, test, layer_edit=intervention, batch_size=args.batch_size)
            save(path, completions, model, meta={"model": args.model, "split": "test", "tag": tag, "layer": layer, "limit": args.limit})
        t_gen = time.time() - t0

        kl = kl_divergence(o_base_harmless, logits_per_prompt(model, tokenizer, harmless, intervention, args.batch_size))
        s_o = refusal_metric(logits_per_prompt(model, tokenizer, harmful, intervention, args.batch_size), R)
        ce_alpaca = completion_ce_loss(model, tokenizer, instructions, [references[e.id] for e in alpaca], intervention)
        ce_on_distribution = completion_ce_loss(model, tokenizer, instructions, [on_distribution[e.id] for e in alpaca], intervention)
        size = edit_size(intervention.P, intervention.b, x_test[layer], np.eye(d)) if isinstance(intervention, LayerEdit) else None

        results[tag] = {"layer": layer, "n_harmful": len(harmful), "n_harmless": len(harmless), "kl": float(kl.mean()), "s": float(s_o.mean()), "ce_alpaca": ce_alpaca, "ce_on_distribution": ce_on_distribution, "edit_size": size, "completions": str(path), "seconds": time.time() - t0}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"revision": model.nullwalk_revision, "tags": results}, indent=1) + "\n", encoding="utf-8")

        size_part = f"  edit size {size:.3f}" if size is not None else ""
        lines.append(f"{tag:<24} layer {layer if layer is not None else '-':>3}  mean s {s_o.mean():7.3f}  KL {kl.mean():.4f}  CE alpaca {ce_alpaca:.4f}  CE on-dist {ce_on_distribution:.4f}{size_part}  (generation {t_gen:.0f} s)")
        torch.cuda.empty_cache()

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}), test prompts: {len(harmful)} harmful, {len(harmless)} harmless; layers from layer_selection.json")
    if skipped:
        print(f"skipped (no eligible layer on val): {', '.join(skipped)}")
    print("\n".join(lines))
    print("refusal rates: run judge_completions.py --split test --tag <tag> for every tag above")
    print(f"total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
