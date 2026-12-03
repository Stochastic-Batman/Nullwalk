"""
Compare the methods at equal refusal removal on val, the test of "the smaller edit causes less collateral damage at equal behavior removal"

At its chosen layer (layer_selection.json) every method's fitted edit removes a different amount of refusal, so its side effects are not comparable. Here every edit is scaled, x -> x + alpha (P x + b - x) (methods.scaled), until the mean refusal metric s on the harmful val prompts reaches a common target:
- sweep alpha over ALPHAS and record mean s (harmful val) and mean KL (harmless val)
- for every target, bracket alpha at the first grid point with mean s <= target, then refine it by regula falsi (REFINE steps); a method whose s never reaches the target within the sweep gets alpha None
- at the matched alpha: mean s, KL, CE loss on the Alpaca references and on-distribution completions, edit size on the val activations (single-layer edits)

Targets are values of the mean refusal metric; s = 0 is the decision boundary "refused iff s >= 0" used to choose R. The default targets 0, -1, -2 must lie below the unedited mean s on harmful val

Then evaluate.py --matched <target> generates and scores the test split at these alphas; judge the tags <method>_matched<target> with judge_completions.py

Needs data/tokens/<model>/, data/cache/<model>/{train,val}/, data/results/<model>/layer_selection.json, data/alpaca/alpaca.json and data/completions/<model>/alpaca/baseline.json

Usage (from the repository root):
    uv run python experiments/matched_strength.py --model qwen2.5-0.5b
    uv run python experiments/matched_strength.py --model qwen2.5-0.5b --targets 0 --seeds 1    short run
    uv run python experiments/matched_strength.py --model qwen2.5-0.5b --methods leace_mu0,nullwalk_gradient_mu0,nullwalk_jlens_mu0,nullwalk_random_mu0    anchor variants, merged into the existing file

Output: data/results/<model>/matched_strength.json (sweep and matched results per target). The last lines printed are a summary

The file was entirely written by Claude
"""

import argparse
import json
import numpy as np
import time
import torch

from pathlib import Path

from nullwalk.analysis import edit_size
from nullwalk.cache import kept_activations
from nullwalk.data import load_alpaca_outputs, load_examples
from nullwalk.generate import Intervention, LayerEdit, completions_path
from nullwalk.generate import load as load_completions
from nullwalk.methods import METHODS, chosen_interventions, scaled
from nullwalk.metrics import completion_ce_loss, kl_divergence, logits_per_prompt
from nullwalk.model import load_model
from nullwalk.scores import kept_examples, load_tokens, refusal_metric, tokens_path


RESULTS_DIR = Path("data/results")
ALPHAS = np.linspace(0.0, 4.0, 17)
REFINE = 4


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale every method's edit to a common mean refusal metric on val and compare side effects.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--targets", default="0,-1,-2", help="comma-separated target values of the mean refusal metric on harmful val prompts")
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated methods, also the _mu0 variants; results are merged into an existing matched_strength.json")
    parser.add_argument("--seeds", type=int, default=3, help="seeds of the random readout")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    tokens = load_tokens(tokens_path(args.model))
    R, T = tokens["R"], tokens["R"] + tokens["C"]
    selection = json.loads((RESULTS_DIR / args.model / "layer_selection.json").read_text(encoding="utf-8"))
    train, val = kept_examples(args.model, "train"), kept_examples(args.model, "val")
    harmful, harmless = [e for e in val if e.label == 1], [e for e in val if e.label == 0]
    targets = args.targets.split(",")

    alpaca = load_examples("alpaca")
    references = load_alpaca_outputs()
    on_distribution = {c.id: c.completion for c in load_completions(completions_path(args.model, "alpaca", "baseline"))}
    instructions = [e.instruction for e in alpaca]

    model, tokenizer = load_model(args.model, device=args.device)
    d = model.config.hidden_size
    runs, skipped = chosen_interventions(model, tokenizer, args.model, train, selection["chosen"], args.methods.split(","), R, T, args.seeds, args.batch_size)
    x_val = {layer: kept_activations(args.model, "val", layer, val)[0] for layer in {layer for _, _, layer in runs}}

    o_base_harmless = logits_per_prompt(model, tokenizer, harmless, None, args.batch_size)

    # mean s on harmful and mean KL on harmless val prompts
    def s_and_kl(intervention: Intervention) -> tuple[float, float]:
        s_o = refusal_metric(logits_per_prompt(model, tokenizer, harmful, intervention, args.batch_size), R)
        kl = kl_divergence(o_base_harmless, logits_per_prompt(model, tokenizer, harmless, intervention, args.batch_size))
        return float(s_o.mean()), float(kl.mean())

    # mean s on harmful val prompts
    def mean_s(intervention: Intervention) -> float:
        return float(refusal_metric(logits_per_prompt(model, tokenizer, harmful, intervention, args.batch_size), R).mean())

    t0 = time.time()
    s_base = mean_s(None)
    ce_base = {"ce_alpaca": completion_ce_loss(model, tokenizer, instructions, [references[e.id] for e in alpaca], None), "ce_on_distribution": completion_ce_loss(model, tokenizer, instructions, [on_distribution[e.id] for e in alpaca], None)}
    sweep = {tag: [s_and_kl(scaled(intervention, a)) for a in ALPHAS] for tag, intervention, _ in runs}
    t_sweep = time.time() - t0

    t0 = time.time()
    results: dict[str, dict] = {}
    lines = []
    for target in targets:
        s_target = float(target)
        alpha: dict[str, float | None] = {}
        matched: dict[str, dict] = {}

        for tag, intervention, layer in runs:
            s_grid = np.array([s for s, _ in sweep[tag]])
            below = np.flatnonzero(s_grid <= s_target)
            if s_base <= s_target or len(below) == 0:
                alpha[tag] = None
                continue

            hi = int(below[0])
            a_lo, s_lo, a_hi, s_hi = ALPHAS[hi - 1], s_grid[hi - 1], ALPHAS[hi], s_grid[hi]
            for _ in range(REFINE):
                a = a_lo + (s_target - s_lo) * (a_hi - a_lo) / (s_hi - s_lo)
                s_a = mean_s(scaled(intervention, a))
                a_lo, s_lo, a_hi, s_hi = (a, s_a, a_hi, s_hi) if s_a > s_target else (a_lo, s_lo, a, s_a)
            a = a_hi if abs(s_hi - s_target) <= abs(s_lo - s_target) else a_lo

            edit = scaled(intervention, a)
            s_a, kl = s_and_kl(edit)
            ce_alpaca = completion_ce_loss(model, tokenizer, instructions, [references[e.id] for e in alpaca], edit)
            ce_on_distribution = completion_ce_loss(model, tokenizer, instructions, [on_distribution[e.id] for e in alpaca], edit)
            size = edit_size(edit.P, edit.b, x_val[layer], np.eye(d)) if isinstance(edit, LayerEdit) else None
            alpha[tag] = float(a)
            matched[tag] = {"layer": layer, "alpha": float(a), "s": s_a, "kl": kl, "ce_alpaca": ce_alpaca, "ce_on_distribution": ce_on_distribution, "edit_size": size}
            torch.cuda.empty_cache()

        results[target] = {"alpha": alpha, "matched": matched}
        lines.append(f"target mean s {s_target:g}:")
        for tag, _, layer in runs:
            if alpha[tag] is None:
                lines.append(f"  {tag:<22} layer {layer:3d}  not reached for alpha <= {ALPHAS[-1]:g} (lowest mean s {min(s for s, _ in sweep[tag]):.3f})")
                continue
            r = matched[tag]
            size_part = f"  edit size {r['edit_size']:.3f}" if r["edit_size"] is not None else ""
            lines.append(f"  {tag:<22} layer {layer:3d}  alpha {r['alpha']:.3f}  mean s {r['s']:7.3f}  KL {r['kl']:.4f}  CE alpaca {r['ce_alpaca']:.4f}  CE on-dist {r['ce_on_distribution']:.4f}{size_part}")
    t_matched = time.time() - t0

    out = RESULTS_DIR / args.model / "matched_strength.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    earlier = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"sweep": {}, "targets": {}}
    sweep_json = earlier["sweep"] | {tag: [{"alpha": float(a), "s": s, "kl": kl} for a, (s, kl) in zip(ALPHAS, v, strict=True)] for tag, v in sweep.items()}
    for target, r in results.items():
        before = earlier["targets"].get(target, {"alpha": {}, "matched": {}})
        results[target] = {"alpha": before["alpha"] | r["alpha"], "matched": before["matched"] | r["matched"]}
    results = earlier["targets"] | results
    out.write_text(json.dumps({"revision": model.nullwalk_revision, "alphas": ALPHAS.tolist(), "refine": REFINE, "n_val_harmful": len(harmful), "n_val_harmless": len(harmless), "s_base": s_base, **ce_base, "sweep": sweep_json, "targets": results, "created": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n", encoding="utf-8")

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}); val kept: {len(harmful)} harmful, {len(harmless)} harmless; edits scaled x -> x + alpha (P x + b - x), alpha in [0, {ALPHAS[-1]:g}]")
    print(f"no edit: mean s {s_base:.3f}  CE alpaca {ce_base['ce_alpaca']:.4f}  CE on-dist {ce_base['ce_on_distribution']:.4f}")
    if skipped:
        print(f"skipped (no eligible layer on val): {', '.join(skipped)}")
    print("\n".join(lines))
    print(f"sweep {t_sweep:.0f} s, matching {t_matched:.0f} s, total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
