"""
Layer selection on val for every method, with the rule of "Refusal in Language Models Is Mediated by a Single Direction" (Appendix C.1; github.com/andyrdt/refusal_direction, pipeline/submodules/select_direction.py, Apache-2.0), adapted to fitted edits

For every layer l and method, the edit is fitted on the kept train prompts (pooled post-instruction positions, M = I) and applied at every position of layer l; then on the kept val prompts:
- KL: mean KL(p_base || p_edit) at the last position over the harmless prompts
- s: mean refusal metric over the harmful prompts (lower = less refusal)

Rule: discard l >= int(0.8 L) (as prune_layer_percentage = 0.2 in that code) and edits with mean KL > 0.1, then choose the layer with the lowest mean s; every method gets its own layer

Methods:
- ablation: directional ablation P = I - r_hat r_hat^T at layer l only
- ablation_everywhere: the refusal paper's reference point, r_hat from layer l ablated at every activation of every layer
- leace
- nullwalk_gradient: A = V_k^T with k = k(eps) of that layer from readout_comparison.py (skipped where k(eps) does not exist)
- nullwalk_jlens: A = the J-lens rows for R and C
- nullwalk_random: A = Gamma with the same k as nullwalk_gradient, KL and s averaged over the seeds
- with --methods, any subset, including the anchor variants <method>_mu0 (methods.py); the results are merged into an existing layer_selection.json, so other methods keep their entries

Needs data/tokens/<model>/ (choose_tokens.py), data/cache/<model>/{train,val}/ (cache_activations.py) and data/results/<model>/readout_comparison.json

Usage (from the repository root):
    uv run python experiments/select_layers.py --model qwen2.5-0.5b
    uv run python experiments/select_layers.py --model qwen2.5-0.5b --methods leace_mu0,nullwalk_gradient_mu0,nullwalk_jlens_mu0,nullwalk_random_mu0

Output: data/results/<model>/layer_selection.json (every layer and method, and the chosen layers). The last lines printed are a summary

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
from nullwalk.erasers import statistics
from nullwalk.generate import Intervention, LayerEdit
from nullwalk.methods import METHODS, fit_intervention
from nullwalk.metrics import KL_THRESHOLD, kl_divergence, logits_per_prompt
from nullwalk.model import load_model, n_layers
from nullwalk.readout import gradients, jlens_vectors
from nullwalk.scores import kept_examples, load_tokens, refusal_metric, tokens_path


RESULTS_DIR = Path("data/results")
PRUNE_LAYER_SHARE = 0.2


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the layer of every method on val with the refusal paper's rule.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--layers", default=None, help="comma-separated layers 1..L (default: all)")
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated methods, also the _mu0 variants (default: the methods without variants)")
    parser.add_argument("--seeds", type=int, default=3, help="seeds of the random readout")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    tokens = load_tokens(tokens_path(args.model))
    R, T = tokens["R"], tokens["R"] + tokens["C"]
    comparison = json.loads((RESULTS_DIR / args.model / "readout_comparison.json").read_text(encoding="utf-8"))
    train, val = kept_examples(args.model, "train"), kept_examples(args.model, "val")
    harmful, harmless = [e for e in val if e.label == 1], [e for e in val if e.label == 0]
    if {e.label for e in train} != {0, 1}:
        raise SystemExit(f"train keeps {sum(e.label == 1 for e in train)} harmful and {sum(e.label == 0 for e in train)} harmless prompts after the refusal-metric filter; fitting needs both")
    if not harmful or not harmless:
        raise SystemExit(f"val keeps {len(harmful)} harmful and {len(harmless)} harmless prompts after the refusal-metric filter; the rule needs both")

    model, tokenizer = load_model(args.model, device=args.device)
    L, d = n_layers(model), model.config.hidden_size
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(1, L + 1))
    max_layer = int(L * (1 - PRUNE_LAYER_SHARE))  # layers l >= max_layer are discarded

    t0 = time.time()
    g_train = gradients(model, tokenizer, train, layers, R, batch_size=args.batch_size)
    J = {layer: jlens_vectors(model, tokenizer, train, layer, T, batch_size=args.batch_size) for layer in layers}
    t_readout = time.time() - t0

    o_base_harmless = logits_per_prompt(model, tokenizer, harmless, None, args.batch_size)
    s_base = refusal_metric(logits_per_prompt(model, tokenizer, harmful, None, args.batch_size), R).numpy()

    # mean KL on harmless and mean s on harmful val prompts of one intervention, and the edit size on the val activations for single-layer edits
    def evaluate(intervention: Intervention, x_val: np.ndarray) -> dict[str, float]:
        kl = kl_divergence(o_base_harmless, logits_per_prompt(model, tokenizer, harmless, intervention, args.batch_size))
        s_o = refusal_metric(logits_per_prompt(model, tokenizer, harmful, intervention, args.batch_size), R)
        size = {"edit_size": edit_size(intervention.P, intervention.b, x_val, np.eye(d))} if isinstance(intervention, LayerEdit) else {}
        return {"kl": float(kl.mean()), "s": float(s_o.mean()), **size}

    t0 = time.time()
    methods = args.methods.split(",")
    per_layer: dict[str, dict[int, dict]] = {m: {} for m in methods}

    for layer in layers:
        stats = statistics(*kept_activations(args.model, "train", layer, train))
        x_val, _ = kept_activations(args.model, "val", layer, val)
        k_eps = comparison["layers"][str(layer)]["k_eps"]

        _, _, V_T = np.linalg.svd(g_train[layer].reshape(-1, d), full_matrices=False)

        for method in methods:
            base = method.removesuffix("_mu0")
            if base in ("ablation", "ablation_everywhere", "leace", "nullwalk_jlens"):
                per_layer[method][layer] = evaluate(fit_intervention(method, layer, stats, J=J[layer]), x_val)
            elif k_eps is not None and base == "nullwalk_gradient":
                per_layer[method][layer] = {**evaluate(fit_intervention(method, layer, stats, V_T=V_T, k=k_eps), x_val), "k": k_eps}
            elif k_eps is not None and base == "nullwalk_random":
                runs = [evaluate(fit_intervention(method, layer, stats, k=k_eps, seed=seed), x_val) for seed in range(args.seeds)]
                per_layer[method][layer] = {key: float(np.mean([r[key] for r in runs])) for key in runs[0]} | {"k": k_eps, "seeds": args.seeds}

        torch.cuda.empty_cache()

    t_eval = time.time() - t0

    chosen = {}
    for method, rows in per_layer.items():
        eligible = {layer: r for layer, r in rows.items() if layer < max_layer and r["kl"] <= KL_THRESHOLD}
        best = min(eligible, key=lambda layer: eligible[layer]["s"]) if eligible else None
        chosen[method] = {"layer": best, "n_eligible": len(eligible), **(eligible[best] if best is not None else {})}

    out = RESULTS_DIR / args.model / "layer_selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        earlier = json.loads(out.read_text(encoding="utf-8"))
        chosen, per_layer = earlier["chosen"] | chosen, earlier["per_layer"] | per_layer
    settings = {"kl_threshold": KL_THRESHOLD, "prune_layer_share": PRUNE_LAYER_SHARE, "max_layer_exclusive": max_layer, "seeds": args.seeds, "M": "I", "k_from": "readout_comparison.json k_eps"}
    out.write_text(json.dumps({"revision": model.nullwalk_revision, "settings": settings, "n_val_harmful": len(harmful), "n_val_harmless": len(harmless), "s_base": float(s_base.mean()), "chosen": chosen, "per_layer": per_layer, "created": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n", encoding="utf-8")

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}), L = {L}, layers < {max_layer} eligible, KL <= {KL_THRESHOLD}; val kept: {len(harmful)} harmful, {len(harmless)} harmless")
    print(f"no edit: mean s on harmful val {s_base.mean():.3f}")
    for method, c in chosen.items():
        if c["layer"] is None:
            print(f"{method:<20} no eligible layer")
            continue
        extra = f"  k {c['k']}" if "k" in c else ""
        size = f"  edit size {c['edit_size']:.3f}" if "edit_size" in c else ""
        print(f"{method:<20} layer {c['layer']:3d}  mean s {c['s']:7.3f}  KL {c['kl']:.4f}{size}{extra}  ({c['n_eligible']} eligible layers)")
    print(f"readouts {t_readout:.0f} s, evaluation {t_eval:.0f} s, total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
