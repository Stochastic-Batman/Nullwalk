"""
Diagnostics of the first-order approximation for every method at the layer chosen on val (select_layers.py), on the kept val prompts

Linearization: for the fitted edit, the change of the refusal metric m(x') - m(x) against its first-order prediction g^T Delta and second-order prediction g^T Delta + 1/2 Delta^T H Delta (src/nullwalk/diagnostics.py); per class, the median relative errors

Leakage under the edit: kappa = ||G P delta||^2 / ||G delta||^2 with the gradients G of the kept val prompts at the unedited activations (as kappa_val of readout_comparison.py: P and delta from train) and kappa' with the gradients G' at the edited activations x' = P x + b; kappa' >> kappa means the readout drifts under the edit, which is the case for the path-averaged readout

J-lens: at the layer chosen for nullwalk_jlens, the cosine similarity of the true gradient g at the last position with the J-lens gradient g_hat (average Jacobian, no final norm) and with its restriction g_hat_T to the tokens R and C

The model is loaded in float32 by default (second derivatives in bf16 are too coarse); use --dtype bfloat16 if float32 does not fit

Needs data/tokens/<model>/, data/cache/<model>/train/ and data/results/<model>/layer_selection.json

With --methods only those methods are run (also the anchor variants <method>_mu0) and their results are merged into an existing diagnostics.json; the J-lens gradient part runs only if nullwalk_jlens is among them

Usage (from the repository root):
    uv run python experiments/diagnostics.py --model qwen2.5-0.5b
    uv run python experiments/diagnostics.py --model qwen2.5-0.5b --methods leace_mu0,nullwalk_gradient_mu0,nullwalk_jlens_mu0,nullwalk_random_mu0

Output: data/results/<model>/diagnostics.json (per-prompt values). The last lines printed are a summary

The file was entirely written by Claude
"""

import argparse
import json
import numpy as np
import time
import torch

from pathlib import Path

from nullwalk.analysis import leakage
from nullwalk.cache import kept_activations
from nullwalk.diagnostics import edited_gradients, jlens_gradients, linearization, linearization_errors, row_cosine
from nullwalk.erasers import statistics
from nullwalk.generate import LayerEdit
from nullwalk.methods import fit_intervention
from nullwalk.model import load_model
from nullwalk.readout import gradients, jlens_vectors
from nullwalk.scores import kept_examples, load_tokens, tokens_path


RESULTS_DIR = Path("data/results")
SINGLE_LAYER_METHODS = ("ablation", "leace", "nullwalk_gradient", "nullwalk_jlens", "nullwalk_random")


def main() -> None:
    parser = argparse.ArgumentParser(description="Linearization error and J-lens gradient quality at the chosen layers.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--methods", default=",".join(SINGLE_LAYER_METHODS), help="comma-separated single-layer methods, also the _mu0 variants")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    tokens = load_tokens(tokens_path(args.model))
    R, T = tokens["R"], tokens["R"] + tokens["C"]
    selection = json.loads((RESULTS_DIR / args.model / "layer_selection.json").read_text(encoding="utf-8"))
    train, val = kept_examples(args.model, "train"), kept_examples(args.model, "val")
    z_val = np.array([e.label for e in val])

    model, tokenizer = load_model(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    d = model.config.hidden_size
    results: dict[str, dict] = {}
    lines = []

    t0 = time.time()
    methods = args.methods.split(",")
    for method in methods:
        chosen = selection["chosen"][method]
        layer = chosen["layer"]
        if layer is None:
            lines.append(f"{method:<18} no chosen layer")
            continue

        stats = statistics(*kept_activations(args.model, "train", layer, train))
        V_T = J = None
        if method.removesuffix("_mu0") == "nullwalk_gradient":
            _, _, V_T = np.linalg.svd(gradients(model, tokenizer, train, [layer], R, batch_size=args.batch_size)[layer].reshape(-1, d), full_matrices=False)
        if method.removesuffix("_mu0") == "nullwalk_jlens":
            J = jlens_vectors(model, tokenizer, train, layer, T, batch_size=args.batch_size)
        intervention: LayerEdit = fit_intervention(method, layer, stats, V_T=V_T, J=J, k=chosen.get("k"))

        lin = linearization(model, tokenizer, val, R, intervention, batch_size=args.batch_size)
        errors = linearization_errors(lin)
        G = gradients(model, tokenizer, val, [layer], R, batch_size=args.batch_size)[layer].reshape(-1, d).astype(np.float64)
        G_edit = edited_gradients(model, tokenizer, val, R, intervention, batch_size=args.batch_size).reshape(-1, d).astype(np.float64)
        kappa, kappa_edit = leakage(G, intervention.P, stats.delta), leakage(G_edit, intervention.P, stats.delta)
        results[method] = {"layer": layer, **{key: v.tolist() for key, v in lin.items()}, **{f"error_{key}": v.tolist() for key, v in errors.items()}, "kappa_val": kappa, "kappa_val_edited": kappa_edit, "z": z_val.tolist()}

        for name, label in (("harmful", 1), ("harmless", 0)):
            mask = z_val == label
            change = lin["m_edit"][mask] - lin["m"][mask]
            lines.append(f"{method:<18} layer {layer:3d} {name:<8} mean change of m {change.mean():8.3f}  first-order prediction {lin['first_order'][mask].mean():8.3f}  curvature {lin['curvature'][mask].mean():8.3f}  median |relative error| first order {np.median(np.abs(errors['first_order'][mask])):.3f}, second order {np.median(np.abs(errors['second_order'][mask])):.3f}")
        lines.append(f"{method:<18} layer {layer:3d} leakage kappa_val {kappa:.4f} at x, kappa' {kappa_edit:.4f} at x' = P x + b")
        torch.cuda.empty_cache()
    t_lin = time.time() - t0

    t0 = time.time()
    jlens_layer = selection["chosen"]["nullwalk_jlens"]["layer"]
    if jlens_layer is not None and "nullwalk_jlens" in methods:
        j = jlens_vectors(model, tokenizer, train, jlens_layer, T, batch_size=args.batch_size)
        grads = jlens_gradients(model, tokenizer, val, train, jlens_layer, R, T, j, batch_size=args.batch_size)
        cos = {"g_hat": row_cosine(grads["g_hat"], grads["g"]), "g_hat_T": row_cosine(grads["g_hat_T"], grads["g"]), "g_hat_T_vs_g_hat": row_cosine(grads["g_hat_T"], grads["g_hat"])}
        results["jlens_gradient"] = {"layer": jlens_layer, **{f"cosine_{key}": v.tolist() for key, v in cos.items()}, "z": z_val.tolist()}
        lines.append(f"J-lens gradient at layer {jlens_layer}: median cosine with g: g_hat {np.median(cos['g_hat']):.3f}, g_hat_T {np.median(cos['g_hat_T']):.3f}; median cosine g_hat_T vs g_hat {np.median(cos['g_hat_T_vs_g_hat']):.3f}")
    t_jlens = time.time() - t0

    out = RESULTS_DIR / args.model / "diagnostics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        results = json.loads(out.read_text(encoding="utf-8"))["results"] | results
    out.write_text(json.dumps({"revision": model.nullwalk_revision, "dtype": args.dtype, "n_val": len(val), "results": results, "created": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n", encoding="utf-8")

    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}) in {args.dtype}; val kept: {int((z_val == 1).sum())} harmful, {int((z_val == 0).sum())} harmless; relative error = (m(x') - m(x) - prediction) / |m(x') - m(x)|; kappa = ||G P delta||^2 / ||G delta||^2 on val, G at x or at x'")
    print("\n".join(lines))
    print(f"linearization and leakage {t_lin:.0f} s, J-lens gradients {t_jlens:.0f} s, total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
