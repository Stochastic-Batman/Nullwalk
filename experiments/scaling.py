"""
The scaling quantities k(d, eps) and rho(d, eps) across model sizes, from the readout_comparison.json of every model (no model is loaded)

k(d, eps) = smallest k of the grid K_GRID of readout_comparison.py with kappa_val <= eps for the gradient readout A = V_k^T; rho(d, eps) = its cost ratio J / J_LEACE. Both depend on the layer, so they are reported at two layers:
- chosen: the layer chosen for nullwalk_gradient on val (layer_selection.json), the layer whose edit is evaluated
- best: the layer with the smallest rho(d, eps) among the layers l < 0.8 L (the layers the selection rule allows)

References at the same layer: the random readout (mean over its seeds), its own k(eps) and rho at that k; the J-lens readout (fixed k = |R| + |C|) with its rho and kappa_val; LEACE (rho = 1, kappa_val_delta_val as the floor of the val leakage)

k is only known up to the grid (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, ...), so k/d is a step function of eps

The headline uses eps = 0.1 (CLAUDE.md, decided 29 November 2026); EPS_GRID gives the full curves

d and L come from models/<model>/config.json

Usage (from the repository root):
    uv run python experiments/scaling.py
    uv run python experiments/scaling.py --models qwen2.5-0.5b,qwen2.5-1.5b

Output: data/results/scaling.json (every model, layer choice and eps). The tables printed last are the summary

The method "main" was written by Claude
"""

import argparse
import json
import time

from pathlib import Path


RESULTS_DIR = Path("data/results")
MODELS_DIR = Path("models")
EPS_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
HEADLINE_EPS = 0.1
PRUNE_LAYER_SHARE = 0.2  # as in select_layers.py


# The first row (smallest k) with kappa_val <= eps, or None
def first_within(rows: list[dict], eps: float) -> dict | None:
    return next((r for r in rows if r["kappa_val"] <= eps), None)


# k(eps), k/d, rho(eps) of the gradient readout at one layer and the references there
def at_layer(layer_result: dict, eps: float, d: int) -> dict:
    grad = first_within(layer_result["gradient"], eps)
    rand = first_within(layer_result["random"], eps)
    rand_same_k = next((r for r in layer_result["random"] if grad is not None and r["k"] == grad["k"]), None)

    return {
        "k": grad["k"] if grad else None,
        "k_over_d": grad["k"] / d if grad else None,
        "rho": grad["rho"] if grad else None,
        "random_k": rand["k"] if rand else None,
        "random_rho": rand["rho"] if rand else None,
        "random_rho_same_k": rand_same_k["rho"] if rand_same_k else None,
        "random_kappa_same_k": rand_same_k["kappa_val"] if rand_same_k else None,
        "jlens_k": layer_result["jlens"]["k"],
        "jlens_rho": layer_result["jlens"]["rho"],
        "jlens_kappa": layer_result["jlens"]["kappa_val"],
        "leace_kappa_floor": layer_result["leace"]["kappa_val_delta_val"],
    }


# Text of a number or a dash
def fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description="k(d, eps) and rho(d, eps) across model sizes from the readout comparisons.")
    parser.add_argument("--models", default=None, help="comma-separated model names (default: every model with a readout_comparison.json)")
    args = parser.parse_args()

    start = time.time()
    names = args.models.split(",") if args.models else [p.parent.name for p in RESULTS_DIR.glob("*/readout_comparison.json")]
    configs = {name: json.loads((MODELS_DIR / name / "config.json").read_text(encoding="utf-8")) for name in names}
    names = sorted(names, key=lambda name: configs[name]["hidden_size"])

    results = {}
    headline = []
    sweep = []
    for name in names:
        d, L = configs[name]["hidden_size"], configs[name]["num_hidden_layers"]
        layers = {int(layer): r for layer, r in json.loads((RESULTS_DIR / name / "readout_comparison.json").read_text(encoding="utf-8"))["layers"].items()}
        selection_path = RESULTS_DIR / name / "layer_selection.json"
        chosen = json.loads(selection_path.read_text(encoding="utf-8"))["chosen"]["nullwalk_gradient"]["layer"] if selection_path.is_file() else None
        eligible = [layer for layer in layers if layer < int(L * (1 - PRUNE_LAYER_SHARE))]

        per_eps = {}
        for eps in EPS_GRID:
            by_layer = {layer: at_layer(layers[layer], eps, d) for layer in eligible}
            reached = [layer for layer in eligible if by_layer[layer]["rho"] is not None]
            best = min(reached, key=lambda layer: by_layer[layer]["rho"]) if reached else None
            per_eps[str(eps)] = {
                "chosen": {"layer": chosen, **at_layer(layers[chosen], eps, d)} if chosen is not None else None,
                "best": {"layer": best, **by_layer[best]} if best is not None else None,
                "per_layer": {layer: r for layer, r in by_layer.items()},
            }
        results[name] = {"d": d, "L": L, "chosen_layer": chosen, "eps": per_eps}

        for which in ("chosen", "best"):
            r = per_eps[str(HEADLINE_EPS)][which]
            if r is None:
                headline.append(f"{name:<14} {d:5d} {which:<6}   -  (no layer reaches eps)")
                continue
            headline.append(
                f"{name:<14} {d:5d} {which:<6} {fmt(r['layer'], '3d')}  {fmt(r['k'], '5d')} {fmt(r['k_over_d'], '8.5f')} {fmt(r['rho'], '6.3f')}  |  {fmt(r['random_kappa_same_k'], '7.3f')} {fmt(r['random_k'], '5d')} {fmt(r['random_rho'], '6.3f')}  |  {r['jlens_k']:2d} {r['jlens_rho']:6.3f} {r['jlens_kappa']:7.3f}  |  {fmt(r['leace_kappa_floor'], '7.3f')}"
            )

        cells = []
        for eps in EPS_GRID:
            r = per_eps[str(eps)]["chosen"] or per_eps[str(eps)]["best"]
            cells.append(f"{fmt(r['k_over_d'] if r else None, '.4f'):>7} {fmt(r['rho'] if r else None, '.3f'):>5}")
        sweep.append(f"{name:<14} {d:5d}  " + "  ".join(cells))

    out = RESULTS_DIR / "scaling.json"
    out.write_text(json.dumps({"eps_grid": list(EPS_GRID), "headline_eps": HEADLINE_EPS, "prune_layer_share": PRUNE_LAYER_SHARE, "models": results, "created": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n", encoding="utf-8")

    print("Summary:")
    print(f"eps = {HEADLINE_EPS}; chosen = layer of nullwalk_gradient from layer_selection.json, best = smallest rho(eps) among layers < 0.8 L; k on the grid of readout_comparison.py")
    print(f"{'model':<14} {'d':>5} {'layer':<6} {'l':>3}  {'k':>5} {'k/d':>8} {'rho':>6}  |  {'random kappa@k':>7} {'k_rand':>5} {'rho_rand':>6}  |  J-lens k rho kappa  |  LEACE kappa floor")
    print("\n".join(headline))
    print(f"eps sweep at the chosen layer (k/d rho per eps): eps = {', '.join(str(e) for e in EPS_GRID)}")
    print("\n".join(sweep))
    print(f"total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
