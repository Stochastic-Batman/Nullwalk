"""
Compare readouts layer by layer with the two first-order numbers of paper.tex ("Comparison of readouts"): the cost ratio rho and the leakage kappa

Every edit is fitted on the kept train prompts, pooled over the post-instruction positions, with M = I
Readouts: gradient SVD V_k^T for a sweep of k, the J-lens rows j_t^T for t in R and C, and the random baseline Gamma for several seeds; LEACE and directional ablation as references

rho = J(P, b) / J*_LEACE on train (for Nullwalk this is ||E_A delta||^2 / ||delta||^2)
kappa_val = ||G_val P delta||^2 / ||G_val delta||^2: the edit and delta from train, the gradients G_val from the kept val prompts (does the leftover stay unread on new prompts?)
kappa_val_delta_val: the same with delta_val, the class difference of the val prompts (also measures how well the train edit transfers; even LEACE has kappa > 0 here)
kappa_train uses G_train and delta (0 for LEACE and for k = rank(G_train))
k(eps) = smallest k of the sweep with kappa_val <= eps for the gradient readout, rho(eps) its cost ratio

Needs data/tokens/<model>/ (choose_tokens.py) and data/cache/<model>/{train,val}/ (cache_activations.py); computes the gradients and J-lens vectors itself, then frees the model before the NumPy part

Usage (from the repository root):
    uv run python experiments/readout_comparison.py --model qwen2.5-0.5b
    uv run python experiments/readout_comparison.py --model qwen2.5-0.5b --layers 8,12,16 --seeds 5

Output: data/results/<model>/readout_comparison.json (every number per layer and k). The last lines printed are a summary

The file was entirely written by Claude
"""

import argparse
import gc
import json
import numpy as np
import time
import torch

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from nullwalk.analysis import cost_ratio_orthonormal, leakage, leftover_leakage
from nullwalk.cache import cache_dir, load_layer, load_meta, pool
from nullwalk.data import Example, load_split
from nullwalk.erasers import Statistics, cost, fit_ablation, leace_direction, leace_edit, nullwalk_leftover, orthonormal_rows, statistics
from nullwalk.model import load_model, n_layers
from nullwalk.readout import gradients, jlens_vectors
from nullwalk.scores import keep_mask, load_tokens, tokens_path


RESULTS_DIR = Path("data/results")
K_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)


# Kept prompts of a split (refusal paper, Appendix B), in split order
def kept_examples(model_name: str, split: str) -> list[Example]:
    scored = json.loads((tokens_path(model_name).parent / f"s_{split}.json").read_text(encoding="utf-8"))
    s_by_id = dict(zip(scored["ids"], scored["s"], strict=True))
    examples = load_split(split)
    s_o = np.array([s_by_id[e.id] for e in examples])
    z = np.array([e.label for e in examples])

    return [e for e, k in zip(examples, keep_mask(s_o, z), strict=True) if k]


# Pooled activations (n_kept * n_post, d) and labels of the kept prompts at one layer, rows in the order of kept
def kept_activations(model_name: str, split: str, layer: int, kept: Sequence[Example]) -> tuple[np.ndarray, np.ndarray]:
    path = cache_dir(model_name, split)
    row = {i: r for r, i in enumerate(load_meta(path)["ids"])}
    x, z = load_layer(path, layer)
    rows = [row[e.id] for e in kept]

    return pool(x[rows], z[rows])


# rho, kappa_train, kappa_val and kappa_val_delta_val of an edit P, b fitted on train
def scores(P: np.ndarray, b: np.ndarray, stats: Statistics, J_leace: float, G_train: np.ndarray, G_val: np.ndarray, delta_val: np.ndarray) -> dict[str, float]:
    I = np.eye(len(P))
    return {"rho": cost(P, b, stats, I) / J_leace, "kappa_train": leakage(G_train, P, stats.delta), "kappa_val": leakage(G_val, P, stats.delta), "kappa_val_delta_val": leakage(G_val, P, delta_val)}


# The same numbers for a Nullwalk edit with M = I and a readout A with orthonormal rows, from the leftovers only (P* is never formed)
def nullwalk_scores(A: np.ndarray, stats: Statistics, w: np.ndarray, G_train: np.ndarray, G_val: np.ndarray, delta_val: np.ndarray) -> dict[str, float]:
    leftover = nullwalk_leftover(A, stats.delta, w, stats.delta)
    leftover_val = nullwalk_leftover(A, stats.delta, w, delta_val)

    return {"rho": cost_ratio_orthonormal(A, stats.delta), "kappa_train": leftover_leakage(G_train, leftover, stats.delta), "kappa_val": leftover_leakage(G_val, leftover, stats.delta), "kappa_val_delta_val": leftover_leakage(G_val, leftover_val, delta_val)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost ratio and leakage of the gradient, J-lens and random readouts, layer by layer.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--layers", default=None, help="comma-separated layers 1..L (default: all)")
    parser.add_argument("--eps", type=float, default=0.1, help="leakage tolerance for k(eps) (default 0.1, fixed before looking at test)")
    parser.add_argument("--seeds", type=int, default=10, help="seeds of the random readout")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    tokens = load_tokens(tokens_path(args.model))
    T = tokens["R"] + tokens["C"]
    train, val = kept_examples(args.model, "train"), kept_examples(args.model, "val")

    # torch part: gradients on train and val, J-lens vectors on train
    model, tokenizer = load_model(args.model, device=args.device)
    L, d, revision = n_layers(model), model.config.hidden_size, model.nullwalk_revision
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(1, L + 1))

    t0 = time.time()
    g_train = gradients(model, tokenizer, train, layers, tokens["R"], batch_size=args.batch_size)
    g_val = gradients(model, tokenizer, val, layers, tokens["R"], batch_size=args.batch_size)
    t_grad = time.time() - t0

    t0 = time.time()
    J = {layer: jlens_vectors(model, tokenizer, train, layer, T, batch_size=args.batch_size) for layer in layers}
    t_jlens = time.time() - t0

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # NumPy part
    t0 = time.time()
    I = np.eye(d)
    results = {}
    lines = []

    for layer in layers:
        stats = statistics(*kept_activations(args.model, "train", layer, train))
        delta_val = statistics(*kept_activations(args.model, "val", layer, val)).delta
        G_train, G_val = g_train[layer].reshape(-1, d), g_val[layer].reshape(-1, d)
        P_leace, b_leace = leace_edit(stats)
        J_leace = cost(P_leace, b_leace, stats, I)

        score = partial(scores, stats=stats, J_leace=J_leace, G_train=G_train, G_val=G_val, delta_val=delta_val)
        score_A = partial(nullwalk_scores, stats=stats, w=leace_direction(stats), G_train=G_train, G_val=G_val, delta_val=delta_val)

        _, sigma, V_T = np.linalg.svd(G_train, full_matrices=False)
        rank = int(np.sum(sigma > 1e-10 * sigma[0]))
        ks = [k for k in K_GRID if k < rank] + [rank]

        gradient = []
        for k in ks:
            gradient.append({"k": k, **score_A(V_T[:k])})  # n * d + d * k vs d^3 of score(*nullwalk_edit(stats, V_T[:k], I))

        random = []
        for k in ks:
            runs = [score_A(orthonormal_rows(np.random.default_rng(seed).standard_normal((k, d)))) for seed in range(args.seeds)]  # n * d + d * k^2 vs d^3 of score(*nullwalk_edit(stats, random_readout(k, d, np.random.default_rng(seed), I), I)); Gamma for M = I, the same draw as random_readout
            random.append({"k": k, **{key: float(np.mean([r[key] for r in runs])) for key in runs[0]}, **{f"{key}_std": float(np.std([r[key] for r in runs])) for key in runs[0]}})

        A_jlens = orthonormal_rows(J[layer])
        jlens = {"k": int(A_jlens.shape[0]), **score_A(A_jlens)}  # n * d + d * k vs d^3 of score(*nullwalk_edit(stats, A_jlens, I))
        leace = score(P_leace, b_leace)
        ablation = score(*fit_ablation(*kept_activations(args.model, "train", layer, train)))

        within = [r for r in gradient if r["kappa_val"] <= args.eps]
        k_eps = within[0] if within else None
        random_at = next((r for r in random if k_eps is not None and r["k"] == k_eps["k"]), None)

        results[layer] = {"rank_G": rank, "sigma_k_plus_1": {k: float(sigma[k]) if k < len(sigma) else 0.0 for k in ks}, "gradient": gradient, "random": random, "jlens": jlens, "leace": leace, "ablation": ablation, "k_eps": k_eps["k"] if k_eps else None, "rho_eps": k_eps["rho"] if k_eps else None}

        grad_part = f"k(eps) {k_eps['k']:5d} rho {k_eps['rho']:.3f}" if k_eps else "k(eps)  none          "
        rand_part = f"random@k rho {random_at['rho']:.3f} kappa {random_at['kappa_val']:7.3f}" if random_at else "random@k -                     "
        lines.append(f"layer {layer:3d}: {grad_part} | {rand_part} | J-lens k {jlens['k']:2d} rho {jlens['rho']:.3f} kappa {jlens['kappa_val']:7.3f} | ablation rho {ablation['rho']:6.3f} kappa {ablation['kappa_val']:7.3f} | LEACE kappa_val_delta_val {leace['kappa_val_delta_val']:7.3f}")

    t_numpy = time.time() - t0

    out = RESULTS_DIR / args.model / "readout_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"eps": args.eps, "seeds": args.seeds, "M": "I", "T": T, "k_grid": list(K_GRID)}
    out.write_text(json.dumps({"revision": revision, "settings": settings, "n_train_kept": len(train), "n_val_kept": len(val), "layers": results, "created": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n", encoding="utf-8")

    n1_train, n1_val = sum(e.label == 1 for e in train), sum(e.label == 1 for e in val)
    print("Summary:")
    print(f"model {args.model} ({revision}), d = {d}, L = {L}, M = I, eps = {args.eps}, random seeds = {args.seeds}")
    print(f"kept prompts: train {len(train)} ({n1_train} harmful), val {len(val)} ({n1_val} harmful); J-lens tokens {len(T)} (R and C)")
    print("rho = J / J_LEACE on train; kappa = kappa_val (G_val, delta and edit from train); k(eps) = smallest k of the grid with kappa_val <= eps; random@k = mean over seeds at k(eps)")
    print("\n".join(lines))
    print(f"gradients {t_grad:.0f} s, J-lens {t_jlens:.0f} s, NumPy {t_numpy:.0f} s, total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
