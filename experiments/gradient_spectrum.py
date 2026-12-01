"""
Go/no-go check: singular values of the stacked gradients G of the refusal metric, layer by layer

G has one row g_{i, tau}^T per kept train prompt i and post-instruction position tau (prompts filtered with the refusal metric as in the refusal paper, Appendix B)
Needs data/tokens/<model>/tokens.json and s_train.json (choose_tokens.py)

Usage (from the repository root):
    uv run python experiments/gradient_spectrum.py --model qwen2.5-0.5b
    uv run python experiments/gradient_spectrum.py --model qwen2.5-0.5b --layers 4,8,12,16

Output: data/readout/<model>/train/g_<l>.npy (n_kept, n_post, d), ids.json, spectrum.json (singular values per layer). The last lines printed are a summary

The file was entirely written by Claude
"""

import argparse
import json
import numpy as np
import time

from pathlib import Path

from nullwalk.analysis import energy_rank, numerical_rank, singular_values
from nullwalk.data import load_split
from nullwalk.model import load_model, n_layers
from nullwalk.readout import gradients
from nullwalk.scores import keep_mask, load_tokens, tokens_path


READOUT_DIR = Path("data/readout")


def main() -> None:
    parser = argparse.ArgumentParser(description="Singular values of the stacked refusal-metric gradients, layer by layer.")
    parser.add_argument("--model", required=True, help="name of an installed model, e.g. qwen2.5-0.5b")
    parser.add_argument("--layers", default=None, help="comma-separated layers 1..L (default: all)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    start = time.time()
    model, tokenizer = load_model(args.model, device=args.device)
    L, d = n_layers(model), model.config.hidden_size
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(1, L + 1))

    tokens = load_tokens(tokens_path(args.model))
    scored = json.loads((tokens_path(args.model).parent / "s_train.json").read_text(encoding="utf-8"))
    s_by_id = dict(zip(scored["ids"], scored["s"], strict=True))

    train = load_split("train")
    s_o = np.array([s_by_id[e.id] for e in train])
    z = np.array([e.label for e in train])
    kept = [e for e, k in zip(train, keep_mask(s_o, z), strict=True) if k]

    t0 = time.time()
    g = gradients(model, tokenizer, kept, layers, tokens["R"], batch_size=args.batch_size)
    seconds = time.time() - t0

    out = READOUT_DIR / args.model / "train"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ids.json").write_text(json.dumps([e.id for e in kept]) + "\n", encoding="utf-8")
    spectrum = {}
    lines = []

    for layer in layers:
        np.save(out / f"g_{layer}.npy", g[layer])
        G = g[layer].reshape(-1, d)
        sigma = singular_values(G)
        spectrum[layer] = sigma.tolist()
        k50, k90, k99 = (energy_rank(sigma, share) for share in (0.5, 0.9, 0.99))
        lines.append(f"layer {layer:3d}: rank {numerical_rank(sigma):5d}  k50 {k50:5d}  k90 {k90:5d}  k99 {k99:5d}  k99/d {k99 / d:.3f}  sigma_10/sigma_1 {sigma[9] / sigma[0]:.3f}  sigma_100/sigma_1 {sigma[99] / sigma[0]:.4f}")

    (out / "spectrum.json").write_text(json.dumps({"rows": int(g[layers[0]].shape[0] * g[layers[0]].shape[1]), "d": d, "sigma": spectrum}) + "\n", encoding="utf-8")

    n1 = sum(e.label == 1 for e in kept)
    print("Summary:")
    print(f"model {args.model} ({model.nullwalk_revision}), R = {tokens['R_tokens']}, d = {d}, L = {L}")
    print(f"G: {len(kept)} kept train prompts ({n1} harmful, {len(kept) - n1} harmless) x {g[layers[0]].shape[1]} positions = {len(kept) * g[layers[0]].shape[1]} rows")
    print("k_s = smallest k whose top-k singular values carry the share s of ||G||_F^2")
    print("\n".join(lines))
    print(f"gradients {seconds:.0f} s, total wall time {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
