"""
The methods compared in the experiments, each fitted on train at one layer and returned as an intervention for the model side (generate.edits)

- ablation: directional ablation P = I - r_hat r_hat^T at layer l only
- ablation_everywhere: the refusal paper's reference point, r_hat from layer l ablated at every activation of every layer
- leace
- nullwalk_gradient: Nullwalk with A = V_k^T, the first k right singular vectors of the stacked train gradients G at layer l
- nullwalk_jlens: Nullwalk with A = the J-lens rows j_t^T for t in R and C
- nullwalk_random: Nullwalk with A = Gamma (M = I), Gamma standard normal of shape (k, d) from numpy.random.default_rng(seed)

All Nullwalk edits use M = I and an orthonormal basis of row(A), as in fit_nullwalk

Anchor variants <method>_mu0 for leace and the three Nullwalk readouts (decided 3 December 2026): the same P, but the edit is anchored at the harmless mean mu_0 = mu - p delta instead of the overall mean mu, x' = x - E_A delta w^T (x - mu_0) / (w^T delta), i.e. b = -(P - I) mu_0. Harmless prompts then stay where they are on average and harmful prompts move the full E_A delta; Cov(A x', z) = 0 still holds, since a constant shift does not change a covariance. Directional ablation has no offset and has no variant

Layer selection and evaluation both call fit_intervention, so they fit exactly the same edits

scaled(intervention, alpha) moves every activation by alpha times the method's own change, x -> x + alpha (P x + b - x), i.e. P_alpha = I + alpha (P - I), b_alpha = alpha b; alpha = 1 is the fitted edit, alpha = 0 no edit. It is used to compare the methods at equal refusal removal (experiments/matched_strength.py)

This file was made for convenience, it is not an absolute necessity
"""

import numpy as np

from collections.abc import Sequence
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nullwalk.cache import kept_activations
from nullwalk.data import Example
from nullwalk.erasers import Statistics, ablation_edit, leace_edit, nullwalk_edit, orthonormal_rows, statistics
from nullwalk.generate import EverywhereAblation, Intervention, LayerEdit
from nullwalk.readout import gradients, jlens_vectors


METHODS = ("ablation", "ablation_everywhere", "leace", "nullwalk_gradient", "nullwalk_jlens", "nullwalk_random")
MU0_METHODS = ("leace_mu0", "nullwalk_gradient_mu0", "nullwalk_jlens_mu0", "nullwalk_random_mu0")


# The intervention of one method fitted with the train statistics at one layer; V_T (right singular vectors of G as rows) and k for nullwalk_gradient, J (J-lens rows) for nullwalk_jlens, k and seed for nullwalk_random
def fit_intervention(method: str, layer: int, stats: Statistics, V_T: np.ndarray | None = None, J: np.ndarray | None = None, k: int | None = None, seed: int = 0) -> Intervention:
    I = np.eye(len(stats.mu))

    if method in MU0_METHODS:
        edit = fit_intervention(method.removesuffix("_mu0"), layer, stats, V_T, J, k, seed)
        return LayerEdit(layer, edit.P, -(edit.P - I) @ (stats.mu - stats.p * stats.delta))

    match method:
        case "ablation":
            return LayerEdit(layer, *ablation_edit(stats))
        case "ablation_everywhere":
            return EverywhereAblation(ablation_edit(stats)[0])
        case "leace":
            return LayerEdit(layer, *leace_edit(stats))
        case "nullwalk_gradient":
            return LayerEdit(layer, *nullwalk_edit(stats, V_T[:k], I))
        case "nullwalk_jlens":
            return LayerEdit(layer, *nullwalk_edit(stats, orthonormal_rows(J), I))
        case "nullwalk_random":
            Gamma = np.random.default_rng(seed).standard_normal((k, len(stats.mu)))
            return LayerEdit(layer, *nullwalk_edit(stats, orthonormal_rows(Gamma), I))

    raise ValueError(f"unknown method {method!r}")


# Every requested method fitted on the kept train prompts at its layer chosen on val (layer_selection.json "chosen"): (tag, intervention, layer) with tags method and nullwalk_random_s<seed>, and the methods without an eligible layer
def chosen_interventions(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, model_name: str, train: Sequence[Example], chosen: dict[str, dict], methods: Sequence[str], R: Sequence[int], T: Sequence[int], seeds: int = 1, batch_size: int = 16) -> tuple[list[tuple[str, Intervention, int]], list[str]]:
    d = model.config.hidden_size
    runs: list[tuple[str, Intervention, int]] = []
    skipped = []

    for method in methods:
        layer = chosen[method]["layer"]
        if layer is None:
            skipped.append(method)
            continue

        stats = statistics(*kept_activations(model_name, "train", layer, train))
        base = method.removesuffix("_mu0")
        if base == "nullwalk_gradient":
            _, _, V_T = np.linalg.svd(gradients(model, tokenizer, train, [layer], R, batch_size=batch_size)[layer].reshape(-1, d), full_matrices=False)
            runs.append((method, fit_intervention(method, layer, stats, V_T=V_T, k=chosen[method]["k"]), layer))
        elif base == "nullwalk_jlens":
            runs.append((method, fit_intervention(method, layer, stats, J=jlens_vectors(model, tokenizer, train, layer, T, batch_size=batch_size)), layer))
        elif base == "nullwalk_random":
            runs += [(f"{method}_s{seed}", fit_intervention(method, layer, stats, k=chosen[method]["k"], seed=seed), layer) for seed in range(seeds)]
        else:
            runs.append((method, fit_intervention(method, layer, stats), layer))

    return runs, skipped


# The intervention with every change x' - x multiplied by alpha
def scaled(intervention: Intervention, alpha: float) -> Intervention:
    I = np.eye(len(intervention.P))

    if isinstance(intervention, EverywhereAblation):
        return EverywhereAblation(I + alpha * (intervention.P - I))

    return LayerEdit(intervention.layer, I + alpha * (intervention.P - I), alpha * intervention.b)
