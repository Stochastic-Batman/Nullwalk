"""
The methods compared in the experiments, each fitted on train at one layer and returned as an intervention for the model side (generate.edits)

- ablation: directional ablation P = I - r_hat r_hat^T at layer l only
- ablation_everywhere: the refusal paper's reference point, r_hat from layer l ablated at every activation of every layer
- leace
- nullwalk_gradient: Nullwalk with A = V_k^T, the first k right singular vectors of the stacked train gradients G at layer l
- nullwalk_jlens: Nullwalk with A = the J-lens rows j_t^T for t in R and C
- nullwalk_random: Nullwalk with A = Gamma (M = I), Gamma standard normal of shape (k, d) from numpy.random.default_rng(seed)

All Nullwalk edits use M = I and an orthonormal basis of row(A), as in fit_nullwalk

Layer selection and evaluation both call fit_intervention, so they fit exactly the same edits

This file was made for convenience, it is not an absolute necessity
"""

import numpy as np

from nullwalk.erasers import Statistics, ablation_edit, leace_edit, nullwalk_edit, orthonormal_rows
from nullwalk.generate import EverywhereAblation, Intervention, LayerEdit


METHODS = ("ablation", "ablation_everywhere", "leace", "nullwalk_gradient", "nullwalk_jlens", "nullwalk_random")


# The intervention of one method fitted with the train statistics at one layer; V_T (right singular vectors of G as rows) and k for nullwalk_gradient, J (J-lens rows) for nullwalk_jlens, k and seed for nullwalk_random
def fit_intervention(method: str, layer: int, stats: Statistics, V_T: np.ndarray | None = None, J: np.ndarray | None = None, k: int | None = None, seed: int = 0) -> Intervention:
    I = np.eye(len(stats.mu))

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
