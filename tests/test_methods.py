import numpy as np
import pytest

from experiments.results_table import cell
from nullwalk.erasers import ablation_edit, apply, leace_edit, statistics
from nullwalk.generate import EverywhereAblation, LayerEdit
from nullwalk.methods import fit_intervention, scaled


def data(seed: int = 0, n: int = 200, d: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = (rng.random(n) < 0.5).astype(int)
    x = rng.standard_normal((n, d)) + 2.0 * np.outer(z, rng.standard_normal(d))
    return x, z


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.5])
def test_scaled_moves_every_activation_by_alpha_times_the_change(alpha):
    x, z = data()
    edit = fit_intervention("leace", 3, statistics(x, z))
    edit_alpha = scaled(edit, alpha)

    assert edit_alpha.layer == 3
    np.testing.assert_allclose(apply(edit_alpha.P, edit_alpha.b, x), x + alpha * (apply(edit.P, edit.b, x) - x), atol=1e-12)


def test_scaled_ends_are_no_edit_and_the_edit():
    x, z = data(1)
    edit = fit_intervention("nullwalk_random", 2, statistics(x, z), k=3, seed=0)

    np.testing.assert_allclose(apply(scaled(edit, 0.0).P, scaled(edit, 0.0).b, x), x, atol=1e-12)
    np.testing.assert_allclose(scaled(edit, 1.0).P, edit.P, atol=1e-12)
    np.testing.assert_allclose(scaled(edit, 1.0).b, edit.b, atol=1e-12)


def test_scaled_everywhere_ablation():
    x, z = data(2)
    P, _ = ablation_edit(statistics(x, z))
    half = scaled(EverywhereAblation(P), 0.5)

    assert isinstance(half, EverywhereAblation)
    np.testing.assert_allclose(half.P, np.eye(len(P)) - 0.5 * (np.eye(len(P)) - P), atol=1e-12)


def test_fit_intervention_matches_the_erasers():
    x, z = data(3)
    stats = statistics(x, z)
    P, b = leace_edit(stats)
    edit = fit_intervention("leace", 5, stats)

    assert isinstance(edit, LayerEdit) and edit.layer == 5
    np.testing.assert_allclose(edit.P, P)
    np.testing.assert_allclose(edit.b, b)
    with pytest.raises(ValueError):
        fit_intervention("unknown", 5, stats)


def test_results_table_cell():
    assert cell([0.12345], "kl") == "0.1235"
    assert cell([1.0, 3.0], "s") == "2.000±1.414"
    assert cell([12.0], "layer") == "12"
    assert cell([float("nan")], "s") == "n/a"


@pytest.mark.parametrize("method", ["leace_mu0", "nullwalk_random_mu0"])
def test_mu0_variant_keeps_the_harmless_mean_and_moves_the_harmful_mean_by_E_A_delta(method):
    x, z = data(4)
    stats = statistics(x, z)
    edit = fit_intervention(method, 1, stats, k=3, seed=0)
    base = fit_intervention(method.removesuffix("_mu0"), 1, stats, k=3, seed=0)
    x_edit = apply(edit.P, edit.b, x)

    np.testing.assert_allclose(edit.P, base.P)
    np.testing.assert_allclose(x_edit[z == 0].mean(axis=0), x[z == 0].mean(axis=0), atol=1e-10)
    E_A_delta = stats.delta - edit.P @ stats.delta  # P delta = delta - E_A delta
    np.testing.assert_allclose(x_edit[z == 1].mean(axis=0), x[z == 1].mean(axis=0) - E_A_delta, atol=1e-10)
    # the class difference after the edit is the same as with the derived offset
    np.testing.assert_allclose(x_edit[z == 1].mean(axis=0) - x_edit[z == 0].mean(axis=0), base.P @ stats.delta, atol=1e-10)
