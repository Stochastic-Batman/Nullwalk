import math
import pytest

from experiments.judge_validation import cohen_kappa, report
from experiments.scaling import at_layer, first_within


LAYER = {
    "gradient": [{"k": 1, "rho": 0.02, "kappa_val": 0.5}, {"k": 2, "rho": 0.04, "kappa_val": 0.08}, {"k": 4, "rho": 0.07, "kappa_val": 0.01}],
    "random": [{"k": 1, "rho": 0.001, "kappa_val": 0.99}, {"k": 2, "rho": 0.002, "kappa_val": 0.98}, {"k": 4, "rho": 0.5, "kappa_val": 0.09}],
    "jlens": {"k": 13, "rho": 0.1, "kappa_val": 0.2},
    "leace": {"kappa_val_delta_val": 0.03},
}


def test_first_within():
    assert first_within(LAYER["gradient"], 0.1)["k"] == 2
    assert first_within(LAYER["gradient"], 0.001) is None


def test_at_layer():
    r = at_layer(LAYER, 0.1, 8)
    assert (r["k"], r["k_over_d"], r["rho"]) == (2, 0.25, 0.04)
    assert (r["random_k"], r["random_rho"], r["random_kappa_same_k"]) == (4, 0.5, 0.98)
    assert r["jlens_rho"] == 0.1 and r["leace_kappa_floor"] == 0.03
    assert at_layer(LAYER, 0.001, 8)["k"] is None


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)
    assert math.isnan(cohen_kappa([True, True], [True, True]))


def test_report_weights_strata_by_pool_size():
    pairs = [("a", True, True), ("a", True, False), ("b", False, False), ("b", False, False)]
    lines = report("x", pairs, {"a": 300, "b": 100})
    assert "agreement 0.750 (n=4)" in lines[0]
    assert any("weighted by pool sizes: agreement 0.625" in line for line in lines)
    assert lines[-1].endswith("yes/yes 1, yes/no 1, no/yes 0, no/no 2")
