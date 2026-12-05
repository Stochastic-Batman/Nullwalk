import numpy as np

from nullwalk.analysis import energy_rank, numerical_rank, singular_values


def test_singular_values_of_a_known_matrix():
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    V, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    sigma = np.array([5.0, 3.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    G = U[:, :8] @ np.diag(sigma) @ V.T

    np.testing.assert_allclose(singular_values(G), sigma, atol=1e-12)
    assert numerical_rank(singular_values(G)) == 4


def test_energy_rank():
    sigma = np.array([3.0, 2.0, 1.0, 1.0, 1.0])  # squares 9, 4, 1, 1, 1 of 16
    assert energy_rank(sigma, 0.5) == 1
    assert energy_rank(sigma, 0.8) == 2
    assert energy_rank(sigma, 0.85) == 3
    assert energy_rank(sigma, 1.0) == 5


def test_gradient_identity_from_the_paper():
    # this_used_to_be_paper.tex: ||G v||^2 = sum_q sigma_q^2 (v_q^T v)^2, and on ker(V_k^T) it is at most sigma_{k+1}^2 ||v||^2
    rng = np.random.default_rng(1)
    G = rng.standard_normal((40, 6)) @ np.diag([4.0, 2.0, 1.0, 0.5, 0.2, 0.1])
    _, sigma, Vt = np.linalg.svd(G, full_matrices=False)
    v = rng.standard_normal(6)

    assert np.isclose(np.sum((G @ v) ** 2), np.sum(sigma**2 * (Vt @ v) ** 2))
    k = 2
    w = v - Vt[:k].T @ (Vt[:k] @ v)  # projection onto ker(V_k^T)
    assert np.sum((G @ w) ** 2) <= sigma[k] ** 2 * np.sum(w**2) + 1e-12
