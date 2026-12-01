import numpy as np
import pytest

from nullwalk.analysis import cost_ratio, cost_ratio_orthonormal, leakage, leftover_leakage
from nullwalk.erasers import RCOND, apply, cost, fit_ablation, fit_leace, fit_nullwalk, gradient_readout, leace_direction, leace_edit, nullwalk_edit, nullwalk_leftover, orthonormal_rows, projection, psd_pinv, psd_sqrt, random_readout, statistics


D = 8
N = 200


# Two classes of equal size with different means and a random correlated covariance
def make_data(seed: int, n: int = N, d: int = D) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = np.repeat([1, 0], n // 2)
    x = rng.standard_normal((n, d)) @ rng.standard_normal((d, d)) + np.outer(z, rng.standard_normal(d)) + rng.standard_normal(d)

    return x, z


def random_spd(seed: int, d: int = D) -> np.ndarray:
    B = np.random.default_rng(seed).standard_normal((d, d))
    return B @ B.T + d * np.eye(d)


# Empirical Cov(x, z) = E[(x - mu)(z - p)]
def cross_cov(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)).T @ (z - z.mean()) / len(z)


# --- statistics and linear algebra ---


def test_statistics():
    x, z = make_data(0)
    stats = statistics(x, z)

    np.testing.assert_allclose(stats.mu, x.mean(axis=0))
    np.testing.assert_allclose(stats.delta, x[z == 1].mean(axis=0) - x[z == 0].mean(axis=0))
    assert stats.p == pytest.approx(0.5)
    np.testing.assert_allclose(stats.cov, np.cov(x.T, bias=True))
    np.testing.assert_allclose(cross_cov(x, z), stats.p * (1 - stats.p) * stats.delta, atol=1e-12)  # Cov(x, z) = p (1 - p) delta


def test_psd_sqrt_squares_to_the_matrix():
    S = statistics(*make_data(1)).cov
    root = psd_sqrt(S)

    np.testing.assert_allclose(root, root.T, atol=1e-12)
    np.testing.assert_allclose(root @ root, S, atol=1e-10)


def test_psd_pinv_of_a_singular_covariance():
    # n = 6 samples in d = 10: Cov(x) has rank at most 5
    x, z = make_data(2, n=6, d=10)
    stats = statistics(x, z)
    S_pinv = psd_pinv(stats.cov)

    np.testing.assert_allclose(S_pinv, np.linalg.pinv(stats.cov, hermitian=True, rtol=RCOND), atol=1e-8)
    np.testing.assert_allclose(stats.cov @ S_pinv @ stats.delta, stats.delta, atol=1e-10)  # delta in range(Cov(x))


def test_orthonormal_rows_keep_the_row_space():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((5, 2)) @ rng.standard_normal((2, D))  # 5 rows of rank 2
    B = orthonormal_rows(A)

    assert B.shape == (2, D)
    np.testing.assert_allclose(B @ B.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(A - A @ B.T @ B, 0, atol=1e-10)  # rows of A lie in row(B)


def test_projection_is_an_M_orthogonal_projection():
    rng = np.random.default_rng(4)
    A = rng.standard_normal((3, D))
    M = random_spd(4)
    E = projection(A, M)

    np.testing.assert_allclose(E @ E, E, atol=1e-10)
    np.testing.assert_allclose(M @ E, E.T @ M, atol=1e-10)
    np.testing.assert_allclose(projection(np.eye(D), M), np.eye(D), atol=1e-10)


def test_projection_depends_only_on_the_row_space():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((3, D))
    B = rng.standard_normal((3, 3))  # invertible with probability 1
    M = random_spd(5)

    np.testing.assert_allclose(projection(B @ A, M), projection(A, M), atol=1e-10)


# --- directional ablation ---


def test_ablation_removes_delta_and_is_idempotent():
    x, z = make_data(6)
    stats = statistics(x, z)
    P, b = fit_ablation(x, z)

    np.testing.assert_allclose(P @ stats.delta, 0, atol=1e-10)
    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    np.testing.assert_allclose(b, 0)


# --- LEACE ---


def test_leace_makes_the_class_means_equal():
    x, z = make_data(7)
    x_new = apply(*fit_leace(x, z), x)

    np.testing.assert_allclose(cross_cov(x_new, z), 0, atol=1e-10)


def test_leace_with_a_singular_covariance():
    x, z = make_data(8, n=6, d=10)
    x_new = apply(*fit_leace(x, z), x)

    np.testing.assert_allclose(cross_cov(x_new, z), 0, atol=1e-8)


def test_leace_equals_the_general_form():
    # r(x) = x - W^+ P_{W Cov(x, z)} W (x - mu) with W = (Cov(x)^{1/2})^+, computed here with eigh
    x, z = make_data(9)
    stats = statistics(x, z)
    lam, Q = np.linalg.eigh(stats.cov)
    W = Q @ np.diag(lam**-0.5) @ Q.T
    W_pinv = Q @ np.diag(lam**0.5) @ Q.T
    u = W @ (stats.p * (1 - stats.p) * stats.delta)
    general = x - (x - stats.mu) @ (W_pinv @ np.outer(u, u) / (u @ u) @ W).T

    np.testing.assert_allclose(apply(*leace_edit(stats), x), general, atol=1e-9)


def test_leace_cost():
    # J*_LEACE = ||delta||_M^2 / (w^T delta)
    x, z = make_data(10)
    stats = statistics(x, z)
    M = random_spd(10)
    w = leace_direction(stats)

    assert cost(*leace_edit(stats), stats, M) == pytest.approx(stats.delta @ M @ stats.delta / (w @ stats.delta), rel=1e-10)


# --- Nullwalk ---


def test_nullwalk_satisfies_the_constraint():
    x, z = make_data(11)
    stats = statistics(x, z)
    A = np.random.default_rng(11).standard_normal((3, D))
    P, _ = nullwalk_edit(stats, A, random_spd(11))

    np.testing.assert_allclose(A @ P @ stats.delta, 0, atol=1e-10)
    np.testing.assert_allclose(cross_cov(apply(*fit_nullwalk(x, z, A, random_spd(11)), x), z) @ A.T, 0, atol=1e-10)  # A Cov(r(x), z) = 0


def test_nullwalk_with_the_identity_is_leace():
    x, z = make_data(12)
    P_leace, b_leace = fit_leace(x, z)
    P, b = fit_nullwalk(x, z, np.eye(D), random_spd(12))

    np.testing.assert_allclose(P, P_leace, atol=1e-10)
    np.testing.assert_allclose(b, b_leace, atol=1e-10)


def test_nullwalk_is_optimal_among_feasible_edits():
    # P* + H with A H delta = 0 is feasible; with the optimal offset b = mu - P mu its cost is never lower
    x, z = make_data(13)
    stats = statistics(x, z)
    rng = np.random.default_rng(13)
    A = rng.standard_normal((3, D))
    M = random_spd(13)
    P, b = nullwalk_edit(stats, A, M)
    J = cost(P, b, stats, M)

    for _ in range(20):
        H = rng.standard_normal((D, D))
        H -= np.linalg.pinv(A) @ np.outer(A @ H @ stats.delta, stats.delta) / (stats.delta @ stats.delta)
        assert np.allclose(A @ H @ stats.delta, 0, atol=1e-10)
        for eps in (1e-3, 1e-1, 1.0):
            P_h = P + eps * H
            assert cost(P_h, stats.mu - P_h @ stats.mu, stats, M) >= J * (1 - 1e-12)


def test_nullwalk_cost_is_rho_times_the_leace_cost():
    x, z = make_data(14)
    stats = statistics(x, z)
    A = np.random.default_rng(14).standard_normal((3, D))
    M = random_spd(14)
    rho = cost_ratio(A, stats.delta, M)

    assert 0 < rho <= 1
    assert cost(*nullwalk_edit(stats, A, M), stats, M) == pytest.approx(rho * cost(*leace_edit(stats), stats, M), rel=1e-10)


def test_rho_of_a_single_gradient():
    # rho(g^T) = (g^T delta)^2 / ((g^T M^{-1} g) ||delta||_M^2)
    rng = np.random.default_rng(15)
    g, delta = rng.standard_normal(D), rng.standard_normal(D)
    M = random_spd(15)
    expected = (g @ delta) ** 2 / ((g @ np.linalg.solve(M, g)) * (delta @ M @ delta))

    assert cost_ratio(g[None, :], delta, M) == pytest.approx(expected, rel=1e-10)


def test_readout_G_and_its_full_rank_svd_give_the_same_edit():
    # G with more rows than d and rank r < d; A = G is orthonormalized inside fit_nullwalk
    x, z = make_data(16)
    rng = np.random.default_rng(16)
    r = 3
    G = rng.standard_normal((30, r)) @ rng.standard_normal((r, D))
    M = random_spd(16)
    P_G, b_G = fit_nullwalk(x, z, G, M)
    P_V, b_V = fit_nullwalk(x, z, gradient_readout(G, r), M)

    np.testing.assert_allclose(P_G, P_V, atol=1e-10)
    np.testing.assert_allclose(b_G, b_V, atol=1e-10)


def test_gradient_readout_and_the_truncation_bound():
    rng = np.random.default_rng(17)
    G = rng.standard_normal((40, D)) @ np.diag([4.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05])
    sigma = np.linalg.svd(G, compute_uv=False)
    k = 3
    V_k = gradient_readout(G, k)

    np.testing.assert_allclose(V_k @ V_k.T, np.eye(k), atol=1e-12)
    for _ in range(20):
        v = rng.standard_normal(D)
        v -= V_k.T @ (V_k @ v)  # in ker(V_k^T)
        assert np.sum((G @ v) ** 2) <= sigma[k] ** 2 * np.sum(v**2) * (1 + 1e-12)


def test_refitting_on_edited_activations_gives_the_identity():
    x, z = make_data(18)
    A = np.random.default_rng(18).standard_normal((3, D))
    x_new = apply(*fit_nullwalk(x, z, A), x)
    P, b = fit_nullwalk(x_new, z, A)

    np.testing.assert_allclose(P, np.eye(D), atol=1e-8)
    np.testing.assert_allclose(b, 0, atol=1e-8)


def test_applying_the_edit_twice_breaks_the_constraint():
    # A P*^2 delta = - (w^T (I - E_A) delta / (w^T delta)) A delta, which is 0 only if w^T (I - E_A) delta = 0
    x, z = make_data(19)
    stats = statistics(x, z)
    A = np.random.default_rng(19).standard_normal((3, D))
    M = np.eye(D)
    P, _ = nullwalk_edit(stats, A, M)
    w = leace_direction(stats)
    c = w @ (np.eye(D) - projection(A, M)) @ stats.delta / (w @ stats.delta)

    np.testing.assert_allclose(A @ P @ P @ stats.delta, -c * (A @ stats.delta), atol=1e-10)
    assert abs(c) > 1e-6


# --- leakage ---


def test_leakage_of_the_paper_example():
    # d = 2, delta = (1, 1), G = (1, -0.9), A = (1, 0): P* delta = (0, 1) and kappa = 0.81 / 0.01 = 81
    delta = np.array([1.0, 1.0])
    G = np.array([[1.0, -0.9]])
    P = np.eye(2) - np.outer([1.0, 0.0], [1.0, 1.0]) / 2  # Cov(x) = I, so w = delta

    np.testing.assert_allclose(P @ delta, [0.0, 1.0])
    assert leakage(G, P, delta) == pytest.approx(81.0)


def test_no_leakage_for_the_full_gradient_readout_and_leace():
    x, z = make_data(20)
    stats = statistics(x, z)
    rng = np.random.default_rng(20)
    G = rng.standard_normal((30, 4)) @ rng.standard_normal((4, D))

    assert leakage(G, nullwalk_edit(stats, gradient_readout(G, 4), np.eye(D))[0], stats.delta) == pytest.approx(0, abs=1e-18)
    assert leakage(G, leace_edit(stats)[0], stats.delta) == pytest.approx(0, abs=1e-18)


# --- random baseline ---


def test_random_readout_has_mean_rho_k_over_d():
    rng = np.random.default_rng(21)
    delta = rng.standard_normal(D)
    M = random_spd(21)
    k = 3
    rhos = np.array([cost_ratio(random_readout(k, D, np.random.default_rng(seed), M), delta, M) for seed in range(2000)])

    assert abs(rhos.mean() - k / D) < 4 * rhos.std() / np.sqrt(len(rhos))


def test_random_readout_has_mean_kappa_at_least_one_minus_k_over_d_squared():
    x, z = make_data(22)
    stats = statistics(x, z)
    G = np.random.default_rng(22).standard_normal((30, D))
    M = np.eye(D)
    k = 3
    kappas = np.array([leakage(G, nullwalk_edit(stats, random_readout(k, D, np.random.default_rng(seed), M), M)[0], stats.delta) for seed in range(2000)])

    assert kappas.mean() >= (1 - k / D) ** 2 - 4 * kappas.std() / np.sqrt(len(kappas))


# --- fast path for M = I (readout_comparison.py) ---


def test_fast_path_matches_the_full_edit():
    x, z = make_data(23)
    stats = statistics(x, z)
    rng = np.random.default_rng(23)
    A = orthonormal_rows(rng.standard_normal((3, D)))
    G = rng.standard_normal((30, D))
    delta_x = rng.standard_normal(D)
    I = np.eye(D)
    P, _ = nullwalk_edit(stats, A, I)
    w = leace_direction(stats)

    np.testing.assert_allclose(nullwalk_leftover(A, stats.delta, w, delta_x), P @ delta_x, atol=1e-10)
    np.testing.assert_allclose(nullwalk_leftover(A, stats.delta, w, stats.delta), P @ stats.delta, atol=1e-10)
    assert cost_ratio_orthonormal(A, stats.delta) == pytest.approx(cost_ratio(A, stats.delta, I), rel=1e-10)
    assert leftover_leakage(G, P @ delta_x, delta_x) == pytest.approx(leakage(G, P, delta_x), rel=1e-10)
