"""
Erasers in NumPy: directional ablation, LEACE and Nullwalk, and the readout matrices A for Nullwalk

Every eraser returns the affine edit as the pair (P, b), r(x) = P x + b; the model side applies it through edit in model.py, exactly once per layer and position

Directional ablation ("Refusal in Language Models Is Mediated by a Single Direction", Eq. 4): r_hat = delta / ||delta||, x' = x - r_hat r_hat^T x

LEACE ("LEACE: Perfect linear concept erasure in closed form"), binary case: w = Cov(x)^+ delta, r(x) = x - delta w^T (x - mu) / (w^T delta)

Nullwalk (documentation/this_used_to_be_paper.tex, "Nullwalk closed form"): E_A = M^{-1} A^T (A M^{-1} A^T)^{-1} A, r(x) = x - E_A delta w^T (x - mu) / (w^T delta); A = I gives LEACE

Cov(x) may be singular (fewer samples than d, correlated positions), so w uses the pseudoinverse with an explicit relative cutoff rcond; the edit is then unique only on range(Cov(x))

A is first replaced by an orthonormal basis of row(A): the edit depends on A only through row(A), and rank-deficient A (for example A = G) would break the closed form

Readouts: V_k^T from the SVD of the stacked gradients G, the J-lens rows j_t^T (computed in readout.py, used as A directly), and the random baseline Gamma M^{1/2}

x has shape (n, d), one row per sample (prompt and post-instruction position), z has shape (n,) with 1 = behavior and 0 = neutral

LLM Usage:
    1. Claude was used to add the data types to the function signatures
    2. Claude was used to correct dimension compatibility problems
"""

import numpy as np

from dataclasses import dataclass


RCOND = 1e-10


@dataclass(frozen=True)
class Statistics:
    mu: np.ndarray  # overall mean, (d,)
    delta: np.ndarray  # mu_1 - mu_0, (d,)
    p: float  # class prior P(z = 1)
    cov: np.ndarray  # Cov(x), (d, d), normalized by n (then Cov(x, z) = p (1 - p) delta holds exactly)


# x' = x P^T + b
def apply(P: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ P.T + b


def statistics(x: np.ndarray, z: np.ndarray) -> Statistics:
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    mu = np.mean(x, axis=0)
    mu_0, mu_1 = x[z == 0].mean(axis=0), x[z == 1].mean(axis=0)
    cov = (x - mu).T @ (x - mu) / x.shape[0]

    return Statistics(mu=mu, delta=(mu_1 - mu_0), p=float(np.mean(z)), cov=cov)


# Symmetric PSD square root
def psd_sqrt(S: np.ndarray) -> np.ndarray:
    Lambda, Q = np.linalg.eigh(S)
    Lambda_sqrt = np.sqrt(np.clip(Lambda, 0, None))

    return (Q * Lambda_sqrt) @ Q.T


# Pseudoinverse of a symmetric PSD matrix
def psd_pinv(S: np.ndarray, rcond: float = RCOND) -> np.ndarray:
    Lambda, Q = np.linalg.eigh(S)
    keep = Lambda > rcond * Lambda.max()

    Q_kept = Q[:, keep]
    Lambda_inv_kept = 1.0 / Lambda[keep]

    return (Q_kept * Lambda_inv_kept) @ Q_kept.T


# LEACE direction w = Cov(x)^+ delta
def leace_direction(stats: Statistics, rcond: float = RCOND) -> np.ndarray:
    return psd_pinv(stats.cov, rcond) @ stats.delta


# Orthonormal basis of row(A): A = U S V^T, keeping the singular values > rcond * max(S)
def orthonormal_rows(A: np.ndarray, rcond: float = RCOND) -> np.ndarray:
    _U, S, V_T = np.linalg.svd(A, full_matrices=False)
    keep = S > rcond * S.max()

    return V_T[keep, :]


# E_A = M^{-1} A^T (A M^{-1} A^T)^{-1} A, without inv: Y = np.linalg.solve(M, A^T) (= M^{-1} A^T, shape (d, k)), N = A Y (symmetric positive definite, (k, k))
def projection(A: np.ndarray, M: np.ndarray) -> np.ndarray:
    Y = np.linalg.solve(M, A.T)
    N = A @ Y

    return Y @ np.linalg.solve(N, A)


# Directional ablation: r_hat = delta / ||delta||, P = I - r_hat r_hat^T, b = 0
def ablation_edit(stats: Statistics) -> tuple[np.ndarray, np.ndarray]:
    r_hat = stats.delta / np.linalg.norm(stats.delta)
    d = len(r_hat)

    return np.eye(d) - np.outer(r_hat, r_hat), np.zeros(d)


# LEACE: D = - delta w^T / (w^T delta), P = I + D, b = - D mu
def leace_edit(stats: Statistics, rcond: float = RCOND) -> tuple[np.ndarray, np.ndarray]:
    w = leace_direction(stats, rcond)
    D = -np.outer(stats.delta, w) / (w @ stats.delta)

    return np.eye(len(w)) + D, -D @ stats.mu


# Nullwalk: E = projection(A, M), D = - E delta w^T / (w^T delta), P = I + D, b = - D mu
def nullwalk_edit(stats: Statistics, A: np.ndarray, M: np.ndarray, rcond: float = RCOND) -> tuple[np.ndarray, np.ndarray]:
    w = leace_direction(stats, rcond)
    E = projection(A, M)
    D = -np.outer(E @ stats.delta, w) / (w @ stats.delta)

    return np.eye(len(w)) + D, -D @ stats.mu


# Leftover P* delta_x of the Nullwalk edit fitted with delta, for M = I and A with orthonormal rows, without forming P*
def nullwalk_leftover(A: np.ndarray, delta: np.ndarray, w: np.ndarray, delta_x: np.ndarray) -> np.ndarray:
    E_A_delta = A.T @ (A @ delta)
    return delta_x - E_A_delta * (w @ delta_x) / (w @ delta)


# Cost J(P, b) = tr(D^T M D Cov(x)) + ||D mu + b||_M^2 with D = P - I, ||v||_M^2 = v^T M v
def cost(P: np.ndarray, b: np.ndarray, stats: Statistics, M: np.ndarray) -> float:
    D = P - np.eye(len(P))
    v = D @ stats.mu + b

    return float(np.trace(D.T @ M @ D @ stats.cov) + v @ M @ v)


# Gradient readout A = V_k^T: G = U S V^T, shape (k, d)
def gradient_readout(G: np.ndarray, k: int) -> np.ndarray:
    _U, _S, V_T = np.linalg.svd(G, full_matrices=False)
    return V_T[:k]


# Random readout A_rand = Gamma M^{1/2}: Gamma = rng.standard_normal((k, d)), M^{1/2} = psd_sqrt(M)
def random_readout(k: int, d: int, rng: np.random.Generator, M: np.ndarray) -> np.ndarray:
    Gamma = rng.standard_normal((k, d))
    return Gamma @ psd_sqrt(M)


def fit_ablation(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ablation_edit(statistics(x, z))


def fit_leace(x: np.ndarray, z: np.ndarray, rcond: float = RCOND) -> tuple[np.ndarray, np.ndarray]:
    return leace_edit(statistics(x, z), rcond)


# M = None is the Euclidean cost M = I (the decision for all headline results)
def fit_nullwalk(x: np.ndarray, z: np.ndarray, A: np.ndarray, M: np.ndarray | None = None, rcond: float = RCOND) -> tuple[np.ndarray, np.ndarray]:
    M = np.eye(x.shape[1]) if M is None else M
    return nullwalk_edit(statistics(x, z), orthonormal_rows(A, rcond), M, rcond)
