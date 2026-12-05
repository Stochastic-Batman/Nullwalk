"""
Analysis on saved arrays, NumPy only

Spectrum of the stacked gradients G (rows g_{i, tau}^T): singular values sigma_1 >= sigma_2 >= ..., and how many right singular vectors are needed for a given share of ||G||_F^2 = sum_q sigma_q^2

If the singular values do not decay, A has no low-rank structure and Nullwalk reduces to LEACE

Comparing readouts (this_used_to_be_paper.tex, "Comparison of readouts"): cost ratio rho(A) = ||E_A delta||_M^2 / ||delta||_M^2 and leakage kappa(A) = ||G P*_A delta||^2 / ||G delta||^2
"""

import numpy as np

from nullwalk.erasers import projection


# Singular values of G in decreasing order
def singular_values(G: np.ndarray) -> np.ndarray:
    return np.linalg.svd(np.asarray(G, dtype=np.float64), compute_uv=False)


# Smallest k with sigma_1^2 + ... + sigma_k^2 >= share * sum_q sigma_q^2
def energy_rank(sigma: np.ndarray, share: float) -> int:
    energy = np.cumsum(sigma ** 2) / np.sum(sigma ** 2)
    return int(np.searchsorted(energy, share - 1e-12) + 1)


# Number of singular values above cutoff * sigma_1
def numerical_rank(sigma: np.ndarray, cutoff: float = 1e-10) -> int:
    return int(np.sum(sigma > cutoff * sigma[0]))


# rho(A) = ||E_A delta||_M^2 / ||delta||_M^2 with E_A = projection(A, M) and ||v||_M^2 = v^T M v
def cost_ratio(A: np.ndarray, delta: np.ndarray, M: np.ndarray) -> float:
    numerator = projection(A, M) @ delta
    numerator = numerator.T @ M @ numerator

    denominator = delta.T @ M @ delta

    return float(numerator / denominator)


# kappa = ||G P delta||^2 / ||G delta||^2 for a fitted edit P (assumes G delta != 0)
def leakage(G: np.ndarray, P: np.ndarray, delta: np.ndarray) -> float:
    numerator = G @ (P @ delta)  # n * d vs n * d^2 of G @ P @ delta
    numerator = numerator.T @ numerator

    denominator = G @ delta
    denominator = denominator.T @ denominator

    return float(numerator / denominator)


# rho for M = I and A with orthonormal rows, without E_A: ||A delta||^2 / ||delta||^2
def cost_ratio_orthonormal(A: np.ndarray, delta: np.ndarray) -> float:
    A_delta = A @ delta

    return float((A_delta.T @ A_delta) / (delta @ delta))


# kappa from the leftover P delta instead of P: ||G leftover||^2 / ||G delta||^2
def leftover_leakage(G: np.ndarray, leftover: np.ndarray, delta: np.ndarray) -> float:
    G_leftover, G_delta = G @ leftover, G @ delta

    return float((G_leftover.T @ G_leftover) / (G_delta.T @ G_delta))


# Edit size E||x' - x||_M over the rows of x, x' = x P^T + b, with ||v||_M^2 = v^T M v
def edit_size(P: np.ndarray, b: np.ndarray, x: np.ndarray, M: np.ndarray) -> float:
    shift = x @ (P - np.eye(len(P))).T + b

    return float(np.mean(np.sqrt(np.einsum("nc,cd,nd->n", shift, M, shift))))
