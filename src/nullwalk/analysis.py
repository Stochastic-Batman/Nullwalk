"""
Analysis on saved arrays, NumPy only

Spectrum of the stacked gradients G (rows g_{i, tau}^T): singular values sigma_1 >= sigma_2 >= ..., and how many right singular vectors are needed for a given share of ||G||_F^2 = sum_q sigma_q^2

If the singular values do not decay, A has no low-rank structure and Nullwalk reduces to LEACE
"""

import numpy as np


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
