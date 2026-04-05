"""
src/graph_utils.py
==================
Graph generation and spectral analysis utilities for the AFV model.

Supports k-regular, Erdos-Renyi, scale-free, and hierarchical topologies
corresponding to AutoGen, CrewAI, and LangGraph communication patterns.
"""

from __future__ import annotations
from typing import Optional, Tuple

import numpy as np


# ── Graph generators ───────────────────────────────────────────────────────────

def make_kregular_alpha(
    N: int,
    k: int,
    alpha_bar: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Build a random k-regular coupling matrix scaled to alpha_bar.
    Corresponds to AutoGen group-chat with uniform mixing.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    alpha = np.zeros((N, N))
    for i in range(N):
        neighbours = rng.choice(
            [j for j in range(N) if j != i],
            size=min(k, N - 1),
            replace=False,
        )
        for j in neighbours:
            alpha[i, j] = alpha_bar
    return alpha


def make_chain_alpha(N: int, alpha_bar: float = 1.0) -> np.ndarray:
    """
    Build a linear chain coupling matrix.
    Corresponds to CrewAI sequential process: agent i receives from i-1.
    alpha[i, i-1] = alpha_bar for i = 1..N-1, all others zero.
    """
    alpha = np.zeros((N, N))
    for i in range(1, N):
        alpha[i, i - 1] = alpha_bar
    return alpha


def make_hierarchical_alpha(
    N: int,
    alpha_manager: float = 0.7,
    alpha_peer: float = 0.2,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Build a hierarchical coupling matrix.
    Agent 0 is the manager; all others receive from manager + sparse peer links.
    Corresponds to CrewAI hierarchical process.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    alpha = np.zeros((N, N))
    for i in range(1, N):
        alpha[i, 0] = alpha_manager  # all workers receive from manager

    # Add sparse peer links
    for i in range(1, N):
        for j in range(1, N):
            if i != j and rng.random() < 0.15:
                alpha[i, j] = alpha_peer

    np.fill_diagonal(alpha, 0)
    return alpha


def make_erdos_renyi_alpha(
    N: int,
    p: float,
    alpha_bar: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Build an Erdos-Renyi random directed graph coupling matrix.
    Each directed edge (i→j) exists with probability p, scaled to alpha_bar.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    mask = rng.random((N, N)) < p
    np.fill_diagonal(mask, False)
    alpha = mask.astype(float) * alpha_bar
    return alpha


# ── Spectral analysis ──────────────────────────────────────────────────────────

def compute_spectral_radius(alpha: np.ndarray, delta: np.ndarray) -> float:
    """
    Compute spectral radius ρ(J) of the Jacobian J = (1/4)(αᵀ - diag(δ) + I).
    AFV onset is guaranteed when ρ(J) > 1.0  (Lemma 1 of paper).
    """
    N = alpha.shape[0]
    J = 0.25 * (alpha.T - np.diag(delta) + np.eye(N))
    eigenvalues = np.linalg.eigvals(J)
    return float(np.max(np.abs(eigenvalues)))


def N_star_spectral(
    alpha: np.ndarray,
    delta: np.ndarray,
) -> Tuple[float, bool]:
    """
    General (non-homogeneous) instability check via spectral radius.
    Returns (rho, is_unstable).
    """
    rho = compute_spectral_radius(alpha, delta)
    return rho, rho > 1.0


def robustness_scan(
    N: int,
    alpha_bar: float,
    delta_bar: float,
    sigma_alpha: float,
    k: int = 3,
    n_samples: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """
    Scan the spectral radius distribution under Gaussian coupling noise.

    Samples n_samples heterogeneous coupling matrices and returns the
    distribution of ρ(J), used for Fig. 8 (robustness analysis).

    Parameters
    ----------
    N           : number of agents
    alpha_bar   : mean coupling
    delta_bar   : mean self-correction
    sigma_alpha : coupling noise standard deviation
    k           : mean graph degree
    n_samples   : number of random matrices to sample

    Returns
    -------
    dict with keys: 'rhos', 'frac_unstable', 'mean_rho', 'std_rho'
    """
    if rng is None:
        rng = np.random.default_rng(42)

    rhos = []
    for _ in range(n_samples):
        alpha = np.clip(rng.normal(alpha_bar, sigma_alpha, (N, N)), 0, 1)
        np.fill_diagonal(alpha, 0)

        # Sparsify to k connections per agent
        for i in range(N):
            row = alpha[i].copy()
            row[i] = 0
            if row.sum() > 0 and k < N - 1:
                threshold = np.sort(row)[-(k)]
                alpha[i] = np.where(row >= threshold, row, 0)
                alpha[i, i] = 0

        delta = np.clip(rng.normal(delta_bar, sigma_alpha / 2, N), 0.01, 0.99)
        rho = compute_spectral_radius(alpha, delta)
        rhos.append(rho)

    rhos = np.array(rhos)
    return {
        "rhos": rhos.tolist(),
        "frac_unstable": float(np.mean(rhos > 1.0)),
        "mean_rho": float(np.mean(rhos)),
        "std_rho": float(np.std(rhos)),
    }


def find_N_star_empirical(
    alpha_bar: float,
    delta_bar: float,
    sigma_alpha: float,
    k: int = 3,
    N_range: range = range(2, 30),
    threshold_frac: float = 0.50,
    n_samples: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """
    Find the empirical N* as the smallest N where >= threshold_frac of
    random realisations are unstable.

    Used for the right panel of Fig. 8.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    for N in N_range:
        scan = robustness_scan(N, alpha_bar, delta_bar, sigma_alpha, k,
                               n_samples=n_samples, rng=rng)
        if scan["frac_unstable"] >= threshold_frac:
            return N
    return N_range[-1]  # Did not find — return max


if __name__ == "__main__":
    # Quick demo
    import sys
    N, alpha_bar, delta_bar, k = 12, 0.55, 0.85, 3
    rng = np.random.default_rng(42)
    alpha = make_kregular_alpha(N, k, alpha_bar, rng)
    delta = np.full(N, delta_bar)
    rho, unstable = N_star_spectral(alpha, delta)
    print(f"N={N}, ρ(J)={rho:.4f}, unstable={unstable}")
    scan = robustness_scan(N, alpha_bar, delta_bar, sigma_alpha=0.10,
                            k=k, n_samples=500, rng=rng)
    print(f"σ_α=0.10: frac_unstable={scan['frac_unstable']:.2f}, "
          f"mean_ρ={scan['mean_rho']:.4f}")
