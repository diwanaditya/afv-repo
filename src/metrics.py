"""
src/metrics.py
==============
Evaluation metrics for the AFV model (Section 5 of paper).

Metrics:
  - Task-Completion Rate (TCR)
  - Mean Convergence Time (T_c)
  - AFV Intensity (I-hat)
  - Token-Echo Amplification factor g
  - Normalised AFV intensity curve
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
from scipy.special import expit


def task_completion_rate(
    h_trajectories: List[np.ndarray],
    theta_collapse: float = 0.5,
) -> float:
    """
    Compute Task-Completion Rate (TCR) from a list of hallucination trajectories.

    TCR = fraction of runs where ||h(t)||_∞ < theta_collapse for all t.

    Parameters
    ----------
    h_trajectories : list of (T+1, N) arrays
    theta_collapse : collapse threshold (default 0.5)
    """
    successes = sum(
        1 for traj in h_trajectories
        if np.max(traj) < theta_collapse
    )
    return successes / len(h_trajectories) if h_trajectories else 0.0


def mean_convergence_time(
    h_trajectories: List[np.ndarray],
    theta_collapse: float = 0.5,
) -> float:
    """
    Mean convergence time T_c = mean round at which ||h||_∞ first exceeds theta.

    For trajectories that never collapse, T_c = T (final round).

    Parameters
    ----------
    h_trajectories : list of (T+1, N) arrays
    theta_collapse : threshold

    Returns
    -------
    T_c : float (mean collapse round, or T if no collapse)
    """
    times = []
    for traj in h_trajectories:
        T = len(traj) - 1
        collapse_rounds = np.where(np.max(traj, axis=-1) > theta_collapse)[0]
        if len(collapse_rounds) > 0:
            times.append(int(collapse_rounds[0]))
        else:
            times.append(T)
    return float(np.mean(times)) if times else float("nan")


def afv_intensity(
    N: int,
    N_star: int,
    alpha_bar: float,
) -> float:
    """
    Normalised AFV intensity:  Î = σ(ᾱ · (N - N*))

    Î ≈ 0 → safe, Î ≈ 1 → full AFV regime.
    """
    return float(expit(alpha_bar * (N - N_star)))


def afv_intensity_curve(
    N_values: List[int],
    N_star: int,
    alpha_bar: float,
) -> np.ndarray:
    """Compute AFV intensity for a range of N values."""
    return np.array([afv_intensity(N, N_star, alpha_bar) for N in N_values])


def token_echo_gain(
    alpha_bar: float,
    delta_bar: float,
) -> float:
    """
    Token-echo amplification gain per feedback round:

        g = 1 + ᾱ - δ̄

    g > 1 → exponential amplification (AFV regime when ᾱ > δ̄).
    """
    return 1.0 + alpha_bar - delta_bar


def token_echo_amplitude(
    k: int,
    g: float,
    p0: float = 1.0,
) -> float:
    """
    Relative token-echo amplitude at round k:

        amplitude_k = p_0 · g^{k-1}

    Parameters
    ----------
    k  : feedback round (1-indexed)
    g  : amplification gain
    p0 : initial amplitude (normalised to 1.0 = 100%)
    """
    return p0 * (g ** (k - 1))


def tcr_theoretical(
    N: int,
    D: int,
    lam: float = 0.022,
) -> float:
    """
    Theoretical TCR from fitted exponential decay model (Section 5.2):

        TCR(N, D) = 100 · exp(-λ · N · D)

    where λ = 0.022 is fitted from simulation data.

    Returns percentage (0–100).
    """
    return 100.0 * math.exp(-lam * N * D)


def pearson_r_afv(
    N_values: List[int],
    observed_failure_rates: List[float],
    N_star: int,
    alpha_bar: float,
) -> float:
    """
    Compute Pearson correlation between predicted AFV intensity and
    observed failure rates.

    Parameters
    ----------
    N_values               : list of agent counts tested
    observed_failure_rates : observed task failure rates (0–1)
    N_star                 : theoretical threshold
    alpha_bar              : coupling coefficient

    Returns
    -------
    r : Pearson correlation coefficient
    """
    predicted = afv_intensity_curve(N_values, N_star, alpha_bar)
    observed  = np.array(observed_failure_rates)
    r = float(np.corrcoef(predicted, observed)[0, 1])
    return r


if __name__ == "__main__":
    import sys

    # Demo: compute metrics for baseline config
    alpha_bar, delta_bar = 0.55, 0.85
    N_star = 11

    print("AFV Intensity curve (ᾱ=0.55, N*=11):")
    for N in [2, 4, 6, 8, 10, 11, 12, 14, 16, 20]:
        I = afv_intensity(N, N_star, alpha_bar)
        bar = "█" * int(I * 30)
        print(f"  N={N:2d}  Î={I:.3f}  {bar}")

    g = token_echo_gain(alpha_bar, delta_bar)
    print(f"\nToken-echo gain g = {g:.3f} ({'amplifying' if g > 1 else 'dampening'})")
    print("\nToken-echo amplitudes (relative to round 1):")
    for k in range(1, 9):
        amp = token_echo_amplitude(k, g)
        print(f"  Round {k}: {amp:.2f}×  ({amp*100:.0f}%)")

    print("\nTheoretical TCR (λ=0.022):")
    print(f"  {'N':>4}  {'D=1':>8}  {'D=2':>8}  {'D=3':>8}  {'D=4':>8}  {'D=5':>8}")
    for N in [2, 4, 6, 8, 10, 12, 16, 20]:
        row = "  ".join(f"{tcr_theoretical(N, D):>8.1f}" for D in [1, 2, 3, 4, 5])
        print(f"  {N:>4}  {row}")
