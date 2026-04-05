"""
src/afv_model.py
================
Core implementation of the Agentic Feedback Vortex (AFV) dynamical system.

Implements:
  - Hallucination propagation dynamics  (Eq. 1-2 from paper)
  - Lyapunov stability / spectral radius check (Lemma 1)
  - Closed-form criticality threshold N*(D, alpha) (Eq. 4)
  - Alpha estimation utilities (Section 3.1)
  - AFV intensity metric I-hat

Reference:
  Diwan, A. (2025). Agentic Feedback Vortex: Formalising an Emergent
  Failure Mode in Decentralised Multi-Agent LLM Architectures.
  IntelliSys 2025, Springer LNNS.
"""

from __future__ import annotations

import argparse
import math
from typing import Optional

import numpy as np
from scipy.special import expit  # logistic sigmoid


# ── Sigmoid helper ─────────────────────────────────────────────────────────────

def sigma(x: np.ndarray) -> np.ndarray:
    """Logistic sigmoid σ(x) = 1 / (1 + e^{-x})."""
    return expit(x)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Dynamical system  (Eq. 1 – 2)
# ══════════════════════════════════════════════════════════════════════════════

class AFVSystem:
    """
    Discrete-time hallucination propagation model for an N-agent network.

    Parameters
    ----------
    alpha : np.ndarray, shape (N, N)
        Coupling matrix. alpha[i, j] = coupling from agent j → agent i.
        Diagonal is zero.
    delta : np.ndarray, shape (N,)
        Per-agent self-correction capacities δ_i ∈ [0, 1].
    theta_collapse : float
        Task-collapse hallucination threshold (default 0.5).
    """

    def __init__(
        self,
        alpha: np.ndarray,
        delta: np.ndarray,
        theta_collapse: float = 0.5,
    ):
        N = alpha.shape[0]
        assert alpha.shape == (N, N), "alpha must be square"
        assert delta.shape == (N,),   "delta must be length N"

        self.N = N
        self.alpha = alpha.copy()
        self.delta = delta.copy()
        self.theta_collapse = theta_collapse

        # Pre-compute the propagation matrix  A = αᵀ - diag(δ) + I
        self.A = alpha.T - np.diag(delta) + np.eye(N)

        # Jacobian at h*=0:  J = (1/4) * A
        self.J = 0.25 * self.A

    @property
    def spectral_radius(self) -> float:
        """ρ(J) — instability if > 1."""
        return float(np.max(np.abs(np.linalg.eigvals(self.J))))

    @property
    def is_unstable(self) -> bool:
        """True iff AFV onset is guaranteed (Lemma 1)."""
        return self.spectral_radius > 1.0

    def step(self, h: np.ndarray) -> np.ndarray:
        """
        Advance hallucination vector by one feedback round (Eq. 1).

        h_{t+1} = σ(A · h_t)
        """
        return sigma(self.A @ h)

    def simulate(
        self,
        h0: Optional[np.ndarray] = None,
        T: int = 500,
        rng: Optional[np.random.Generator] = None,
    ) -> dict:
        """
        Run T feedback rounds from initial hallucination state h0.

        Parameters
        ----------
        h0 : initial state (default: small random noise near zero)
        T  : number of rounds
        rng: numpy Generator for reproducibility

        Returns
        -------
        dict with keys:
          'h_trajectory'   : (T+1, N) array of hallucination states
          'afv_triggered'  : bool — did ||h||_∞ exceed theta_collapse?
          'trigger_round'  : int or None
          'mean_hr'        : mean hallucination rate at final round
          'tcr'            : 1.0 if no collapse, 0.0 if collapsed
        """
        if rng is None:
            rng = np.random.default_rng(42)
        if h0 is None:
            h0 = rng.uniform(0.0, 0.05, self.N)

        trajectory = np.zeros((T + 1, self.N))
        trajectory[0] = h0.copy()

        afv_triggered = False
        trigger_round = None

        for t in range(T):
            trajectory[t + 1] = self.step(trajectory[t])
            if not afv_triggered and np.max(trajectory[t + 1]) > self.theta_collapse:
                afv_triggered = True
                trigger_round = t + 1

        return {
            "h_trajectory": trajectory,
            "afv_triggered": afv_triggered,
            "trigger_round": trigger_round,
            "mean_hr": float(np.mean(trajectory[-1])),
            "tcr": 0.0 if afv_triggered else 1.0,
        }

    def run_monte_carlo(
        self,
        n_trials: int = 500,
        T: int = 500,
        seed: int = 42,
    ) -> dict:
        """
        Run n_trials independent simulations and aggregate statistics.

        Returns
        -------
        dict with keys:
          'failure_rate'      : fraction of trials that triggered AFV
          'mean_hr'           : mean hallucination rate across trials
          'std_hr'            : std dev of hallucination rate
          'mean_tcr'          : mean task-completion rate
          'mean_trigger_round': mean round at which AFV triggered (NaN if never)
        """
        rng = np.random.default_rng(seed)
        results = [self.simulate(rng=rng, T=T) for _ in range(n_trials)]

        failure_rate = np.mean([r["afv_triggered"] for r in results])
        mean_hr = np.mean([r["mean_hr"] for r in results])
        std_hr = np.std([r["mean_hr"] for r in results])
        mean_tcr = np.mean([r["tcr"] for r in results])
        trigger_rounds = [r["trigger_round"] for r in results if r["trigger_round"]]
        mean_trigger = float(np.mean(trigger_rounds)) if trigger_rounds else float("nan")

        return {
            "failure_rate": float(failure_rate),
            "mean_hr": float(mean_hr),
            "std_hr": float(std_hr),
            "mean_tcr": float(mean_tcr),
            "mean_trigger_round": mean_trigger,
            "n_trials": n_trials,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Closed-form threshold  N*(D, α)  (Eq. 4)
# ══════════════════════════════════════════════════════════════════════════════

def compute_N_star(
    alpha_bar: float,
    delta_bar: float,
    k: int,
    D: int,
) -> int:
    """
    Compute the closed-form AFV criticality threshold N*(D, α) (Eq. 4).

    For a homogeneous k-regular graph with uniform coupling ᾱ and uniform
    self-correction capacity δ̄:

        N*(D, α) = ⌈ (4δ̄ + 3) / (k · ᾱ) + D ⌉

    Parameters
    ----------
    alpha_bar : mean inter-agent coupling coefficient ᾱ ∈ (0, 1]
    delta_bar : mean self-correction capacity δ̄ ∈ [0, 1)
    k         : graph degree (number of upstream neighbours per agent)
    D         : feedback depth

    Returns
    -------
    N_star : int — minimum N at which AFV becomes inevitable
    """
    if alpha_bar <= 0:
        raise ValueError("alpha_bar must be positive")
    if not (0 <= delta_bar < 1):
        raise ValueError("delta_bar must be in [0, 1)")

    raw = (4 * delta_bar + 3) / (k * alpha_bar) + D
    return math.ceil(raw)


def afv_intensity(N: int, N_star: int, alpha_bar: float) -> float:
    """
    Compute the normalised AFV intensity metric Î = σ(ᾱ · (N - N*)).

    This is the predicted task-failure probability for a deployment with
    N agents given theoretical threshold N*.
    """
    return float(expit(alpha_bar * (N - N_star)))


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Alpha estimation utilities  (Section 3.1 of paper)
# ══════════════════════════════════════════════════════════════════════════════

def estimate_alpha_ngram(
    output_i: str,
    output_j: str,
    n: int = 3,
) -> float:
    """
    Estimate coupling α_{ij} via n-gram overlap between agent outputs.

    Higher overlap → agent j is heavily relying on agent i's output
    without independent verification → higher coupling.

    Parameters
    ----------
    output_i : str — agent i's output (upstream)
    output_j : str — agent j's output (downstream, receives i's output)
    n        : n-gram size (default 3 = trigrams)

    Returns
    -------
    alpha_ij : float ∈ [0, 1]
    """
    def ngrams(text: str, n: int) -> set:
        tokens = text.lower().split()
        if len(tokens) < n:
            return set(tokens)
        return {tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}

    grams_i = ngrams(output_i, n)
    grams_j = ngrams(output_j, n)

    if not grams_i or not grams_j:
        return 0.0

    # Jaccard-style: overlap / union
    overlap = len(grams_i & grams_j)
    union   = len(grams_i | grams_j)
    return overlap / union if union > 0 else 0.0


def alpha_from_framework(
    framework: str,
    N: int,
    process: str = "default",
) -> float:
    """
    Return the default effective ᾱ for common multi-agent frameworks.

    Based on framework architecture analysis (Section 3.1 of paper).

    Parameters
    ----------
    framework : one of 'autogen', 'crewai_sequential', 'crewai_hierarchical',
                        'langgraph'
    N         : number of agents
    process   : additional process specifier (e.g. 'sequential', 'group_chat')

    Returns
    -------
    alpha_bar : float — estimated mean coupling
    """
    framework = framework.lower().strip()

    if framework == "autogen":
        # Group-chat: uniform mixing, effective alpha ≈ 1/N
        return 1.0 / max(N, 1)

    elif framework == "crewai_sequential":
        # Linear chain: alpha_{i,i+1}=1, all others=0 → mean = 1/N
        return 1.0 / max(N, 1)

    elif framework == "crewai_hierarchical":
        # Manager oversees all: each agent has 1 upstream (manager) → alpha ≈ 0.5
        return 0.50

    elif framework == "langgraph":
        # Explicit graph edges; without config assume sparse ≈ 0.35
        return 0.35

    else:
        raise ValueError(
            f"Unknown framework '{framework}'. "
            "Choose from: autogen, crewai_sequential, crewai_hierarchical, langgraph"
        )


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Factory helpers
# ══════════════════════════════════════════════════════════════════════════════

def make_homogeneous_system(
    N: int,
    alpha_bar: float,
    delta_bar: float,
    k: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> AFVSystem:
    """
    Build an AFVSystem with a homogeneous k-regular random coupling matrix.

    Parameters
    ----------
    N         : number of agents
    alpha_bar : mean coupling coefficient
    delta_bar : mean self-correction capacity
    k         : graph degree
    rng       : numpy Generator (default seed 42)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Build random k-regular adjacency and scale by alpha_bar
    alpha = np.zeros((N, N))
    for i in range(N):
        neighbours = rng.choice(
            [j for j in range(N) if j != i],
            size=min(k, N - 1),
            replace=False,
        )
        for j in neighbours:
            alpha[i, j] = alpha_bar

    delta = np.full(N, delta_bar)
    return AFVSystem(alpha=alpha, delta=delta)


def make_heterogeneous_system(
    N: int,
    alpha_bar: float,
    delta_bar: float,
    sigma_alpha: float,
    k: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> AFVSystem:
    """
    Build an AFVSystem with heterogeneous coupling (Gaussian noise).

    alpha_{ij} ~ N(alpha_bar, sigma_alpha^2) clipped to [0,1].
    delta_i    ~ N(delta_bar, (sigma_alpha/2)^2) clipped to [0,1].
    """
    if rng is None:
        rng = np.random.default_rng(42)

    alpha = np.clip(rng.normal(alpha_bar, sigma_alpha, (N, N)), 0, 1)
    np.fill_diagonal(alpha, 0)

    # Keep only k strongest incoming connections per agent (sparse)
    for i in range(N):
        row = alpha[i].copy()
        row[i] = 0
        if row.sum() > 0:
            threshold = np.sort(row)[-k] if k < N else 0
            alpha[i] = np.where(row >= threshold, row, 0)
            alpha[i, i] = 0

    delta = np.clip(rng.normal(delta_bar, sigma_alpha / 2, N), 0.01, 0.99)
    return AFVSystem(alpha=alpha, delta=delta)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def _cli():
    parser = argparse.ArgumentParser(
        description="AFV Model — compute N* or run a simulation"
    )
    parser.add_argument("--N",     type=int,   default=12,   help="Number of agents")
    parser.add_argument("--alpha", type=float, default=0.55, help="Mean coupling ᾱ")
    parser.add_argument("--delta", type=float, default=0.85, help="Mean self-correction δ̄")
    parser.add_argument("--D",     type=int,   default=4,    help="Feedback depth")
    parser.add_argument("--k",     type=int,   default=3,    help="Graph degree k")
    parser.add_argument("--trials",type=int,   default=500,  help="Monte Carlo trials")
    parser.add_argument("--seed",  type=int,   default=42,   help="Random seed")
    args = parser.parse_args()

    N_star = compute_N_star(args.alpha, args.delta, args.k, args.D)
    intensity = afv_intensity(args.N, N_star, args.alpha)

    print(f"\n{'='*55}")
    print(f"  AFV Model — Deployment Safety Check")
    print(f"{'='*55}")
    print(f"  Parameters:  N={args.N}, ᾱ={args.alpha}, δ̄={args.delta}, D={args.D}, k={args.k}")
    print(f"  N* (threshold):  {N_star}")
    print(f"  AFV intensity Î: {intensity:.3f}")
    status = "⚠  DANGER — deploy mitigation" if args.N >= N_star else "✓  SAFE"
    print(f"  Status:          {status}")
    print(f"{'='*55}")

    print(f"\nRunning {args.trials} Monte Carlo trials (N={args.N})...")
    rng = np.random.default_rng(args.seed)
    system = make_homogeneous_system(args.N, args.alpha, args.delta, args.k, rng)
    print(f"  Spectral radius ρ(J): {system.spectral_radius:.4f}  "
          f"({'UNSTABLE' if system.is_unstable else 'stable'})")

    mc = system.run_monte_carlo(n_trials=args.trials, seed=args.seed)
    print(f"  Failure rate:         {mc['failure_rate']:.3f}")
    print(f"  Mean halluc. rate:    {mc['mean_hr']:.3f} ± {mc['std_hr']:.3f}")
    print(f"  Mean TCR:             {mc['mean_tcr']:.3f}")
    if not math.isnan(mc["mean_trigger_round"]):
        print(f"  Mean trigger round:   {mc['mean_trigger_round']:.1f}")
    print()


if __name__ == "__main__":
    _cli()
