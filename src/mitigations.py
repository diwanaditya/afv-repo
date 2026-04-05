"""
src/mitigations.py
==================
Implementation of the three AFV mitigation architectures (Section 6 of paper).

1. Signal Dampening (SD)         — reduce effective coupling via uncertainty
2. Circuit-Breaker Routing (CBR) — interrupt feedback loop on spike detection
3. Hierarchical Gating (HG)      — interpose verification agent at each level

Each mitigation wraps an AFVSystem and overrides the propagation step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.special import expit

from src.afv_model import AFVSystem, make_homogeneous_system


# ══════════════════════════════════════════════════════════════════════════════
# Base wrapper
# ══════════════════════════════════════════════════════════════════════════════

class MitigatedSystem:
    """Base class for mitigated AFV systems."""

    def __init__(self, base_system: AFVSystem):
        self.base = base_system
        self.N = base_system.N

    def step(self, h: np.ndarray, t: int = 0) -> np.ndarray:
        raise NotImplementedError

    def simulate(
        self,
        h0: Optional[np.ndarray] = None,
        T: int = 500,
        rng: Optional[np.random.Generator] = None,
    ) -> dict:
        if rng is None:
            rng = np.random.default_rng(42)
        if h0 is None:
            h0 = rng.uniform(0.0, 0.05, self.N)

        trajectory = np.zeros((T + 1, self.N))
        trajectory[0] = h0.copy()
        afv_triggered = False
        trigger_round = None

        for t in range(T):
            trajectory[t + 1] = self.step(trajectory[t], t)
            if (not afv_triggered
                    and np.max(trajectory[t + 1]) > self.base.theta_collapse):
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
        rng = np.random.default_rng(seed)
        results = [self.simulate(rng=rng, T=T) for _ in range(n_trials)]
        failure_rate = np.mean([r["afv_triggered"] for r in results])
        hrs = [r["mean_hr"] for r in results]
        trigger_rounds = [r["trigger_round"] for r in results if r["trigger_round"]]
        return {
            "failure_rate": float(failure_rate),
            "mean_hr": float(np.mean(hrs)),
            "std_hr": float(np.std(hrs)),
            "mean_tcr": float(1 - failure_rate),
            "mean_trigger_round": (float(np.mean(trigger_rounds))
                                   if trigger_rounds else float("nan")),
            "n_trials": n_trials,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 1. Signal Dampening (SD)
# ══════════════════════════════════════════════════════════════════════════════

class SignalDampening(MitigatedSystem):
    """
    Signal Dampening reduces effective coupling via a trust discount:

        α̃_{ij} = α_{ij} · (1 - u_i(t))

    where u_i(t) ∈ [0,1] is agent i's uncertainty estimate at round t.

    Uncertainty is approximated as proportional to the agent's current
    hallucination rate (higher h_i → more uncertain → lower trust).

    Parameters
    ----------
    base_system    : AFVSystem
    uncertainty_fn : callable (h_i: float) -> u_i: float
                     Maps per-agent hallucination rate to uncertainty estimate.
                     Default: identity clipped to [0, 1].
    """

    def __init__(
        self,
        base_system: AFVSystem,
        uncertainty_fn: Optional[Callable[[float], float]] = None,
    ):
        super().__init__(base_system)
        if uncertainty_fn is None:
            # Default: uncertainty = hallucination rate (calibrated estimate)
            self.uncertainty_fn = lambda h: float(np.clip(h, 0, 1))
        else:
            self.uncertainty_fn = uncertainty_fn

    def step(self, h: np.ndarray, t: int = 0) -> np.ndarray:
        # Compute per-agent uncertainty
        u = np.array([self.uncertainty_fn(h[i]) for i in range(self.N)])

        # Apply trust discount: α̃_{ij} = α_{ij} · (1 - u_i)
        # u_i reflects sender uncertainty → discount coupling FROM agent i
        alpha_dampened = self.base.alpha * (1.0 - u[:, np.newaxis]).T

        # Re-compute propagation with dampened coupling
        A_dampened = alpha_dampened.T - np.diag(self.base.delta) + np.eye(self.N)
        return expit(A_dampened @ h)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Circuit-Breaker Routing (CBR)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CBRState:
    """Mutable state for the circuit-breaker."""
    cooldown: int = 0
    interventions: int = 0
    intervention_rounds: list = field(default_factory=list)


class CircuitBreakerRouting(MitigatedSystem):
    """
    Circuit-Breaker Routing (Algorithm 1 from paper).

    Monitors Δh̄(t) = h̄(t) - h̄(t-1) and reroutes messages through a
    supervisor agent when the spike exceeds threshold ε.

    During a circuit-break, only the supervisor agent's output propagates
    (effectively setting N=1 for that round), reducing D.

    Parameters
    ----------
    base_system        : AFVSystem
    epsilon            : spike detection threshold (default 0.05)
    cooldown_tau       : rounds to stay in circuit-break mode (default 3)
    supervisor_delta   : self-correction capacity of supervisor (default 0.90)
    """

    def __init__(
        self,
        base_system: AFVSystem,
        epsilon: float = 0.05,
        cooldown_tau: int = 3,
        supervisor_delta: float = 0.90,
    ):
        super().__init__(base_system)
        self.epsilon = epsilon
        self.cooldown_tau = cooldown_tau
        self.supervisor_delta = supervisor_delta
        self.state = CBRState()
        self._prev_h_bar: Optional[float] = None

    def step(self, h: np.ndarray, t: int = 0) -> np.ndarray:
        h_bar = float(np.mean(h))

        # Detect spike
        if self._prev_h_bar is not None:
            delta_h = h_bar - self._prev_h_bar
            if delta_h > self.epsilon and self.state.cooldown == 0:
                self.state.cooldown = self.cooldown_tau
                self.state.interventions += 1
                self.state.intervention_rounds.append(t)

        self._prev_h_bar = h_bar

        if self.state.cooldown > 0:
            # Circuit broken: route through supervisor only
            # Supervisor applies high self-correction, outputs near-zero hallucination
            supervisor_h = np.array([max(0, h_bar - self.supervisor_delta * h_bar)])
            h_next = np.full(self.N, float(supervisor_h[0]))
            self.state.cooldown -= 1
        else:
            # Normal operation
            h_next = expit(self.base.A @ h)

        return h_next

    def reset_state(self):
        """Reset circuit-breaker state between Monte Carlo trials."""
        self.state = CBRState()
        self._prev_h_bar = None

    def simulate(self, h0=None, T=500, rng=None):
        self.reset_state()
        return super().simulate(h0, T, rng)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Hierarchical Gating (HG)
# ══════════════════════════════════════════════════════════════════════════════

class HierarchicalGating(MitigatedSystem):
    """
    Hierarchical Gating interposes a gating agent at each hierarchy level.

    The gating agent runs an independent verification pass and increases
    the effective system-level self-correction:

        δ̄_eff = δ̄ + γ · δ_g

    where γ ∈ [0,1] is gating coverage and δ_g is the gating agent's capacity.

    Implementation: replace the propagation matrix with:

        A_gated = αᵀ - diag(δ_eff) + I

    where δ_eff[i] = δ[i] + gamma * delta_g for all i.

    Parameters
    ----------
    base_system : AFVSystem
    gamma       : gating coverage fraction γ ∈ [0, 1] (default 1.0)
    delta_g     : gating agent self-correction capacity (default 0.85)
    """

    def __init__(
        self,
        base_system: AFVSystem,
        gamma: float = 1.0,
        delta_g: float = 0.85,
    ):
        super().__init__(base_system)
        self.gamma = gamma
        self.delta_g = delta_g

        # Pre-compute gated propagation matrix
        delta_eff = base_system.delta + gamma * delta_g
        delta_eff = np.clip(delta_eff, 0, 0.99)  # keep in valid range
        self.A_gated = (base_system.alpha.T
                        - np.diag(delta_eff)
                        + np.eye(self.N))

    def step(self, h: np.ndarray, t: int = 0) -> np.ndarray:
        return expit(self.A_gated @ h)

    @property
    def delta_eff(self) -> float:
        """Effective system-level self-correction capacity."""
        return float(np.mean(self.base.delta) + self.gamma * self.delta_g)


# ══════════════════════════════════════════════════════════════════════════════
# Convenience factory
# ══════════════════════════════════════════════════════════════════════════════

def build_all_mitigations(
    N: int,
    alpha_bar: float = 0.55,
    delta_bar: float = 0.85,
    k: int = 3,
    seed: int = 42,
) -> dict:
    """
    Build all four systems (baseline + 3 mitigations) for a given configuration.

    Returns
    -------
    dict with keys: 'baseline', 'sd', 'cbr', 'hg'
    """
    rng = np.random.default_rng(seed)
    base = make_homogeneous_system(N, alpha_bar, delta_bar, k, rng)
    return {
        "baseline": base,
        "sd":  SignalDampening(base),
        "cbr": CircuitBreakerRouting(base, epsilon=0.05, cooldown_tau=3),
        "hg":  HierarchicalGating(base, gamma=1.0, delta_g=0.85),
    }


if __name__ == "__main__":
    # Quick comparison for N=15
    N = 15
    systems = build_all_mitigations(N, alpha_bar=0.55, delta_bar=0.85, k=3)
    print(f"\nMitigation comparison for N={N}:\n")
    print(f"{'Method':<12}  {'Failure Rate':>12}  {'Mean HR':>8}  {'TCR':>6}")
    print("-" * 45)
    for name, sys in systems.items():
        mc = sys.run_monte_carlo(n_trials=200, seed=42)
        print(f"{name:<12}  {mc['failure_rate']:>12.3f}  "
              f"{mc['mean_hr']:>8.3f}  {mc['mean_tcr']:>6.3f}")
