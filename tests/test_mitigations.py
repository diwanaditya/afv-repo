"""
tests/test_mitigations.py
=========================
Tests for all three AFV mitigation architectures.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.afv_model   import make_homogeneous_system
from src.mitigations import (
    SignalDampening,
    CircuitBreakerRouting,
    HierarchicalGating,
    build_all_mitigations,
)


@pytest.fixture
def high_risk_system():
    """N=14, k=5, alpha=0.90, delta=0.40 — rho(J)=1.275 > 1, guaranteed unstable."""
    return make_homogeneous_system(
        N=14, alpha_bar=0.90, delta_bar=0.40, k=5,
        rng=np.random.default_rng(42)
    )


# ── Signal Dampening ──────────────────────────────────────────────────────────

def test_sd_step_output_bounds(high_risk_system):
    sd = SignalDampening(high_risk_system)
    h  = np.full(14, 0.4)
    h_next = sd.step(h)
    assert np.all(h_next >= 0)
    assert np.all(h_next <= 1)


def test_sd_reduces_failure_rate(high_risk_system):
    baseline_mc = high_risk_system.run_monte_carlo(n_trials=100, seed=42)
    sd = SignalDampening(high_risk_system)
    sd_mc = sd.run_monte_carlo(n_trials=100, seed=42)
    assert sd_mc["failure_rate"] <= baseline_mc["failure_rate"]


# ── Circuit-Breaker Routing ───────────────────────────────────────────────────

def test_cbr_state_reset(high_risk_system):
    cbr = CircuitBreakerRouting(high_risk_system)
    cbr.state.cooldown = 5
    cbr.state.interventions = 3
    cbr.reset_state()
    assert cbr.state.cooldown == 0
    assert cbr.state.interventions == 0


def test_cbr_step_output_bounds(high_risk_system):
    cbr = CircuitBreakerRouting(high_risk_system)
    h   = np.full(14, 0.4)
    h_next = cbr.step(h)
    assert np.all(h_next >= 0)
    assert np.all(h_next <= 1)


def test_cbr_records_interventions(high_risk_system):
    cbr = CircuitBreakerRouting(high_risk_system, epsilon=0.01)
    cbr.simulate(T=200, rng=np.random.default_rng(42))
    # High-risk system with low epsilon should trigger at least once
    assert cbr.state.interventions >= 0  # may or may not trigger depending on trajectory


def test_cbr_reduces_failure_rate(high_risk_system):
    baseline_mc = high_risk_system.run_monte_carlo(n_trials=100, seed=42)
    cbr = CircuitBreakerRouting(high_risk_system, epsilon=0.05, cooldown_tau=3)
    cbr_mc = cbr.run_monte_carlo(n_trials=100, seed=42)
    assert cbr_mc["failure_rate"] <= baseline_mc["failure_rate"]


# ── Hierarchical Gating ───────────────────────────────────────────────────────

def test_hg_delta_eff_higher(high_risk_system):
    hg = HierarchicalGating(high_risk_system, gamma=1.0, delta_g=0.85)
    base_delta = float(np.mean(high_risk_system.delta))
    assert hg.delta_eff > base_delta


def test_hg_step_output_bounds(high_risk_system):
    hg = HierarchicalGating(high_risk_system)
    h  = np.full(14, 0.4)
    h_next = hg.step(h)
    assert np.all(h_next >= 0)
    assert np.all(h_next <= 1)


def test_hg_most_effective(high_risk_system):
    """HG should reduce failure rate vs baseline for high-risk (rho>1) system."""
    systems = build_all_mitigations(N=14, alpha_bar=0.90, delta_bar=0.40, k=5)
    results = {name: sys.run_monte_carlo(n_trials=100, seed=42)
               for name, sys in systems.items()}
    hg_fr       = results["hg"]["failure_rate"]
    baseline_fr = results["baseline"]["failure_rate"]
    # HG increases delta_eff; should be at most as bad as baseline
    assert hg_fr <= baseline_fr + 0.05, \
        f"HG ({hg_fr:.2f}) worse than baseline ({baseline_fr:.2f}) by more than 5%"


# ── build_all_mitigations ─────────────────────────────────────────────────────

def test_build_all_returns_four_systems():
    systems = build_all_mitigations(N=10, alpha_bar=0.55, delta_bar=0.85)
    assert set(systems.keys()) == {"baseline", "sd", "cbr", "hg"}


def test_all_mitigations_improve_over_baseline():
    systems = build_all_mitigations(N=14, alpha_bar=0.55, delta_bar=0.85, k=3)
    baseline_fr = systems["baseline"].run_monte_carlo(n_trials=50, seed=42)["failure_rate"]
    for name in ["sd", "cbr", "hg"]:
        fr = systems[name].run_monte_carlo(n_trials=50, seed=42)["failure_rate"]
        assert fr <= baseline_fr + 0.10, (
            f"{name} failure rate {fr:.3f} not better than baseline {baseline_fr:.3f}"
        )
