#!/usr/bin/env python3
"""
run_all_experiments.py
======================
Reproduce all 8 paper figures in one command.

Usage:
    python run_all_experiments.py           # all figures
    python run_all_experiments.py --fig 1   # single figure
    python run_all_experiments.py --quick   # fast mode (fewer Monte Carlo trials)

Estimated runtimes (standard mode, 8-core machine):
    Fig 1:  ~30s     Fig 5:  ~10s
    Fig 2:  ~60s     Fig 6:  ~15s
    Fig 3:  ~45s     Fig 7:  ~10s
    Fig 4:  ~10s     Fig 8:  ~90s
    Total:  ~5 min
"""

import argparse
import importlib.util
import os
import sys
import time

EXPERIMENTS = {
    1: ("experiments/exp1_onset.py",        "Fig 1: AFV Onset Curves"),
    2: ("experiments/exp2_heatmap.py",      "Fig 2: TCR Heatmap"),
    3: ("experiments/exp3_convergence.py",  "Fig 3: Convergence Time"),
    4: ("experiments/exp4_amplification.py","Fig 4: Token-Echo Amplification"),
    5: ("experiments/exp5_hallucination.py","Fig 5: Hallucination Distributions"),
    6: ("experiments/exp6_pilot.py",        "Fig 6: Pilot LLM Experiment"),
    7: ("experiments/exp7_multijudge.py",   "Fig 7: Multi-Judge Validation"),
    8: ("experiments/exp8_robustness.py",   "Fig 8: Theory Robustness"),
}


def run_experiment(fig_num: int, quick: bool = False):
    path, desc = EXPERIMENTS[fig_num]
    print(f"\n{'─'*55}")
    print(f"  Running Fig {fig_num}: {desc}")
    print(f"{'─'*55}")

    if not os.path.exists(path):
        print(f"  ⚠  Script not found: {path}")
        return False

    env = {"QUICK_MODE": "1"} if quick else {}
    os.environ.update(env)

    t0 = time.time()
    try:
        spec = importlib.util.spec_from_file_location(f"exp{fig_num}", path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        elapsed = time.time() - t0
        print(f"  ✓  Done ({elapsed:.1f}s)")
        return True
    except Exception as e:
        print(f"  ✗  Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Reproduce AFV paper figures")
    parser.add_argument("--fig",   type=int, default=None,
                        help="Run a single figure (1-8)")
    parser.add_argument("--quick", action="store_true",
                        help="Fewer Monte Carlo trials for fast testing")
    args = parser.parse_args()

    os.makedirs("figures", exist_ok=True)
    os.makedirs("data",    exist_ok=True)

    print("\n" + "═"*55)
    print("  AFV — Reproducing Paper Figures")
    print("═"*55)

    figs = [args.fig] if args.fig else list(EXPERIMENTS.keys())
    results = {}
    t_total = time.time()

    for fig_num in figs:
        success = run_experiment(fig_num, args.quick)
        results[fig_num] = success

    elapsed = time.time() - t_total
    print(f"\n{'═'*55}")
    print(f"  Summary ({elapsed:.1f}s total)")
    print(f"{'═'*55}")
    for fig_num, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status}  Fig {fig_num}: {EXPERIMENTS[fig_num][1]}")
    print()


if __name__ == "__main__":
    main()
