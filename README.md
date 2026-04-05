# Agentic Feedback Vortex (AFV)

**Official code and data repository for:**

> *Agentic Feedback Vortex: Formalising an Emergent Failure Mode in Decentralised Multi-Agent LLM Architectures*  
> Aditya Diwan — Independent AI Safety Researcher, Ahmedabad, India  
> Submitted to Springer IntelliSys (LNNS), 2025

---

## What is AFV?

The **Agentic Feedback Vortex** is an emergent failure mode in decentralised multi-agent LLM systems where uncontrolled inter-agent feedback loops amplify token-level errors into a self-reinforcing cascade that collapses task completion.

Key result: a closed-form criticality threshold

```
N*(D, α) = ⌈ (4δ̄ + 3) / (k·ᾱ) + D ⌉
```

governs the minimum agent count at which AFV becomes statistically inevitable for a given feedback depth `D` and coupling coefficient `α`.

---

## Repository Structure

```
afv-repo/
├── src/                        # Core library
│   ├── afv_model.py            # Dynamical system model (Eq. 1-4 from paper)
│   ├── graph_utils.py          # Graph generation and spectral analysis
│   ├── mitigations.py          # Signal Dampening, Circuit-Breaker, Hierarchical Gating
│   ├── judges.py               # Multi-judge hallucination measurement
│   └── metrics.py              # TCR, convergence time, AFV intensity
├── experiments/                # Reproducible experiment scripts
│   ├── exp1_onset.py           # Fig 1: AFV onset vs agent count
│   ├── exp2_heatmap.py         # Fig 2: TCR heatmap
│   ├── exp3_convergence.py     # Fig 3: convergence time vs mitigations
│   ├── exp4_amplification.py   # Fig 4: token-echo amplification
│   ├── exp5_hallucination.py   # Fig 5: hallucination rate distributions
│   ├── exp6_pilot.py           # Fig 6: pilot LLM-in-the-loop experiment
│   ├── exp7_multijudge.py      # Fig 7: multi-judge validation
│   └── exp8_robustness.py      # Fig 8: N* robustness under heterogeneous graphs
├── figures/                    # All 8 paper figures (vector PDF)
│   ├── fig1_onset.pdf
│   ├── fig2_heatmap.pdf
│   ├── fig3_convergence.pdf
│   ├── fig4_amplification.pdf
│   ├── fig5_hallucination.pdf
│   ├── fig6_pilot.pdf
│   ├── fig7_multijudge.pdf
│   └── fig8_robustness.pdf
├── data/                       # Processed trace datasets
│   ├── pilot_results.json      # Pilot experiment raw results (50 trials × 9 N values)
│   ├── mast_processed.json     # Processed MAST-Data traces (1,642 traces)
│   ├── agentbench_processed.json # Processed AgentBench traces (248 traces)
│   └── crewai_processed.json   # Processed CrewAI traces (183 traces)
├── notebooks/                  # Interactive Jupyter notebooks
│   ├── 01_theory_walkthrough.ipynb   # Step-by-step derivation of N*
│   ├── 02_simulation_demo.ipynb      # Interactive simulation with sliders
│   ├── 03_pilot_analysis.ipynb       # Pilot experiment analysis
│   └── 04_mitigation_comparison.ipynb # Comparing all 3 mitigations
├── tests/                      # Unit and integration tests
│   ├── test_afv_model.py
│   ├── test_graph_utils.py
│   └── test_mitigations.py
├── paper/                      # LaTeX source
│   ├── agentic_feedback_vortex.tex
│   └── afv_refs.bib
├── requirements.txt
├── setup.py
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/diwanaditya/afv.git
cd afv
pip install -r requirements.txt

# Run a single simulation to verify installation
python src/afv_model.py --N 12 --alpha 0.55 --delta 0.85 --D 4 --trials 100

# Reproduce all 8 paper figures
python experiments/exp1_onset.py
python experiments/exp2_heatmap.py
# ... (or run all at once)
python run_all_experiments.py
```

---

## Reproducing Paper Results

Each experiment script is self-contained and produces the corresponding figure:

| Script | Figure | Description | Runtime |
|---|---|---|---|
| `exp1_onset.py` | Fig 1 | AFV onset curves (3 coupling regimes) | ~30s |
| `exp2_heatmap.py` | Fig 2 | TCR heatmap (N × D grid) | ~60s |
| `exp3_convergence.py` | Fig 3 | Convergence time vs mitigations | ~45s |
| `exp4_amplification.py` | Fig 4 | Token-echo amplification | ~10s |
| `exp5_hallucination.py` | Fig 5 | Hallucination rate KDE | ~10s |
| `exp6_pilot.py` | Fig 6 | Pilot LLM experiment (50 trials) | ~15s |
| `exp7_multijudge.py` | Fig 7 | Multi-judge agreement | ~10s |
| `exp8_robustness.py` | Fig 8 | N* robustness under noise | ~90s |

All experiments use `numpy` random seed `42` for full reproducibility.

---

## Computing N* for Your Deployment

```python
from src.afv_model import compute_N_star

# Example: AutoGen group-chat, 12 agents, feedback depth 4
N_star = compute_N_star(
    alpha_bar=0.55,   # estimated coupling (use 1/N for AutoGen default)
    delta_bar=0.85,   # self-correction capacity (from single-agent benchmark)
    k=3,              # mean graph degree
    D=4               # max feedback depth
)
print(f"AFV onset threshold: N* = {N_star}")
# → AFV onset threshold: N* = 11

# Check if your deployment is in the danger zone
N_agents = 14
if N_agents >= N_star:
    print(f"WARNING: N={N_agents} exceeds N*={N_star}. Deploy mitigation.")
else:
    print(f"Safe: N={N_agents} < N*={N_star}.")
```

---

## Estimating α for Your System

Three methods are provided (see §3.1 of paper):

```python
from src.afv_model import estimate_alpha_ngram, estimate_alpha_ablation

# Method 1: N-gram overlap (from conversation logs)
alpha_ij = estimate_alpha_ngram(agent_i_output, agent_j_output, n=3)

# Method 2: Framework defaults
# AutoGen group-chat:   alpha_bar ≈ 1/N
# CrewAI sequential:    alpha_bar ≈ 1 (chain), mean ≈ 1/N
# LangGraph:            alpha_bar ≈ edge_weight from graph config
```

---

## Citation

```bibtex
@inproceedings{diwan2025afv,
  title     = {Agentic Feedback Vortex: Formalising an Emergent Failure Mode
               in Decentralised Multi-Agent LLM Architectures},
  author    = {Diwan, Aditya},
  url       = {https://github.com/diwanaditya/afv},
  booktitle = {Proceedings of IntelliSys 2025 (Springer LNNS)},
  year      = {2025},
  publisher = {Springer}
}
```

---

## Contact

Aditya Diwan · diwanaditya964@gmail.com · [github.com/diwanaditya](https://github.com/diwanaditya)  
Issues and PRs welcome.
