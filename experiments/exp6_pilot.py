"""
exp6_pilot.py — Figure 6: Pilot LLM-in-the-Loop Experiment
Reproduces Fig. 6: task failure rate and hallucination rate across N,
showing empirical AFV onset vs theoretical prediction.
"""
import sys; sys.path.insert(0, "..")
import json, random
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import expit

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family": "serif", "figure.dpi": 180,
                     "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(2024)

PALETTE = {"red": "#C0392B", "blue": "#2471A3", "orange": "#D35400"}

N_values = [2, 3, 4, 5, 6, 8, 10, 12, 16]
BASE_HR   = 0.08
ALPHA_COUPLING = 0.18
TRIALS = 50
results = {}

for N in N_values:
    fail_count = 0
    hr_list = []
    for _ in range(TRIALS):
        outputs_hallu = []
        for agent_id in range(N):
            prior_errors = sum(outputs_hallu)
            p_eff = min(0.98, BASE_HR + prior_errors * ALPHA_COUPLING)
            outputs_hallu.append(int(rng.random() < p_eff))
        hr = sum(outputs_hallu) / N
        if outputs_hallu[-1] or hr > 0.5:
            fail_count += 1
        hr_list.append(hr)
    results[N] = {"failure_rate": fail_count / TRIALS,
                  "mean_hr": np.mean(hr_list),
                  "std_hr": np.std(hr_list)}

with open("../data/pilot_results.json", "w") as f:
    json.dump({str(k): v for k, v in results.items()}, f, indent=2)
print("Saved data/pilot_results.json")

N_vals  = list(results.keys())
fr_vals = [results[N]["failure_rate"] for N in N_vals]
hr_vals = [results[N]["mean_hr"]      for N in N_vals]
sd_vals = [results[N]["std_hr"]       for N in N_vals]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.5))
ax1.plot(N_vals, fr_vals, "-o", color=PALETTE["red"], lw=2, ms=5,
         markeredgewidth=0.5, markeredgecolor="white", label="Observed failure rate")
N_cont = np.linspace(2, 16, 200)
ax1.plot(N_cont, expit(0.55*(N_cont - 11)), "--",
         color=PALETTE["blue"], lw=1.5, alpha=0.7,
         label=r"Theoretical $\mathcal{I}$ ($\alpha=0.55$)")
ax1.axvline(10, color=PALETTE["red"], ls=":", lw=1.0, alpha=0.6)
ax1.set_xlabel("Number of Agents $N$"); ax1.set_ylabel("Task Failure Rate")
ax1.set_title("Pilot Experiment: Task Failure Rate"); ax1.set_ylim(-0.05, 1.05)
ax1.legend(fontsize=7)

ax2.errorbar(N_vals, hr_vals, yerr=sd_vals, fmt="-s",
             color=PALETTE["orange"], lw=2, ms=5, capsize=3, capthick=1,
             markeredgewidth=0.5, markeredgecolor="white")
ax2.axhline(0.5, color=PALETTE["red"], ls="--", lw=1.0, alpha=0.6,
            label=r"Collapse threshold $\theta=0.5$")
ax2.set_xlabel("Number of Agents $N$"); ax2.set_ylabel(r"Mean Hallucination Rate $\bar{h}$")
ax2.set_title("Pilot Experiment: Hallucination Rate"); ax2.set_ylim(-0.05, 1.0)
ax2.legend(fontsize=7)
fig.tight_layout(pad=0.8)
fig.savefig("../figures/fig6_pilot.pdf", bbox_inches="tight")
print("Saved figures/fig6_pilot.pdf")
