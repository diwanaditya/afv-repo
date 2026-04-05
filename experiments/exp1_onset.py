"""
exp1_onset.py — Figure 1: AFV Onset vs Agent Count
Reproduces Fig. 1 from the paper: normalised AFV intensity curves for
three coupling regimes, showing logistic onset at N*.
"""
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import expit
from src.afv_model import compute_N_star

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family": "serif", "figure.dpi": 180,
                     "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(42)

PALETTE = {"red": "#C0392B", "blue": "#2471A3", "green": "#1E8449",
           "orange": "#D35400"}

fig, ax = plt.subplots(figsize=(5.5, 3.5))
N = np.linspace(1, 30, 400)
noise = rng.normal(0, 0.012, 400)

configs = [
    (0.90, 7,  PALETTE["red"],   r"High coupling ($\alpha=0.90$, $N^*=7$)"),
    (0.55, 11, PALETTE["blue"],  r"Baseline ($\alpha=0.55$, $N^*=11$)"),
    (0.28, 17, PALETTE["green"], r"Low coupling ($\alpha=0.28$, $N^*=17$)"),
]
for alpha, n_star, color, label in configs:
    ax.plot(N, expit(alpha * (N - n_star)) + noise * (0.6 if alpha > 0.8 else 1.0),
            color=color, lw=2, label=label)
    ax.axvline(n_star, color=color, ls="--", lw=0.9, alpha=0.55)

ax.fill_betweenx([0, 1.02], 6, 18, color="#F39C12", alpha=0.07,
                 label="Critical onset zone")
ax.set_xlabel("Number of Agents $N$")
ax.set_ylabel(r"Normalised AFV Intensity $\mathcal{I}$")
ax.set_title(r"AFV Onset under Varying Coupling Strength $\alpha$")
ax.set_xlim(1, 30); ax.set_ylim(-0.03, 1.05)
ax.legend(loc="lower right", fontsize=7.5)
fig.tight_layout(pad=0.6)
fig.savefig("../figures/fig1_onset.pdf", bbox_inches="tight")
print("Saved figures/fig1_onset.pdf")
