"""
exp8_robustness.py — Figure 8: Theory Robustness under Heterogeneous Graphs
Reproduces Fig. 8: spectral radius distribution and N* stability under noise.
"""
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.graph_utils import robustness_scan, find_N_star_empirical

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family": "serif", "figure.dpi": 180,
                     "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(42)

PALETTE = {"red": "#C0392B", "blue": "#2471A3", "green": "#1E8449",
           "orange": "#D35400", "purple": "#6C3483"}

alpha_bar, delta_bar, k, N = 0.55, 0.85, 3, 12
sigma_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
colors = [PALETTE["green"], PALETTE["blue"], PALETTE["orange"],
          PALETTE["red"], PALETTE["purple"]]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.5, 3.5))

for i, sigma in enumerate(sigma_levels):
    scan = robustness_scan(N, alpha_bar, delta_bar, sigma, k, n_samples=1000, rng=rng)
    axL.hist(scan["rhos"], bins=40, density=True, alpha=0.55,
             color=colors[i], label=f"$\\sigma_\\alpha={sigma}$")

axL.axvline(1.0, color="black", ls="--", lw=1.2, label="Instability boundary $\\rho=1$")
axL.set_xlabel(r"Spectral Radius $\rho(\mathbf{J})$"); axL.set_ylabel("Density")
axL.set_title(f"$\\rho(\\mathbf{{J}})$ under Coupling Noise ($N={N}$)")
axL.legend(fontsize=7, loc="upper left")

sigma_range = np.linspace(0, 0.25, 20)
N_stars = [find_N_star_empirical(alpha_bar, delta_bar, s, k,
                                  N_range=range(2, 28), n_samples=150, rng=rng)
           for s in sigma_range]

axR.plot(sigma_range, N_stars, "-o", color=PALETTE["blue"], lw=2, ms=4,
         markeredgewidth=0.5, markeredgecolor="white",
         label="Empirical $N^\\star$ (50\\% instability)")
axR.axhline(11, color=PALETTE["red"], ls="--", lw=1.2, alpha=0.7,
            label="Homogeneous $N^\\star=11$")
axR.fill_between(sigma_range, [max(2, m-2) for m in N_stars],
                 [min(25, m+2) for m in N_stars], alpha=0.15, color=PALETTE["blue"])
axR.set_xlabel(r"Coupling Noise $\sigma_\alpha$"); axR.set_ylabel(r"Critical Threshold $N^\star$")
axR.set_title("$N^\\star$ Robustness under Coupling Heterogeneity")
axR.legend(fontsize=7); axR.set_ylim(0, 20)
fig.tight_layout(pad=0.8)
fig.savefig("../figures/fig8_robustness.pdf", bbox_inches="tight")
print("Saved figures/fig8_robustness.pdf")
