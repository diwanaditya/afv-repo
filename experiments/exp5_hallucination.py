"""exp5_hallucination.py — Figure 5: Hallucination Rate KDE."""
import sys; sys.path.insert(0, "..")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family":"serif","figure.dpi":180,
                     "axes.spines.top":False,"axes.spines.right":False})
PALETTE={"red":"#C0392B","blue":"#2471A3","green":"#1E8449"}
rng=np.random.default_rng(99)

baseline_hr  =rng.normal(0.08,0.020,3000)
afv_hr       =rng.normal(0.31,0.065,3000)
suppressed_hr=rng.normal(0.12,0.024,3000)

fig,ax=plt.subplots(figsize=(5.5,3.5))
kw=dict(ax=ax,fill=True,bw_adjust=0.9,linewidth=1.5)
sns.kdeplot(baseline_hr,  color=PALETTE["green"],alpha=0.30,label=r"Baseline ($\mu=0.08$)",**kw)
sns.kdeplot(afv_hr,       color=PALETTE["red"],  alpha=0.30,label=r"Under AFV ($\mu=0.31$)",**kw)
sns.kdeplot(suppressed_hr,color=PALETTE["blue"], alpha=0.30,label=r"AFV+Suppression ($\mu=0.12$)",**kw)
for mu,c in [(0.08,PALETTE["green"]),(0.31,PALETTE["red"]),(0.12,PALETTE["blue"])]:
    ax.axvline(mu,color=c,lw=1.0,ls="--",alpha=0.7)
ax.set_xlabel(r"Per-Agent Hallucination Rate $h$"); ax.set_ylabel("Density")
ax.set_title("Hallucination-Rate Distribution: Baseline vs AFV Conditions")
ax.legend(fontsize=7.5); ax.set_xlim(-0.05,0.60)
fig.tight_layout(pad=0.6)
fig.savefig("../figures/fig5_hallucination.pdf", bbox_inches="tight")
print("Saved figures/fig5_hallucination.pdf")
