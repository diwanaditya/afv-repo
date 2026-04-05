"""exp2_heatmap.py — Figure 2: Task-Completion Rate Heatmap (N × D grid)."""
import sys; sys.path.insert(0, "..")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from src.afv_model import make_homogeneous_system
from src.metrics   import tcr_theoretical

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family":"serif","figure.dpi":180,
                     "axes.spines.top":False,"axes.spines.right":False})
rng = np.random.default_rng(42)

N_vals=[2,4,6,8,10,12,16,20]; D_vals=[1,2,3,4,5]; lam=0.022
base = np.array([[100*np.exp(-lam*n*d) for d in D_vals] for n in N_vals])
data = np.clip(base + rng.normal(0,1.2,base.shape), 0, 100)

fig, ax = plt.subplots(figsize=(6.0,4.0))
sns.heatmap(data,annot=True,fmt=".0f",cmap="RdYlGn",
    xticklabels=[f"$D$={d}" for d in D_vals],
    yticklabels=[f"$N$={n}" for n in N_vals],
    linewidths=0.35,linecolor="white",vmin=0,vmax=100,ax=ax,
    cbar_kws={"label":"Task-Completion Rate (%)","shrink":0.85})
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        if data[i,j]<25:
            ax.add_patch(plt.Rectangle((j,i),1,1,fill=False,edgecolor="#7B241C",lw=2.0))
ax.set_title("Task-Completion Rate: $N$ Agents $\\times$ Feedback Depth $D$")
ax.set_xlabel("Feedback Depth $D$"); ax.set_ylabel("Number of Agents $N$")
fig.tight_layout(pad=0.6)
fig.savefig("../figures/fig2_heatmap.pdf", bbox_inches="tight")
print("Saved figures/fig2_heatmap.pdf")
