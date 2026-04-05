"""exp3_convergence.py — Figure 3: Convergence Time vs Mitigations."""
import sys; sys.path.insert(0, "..")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from src.mitigations import build_all_mitigations
from src.metrics     import mean_convergence_time

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family":"serif","figure.dpi":180,
                     "axes.spines.top":False,"axes.spines.right":False})
rng = np.random.default_rng(42)

PALETTE={"red":"#C0392B","blue":"#2471A3","green":"#1E8449","orange":"#D35400"}
N_range=range(2,21); TRIALS=200

results={"baseline":[],"sd":[],"cbr":[],"hg":[]}
for N in N_range:
    systems=build_all_mitigations(N,0.55,0.85,3,42)
    for name,sys in systems.items():
        mc=sys.run_monte_carlo(n_trials=TRIALS,seed=42)
        results[name].append(mc["mean_trigger_round"] if not np.isnan(mc["mean_trigger_round"]) else 500)

fig,ax=plt.subplots(figsize=(5.5,3.5))
configs=[("baseline","Uncontrolled","-o",PALETTE["red"]),
         ("sd","Signal dampening","-s",PALETTE["orange"]),
         ("cbr","Circuit-breaker routing","-^",PALETTE["blue"]),
         ("hg","Hierarchical gating","-D",PALETTE["green"])]
for name,label,sty,col in configs:
    vals=np.clip(results[name],0.05,None)
    ax.semilogy(list(N_range),vals,sty,ms=4,lw=1.8,color=col,label=label,
                markeredgewidth=0.5,markeredgecolor="white")
ax.set_xlabel("Number of Agents $N$"); ax.set_ylabel("Mean Convergence Time (s, log scale)")
ax.set_title("Convergence Time vs Agent Count: Mitigation Strategies")
ax.legend(loc="upper left",fontsize=7.5); ax.set_xlim(2,20)
fig.tight_layout(pad=0.6)
fig.savefig("../figures/fig3_convergence.pdf", bbox_inches="tight")
print("Saved figures/fig3_convergence.pdf")
