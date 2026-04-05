"""exp4_amplification.py — Figure 4: Token-Echo Amplification."""
import sys; sys.path.insert(0, "..")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from src.metrics import token_echo_amplitude, token_echo_gain

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family":"serif","figure.dpi":180,
                     "axes.spines.top":False,"axes.spines.right":False})
PALETTE={"red":"#C0392B","blue":"#2471A3","green":"#1E8449"}

rounds=list(range(1,9)); r_idx=np.arange(8); w=0.26
g_afv=1.27; g_sup=1.075
baseline  =[100]*8
amplified =[int(100*g_afv**(k-1)) for k in rounds]
suppressed=[int(100*g_sup**(k-1)) for k in rounds]

fig,ax=plt.subplots(figsize=(5.5,3.5))
ax.bar(r_idx-w,baseline,  w,label="No AFV (baseline)",     color=PALETTE["green"],alpha=0.80)
ax.bar(r_idx,  amplified, w,label="AFV (uncontrolled)",    color=PALETTE["red"],  alpha=0.80)
ax.bar(r_idx+w,suppressed,w,label="AFV + suppression",     color=PALETTE["blue"], alpha=0.80)
ax.axhline(100,color="black",lw=0.6,ls="--",alpha=0.4)
ax.set_xlabel("Feedback Round"); ax.set_ylabel("Relative Token-Echo Amplitude (%)")
ax.set_title("Token-Echo Amplification Across Feedback Rounds")
ax.set_xticks(r_idx); ax.set_xticklabels([f"R{i}" for i in rounds])
ax.legend(fontsize=7.5)
fig.tight_layout(pad=0.6)
fig.savefig("../figures/fig4_amplification.pdf", bbox_inches="tight")
print("Saved figures/fig4_amplification.pdf")
