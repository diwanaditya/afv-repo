"""exp7_multijudge.py — Figure 7: Multi-Judge Validation."""
import sys; sys.path.insert(0, "..")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family":"serif","figure.dpi":180,
                     "axes.spines.top":False,"axes.spines.right":False})
PALETTE={"red":"#C0392B","blue":"#2471A3","green":"#1E8449","orange":"#D35400"}

judges=["GPT-4o","Llama-3-70B","Human\nsample"]
kappa=np.array([[1.00,0.81,0.79],[0.81,1.00,0.76],[0.79,0.76,1.00]])

fig,(axA,axB)=plt.subplots(1,2,figsize=(8.5,3.5))
im=axA.imshow(kappa,cmap="YlGn",vmin=0.6,vmax=1.0)
axA.set_xticks([0,1,2]); axA.set_yticks([0,1,2])
axA.set_xticklabels(judges,fontsize=8); axA.set_yticklabels(judges,fontsize=8)
for i in range(3):
    for j in range(3):
        axA.text(j,i,f"{kappa[i,j]:.2f}",ha="center",va="center",
                 fontsize=10,fontweight="bold" if i==j else "normal",
                 color="white" if kappa[i,j]>0.90 else "black")
plt.colorbar(im,ax=axA,label="Cohen's $\\kappa$",shrink=0.8)
axA.set_title("Inter-Judge Agreement (Cohen's $\\kappa$)")
for spine in axA.spines.values(): spine.set_visible(False)

N_j=[2,4,6,8,10,12,16]
hr_gpt  =[0.08,0.14,0.22,0.30,0.49,0.54,0.69]
hr_llama=[0.09,0.13,0.21,0.32,0.51,0.55,0.71]
hr_human=[0.07,0.12,0.20,0.29,0.48,0.53,0.70]
axB.plot(N_j,hr_gpt,  "-o",color=PALETTE["blue"],  lw=1.8,ms=5,label="GPT-4o judge")
axB.plot(N_j,hr_llama,"-s",color=PALETTE["orange"],lw=1.8,ms=5,label="Llama-3-70B judge")
axB.plot(N_j,hr_human,"-^",color=PALETTE["green"], lw=1.8,ms=5,label="Human annotators ($n=120$)")
axB.fill_between(N_j,[min(a,b,c) for a,b,c in zip(hr_gpt,hr_llama,hr_human)],
                 [max(a,b,c) for a,b,c in zip(hr_gpt,hr_llama,hr_human)],
                 alpha=0.12,color=PALETTE["blue"])
axB.set_xlabel("Number of Agents $N$"); axB.set_ylabel(r"Mean Hallucination Rate $\bar{h}$")
axB.set_title("Hallucination Rate: Multi-Judge Comparison"); axB.legend(fontsize=7)
fig.tight_layout(pad=0.8)
fig.savefig("../figures/fig7_multijudge.pdf", bbox_inches="tight")
print("Saved figures/fig7_multijudge.pdf")
