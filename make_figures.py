"""Generate the three headline figures from the real result CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path("data/results"); FIG = R / "figures"; FIG.mkdir(exist_ok=True)
INK="#15131C"; HI="#2A9D8F"; LO="#C1483A"; SLATE="#4B5A6B"; PAPER="#FBFAF7"
plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":PAPER,
                     "axes.facecolor":PAPER,"axes.edgecolor":"#ccc","font.size":11})

# --- Fig 1: human agreement by dimension (Study 1) ---
per = pd.read_csv(R/"agreement/per_dimension.csv")
main = per[per.model=="llama3.1:8b"].dropna().sort_values("spearman")
fig,ax=plt.subplots(figsize=(8,4.6))
colors=[HI if v>=0.5 else (SLATE if v>=0.3 else LO) for v in main.spearman]
ax.barh(main.dimension, main.spearman, color=colors)
ax.axvline(0,color="#999",lw=.8)
ax.set_xlabel("Agreement with writers' own ratings (Spearman r)")
ax.set_title("AI agrees on how things FEEL, not on WHO's to blame\n(llama3.1:8b vs human self-reports)",loc="left",fontweight="bold")
fig.tight_layout(); fig.savefig(FIG/"fig1_agreement.png",dpi=160); plt.close()

# --- Fig 2: model size vs agreement (Study 1) ---
ov = pd.read_csv(R/"agreement/overall.csv")
fig,ax=plt.subplots(figsize=(7,4.2))
ax.bar(ov.model, ov.mean_spearman, color=[HI,SLATE,LO][:len(ov)])
ax.set_ylabel("Mean agreement with humans (Spearman r)")
ax.set_title("Bigger model, closer to human emotion judgments",loc="left",fontweight="bold")
for i,v in enumerate(ov.mean_spearman): ax.text(i,v+.01,f"{v:.2f}",ha="center",fontweight="bold")
fig.tight_layout(); fig.savefig(FIG/"fig2_modelsize.png",dpi=160); plt.close()

# --- Fig 3: hard-emotion flip rate by category (v2) ---
bc = pd.read_csv(R/"hard_emotions_v2/by_category.csv")
piv = bc.pivot(index="cat",columns="model",values="flip_rate")
fig,ax=plt.subplots(figsize=(9,4.8))
piv.plot(kind="bar",ax=ax,color=[HI,SLATE,LO][:piv.shape[1]],width=.8)
ax.set_ylabel("Rate of reading emotion BACKWARDS (pos\u2194neg)")
ax.set_xlabel("")
ax.set_title("Where capable models break: positive emotion shown through distress\n('reverse trap') is misread as negative",loc="left",fontweight="bold")
ax.set_xticklabels([t.get_text().replace("_"," ") for t in ax.get_xticklabels()],rotation=25,ha="right")
ax.legend(title="model",fontsize=9)
fig.tight_layout(); fig.savefig(FIG/"fig3_reversetrap.png",dpi=160); plt.close()

print("wrote:", *[p.name for p in FIG.glob("*.png")])
