import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "reports", "qunar_benchmark", "figures"); os.makedirs(OUT, exist_ok=True)
B = json.load(open(os.path.join(HERE, "qunar_benchmark.json"))); X = json.load(open(os.path.join(HERE, "qunar_extra.json")))
SURF, INK, INK2, GRID, S1, S2 = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "font.family": "DejaVu Sans"})
def clean(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
M = ["Markov (next-stop)", "Markov + distance-weighted popularity", "Markov by travel partner + backoff", "City popularity",
     "Distance-weighted popularity", "Nearest attraction", "Global popularity"]
lab = {"Markov (next-stop)": "Markov (next stop)", "Markov + distance-weighted popularity": "Markov + distance-weighted pop.",
       "Markov by travel partner + backoff": "Markov by travel partner", "City popularity": "City popularity",
       "Distance-weighted popularity": "Distance-weighted popularity", "Nearest attraction": "Nearest attraction", "Global popularity": "Global popularity"}
v = [B["results"][f"all|{m}|ALL"]["acc@5"] for m in M][::-1]; names = [lab[m] for m in M][::-1]
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh(names, v, color=[S1 if n == "Markov (next stop)" else "#9ec5f4" for n in names], height=0.6)
for b, x in zip(bars, v): ax.text(x + 0.005, b.get_y() + b.get_height()/2, f"{x:.3f}", va="center", color=INK2, fontsize=10)
ax.set_xlabel("Acc@5 on 29,704 test moves (2019-2021 trips)"); ax.set_xlim(0, 0.45); clean(ax)
fig.tight_layout(); fig.savefig(OUT + "/acc5_by_method.pdf"); fig.savefig(OUT + "/acc5_by_method.png", dpi=200); plt.close(fig)

T = X["by_transition_seen"]
g = ["transition seen in train", "transition unseen in train"]
mk = [T[f"Markov (next-stop) | {k}"]["acc@5"] for k in g]; cp = [T[f"City popularity | {k}"]["acc@5"] for k in g]
n = [T[f"Markov (next-stop) | {k}"]["n"] for k in g]
fig, ax = plt.subplots(figsize=(8, 3.6)); import numpy as np
y = np.arange(2); h = 0.36
b1 = ax.barh(y + h/2, mk, h, color=S1, label="Markov (next stop)"); b2 = ax.barh(y - h/2, cp, h, color=S2, label="City popularity")
for bs in (b1, b2):
    for b in bs: ax.text(b.get_width() + 0.008, b.get_y() + b.get_height()/2, f"{b.get_width():.3f}", va="center", color=INK2, fontsize=10)
ax.set_yticks(y); ax.set_yticklabels([f"Move seen in training\n({n[0]:,} moves)", f"Move never seen in training\n({n[1]:,} moves)"])
ax.invert_yaxis(); ax.set_xlim(0, 0.75); ax.set_xlabel("Acc@5"); ax.legend(frameon=False, loc="lower right", labelcolor=INK2); clean(ax)
fig.tight_layout(); fig.savefig(OUT + "/seen_vs_unseen.pdf"); fig.savefig(OUT + "/seen_vs_unseen.png", dpi=200); plt.close(fig)
print("ok")
