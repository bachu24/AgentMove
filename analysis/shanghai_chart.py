import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
SURF, INK2, GRID, S1, S2 = "#ffffff", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
names = ["LLM-Mob", "LLM-ZS", "LLM-Move", "AgentMove", "Explore (3c)", "AgentMove top 4\n+ 1 new place"]
a1 = [0.100, 0.145, 0.145, 0.190, 0.060, 0.190]; a5 = [0.355, 0.415, 0.420, 0.450, 0.115, 0.460]
y = np.arange(len(names))[::-1]; h = 0.36
fig, ax = plt.subplots(figsize=(8, 4.4))
b5 = ax.barh(y + h/2, a5, h, color=S1, label="Acc@5"); b1 = ax.barh(y - h/2, a1, h, color=S2, label="Acc@1")
for bs in (b5, b1):
    for b in bs: ax.text(b.get_width() + 0.006, b.get_y() + b.get_height()/2, f"{b.get_width():.3f}", va="center", color=INK2, fontsize=9.5)
ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 0.55); ax.set_xlabel("Share of 200 Shanghai users")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(frameon=False, loc="upper right", labelcolor=INK2)
fig.tight_layout(); fig.savefig("figures/shanghai_methods.pdf"); fig.savefig("figures/shanghai_methods.png", dpi=200)
