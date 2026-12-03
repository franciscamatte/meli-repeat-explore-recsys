# Figures for the paper. Every number comes from the Proyecto_G3 notebook outputs (cells noted in comments).
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, ScalarFormatter

NAVY, BLUE, YELLOW, OCHRE = "#2D3277", "#3483FA", "#FFE600", "#B07A00"
GRAY, INK, INK2, GRID = "#A9A9A9", "#222222", "#555555", "#E3E3E3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.edgecolor": "#999999", "axes.linewidth": 0.7, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})
pc = lambda v, d=1: f"{v:.{d}f} %"


def hbars(ax, labels, values, colors, maxv, dec=1, edges=None):
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=colors, height=0.66, edgecolor=edges or colors, linewidth=1)
    for yi, v in zip(y, values):
        ax.text(v + maxv * 0.02, yi, pc(v, dec), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, maxv * 1.3)
    ax.tick_params(length=0)


# ---- Fig. 1: Recall@10 in test by group (notebook cell 201, per-group table) ----
models = ["S-POP", "Item-KNN", "SASRec", "S-POP + Item-KNN", "S-POP + search + Item-KNN"]
cols = [GRAY, GRAY, GRAY, BLUE, NAVY]
groups = [("Seen item (29.4 %)", [94.31, 79.40, 82.52, 94.31, 94.31], 100),
          ("New item (64.1 %)", [0.32, 7.21, 5.43, 4.70, 4.83], 7.5),
          ("No views (6.5 %)", [0.52, 0.52, 0.52, 0.52, 5.50], 7.5)]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9), sharey=True)
for ax, (t, v, m) in zip(axes, groups):
    hbars(ax, models, v, cols, m)
    ax.set_title(t, loc="left")
    ax.set_xlabel("Recall@10 (%)")
fig.tight_layout(w_pad=0.8)
fig.savefig("fig_groups.pdf")

# ---- Fig. 2: search accuracy (cell 182/184, validation) and no-views users (cells 197-199, test) ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw={"width_ratios": [1.05, 1]})
names = ["Language model", "TF-IDF", "TF-IDF + popularity"]
item, dom = [1.7, 5.6, 9.4], [23.1, 33.3, 33.3]
y = [2, 1, 0]
a1.barh([v + 0.2 for v in y], item, height=0.38, color=NAVY, label="exact item")
a1.barh([v - 0.2 for v in y], dom, height=0.38, color=YELLOW, edgecolor=OCHRE, linewidth=1,
        label="domain")
for v, a, b in zip(y, item, dom):
    a1.text(a + 0.8, v + 0.2, pc(a), va="center", fontsize=7.5, color=INK)
    a1.text(b + 0.8, v - 0.2, pc(b), va="center", fontsize=7.5, color=INK)
a1.set_yticks(y); a1.set_yticklabels(names); a1.set_xlim(0, 58); a1.tick_params(length=0)
a1.set_xlabel("Top-10 hit rate (%)")
a1.set_title("Search alone, users with searches (val.)", loc="left")
a1.set_ylim(-0.6, 2.95)
a1.legend(loc="upper right", fontsize=7.5, handlelength=1.0, ncol=2, bbox_to_anchor=(1.02, 1.04))
labs = ["Views only", "SASRec + searches", "TF-IDF", "+ popularity", "+ domain"]
vals = [0.52, 3.33, 3.25, 5.01, 5.50]
hbars(a2, labs, vals, [GRAY, BLUE, YELLOW, YELLOW, NAVY], 6,
      edges=[GRAY, BLUE, OCHRE, OCHRE, NAVY])
a2.set_xlabel("Recall@10 (%)")
a2.set_title("Users without views (test)", loc="left")
fig.tight_layout(w_pad=1.2)
fig.savefig("fig_search.pdf")

# ---- Fig. 3: cost study, validation (cell 212) ----
pts = [  # label, train seconds, nDCG, kind, label position in data coords
    ("f=2", 16.0, 0.2252, "knn", (24, 0.2272)), ("f=5", 11.0, 0.2244, "knn", (6.3, 0.2268)),
    ("f=10", 7.6, 0.2179, "knn", (10.5, 0.2163)),
    ("f=5, L=10", 218, 0.2377, "sas", (30, 0.2380)), ("f=5, L=20", 207, 0.2411, "sas", (30, 0.2430)),
    ("f=5, L=50", 258, 0.2410, "sas", (330, 0.2430)), ("f=10, L=50", 161, 0.2362, "sas", (30, 0.2345)),
    ("f=2, L=50", 750, 0.2410, "sas", (330, 0.2385)),
]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.grid(True, axis="both")
for lab, t, n, kind, pos in pts:
    c, mk = (GRAY, "s") if kind == "knn" else (NAVY, "o")
    ax.scatter(t, n, s=26, color=c, marker=mk, zorder=3, edgecolor="white", linewidth=0.5)
    ax.annotate(lab, (t, n), xytext=pos, textcoords="data", fontsize=6.5, color=INK2, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#999999", shrinkA=1, shrinkB=3))
ax.set_ylim(0.2145, 0.2445)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.set_xlim(5.5, 1100)
ax.set_xticks([10, 30, 100, 300, 750]); ax.set_xticklabels(["10", "30", "100", "300", "750"])
ax.minorticks_off()
ax.set_xlabel("Training time (s, log scale)")
ax.set_ylabel("nDCG@10 (validation)")
ax.scatter([], [], s=26, color=GRAY, marker="s", label="Item-KNN (CPU)")
ax.scatter([], [], s=26, color=NAVY, marker="o", label="SASRec (GPU)")
ax.legend(loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig("fig_cost.pdf")
print("ok")
