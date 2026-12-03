# Figuras del póster. Todos los números vienen del notebook Proyecto_G3 (salidas de las celdas indicadas).
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

NAVY, BLUE, YELLOW, OCHRE = "#2D3277", "#3483FA", "#FFE600", "#B07A00"
GRAY, INK, INK2, GRID = "#A9A9A9", "#333333", "#666666", "#E6E6E6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Lato", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 22, "axes.titlesize": 23, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
    "axes.edgecolor": "#BBBBBB", "axes.linewidth": 1.2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 1.2,
    "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})
pct = lambda v, d=1: f"{v:.{d}f}".replace(".", ",") + " %"


def hbars(ax, labels, values, colors, maxv, dec=1, edge=None):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.68, edgecolor=edge or colors, linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + maxv * 0.02, yi, pct(v, dec), va="center", fontsize=20, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, maxv * 1.32)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.tick_params(length=0)


# ---------- 1. Recall@10 en test por grupo (celda 201, tabla por grupo) ----------
modelos = ["S-POP", "Item-KNN", "SASRec", "S-POP + Item-KNN", "S-POP + búsq. + Item-KNN"]
colores = [GRAY, GRAY, GRAY, BLUE, NAVY]
grupos = [("Ya visto (29 %)", [94.31, 79.40, 82.52, 94.31, 94.31], 100),
          ("Nuevo (64 %)", [0.32, 7.21, 5.43, 4.70, 4.83], 7.5),
          ("Sin vistas (6,5 %)", [0.52, 0.52, 0.52, 0.52, 5.50], 7.5)]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
for ax, (titulo, vals, maxv) in zip(axes, grupos):
    hbars(ax, modelos, vals, colores, maxv)
    ax.set_title(titulo, loc="left", fontsize=20)
axes[1].set_xlabel("Recall@10 (%)")
fig.tight_layout(w_pad=1.5)
fig.savefig("fig_grupos.pdf")

# ---------- 2. Búsqueda: acierto en validación (celdas 182 y 184) y usuarios sin vistas en test (197-199) ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1]})
var = ["Modelo de\nlenguaje", "TF-IDF", "TF-IDF +\npopularidad"]
item, dom = [1.7, 5.6, 9.4], [23.1, 33.3, 33.3]
y = [2, 1, 0]
a1.barh([v + 0.2 for v in y], item, height=0.38, color=NAVY, label="Producto exacto")
a1.barh([v - 0.2 for v in y], dom, height=0.38, color=YELLOW, edgecolor=OCHRE, linewidth=2,
        label="Dominio")
for v, a, b in zip(y, item, dom):
    a1.text(a + 0.8, v + 0.2, pct(a), va="center", fontsize=19, color=INK)
    a1.text(b + 0.8, v - 0.2, pct(b), va="center", fontsize=19, color=INK)
a1.set_yticks(y)
a1.set_yticklabels(var)
a1.set_xlim(0, 62)
a1.tick_params(length=0)
a1.set_xlabel("Acierto del top-10 (%)")
a1.set_title("Con búsquedas (validación)", loc="left", fontsize=21)
a1.legend(loc="upper right", fontsize=18, handlelength=1.0, borderaxespad=0)

var = ["Solo vistas", "SASRec + búsq.", "TF-IDF", "+ popularidad", "+ dominio"]
vals = [0.52, 3.33, 3.25, 5.01, 5.50]
hbars(a2, var, vals, [GRAY, BLUE, YELLOW, YELLOW, NAVY], 6, edge=[GRAY, BLUE, OCHRE, OCHRE, NAVY])
for t in a2.texts:
    t.set_fontsize(19)
a2.set_xlabel("Recall@10 (%)")
a2.set_title("Sin vistas (test)", loc="left", fontsize=21)
fig.tight_layout(w_pad=2)
fig.savefig("fig_busqueda.pdf")

# ---------- 4. SASRec con y sin búsquedas, validación por grupo (celda 167) ----------
grupos = [("Ya visto", 82.91, 78.81, 100), ("Nuevo", 5.31, 5.62, 7), ("Sin vistas", 0.59, 3.37, 7)]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.25), sharey=True)
for ax, (titulo, a, b, maxv) in zip(axes, grupos):
    hbars(ax, ["SASRec", "SASRec con búsquedas"], [a, b], [BLUE, YELLOW], maxv,
          edge=[BLUE, OCHRE])
    ax.set_title(titulo, loc="left", fontsize=20)
axes[1].set_xlabel("Recall@10 (%)")
fig.tight_layout(w_pad=1.5)
fig.savefig("fig_sasrec_busq.pdf")

# ---------- 5. Calidad frente a costo, validación (celda 212, estudio_costo.csv) ----------
puntos = [  # modelo, frec, largo, entrenamiento s, nDCG@10, GPU GB
    ("Item-KNN", 2, None, 16.0, 0.2252, None), ("Item-KNN", 5, None, 11.0, 0.2244, None),
    ("Item-KNN", 10, None, 7.6, 0.2179, None),
    ("SASRec", 5, 10, 218, 0.2377, 2.0), ("SASRec", 5, 20, 207, 0.2411, 2.0),
    ("SASRec", 5, 50, 258, 0.2410, 2.1), ("SASRec", 10, 50, 161, 0.2362, 0.9),
    ("SASRec", 2, 50, 750, 0.2410, 6.6)]
off = {("Item-KNN", 2): (14, 0), ("Item-KNN", 5): (14, -14), ("Item-KNN", 10): (14, 0),
       ("SASRec", 5, 10): (16, -6), ("SASRec", 5, 20): (-16, 0), ("SASRec", 5, 50): (0, 36),
       ("SASRec", 10, 50): (-16, 0), ("SASRec", 2, 50): (0, -38)}
fig, ax = plt.subplots(figsize=(14.5, 4.2))
plt.rcParams["axes.grid.axis"] = "both"
ax.grid(True, axis="both")
for m, f, L, t, n, g in puntos:
    c = BLUE if m == "Item-KNN" else NAVY
    ax.plot(t, n, "o", ms=17, color=c, markeredgecolor="white", markeredgewidth=3, zorder=3)
    key = (m, f) if m == "Item-KNN" else (m, f, L)
    dx, dy = off[key]
    txt = f"frec. {f}" if m == "Item-KNN" else f"frec. {f}, largo {L}\n{g:.1f} GB GPU".replace(".", ",")
    ax.annotate(txt, (t, n), xytext=(dx, dy), textcoords="offset points", fontsize=17, color=INK2,
                ha="right" if dx < 0 else ("center" if dx == 0 else "left"), va="center", linespacing=1.0)
ax.set_xscale("log")
ax.set_xlim(5, 1500)
ax.set_xticks([10, 30, 100, 300, 1000])
ax.set_xticklabels(["10", "30", "100", "300", "1000"])
ax.set_ylim(0.214, 0.248)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
ax.set_xlabel("Tiempo de entrenamiento en segundos (escala log.)")
ax.set_ylabel("nDCG@10")
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=17, color=c, label=l)
                   for l, c in [("Item-KNN (CPU)", BLUE), ("SASRec (GPU)", NAVY)]],
          loc="lower right", fontsize=20)
fig.tight_layout()
fig.savefig("fig_costo.pdf")
print("listo")
