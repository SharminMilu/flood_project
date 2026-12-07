"""Step 19 - figures of the final report (ACM double column, 3.33 in column width).

Writes results/figures/: fig_tree.pdf (join-tree example), fig_kept.pdf (share of water kept by HMCT,
needs work/probs/ from steps 1-3), fig_perflood.pdf (gain per flood, from results/calibrated/k3),
fig_relief.pdf (gain by relief, k4) and fig_elevation.pdf (elevation surfaces, results/calibrated_dem/e1).
Figure 1 (case-study maps) is made by step20_report_case_maps.py.

Usage: .venv/Scripts/python.exe step19_report_figures.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)

INK, MUTED, GRID = "#13202E", "#4A5568", "#E2DFD8"
BOOST, UNET = "#1F8A70", "#6B5BA8"
WATER, FALSE, DRY = "#2A78D6", "#E8703A", "#D9D3C7"
COL_W = 3.33
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    if os.environ.get("PREVIEW_DIR"):  # optional PNG copies for a quick look
        fig.savefig(os.path.join(os.environ["PREVIEW_DIR"], name.replace(".pdf", ".png")), dpi=250,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------ 1. contour tree example
# Eleven pixels along a profile, left to right: two basins (minima 288 m and 292 m) meet at a
# saddle (311 m). Basin A is flooded up to 297 m; the radar also calls the 326 m pixel water.
H = [326, 317, 304, 293, 288, 297, 311, 300, 292, 302, 314]
LAB = ["F", "D", "D", "W", "W", "W", "D", "D", "D", "D", "D"]  # W water, D dry, F radar water above dry
COLOR = {"W": WATER, "D": DRY, "F": FALSE}


def join_tree(h):
    """Same rule as floodmap/spatial.py on a 1-D profile: add pixels from low to high; the
    highest pixel of every lower region the new pixel touches becomes its parent."""
    order = np.argsort(h, kind="stable")
    root = list(range(len(h)))

    def find(a):
        while root[a] != a:
            a = root[a]
        return a

    added, parents = set(), {}
    for v in order:
        ps = []
        for nb in (v - 1, v + 1):
            if 0 <= nb < len(h) and nb in added:
                r = find(nb)
                if r not in ps:
                    ps.append(r)
        for r in ps:
            root[r] = v
        parents[v] = ps
        added.add(v)
    return parents


par = join_tree(H)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.9), gridspec_kw={"width_ratios": [1.25, 1]})
for i, (h, l) in enumerate(zip(H, LAB)):
    a1.bar(i, h - 280, bottom=280, width=0.86, color=COLOR[l], edgecolor="white", lw=0.4)
    a1.text(i, h + 1.2, str(h), ha="center", va="bottom", fontsize=5.2, color=INK)
a1.set_ylim(280, 336)
a1.set_xticks([4, 6, 8])
a1.set_xticklabels(["A", "saddle", "B"], fontsize=5.5, color=MUTED)
a1.tick_params(axis="x", length=0, pad=1.5)
a1.set_ylabel("Elevation (m)")
a1.set_title("(a) Side view of 11 pixels", fontsize=7, loc="left", color=INK)
clean(a1, None)
a1.spines["bottom"].set_visible(False)

# tree layout: x by branch (A left, B right, trunk centre), y = rank in elevation order
rank = {v: r for r, v in enumerate(np.argsort(H, kind="stable"))}
branchA, branchB = {2, 3, 4, 5}, {7, 8, 9}
xpos = {v: (0.0 if v in branchA else (2.0 if v in branchB else 1.0)) for v in range(len(H))}
for v, ps in par.items():
    for p in ps:
        bad = LAB[v] == "F" and LAB[p] == "D"
        a2.plot([xpos[v], xpos[p]], [rank[v], rank[p]], color=FALSE if bad else INK, lw=1.6 if bad else 0.8,
                zorder=1)
for v in range(len(H)):
    a2.scatter(xpos[v], rank[v], s=46, color=COLOR[LAB[v]], edgecolor="white", lw=0.6, zorder=2)
    a2.text(xpos[v] + 0.2, rank[v], f"{H[v]}", va="center", fontsize=5.2, color=INK)
a2.text(1.2, 9.5, r"water above dry: cost $\lambda$", fontsize=5.2, color=FALSE, ha="left", va="center")
a2.set_xlim(-0.3, 2.9)
a2.set_ylim(-0.7, 10.7)
a2.set_xticks([])
a2.set_yticks([])
for s in ("top", "right", "left", "bottom"):
    a2.spines[s].set_visible(False)
a2.set_title("(b) Join tree (low → high)", fontsize=7, loc="left", color=INK)
fig.tight_layout(w_pad=0.4)
save(fig, "fig_tree.pdf")

# ------------------------------------------------------------ 2. what HMCT keeps (USA chip)
# Boosting, seed 0, cut-off 0.65, strength 2: of the pixels above the cut-off, the share HMCT keeps as
# water, by the classifier's probability, for false and for true water.
T, LAM = 0.65, 2.0
try:
    from floodmap.data import WORK, load_event
    from floodmap.spatial import CLIP, contour_tree, hmct
    d = load_event("USA")
    i = int(np.flatnonzero(d["chips"] == "USA_905409")[0])
    v, tr = d["valid"][i], d["label"][i] == 1
    p = np.nan_to_num(np.load(os.path.join(WORK, "probs", "seed0", "USA.npz"))["test_radar"][i], nan=0)
    q = expit(logit(np.clip(p, CLIP, 1 - CLIP)) - logit(T))
    y = hmct(q, v, contour_tree(d["dem"][i]), LAM)
    w = v & (p >= T)
    edges = [0.65, 0.80, 0.90, 0.95, 0.98, 1.0001]
    names = ["0.65–0.80", "0.80–0.90", "0.90–0.95", "0.95–0.98", "0.98–1"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    x = np.arange(len(names))
    for m, col, name, dx in ((w & ~tr, FALSE, "False water", -0.2), (w & tr, WATER, "True water", 0.2)):
        kept = [100 * y[m & (p >= lo) & (p < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
        cnt = [int((m & (p >= lo) & (p < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
        tot = 100 * y[m].mean()
        ax.bar(x + dx, kept, width=0.38, color=col, label=f"{name}: {tot:.0f}% kept ({int(m.sum()):,} px)")
        for xi, k_, c_ in zip(x + dx, kept, cnt):
            ax.text(xi, k_ + 1.5, f"{k_:.0f}", ha="center", va="bottom", fontsize=5.0, color=INK)
        print(name, int(m.sum()), round(tot, 1), [round(k_) for k_ in kept], cnt)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("Classifier water probability $p$ (pixels above the cut-off 0.65)")
    ax.set_ylabel("% kept as water by HMCT")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=6, borderaxespad=0.2)
    clean(ax)
    fig.tight_layout()
    save(fig, "fig_kept.pdf")
    tp = lambda a: int((a & tr & v).sum())
    iou = lambda a: tp(a) / int(((a | tr) & v).sum())
    print("IoU cut-off only %.3f, HMCT %.3f" % (iou(w), iou(y)))
except Exception as e:  # work/ may be missing on another machine
    print("Figure 3 (fig_kept.pdf) skipped: it needs work/probs/ from a full run of steps 1-3 (" + str(e) + ")")
print("single-break threshold p* =", float(expit(LAM + np.log1p(-np.exp(-LAM)) + logit(T))),
      " two-break p* =", float(expit(2 * (LAM + np.log1p(-np.exp(-LAM))) + logit(T))))

# ------------------------------------------------------------ 3. per-flood gain of HMCT over MRF
k3 = pd.read_csv(os.path.join(ROOT, "results", "calibrated", "k3_by_event.csv")).set_index("Event")
k3 = k3.drop(index="Mean of 11", errors="ignore")
g = pd.DataFrame({"Boosting": k3.M5t - k3.M2t, "U-Net": k3.U5t - k3.U2t}).sort_values("Boosting")
fig, ax = plt.subplots(figsize=(COL_W, 2.7))
y = np.arange(len(g))
ax.barh(y + 0.19, g["Boosting"], height=0.36, color=[BOOST if x > 0 else "#B8B4AC" for x in g["Boosting"]],
        label="Boosting")
ax.barh(y - 0.19, g["U-Net"], height=0.36, color=[UNET if x > 0 else "#D6D2CA" for x in g["U-Net"]],
        label="U-Net")
ax.set_yticks(y)
ax.set_yticklabels([e.replace("-", " ") for e in g.index])
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlabel("IoU gain of HMCT over MRF (tuned cut-offs, mean of 3 seeds)")
for yi, (b, u) in enumerate(zip(g["Boosting"], g["U-Net"])):
    for val, dy, col in ((b, 0.19, INK), (u, -0.19, MUTED)):
        if val >= 0:
            ax.text(val + 0.003, yi + dy, f"{val:+.3f}", va="center", ha="left", fontsize=5.0, color=col)
        else:
            ax.text(val - 0.003, yi + dy, f"{val:+.3f}", va="center", ha="right", fontsize=5.0, color=col)
ax.set_xlim(-0.055, 0.235)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BOOST, label="Boosting (upper bar)"), Patch(color=UNET, label="U-Net (lower bar)"),
                   Patch(color="#B8B4AC", label="MRF better")], loc="lower right", frameon=False)
clean(ax, "x")
fig.tight_layout()
save(fig, "fig_perflood.pdf")

# ------------------------------------------------------------ 4. gain by relief
k4 = pd.read_csv(os.path.join(ROOT, "results", "calibrated", "k4_gain_by_relief.csv"))
BINS = ["0-5", "5-15", "15-25", "25-50", "50-inf"]
LABELS = ["0–5", "5–15", "15–25", "25–50", "≥50"]
fig, ax = plt.subplots(figsize=(COL_W, 1.9))
for comp, name, col, dx in (("M5t - M2t", "Boosting", BOOST, -0.12), ("U5t - U2t", "U-Net", UNET, 0.12)):
    dd = k4[k4.Comparison == comp].set_index("Relief (m)").loc[BINS]
    x = np.arange(5) + dx
    ax.vlines(x, dd["CI low"], dd["CI high"], color=col, alpha=0.45, lw=1.4)
    ax.plot(x, dd.Gain, "o", color=col, ms=3.6, label=name, zorder=3)
    for xi, gg, top in zip(x, dd.Gain, dd["CI high"]):
        ax.annotate("0.000" if abs(gg) < 5e-4 else f"{gg:+.3f}", (xi, top), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=5.0, color=col)
n = k4[k4.Comparison == "M5t - M2t"].set_index("Relief (m)").loc[BINS].Chips
ax.set_xticks(range(5))
ax.set_xticklabels([f"{l} m\n{c} chips" for l, c in zip(LABELS, n)])
ax.set_xlim(-0.6, 4.6)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_ylabel("IoU gain, HMCT − MRF")
ax.legend(frameon=False, loc="upper left")
clean(ax)
fig.tight_layout()
save(fig, "fig_relief.pdf")

# ------------------------------------------------------------ 5. elevation quality
e1 = pd.read_csv(os.path.join(ROOT, "results", "calibrated_dem", "e1_calibrated_elevation_surfaces_mean_of_11_events.csv"))
ORDER = ["GLO-30", "GLO-30 + 1 m broad noise", "GLO-30 + 2 m broad noise", "GLO-30 + 4 m broad noise",
         "GLO-30 + 8 m broad noise", "Random surface"]
XL = ["GLO-30", "+1 m", "+2 m", "+4 m", "+8 m", "Random"]
fig, ax = plt.subplots(figsize=(COL_W, 1.75))
for m, col, mk in (("Boosting", BOOST, "o"), ("U-Net", UNET, "s")):
    vals = e1[e1.Model == m].set_index("Surface").loc[ORDER, "Gain over smoothing"].values
    ax.plot(range(6), vals, marker=mk, color=col, lw=1.2, ms=3.6, label=m)
    for i in (0, 1, 5):
        off = {("Boosting", 0): (9, 0), ("Boosting", 1): (7, -9), ("Boosting", 5): (0, 5)}.get((m, i), (0, -9))
        ax.annotate(f"{vals[i]:+.3f}", (i, vals[i]), xytext=off, textcoords="offset points",
                    ha="left" if off[0] > 2 else "center", fontsize=5.2, color=col)
ax.axhline(0, color=MUTED, lw=0.8)
ax.text(3.0, 0.0007, "MRF level", fontsize=5.2, color=MUTED, va="bottom", ha="center")
ax.set_xticks(range(6))
ax.set_xticklabels(XL)
ax.set_xlim(-0.4, 5.5)
ax.set_ylim(-0.016, 0.052)
ax.set_ylabel("IoU gain, HMCT − MRF")
ax.legend(frameon=False, loc="upper right")
clean(ax)
fig.tight_layout()
save(fig, "fig_elevation.pdf")
