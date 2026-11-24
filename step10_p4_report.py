"""Step 10 - extra numbers and figures for the P4 evaluation report.

  T1  data summary per event (chips, valid and water pixels, relief)
  T2  training-sample sizes per outer fold (gradient boosting)
  T3  precision, recall, F1 and IoU per method (pooled per event, mean of 11
      events, mean over seeds)
  T4  computation time per 512 x 512 chip for each spatial model
  F1  case study: radar, elevation, label and the maps of M2, M5 and U5 on a
      steep chip and a flat chip (seed 0, strengths as tuned for that event)
Writes results/p4/*.csv and *.png.

Usage: python step10_p4_report.py
"""
import glob
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from floodmap.data import EVENTS, ROOT, WORK, load_all
from floodmap.metrics import counts_path
from floodmap.spatial import contour_tree, hmct, mrf_icm
from floodmap.tuning import tuning_path

OUT = os.path.join(ROOT, "results", "p4")
METHODS = ["OTSU", "OTSU+HAND", "M1", "M1+HAND", "M3-HAND", "M3", "M2", "M2+HAND", "M4", "M5",
           "U1", "U2", "U5"]
CASES = [("USA", "USA_905409", "steep"), ("Paraguay", "Paraguay_605682", "flat")]
# map classes: 0 no data, 1 dry (correct), 2 water (correct), 3 false water, 4 missed water
MAP_COLORS = ["#ffffff", "#e6e5e1", "#2a78d6", "#eb6834", "#2b2b2b"]
MAP_CMAP = ListedColormap(MAP_COLORS)
INK = "#0b0b0b"


def show(name, t):
    print(f"\n=== {name} ===")
    print(t.round(3).to_string(index=False))
    t.to_csv(os.path.join(OUT, name.split(" ")[0].lower() + ".csv"), index=False)


def data_summary(data):
    rows = []
    for ev in EVENTS:
        d = data[ev]
        v = d["valid"]
        used = v.reshape(len(v), -1).any(1)
        water = (d["label"] == 1) & v
        rows.append({"Event": ev, "Chips": len(v), "Usable chips": int(used.sum()),
                     "Valid pixels (M)": v.sum() / 1e6, "Water pixels (M)": water.sum() / 1e6,
                     "Water %": 100 * water.sum() / v.sum(),
                     "Median relief (m)": np.nanmedian(d["relief"])})
    t = pd.DataFrame(rows)
    t.loc[len(t)] = ["All", t.Chips.sum(), t["Usable chips"].sum(), t["Valid pixels (M)"].sum(),
                     t["Water pixels (M)"].sum(),
                     100 * t["Water pixels (M)"].sum() / t["Valid pixels (M)"].sum(),
                     np.nanmedian(np.concatenate([data[e]["relief"] for e in EVENTS]))]
    return t


def train_sizes():
    rows = []
    for ev in EVENTS:
        z = np.load(os.path.join(WORK, "probs", "seed0", f"{ev}.npz"))
        rows.append({"Held-out event": ev, **{k.replace("n_train_", "Training pixels, "): int(z[k])
                                             for k in z.files if k.startswith("n_train_")}})
    return pd.DataFrame(rows)


def prf_table():
    rows = []
    for m in METHODS:
        seeds = sorted(int(re.search(r"seed(\d+)", p).group(1))
                       for p in glob.glob(os.path.join(WORK, "counts", "seed*", f"{m}.csv")))
        per_seed = []
        for s in seeds:
            df = pd.read_csv(counts_path(s, m))
            df = df[df.type == "AW"].groupby("event")[["tp", "fp", "fn"]].sum().reindex(EVENTS)
            tp, fp, fn = df.tp, df.fp, df.fn
            per_seed.append([(tp / (tp + fp)).mean(), (tp / (tp + fn)).mean(),
                             (2 * tp / (2 * tp + fp + fn)).mean(), (tp / (tp + fp + fn)).mean()])
        p, r, f, i = np.mean(per_seed, axis=0)
        rows.append({"Method": m, "Seeds": len(seeds), "Precision": p, "Recall": r, "F1": f, "IoU": i})
    return pd.DataFrame(rows)


def timing(data):
    rows = []
    for ev in ("Spain", "Paraguay"):
        d = data[ev]
        p = np.load(os.path.join(WORK, "probs", "seed0", f"{ev}.npz"))["test_radar"]
        idx = [i for i in range(len(d["chips"])) if d["valid"][i].any()]
        hmct(p[idx[0]], d["valid"][idx[0]], contour_tree(d["dem"][idx[0]]), 4.0)  # compile
        for i in idx:
            v = d["valid"][i]
            t0 = time.perf_counter()
            tree = contour_tree(d["dem"][i])
            t1 = time.perf_counter()
            hmct(p[i], v, tree, 4.0)
            t2 = time.perf_counter()
            mrf_icm(p[i], v, 8.0)
            t3 = time.perf_counter()
            rows.append({"tree": t1 - t0, "hmct": t2 - t1, "mrf": t3 - t2})
    t = pd.DataFrame(rows) * 1000
    steps = [("MRF inference (ICM, beta = 8)", t.mrf),
             ("Contour tree construction (from DEM)", t.tree),
             ("HMCT inference (max-sum, lambda = 4)", t.hmct),
             ("HMCT total", t.tree + t.hmct)]
    return pd.DataFrame([{"Step": s, "Median ms per chip": x.median(), "Max ms": x.max()}
                         for s, x in steps]), len(t)


def case_maps(data):
    mrf = pd.concat([pd.read_csv(tuning_path(0, "mrf", ["M2", "M4"])), pd.read_csv(tuning_path(0, "mrf", ["U2"]))])
    hm = pd.concat([pd.read_csv(tuning_path(0, "hmct", ["M5"])), pd.read_csv(tuning_path(0, "hmct", ["U5"]))])

    def param(tab, m, ev):
        return float(tab[(tab.method == m) & (tab.event == ev)].chosen.iloc[0])

    cols = ["Sentinel-1 VH (dB)", "GLO-30 elevation (m)", "Hand label", "Boosting + MRF",
            "Boosting + HMCT", "U-Net + HMCT"]
    fig, axes = plt.subplots(len(CASES), len(cols), figsize=(11.5, 4.6), constrained_layout=True)
    for r, (ev, chip, kind) in enumerate(CASES):
        d = data[ev]
        i = int(np.flatnonzero(d["chips"] == chip)[0])
        v, truth = d["valid"][i], d["label"][i] == 1
        p_b = np.load(os.path.join(WORK, "probs", "seed0", f"{ev}.npz"))["test_radar"][i]
        p_u = np.load(os.path.join(WORK, "probs", "seed0", "unet", f"{ev}.npz"))["test_unet"][i]
        tree = contour_tree(d["dem"][i])
        preds = {"M2": mrf_icm(p_b, v, param(mrf, "M2", ev)),
                 "M5": hmct(p_b, v, tree, param(hm, "M5", ev)),
                 "U5": hmct(p_u, v, tree, param(hm, "U5", ev))}
        ax = axes[r]
        im = ax[0].imshow(np.where(v, d["vh"][i], np.nan), cmap="gray", vmin=-30, vmax=-5)
        fig.colorbar(im, ax=ax[0], shrink=0.75, pad=0.02)
        im = ax[1].imshow(np.where(v, d["dem"][i], np.nan), cmap="terrain")
        fig.colorbar(im, ax=ax[1], shrink=0.75, pad=0.02)
        ax[2].imshow(np.where(~v, 0, np.where(truth, 2, 1)), cmap=MAP_CMAP, vmin=0, vmax=4,
                     interpolation="nearest")
        for k, m in enumerate(("M2", "M5", "U5")):
            pr = preds[m] & v
            cls = np.where(~v, 0, np.where(pr & truth, 2, np.where(pr, 3, np.where(truth, 4, 1))))
            tp, fp, fn = (pr & truth).sum(), (pr & ~truth & v).sum(), (~pr & truth & v).sum()
            ax[3 + k].imshow(cls, cmap=MAP_CMAP, vmin=0, vmax=4, interpolation="nearest")
            head = f"{cols[3 + k]}\n" if r == 0 else ""
            ax[3 + k].set_title(f"{head}IoU {tp / (tp + fp + fn):.2f}", fontsize=8.5, color=INK, pad=3)
        if r == 0:
            for k in range(3):
                ax[k].set_title(cols[k], fontsize=8.5, color=INK, pad=3)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        ax[0].set_ylabel(f"{chip}\n{kind}, relief {d['relief'][i]:.1f} m", fontsize=8.5, color=INK)
    fig.legend(handles=[Patch(color=MAP_COLORS[k], label=lab) for k, lab in
                        ((2, "water, correct"), (3, "false water"), (4, "missed water"), (1, "dry, correct"))],
               loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.62, -0.07))
    fig.savefig(os.path.join(OUT, "fig_case_study_maps.png"), dpi=200, bbox_inches="tight")


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 220)
    data = load_all()
    show("T1 data summary per event", data_summary(data))
    show("T2 training pixels per outer fold seed 0", train_sizes())
    show("T3 precision recall f1 iou all water", prf_table())
    t, n = timing(data)
    show(f"T4 computation time per 512x512 chip ({n} chips, Spain and Paraguay, one CPU core)", t)
    case_maps(data)
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
