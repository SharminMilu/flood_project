"""Step 20 - Figure 1 of the final report: case-study maps with the final (tuned) settings.

Same chips as the P4 figure (USA_905409 steep, Paraguay_605682 flat), seed 0, but every map uses
the cut-off and strength chosen for that test flood by the inner leave-one-flood-out of steps 14-15
(work/tuning/seed0_thresh_*.csv and seed0_calibrated_*.csv). Adds the classifier alone, so the
example in Section 2 can be read off the figure. Prints TP, FP, FN and IoU of every map.

Writes results/figures/fig_cases.png.
Usage: .venv/Scripts/python.exe step20_report_case_maps.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.special import expit, logit

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.stdout.reconfigure(encoding="utf-8")  # the printout uses Greek letters
from floodmap.data import WORK, load_event  # noqa: E402
from floodmap.spatial import CLIP, contour_tree, hmct, mrf_icm  # noqa: E402

OUT = os.path.join(ROOT_DIR, "results", "figures", "fig_cases.png")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
CASES = [("USA", "USA_905409", "steep"), ("Paraguay", "Paraguay_605682", "flat")]
MAP_COLORS = ["#ffffff", "#e6e5e1", "#2a78d6", "#eb6834", "#2b2b2b"]
MAP_CMAP = ListedColormap(MAP_COLORS)
INK = "#0b0b0b"
TUNE = os.path.join(WORK, "tuning")


def chosen(method, event):
    if method.endswith("1t"):
        t = pd.read_csv(os.path.join(TUNE, f"seed0_thresh_{method}.csv"))
        return float(t[t.event == event].chosen.iloc[0]), None
    t = pd.read_csv(os.path.join(TUNE, f"seed0_calibrated_{method}.csv"))
    r = t[t.event == event].iloc[0]
    return float(r.threshold), float(r.strength)


def shift(p, t):
    return expit(logit(np.clip(p, CLIP, 1 - CLIP)) - logit(t))


def main():
    cols = ["Sentinel-1 VH (dB)", "GLO-30 elevation (m)", "Hand label", "Boosting alone",
            "Boosting + MRF", "Boosting + HMCT", "U-Net + HMCT"]
    fig, axes = plt.subplots(len(CASES), len(cols), figsize=(13.2, 4.5), constrained_layout=True)
    for r, (ev, chip, kind) in enumerate(CASES):
        d = load_event(ev)
        i = int(np.flatnonzero(d["chips"] == chip)[0])
        v, truth = d["valid"][i], d["label"][i] == 1
        p_b = np.load(os.path.join(WORK, "probs", "seed0", f"{ev}.npz"))["test_radar"][i]
        p_u = np.load(os.path.join(WORK, "probs", "seed0", "unet", f"{ev}.npz"))["test_unet"][i]
        tree = contour_tree(d["dem"][i])
        t1, _ = chosen("M1t", ev)
        t2, b2 = chosen("M2t", ev)
        t5, l5 = chosen("M5t", ev)
        tu, lu = chosen("U5t", ev)
        maps = [("Boosting alone", p_b >= t1, f"t={t1:g}"),
                ("Boosting + MRF", mrf_icm(shift(p_b, t2), v, b2), f"t={t2:g}, β={b2:g}"),
                ("Boosting + HMCT", hmct(shift(p_b, t5), v, tree, l5), f"t={t5:g}, λ={l5:g}"),
                ("U-Net + HMCT", hmct(shift(p_u, tu), v, tree, lu), f"t={tu:g}, λ={lu:g}")]
        ax = axes[r]
        im = ax[0].imshow(np.where(v, d["vh"][i], np.nan), cmap="gray", vmin=-30, vmax=-5)
        fig.colorbar(im, ax=ax[0], shrink=0.75, pad=0.02)
        im = ax[1].imshow(np.where(v, d["dem"][i], np.nan), cmap="terrain")
        fig.colorbar(im, ax=ax[1], shrink=0.75, pad=0.02)
        ax[2].imshow(np.where(~v, 0, np.where(truth, 2, 1)), cmap=MAP_CMAP, vmin=0, vmax=4,
                     interpolation="nearest")
        for k, (name, pr, setting) in enumerate(maps):
            pr = pr & v
            cls = np.where(~v, 0, np.where(pr & truth, 2, np.where(pr, 3, np.where(truth, 4, 1))))
            tp, fp, fn = int((pr & truth).sum()), int((pr & ~truth & v).sum()), int((~pr & truth & v).sum())
            print(f"{chip:16s} {name:16s} {setting:14s} TP={tp:6d} FP={fp:6d} FN={fn:6d} "
                  f"IoU={tp / (tp + fp + fn):.3f}")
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
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
