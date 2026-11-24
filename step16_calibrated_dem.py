"""Step 16 - the elevation experiments of steps 12-13, redone with the threshold tuned.

Steps 12-13 ran the contour tree on FABDEM and on noisy GLO-30 at threshold 0.5,
before step 14 showed that threshold flatters any method that removes water. Here
the same surfaces get step 15's treatment: threshold t and strength tuned jointly
by inner leave-one-event-out.

  M5t_<s>, U5t_<s>   s = fabdem, broad1, broad2, broad4, broad8
                     (broad<k>: GLO-30 + k m of noise correlated over ~300-500 m)

Compared with M2t/U2t (smoothing), M5t/U5t (GLO-30) and M5t_purebroad/U5t_purebroad
(random surface, no terrain) of step 15. Writes results/calibrated_dem/.
Finished runs are skipped, so the script can be restarted.

Usage: python step16_calibrated_dem.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from floodmap.data import EVENTS, ROOT, WORK  # noqa: E402
from floodmap.metrics import counts_path, iou  # noqa: E402
from step15_calibrated import DEM_RUNS, DEM_SURFACES, SEEDS, counts, run_all  # noqa: E402

NOISE = (1, 2, 4, 8)


def main():
    # surface by surface, so a stopped run still leaves complete surfaces behind
    run_all({m: DEM_RUNS[m] for s in DEM_SURFACES for m in (f"U5t_{s}", f"M5t_{s}")})

    out = os.path.join(ROOT, "results", "calibrated_dem")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
    idx = {ev: np.flatnonzero(info.event.to_numpy() == ev) for ev in EVENTS}

    def event_iou(method):
        return np.mean([[iou(*c[idx[ev]].sum(0)) for ev in EVENTS] for c in (counts(method, s) for s in SEEDS)], axis=0)

    rows, curve = [], []
    for net, base in (("U", "U2t"), ("M", "M2t")):
        E_base = event_iou(base)
        E_glo = event_iou(f"{net}5t")
        E_pure = event_iou(f"{net}5t_purebroad")
        benefit = E_glo.mean() - E_pure.mean()
        for label, method in [("GLO-30", f"{net}5t"), ("FABDEM", f"{net}5t_fabdem")] + \
                             [(f"GLO-30 + {k} m broad noise", f"{net}5t_broad{k}") for k in NOISE] + \
                             [("Random surface", f"{net}5t_purebroad")]:
            if not all(os.path.exists(counts_path(s, method)) for s in SEEDS):
                continue
            E = event_iou(method)
            diff = E - E_base
            rows.append({"Model": "U-Net" if net == "U" else "Boosting", "Surface": label, "Method": method,
                         "IoU": E.mean(), f"Gain over smoothing": diff.mean(), "Wins of 11": int((diff > 0).sum()),
                         "Wilcoxon p": wilcoxon(diff).pvalue,
                         "Share of terrain benefit left": (E.mean() - E_pure.mean()) / benefit})
        for k in (0, *NOISE):
            method = f"{net}5t" if k == 0 else f"{net}5t_broad{k}"
            if all(os.path.exists(counts_path(s, method)) for s in SEEDS):
                curve.append((net, k, (event_iou(method).mean() - E_pure.mean()) / benefit))
    show("E1 calibrated elevation surfaces mean of 11 events", pd.DataFrame(rows))

    tun = pd.concat([pd.read_csv(os.path.join(WORK, "tuning", f"seed{s}_calibrated_{m}.csv"))
                     for s in SEEDS for m in DEM_RUNS if os.path.exists(counts_path(s, m))])
    show("E2 chosen settings", tun.groupby("method")[["threshold", "strength"]].agg(["min", "median", "max"]).reset_index())

    fig, ax = plt.subplots(figsize=(6, 4))
    for net, colour, name in (("U", "#2a6fdb", "U-Net (U5t)"), ("M", "#d9822b", "Boosting (M5t)")):
        pts = sorted((k, v) for n, k, v in curve if n == net)
        if pts:
            ax.plot(*zip(*pts), marker="o", lw=2, color=colour, label=name)
    ax.axhline(0, color="#888", lw=1, ls="--")
    ax.text(8, 0.03, "random surface (no terrain)", ha="right", fontsize=8, color="#555")
    ax.set_xticks((0, *NOISE))
    ax.set_xlabel("Elevation noise added to GLO-30 (m, broad)")
    ax.set_ylabel("Share of terrain benefit left")
    ax.set_title("Tuned threshold: terrain benefit vs elevation error")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_calibrated_gain_vs_dem_noise.png"), dpi=200)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
