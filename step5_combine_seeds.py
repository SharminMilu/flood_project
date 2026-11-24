"""Step 5 - combine the seeds into the final tables.

A seed changes which training pixels are sampled and the boosting randomness,
and so every classifier, tuned parameter and label map downstream. For each
quantity this reports the mean over seeds and the spread (min-max), and
re-runs the paired tests on event IoUs averaged over seeds.
Writes results/combined/*.csv and fig_relief_gain_seeds.png.

Usage: python step5_combine_seeds.py 0 1 2
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from floodmap.data import EVENTS, ROOT, WORK
from floodmap.metrics import iou, load_counts
from floodmap.tuning import tuning_path

METHODS = ["M1", "M2", "M3", "M4", "M5"]
PAIRS = [("M2", "M1", "neighbour smoothing"), ("M3", "M1", "elevation as a feature"),
         ("M4", "M3", "smoothing on top of elevation"), ("M5", "M2", "flow structure vs smoothing"),
         ("M5", "M1", "contour tree vs baseline")]
BINS = [0, 2, 3, 4, 5, 7, 10, 15, 25, 50, np.inf]
ORANGE, INK, MUTED, GRID = "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"


def main(seeds):
    out = os.path.join(ROOT, "results", "combined")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
    rng = np.random.default_rng(0)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    # chip counts as arrays: cnt[seed][method][water] -> (n_chips, 3), chip order = info order
    cnt = {}
    for s in seeds:
        df = load_counts(s, METHODS).sort_values(["event", "chip"])
        cnt[s] = {m: {t: df[(df.method == m) & (df.type == t)][["tp", "fp", "fn"]].to_numpy()
                      for t in ("AW", "FW")} for m in METHODS}
    ev_of = info.event.to_numpy()
    ev_idx = {ev: np.flatnonzero(ev_of == ev) for ev in EVENTS}

    def event_iou(c):
        return np.array([iou(*c[ev_idx[ev]].sum(0)) for ev in EVENTS])

    E = {(s, m, t): event_iou(cnt[s][m][t]) for s in seeds for m in METHODS for t in ("AW", "FW")}

    # 1. headline: mean of 11 events, per seed
    rows = []
    for m in METHODS:
        for t in ("AW", "FW"):
            per_seed = [E[s, m, t].mean() for s in seeds]
            rows.append({"Method": m, "Water": t, "Mean IoU (over seeds)": np.mean(per_seed),
                         "Min": np.min(per_seed), "Max": np.max(per_seed),
                         **{f"seed {s}": v for s, v in zip(seeds, per_seed)}})
    show("C1 mean iou of 11 events by seed", pd.DataFrame(rows), 4)

    # 2. per event, averaged over seeds
    relief_med = info.groupby("event").relief.median().reindex(EVENTS).to_numpy()
    t = pd.DataFrame({"Event": EVENTS, "Median relief (m)": relief_med,
                      **{m: np.mean([E[s, m, "AW"] for s in seeds], axis=0) for m in METHODS},
                      "M5-M2 spread over seeds": [
                          f"{min(E[s, 'M5', 'AW'][k] - E[s, 'M2', 'AW'][k] for s in seeds):+.3f} to "
                          f"{max(E[s, 'M5', 'AW'][k] - E[s, 'M2', 'AW'][k] for s in seeds):+.3f}"
                          for k in range(len(EVENTS))]})
    t.loc[len(t)] = ["Mean of 11", np.nan, *[t[m].mean() for m in METHODS], ""]
    show("C2 iou by event averaged over seeds", t)

    # 3. paired comparisons on seed-averaged event IoUs
    rows = []
    for a, b, what in PAIRS:
        for w in ("AW", "FW"):
            diff = np.mean([E[s, a, w] - E[s, b, w] for s in seeds], axis=0)
            per_seed = [(E[s, a, w] - E[s, b, w]).mean() for s in seeds]
            wins = [int(((E[s, a, w] - E[s, b, w]) > 0).sum()) for s in seeds]
            rows.append({"Comparison": f"{a} vs {b}", "Isolates": what, "Water": w,
                         "Wins of 11 (seed-avg)": int((diff > 0).sum()),
                         "Wins per seed": "/".join(map(str, wins)),
                         "Mean dIoU": diff.mean(), "Seed min": min(per_seed), "Seed max": max(per_seed),
                         "Wilcoxon p": wilcoxon(diff).pvalue})
    show("C3 paired comparisons", pd.DataFrame(rows))

    # 4. relief: Spearman per seed, relief bins pooled over seeds with chip bootstrap
    rows = []
    for a, b in (("M3", "M1"), ("M5", "M2"), ("M5", "M1")):
        rhos = [spearmanr(relief_med, E[s, a, "AW"] - E[s, b, "AW"]) for s in seeds]
        rows.append({"Gain": f"{a} - {b}", **{f"rho seed {s}": r[0] for s, r in zip(seeds, rhos)},
                     "max p": max(r[1] for r in rhos)})
    show("C4 spearman over 11 events by seed", pd.DataFrame(rows))

    rel = info.relief.to_numpy()
    summed = {m: sum(cnt[s][m]["AW"] for s in seeds) for m in ("M2", "M5")}
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        k = np.flatnonzero((rel >= lo) & (rel < hi))
        per_seed = [iou(*cnt[s]["M5"]["AW"][k].sum(0)) - iou(*cnt[s]["M2"]["AW"][k].sum(0)) for s in seeds]
        boots = []
        for _ in range(2000):
            ix = k[rng.integers(0, len(k), len(k))]
            boots.append(iou(*summed["M5"][ix].sum(0)) - iou(*summed["M2"][ix].sum(0)))
        rows.append({"Relief bin (m)": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}",
                     "Chips": len(k), "M5-M2 (pooled over seeds)": iou(*summed["M5"][k].sum(0)) - iou(*summed["M2"][k].sum(0)),
                     "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5),
                     "Seed min": min(per_seed), "Seed max": max(per_seed)})
    bins = pd.DataFrame(rows)
    show("C5 m5 minus m2 by relief bin", bins)

    # 5. per-seed results from step 4: within-event, regression, gate, tuning
    for name, keyfile in (("C6 within event flat vs steep", "t7_within_event_flat_vs_steep.csv"),
                          ("C7 regression of chip gain", "t8_regression_of_chip_gain_m5-m2.csv"),
                          ("C8 relief gate", "t9_relief_gate.csv")):
        frames = []
        for s in seeds:
            f = pd.read_csv(os.path.join(ROOT, "results", f"seed{s}", keyfile))
            f.insert(0, "Seed", s)
            frames.append(f)
        show(name, pd.concat(frames, ignore_index=True), 4)
    tun = pd.concat([pd.read_csv(tuning_path(s, model, methods))
                     for s in seeds for model, methods in (("mrf", ["M2", "M4"]), ("hmct", ["M5"]))],
                    ignore_index=True)
    tun = tun.pivot_table(index=["method", "event"], columns="seed", values="chosen").reset_index()
    show("C9 tuned strength per fold and seed", tun, 2)

    # figure: relief-bin gain, pooled over seeds, with chip-bootstrap CI
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = np.arange(len(bins))
    y = bins["M5-M2 (pooled over seeds)"]
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(3.5, color=MUTED, lw=0.8, ls="--")
    ax.errorbar(x, y, yerr=[y - bins["CI low"], bins["CI high"] - y], fmt="o", color=ORANGE,
                ms=5, capsize=3, lw=1.2)
    ax.set_xticks(x, [f"{b}\nn={n}" for b, n in zip(bins["Relief bin (m)"], bins["Chips"])], fontsize=7.5)
    ax.set_xlabel("Chip relief, P95 - P5 of GLO-30 elevation (m)")
    ax.set_ylabel("IoU gain, M5 - M2\n(95% chip-bootstrap CI)")
    spread = (bins["Seed max"] - bins["Seed min"]).max()
    ax.set_title(f"Pooled over {len(seeds)} seeds; single-seed estimates differ by at most {spread:.3f}",
                 fontsize=8, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_relief_gain_seeds.png"), dpi=250)
    print(f"\nCombined tables written to {out}")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [0, 1, 2])
