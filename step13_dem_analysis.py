"""Step 13 - results of the elevation experiments of step 12.

  D1  every surface: mean IoU of M5 and U5 over the 11 events, gain over the
      smoothing comparison (M2, U2, which do not use elevation), wins, Wilcoxon p
  D2  per-event IoU under FABDEM vs GLO-30
  D3  gain by relief bin under FABDEM, noise and GLO-30 (relief always from
      GLO-30, so the same chips stay in the same bin)
  D4  chosen strength per surface
Event IoUs are averaged over seeds as in step 9. Writes results/dem/.

Usage: python step13_dem_analysis.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from floodmap.data import EVENTS, ROOT, WORK
from floodmap.metrics import counts_path, iou

SEEDS = (0, 1, 2)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"
SIGMAS = (1, 2, 4, 8)
SURFACES = ["glo30", "fabdem"] + [f"{k}{s}" for k in ("fine", "broad") for s in SIGMAS]
BINS = [0, 5, 15, 25, 50, np.inf]
PAIRS = (("M5", "M2"), ("U5", "U2"))

info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
EV_IDX = {ev: np.flatnonzero(info.event.to_numpy() == ev) for ev in EVENTS}
REL = info.relief.to_numpy()
REL_MED = info.groupby("event").relief.median().reindex(EVENTS).to_numpy()


def counts(method, seed, water="AW"):
    df = pd.read_csv(counts_path(seed, method))
    df = df[df.type == water].sort_values(["event", "chip"])
    return df[["tp", "fp", "fn"]].to_numpy()


def event_iou(c):
    return np.array([iou(*c[EV_IDX[ev]].sum(0)) for ev in EVENTS])


def name_of(base, surface):
    return base if surface == "glo30" else f"{base}_{surface}"


def available(surface):
    return all(os.path.exists(counts_path(s, name_of(b, surface))) for s in SEEDS for b, _ in PAIRS)


def main():
    out = os.path.join(ROOT, "results", "dem")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    surfaces = [s for s in SURFACES if available(s)]
    print("surfaces with all seeds:", surfaces)
    E, C = {}, {}
    for w in ("AW", "FW"):
        for b in ("M2", "U2"):
            E[b, w] = np.mean([event_iou(counts(b, s, w)) for s in SEEDS], axis=0)
        for surf in surfaces:
            for b, _ in PAIRS:
                E[b, surf, w] = np.mean([event_iou(counts(name_of(b, surf), s, w)) for s in SEEDS], axis=0)
    for b in ("M2", "U2"):
        C[b] = sum(counts(b, s) for s in SEEDS)
    for surf in surfaces:
        for b, _ in PAIRS:
            C[b, surf] = sum(counts(name_of(b, surf), s) for s in SEEDS)

    rows = []
    for surf in surfaces:
        for a, b in PAIRS:
            diff = E[a, surf, "AW"] - E[b, "AW"]
            rows.append({"Surface": surf, "Method": a, "IoU AW": E[a, surf, "AW"].mean(),
                         "IoU FW": E[a, surf, "FW"].mean(), f"Gain over smoothing": diff.mean(),
                         "Wins of 11": int((diff > 0).sum()), "Wilcoxon p": wilcoxon(diff).pvalue,
                         "Relief rho": spearmanr(REL_MED, diff)[0], "Relief p": spearmanr(REL_MED, diff)[1],
                         "vs GLO-30": (E[a, surf, "AW"] - E[a, "glo30", "AW"]).mean()})
    show("D1 every elevation surface", pd.DataFrame(rows))

    if "fabdem" in surfaces:
        t = pd.DataFrame({"Event": EVENTS, "Median relief (m)": REL_MED, "M2": E["M2", "AW"],
                          "M5 GLO-30": E["M5", "glo30", "AW"], "M5 FABDEM": E["M5", "fabdem", "AW"],
                          "U2": E["U2", "AW"], "U5 GLO-30": E["U5", "glo30", "AW"],
                          "U5 FABDEM": E["U5", "fabdem", "AW"]})
        t.loc[len(t)] = ["Mean of 11", np.nan, *[t[c].mean() for c in t.columns[2:]]]
        show("D2 fabdem vs glo30 by event", t)
        rows = []
        for a, _ in PAIRS:
            diff = E[a, "fabdem", "AW"] - E[a, "glo30", "AW"]
            rows.append({"Comparison": f"{a}: FABDEM vs GLO-30", "Wins of 11": int((diff > 0).sum()),
                         "Mean dIoU": diff.mean(), "Wilcoxon p": wilcoxon(diff).pvalue})
        show("D2b fabdem paired", pd.DataFrame(rows))

    rows = []
    rng = np.random.default_rng(0)
    for surf in surfaces:
        for a, b in PAIRS:
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                k = np.flatnonzero((REL >= lo) & (REL < hi))
                ca, cb = C[a, surf][k], C[b][k]
                boots = []
                for _ in range(1000):
                    ix = rng.integers(0, len(k), len(k))
                    boots.append(iou(*ca[ix].sum(0)) - iou(*cb[ix].sum(0)))
                rows.append({"Surface": surf, "Method": a, "Relief (m)": f"{lo:g}-{hi:g}", "Chips": len(k),
                             "Gain": iou(*ca.sum(0)) - iou(*cb.sum(0)),
                             "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5)})
    show("D3 gain by relief bin", pd.DataFrame(rows))

    rows = []
    for surf in surfaces:
        for a, _ in PAIRS:
            p = pd.concat([pd.read_csv(counts_path(s, name_of(a, surf))) for s in SEEDS])
            p = p.groupby(["seed", "event"]).param.first()
            rows.append({"Surface": surf, "Method": a, "Median": p.median(), "Min": p.min(), "Max": p.max()})
    show("D4 chosen strength", pd.DataFrame(rows))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, (a, b), title in zip(axes, PAIRS, ("Gradient boosting: M5 - M2", "U-Net: U5 - U2")):
        ax.axhline(0, color=INK, lw=0.8)
        base = (E[a, "glo30", "AW"] - E[b, "AW"]).mean()
        for kind, col, lab in (("fine", BLUE, "fine noise (about 30 m)"), ("broad", ORANGE, "broad noise (about 300 m)")):
            s = [q for q in SIGMAS if f"{kind}{q}" in surfaces]
            y = [base] + [(E[a, f"{kind}{q}", "AW"] - E[b, "AW"]).mean() for q in s]
            ax.plot(range(len(y)), y, "-o", color=col, lw=2, ms=4.5, label=lab)
        if "fabdem" in surfaces:
            ax.plot([0], [(E[a, "fabdem", "AW"] - E[b, "AW"]).mean()], "D", color=INK, ms=5, label="FABDEM")
        ax.set_xticks(range(5), ["0", "1", "2", "4", "8"])
        ax.set_xlabel("Added elevation noise, SD (m)")
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean IoU gain over smoothing\n(11 events, 3 seeds)")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_gain_vs_dem_noise.png"), dpi=250)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
