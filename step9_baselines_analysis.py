"""Step 9 - baselines in context, and the relief analysis repeated on U-Net output.

  A. every method, mean IoU over the 11 held-out events (averaged over the
     seeds available for it), per-event IoU for the key methods
  B. paired comparisons involving the baselines
  C. the relief analysis of step 4 for U5 - U2 (contour tree vs MRF on U-Net
     probabilities): Spearman across events, relief bins with chip-bootstrap
     CIs, flat vs steep chips within events, regression with confounders,
     relief gate (learned tau and tau = 4 m)
  D. figure: M5 - M2 and U5 - U2 by relief bin
Writes results/baselines/*.csv and *.png.

Usage: python step9_baselines_analysis.py
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon

from floodmap.data import EVENTS, ROOT, WORK
from floodmap.metrics import counts_path, iou

ORDER = ["OTSU", "OTSU+HAND", "M1", "M1+HAND", "M3-HAND", "M3", "M2", "M2+HAND", "M4", "M5",
         "U1", "U2", "U5"]
BINS = [0, 2, 3, 4, 5, 7, 10, 15, 25, 50, np.inf]
SPEC_TAU = 4.0
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"

info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
EV_OF = info.event.to_numpy()
EV_IDX = {ev: np.flatnonzero(EV_OF == ev) for ev in EVENTS}
REL = info.relief.to_numpy()
REL_MED = info.groupby("event").relief.median().reindex(EVENTS).to_numpy()


def seeds_of(method):
    return sorted(int(re.search(r"seed(\d+)", p).group(1))
                  for p in glob.glob(os.path.join(WORK, "counts", "seed*", f"{method}.csv")))


def chip_counts(method, seed, water="AW"):
    df = pd.read_csv(counts_path(seed, method))
    df = df[df.type == water].sort_values(["event", "chip"])
    return df[["tp", "fp", "fn"]].to_numpy()


def event_iou(c):
    return np.array([iou(*c[EV_IDX[ev]].sum(0)) for ev in EVENTS])


def gate_counts(flat, steep, tau, rel=REL):
    return np.where((np.nan_to_num(rel, nan=0.0) >= tau)[:, None], steep, flat)


def learned_gate(flat, steep, taus=np.arange(0, 20.01, 0.25)):
    """tau chosen on the other 10 events (mean pooled IoU), applied to the held-out one."""
    per_tau = np.array([event_iou(gate_counts(flat, steep, t)) for t in taus])  # (taus, events)
    out, chosen = np.empty(len(EVENTS)), np.empty(len(EVENTS))
    for k in range(len(EVENTS)):
        others = np.delete(per_tau, k, axis=1).mean(1)
        j = int(np.argmax(others))
        chosen[k], out[k] = taus[j], per_tau[j, k]
    return out, chosen


def main():
    out = os.path.join(ROOT, "results", "baselines")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    rng = np.random.default_rng(0)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    methods = [m for m in ORDER if seeds_of(m)]
    S = {m: seeds_of(m) for m in methods}
    CNT = {(m, s, w): chip_counts(m, s, w) for m in methods for s in S[m] for w in ("AW", "FW")}
    E = {(m, w): np.mean([event_iou(CNT[m, s, w]) for s in S[m]], axis=0) for m in methods for w in ("AW", "FW")}

    # gates, per seed, then averaged
    gates = {}
    for name, flat, steep in (("Gate M2/M5", "M2", "M5"), ("Gate U2/U5", "U2", "U5")):
        if flat not in methods or steep not in methods:
            continue
        seeds = sorted(set(S[flat]) & set(S[steep]))
        for w in ("AW", "FW"):
            fixed = [event_iou(gate_counts(CNT[flat, s, w], CNT[steep, s, w], SPEC_TAU)) for s in seeds]
            E[f"{name}, tau = 4 m", w] = np.mean(fixed, axis=0)
        learned = [learned_gate(CNT[flat, s, "AW"], CNT[steep, s, "AW"]) for s in seeds]
        E[f"{name}, learned tau", "AW"] = np.mean([l[0] for l in learned], axis=0)
        gates[name] = (seeds, np.concatenate([l[1] for l in learned]))

    # A. all methods
    rows = []
    for key in [m for m in methods] + sorted({k for k, _ in E if k.startswith("Gate")}):
        rows.append({"Method": key, "Seeds": len(S.get(key, gates.get(key.split(",")[0], ([],))[0])),
                     "IoU AW": E[key, "AW"].mean(),
                     "IoU FW": E[key, "FW"].mean() if (key, "FW") in E else np.nan})
    show("A1 all methods mean iou of 11 events", pd.DataFrame(rows))
    for name, (seeds, taus) in gates.items():
        print(f"{name}: learned tau over folds and seeds: median {np.median(taus):g} m, "
              f"range {taus.min():g}-{taus.max():g} m")
    key = [m for m in ("OTSU", "M1", "M2", "M2+HAND", "M5", "U1", "U2", "U5") if m in methods]
    t = pd.DataFrame({"Event": EVENTS, "Median relief (m)": REL_MED, **{m: E[m, "AW"] for m in key}})
    t.loc[len(t)] = ["Mean of 11", np.nan, *[t[m].mean() for m in key]]
    show("A2 iou by event key methods", t)

    # B. paired comparisons
    pairs = [("M5", "M2+HAND", "contour tree vs operational HAND mask (both on smoothing)"),
             ("M2+HAND", "M2", "15 m HAND mask on smoothing"),
             ("M3", "M3-HAND", "relative elevation vs HAND as feature"),
             ("M1", "OTSU", "trained classifier vs Otsu"),
             ("U1", "M1", "U-Net vs gradient boosting"),
             ("U2", "U1", "smoothing on U-Net"),
             ("U5", "U2", "flow structure vs smoothing on U-Net"),
             ("U5", "U1", "contour tree on U-Net"),
             ("U5", "M5", "U-Net vs boosting under the contour tree"),
             ("Gate U2/U5, tau = 4 m", "U5", "relief gate (4 m) vs contour tree, U-Net")]
    rows = []
    for a, b, what in pairs:
        if (a, "AW") not in E or (b, "AW") not in E:
            continue
        diff = E[a, "AW"] - E[b, "AW"]
        rows.append({"Comparison": f"{a} vs {b}", "Isolates": what, "Wins of 11": int((diff > 0).sum()),
                     "Mean dIoU": diff.mean(), "Wilcoxon p": wilcoxon(diff).pvalue})
    show("B1 paired comparisons", pd.DataFrame(rows))

    if "U5" not in methods or "U2" not in methods:
        print("\nU-Net post-processing not available yet; relief analysis on U-Net skipped.")
        return

    # C. relief analysis on U-Net output (seeds where both exist)
    seeds = sorted(set(S["U2"]) & set(S["U5"]))
    u2 = sum(CNT["U2", s, "AW"] for s in seeds)
    u5 = sum(CNT["U5", s, "AW"] for s in seeds)
    m2 = sum(CNT["M2", s, "AW"] for s in S["M2"])
    m5 = sum(CNT["M5", s, "AW"] for s in S["M5"])
    gain_u = E["U5", "AW"] - E["U2", "AW"]
    gain_m = E["M5", "AW"] - E["M2", "AW"]
    rows = []
    for name, g in (("U5 - U2", gain_u), ("M5 - M2", gain_m)):
        r = spearmanr(REL_MED, g)
        rows.append({"Gain": name, "rho (11 events)": r[0], "p": r[1]})
    show("C1 spearman relief vs gain over events", pd.DataFrame(rows))

    def bin_table(flat, steep):
        rows_ = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            k = np.flatnonzero((REL >= lo) & (REL < hi))
            boots = []
            for _ in range(2000):
                ix = k[rng.integers(0, len(k), len(k))]
                boots.append(iou(*steep[ix].sum(0)) - iou(*flat[ix].sum(0)))
            rows_.append({"Relief bin (m)": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}",
                          "Chips": len(k), "Gain": iou(*steep[k].sum(0)) - iou(*flat[k].sum(0)),
                          "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5)})
        return pd.DataFrame(rows_)

    bu, bm = bin_table(u2, u5), bin_table(m2, m5)
    show("C2 u5 minus u2 by relief bin", bu)

    rows = []
    for ev in EVENTS:
        k = EV_IDX[ev]
        flat, steep = REL[k] < 5, REL[k] >= 5
        if flat.sum() >= 3 and steep.sum() >= 3:
            rows.append({"Event": ev, "Flat chips": int(flat.sum()), "Steep chips": int(steep.sum()),
                         "U5-U2 flat": iou(*u5[k][flat].sum(0)) - iou(*u2[k][flat].sum(0)),
                         "U5-U2 steep": iou(*u5[k][steep].sum(0)) - iou(*u2[k][steep].sum(0))})
    show("C3 within event flat vs steep unet", pd.DataFrame(rows))

    def chip_iou(c):
        s = c.sum(1)
        return np.where(s > 0, c[:, 0] / np.maximum(s, 1), np.nan)

    g = info.assign(gain=chip_iou(u5) - chip_iou(u2)).dropna(subset=["gain", "relief"])
    g["log_relief"] = np.log10(g.relief.clip(lower=0.5))
    rows = []
    for name, f in (("mixed model, random event intercept",
                     smf.mixedlm("gain ~ log_relief + water_frac + perm_frac", g, groups=g.event).fit()),
                    ("OLS, event fixed effects",
                     smf.ols("gain ~ log_relief + water_frac + perm_frac + C(event)", g).fit())):
        for term in ("log_relief", "water_frac", "perm_frac"):
            rows.append({"Model": name, "Term": term, "Coefficient": f.params[term], "SE": f.bse[term],
                         "p": f.pvalues[term]})
    show("C4 regression of chip gain u5 minus u2", pd.DataFrame(rows), 4)

    # D. figure: both classifiers
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(bu))
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(3.5, color=MUTED, lw=0.8, ls="--")
    for off, b, col, lab in ((-0.14, bm, ORANGE, "gradient boosting: M5 - M2"),
                             (0.14, bu, BLUE, "U-Net: U5 - U2")):
        ax.errorbar(x + off, b.Gain, yerr=[b.Gain - b["CI low"], b["CI high"] - b.Gain], fmt="o",
                    color=col, ms=4.5, capsize=2.5, lw=1.1, label=lab)
    ax.set_xticks(x, [f"{r}\nn={n}" for r, n in zip(bu["Relief bin (m)"], bu["Chips"])], fontsize=7.5)
    ax.set_xlabel("Chip relief, P95 - P5 of GLO-30 elevation (m)")
    ax.set_ylabel("IoU gain, contour tree - MRF\n(95% chip-bootstrap CI)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_relief_gain_both_classifiers.png"), dpi=250)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
