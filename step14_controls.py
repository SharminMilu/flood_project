"""Step 14 - how much of the contour-tree gain really comes from elevation?

Step 12 showed a gain surviving elevation noise that should have destroyed the
terrain signal on flat chips, so two controls with no terrain in them:

  M5_purefine, M5_purebroad, U5_purefine, U5_purebroad
      the contour tree on a random surface instead of elevation, same tuning
  M1t, U1t
      the classifier with its probability threshold tuned by the same inner
      leave-one-event-out, no spatial model: the class-balanced classifiers
      over-predict water, so any method that removes water can raise IoU

Also the threshold on the official split (tuned on valid, step 11 probabilities).
Writes results/controls/.

Usage: python step14_controls.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from floodmap.data import EVENTS, ROOT, WORK
from floodmap.metrics import counts_path, iou
from floodmap.tuning import GRIDS, run
from step11_official_split import OUT as OFFICIAL, load_splits, prf
from step12_dem_experiments import METHODS, run_terrain

SEEDS = (0, 1, 2)
BINS = [0, 5, 15, 25, 50, np.inf]

info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
EV_IDX = {ev: np.flatnonzero(info.event.to_numpy() == ev) for ev in EVENTS}
REL = info.relief.to_numpy()


def counts(method, seed, water="AW"):
    df = pd.read_csv(counts_path(seed, method))
    df = df[df.type == water].sort_values(["event", "chip"])
    return df[["tp", "fp", "fn"]].to_numpy()


def event_iou(c):
    return np.array([iou(*c[EV_IDX[ev]].sum(0)) for ev in EVENTS])


def event_prf(c):
    return np.mean([prf(c[EV_IDX[ev]].sum(0)) for ev in EVENTS], axis=0)


def official_threshold(S):
    """Threshold on valid; pooled test and Bolivia scores for the two classifiers."""
    rows = []
    for tag, name in (("radar", "M1t"), ("unet", "U1t")):
        per = []
        for seed in SEEDS:
            P = np.load(os.path.join(OFFICIAL, f"probs_seed{seed}.npz"))

            def score(sp, t):
                d = S[sp]
                pred = d["valid"] & (np.nan_to_num(P[f"{sp}_{tag}"], nan=0.0) >= t)
                truth = d["label"] == 1
                return ((pred & truth & d["valid"]).sum(), (pred & ~truth & d["valid"]).sum(),
                        (~pred & truth & d["valid"]).sum())
            vals = [iou(*score("valid", t)) for t in GRIDS["thresh"]]
            t = GRIDS["thresh"][int(np.argmax(vals))]
            per.append([t, *prf(score("test", t)), *prf(score("bolivia", t))])
        m = np.mean(per, axis=0)
        rows.append({"Method": name, "Thresholds": [p[0] for p in per], "Test precision": m[1], "Test recall": m[2],
                     "Test IoU": m[4], "Bolivia IoU": m[8]})
    return pd.DataFrame(rows)


def main():
    for seed in SEEDS:
        for name, tag in (("M1t", "radar"), ("U1t", "unet")):
            if not os.path.exists(counts_path(seed, name)):
                t = run("thresh", [(name, tag)], seed)
                print(f"{name} seed {seed}: thresholds {t.chosen.tolist()}", flush=True)
    for terrain in ("purefine", "purebroad"):
        run_terrain(terrain)

    out = os.path.join(ROOT, "results", "controls")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    names = ["M1", "M1t", "M2", "M5_purefine", "M5_purebroad", "M5", "U1", "U1t", "U2", "U5_purefine", "U5_purebroad", "U5"]
    C = {m: [counts(m, s) for s in SEEDS] for m in names}
    F = {m: [counts(m, s, "FW") for s in SEEDS] for m in names}
    E = {m: np.mean([event_iou(c) for c in C[m]], axis=0) for m in names}
    EF = {m: np.mean([event_iou(c) for c in F[m]], axis=0) for m in names}
    rows = []
    for m in names:
        p, r, f, i = np.mean([event_prf(c) for c in C[m]], axis=0)
        rows.append({"Method": m, "Precision": p, "Recall": r, "F1": f, "IoU AW": E[m].mean(), "IoU FW": EF[m].mean()})
    show("C1 controls mean of 11 events", pd.DataFrame(rows))

    rows = []
    for a, b in (("U1t", "U1"), ("U5", "U1t"), ("U5", "U5_purefine"), ("U5", "U5_purebroad"), ("U5_purefine", "U1"),
                 ("U5_purebroad", "U1"), ("M1t", "M1"), ("M2", "M1t"), ("M5", "M1t"), ("M5", "M5_purefine"),
                 ("M5", "M5_purebroad"), ("M5_purefine", "M1"), ("M5_purebroad", "M1")):
        diff = E[a] - E[b]
        rows.append({"Comparison": f"{a} vs {b}", "Wins of 11": int((diff > 0).sum()), "Mean dIoU": diff.mean(),
                     "Wilcoxon p": wilcoxon(diff).pvalue})
    show("C2 paired comparisons", pd.DataFrame(rows))

    t = pd.DataFrame({"Event": EVENTS, **{m: E[m] for m in ("U1", "U1t", "U2", "U5_purefine", "U5_purebroad", "U5")},
                      **{m: E[m] for m in ("M1", "M1t", "M2", "M5_purefine", "M5")}})
    t.loc[len(t)] = ["Mean of 11", *[t[c].mean() for c in t.columns[1:]]]
    show("C3 by event", t)

    rng = np.random.default_rng(0)
    rows = []
    summed = {m: sum(C[m]) for m in names}
    for a, b in (("U5", "U1t"), ("U5_purefine", "U1t"), ("U5", "U5_purefine"), ("M5", "M1t"), ("M5", "M5_purefine")):
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            k = np.flatnonzero((REL >= lo) & (REL < hi))
            boots = []
            for _ in range(2000):
                ix = rng.integers(0, len(k), len(k))
                boots.append(iou(*summed[a][k[ix]].sum(0)) - iou(*summed[b][k[ix]].sum(0)))
            rows.append({"Comparison": f"{a} - {b}", "Relief (m)": f"{lo:g}-{hi:g}", "Chips": len(k),
                         "Gain": iou(*summed[a][k].sum(0)) - iou(*summed[b][k].sum(0)),
                         "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5)})
    show("C4 gain by relief", pd.DataFrame(rows))

    tun = pd.concat([pd.read_csv(os.path.join(WORK, "tuning", f"seed{s}_thresh_{m}.csv")).assign(m=m)
                     for s in SEEDS for m in ("M1t", "U1t")])
    show("C5 chosen thresholds", tun.groupby("m").chosen.describe()[["min", "50%", "max"]].reset_index())
    show("C6 threshold on official split", official_threshold(load_splits()))


if __name__ == "__main__":
    main()
