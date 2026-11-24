"""Step 17 - relief-gated contour tree: HMCT on hilly chips, MRF on flat chips.

Uses the per-chip counts already saved by step 15 (no new model runs).
For a relief cut-off R, chips with relief >= R take the HMCT map (M5t / U5t)
and the other chips take the MRF map (M2t / U2t). IoU is scored as in step 15:
pooled per flood, mean of 11 floods, averaged over 3 seeds.

  fixed R      R = 0, 5, 15, 25, 50 m (R = 0 is plain HMCT). R = 15 m was read off
               the gain-by-relief table (k4), which used the same floods, so it is
               slightly optimistic.
  tuned R      fair version: for each test flood, R is the value that gives the
               best mean IoU on the other 10 floods (their held-out maps).

Writes results/calibrated/k7_relief_gate.csv and k7_relief_gate_tuned.csv.

Usage: python step17_relief_gate.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from floodmap.data import EVENTS, ROOT, WORK
from floodmap.metrics import iou
from step15_calibrated import SEEDS, counts

CUTS = [0, 5, 10, 15, 20, 25, 30, 40, 50]
FIXED = [0, 5, 15, 25, 50]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
    ev = info.event.to_numpy()
    rel = info.relief.to_numpy()
    idx = {e: np.flatnonzero(ev == e) for e in EVENTS}

    def per_event(cs):  # (11,) IoU per flood, mean over seeds
        return np.mean([[iou(*c[idx[e]].sum(0)) for e in EVENTS] for c in cs], axis=0)

    rows, tuned_rows = [], []
    for name, mrf, tree in (("Boosting", "M2t", "M5t"), ("U-Net", "U2t", "U5t")):
        A = [counts(mrf, s) for s in SEEDS]
        B = [counts(tree, s) for s in SEEDS]
        assert len(A[0]) == len(rel), (len(A[0]), len(rel))
        E_mrf, E_tree = per_event(A), per_event(B)
        gated = {}
        for r in CUTS:
            hill = (rel >= r)[:, None]
            gated[r] = per_event([np.where(hill, b, a) for a, b in zip(A, B)])
        for r in FIXED:
            g = gated[r]
            rows.append({"Classifier": name, "Gate (m)": r, "Hilly chips": int((rel >= r).sum()),
                         "IoU": g.mean(), "vs MRF": (g - E_mrf).mean(),
                         "Wins vs MRF": int((g > E_mrf + 1e-12).sum()),
                         "p vs MRF": wilcoxon(g - E_mrf).pvalue if np.any(g != E_mrf) else np.nan,
                         "vs HMCT": (g - E_tree).mean(),
                         "Wins vs HMCT": int((g > E_tree + 1e-12).sum()),
                         "Losses vs HMCT": int((g < E_tree - 1e-12).sum()),
                         "p vs HMCT": wilcoxon(g - E_tree).pvalue if np.any(g != E_tree) else np.nan})
        # tuned gate: choose R on the other 10 floods
        G = np.array([gated[r] for r in CUTS])  # (cuts, 11)
        pick, E_tuned = [], np.zeros(len(EVENTS))
        for i in range(len(EVENTS)):
            others = np.delete(np.arange(len(EVENTS)), i)
            j = int(np.argmax(G[:, others].mean(1)))
            pick.append(CUTS[j])
            E_tuned[i] = G[j, i]
        tuned_rows.append({"Classifier": name, "MRF": E_mrf.mean(), "HMCT": E_tree.mean(),
                           "Tuned gate": E_tuned.mean(), "Gates chosen": "/".join(map(str, sorted(set(pick)))),
                           "vs MRF": (E_tuned - E_mrf).mean(), "Wins vs MRF": int((E_tuned > E_mrf + 1e-12).sum()),
                           "p vs MRF": wilcoxon(E_tuned - E_mrf).pvalue,
                           "vs HMCT": (E_tuned - E_tree).mean(),
                           "p vs HMCT": wilcoxon(E_tuned - E_tree).pvalue if np.any(E_tuned != E_tree) else np.nan})
        print(f"\n{name} per flood (MRF / HMCT / gate 15 / tuned gate):")
        for e, a, b, c, d, r in zip(EVENTS, E_mrf, E_tree, gated[15], E_tuned, pick):
            print(f"  {e:12s} {a:.3f} {b:.3f} {c:.3f} {d:.3f} (R={r})")

    out = os.path.join(ROOT, "results", "calibrated")
    t1, t2 = pd.DataFrame(rows), pd.DataFrame(tuned_rows)
    t1.to_csv(os.path.join(out, "k7_relief_gate.csv"), index=False)
    t2.to_csv(os.path.join(out, "k7_relief_gate_tuned.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n=== K7 relief gate (fixed) ===\n" + t1.round(3).to_string(index=False))
    print("\n=== K7 relief gate (tuned on the other 10 floods) ===\n" + t2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
