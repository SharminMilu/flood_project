"""Step 6 - reference baselines, same leave-one-event-out protocol and scoring.

  OTSU      no training: per chip, Otsu's threshold on VH (dB) over valid
            pixels; water below it (as in the Sen1Floods11 paper)
  OTSU+HAND OTSU with every pixel more than 15 m above the nearest drainage
            set dry - the operational exclusion mask (Copernicus GFM uses 15 m)
  M1+HAND   M1 with the same 15 m HAND mask
  M2+HAND   M2 (with its tuned beta) with the same 15 m HAND mask
  M3-HAND   the gradient-boosting classifier on VV, VH and HAND, i.e. M3 with
            the operational terrain index in place of relative elevation
HAND is ASF's Global 30 m HAND derived from Copernicus GLO-30.

Usage: python step6_baselines.py [seed]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from floodmap.classify import fit, predict
from floodmap.data import EVENTS, WORK, load_all, load_hand
from floodmap.metrics import chip_rows, load_counts, report, save_counts
from floodmap.spatial import mrf_icm
from floodmap.tuning import tuning_path

HAND_MAX = 15.0
NAMES = ["OTSU", "OTSU+HAND", "M1+HAND", "M2+HAND", "M3-HAND"]


def otsu_threshold(x, bins=256):
    """Threshold maximising the between-class variance of a 1-D sample."""
    hist, edges = np.histogram(x, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centres)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return centres[int(np.argmax(between[:-1]))]


def main(seed):
    data = load_all()
    for ev in EVENTS:
        data[ev]["hand"] = load_hand(ev)
    probs = os.path.join(WORK, "probs", f"seed{seed}")
    os.makedirs(os.path.join(probs, "hand"), exist_ok=True)
    beta = pd.read_csv(tuning_path(seed, "mrf", ["M2", "M4"]))
    beta = dict(zip(beta[beta.method == "M2"].event, beta[beta.method == "M2"].chosen))
    rows = {m: [] for m in NAMES}
    for test in EVENTS:
        t0 = time.time()
        d = data[test]
        hpath = os.path.join(probs, "hand", f"{test}.npz")
        if not os.path.exists(hpath):
            clf, _ = fit(data, [e for e in EVENTS if e != test], "hand", seed)
            np.savez(hpath, test_hand=predict(clf, d, "hand"))
        p_hand = np.load(hpath)["test_hand"]
        p_radar = np.load(os.path.join(probs, f"{test}.npz"))["test_radar"]
        for i in range(len(d["chips"])):
            v = d["valid"][i]
            low = d["hand"][i] <= HAND_MAX
            otsu = np.zeros_like(v)
            if v.any():
                otsu = v & (d["vh"][i] < otsu_threshold(d["vh"][i][v]))
            m1 = v & (np.nan_to_num(p_radar[i], nan=0.0) >= 0.5)
            m2 = mrf_icm(p_radar[i], v, beta[test])
            preds = {"OTSU": otsu, "OTSU+HAND": otsu & low, "M1+HAND": m1 & low,
                     "M2+HAND": m2 & low, "M3-HAND": v & (np.nan_to_num(p_hand[i], nan=0.0) >= 0.5)}
            for m, pred in preds.items():
                rows[m] += chip_rows(m, test, d, i, pred, seed)
        print(f"[{test}] {time.time() - t0:.0f}s", flush=True)
    for m, r in rows.items():
        save_counts(r, seed, m)
    ref = ["M1", "M2", "M3", "M5"]
    report(load_counts(seed, ref + NAMES), ["OTSU", "OTSU+HAND", "M1", "M1+HAND", "M2", "M2+HAND",
                                            "M3", "M3-HAND", "M5"])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
