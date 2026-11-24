"""Step 1 - pixel classifiers: M1 (VV, VH) and M3 (VV, VH, relative elevation).

Leave-one-event-out: each of the 11 events is held out once and the classifier
trained on the other 10 predicts it (work/probs/seed<s>/<event>.npz).

Steps 2 and 3 tune their one parameter inside each fold by an inner
leave-one-event-out over the 10 training events, so tuning measures transfer to
unseen events exactly as the test does. For that, every pair of events {A, B}
gets a classifier trained on the other 9, which predicts A and B
(work/probs/seed<s>/inner/<A>_without_<B>.npz is A's prediction for test fold B).
Writes work/counts/seed<s>/M1.csv and M3.csv and work/chip_info.csv.

Usage: python step1_classifiers.py [seed]
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

from floodmap.classify import fit, predict
from floodmap.data import EVENTS, WORK, load_all
from floodmap.metrics import chip_rows, report, save_counts

def inner_predictions(data, seed):
    out_dir = os.path.join(WORK, "probs", f"seed{seed}", "inner")
    os.makedirs(out_dir, exist_ok=True)
    for a, b in itertools.combinations(EVENTS, 2):
        paths = {a: os.path.join(out_dir, f"{a}_without_{b}.npz"),
                 b: os.path.join(out_dir, f"{b}_without_{a}.npz")}
        if all(os.path.exists(p) for p in paths.values()):
            continue
        t0 = time.time()
        train = [e for e in EVENTS if e not in (a, b)]
        res = {a: {}, b: {}}
        for tag, elev in (("radar", False), ("elev", True)):
            clf, _ = fit(data, train, elev, seed)
            for ev in (a, b):
                res[ev][tag] = predict(clf, data[ev], elev)
        for ev, path in paths.items():
            np.savez(path, **res[ev])
        print(f"[inner] without {a} and {b}: {time.time() - t0:.0f}s", flush=True)


def main(seed):
    data = load_all()
    info = os.path.join(WORK, "chip_info.csv")
    if not os.path.exists(info):
        rows = []
        for ev, d in data.items():
            for i, chip in enumerate(d["chips"]):
                v = d["valid"][i]
                rows.append(dict(event=ev, chip=chip, n_valid=int(v.sum()), relief=d["relief"][i],
                                 water_frac=(d["label"][i][v] == 1).mean() if v.any() else np.nan,
                                 perm_frac=d["perm"][i][v].mean() if v.any() else np.nan))
        pd.DataFrame(rows).to_csv(info, index=False)

    out_dir = os.path.join(WORK, "probs", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    rows = {"M1": [], "M3": []}
    for test in EVENTS:
        t0 = time.time()
        path = os.path.join(out_dir, f"{test}.npz")
        if not os.path.exists(path):
            train = [e for e in EVENTS if e != test]
            res = {}
            for tag, elev in (("radar", False), ("elev", True)):
                clf, n = fit(data, train, elev, seed)
                res[f"test_{tag}"] = predict(clf, data[test], elev)
                res[f"n_train_{tag}"] = n
            np.savez(path, **res)
        z = np.load(path)
        d = data[test]
        for method, tag in (("M1", "radar"), ("M3", "elev")):
            p = z[f"test_{tag}"]
            for i in range(len(d["chips"])):
                pred = d["valid"][i] & (np.nan_to_num(p[i], nan=0.0) >= 0.5)
                rows[method] += chip_rows(method, test, d, i, pred, seed)
        print(f"[{test}] {time.time() - t0:.0f}s", flush=True)
    for m, r in rows.items():
        save_counts(r, seed, m)
    report(pd.DataFrame(rows["M1"] + rows["M3"]), ["M1", "M3"])
    inner_predictions(data, seed)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
