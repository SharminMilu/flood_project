"""Step 18 - worked example of the inner tuning for one round (test flood = USA).

Recomputes, for boosting + HMCT (M5t), seed 0, the IoU of every practice flood
(the 10 training floods, each mapped by a model that never saw it or USA) for
all 8 cut-offs x 8 strengths, exactly as step 15 does, and saves the full grid.
Check: the best mean must be cut-off 0.65, strength 2 (work/tuning/seed0_calibrated_M5t.csv).

Writes results/calibrated/k8_tuning_example_USA.csv (one row per practice flood x setting).

Usage: python step18_tuning_example.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from floodmap.data import EVENTS, ROOT, WORK, load_event
from floodmap.terrain import event_dem
from step15_calibrated import STRENGTH, THRESH, run_fold_warmup, score_grid

TEST, SEED, TAG = "USA", 0, "radar"


def practice(ev):
    d = load_event(ev)
    p = np.load(os.path.join(WORK, "probs", f"seed{SEED}", "inner", f"{ev}_without_{TEST}.npz"))[TAG]
    tot = score_grid("hmct", p, d, event_dem(ev, d, "glo30", SEED))
    rows = []
    for a, t in enumerate(THRESH):
        for b, s in enumerate(STRENGTH["hmct"]):
            tp, fp, fn = (int(x) for x in tot[a, b])
            rows.append({"practice flood": ev, "cut-off": t, "strength": s, "TP": tp, "FP": fp, "FN": fn,
                         "IoU": tp / (tp + fp + fn) if tp + fp + fn else np.nan})
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run_fold_warmup()
    with ProcessPoolExecutor(10) as pool:
        res = list(pool.map(practice, [e for e in EVENTS if e != TEST]))
    t = pd.DataFrame([r for rows in res for r in rows])
    out = os.path.join(ROOT, "results", "calibrated", "k8_tuning_example_USA.csv")
    t.to_csv(out, index=False)
    mean = t.groupby(["cut-off", "strength"]).IoU.mean().unstack()
    pd.set_option("display.width", 200)
    print("Mean IoU over the 10 practice floods (rows cut-off, columns strength):")
    print(mean.round(3).to_string())
    a, b = np.unravel_index(int(np.nanargmax(mean.to_numpy())), mean.shape)
    print(f"\nBest: cut-off {mean.index[a]}, strength {mean.columns[b]}, mean IoU {mean.iloc[a, b]:.4f}")


if __name__ == "__main__":
    main()
