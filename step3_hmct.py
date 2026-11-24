"""Step 3 - terrain structure: M5 = M1 probabilities + hidden Markov contour
tree on the GLO-30 elevation surface.

The flow-break cost lam is chosen per fold on the validation pair of events
(work/tuning/seed<s>_hmct_M5.csv), then applied once to the held-out event.

Usage: python step3_hmct.py [seed]
"""
import sys

import pandas as pd

from floodmap.metrics import load_counts, report
from floodmap.tuning import run

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    tuning = run("hmct", [("M5", "radar")], seed)
    pd.set_option("display.width", 200)
    print(tuning[["method", "event", "chosen", "at_grid_edge", "seconds"]].to_string(index=False))
    report(load_counts(seed, ["M1", "M2", "M3", "M4", "M5"]), ["M1", "M2", "M3", "M4", "M5"])
