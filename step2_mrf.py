"""Step 2 - neighbour smoothing: M2 = M1 + MRF, M4 = M3 + MRF.

The MRF strength beta is chosen per fold on the validation pair of events
(work/tuning/seed<s>_mrf_M2-M4.csv), then applied once to the held-out event.

Usage: python step2_mrf.py [seed]
"""
import sys

import pandas as pd

from floodmap.metrics import load_counts, report
from floodmap.tuning import run

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    tuning = run("mrf", [("M2", "radar"), ("M4", "elev")], seed)
    pd.set_option("display.width", 200)
    print(tuning[["method", "event", "chosen", "at_grid_edge", "seconds"]].to_string(index=False))
    report(load_counts(seed, ["M1", "M2", "M3", "M4"]), ["M1", "M2", "M3", "M4"])
