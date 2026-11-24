"""Step 8 - the same spatial models on U-Net probabilities:
U2 = U1 + MRF, U5 = U1 + hidden Markov contour tree on GLO-30. Strengths are
tuned per fold by inner leave-one-event-out on the pair U-Nets of step 7.

Usage: python step8_unet_spatial.py [seed]
"""
import sys

import pandas as pd

from floodmap.metrics import load_counts, report
from floodmap.tuning import run

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    pd.set_option("display.width", 200)
    for model, method in (("mrf", "U2"), ("hmct", "U5")):
        tuning = run(model, [(method, "unet")], seed)
        print(tuning[["method", "event", "chosen", "at_grid_edge", "seconds"]].to_string(index=False))
    report(load_counts(seed, ["M1", "M2", "M5", "U1", "U2", "U5"]), ["M1", "M2", "M5", "U1", "U2", "U5"])
