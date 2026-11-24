"""Step 12 - how much do the contour-tree results depend on the elevation data?

Reruns M5 and U5 with a different elevation surface (floodmap/terrain.py),
retuning the strength by the same inner leave-one-event-out. The classifiers use
radar only, so their probabilities, M2 and U2 are unchanged and are reused.
Results are method names such as M5_fabdem and U5_fine4.

  python step12_dem_experiments.py check     M5 through the new path must equal step 3
  python step12_dem_experiments.py noise     noise of 1, 2, 4, 8 m at two scales
  python step12_dem_experiments.py fabdem    FABDEM in place of GLO-30
Seeds 0, 1, 2. Finished runs are skipped.
"""
import os
import sys
import time

import pandas as pd

from floodmap.metrics import counts_path
from floodmap.tuning import run

SEEDS = (0, 1, 2)
NOISE = [f"{k}{s}" for k in ("fine", "broad") for s in (1, 2, 4, 8)]
METHODS = (("M5", "radar"), ("U5", "unet"))


def run_terrain(terrain, methods=METHODS, seeds=SEEDS):
    for seed in seeds:
        for base, tag in methods:
            name = f"{base}_{terrain}"
            if os.path.exists(counts_path(seed, name)):
                continue
            t0 = time.time()
            t = run("hmct", [(name, tag)], seed, terrain=terrain)
            print(f"{name} seed {seed}: {time.time() - t0:.0f}s, lambda {t.chosen.tolist()}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        run_terrain("glo30", METHODS[:1], (0,))
        new, old = (pd.read_csv(counts_path(0, m)) for m in ("M5_glo30", "M5"))
        cols = ["event", "chip", "type", "tp", "fp", "fn", "param"]
        print("identical to step 3:", new[cols].equals(old[cols]))
    elif what == "noise":
        for terrain in NOISE:
            run_terrain(terrain)
    elif what == "fabdem":
        run_terrain("fabdem")
