"""Step 7 - U-Net classifier (U1), under the same leave-one-event-out protocol.

As in step 1, one U-Net per held-out event (trained on the other 10) and one per
pair of events {A, B} (trained on the other 9, predicting A and B) so that step 8
can tune MRF and contour-tree strengths on U-Net output by inner
leave-one-event-out. Writes work/probs/seed<s>/unet/<event>.npz,
work/probs/seed<s>/unet/inner/<A>_without_<B>.npz and work/counts/seed<s>/U1.csv.

Usage: python step7_unet.py [seed] [--time]   (--time: train one model and stop)
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

from floodmap.data import EVENTS, WORK, load_all
from floodmap.metrics import chip_rows, load_counts, report, save_counts
from floodmap.unet import predict, train


def main(seed, time_only=False):
    data = load_all()
    out = os.path.join(WORK, "probs", f"seed{seed}", "unet")
    os.makedirs(os.path.join(out, "inner"), exist_ok=True)
    say = lambda s: print(s, flush=True)
    t_all = time.time()
    for test in EVENTS:
        path = os.path.join(out, f"{test}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, norm = train(data, [e for e in EVENTS if e != test], seed, log=say)
        np.savez(path, test_unet=predict(model, norm, data[test]))
        say(f"[outer] {test}: {time.time() - t0:.0f}s")
        if time_only:
            return
    rows = []
    for test in EVENTS:
        d, p = data[test], np.load(os.path.join(out, f"{test}.npz"))["test_unet"]
        for i in range(len(d["chips"])):
            rows += chip_rows("U1", test, d, i, d["valid"][i] & (np.nan_to_num(p[i], nan=0.0) >= 0.5), seed)
    save_counts(rows, seed, "U1")
    report(load_counts(seed, ["M1", "U1"]), ["M1", "U1"])
    for a, b in itertools.combinations(EVENTS, 2):
        paths = {a: os.path.join(out, "inner", f"{a}_without_{b}.npz"),
                 b: os.path.join(out, "inner", f"{b}_without_{a}.npz")}
        if all(os.path.exists(p) for p in paths.values()):
            continue
        t0 = time.time()
        model, norm = train(data, [e for e in EVENTS if e not in (a, b)], seed)
        for ev, path in paths.items():
            np.savez(path, unet=predict(model, norm, data[ev]))
        say(f"[inner] without {a} and {b}: {time.time() - t0:.0f}s")
    say(f"all U-Nets for seed {seed}: {(time.time() - t_all) / 60:.0f} min")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]) if args else 0, time_only="--time" in sys.argv)
