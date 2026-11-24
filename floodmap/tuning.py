"""Tune a spatial model's strength by inner leave-one-event-out over the 10
training events, then apply it once to the held-out event. Each training event
is labelled from the probabilities of a classifier that never saw it or the
held-out event, and the chosen value maximises the mean of the 10 pooled IoUs.
Folds run in parallel worker processes."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .data import EVENTS, WORK, load_event
from .metrics import chip_rows, iou, save_counts
from .spatial import contour_tree, hmct, mrf_icm
from .terrain import event_dem

GRIDS = {"mrf": [0.25, 0.5, 1, 2, 4, 8, 16, 32],   # beta
         "hmct": [0.5, 1, 2, 4, 8, 16, 32, 64],    # lam = -log(1 - rho)
         "thresh": [round(0.05 * k, 2) for k in range(2, 19)]}  # water if p >= t, no spatial model


def _label(model, p, valid, param, tree):
    if model == "thresh":
        return valid & (np.nan_to_num(p, nan=0.0) >= param)
    return mrf_icm(p, valid, param) if model == "mrf" else hmct(p, valid, tree, param)


def run_fold(job):
    model, method, tag, test, seed, terrain = job
    t0 = time.time()
    probs = os.path.join(WORK, "probs", f"seed{seed}")
    if tag not in ("radar", "elev"):  # other classifiers keep their files in their own folder
        probs = os.path.join(probs, tag)
    grid = GRIDS[model]
    val = [e for e in EVENTS if e != test]
    scores = {}
    for ev in val:
        d = load_event(ev)
        p = np.load(os.path.join(probs, "inner", f"{ev}_without_{test}.npz"))[tag]
        dem = event_dem(ev, d, terrain, seed) if model == "hmct" else None
        tot = np.zeros((len(grid), 3), dtype=np.int64)
        for i in range(len(d["chips"])):
            v = d["valid"][i]
            if not v.any():
                continue
            truth = d["label"][i] == 1
            tree = contour_tree(dem[i]) if model == "hmct" else None
            for k, param in enumerate(grid):
                pred = _label(model, p[i], v, param, tree)
                tot[k] += ((pred & truth & v).sum(), (pred & ~truth & v).sum(), (~pred & truth & v).sum())
        scores[ev] = [iou(*t) for t in tot]
    mean_scores = dict(zip(grid, np.nanmean(np.array(list(scores.values())), axis=0)))
    best = max(grid, key=lambda k: mean_scores[k])  # first maximum: smallest strength on ties
    d = load_event(test)
    p = np.load(os.path.join(probs, f"{test}.npz"))[f"test_{tag}"]
    dem = event_dem(test, d, terrain, seed) if model == "hmct" else None
    rows = []
    for i in range(len(d["chips"])):
        tree = contour_tree(dem[i]) if model == "hmct" else None
        rows += chip_rows(method, test, d, i, _label(model, p[i], d["valid"][i], best, tree),
                          seed, best)
    tune = dict(seed=seed, method=method, event=test, chosen=best,
                at_grid_edge=best in (grid[0], grid[-1]),
                **{f"val IoU @ {k:g}": v for k, v in mean_scores.items()},
                **{f"best for {ev}": grid[int(np.nanargmax(s))] for ev, s in scores.items()},
                seconds=round(time.time() - t0))
    return rows, tune


def run(model, methods, seed, workers=11, terrain="glo30"):
    """methods: list of (method name, probability tag), e.g. [("M2", "radar")].
    terrain: elevation surface for the contour tree (see terrain.py)."""
    if model == "hmct":  # compile once here so workers load the cached machine code
        run_fold_warmup()
    jobs = [(model, m, tag, ev, seed, terrain) for m, tag in methods for ev in EVENTS]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_fold, jobs))
    tuning = pd.DataFrame([t for _, t in results])
    for m, _ in methods:
        save_counts([r for rows, _ in results for r in rows if r["method"] == m], seed, m)
    path = tuning_path(seed, model, [m for m, _ in methods])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tuning.to_csv(path, index=False)
    return tuning


def run_fold_warmup():
    dem = np.random.default_rng(0).normal(size=(8, 8)).astype(np.float32)
    hmct(np.full((8, 8), 0.7), np.ones((8, 8), bool), contour_tree(dem), 4.0)


def tuning_path(seed, model, methods):
    """One log per tuning run, e.g. work/tuning/seed0_mrf_M2-M4.csv."""
    return os.path.join(WORK, "tuning", f"seed{seed}_{model}_{'-'.join(methods)}.csv")
