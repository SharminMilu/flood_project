"""Step 15 - do the spatial models still help once the classifier is calibrated?

Step 14 found that a tuned probability threshold alone (U1t, M1t) beats the
contour tree at threshold 0.5, because the class-balanced classifiers over-predict
water. So every spatial model here gets the threshold too: log-odds are shifted by
logit(t), which equals the threshold t without a spatial model, and t and the
strength are chosen jointly by the same inner leave-one-event-out.

  U2t, M2t                     threshold + MRF
  U5t, M5t                     threshold + contour tree on GLO-30
  U5t_purebroad, M5t_purebroad threshold + contour tree on a random surface

Compared with U1t, M1t of step 14. Then the same on the official split (tuned on
valid, step 11 probabilities). Writes results/calibrated/. Finished runs are skipped.

Usage: python step15_calibrated.py
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr, wilcoxon

from floodmap.data import EVENTS, ROOT, WORK, load_event
from floodmap.metrics import chip_rows, counts_path, iou, save_counts
from floodmap.spatial import CLIP, contour_tree, hmct, mrf_icm
from floodmap.terrain import event_dem
from floodmap.tuning import run_fold_warmup

SEEDS = (0, 1, 2)
THRESH = [round(0.05 * k, 2) for k in range(10, 18)]  # 0.5 ... 0.85
STRENGTH = {"mrf": [1, 2, 4, 8, 16], "hmct": [0.5, 1, 2, 4, 8, 16, 32, 64]}
# method: model, probability tag, elevation surface
RUNS = {"U5t": ("hmct", "unet", "glo30"), "U2t": ("mrf", "unet", None),
        "U5t_purebroad": ("hmct", "unet", "purebroad"),
        "M5t": ("hmct", "radar", "glo30"), "M2t": ("mrf", "radar", None),
        "M5t_purebroad": ("hmct", "radar", "purebroad")}
# Step 16: the contour tree on other elevation surfaces, threshold tuned too
DEM_SURFACES = ("fabdem", "broad1", "broad2", "broad4", "broad8")
DEM_RUNS = {f"{m}t_{s}": ("hmct", tag, s) for s in DEM_SURFACES for m, tag in (("U5", "unet"), ("M5", "radar"))}
ALL_RUNS = {**RUNS, **DEM_RUNS}
BINS = [0, 5, 15, 25, 50, np.inf]


def shift(p, t):
    """Probabilities whose 0.5 point is the threshold t."""
    return expit(logit(np.clip(p, CLIP, 1 - CLIP)) - logit(t))


def label(model, p, valid, t, s, tree):
    q = shift(p, t)
    return mrf_icm(q, valid, s) if model == "mrf" else hmct(q, valid, tree, s)


def score_grid(model, p, d, trees):
    """Confusion counts (thresholds, strengths, 3) over all chips of one set."""
    grid = STRENGTH[model]
    tot = np.zeros((len(THRESH), len(grid), 3), dtype=np.int64)
    for i in range(len(d["chips"])):
        v = d["valid"][i]
        if not v.any():
            continue
        truth = d["label"][i] == 1
        tree = contour_tree(trees[i]) if trees is not None else None
        for a, t in enumerate(THRESH):
            for b, s in enumerate(grid):
                pred = label(model, p[i], v, t, s, tree)
                tot[a, b] += ((pred & truth & v).sum(), (pred & ~truth & v).sum(), (~pred & truth & v).sum())
    return tot


def to_iou(tot):
    s = tot.sum(-1)
    return np.where(s > 0, tot[..., 0] / np.maximum(s, 1), np.nan)


def fold(job):
    method, test, seed = job
    model, tag, terrain = ALL_RUNS[method]
    t0 = time.time()
    probs = os.path.join(WORK, "probs", f"seed{seed}")
    if tag != "radar":
        probs = os.path.join(probs, tag)
    scores = []
    for ev in [e for e in EVENTS if e != test]:
        d = load_event(ev)
        p = np.load(os.path.join(probs, "inner", f"{ev}_without_{test}.npz"))[tag]
        scores.append(to_iou(score_grid(model, p, d, event_dem(ev, d, terrain, seed) if terrain else None)))
    mean = np.nanmean(scores, axis=0)
    a, b = np.unravel_index(int(np.argmax(mean)), mean.shape)  # first maximum: smallest values on ties
    t, s = THRESH[a], STRENGTH[model][b]
    d = load_event(test)
    p = np.load(os.path.join(probs, f"{test}.npz"))[f"test_{tag}"]
    dem = event_dem(test, d, terrain, seed) if terrain else None
    rows = []
    for i in range(len(d["chips"])):
        tree = contour_tree(dem[i]) if terrain else None
        rows += chip_rows(method, test, d, i, label(model, p[i], d["valid"][i], t, s, tree), seed, s)
    return rows, dict(seed=seed, method=method, event=test, threshold=t, strength=s, val_iou=mean.max(),
                      seconds=round(time.time() - t0))


def run_all(methods=RUNS):
    run_fold_warmup()
    for method in methods:
        for seed in SEEDS:
            if os.path.exists(counts_path(seed, method)):
                continue
            t0 = time.time()
            with ProcessPoolExecutor(11) as pool:
                res = list(pool.map(fold, [(method, ev, seed) for ev in EVENTS]))
            save_counts([r for rows, _ in res for r in rows], seed, method)
            tune = pd.DataFrame([t for _, t in res])
            tune.to_csv(os.path.join(WORK, "tuning", f"seed{seed}_calibrated_{method}.csv"), index=False)
            print(f"{method} seed {seed}: {time.time() - t0:.0f}s, t {tune.threshold.tolist()}, "
                  f"strength {tune.strength.tolist()}", flush=True)


def counts(method, seed, water="AW"):
    df = pd.read_csv(counts_path(seed, method))
    df = df[df.type == water].sort_values(["event", "chip"])
    return df[["tp", "fp", "fn"]].to_numpy()


def official():
    from step11_official_split import OUT, load_splits, prf
    S = load_splits()
    rows = []
    for method, (model, tag, terrain) in RUNS.items():
        if terrain == "purebroad":
            continue
        per = []
        for seed in SEEDS:
            P = np.load(os.path.join(OUT, f"probs_seed{seed}.npz"))
            tot = score_grid(model, P[f"valid_{tag}"], S["valid"], S["valid"]["dem"] if terrain else None)
            a, b = np.unravel_index(int(np.nanargmax(to_iou(tot))), tot.shape[:2])
            t, s = THRESH[a], STRENGTH[model][b]
            res = []
            for sp in ("test", "bolivia"):
                d = S[sp]
                c = np.zeros(3, dtype=np.int64)
                for i in range(len(d["chips"])):
                    v = d["valid"][i]
                    if not v.any():
                        continue
                    tree = contour_tree(d["dem"][i]) if terrain else None
                    pred = label(model, P[f"{sp}_{tag}"][i], v, t, s, tree)
                    truth = d["label"][i] == 1
                    c += ((pred & truth & v).sum(), (pred & ~truth & v).sum(), (~pred & truth & v).sum())
                res.append(prf(c))
            per.append([t, s, *res[0], *res[1]])
        m = np.mean(per, axis=0)
        rows.append({"Method": method, "Thresholds": [p[0] for p in per], "Strengths": [p[1] for p in per],
                     "Test precision": m[2], "Test recall": m[3], "Test IoU": m[5], "Bolivia IoU": m[9]})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    run_all()
    out = os.path.join(ROOT, "results", "calibrated")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    info = pd.read_csv(os.path.join(WORK, "chip_info.csv")).sort_values(["event", "chip"])
    idx = {ev: np.flatnonzero(info.event.to_numpy() == ev) for ev in EVENTS}
    rel = info.relief.to_numpy()
    rel_med = info.groupby("event").relief.median().reindex(EVENTS).to_numpy()
    names = ["M1", "M1t", "M2t", "M5t_purebroad", "M5t", "U1", "U1t", "U2t", "U5t_purebroad", "U5t"]
    C = {m: [counts(m, s) for s in SEEDS] for m in names}
    F = {m: [counts(m, s, "FW") for s in SEEDS] for m in names}

    def per_event(cs):
        return np.mean([[iou(*c[idx[ev]].sum(0)) for ev in EVENTS] for c in cs], axis=0)

    E = {m: per_event(C[m]) for m in names}
    rows = []
    for m in names:
        tp, fp, fn = (np.mean([[c[idx[ev]].sum(0)[k] for ev in EVENTS] for c in C[m]], axis=0) for k in range(3))
        rows.append({"Method": m, "Precision": (tp / (tp + fp)).mean(), "Recall": (tp / (tp + fn)).mean(),
                     "IoU AW": E[m].mean(), "IoU FW": per_event(F[m]).mean(),
                     "Seed min": min(np.mean([iou(*c[idx[ev]].sum(0)) for ev in EVENTS]) for c in C[m]),
                     "Seed max": max(np.mean([iou(*c[idx[ev]].sum(0)) for ev in EVENTS]) for c in C[m])})
    show("K1 calibrated methods mean of 11 events", pd.DataFrame(rows))

    rows = []
    for a, b in (("U5t", "U1t"), ("U2t", "U1t"), ("U5t", "U2t"), ("U5t", "U5t_purebroad"), ("U5t_purebroad", "U1t"),
                 ("M5t", "M1t"), ("M2t", "M1t"), ("M5t", "M2t"), ("M5t", "M5t_purebroad"), ("M5t_purebroad", "M1t"),
                 ("U5t", "M5t")):
        diff = E[a] - E[b]
        r = spearmanr(rel_med, diff)
        rows.append({"Comparison": f"{a} vs {b}", "Wins of 11": int((diff > 0).sum()), "Mean dIoU": diff.mean(),
                     "Wilcoxon p": wilcoxon(diff).pvalue, "Relief rho": r[0], "Relief p": r[1]})
    show("K2 paired comparisons", pd.DataFrame(rows))

    t = pd.DataFrame({"Event": EVENTS, "Median relief (m)": rel_med, **{m: E[m] for m in names}})
    t.loc[len(t)] = ["Mean of 11", np.nan, *[t[m].mean() for m in names]]
    show("K3 by event", t)

    rng = np.random.default_rng(0)
    summed = {m: sum(C[m]) for m in names}
    rows = []
    for a, b in (("U5t", "U1t"), ("U5t", "U2t"), ("U5t", "U5t_purebroad"), ("M5t", "M1t"), ("M5t", "M2t"), ("M5t", "M5t_purebroad")):
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            k = np.flatnonzero((rel >= lo) & (rel < hi))
            boots = []
            for _ in range(2000):
                ix = k[rng.integers(0, len(k), len(k))]
                boots.append(iou(*summed[a][ix].sum(0)) - iou(*summed[b][ix].sum(0)))
            rows.append({"Comparison": f"{a} - {b}", "Relief (m)": f"{lo:g}-{hi:g}", "Chips": len(k),
                         "Gain": iou(*summed[a][k].sum(0)) - iou(*summed[b][k].sum(0)),
                         "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5)})
    show("K4 gain by relief", pd.DataFrame(rows))

    tun = pd.concat([pd.read_csv(os.path.join(WORK, "tuning", f"seed{s}_calibrated_{m}.csv")) for s in SEEDS for m in RUNS])
    show("K5 chosen settings", tun.groupby("method")[["threshold", "strength"]].agg(["min", "median", "max"]).reset_index())
    show("K6 official split calibrated", official())


if __name__ == "__main__":
    main()
