"""Step 11 - the dataset's published split, for comparison with other papers.

Sen1Floods11 ships a hand-labelled split: train 252, valid 89, test 90 chips,
drawn from the same 10 events, and Bolivia (15 chips) as an unseen event. Every
classifier trains on train only, each spatial strength is chosen on valid only
(pooled IoU), and test and Bolivia are scored once. Unlike leave-one-event-out,
the test chips share floods with the training chips.
Writes work/official/ and results/official/.

Usage: python step11_official_split.py [seeds...]   (default 0 1 2)
"""
import csv
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from floodmap.classify import fit, predict
from floodmap.data import DATA, EVENTS, ROOT, WORK, load_all, load_hand
from floodmap.metrics import chip_rows, iou
from floodmap.spatial import contour_tree, hmct, mrf_icm
from floodmap.tuning import GRIDS
from step6_baselines import HAND_MAX, otsu_threshold

SPLITS = {"train": "flood_train_data", "valid": "flood_valid_data", "test": "flood_test_data",
          "bolivia": "flood_bolivia_data"}
OUT = os.path.join(WORK, "official")
ORDER = ["OTSU", "M1", "M2", "M2+HAND", "M3", "M4", "M5", "U1", "U2", "U5"]
SPATIAL = {"M2": ("mrf", "radar"), "M4": ("mrf", "elev"), "M5": ("hmct", "radar"),
           "U2": ("mrf", "unet"), "U5": ("hmct", "unet")}
BINS = [0, 5, 15, 50, np.inf]


def load_splits():
    data = load_all()
    for ev in EVENTS:
        data[ev]["hand"] = load_hand(ev)
    where = {c: (ev, i) for ev in EVENTS for i, c in enumerate(data[ev]["chips"])}
    out, seen = {}, set()
    for name, f in SPLITS.items():
        with open(os.path.join(DATA, "splits", f + ".csv")) as fh:
            chips = [r[0].replace("_S1Hand.tif", "") for r in csv.reader(fh) if r]
        assert not seen & set(chips), "splits overlap"
        seen |= set(chips)
        keys = ("chips", "vv", "vh", "label", "perm", "dem", "valid", "hrel", "relief", "hand")
        out[name] = {k: np.stack([data[where[c][0]][k][where[c][1]] for c in chips]) for k in keys}
        out[name]["event"] = np.array([where[c][0] for c in chips])
    assert len(seen) == len(where), "split does not cover all chips"
    return out


def classifiers(S, seed):
    path = os.path.join(OUT, f"probs_seed{seed}.npz")
    if os.path.exists(path):
        return np.load(path)
    from floodmap.unet import predict as u_predict, train as u_train
    res = {}
    for tag, elev in (("radar", False), ("elev", True)):
        clf, n = fit(S, ["train"], elev, seed)
        print(f"{tag}: {n} training pixels", flush=True)
        for sp in ("valid", "test", "bolivia"):
            res[f"{sp}_{tag}"] = predict(clf, S[sp], elev)
    t0 = time.time()
    model, norm = u_train(S, ["train"], seed, log=lambda s: print(s, flush=True))
    print(f"U-Net: {time.time() - t0:.0f}s", flush=True)
    for sp in ("valid", "test", "bolivia"):
        res[f"{sp}_unet"] = u_predict(model, norm, S[sp])
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **res)
    return np.load(path)


def label(model, p, v, param, tree):
    return mrf_icm(p, v, param) if model == "mrf" else hmct(p, v, tree, param)


def tune(model, p, d, trees):
    grid = GRIDS[model]
    tot = np.zeros((len(grid), 3), dtype=np.int64)
    for i in range(len(d["chips"])):
        v = d["valid"][i]
        if not v.any():
            continue
        truth = d["label"][i] == 1
        for k, param in enumerate(grid):
            pred = label(model, p[i], v, param, trees[i] if trees else None)
            tot[k] += ((pred & truth & v).sum(), (pred & ~truth & v).sum(), (~pred & truth & v).sum())
    scores = [iou(*t) for t in tot]
    return grid[int(np.argmax(scores))], scores  # first maximum: smallest strength on ties


def run_seed(S, seed):
    path = os.path.join(OUT, "counts", f"seed{seed}.csv")
    if os.path.exists(path):
        return
    P = classifiers(S, seed)
    trees = {sp: [contour_tree(x) for x in S[sp]["dem"]] for sp in ("valid", "test", "bolivia")}
    chosen = {}
    for m, (model, tag) in SPATIAL.items():
        t = trees["valid"] if model == "hmct" else None
        chosen[m], scores = tune(model, P[f"valid_{tag}"], S["valid"], t)
        print(f"{m}: chosen {chosen[m]:g}, valid IoU {np.round(scores, 3).tolist()}", flush=True)
    rows = []
    for sp in ("test", "bolivia"):
        d = S[sp]
        for i in range(len(d["chips"])):
            v = d["valid"][i]
            otsu = v & (d["vh"][i] < otsu_threshold(d["vh"][i][v])) if v.any() else np.zeros_like(v)
            preds = {"OTSU": otsu}
            for m, tag in (("M1", "radar"), ("M3", "elev"), ("U1", "unet")):
                preds[m] = v & (np.nan_to_num(P[f"{sp}_{tag}"][i], nan=0.0) >= 0.5)
            for m, (model, tag) in SPATIAL.items():
                t = trees[sp][i] if model == "hmct" else None
                preds[m] = label(model, P[f"{sp}_{tag}"][i], v, chosen[m], t)
            preds["M2+HAND"] = preds["M2"] & (d["hand"][i] <= HAND_MAX)
            for m, pred in preds.items():
                for r in chip_rows(m, d["event"][i], d, i, pred, seed, chosen.get(m, np.nan)):
                    rows.append({**r, "split": sp, "relief": d["relief"][i]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def prf(c):
    tp, fp, fn = c
    return tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def analyse(seeds):
    out = os.path.join(ROOT, "results", "official")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    df = pd.concat([pd.read_csv(os.path.join(OUT, "counts", f"seed{s}.csv")) for s in seeds])
    CNT = ["tp", "fp", "fn"]
    rows = []
    for sp in ("test", "bolivia"):
        for m in ORDER:
            for w in ("AW", "FW"):
                x = df[(df.split == sp) & (df.method == m) & (df.type == w)]
                per = np.array([prf(g[CNT].sum().to_numpy()) for _, g in x.groupby("seed")])
                ci = x.assign(i=[iou(*r) for r in x[CNT].to_numpy()]).groupby("seed").i.mean()
                rows.append({"Split": sp, "Method": m, "Water": w, "Precision": per[:, 0].mean(),
                             "Recall": per[:, 1].mean(), "F1": per[:, 2].mean(), "IoU pooled": per[:, 3].mean(),
                             "IoU seed min": per[:, 3].min(), "IoU seed max": per[:, 3].max(),
                             "IoU mean of chips": ci.mean()})
    show("O1 all methods official split", pd.DataFrame(rows))

    x = df[(df.type == "AW") & (df.split == "test")]
    chips = x[x.method == "M1"].groupby("chip").relief.first()
    summed = {m: x[x.method == m].groupby("chip")[CNT].sum().reindex(chips.index).to_numpy() for m in ORDER}
    evs = x[x.method == "M1"].groupby("chip").event.first().reindex(chips.index).to_numpy()
    tests = sorted(set(evs))
    rng = np.random.default_rng(0)
    rows = []
    for a, b in (("M5", "M2"), ("U5", "U2"), ("M5", "M2+HAND"), ("M2", "M1"), ("U2", "U1"), ("U1", "M1")):
        gain = iou(*summed[a].sum(0)) - iou(*summed[b].sum(0))
        boots = []
        for _ in range(2000):
            ix = rng.integers(0, len(chips), len(chips))
            boots.append(iou(*summed[a][ix].sum(0)) - iou(*summed[b][ix].sum(0)))
        ev = np.array([iou(*summed[a][evs == e].sum(0)) - iou(*summed[b][evs == e].sum(0)) for e in tests])
        rows.append({"Comparison": f"{a} vs {b}", "Gain pooled": gain, "CI low": np.percentile(boots, 2.5),
                     "CI high": np.percentile(boots, 97.5), "Event wins": f"{(ev > 0).sum()}/{len(tests)}",
                     "Mean event gain": np.nanmean(ev), "Wilcoxon p": wilcoxon(ev).pvalue})
    show("O2 paired comparisons test split", pd.DataFrame(rows))

    rows = []
    rel = chips.to_numpy()
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        k = np.flatnonzero((rel >= lo) & (rel < hi))
        rows.append({"Relief (m)": f"{lo:g}-{hi:g}", "Chips": len(k),
                     **{f"{a} - {b}": iou(*summed[a][k].sum(0)) - iou(*summed[b][k].sum(0))
                        for a, b in (("M5", "M2"), ("U5", "U2"))}})
    show("O3 gain by relief test split", pd.DataFrame(rows))
    t = df[(df.method.isin(SPATIAL)) & (df.type == "AW")].groupby(["seed", "method"]).param.first().unstack("method")
    show("O4 chosen strength per seed", t.reset_index())


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    S = load_splits()
    print({k: len(v["chips"]) for k, v in S.items()}, flush=True)
    for s in seeds:
        run_seed(S, s)
    analyse(seeds)
