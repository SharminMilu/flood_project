"""Confusion counts per chip and the summaries reported after each step.

Only the water class is scored. Two pixel sets:
  AW  all water: every valid pixel
  FW  flood water: valid pixels that are not JRC permanent water
An event's IoU pools the counts of all its chips; the headline number is the
mean of the 11 event IoUs (each held-out event weighs the same).
"""
import os

import numpy as np
import pandas as pd

from .data import EVENTS, WORK

TYPES = ("AW", "FW")


def chip_rows(method, event, d, i, pred, seed, param=np.nan):
    truth = d["label"][i] == 1
    masks = {"AW": d["valid"][i], "FW": d["valid"][i] & ~d["perm"][i]}
    rows = []
    for t, m in masks.items():
        rows.append(dict(seed=seed, method=method, event=event, chip=d["chips"][i], type=t,
                         tp=int((pred & truth & m).sum()), fp=int((pred & ~truth & m).sum()),
                         fn=int((~pred & truth & m).sum()), param=param))
    return rows


def counts_path(seed, method):
    return os.path.join(WORK, "counts", f"seed{seed}", f"{method}.csv")


def save_counts(rows, seed, method):
    path = counts_path(seed, method)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_counts(seed, methods):
    return pd.concat([pd.read_csv(counts_path(seed, m)) for m in methods], ignore_index=True)


def iou(tp, fp, fn):
    s = tp + fp + fn
    return tp / s if s else np.nan


def event_table(df, water="AW"):
    """Pooled IoU per held-out event (rows) and method (columns)."""
    g = df[df.type == water].groupby(["event", "method"])[["tp", "fp", "fn"]].sum()
    t = g.apply(lambda r: iou(r.tp, r.fp, r.fn), axis=1).unstack("method")
    return t.reindex(EVENTS)


def report(df, methods):
    pd.set_option("display.width", 200)
    for water in TYPES:
        t = event_table(df, water)[methods]
        t.loc["Mean of 11"] = t.mean()
        print(f"\nIoU per held-out event, {water} (pooled over the event's pixels)")
        print(t.round(3).to_string())
    pc = df[df.type == "AW"].copy()
    pc["iou"] = [iou(a, b, c) for a, b, c in zip(pc.tp, pc.fp, pc.fn)]
    print("\nPer-chip mean IoU, AW (mean over events of each event's chip mean):",
          {m: round(pc[pc.method == m].groupby("event").iou.mean().mean(), 3) for m in methods})
