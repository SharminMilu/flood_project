"""Pixel classifier shared by every method: gradient boosting on VV, VH (and,
for the elevation variant, relative elevation).

Row and column positions are never features. Training samples up to PER_CHIP
valid pixels per chip and weights the classes to equal total weight, so the
output probabilities correspond to a 50/50 class prior.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

PER_CHIP = 12_000


def features(d, i, elev, idx):
    """elev: False (radar only), True (relative elevation) or the name of
    another per-pixel terrain layer in d, e.g. "hand"."""
    cols = [d["vv"][i].ravel()[idx], d["vh"][i].ravel()[idx]]
    if elev:
        cols.append(d["hrel" if elev is True else elev][i].ravel()[idx])
    return np.column_stack(cols)


def fit(data, events, elev, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for ev in events:
        d = data[ev]
        for i in range(len(d["chips"])):
            idx = np.flatnonzero(d["valid"][i])
            if idx.size > PER_CHIP:
                idx = rng.choice(idx, PER_CHIP, replace=False)
            if idx.size:
                X.append(features(d, i, elev, idx))
                y.append(d["label"][i].ravel()[idx] == 1)
    X, y = np.concatenate(X), np.concatenate(y)
    w = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    clf = HistGradientBoostingClassifier(random_state=seed)
    clf.fit(X, y, sample_weight=w)
    return clf, len(y)


def predict(clf, d, elev):
    """Water probability for every chip of an event; NaN outside valid pixels."""
    out = np.full(d["valid"].shape, np.nan, dtype=np.float32)
    flat = out.reshape(len(out), -1)
    idx = [np.flatnonzero(v) for v in d["valid"]]
    X = [features(d, i, elev, ix) for i, ix in enumerate(idx) if ix.size]
    if not X:
        return out
    p = clf.predict_proba(np.concatenate(X))[:, 1]
    start = 0
    for i, ix in enumerate(idx):
        flat[i, ix] = p[start:start + ix.size]
        start += ix.size
    return out
