"""Elevation surfaces for the terrain sensitivity experiments (step 12).

  glo30           the Copernicus GLO-30 surface of the main pipeline
  fabdem          FABDEM (GLO-30 with buildings and forest removed), on each
                  chip's grid; see get_fabdem.py
  fine<s>         GLO-30 + Gaussian noise of s metres, correlated over about the
                  size of a GLO-30 pixel
  broad<s>        same, correlated over about 300-500 m
  purefine,       the same noise fields alone, with no terrain in them: a control
  purebroad       for how much of a gain does not come from elevation

The noise of a chip depends only on seed, event, chip and kind, so the fields at
different strengths are scaled copies of each other and the strengths compare
directly.
"""
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import EVENTS, WORK

SMOOTH = {"fine": 1.5, "broad": 15.0}  # filter width in 10 m pixels


def noise_field(shape, seed, event, chip, kind):
    rng = np.random.default_rng([seed, EVENTS.index(event), chip, list(SMOOTH).index(kind)])
    f = gaussian_filter(rng.standard_normal(shape), SMOOTH[kind], mode="reflect")
    return (f - f.mean()) / f.std()


def event_dem(event, d, terrain, seed):
    """Elevation of every chip of an event under a named surface."""
    if terrain == "glo30":
        return d["dem"]
    if terrain == "fabdem":
        return np.load(os.path.join(WORK, "cache", f"{event}_fabdem.npy"))
    if terrain.startswith("pure"):
        return np.stack([noise_field(x.shape, seed, event, i, terrain[4:]).astype(np.float32)
                         for i, x in enumerate(d["dem"])])
    kind, sigma = re.fullmatch(r"(fine|broad)(\d+)", terrain).groups()
    out = d["dem"].copy()
    for i in range(len(out)):
        out[i] += float(sigma) * noise_field(out[i].shape, seed, event, i, kind).astype(np.float32)
    return out
