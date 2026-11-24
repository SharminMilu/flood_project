"""Sen1Floods11 hand-labelled chips with Copernicus GLO-30 elevation.

Each event is read once from data/<Event>/ and cached as work/cache/<Event>.npz.

Per chip:
  vv, vh   Sentinel-1 backscatter (dB)
  label    hand label: -1 no data, 0 dry, 1 water
  perm     JRC permanent water
  dem      GLO-30 elevation (m) on the chip's 10 m grid
  valid    labelled, with finite VV, VH and elevation; only these pixels are
           used for training, inference evidence and scoring
  hrel     elevation above the chip's 1st percentile (valid pixels only), so
           the feature transfers between events at different altitudes
  relief   P95 - P5 of elevation over valid pixels (chip-scale terrain relief)
"""
import glob
import os

import numpy as np
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
WORK = os.path.join(ROOT, "work")
EVENTS = ["Bolivia", "Ghana", "India", "Mekong", "Nigeria", "Pakistan",
          "Paraguay", "Somalia", "Spain", "Sri-Lanka", "USA"]


def _read(path, band=None):
    with rasterio.open(path) as r:
        return r.read() if band is None else r.read(band)


def load_event(event):
    cache = os.path.join(WORK, "cache", f"{event}.npz")
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    stems = sorted(p[:-len("_S1Hand.tif")]
                   for p in glob.glob(os.path.join(DATA, event, "*_S1Hand.tif")))
    s1 = np.stack([_read(s + "_S1Hand.tif") for s in stems]).astype(np.float32)
    label = np.stack([_read(s + "_LabelHand.tif", 1) for s in stems]).astype(np.int8)
    perm = np.stack([_read(s + "_JRCWaterHand.tif", 1) for s in stems]) == 1
    dem = np.stack([_read(s + "_DEM.tif", 1) for s in stems]).astype(np.float32)
    vv, vh = s1[:, 0], s1[:, 1]
    valid = (label >= 0) & np.isfinite(vv) & np.isfinite(vh) & np.isfinite(dem)
    hrel = np.full(dem.shape, np.nan, dtype=np.float32)
    relief = np.full(len(stems), np.nan)
    for i in range(len(stems)):
        if valid[i].any():
            p1, p5, p95 = np.percentile(dem[i][valid[i]], [1, 5, 95])
            hrel[i] = np.where(valid[i], dem[i] - p1, np.nan)
            relief[i] = p95 - p5
    d = dict(chips=np.array([os.path.basename(s) for s in stems]), vv=vv, vh=vh,
             label=label, perm=perm, dem=dem, valid=valid, hrel=hrel, relief=relief)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, **d)
    return d


def load_hand(event):
    """ASF GLO-30 HAND (m above nearest drainage) for every chip, chip order as load_event."""
    cache = os.path.join(WORK, "cache", f"{event}_hand.npy")
    if os.path.exists(cache):
        return np.load(cache)
    stems = sorted(p[:-len("_S1Hand.tif")]
                   for p in glob.glob(os.path.join(DATA, event, "*_S1Hand.tif")))
    hand = np.stack([_read(s + "_HAND.tif", 1) for s in stems]).astype(np.float32)
    np.save(cache, hand)
    return hand


def load_all(events=EVENTS):
    return {ev: load_event(ev) for ev in events}
