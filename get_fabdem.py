"""FABDEM V1-2 elevation on each Sen1Floods11 chip's 10 m grid.

FABDEM (Hawker et al. 2022) is Copernicus GLO-30 with buildings and forest
height removed; licence CC BY-NC-SA 4.0. The University of Bristol serves it as
10-degree zip files of 1-degree tiles. This reads each zip's index and fetches
only the tiles covering the chips by HTTP range requests (data/fabdem/), then
resamples them bilinearly like get_dem.py -> data/<Event>/<Chip>_FABDEM.tif.

Where FABDEM has no value (no tile over open sea) the chip falls back to GLO-30,
so all methods keep the same valid pixels; the fraction is reported per event.
Writes work/cache/<Event>_fabdem.npy, chip order as load_event.

Usage: python get_fabdem.py sizes | download | build
"""
import glob
import http.client
import io
import math
import os
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject, transform_bounds

from floodmap.data import DATA, EVENTS, WORK, load_event

URL = "https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4ew3sn/{}"
STORE = os.path.join(DATA, "fabdem")
MARGIN = 0.003  # degrees, as in get_dem.py
LOW = -500.0    # below any land surface: treat as no data


def coord(lat, lon):
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"


def chip_bounds(path):
    with rasterio.open(path) as r:
        w, s, e, n = transform_bounds(r.crs, "EPSG:4326", *r.bounds)
    return w - MARGIN, s - MARGIN, e + MARGIN, n + MARGIN


def tiles_of(bounds):
    w, s, e, n = bounds
    return [(lat, lon) for lat in range(math.floor(s), math.floor(n) + 1)
            for lon in range(math.floor(w), math.floor(e) + 1)]


def tile_path(lat, lon):
    return os.path.join(STORE, f"{coord(lat, lon)}_FABDEM_V1-2.tif")


def zip_name(lat, lon):
    a, b = lat // 10 * 10, lon // 10 * 10
    return f"{coord(a, b)}-{coord(a + 10, b + 10)}_FABDEM_V1-2.zip"


def needed():
    chips = sorted(glob.glob(os.path.join(DATA, "*", "*_S1Hand.tif")))
    tiles = sorted({t for c in chips for t in tiles_of(chip_bounds(c))})
    return chips, tiles


class RemoteFile(io.RawIOBase):
    """Just enough of a seekable file over HTTP range requests to list a zip."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=120) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        data = fetch_range(self.url, self.pos, end)
        self.pos = end
        return data


def fetch_range(url, start, end, tries=30):
    """Bytes start..end-1, resuming after dropped connections."""
    out = bytearray()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + len(out)}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                assert r.status == 206, r.status
                while len(out) < end - start:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    out += chunk
            if len(out) == end - start:
                return bytes(out)
        except (OSError, http.client.HTTPException):
            time.sleep(min(10 * (k + 1), 120))
    raise IOError(f"gave up on {url} at {start + len(out)}")


def list_zip(name):
    with zipfile.ZipFile(RemoteFile(URL.format(name))) as z:
        return {os.path.basename(i.filename): i for i in z.infolist()}


def fetch_tile(job):
    """One tile out of a remote zip, without downloading the rest of the zip."""
    t, url, info = job
    out = tile_path(*t)
    head = fetch_range(url, info.header_offset, info.header_offset + 30)
    start = info.header_offset + 30 + struct.unpack("<H", head[26:28])[0] + struct.unpack("<H", head[28:30])[0]
    raw = fetch_range(url, start, start + info.compress_size)
    data = raw if info.compress_type == zipfile.ZIP_STORED else zlib.decompress(raw, -15)
    assert zlib.crc32(data) == info.CRC, f"bad checksum {out}"
    with open(out + ".part", "wb") as f:
        f.write(data)
    os.replace(out + ".part", out)
    print(f"{os.path.basename(out)}: {info.compress_size / 1e6:.0f} MB compressed", flush=True)


def download(tiles, workers=6):
    os.makedirs(STORE, exist_ok=True)
    jobs, absent = [], []
    for name in sorted({zip_name(*t) for t in tiles}):
        members = list_zip(name)
        for t in tiles:
            base = os.path.basename(tile_path(*t))
            if zip_name(*t) != name:
                continue
            if base not in members:
                absent.append(base)
            elif not os.path.exists(tile_path(*t)):
                jobs.append((t, URL.format(name), members[base]))
    print(f"{len(jobs)} tiles to fetch, {sum(j[2].compress_size for j in jobs) / 1e9:.2f} GB; "
          f"not in FABDEM (open sea): {absent}", flush=True)
    if sys.argv[1] == "download":
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch_tile, jobs))


def build_chip(s1_path):
    out = s1_path.replace("_S1Hand.tif", "_FABDEM.tif")
    bounds = chip_bounds(s1_path)
    with rasterio.open(s1_path) as s1:
        crs, transform, shape = s1.crs, s1.transform, (s1.height, s1.width)
    tiles = [rasterio.open(tile_path(*t)) for t in tiles_of(bounds) if os.path.exists(tile_path(*t))]
    dem = np.full(shape, np.nan, dtype=np.float32)
    if tiles:
        try:
            mosaic, mtransform = merge(tiles, bounds=(bounds[0], bounds[1], bounds[2], bounds[3]),
                                       nodata=np.nan, dtype="float32")
            src_crs = tiles[0].crs
        finally:
            for t in tiles:
                t.close()
        src = np.where(mosaic[0] < LOW, np.nan, mosaic[0])
        reproject(src, dem, src_transform=mtransform, src_crs=src_crs, dst_transform=transform,
                  dst_crs=crs, resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    profile = dict(driver="GTiff", width=shape[1], height=shape[0], count=1, dtype="float32",
                   crs=crs, transform=transform, nodata=np.nan, compress="deflate")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(dem, 1)


def cache_events():
    print("event, FABDEM missing % (filled from GLO-30), median |FABDEM - GLO-30| m, mean FABDEM - GLO-30 m")
    for ev in EVENTS:
        d = load_event(ev)
        stems = sorted(p[:-len("_S1Hand.tif")] for p in glob.glob(os.path.join(DATA, ev, "*_S1Hand.tif")))
        assert [os.path.basename(s) for s in stems] == list(d["chips"])
        fab = []
        for s in stems:
            with rasterio.open(s + "_FABDEM.tif") as r:
                fab.append(r.read(1))
        fab = np.stack(fab).astype(np.float32)
        v = d["valid"]
        missing = ~np.isfinite(fab) & v
        diff = (fab - d["dem"])[v & np.isfinite(fab)]
        print(f"{ev}: {100 * missing.sum() / v.sum():.2f}%, {np.median(np.abs(diff)):.2f}, {diff.mean():+.2f}", flush=True)
        np.save(os.path.join(WORK, "cache", f"{ev}_fabdem.npy"), np.where(np.isfinite(fab), fab, d["dem"]))


if __name__ == "__main__":
    what = sys.argv[1]
    chips, tiles = needed()
    print(f"{len(chips)} chips, {len(tiles)} tiles, {len({zip_name(*t) for t in tiles})} zips")
    if what in ("sizes", "download"):
        download(tiles)
    elif what == "build":
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(build_chip, chips))
        cache_events()
