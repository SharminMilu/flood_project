"""Copernicus GLO-30 elevation (or HAND) on each Sen1Floods11 chip's 10 m grid.

For every S1Hand chip, the 1-degree Cloud-Optimized GeoTIFF tiles covering it
are opened straight from the public AWS bucket (only the needed window is
read), mosaicked, and resampled bilinearly onto the chip grid.

  python get_dem.py        Copernicus GLO-30 DSM      -> data/<Event>/<Chip>_DEM.tif
  python get_dem.py hand   ASF Global 30 m HAND, derived from GLO-30 (Height
                           Above Nearest Drainage)    -> data/<Event>/<Chip>_HAND.tif
"""
import glob
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject, transform_bounds

os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PRODUCTS = {  # suffix, tile URL from the tile's base name
    "dem": ("_DEM.tif", "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{0}_DEM/{0}_DEM.tif"),
    "hand": ("_HAND.tif", "/vsicurl/https://glo-30-hand.s3.amazonaws.com/v1/2021/{0}_HAND.tif"),
}
PRODUCT = sys.argv[1] if len(sys.argv) > 1 else "dem"
SUFFIX, TILE = PRODUCTS[PRODUCT]
MARGIN = 0.003  # degrees (~300 m) so bilinear weights at the chip edge use real data


def tile_name(lat, lon):
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00"


def build(s1_path):
    out = s1_path.replace("_S1Hand.tif", SUFFIX)
    with rasterio.open(s1_path) as s1:
        crs, transform, shape = s1.crs, s1.transform, (s1.height, s1.width)
        w, s, e, n = transform_bounds(s1.crs, "EPSG:4326", *s1.bounds)
    w, s, e, n = w - MARGIN, s - MARGIN, e + MARGIN, n + MARGIN
    tiles = []
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            try:
                tiles.append(rasterio.open(TILE.format(tile_name(lat, lon))))
            except rasterio.errors.RasterioIOError:
                pass  # no tile over open sea
    if not tiles:
        return f"NO TILE {os.path.basename(s1_path)}"
    try:
        mosaic, mtransform = merge(tiles, bounds=(w, s, e, n), nodata=np.nan, dtype="float32")
        src_crs = tiles[0].crs
    finally:
        for t in tiles:
            t.close()
    dem = np.full(shape, np.nan, dtype=np.float32)
    reproject(mosaic[0], dem, src_transform=mtransform, src_crs=src_crs,
              dst_transform=transform, dst_crs=crs, resampling=Resampling.bilinear,
              src_nodata=np.nan, dst_nodata=np.nan)
    profile = dict(driver="GTiff", width=shape[1], height=shape[0], count=1, dtype="float32",
                   crs=crs, transform=transform, nodata=np.nan, compress="deflate")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(dem, 1)
    return "ok"


def safe_build(path):
    try:
        return build(path)
    except Exception as exc:  # report and keep going
        return f"FAIL {os.path.basename(path)}: {exc}"


if __name__ == "__main__":
    chips = sorted(glob.glob(os.path.join(DATA, "*", "*_S1Hand.tif")))
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(safe_build, chips))
    print(f"{sum(r == 'ok' for r in res)} of {len(chips)} {PRODUCT.upper()} files written")
    print([r for r in res if r != "ok"])
