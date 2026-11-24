"""Download the Sen1Floods11 hand-labeled chips over plain HTTP (no gsutil).

Fetches S1Hand, LabelHand and JRCWaterHand for all 446 chips from the public
bucket and stores them grouped by event: data/<Event>/<Chip>_<Layer>.tif.
The event name is the part of the chip name before the first underscore.
"""
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BUCKET = "sen1floods11"
PREFIX = "v1.1/data/flood_events/HandLabeled/{}/"
LIST = "https://storage.googleapis.com/storage/v1/b/{}/o?prefix={}&maxResults=1000&fields=items(name,size),nextPageToken{}"
GET = "https://storage.googleapis.com/{}/{}"
LAYERS = ["S1Hand", "LabelHand", "JRCWaterHand"]


def list_layer(layer):
    items, token = [], ""
    while True:
        url = LIST.format(BUCKET, PREFIX.format(layer), f"&pageToken={token}" if token else "")
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        items += [(it["name"], int(it["size"])) for it in page.get("items", [])
                  if it["name"].endswith(".tif")]
        token = page.get("nextPageToken")
        if not token:
            return items


def fetch(item):
    name, size = item
    fname = os.path.basename(name)
    out = os.path.join(DATA, fname.split("_")[0], fname)
    if os.path.exists(out) and os.path.getsize(out) == size:
        return "exists"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    err = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(GET.format(BUCKET, name), timeout=120) as r:
                data = r.read()
            if len(data) != size:
                raise IOError(f"got {len(data)} of {size} bytes")
            with open(out + ".part", "wb") as f:
                f.write(data)
            os.replace(out + ".part", out)
            return "ok"
        except Exception as e:  # retry on network errors
            err = e
    return f"FAIL {fname}: {err}"


if __name__ == "__main__":
    items = []
    for layer in LAYERS:
        found = list_layer(layer)
        print(f"{layer}: {len(found)} files, {sum(s for _, s in found) / 1e6:.0f} MB", flush=True)
        items += found
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(fetch, items))
    print({k: sum(r == k for r in res) for k in ("ok", "exists")})
    fails = [r for r in res if r.startswith("FAIL")]
    print(f"{len(fails)} failures", fails[:10])
