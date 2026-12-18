import json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

DATA = Path("/data")
COGS = DATA / "public/gunw/cogs"
OUT = DATA / "public/gunw/chains"
OUT.mkdir(parents=True, exist_ok=True)
man = json.loads((DATA / "public/gunw_manifest.json").read_text())
pairs = man["pairs"]

def chain_key(p):
    m = re.search(r"_GUNW_\d+_\d+_[AD]_\d+_\d+_(\d{4})_SH_", p["id"])
    t = re.search(r"SH_\d{8}T(\d{6})_", p["id"])
    return (p["pass_direction"], p["frame"], m.group(1) if m else "?", t.group(1)[:4] if t else "?")

grid = None
for p in pairs:
    with rasterio.open(COGS / Path(p["cog"]).name) as ds:
        if ds.shape == (760, 492):
            grid = {"shape": ds.shape, "transform": ds.transform, "crs": ds.crs}
            break
print("grid", grid["shape"], grid["transform"])

groups = defaultdict(list)
for p in pairs:
    groups[chain_key(p)].append(p)

profile = {"driver": "GTiff", "height": grid["shape"][0], "width": grid["shape"][1], "count": 1, "dtype": "float32", "crs": grid["crs"], "transform": grid["transform"], "nodata": np.nan, "tiled": True, "compress": "deflate", "predictor": 3}

def warp(path):
    with rasterio.open(path) as ds:
        dst = np.full(grid["shape"], np.nan, dtype=np.float32)
        reproject(source=ds.read(1), destination=dst, src_transform=ds.transform, src_crs=ds.crs, dst_transform=grid["transform"], dst_crs=grid["crs"], src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return dst

entries = []
for k in sorted(groups):
    seq = sorted(groups[k], key=lambda p: p["reference_date"])
    acc = np.zeros(grid["shape"], dtype=np.float64)
    cnt = np.zeros(grid["shape"], dtype=np.int32)
    days = 0
    tag = f"{k[0][:1]}{k[1]}_{k[2]}_{k[3]}"
    for p in seq:
        w = warp(str(COGS / Path(p["cog"]).name))
        ok = np.isfinite(w)
        acc[ok] += w[ok]
        cnt[ok] += 1
        days += int(p["baseline_days"])
        out = np.where(cnt > 0, acc, np.nan).astype(np.float32)
        name = f"{tag}_{p['secondary_date']}.tif"
        with rasterio.open(OUT / name, "w", **profile) as dst:
            dst.write(out, 1)
        entries.append({"chain": tag, "date": p["secondary_date"], "reference": p["reference_date"], "baseline_total_days": days, "finite_frac": round(float(np.isfinite(out).mean()), 4), "max_stack": int(cnt.max()), "cog": f"/tiles/gunw/chains/{name}"})
        print(tag, p["secondary_date"], "dias acumulados", days)

(DATA / "public/gunw_chain_manifest.json").write_text(json.dumps({"chains": entries, "updated": man.get("updated")}, indent=1))
print("CHAIN DONE", len(entries))
