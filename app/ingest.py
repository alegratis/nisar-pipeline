import hashlib
import json
import os
import shutil
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import earthaccess
import h5py
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject
from pyproj import Transformer

import render

def log(msg: str):
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}", flush=True)

class Cfg:
    def __init__(self):
        self.short_name = os.environ.get("EARTHDATA_SHORT_NAME", "NISAR_L2_GCOV_V1")
        self.bbox = tuple(float(v) for v in os.environ["AOI_BBOX"].split(",")) \
            if "AOI_BBOX" in os.environ else (-76.00, 3.95, -75.55, 4.30)
        self.lookback_days = int(os.environ.get("LOOKBACK_DAYS", "90"))
        self.strategy = os.environ.get("STREAM_STRATEGY", "stream")
        self.data_path = os.environ.get(
            "H5_DATA_PATH", "/science/LSAR/GCOV/grids/frequencyA/HHHH"
        )
        self.xpath = os.environ.get(
            "H5_XPATH", "/science/LSAR/GCOV/grids/frequencyA/xCoordinates"
        )
        self.ypath = os.environ.get(
            "H5_YPATH", "/science/LSAR/GCOV/grids/frequencyA/yCoordinates"
        )
        self.classes = int(os.environ.get("QUANTILE_CLASSES", "8"))
        self.trim = float(os.environ.get("TRIM_PERCENTILE", "0.02"))
        self.filter_nonpos = os.environ.get("FILTER_NONPOSITIVE", "false") == "true"

    @property
    def proj_path(self) -> str:
        parent = self.data_path.rsplit("/", 1)[0]
        return os.environ.get("H5_PROJ_PATH", parent + "/projection")

    def dump(self) -> str:
        return (
            f"short_name={self.short_name} bbox={self.bbox} "
            f"strategy={self.strategy} classes={self.classes} trim={self.trim}"
        )

def _atomic_json(path: Path, payload: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)

def _load_json(path: Path, default: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return default

def _read_window(h5file, cfg: Cfg):
    """Locate the AOI window in the granule's native projection.

    NISAR GCOV rasters are geocoded to a UTM grid (meters), so the degree
    bbox is transformed into the granule's EPSG before indexing. Rows and
    columns are normalized to ascending coordinate order.
    """
    w, s, e, n = cfg.bbox
    epsg = int(h5file[cfg.proj_path][()])
    src_crs = f"EPSG:{epsg}"
    log(f"    granule projection: {src_crs}")
    fwd = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
    wl, sl = fwd.transform(w, s)
    el, nl = fwd.transform(e, n)
    xmin, xmax = min(wl, el), max(wl, el)
    ymin, ymax = min(sl, nl), max(sl, nl)

    log(f"    reading coordinates from {cfg.xpath} / {cfg.ypath}")
    xs = np.asarray(h5file[cfg.xpath][()], dtype=np.float64)
    ys = np.asarray(h5file[cfg.ypath][()], dtype=np.float64)
    if xs.ndim != 1 or ys.ndim != 1:
        raise ValueError(f"unexpected coordinate shapes x={xs.shape} y={ys.shape}")

    ix = np.where((xs >= xmin) & (xs <= xmax))[0]
    iy = np.where((ys >= ymin) & (ys <= ymax))[0]
    if ix.size == 0 or iy.size == 0:
        raise ValueError("AOI does not intersect this granule's footprint")
    ix_lo, ix_hi = ix.min(), ix.max() + 1
    iy_lo, iy_hi = iy.min(), iy.max() + 1
    log(f"    window: x[{ix_lo}:{ix_hi}] y[{iy_lo}:{iy_hi}] "
        f"({ix_hi - ix_lo} x {iy_hi - iy_lo} px)")

    arr = np.asarray(h5file[cfg.data_path][iy_lo:iy_hi, ix_lo:ix_hi])
    if np.iscomplexobj(arr):
        log("    complex dataset detected, taking magnitude")
        arr = np.abs(arr)
    arr = arr.astype(np.float32)
    arr = np.where(np.isfinite(arr), arr, np.nan)

    # normalize axes to ascending coordinates
    xs_win = xs[ix_lo:ix_hi]
    ys_win = ys[iy_lo:iy_hi]
    if xs_win[0] > xs_win[-1]:
        xs_win = xs_win[::-1]
        arr = arr[:, ::-1]
    if ys_win[0] > ys_win[-1]:
        ys_win = ys_win[::-1]
        arr = arr[::-1, :]
    dx = float(np.mean(np.diff(xs_win))) if xs_win.size > 1 else 1.0
    dy = float(np.mean(np.diff(ys_win))) if ys_win.size > 1 else 1.0

    transform = Affine(dx, 0.0, float(xs_win[0]), 0.0, dy, float(ys_win[0]))
    native_bounds = (float(xs_win[0]), float(ys_win[0]),
                     float(xs_win[-1] + dx), float(ys_win[-1] + dy))
    return arr, transform, src_crs, native_bounds

def _write_native(path: Path, arr: np.ndarray, transform, crs: str) -> None:
    h, w = arr.shape
    profile = dict(
        driver="GTiff", width=w, height=h, count=1, dtype="float32",
        crs=crs, transform=transform, nodata=float("nan"),
        compress="deflate",
    )
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(arr, 1)

def _warp_to_4326(src_path: Path, dst_path: Path):
    """Reproject the native-grid raster to EPSG:4326 and write the COG."""
    with rasterio.open(src_path) as src:
        T, w, h = calculate_default_transform(
            src.crs, "EPSG:4326", src.width, src.height, *src.bounds
        )
        arr = np.full((h, w), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1), destination=arr,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=T, dst_crs="EPSG:4326",
            src_nodata=float("nan"), dst_nodata=float("nan"),
        )
    profile = dict(
        driver="GTiff", width=w, height=h, count=1, dtype="float32",
        crs="EPSG:4326", transform=T, nodata=float("nan"),
        tiled=True, blockxsize=512, blockysize=512, compress="deflate",
    )
    with rasterio.open(dst_path, "w", **profile) as ds:
        ds.write(arr, 1)
        ds.build_overviews([2, 4, 8, 16])
    left, top = T.c, T.f
    right = left + T.a * w
    bottom = top + T.e * h
    return arr, (left, bottom, right, top)

def _write_png(path: Path, arr: np.ndarray, cfg: Cfg, bounds) -> dict:
    rgba = render.quantile_rgba(arr, cfg.classes, cfg.trim, cfg.filter_nonpos)
    h, w = arr.shape
    transform = Affine((bounds[2] - bounds[0]) / w, 0.0, bounds[0], 0.0, (bounds[1] - bounds[3]) / h, bounds[3])
    profile = dict(
        driver="PNG", width=w, height=h, count=4, dtype="uint8",
        crs=None, transform=transform,
    )
    with rasterio.open(path, "w", **profile) as ds:
        for i in range(4):
            ds.write(rgba[:, :, i], i + 1)
    valid = arr[np.isfinite(arr)]
    return {
        "min": float(np.nanmin(valid)),
        "max": float(np.nanmax(valid)),
        "median": float(np.nanmedian(valid)),
    }

def _process_granule(g, cfg: Cfg, dirs: dict) -> dict:
    ur = g["umm"]["GranuleUR"]
    date = g["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"][:10]
    log(f"  -> processing {ur} ({date})")
    tmp_dir = dirs["tmp"] / ur
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_cleanup = None

    try:
        if cfg.strategy == "download":
            log("    strategy=download, fetching full granule (large!)")
            paths = earthaccess.download([g], str(tmp_dir))
            h5file = h5py.File(paths[0], "r")
            local_cleanup = lambda: shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            log("    strategy=stream, range-requesting only needed bytes")
            fobjs = earthaccess.open([g])
            h5file = h5py.File(fobjs[0], "r")

        with h5file:
            arr, transform, crs, native_bounds = _read_window(h5file, cfg)

        native_tmp = tmp_dir / "native.tif"
        _write_native(native_tmp, arr, transform, crs)

        stem = f"{date}_{hashlib.md5(ur.encode()).hexdigest()[:8]}"
        cog_path = dirs["cogs"] / f"{stem}.tif"
        png_path = dirs["pngs"] / f"{stem}.png"
        log(f"    warping to EPSG:4326, writing COG {cog_path.name} and PNG {png_path.name}")
        arr4326, bounds = _warp_to_4326(native_tmp, cog_path)
        native_tmp.unlink(missing_ok=True)
        stats = _write_png(png_path, arr4326, cfg, bounds)

        frows, fcols = np.where(np.isfinite(arr4326))
        if frows.size:
            h4, w4 = arr4326.shape
            T = Affine((bounds[2] - bounds[0]) / w4, 0.0, bounds[0], 0.0,
                       (bounds[1] - bounds[3]) / h4, bounds[3])
            tl = T * (fcols.min(), frows.min())
            br = T * (fcols.max() + 1, frows.max() + 1)
            cov = [round(tl[0], 6), round(br[1], 6), round(br[0], 6), round(tl[1], 6)]
        else:
            cov = None
        return {
            "id": ur,
            "date": date,
            "bounds": [round(b, 6) for b in bounds],
            "coverage_bounds": cov,
            "cog": f"/tiles/cogs/{cog_path.name}",
            "png": f"/tiles/pngs/{png_path.name}",
            "stats": {k: round(v, 4) for k, v in stats.items()},
        }
    finally:
        if local_cleanup:
            local_cleanup()

def run_once(data_dir: Path):
    cfg = Cfg()
    log("=== INGEST RUN STARTING ===")
    log(f"config: {cfg.dump()}")

    state = _load_json(data_dir / "state.json", {"processed": [], "runs": 0})
    manifest = _load_json(data_dir / "public" / "manifest.json", {"scenes": []})
    known = {sc["id"] for sc in manifest["scenes"]}
    processed = set(state["processed"])

    dirs = {
        "public": data_dir / "public",
        "cogs": data_dir / "public" / "cogs",
        "pngs": data_dir / "public" / "pngs",
        "tmp": data_dir / "tmp",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    log("[1/4] logging in to Earthdata (netrc)")
    earthaccess.login()
    log("[1/4] login ok")

    since = (datetime.now(timezone.utc) - timedelta(days=cfg.lookback_days)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    log(f"[2/4] searching {cfg.short_name} since {since} over bbox {cfg.bbox}")
    results = earthaccess.search_data(
        short_name=cfg.short_name,
        bounding_box=cfg.bbox,
        temporal=(since, None),
    )
    log(f"[2/4] search returned {len(results)} granules")
    if not results:
        log("WARNING: 0 results. Most likely EARTHDATA_SHORT_NAME is wrong for "
            "this product generation; check https://cmr.earthdata.nasa.gov/search "
            "for the collection's short name and fix .env")

    todo = [g for g in results if g["umm"]["GranuleUR"] not in processed]
    log(f"[3/4] {len(todo)} new granules to process "
        f"({len(results) - len(todo)} already done)")

    new_scenes, errors = [], []
    for g in todo:
        try:
            new_scenes.append(_process_granule(g, cfg, dirs))
            processed.add(g["umm"]["GranuleUR"])
        except Exception:
            errors.append(g["umm"]["GranuleUR"])
            log(f"  !! granule failed, continuing:")
            for line in traceback.format_exc().splitlines():
                log(f"     {line}")

    if new_scenes:
        manifest["scenes"] = sorted(
            manifest["scenes"] + new_scenes, key=lambda s: s["date"]
        )
        manifest["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _atomic_json(dirs["public"] / "manifest.json", manifest)
        log(f"[4/4] manifest updated with {len(new_scenes)} new scene(s), "
            f"total {len(manifest['scenes'])}")

    state["processed"] = sorted(processed)
    state["runs"] += 1
    state["last_run"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state["last_ok"] = len(errors) == 0
    state["last_error"] = f"failed granules: {errors}" if errors else None
    state["scene_count"] = len(manifest["scenes"])
    _atomic_json(data_dir / "state.json", state)
    log("=== INGEST RUN DONE ===")
