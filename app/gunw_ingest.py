"""GUNW ingest: displacement pairs over the AOI. See ingest.py for GCOV."""

import hashlib
import json
import os
import re
import shutil
import traceback
import time
from datetime import datetime, timezone
from pathlib import Path

import earthaccess
import h5py
import numpy as np
import rasterio
from rasterio.transform import Affine
from pyproj import Transformer

from ingest import log, _atomic_json, _load_json, _write_native, _warp_to_4326
from anchors import anchor_plane

_C = 299792458.0
_FREQ_A = "/science/LSAR/GUNW/grids/frequencyA"
_IDENT = "/science/LSAR/identification"
_BASELINE = "/science/LSAR/GUNW/metadata/orbit/temporalBaseline"

_UR_PAIR_RE = re.compile(r"SH_(\d{8})T\d{6}_\d{8}T\d{6}_(\d{8})")


class GunwCfg:
    def __init__(self):
        self.products = [
            p.strip() for p in os.environ.get(
                "GUNW_PRODUCTS",
                "NISAR_L2_GUNW_PROVISIONAL_V1,NISAR_L2_GUNW_V1",
            ).split(",") if p.strip()
        ]
        self.bbox = tuple(float(v) for v in os.environ["AOI_BBOX"].split(",")) \
            if "AOI_BBOX" in os.environ else (-76.00, 3.95, -75.55, 4.30)
        self.since = os.environ.get("GUNW_SINCE", "2026-06-01")
        self.min_coh = float(os.environ.get("GUNW_MIN_COHERENCE", "0.3"))
        self.base = os.environ.get(
            "GUNW_H5_BASE",
            "/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram",
        )
        self.pol = os.environ.get("GUNW_POL", "HH")
        self.classes = int(os.environ.get("GUNW_CLASSES", "8"))
        self.trim = float(os.environ.get("GUNW_TRIM", "0.02"))
        self.event_date = os.environ.get("GUNW_EVENT_DATE", "2026-08-10")

    def dump(self) -> str:
        return (
            f"products={self.products} since={self.since} bbox={self.bbox} "
            f"min_coh={self.min_coh} pol={self.pol} classes={self.classes} "
            f"event_date={self.event_date}"
        )

def _pair_key_from_ur(ur: str):
    """Identity of the underlying interferometric pair for dedupe.

    Keyed on (reference date, secondary date, frame, resolution variant) so
    duplicate resolution variants are skipped, while genuinely different
    frames remain distinct. Returns None if the ID does not parse.
    """
    toks = ur.split("_")
    frame = toks[7] if len(toks) > 9 else "?"
    res = toks[9] if len(toks) > 9 else "?"
    m = _UR_PAIR_RE.search(ur)
    if not m:
        return None
    return f"{m.group(1)}|{m.group(2)}|{frame}|{res}"


_DIVERGING_STOPS = np.array([
    (0.792157, 0.000000, 0.125490),
    (0.956863, 0.647059, 0.509804),
    (0.968627, 0.968627, 0.968627),
    (0.572549, 0.772549, 0.870588),
    (0.019608, 0.443137, 0.690196),
])

def _disp_rgba(arr: np.ndarray, classes: int, trim: float):
    """Symmetric diverging render centered on zero displacement.

    NaN and masked pixels are fully transparent. Returns (rgba, abs_max)
    where abs_max is the symmetric clamp used for the color scale.
    """
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(arr)
    if not valid.any():
        return rgba, 0.0
    mag = np.abs(arr[valid])
    vmax = max(float(np.percentile(mag, 100.0 * (1.0 - trim))), 1e-6)
    pos = np.linspace(0.0, 1.0, len(_DIVERGING_STOPS))
    t = np.linspace(0.0, 1.0, classes)
    lut = np.stack(
        [np.interp(t, pos, _DIVERGING_STOPS[:, ch]) for ch in range(3)],
        axis=1,
    )
    lut = np.round(lut * 255.0).astype(np.uint8)
    norm = np.clip((arr + vmax) / (2.0 * vmax), 0.0, 1.0)
    idx = np.clip((norm * classes).astype(np.int32), 0, classes - 1)
    rgba[valid, :3] = lut[idx[valid]]
    rgba[valid, 3] = 255
    return rgba, vmax

def _write_png(path: Path, rgba: np.ndarray, bounds) -> None:
    h, w = rgba.shape[:2]
    transform = Affine(
        (bounds[2] - bounds[0]) / w, 0.0, bounds[0],
        0.0, (bounds[1] - bounds[3]) / h, bounds[3],
    )
    profile = dict(
        driver="PNG", width=w, height=h, count=4, dtype="uint8",
        crs=None, transform=transform,
    )
    with rasterio.open(path, "w", **profile) as ds:
        for i in range(4):
            ds.write(rgba[:, :, i], i + 1)

def _process_gunw(g, cfg: GunwCfg, dirs: dict) -> dict:
    ur = g["umm"]["GranuleUR"]
    log(f"  -> processing {ur}")
    fobjs = earthaccess.open([g])
    h5file = h5py.File(fobjs[0], "r")

    with h5file:
        base, pol = cfg.base, cfg.pol
        epsg = int(h5file[f"{base}/projection"][()])
        src_crs = f"EPSG:{epsg}"
        xs = np.asarray(h5file[f"{base}/xCoordinates"][()], dtype=np.float64)
        ys = np.asarray(h5file[f"{base}/yCoordinates"][()], dtype=np.float64)
        w, s, e, n = cfg.bbox
        fwd = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
        wl, sl = fwd.transform(w, s)
        el, nl = fwd.transform(e, n)
        xmin, xmax = min(wl, el), max(wl, el)
        ymin, ymax = min(sl, nl), max(sl, nl)
        ix = np.where((xs >= xmin) & (xs <= xmax))[0]
        iy = np.where((ys >= ymin) & (ys <= ymax))[0]
        if ix.size == 0 or iy.size == 0:
            raise ValueError("AOI does not intersect this pair's footprint")
        ix_lo, ix_hi = int(ix.min()), int(ix.max()) + 1
        iy_lo, iy_hi = int(iy.min()), int(iy.max()) + 1
        log(f"    window: x[{ix_lo}:{ix_hi}] y[{iy_lo}:{iy_hi}] "
            f"({ix_hi - ix_lo} x {iy_hi - iy_lo} px)")

        sub = f"{base}/{pol}"
        phase = np.asarray(
            h5file[f"{sub}/unwrappedPhase"][iy_lo:iy_hi, ix_lo:ix_hi],
            dtype=np.float32,
        )
        coh = np.asarray(
            h5file[f"{sub}/coherenceMagnitude"][iy_lo:iy_hi, ix_lo:ix_hi],
            dtype=np.float32,
        )
        invalid = np.zeros(phase.shape, dtype=bool)
        if f"{sub}/connectedComponents" in h5file:
            cc = np.asarray(
                h5file[f"{sub}/connectedComponents"][iy_lo:iy_hi, ix_lo:ix_hi],
                dtype=np.uint16,
            )
            invalid |= cc == 0
        if f"{sub}/validDataMask" in h5file:
            vdm = np.asarray(
                h5file[f"{sub}/validDataMask"][iy_lo:iy_hi, ix_lo:ix_hi],
                dtype=np.uint8,
            )
            invalid |= vdm == 0
        if f"{sub}/validDataMask" not in h5file:
            # PROVISIONAL: sin validDataMask, los ceros de relleno viajan dentro de cc==1
            invalid |= phase == 0
        phase[invalid] = np.nan
        freq = float(h5file[f"{_FREQ_A}/centerFrequency"][()])
        ref_date = h5file[f"{_IDENT}/referenceZeroDopplerStartTime"][()].decode()[:10]
        sec_date = h5file[f"{_IDENT}/secondaryZeroDopplerStartTime"][()].decode()[:10]
        baseline = int(h5file[_BASELINE][()])
        frame = int(h5file[f"{_IDENT}/frameNumber"][()])
        pass_dir = h5file[f"{_IDENT}/orbitPassDirection"][()].decode()
        look_dir = h5file[f"{_IDENT}/lookDirection"][()].decode()
        full_frame = h5file[f"{_IDENT}/isFullFrame"][()].decode() == "True"

    xs_win = xs[ix_lo:ix_hi]
    ys_win = ys[iy_lo:iy_hi]
    if xs_win[0] > xs_win[-1]:
        xs_win = xs_win[::-1]
        phase = phase[:, ::-1]
        coh = coh[:, ::-1]
    if ys_win[0] > ys_win[-1]:
        ys_win = ys_win[::-1]
        phase = phase[::-1, :]
        coh = coh[::-1, :]
    dx = float(np.mean(np.diff(xs_win))) if xs_win.size > 1 else 1.0
    dy = float(np.mean(np.diff(ys_win))) if ys_win.size > 1 else 1.0
    transform = Affine(dx, 0.0, float(xs_win[0]), 0.0, dy, float(ys_win[0]))

    lam = _C / freq
    scale = lam / (4.0 * np.pi) * 100.0
    disp = (-phase.astype(np.float64)) * scale
    keep = np.isfinite(disp) & np.isfinite(coh) & (coh >= cfg.min_coh)
    disp = np.where(keep, disp, np.nan).astype(np.float32)
    coh_out = np.where(keep, coh, np.nan).astype(np.float32)
    kept_frac = float(keep.mean())
    disp, anchor_info = anchor_plane(disp, transform, src_crs)
    log(f"    anchor {anchor_info['anchor_mode']} {anchor_info}")

    log(f"    pair {ref_date} -> {sec_date} ({baseline}d), frame {frame} "
        f"{pass_dir}/{look_dir}, full_frame={full_frame}")
    log(f"    lambda={lam:.4f} m -> {scale:.4f} cm/rad; "
        f"kept {kept_frac:.1%} of window at coh>={cfg.min_coh}")

    tmp = dirs["tmp"] / ur
    tmp.mkdir(parents=True, exist_ok=True)
    stem = f"{ref_date}_{sec_date}_{hashlib.md5(ur.encode()).hexdigest()[:8]}"

    native = tmp / "disp_native.tif"
    _write_native(native, disp, transform, src_crs)
    disp_cog = dirs["cogs"] / f"{stem}.tif"
    disp4326, bounds = _warp_to_4326(native, disp_cog)

    native = tmp / "coh_native.tif"
    _write_native(native, coh_out, transform, src_crs)
    coh_cog = dirs["cogs"] / f"{stem}_coh.tif"
    _warp_to_4326(native, coh_cog)
    shutil.rmtree(tmp, ignore_errors=True)

    rgba, vmax = _disp_rgba(disp4326, cfg.classes, cfg.trim)
    png_path = dirs["pngs"] / f"{stem}.png"
    _write_png(png_path, rgba, bounds)
    log(f"    wrote COGs {disp_cog.name} / {coh_cog.name} and PNG "
        f"{png_path.name} (render clamp +/-{vmax:.1f} cm)")

    frows, fcols = np.where(np.isfinite(disp4326))
    if frows.size:
        h4, w4 = disp4326.shape
        T = Affine((bounds[2] - bounds[0]) / w4, 0.0, bounds[0],
                   0.0, (bounds[1] - bounds[3]) / h4, bounds[3])
        tl = T * (int(fcols.min()), int(frows.min()))
        br = T * (int(fcols.max()) + 1, int(frows.max()) + 1)
        cov = [round(tl[0], 6), round(br[1], 6), round(br[0], 6), round(tl[1], 6)]
    else:
        cov = None

    finite = disp4326[np.isfinite(disp4326)]
    stats = {
        "disp_min_cm": round(float(np.min(finite)), 2),
        "disp_max_cm": round(float(np.max(finite)), 2),
        "disp_median_cm": round(float(np.median(finite)), 2),
        "coh_median": round(float(np.median(coh_out[np.isfinite(coh_out)])), 3),
        "kept_frac": round(kept_frac, 4),
    } if finite.size else {}

    try:
        fobjs[0].close()
    except Exception:
        pass
    return {
        "id": ur,
        "product_type": "gunw",
        "reference_date": ref_date,
        "secondary_date": sec_date,
        "baseline_days": baseline,
        "pass_direction": pass_dir,
        "look_direction": look_dir,
        "frame": frame,
        "full_frame": full_frame,
        "straddles_event": ref_date <= cfg.event_date <= sec_date,
        "event_date": cfg.event_date,
        "bounds": [round(b, 6) for b in bounds],
        "coverage_bounds": cov,
        "cog": f"/tiles/gunw/cogs/{disp_cog.name}",
        "coh": f"/tiles/gunw/cogs/{coh_cog.name}",
        "png": f"/tiles/gunw/pngs/{png_path.name}",
        "stats": stats,
    }

def run_gunw_once(data_dir: Path):
    cfg = GunwCfg()
    log("=== GUNW INGEST RUN STARTING ===")
    log(f"config: {cfg.dump()}")

    state = _load_json(data_dir / "gunw_state.json",
                       {"processed": [], "pair_keys": [], "runs": 0})
    manifest = _load_json(data_dir / "public" / "gunw_manifest.json",
                          {"pairs": []})
    known = {sc["id"] for sc in manifest["pairs"]}
    processed = set(state["processed"])
    pair_keys = set(state["pair_keys"])

    dirs = {
        "public": data_dir / "public",
        "cogs": data_dir / "public" / "gunw" / "cogs",
        "pngs": data_dir / "public" / "gunw" / "pngs",
        "tmp": data_dir / "tmp",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    log("[1/4] logging in to Earthdata (netrc)")
    earthaccess.login()
    log("[1/4] login ok")

    results = []
    for product in cfg.products:
        since = f"{cfg.since}T00:00:00Z"
        log(f"[2/4] searching {product} since {since} over bbox {cfg.bbox}")
        rs = earthaccess.search_data(
            short_name=product,
            bounding_box=cfg.bbox,
            temporal=(since, None),
        )
        log(f"[2/4] {product}: {len(rs)} granules")
        results.extend(rs)

    seen_ur, uniq = set(), []
    for g in results:
        ur = g["umm"]["GranuleUR"]
        if ur in seen_ur:
            continue
        seen_ur.add(ur)
        uniq.append(g)

    todo = []
    for g in uniq:
        ur = g["umm"]["GranuleUR"]
        if ur in processed or ur in known:
            continue
        pk = _pair_key_from_ur(ur)
        if pk and pk in pair_keys:
            log(f"  -- skipping {ur} (pair variant already ingested: {pk})")
            continue
        todo.append((g, pk))
    log(f"[3/4] {len(todo)} new pair product(s) to process "
        f"({len(uniq) - len(todo)} skipped or already done)")

    new_pairs, errors = [], []
    for g, pk in todo:
        try:
            for _attempt in (1, 2, 3):
                try:
                    new_pairs.append(_process_gunw(g, cfg, dirs))
                    break
                except Exception:
                    if _attempt == 3:
                        raise
                    log(f"    attempt {_attempt} failed, waiting 60s before retry")
                    time.sleep(60)
            processed.add(g["umm"]["GranuleUR"])
            if pk:
                pair_keys.add(pk)
        except Exception:
            errors.append(g["umm"]["GranuleUR"])
            log("  !! pair failed, continuing:")
            for line in traceback.format_exc().splitlines():
                log(f"     {line}")

    if new_pairs:
        manifest["pairs"] = sorted(
            manifest["pairs"] + new_pairs,
            key=lambda s: s["secondary_date"],
        )
        manifest["updated"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        _atomic_json(dirs["public"] / "gunw_manifest.json", manifest)
        log(f"[4/4] gunw manifest updated with {len(new_pairs)} new pair(s), "
            f"total {len(manifest['pairs'])}")

    state["processed"] = sorted(processed)
    state["pair_keys"] = sorted(pair_keys)
    state["runs"] += 1
    state["last_run"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state["last_ok"] = len(errors) == 0
    state["last_error"] = f"failed pairs: {errors}" if errors else None
    state["pair_count"] = len(manifest["pairs"])
    _atomic_json(data_dir / "gunw_state.json", state)
    log("=== GUNW INGEST RUN DONE ===")
