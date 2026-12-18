"""Anchor-plane correction for GUNW displacement rasters (stage 2a/2c)."""
import json
from pathlib import Path

import numpy as np
import rasterio.features
from pyproj import Transformer


def _load_anchors(path):
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    out = []
    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        if props.get("tipo") == "ancla":
            out.append((props.get("name", "?"), feat.get("geometry")))
    return out


def _to_multipolygon(geom, fwd):
    gtype = geom.get("type")
    if gtype == "Polygon":
        polys = [geom["coordinates"]]
    elif gtype == "MultiPolygon":
        polys = geom["coordinates"]
    else:
        return None
    out = []
    for poly in polys:
        rings = []
        for ring in poly:
            lons = [pt[0] for pt in ring]
            lats = [pt[1] for pt in ring]
            xs, ys = fwd.transform(lons, lats)
            rings.append([[float(x), float(y)] for x, y in zip(xs, ys)])
        out.append(rings)
    return {"type": "MultiPolygon", "coordinates": out}


def anchor_plane(disp, transform, src_crs, geojson_path="/data/zonas_control.geojson", min_pix=10):
    """Fit a plane through the median displacement of each anchor polygon and subtract it."""
    anchors = _load_anchors(geojson_path)
    info = {"anchor_mode": "none", "anchors": []}
    if not anchors:
        return disp, info
    fwd = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
    h, w = disp.shape
    pts = []
    for name, geom in anchors:
        tgeom = _to_multipolygon(geom, fwd)
        row = {"name": name, "n": 0}
        if tgeom is None:
            info["anchors"].append(row)
            continue
        mask = rasterio.features.geometry_mask([tgeom], out_shape=(h, w), transform=transform, invert=True, all_touched=False)
        fv = disp[mask]
        fv = fv[np.isfinite(fv)]
        row["n"] = int(fv.size)
        if fv.size >= min_pix:
            rows, cols = np.where(mask & np.isfinite(disp))
            xs_, ys_ = transform * (cols + 0.5, rows + 0.5)
            x = float(np.mean(xs_))
            y = float(np.mean(ys_))
            med = float(np.median(fv))
            row["med"] = round(med, 2)
            pts.append((x, y, med))
        info["anchors"].append(row)
    if len(pts) >= 3:
        A = np.array([[1.0, p[0], p[1]] for p in pts])
        z = np.array([p[2] for p in pts])
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        rows_all, cols_all = np.indices(disp.shape)
        xs_, ys_ = transform * (cols_all + 0.5, rows_all + 0.5)
        plane = coef[0] + coef[1] * xs_ + coef[2] * ys_
        out = np.where(np.isfinite(disp), disp - plane, np.nan).astype(np.float32)
        worst = float(np.max(np.abs(A @ coef - z)))
        info.update({"anchor_mode": "plane", "plane": [round(float(c), 6) for c in coef], "residual_max_cm": round(worst, 3)})
        return out, info
    if pts:
        med = float(np.median([p[2] for p in pts]))
        out = np.where(np.isfinite(disp), disp - med, np.nan).astype(np.float32)
        info.update({"anchor_mode": "constant", "offset_cm": round(med, 2)})
        return out, info
    info["anchor_mode"] = "none"
    return disp, info
