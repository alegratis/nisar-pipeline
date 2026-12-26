import io
import json
import os
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import gunw_ingest
import ingest
import render
import runlock

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
PUBLIC_DIR = DATA_DIR / "public"
MANIFEST_PATH = PUBLIC_DIR / "manifest.json"
STATE_PATH = DATA_DIR / "state.json"


def _next_slot_epoch():
    slots = [s.strip() for s in os.environ.get("INGEST_SLOTS_UTC", "00:00,12:00").split(",") if s.strip()]
    now = time.time()
    today = now - (now % 86400)
    epochs = []
    for s in slots:
        hh, mm = (int(v) for v in s.split(":"))
        epochs.append(today + hh * 3600 + mm * 60)
    for e in sorted(epochs):
        if e > now:
            return e
    return min(epochs) + 86400


def _fmt_utc(ts):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts))


def _sleep_until(ts):
    while True:
        remaining = ts - time.time()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 300))


def scheduler_loop():
    time.sleep(5)  # let uvicorn finish booting first
    if os.environ.get("RUN_INGEST_ON_STARTUP", "true") == "false":
        nxt = _next_slot_epoch()
        ingest.log(f"startup run skipped (RUN_INGEST_ON_STARTUP=false); next run at {_fmt_utc(nxt)} UTC")
        _sleep_until(nxt)
    while True:
        if not runlock.RUN_LOCK.acquire(blocking=False):
            ingest.log("scheduler: a run is already active, skipping this slot")
        else:
            try:
                ingest.log("scheduler waking: starting ingest run")
                try:
                    ingest.run_once(DATA_DIR)
                except Exception:
                    ingest.log("INGEST RUN FAILED AT TOP LEVEL, continuing anyway")
                    (DATA_DIR / "last_traceback.txt").write_text(traceback.format_exc())
                try:
                    gunw_ingest.run_gunw_once(DATA_DIR)
                except Exception:
                    ingest.log("GUNW INGEST RUN FAILED AT TOP LEVEL, continuing anyway")
                    (DATA_DIR / "last_gunw_traceback.txt").write_text(traceback.format_exc())
            finally:
                runlock.RUN_LOCK.release()
        nxt = _next_slot_epoch()
        ingest.log(f"scheduler: run finished, next run at {_fmt_utc(nxt)} UTC")
        _sleep_until(nxt)

@asynccontextmanager
async def lifespan(app: FastAPI):
    ingest.log("app starting; ingest scheduler thread launching")
    threading.Thread(target=scheduler_loop, daemon=True).start()
    yield
    ingest.log("app shutting down")

app = FastAPI(title="NISAR pipeline", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"])

# Static tier: COGs and PNGs are served from here, so they can also be
# mounted directly by any static file server.
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/tiles", StaticFiles(directory=str(PUBLIC_DIR)), name="tiles")

def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {"scenes": []}

def _scene_by_id(scene_id: str) -> dict:
    for sc in _load_manifest()["scenes"]:
        if sc["id"] == scene_id:
            return sc
    raise HTTPException(status_code=404, detail=f"unknown scene id: {scene_id}")

def _cog_path_for(scene: dict) -> Path:
    # manifest stores URLs like /tiles/cogs/<file>.tif; mount maps /tiles -> PUBLIC_DIR
    rel = scene["cog"].removeprefix("/tiles/")
    return PUBLIC_DIR / rel

def _parse_bbox(raw: str) -> tuple[float, float, float, float]:
    try:
        w, s, e, n = (float(v) for v in raw.split(","))
    except ValueError:
        raise HTTPException(status_code=400, detail="bbox must be west,south,east,north decimals")
    if w >= e or s >= n:
        raise HTTPException(status_code=400, detail="bbox is empty: west<east and south<north required")
    return w, s, e, n

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/status")
def status():
    if STATE_PATH.exists():
        return JSONResponse(content=json.loads(STATE_PATH.read_text()))
    return {"status": "no state yet, first run pending"}

@app.get("/manifest")
def manifest():
    if MANIFEST_PATH.exists():
        return FileResponse(MANIFEST_PATH, media_type="application/json")
    return JSONResponse(content={"scenes": []}, status_code=200)

# ---------------------------------------------------------------------------
# Scene catalog: the list of ingested scenes with dates, extents and
# pre-rendered whole-frame URLs. Sort newest first, which is what a
# consumer wants.
# ---------------------------------------------------------------------------
@app.get("/scenes")
def scenes():
    scn = sorted(_load_manifest()["scenes"], key=lambda s: s["date"], reverse=True)
    return {"count": len(scn), "scenes": scn}

# ---------------------------------------------------------------------------
# Dynamic portion endpoint. GUI translates a user's drawn box into
# ?bbox=w,s,e,n and gets back a quantile-styled PNG of just that window,
# cropped from the stored COG (windowed read, milliseconds, tiny memory).
# With Cache-Control so repeat views of a popular vereda come from the
# CDN edge, not from the box.
# ---------------------------------------------------------------------------
@app.get("/scene/{scene_id}/crop")
def scene_crop(
    scene_id: str,
    bbox: str = Query(..., description="west,south,east,north decimal degrees"),
    width: int = Query(1024, ge=256, le=2048, description="output image width in px"),
    classes: int = Query(8, ge=3, le=16),
    trim: float = Query(0.02, ge=0.0, le=0.25),
):
    scene = _scene_by_id(scene_id)
    w, s, e, n = _parse_bbox(bbox)
    cog = _cog_path_for(scene)
    if not cog.exists():
        raise HTTPException(status_code=410, detail=f"COG missing on disk: {cog.name}")

    with rasterio.open(cog) as ds:
        sb = ds.bounds
        # clip request to scene extent; if there is no overlap at all, 404
        cw, ce = max(w, sb.left), min(e, sb.right)
        cs, cn = max(s, sb.bottom), min(n, sb.top)
        if cw >= ce or cs >= cn:
            raise HTTPException(status_code=404, detail="bbox does not intersect this scene")
        window = from_bounds(cw, cs, ce, cn, transform=ds.transform)
        # scale the read so we never decompress more pixels than we ship
        src_h = max(int(window.height), 1)
        src_w = max(int(window.width), 1)
        out_w = min(width, src_w)
        out_h = max(int(round(out_w * src_h / src_w)), 1)
        arr = ds.read(1, window=window, out_shape=(out_h, out_w)).astype(np.float32)

    if not np.isfinite(arr).any():
        return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})
    rgba = render.quantile_rgba(arr, classes=classes, trim=trim)
    buf = io.BytesIO()
    profile = dict(driver="PNG", width=out_w, height=out_h, count=4, dtype="uint8")
    with rasterio.open(buf, "w", **profile) as out:
        for i in range(4):
            out.write(rgba[:, :, i], i + 1)
    png_bytes = buf.getvalue()

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )

# ---------------------------------------------------------------------------
# GUNW (displacement pairs) catalog and renderer. Manifest/state live in
# separate files written by gunw_ingest.run_gunw_once; scenes are PAIRS with
# reference/secondary dates, not single acquisitions.
# ---------------------------------------------------------------------------
GUNW_MANIFEST_PATH = PUBLIC_DIR / "gunw_manifest.json"

def _load_gunw_manifest() -> dict:
    if GUNW_MANIFEST_PATH.exists():
        return json.loads(GUNW_MANIFEST_PATH.read_text())
    return {"pairs": []}

def _gunw_pair_by_id(pair_id: str) -> dict:
    for pr in _load_gunw_manifest()["pairs"]:
        if pr["id"] == pair_id:
            return pr
    raise HTTPException(status_code=404, detail=f"unknown pair id: {pair_id}")

def _gunw_cog_path_for(pair: dict) -> Path:
    rel = pair["cog"].removeprefix("/tiles/")
    return PUBLIC_DIR / rel

@app.get("/gunw/scenes")
def gunw_scenes():
    prs = sorted(_load_gunw_manifest()["pairs"],
                 key=lambda s: s["secondary_date"], reverse=True)
    return {"count": len(prs), "pairs": prs}

@app.get("/gunw/scene/{pair_id}/crop")
def gunw_scene_crop(
    pair_id: str,
    bbox: str = Query(..., description="west,south,east,north decimal degrees"),
    width: int = Query(1024, ge=256, le=2048, description="output image width in px"),
    classes: int = Query(8, ge=3, le=16),
    trim: float = Query(0.02, ge=0.0, le=0.25),
):
    pair = _gunw_pair_by_id(pair_id)
    return _render_gunw_crop(_gunw_cog_path_for(pair), bbox, width, classes, trim)


def _render_gunw_crop(cog, bbox, width, classes, trim):
    w, s_, e, n = _parse_bbox(bbox)
    if not cog.exists():
        raise HTTPException(status_code=410, detail=f"COG missing on disk: {cog.name}")

    with rasterio.open(cog) as ds:
        sb = ds.bounds
        cw, ce = max(w, sb.left), min(e, sb.right)
        cs, cn = max(s_, sb.bottom), min(n, sb.top)
        if cw >= ce or cs >= cn:
            raise HTTPException(status_code=404, detail="bbox does not intersect this product")
        window = from_bounds(cw, cs, ce, cn, transform=ds.transform)
        src_h = max(int(window.height), 1)
        src_w = max(int(window.width), 1)
        out_w = min(width, src_w)
        out_h = max(int(round(out_w * src_h / src_w)), 1)
        arr = ds.read(1, window=window, out_shape=(out_h, out_w)).astype(np.float32)

    if not np.isfinite(arr).any():
        return Response(status_code=204, headers={"Cache-Control": "public, max-age=3600"})
    rgba, _ = gunw_ingest._disp_rgba(arr, classes=classes, trim=trim)
    buf = io.BytesIO()
    profile = dict(driver="PNG", width=out_w, height=out_h, count=4, dtype="uint8")
    with rasterio.open(buf, "w", **profile) as out:
        for i in range(4):
            out.write(rgba[:, :, i], i + 1)
    png_bytes = buf.getvalue()

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


GUNW_CHAIN_MANIFEST_PATH = PUBLIC_DIR / "gunw_chain_manifest.json"


def _load_gunw_chain_manifest() -> dict:
    if GUNW_CHAIN_MANIFEST_PATH.exists():
        return json.loads(GUNW_CHAIN_MANIFEST_PATH.read_text())
    return {"chains": []}


def _gunw_chain_path_for(entry: dict) -> Path:
    rel = entry["cog"].removeprefix("/tiles/")
    return PUBLIC_DIR / rel


@app.get("/gunw/chains")
def gunw_chains(chain: str = Query(None, description="filter by chain tag, e.g. A4_4000_1038")):
    entries = _load_gunw_chain_manifest()["chains"]
    if chain:
        entries = [e for e in entries if e["chain"] == chain]
    tags: dict = {}
    for e in entries:
        t = tags.setdefault(e["chain"], {"chain": e["chain"], "dates": 0, "ff": [],
                                         "first": e["date"], "last": e["date"]})
        t["dates"] += 1
        if "finite_frac" in e:
            t["ff"].append(e["finite_frac"])
        t["first"] = min(t["first"], e["date"])
        t["last"] = max(t["last"], e["date"])
    summary = []
    for t in sorted(tags.values(), key=lambda x: x["chain"]):
        ff = t.pop("ff")
        mean = round(sum(ff) / len(ff), 4) if ff else None
        t["finite_frac_mean"] = mean
        t["usable"] = bool(mean is not None and mean >= 0.5)
        summary.append(t)
    return {"count": len(entries), "chains": summary, "entries": entries}


@app.get("/gunw/chain/{chain_tag}/crop")
def gunw_chain_crop(
    chain_tag: str,
    date: str = Query(..., description="secondary date YYYY-MM-DD of the chained product"),
    bbox: str = Query(..., description="west,south,east,north decimal degrees"),
    width: int = Query(1024, ge=256, le=2048, description="output image width in px"),
    classes: int = Query(8, ge=3, le=16),
    trim: float = Query(0.02, ge=0.0, le=0.25),
):
    entries = [e for e in _load_gunw_chain_manifest()["chains"]
               if e["chain"] == chain_tag and e["date"] == date]
    if not entries:
        raise HTTPException(status_code=404, detail=f"unknown chain/date: {chain_tag} {date}")
    return _render_gunw_crop(_gunw_chain_path_for(entries[0]), bbox, width, classes, trim)

# --- admin GUI wiring -------------------------------------------------------
# Register the local-only admin router, then restore a saved AOI (written by
# POST /admin/aoi) into the environment before the scheduler thread starts,
# so an override survives container restarts.
from admin import ADMIN_CFG_PATH, router as admin_router
app.include_router(admin_router)
if ADMIN_CFG_PATH.exists():
    try:
        saved = json.loads(ADMIN_CFG_PATH.read_text())["aoi_bbox"]
        os.environ["AOI_BBOX"] = ",".join(str(v) for v in saved)
        ingest.log(f"admin: restored saved AOI {saved} from {ADMIN_CFG_PATH}")
    except Exception:
        ingest.log("admin: saved AOI config unreadable, falling back to env")
