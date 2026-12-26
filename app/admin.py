# admin.py -- local-only admin GUI for the NISAR pipeline.
#
# Routes under /admin change the AOI at runtime without hand-editing .env.
# Guard: only connections from loopback or the docker bridge gateway are
# served (an SSH port-forward through the docker host arrives as the
# gateway address); requests from any other network source get 403,
# including reverse proxies and anything exposing the port externally.
# The check uses the socket source address, never forwarded headers, so
# there is no password to leak and nothing to brute force.
import json
import os
import shutil
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

import gunw_ingest
import ingest

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
ADMIN_CFG_PATH = DATA_DIR / "admin_config.json"

def _bridge_gateway():
    # default-route gateway as seen from inside the container
    try:
        with open("/proc/net/route") as fh:
            next(fh)
            for line in fh:
                parts = line.split()
                if parts[1] == "00000000":
                    gw = parts[2]
                    return ".".join(str(int(gw[i:i+2], 16)) for i in (6, 4, 2, 0))
    except Exception:
        pass
    return None

_ALLOWED_HOSTS = {"127.0.0.1", "::1"}
_gw = _bridge_gateway()
if _gw:
    _ALLOWED_HOSTS.add(_gw)

def _local_guard(request: Request):
    host = request.client.host if request.client else None
    if host not in _ALLOWED_HOSTS:
        raise HTTPException(status_code=403, detail="admin is local-only")

router = APIRouter(prefix="/admin", dependencies=[Depends(_local_guard)])

def _parse_bbox(values: list[float]) -> tuple[float, float, float, float]:
    if len(values) != 4:
        raise HTTPException(status_code=400, detail="bbox needs exactly 4 numbers: west, south, east, north")
    w, s, e, n = values
    if not (-180 <= w < 180) or not (-180 <= e < 180):
        raise HTTPException(status_code=400, detail="longitudes must be in [-180, 180)")
    if not (-90 <= s < 90) or not (-90 <= n < 90):
        raise HTTPException(status_code=400, detail="latitudes must be in [-90, 90)")
    if w >= e or s >= n:
        raise HTTPException(status_code=400, detail="bbox is empty: need west < east and south < north")
    return w, s, e, n

def _current_bbox() -> list[float]:
    if ADMIN_CFG_PATH.exists():
        try:
            return json.loads(ADMIN_CFG_PATH.read_text())["aoi_bbox"]
        except Exception:
            pass
    return [float(v) for v in os.environ.get("AOI_BBOX", "-76.00,3.95,-75.55,4.30").split(",")]

@router.get("/aoi")
def get_aoi():
    return {"aoi_bbox": _current_bbox(), "source": "saved" if ADMIN_CFG_PATH.exists() else "env"}

class AoiPayload(BaseModel):
    west: float
    south: float
    east: float
    north: float

@router.post("/aoi")
def set_aoi(payload: AoiPayload):
    w, s, e, n = _parse_bbox([payload.west, payload.south, payload.east, payload.north])
    bbox = [w, s, e, n]
    ADMIN_CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ADMIN_CFG_PATH.write_text(json.dumps({"aoi_bbox": bbox}))
    os.environ["AOI_BBOX"] = ",".join(str(v) for v in bbox)
    ingest.log(f"admin: AOI updated to {bbox}")
    return {"ok": True, "aoi_bbox": bbox, "note": "takes effect on the next ingest run"}

# Re-ingest: run now (light) or wipe state and outputs and redownload (full).
PUBLIC_DIR = DATA_DIR / "public"
from runlock import RUN_LOCK as _RUN_LOCK

def _full_wipe():
    # remove pipeline state + rendered outputs so the next run re-downloads
    # every granule against the current AOI; ingesters recreate what they need
    shutil.rmtree(DATA_DIR / "tmp", ignore_errors=True)
    shutil.rmtree(PUBLIC_DIR / "cogs", ignore_errors=True)
    shutil.rmtree(PUBLIC_DIR / "pngs", ignore_errors=True)
    shutil.rmtree(PUBLIC_DIR / "gunw", ignore_errors=True)
    for path in (DATA_DIR / "state.json", DATA_DIR / "gunw_state.json",
                 PUBLIC_DIR / "manifest.json", PUBLIC_DIR / "gunw_manifest.json"):
        try:
            path.unlink()
        except FileNotFoundError:
            pass

@router.post("/reingest")
def reingest(full: bool = False):
    if not _RUN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="an ingest run is already active")
    def _worker():
        try:
            if full:
                _full_wipe()
                ingest.log("admin: full re-ingest started (state and outputs wiped)")
            else:
                ingest.log("admin: light ingest run started")
            ingest.run_once(DATA_DIR)
            gunw_ingest.run_gunw_once(DATA_DIR)
            ingest.log("admin: re-ingest finished")
        except Exception:
            import traceback
            (DATA_DIR / "last_admin_traceback.txt").write_text(traceback.format_exc())
            ingest.log("admin: re-ingest failed; scheduler keeps running; see last_admin_traceback.txt")
        finally:
            _RUN_LOCK.release()
    threading.Thread(target=_worker, daemon=True).start()
    return {"ok": True, "mode": "full" if full else "light", "note": "run started in the background"}

PAGE_PATH = Path(__file__).parent / "admin_page.html"

@router.get("/")
def admin_page():
    if not PAGE_PATH.exists():
        raise HTTPException(status_code=500, detail="admin page missing from build")
    return HTMLResponse(PAGE_PATH.read_text())
