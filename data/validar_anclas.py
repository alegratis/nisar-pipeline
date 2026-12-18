#!/usr/bin/env python3
"""Validacion de zonas de control (anclas) contra el stack GUNW.
Por cada par y cada zona: pixeles utiles, coherencia media, desplazamiento
medio y dispersion. Al final, consistencia entre anclas por par."""
import glob
import json
import os

import numpy as np
import rasterio
from rasterio.features import geometry_mask

GEOJSON = "/data/zonas_control.geojson"
DIR_COGS = "/data/public/gunw/cogs"

COH_MIN = 0.3   # pixel valido (mismo umbral del pipeline)
COH_ANCLA = 0.5 # minimo exigido a una ancla
PIX_MIN = 10    # pixeles utiles minimos por zona

with open(GEOJSON) as f:
    gj = json.load(f)
zonas = {ft["properties"]["name"]: ft["geometry"] for ft in gj["features"]}
print(f"[ini] {len(zonas)} zonas de control cargadas")

cogs_disp = sorted(p for p in glob.glob(os.path.join(DIR_COGS, "*.tif"))
                   if not p.endswith("_coh.tif"))
print(f"[ini] {len(cogs_disp)} pares de desplazamiento")

# acumuladores para el resumen final
acum = {z: {"coh": [], "disp": [], "npix": [], "desvios": []} for z in zonas}

for path in cogs_disp:
    coh_path = path.replace(".tif", "_coh.tif")
    if not os.path.exists(coh_path):
        print(f"[warn] sin coherencia para {os.path.basename(path)}")
        continue
    with rasterio.open(path) as src_d, rasterio.open(coh_path) as src_c:
        disp = src_d.read(1).astype("float64")
        coh = src_c.read(1).astype("float64")
        transform = src_d.transform
        nd_d = src_d.nodata
        nd_c = src_c.nodata
    ok = np.isfinite(disp) & np.isfinite(coh)
    if nd_d is not None:
        ok &= disp != nd_d
    if nd_c is not None:
        ok &= coh != nd_c
    ok &= coh >= COH_MIN

    base = os.path.basename(path).replace(".tif", "")
    medias_par = {}
    for nombre, geom in zonas.items():
        mask = geometry_mask([geom], out_shape=disp.shape,
                             transform=transform, invert=True)
        sel = mask & ok
        n = int(sel.sum())
        if n == 0:
            print(f"{base} | {nombre:<14} SIN DATOS (la zona cae fuera de este par)")
            continue
        coh_m = float(coh[sel].mean())
        disp_m = float(disp[sel].mean())
        disp_s = float(disp[sel].std())
        ancla_ok = n >= PIX_MIN and coh_m >= COH_ANCLA
        flag = "" if ancla_ok else "  <- NO califica como ancla en este par"
        print(f"{base} | {nombre:<14} n={n:6d} coh={coh_m:.3f} "
              f"disp_media={disp_m:9.4f} disp_std={disp_s:8.4f}{flag}")
        if n >= PIX_MIN:
            acum[nombre]["coh"].append(coh_m)
            acum[nombre]["disp"].append(disp_m)
            acum[nombre]["npix"].append(n)
            if ancla_ok:
                medias_par[nombre] = disp_m

    # consistencia entre anclas dentro de este par
    if len(medias_par) >= 2:
        vals = np.array(list(medias_par.values()))
        mediana = np.median(vals)
        for nombre, v in medias_par.items():
            desvio = v - mediana
            acum[nombre]["desvios"].append(abs(desvio))
            print(f"    [consistencia] {nombre}: desvio de la mediana "
                  f"entre anclas = {desvio:+9.4f}")
    print()

print("=" * 70)
print("RESUMEN POR ZONA (todos los pares con datos)")
print("=" * 70)
for nombre, a in acum.items():
    if not a["coh"]:
        print(f"{nombre:<16} SIN DATOS EN NINGUN PAR")
        continue
    coh_med = float(np.median(a["coh"]))
    npix_med = int(np.median(a["npix"]))
    desp_med = float(np.median(a["disp"]))
    if a["desvios"]:
        desv_med = float(np.median(a["desvios"]))
        desv_max = float(np.max(a["desvios"]))
    else:
        desv_med = desv_max = float("nan")
    print(f"{nombre:<16} pares={len(a['coh']):3d}  npix_med={npix_med:6d}  "
          f"coh_mediana={coh_med:.3f}")
    print(f"                 disp_mediana={desp_med:9.4f}  "
          f"desvio_entre_anclas mediana={desv_med:.4f} max={desv_max:.4f}")

print()
print("Criterio de lectura:")
print(f"- ancla solida:   coh_mediana >= {COH_ANCLA}, npix_med >= {PIX_MIN},")
print( "                  desvios pequenos y sin separacion sistematica")
print(f"- ancla decorrela: coh_mediana < {COH_ANCLA} (se descarta)")
print( "- ancla que se mueve: desvios grandes y consistentes hacia un lado")
print("[fin]")
