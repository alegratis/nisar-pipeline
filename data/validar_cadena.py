import json
import numpy as np
import rasterio
from rasterio.features import geometry_mask

MAN = '/data/public/gunw_chain_manifest.json'
GJ = '/data/zonas_control.geojson'

man = json.load(open(MAN))
gj = json.load(open(GJ))
anclas = [f['geometry'] for f in gj['features']
          if f['properties'].get('tipo') == 'ancla']

entries = man['chains']
by_chain = {}
for e in entries:
    by_chain.setdefault(e['chain'], []).append(e)

for chain, items in by_chain.items():
    items.sort(key=lambda e: e['date'])
    print(f'=== {chain} ({len(items)} fechas)')
    for e in items:
        path = '/data' + e['cog'].replace('/tiles/gunw/chains', '/public/gunw/chains')
        with rasterio.open(path) as src:
            a = src.read(1).astype('float32')
            tr = src.transform
            crs = src.crs
        ok = np.isfinite(a)
        med_all = float(np.nanmedian(a)) if ok.any() else float('nan')
        meds = []
        for g in anclas:
            m = geometry_mask([g], out_shape=a.shape, transform=tr, invert=True) & ok
            meds.append(float(np.nanmedian(a[m])) if m.any() else float('nan'))
        print(f"{e['date']} +{e['baseline_total_days']:3d}d "
              f"fin={ok.mean():.2f} med={med_all:7.2f} "
              f"anclas=" + ' '.join(f'{v:6.2f}' for v in meds))
