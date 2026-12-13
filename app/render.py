import numpy as np

# Diverging ColorBrewer "RdBu" 9-class ramp: red = positive displacement,
# blue = negative. Matches the centimeter-scale reading you do in QGIS.
_RDBU_STOPS = np.array(
    [
        [178, 24, 43],
        [214, 96, 77],
        [244, 165, 130],
        [253, 219, 199],
        [247, 247, 247],
        [209, 229, 240],
        [146, 197, 222],
        [67, 147, 195],
        [33, 102, 172],
    ],
    dtype=np.uint8,
)

def _lut(classes: int) -> np.ndarray:
    """Class index -> RGB, by linear interpolation over the ramp."""
    x_old = np.linspace(0.0, 1.0, len(_RDBU_STOPS))
    x_new = np.linspace(0.0, 1.0, classes)
    return np.stack(
        [np.interp(x_new, x_old, _RDBU_STOPS[:, c]) for c in range(3)],
        axis=1,
    ).astype(np.uint8)

def quantile_rgba(
    data: np.ndarray,
    classes: int = 8,
    trim: float = 0.02,
    filter_nonpositive: bool = False,
) -> np.ndarray:
    """Quantile-stretch a 2D float array into an (H, W, 4) uint8 RGBA image.

    NaN pixels become fully transparent. The trim percentile removes the
    noise tails (your QGIS 'filter' equivalent) before the quantile breaks
    are computed.
    """
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError("no valid pixels in window; check H5 paths / AOI overlap")
    if filter_nonpositive:
        finite = finite[finite > 0]
        if finite.size == 0:
            raise ValueError("all pixels filtered out by FILTER_NONPOSITIVE")
    lo, hi = np.quantile(finite, [trim, 1.0 - trim])
    trimmed = finite[(finite >= lo) & (finite <= hi)]
    breaks = np.quantile(trimmed, np.linspace(0.0, 1.0, classes + 1))
    class_idx = np.clip(np.digitize(data, breaks[1:-1]), 0, classes - 1)
    rgb = _lut(classes)[class_idx]
    alpha = np.where(np.isfinite(data) & (data >= lo) & (data <= hi), 255, 0)
    out = np.dstack([rgb, alpha.astype(np.uint8)[..., None]]).astype(np.uint8)
    return out
