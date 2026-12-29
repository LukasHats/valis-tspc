"""Non-square grey slide pair with a known smooth deformation; tissue away from the image origin."""

from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates

from ..histo.synthetic import _tissue

SHAPE_RC = (800, 1100)
TISSUE_SIZE = 600
TISSUE_XY = (330, 120)  # upper left corner of the tissue square in the slide


def deformation(amplitude=16.0, sigma=60, seed=1):
    """(2, rows, cols) dx, dy in px, at most `amplitude`: the moving slide shows at p what the reference shows at p + d."""
    rng = np.random.default_rng(seed)
    d = np.array([gaussian_filter(rng.standard_normal(SHAPE_RC), sigma) for _ in range(2)])
    return d * amplitude / np.abs(d).max()


def write_deformed_pair(dst: Path, d, um_px=(1.0, 1.0)) -> tuple[Path, Path]:
    """Grey `ref.ome.tif` and `moving.ome.tif`, the moving slide deformed by `d`; um_px: their pixel sizes."""
    dst.mkdir(parents=True, exist_ok=True)
    ref = np.zeros(SHAPE_RC)
    x, y = TISSUE_XY
    ref[y : y + TISSUE_SIZE, x : x + TISSUE_SIZE] = _tissue(TISSUE_SIZE, centre=TISSUE_SIZE // 2)
    yy, xx = np.mgrid[: SHAPE_RC[0], : SHAPE_RC[1]].astype(float)
    moving = map_coordinates(ref, [yy + d[1], xx + d[0]], order=1, mode="constant")
    paths = []
    for name, img, um in zip(("ref", "moving"), (ref, moving), um_px):
        paths.append(dst / f"{name}.ome.tif")
        size = {f"PhysicalSize{axis}{k}": v for axis in "XY" for k, v in (("", um), ("Unit", "µm"))}
        tifffile.imwrite(paths[-1], (img * 255).astype(np.uint8), metadata={"axes": "YX", **size})
    return tuple(paths)
