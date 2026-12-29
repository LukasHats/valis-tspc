"""Non-square grey slides with known smooth deformations, tissue away from the image origin; multi-channel OME-TIFFs."""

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


def tissue_image(d=None):
    """The tissue in [0, 1], deformed by `d`."""
    tissue = np.zeros(SHAPE_RC)
    x, y = TISSUE_XY
    tissue[y : y + TISSUE_SIZE, x : x + TISSUE_SIZE] = _tissue(TISSUE_SIZE, centre=TISSUE_SIZE // 2)
    if d is None:
        return tissue
    yy, xx = np.mgrid[: SHAPE_RC[0], : SHAPE_RC[1]].astype(float)
    return map_coordinates(tissue, [yy + d[1], xx + d[0]], order=1, mode="constant")


def write_deformed(dst: Path, slides) -> list[Path]:
    """Grey `<name>.ome.tif` per item of slides, {name: (deformation or None, pixel size in µm)}, all of one tissue."""
    dst.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (d, um) in slides.items():
        img = tissue_image(d)
        paths.append(dst / f"{name}.ome.tif")
        size = {f"PhysicalSize{axis}{k}": v for axis in "XY" for k, v in (("", um), ("Unit", "µm"))}
        tifffile.imwrite(paths[-1], (img * 255).astype(np.uint8), metadata={"axes": "YX", **size})
    return paths


def write_deformed_pair(dst: Path, d, um_px=(1.0, 1.0)) -> tuple[Path, Path]:
    """Grey `ref.ome.tif` and `moving.ome.tif`, the moving slide deformed by `d`; um_px: their pixel sizes."""
    return tuple(write_deformed(dst, {"ref": (None, um_px[0]), "moving": (d, um_px[1])}))


def tiff_data(pages, files=None):
    """OME-XML that puts channel i on page pages[i]. files: per channel (UUID, name) of the file with this page, or None."""
    files = [None] * len(pages) if files is None else files
    uuids = ["" if f is None else f'<UUID FileName="{f[1]}">{f[0]}</UUID>' for f in files]
    return "".join(f'<TiffData IFD="{page}" FirstC="{c}" PlaneCount="1">{uuid}</TiffData>'
                   for c, (page, uuid) in enumerate(zip(pages, uuids)))


def ome_xml(shape_rc, names, planes=None, size_z=1, size_t=1, um_xy=(0.5, 0.5), dtype="uint16", n_images=1, uuid=None) -> str:
    """names: one per channel, None for a channel without a name. planes: the elements that say which page holds which
    channel, by default one TiffData per channel, page i = channel i. uuid: that of the file."""
    rows, cols = shape_rc
    planes = tiff_data(range(len(names))) if planes is None else planes
    channels = "".join(f'<Channel ID="Channel:0:{i}" SamplesPerPixel="1"' + (f' Name="{n}"' if n is not None else "") + "/>"
                       for i, n in enumerate(names))
    images = "".join(
        f'<Image ID="Image:{i}"><Pixels ID="Pixels:{i}" DimensionOrder="XYZCT" Type="{dtype}" SizeX="{cols}" SizeY="{rows}" '
        f'SizeZ="{size_z}" SizeC="{len(names)}" SizeT="{size_t}" PhysicalSizeX="{um_xy[0]}" PhysicalSizeXUnit="µm" '
        f'PhysicalSizeY="{um_xy[1]}" PhysicalSizeYUnit="µm">{channels}{planes}</Pixels></Image>' for i in range(n_images))
    return ('<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"'
            + (f' UUID="{uuid}"' if uuid is not None else "") + f">{images}</OME>")


def pyramid_level(img, level):
    """What write_pages stores for this level: every 2 ** level-th px."""
    return img[..., :: 2**level, :: 2**level]


def write_pages(f: Path, pages, xml, n_levels=3) -> Path:
    """Tiled TIFF with one page per image of `pages`, its lower pyramid levels in SubIFDs, and `xml` as description."""
    f.parent.mkdir(parents=True, exist_ok=True)
    options = {"photometric": "minisblack", "tile": (64, 64), "metadata": None}
    with tifffile.TiffWriter(f, ome=False) as tif:
        for i, page in enumerate(pages):
            tif.write(page, subifds=n_levels - 1, description=xml.encode() if i == 0 else None, **options)
            for level in range(1, n_levels):
                tif.write(pyramid_level(page, level), subfiletype=1, **options)
    return f
