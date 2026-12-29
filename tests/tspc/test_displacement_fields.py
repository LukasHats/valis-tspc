"""Displacement fields kept in memory are read back on the full grid once, not embedded twice."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from valis import registration

from . import synthetic


@pytest.mark.parametrize("name", ["bk_dxdy", "fwd_dxdy"])
@pytest.mark.parametrize(("grid_rc", "box_xywh"), [
    ((60, 90), (20, 10, 40, 30)),
    ((90, 60), (20, 10, 30, 40)),
    ((60, 60), (20, 0, 30, 60)),  # square grid, box of full height: rows alone cannot tell cropped from full
])
def test_stored_field_is_read_on_the_full_grid(grid_rc, box_xywh, name):
    val_obj = object.__new__(registration.Valis)
    val_obj._full_displacement_shape_rc = np.array(grid_rc)
    val_obj._non_rigid_bbox = list(box_xywh)
    slide = object.__new__(registration.Slide)
    slide.val_obj, slide.stored_dxdy = val_obj, False
    full = np.random.default_rng(0).random((2, *grid_rc))
    x, y, w, h = box_xywh
    cropped = full[:, y : y + h, x : x + w]
    embedded = np.zeros_like(full)
    embedded[:, y : y + h, x : x + w] = cropped

    setattr(slide, name, full)
    read_full = getattr(slide, name)
    setattr(slide, name, cropped)
    read_cropped = getattr(slide, name)

    wrong = [stored for stored, read, expected in (("full", read_full, full), ("cropped", read_cropped, embedded))
             if not np.array_equal(read, expected)]
    assert not wrong, f"wrong {name} for fields stored {wrong}"


@pytest.fixture(scope="module")
def micro_registered(tmp_path_factory):
    """(registrar, true deformation) after register() and register_micro() in memory."""
    src = tmp_path_factory.mktemp("deformed_pair")
    d = synthetic.deformation()
    ref_f, _ = synthetic.write_deformed_pair(src, d)
    # Smaller than the slides, so that register_micro has a larger grid left to work on
    registrar = registration.Valis(str(src), str(tmp_path_factory.mktemp("micro")), reference_img_f=str(ref_f),
                                   align_to_reference=True, max_processed_image_dim_px=512,
                                   max_non_rigid_registration_dim_px=256)
    rigid, _, _ = registrar.register()
    assert rigid is not None  # register() catches its own errors
    registrar.register_micro(max_non_rigid_registration_dim_px=512, reference_img_f=str(ref_f),
                             align_to_reference=True)

    # The situation the bug needs: fields in memory, non-square grid, box away from the origin
    rows, cols = registrar._full_displacement_shape_rc
    assert rows != cols
    assert min(registrar._non_rigid_bbox[:2]) > 0
    assert not any(s.stored_dxdy for s in registrar.slide_dict.values())
    return registrar, d


def test_micro_fields_are_read_as_stored(micro_registered):
    registrar, _ = micro_registered
    moving = [s for s in registrar.slide_dict.values() if s is not registrar.get_ref_slide()]
    assert moving
    for slide in moving:
        assert np.any(slide._bk_dxdy_np != 0)
        assert np.array_equal(slide.bk_dxdy, slide._bk_dxdy_np), slide.name
        assert np.array_equal(slide.fwd_dxdy, slide._fwd_dxdy_np), slide.name


def test_points_follow_the_true_deformation_after_micro(micro_registered):
    registrar, d = micro_registered
    ref, slide = registrar.get_ref_slide(), registrar.get_slide("moving")

    def true_d(xy):
        return np.column_stack([map_coordinates(c, xy[:, ::-1].T, order=1, mode="nearest") for c in d])

    # Moving-slide points in the central tissue, where the lobed blob has no gaps, and their places in the reference
    centre = np.array(synthetic.TISSUE_XY) + synthetic.TISSUE_SIZE / 2
    xy = centre + np.stack(np.meshgrid(*[np.arange(-80, 81, 20.0)] * 2), axis=-1).reshape(-1, 2)
    # Tolerance: 1 px of the processed image (here 1.07 slide px), the grid on which VALIS finds its rigid matches.
    # The assertion below it makes sure that a field read at the wrong offset would be off by several times that.
    tolerance = max(slide.slide_shape_rc) / max(slide.processed_img_shape_rc)
    offset = np.array(registrar._non_rigid_bbox[:2])
    assert np.median(np.linalg.norm(true_d(xy) - true_d(xy - offset), axis=1)) > 3 * tolerance

    error = np.linalg.norm(slide.warp_xy(xy) - ref.warp_xy(xy + true_d(xy)), axis=1)
    assert np.median(error) <= tolerance
