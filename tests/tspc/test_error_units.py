"""measure_error converts its distances with the pixel size of the reference, on whose grid they are measured."""

import numpy as np
import pytest

from valis import registration

from . import synthetic

REF_UM_PX = 0.28


def _registered(root, moving_um_px):
    src = root / "slides"
    ref_f, _ = synthetic.write_deformed_pair(src, synthetic.deformation(), um_px=(REF_UM_PX, moving_um_px))
    registrar = registration.Valis(str(src), str(root / "results"), reference_img_f=str(ref_f),
                                   align_to_reference=True, max_processed_image_dim_px=512,
                                   max_non_rigid_registration_dim_px=512)
    rigid, _, error_df = registrar.register()
    assert rigid is not None  # register() catches its own errors
    ref, moving = registrar.get_ref_slide(), registrar.get_slide("moving")
    # VALIS read the pixel sizes from the files
    assert (ref.resolution, ref.units) == (REF_UM_PX, "µm")
    assert (moving.resolution, moving.units) == (moving_um_px, "µm")
    return ref, moving, error_df.set_index("from").loc["moving"]


def _median_px(ref, moving, non_rigid):
    """Median distance between the matches after warping, in level-0 px of the reference."""
    ref_xy = ref.warp_xy(moving.xy_in_prev, pt_level=ref.processed_img_shape_rc, non_rigid=non_rigid)
    moving_xy = moving.warp_xy(moving.xy_matched_to_prev, pt_level=moving.processed_img_shape_rc, non_rigid=non_rigid)
    return np.median(np.linalg.norm(ref_xy - moving_xy, axis=1))


# The second case, equal pixel sizes, gives the same values with and without the fix. It cannot fail alone, so both
# cases are one test.
def test_distances_use_the_reference_pixel_size(tmp_path):
    for moving_um_px in (0.2298, REF_UM_PX):
        ref, moving, row = _registered(tmp_path / str(moving_um_px), moving_um_px)
        # rTRE is the px distance / the diagonal of the processed reference; the only source of the original px distance
        px = {"original": row["original_rTRE"] * np.hypot(*ref.processed_img_shape_rc),
              "rigid": _median_px(ref, moving, non_rigid=False),
              "non_rigid": _median_px(ref, moving, non_rigid=True)}
        # Tolerance: float rounding only; the two pixel sizes differ by 22 %
        expected = {f"{prefix}{k}_D": pytest.approx(v * REF_UM_PX, rel=1e-6)
                    for k, v in px.items() for prefix in ("", "mean_")}
        assert min(px.values()) > 0
        assert {k: row[k] for k in expected} == expected, f"moving slide at {moving_um_px} µm/px"
        assert (row["resolution"], row["physical_units"]) == (REF_UM_PX, "µm")
