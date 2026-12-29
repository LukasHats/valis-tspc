"""measure_error converts its distances with the pixel size of the reference, on whose grid they are measured."""

import numpy as np
import pytest

from valis import registration

from . import synthetic

KINDS = ("original", "rigid", "non_rigid")
# Tolerance of all *_D comparisons: float rounding only. The pixel sizes used here differ by more than 17 %.
REL = 1e-6


def _register(root, slides, **kwargs):
    """Register synthetic slides, the first one is the reference. Returns the registrar and the rows of the others."""
    paths = synthetic.write_deformed(root / "slides", slides)
    registrar = registration.Valis(str(root / "slides"), str(root / "results"), reference_img_f=str(paths[0]),
                                   max_processed_image_dim_px=512, max_non_rigid_registration_dim_px=512, **kwargs)
    rigid, _, error_df = registrar.register()
    assert rigid is not None  # register() catches its own errors
    for name, (_, um) in slides.items():  # VALIS read the pixel sizes from the files
        slide = registrar.get_slide(name)
        assert (slide.resolution, slide.units) == (um, "µm")
    return registrar, error_df.set_index("from").loc[list(slides)[1:]]


def _register_pair(root, ref_um_px, moving_um_px):
    return _register(root, {"ref": (None, ref_um_px), "moving": (synthetic.deformation(), moving_um_px)},
                     align_to_reference=True)


def _median_px(moving, non_rigid):
    """Median distance between a slide's matches after warping, in level-0 px of the reference."""
    fixed = moving.fixed_slide
    fixed_xy = fixed.warp_xy(moving.xy_in_prev, pt_level=fixed.processed_img_shape_rc, non_rigid=non_rigid)
    moving_xy = moving.warp_xy(moving.xy_matched_to_prev, pt_level=moving.processed_img_shape_rc, non_rigid=non_rigid)
    return np.median(np.linalg.norm(fixed_xy - moving_xy, axis=1))


def _assert_px_times(um_px, registrar, rows):
    """Every *_D value is the px distance x um_px, and the rows name um_px as their resolution; mean_*_D is weighted
    by the number of matches."""
    moving = [registrar.get_slide(name) for name in rows.index]
    diagonal = np.hypot(*registrar.get_ref_slide().processed_img_shape_rc)
    # rTRE is the px distance / the diagonal of the processed reference; the only source of the original px distance
    px = {"original": rows["original_rTRE"].to_numpy(dtype=float) * diagonal,
          "rigid": np.array([_median_px(s, non_rigid=False) for s in moving]),
          "non_rigid": np.array([_median_px(s, non_rigid=True) for s in moving])}
    n_matches = [len(s.xy_in_prev) for s in moving]
    expected, got = {}, {}
    for kind in KINDS:
        assert px[kind].min() > 0
        mean = np.average(px[kind], weights=n_matches)
        for i, name in enumerate(rows.index):
            expected[f"{name} {kind}_D"] = pytest.approx(px[kind][i] * um_px, rel=REL)
            expected[f"{name} mean_{kind}_D"] = pytest.approx(mean * um_px, rel=REL)
            got.update({f"{name} {c}": rows.loc[name, c] for c in (f"{kind}_D", f"mean_{kind}_D")})
    assert got == expected
    # exact: both columns are copied from the reference slide, not computed
    assert rows["resolution"].tolist() == [um_px] * len(rows)
    assert rows["physical_units"].tolist() == ["µm"] * len(rows)


def test_pair_with_different_pixel_sizes(tmp_path):
    registrar, rows = _register_pair(tmp_path, 0.28, 0.2298)
    _assert_px_times(0.28, registrar, rows)


def test_reference_is_not_the_slide_matched_to(tmp_path):
    """Serial alignment 2_far -> 1_near -> 0_ref: 2_far is measured against 1_near, on the grid of 0_ref."""
    registrar, rows = _register(tmp_path, {"0_ref": (None, 0.5), "1_near": (synthetic.deformation(seed=1), 0.28),
                                           "2_far": (synthetic.deformation(seed=2), 0.2298)},
                                align_to_reference=False, imgs_ordered=True)
    assert registrar.get_ref_slide().name == "0_ref"
    assert registrar.get_slide("2_far").fixed_slide.name == "1_near"
    _assert_px_times(0.5, registrar, rows)


def test_equal_pixel_sizes(tmp_path):
    """Regression guard: with equal pixel sizes the moving slide's and the reference's give the same values, so by
    nature this cannot fail on the code before the fix."""
    registrar, rows = _register_pair(tmp_path, 0.28, 0.28)
    _assert_px_times(0.28, registrar, rows)


def test_rtre_does_not_depend_on_the_pixel_size(tmp_path):
    """Same pixel data with equal and with different pixel sizes. The rTRE half is a guard that also passes on the
    code before the fix; the *_D half fails there."""
    _, equal = _register_pair(tmp_path / "equal", 0.28, 0.28)
    _, different = _register_pair(tmp_path / "different", 0.5, 0.2298)
    for kind in KINDS:  # exact: the registration never uses the pixel size, so nothing may differ
        assert different[f"{kind}_rTRE"].tolist() == equal[f"{kind}_rTRE"].tolist()
    for column in [f"{prefix}{kind}_D" for kind in KINDS for prefix in ("", "mean_")]:
        assert different[column].tolist() == pytest.approx((equal[column] * (0.5 / 0.28)).tolist(), rel=REL), column
