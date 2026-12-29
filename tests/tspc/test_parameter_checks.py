"""Valis(...) refuses values of our parameters with which register() would fail, or that would mean something else."""

import pickle

import numpy as np
import pytest

from valis import registration


def _valis(tmp_path, **kwargs):
    """The constructor does not open the images, so they need not exist."""
    return registration.Valis(str(tmp_path), str(tmp_path / "results"), img_list=["a.tif", "b.tif"], **kwargs)


@pytest.mark.parametrize("name", ["max_rigid_canvas_px", "rigid_denoise_weight"])
@pytest.mark.parametrize("value", [0, 0.0, -1, -0.05, float("nan"), float("-inf"), np.float64("nan"), "4096", "", True,
                                   False, [4096], np.array([1, 2])], ids=repr)
def test_not_a_positive_number(tmp_path, name, value):
    with pytest.raises(ValueError, match=f"`{name}` must be None or a positive number") as error:
        _valis(tmp_path, **{name: value})
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("name", ["max_rigid_canvas_px", "rigid_denoise_weight"])
@pytest.mark.parametrize("value", [None, 1, 4096, 0.05, 1e-9, float("inf"), np.int64(4096), np.float32(0.05)], ids=repr)
def test_valid_numbers_are_kept(tmp_path, name, value):
    assert getattr(_valis(tmp_path, **{name: value}), name) is value


@pytest.mark.parametrize("denoise_rigid", [True, False])
def test_renormalize_needs_a_norm_method(tmp_path, denoise_rigid):
    with pytest.raises(ValueError, match="`renormalize_after_denoise`.*`norm_method`"):
        _valis(tmp_path, renormalize_after_denoise=True, norm_method=None, denoise_rigid=denoise_rigid)


@pytest.mark.parametrize(("renormalize", "norm_method"), [(True, "img_stats"), (True, "histo_match"), (False, None)])
def test_valid_combinations(tmp_path, renormalize, norm_method):
    registrar = _valis(tmp_path, renormalize_after_denoise=renormalize, norm_method=norm_method)
    assert (registrar.renormalize_after_denoise, registrar.norm_method) == (renormalize, norm_method)


def test_registrars_are_not_checked_when_loaded(tmp_path):
    """Guard: a registrar pickled with a value that is refused now still loads, as does one without the parameters."""
    registrar = _valis(tmp_path)
    registrar.cleanup()  # as register() does before it pickles
    values = {"max_rigid_canvas_px": 0, "rigid_denoise_weight": -1, "renormalize_after_denoise": True, "norm_method": None}
    vars(registrar).update(values)
    loaded = pickle.loads(pickle.dumps(registrar))
    assert {name: getattr(loaded, name) for name in values} == values
    for name in list(values)[:3]:
        del vars(registrar)[name]
    loaded = pickle.loads(pickle.dumps(registrar))
    assert (loaded.max_rigid_canvas_px, loaded.rigid_denoise_weight, loaded.renormalize_after_denoise) == (None, None, False)
