"""max_rigid_canvas_px limits the canvas onto which the rigid step warps the moving image before matching again."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from valis import registration, serial_rigid

from . import synthetic


class _Warped(Exception):
    """Raised instead of warping, so that no test needs the memory; its argument is the canvas (rows, cols)."""


def _rematch(monkeypatch, valis_obj, scale, turn=((1, 0), (0, 1)), harmless_first=False):
    """rematch() of a 40 x 90 px (rows x cols) image "moving" whose first fit enlarges it by `scale` and turns it with
    the 2 x 2 matrix `turn` (x, y). harmless_first: after another image, "harmless", whose first fit only shifts it."""
    names = ["ref", "harmless", "moving"] if harmless_first else ["ref", "moving"]
    imgs = [serial_rigid.ZImage(np.zeros((40, 90), np.uint8), f"{name}.png", i, name) for i, name in enumerate(names)]

    def warp_img(img, out_shape_rc, **kwargs):
        if img is imgs[-1].image:
            raise _Warped(tuple(int(n) for n in out_shape_rc))
        return img

    monkeypatch.setattr(serial_rigid.warp_tools, "warp_img", warp_img)
    xy = np.array([[5.0, 5.0], [80.0, 10.0], [70.0, 35.0], [15.0, 30.0]])

    def matches(xy_in_ref=xy):
        return SimpleNamespace(matched_kp1_xy=xy_in_ref, matched_kp2_xy=xy)

    # + 0.1: otherwise rounding noise of the fit could put the origin just below 0 and add 1 px
    if harmless_first:
        imgs[0].match_dict[imgs[1]] = matches(xy + 0.1)
    imgs[0].match_dict[imgs[-1]] = matches(xy @ np.transpose(turn) * scale + 0.1)
    # rematch fits and warps for any matcher that has estimate_rotation; it does not call it
    detector = SimpleNamespace(rgb=False, detect_and_compute=lambda img: (xy, None))
    matcher = SimpleNamespace(feature_detector=detector, match_filter_method="RANSAC", estimate_rotation=None,
                              match_images=lambda **kwargs: [matches() for _ in range(4)])
    registrar = object.__new__(serial_rigid.SerialRigidRegistrar)
    registrar.img_obj_list, registrar.reference_img_idx = imgs, 0
    registrar.iter_order = [(i, 0) for i in range(1, len(imgs))]
    registrar.rematch(matcher, valis_obj=valis_obj)


def _valis(**attributes):
    """A Valis with these attributes only, like one unpickled from before the others existed."""
    val_obj = object.__new__(registration.Valis)
    val_obj.__dict__.update(attributes)
    return val_obj


def test_wrong_first_fit_is_stopped_before_warping(monkeypatch):
    # 90 * 200 + 0.1 and 40 * 200 + 0.1, rounded up. warp_img would raise _Warped if it were called
    with pytest.raises(RuntimeError, match=r"18001 x 8001 px.*max_rigid_canvas_px.*4096 x 4096 px"):
        _rematch(monkeypatch, _valis(max_rigid_canvas_px=4096), scale=200)


@pytest.mark.parametrize("valis_obj", [_valis(max_rigid_canvas_px=None), _valis(), None],
                         ids=["default", "old pickle", "no Valis object"])
def test_no_limit(monkeypatch, valis_obj):
    with pytest.raises(_Warped) as warped:
        _rematch(monkeypatch, valis_obj, scale=200)
    assert warped.value.args == ((8001, 18001),)


def test_limit_is_on_the_area_and_inclusive(monkeypatch):
    # 0.99: the fit ends just below 40 and 90, which are then rounded up. 40 * 90 = 60 ** 2, and 90 > 60
    with pytest.raises(_Warped) as warped:
        _rematch(monkeypatch, _valis(max_rigid_canvas_px=60), scale=0.99)
    assert warped.value.args == ((40, 90),)
    with pytest.raises(RuntimeError, match="90 x 40 px"):
        _rematch(monkeypatch, _valis(max_rigid_canvas_px=59), scale=0.99)


# The image corner (0, 0) goes to (0.1, 0.1), the corner (90, 40) to the point given with each case. In a direction in
# which the image reaches below 0, the canvas is that part, rounded up, plus 1 px for the 0.1: 8000 + 1 or 18000 + 1.
# Without the part below 0, only the 1 px would be left there.
@pytest.mark.parametrize(("turn", "canvas_rc"), [
    (((0, -1), (1, 0)), (18001, 8001)),   # 90 degrees: (-7999.9, 18000.1)
    (((-1, 0), (0, -1)), (8001, 18001)),  # 180 degrees: (-17999.9, -7999.9)
    (((0, 1), (-1, 0)), (18001, 8001)),   # 270 degrees: (8000.1, -17999.9)
], ids=["90", "180", "270"])
def test_limit_counts_the_part_below_zero(monkeypatch, turn, canvas_rc):
    # 12001 ** 2 < 8001 * 18001 < 12002 ** 2
    rows, cols = canvas_rc
    with pytest.raises(RuntimeError, match=rf"{cols} x {rows} px.*max_rigid_canvas_px.*12001 x 12001 px"):
        _rematch(monkeypatch, _valis(max_rigid_canvas_px=12001), scale=200, turn=turn)
    with pytest.raises(_Warped) as warped:
        _rematch(monkeypatch, _valis(max_rigid_canvas_px=12002), scale=200, turn=turn)
    assert warped.value.args == (canvas_rc,)


def test_every_moving_slide_is_checked(monkeypatch):
    with pytest.raises(RuntimeError, match=r"warps moving onto a canvas of 18001 x 8001 px"):
        _rematch(monkeypatch, _valis(max_rigid_canvas_px=4096), scale=200, harmless_first=True)


@pytest.fixture(scope="module")
def register(tmp_path_factory):
    """run(name, **kwargs): register() on the synthetic pair. Returns the registrar, what register() returned, and the
    canvases (rows, cols) that rematch() asked for."""
    src = tmp_path_factory.mktemp("canvas_pair")
    ref_f, _ = synthetic.write_deformed_pair(src, synthetic.deformation())
    rematch, warp_img = serial_rigid.SerialRigidRegistrar.rematch, serial_rigid.warp_tools.warp_img

    def run(name, **kwargs):
        canvases = []

        def recorded_warp_img(*args, **kw):
            canvases.append(tuple(int(n) for n in kw["out_shape_rc"]))
            return warp_img(*args, **kw)

        def recorded_rematch(self, *args, **kw):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(serial_rigid.warp_tools, "warp_img", recorded_warp_img)
                return rematch(self, *args, **kw)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(serial_rigid.SerialRigidRegistrar, "rematch", recorded_rematch)
            registrar = registration.Valis(str(src), str(tmp_path_factory.mktemp("canvas")), name=name,
                                           reference_img_f=str(ref_f), align_to_reference=True,
                                           max_processed_image_dim_px=512, max_non_rigid_registration_dim_px=512,
                                           **kwargs)
            return registrar, registrar.register(), canvases
    return run


@pytest.fixture(scope="module")
def unlimited(register):
    """(registrar, canvas) of a run without the parameter."""
    registrar, (rigid, _, _), canvases = register("unlimited")
    assert rigid is not None  # register() catches its own errors
    assert len(canvases) == 1
    return registrar, canvases[0]


def test_limit_not_reached_changes_nothing(register, unlimited):
    expected, (rows, cols) = unlimited
    limit = math.ceil(math.sqrt(rows * cols))  # the smallest one that lets this canvas pass
    assert limit < max(rows, cols)  # a limit on the longer side would stop it
    registrar, (rigid, _, _), canvases = register("not_reached", max_rigid_canvas_px=limit)
    assert rigid is not None
    assert canvases == [(rows, cols)]
    for name, slide in expected.slide_dict.items():  # exact: the same computation twice
        assert np.array_equal(registrar.get_slide(name).M, slide.M), name
        assert np.array_equal(registrar.get_slide(name).bk_dxdy, slide.bk_dxdy), name
    assert np.any(expected.get_slide("moving").bk_dxdy != 0)


def test_register_reports_a_canvas_above_the_limit(register, unlimited, monkeypatch, capsys):
    _, (rows, cols) = unlimited
    limit = math.ceil(math.sqrt(rows * cols)) - 1
    # register() ends VALIS's JVM after an error, and it cannot be started again in this Python session. Recorded
    # instead, so that the tests that run after this one still have it.
    killed = []
    monkeypatch.setattr(registration, "kill_jvm", lambda: killed.append(True))
    message = rf"{cols} x {rows} px.*max_rigid_canvas_px.*{limit} x {limit} px"
    with pytest.warns(UserWarning, match=message):
        _, result, canvases = register("above", max_rigid_canvas_px=limit)
    assert result == (None, None, None)
    assert canvases == []  # stopped before the image was warped
    assert "Traceback" in capsys.readouterr().out
    assert killed == [True]
