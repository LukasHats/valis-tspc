"""A slide that can't be opened stops the registration. VALIS carried on with the reader of the slide before it."""

import re

import numpy as np
import pytest

from valis import registration, slide_io, valtils
from valis.channel_reader import SingleChannelReader

from . import synthetic

NAMES = ["CD3", "PanCK", "DAPI"]


def _write_slide(f):
    """Tissue in every channel, so that a registration to it works."""
    tissue = (synthetic.tissue_image() * 60000).astype(np.uint16)
    pages = [tissue // (i + 1) for i in range(len(NAMES))]
    return str(synthetic.write_pages(f, pages, synthetic.ome_xml(tissue.shape, NAMES)))


def _write_junk(f):
    f.write_bytes(b"not an image")
    return str(f)


# How the slide is written, its extension, what is passed to register() for it, and the message of the reader
VIPS_MESSAGE = "not a known file format"
CASES = {
    "SingleChannelReader": (_write_slide, ".ome.tif", lambda f: {"reader_dict": {f: (SingleChannelReader, {"channel": "DAPPI"})}},
                            "no channel has this name"),
    "VipsSlideReader": (_write_junk, ".ome.tif", lambda f: {"reader_dict": {f: [slide_io.VipsSlideReader]}}, VIPS_MESSAGE),
    "reader_cls": (_write_junk, ".ome.tif", lambda f: {"reader_cls": slide_io.VipsSlideReader}, VIPS_MESSAGE),
    "error while VALIS looks for a reader": (_write_junk, ".ome.tif", lambda f: {}, VIPS_MESSAGE),
    "VALIS finds no reader": (_write_junk, ".unknown", lambda f: {}, "no reader"),
}


@pytest.fixture(params=["failing first", "failing later"])
def make(request, tmp_path):
    """make(write, extension): (registrar of two slides, the good one, the one given)"""
    def make(write, extension):
        src = tmp_path / "src"
        src.mkdir()
        first = request.param == "failing first"
        good_f = _write_slide(src / f"{2 if first else 1}_good.ome.tif")
        other_f = write(src / f"{1 if first else 2}_other{extension}")
        registrar = registration.Valis(str(src), str(tmp_path / "results"), img_list=[good_f, other_f], reference_img_f=good_f,
                                       align_to_reference=True, max_processed_image_dim_px=512,
                                       non_rigid_registrar_cls=None)
        assert registrar.original_img_list == sorted([good_f, other_f])  # the order in which VALIS opens them
        return registrar, good_f, other_f
    return make


@pytest.mark.parametrize("case", CASES)
def test_register_stops_with_the_error_of_the_reader(make, case, monkeypatch, capsys):
    write, extension, kwargs, message = CASES[case]
    registrar, _, failing_f = make(write, extension)
    # register() ends VALIS's JVM after an error, and it cannot be started again in this Python session. Recorded
    # instead, so that the tests that run after this one still have it.
    killed = []
    monkeypatch.setattr(registration, "kill_jvm", lambda: killed.append(True))
    with pytest.warns(UserWarning) as warned:
        result = registrar.register(**kwargs(failing_f))
    assert result == (None, None, None)
    assert registrar.slide_dict == {}  # stopped before any slide was read
    assert killed == [True]
    last = str(warned[-1].message)  # the error that register() caught
    assert failing_f in last
    assert message in last
    assert "Traceback" in capsys.readouterr().out


@pytest.mark.parametrize("case", CASES)
def test_the_error_is_raised(make, case):
    write, extension, kwargs, message = CASES[case]
    registrar, _, failing_f = make(write, extension)
    kwargs = kwargs(failing_f)
    with pytest.raises(RuntimeError, match=re.escape(failing_f)) as error:
        registrar.create_img_reader_dict(reader_dict=kwargs.get("reader_dict"), default_reader=kwargs.get("reader_cls"))
    assert message in str(error.value)
    if message != "no reader":  # otherwise there is no other error
        assert str(error.value.__cause__) in str(error.value)


def test_the_error_names_the_file_if_the_reader_does_not(make, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("broken")

    registrar, _, failing_f = make(_write_slide, ".ome.tif")
    with pytest.raises(RuntimeError, match=re.escape(failing_f) + r"(?s:.*)broken"):
        registrar.create_img_reader_dict(reader_dict={failing_f: (fail, {})})
    find = slide_io.get_slide_reader
    monkeypatch.setattr(slide_io, "get_slide_reader", lambda f, **kwargs: (fail if f == failing_f else find)(f, **kwargs))
    with pytest.raises(RuntimeError, match=re.escape(failing_f) + r"(?s:.*)broken"):
        registrar.create_img_reader_dict()


@pytest.mark.parametrize("kind", ["reader", "class", "class and arguments"])
def test_the_given_reader_is_used(make, kind):
    """A reader without arguments was used only for the first slide: VALIS ran into an error with it and carried on.
    For a later slide it took the class of the slide before."""
    class OtherReader(slide_io.VipsSlideReader):
        pass

    registrar, good_f, other_f = make(_write_slide, ".ome.tif")
    given = {"reader": SingleChannelReader(other_f, channel="DAPI"), "class": OtherReader,
             "class and arguments": (SingleChannelReader, {"channel": "DAPI"})}[kind]
    readers = registrar.create_img_reader_dict(reader_dict={other_f: given})
    good, other = (readers[valtils.get_name(f)] for f in (good_f, other_f))
    assert (type(good), good.src_f) == (slide_io.VipsSlideReader, good_f)
    assert type(other) is (OtherReader if kind == "class" else SingleChannelReader)
    assert other.src_f == other_f
    if kind == "reader":
        assert other is given
