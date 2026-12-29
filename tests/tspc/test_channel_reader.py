"""SingleChannelReader shows VALIS one channel of a multi-channel OME-TIFF.

All pixel comparisons are exact: the reader must return the stored values. The same holds for the registrations, which
run the same computation on the same pixels.
"""

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvips
import tifffile

from valis import registration, slide_io
from valis.channel_reader import SingleChannelReader

from . import synthetic

NAMES = ["CD3", "PanCK", "DAPI", "CD31"]  # CD3 is part of CD31, DAPI is not the first
DAPI = 2
SHAPE_RC = (201, 301)  # odd, so that the levels are not exact halves
N_LEVELS = 3


def _planes(n=len(NAMES)):
    """uint16, channel i has values from 10000 * i to 10000 * i + 9999, so that no two channels share one."""
    rng = np.random.default_rng(0)
    return np.stack([rng.integers(10000 * i, 10000 * (i + 1), SHAPE_RC, dtype=np.uint16) for i in range(n)])


def _write(dst, names=NAMES, n_pages=None, name="slide.ome.tif", **xml):
    n_pages = len(names) if n_pages is None else n_pages
    return str(synthetic.write_pages(dst / name, _planes(n_pages), synthetic.ome_xml(SHAPE_RC, names, **xml), N_LEVELS))


@pytest.fixture(scope="module")
def slide_f(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("channels"))


@pytest.fixture(scope="module")
def full(slide_f):
    """VALIS's normal reader of the file."""
    return slide_io.VipsSlideReader(slide_f)


def test_the_test_file_is_what_the_tests_assume(slide_f, full):
    """Does not involve SingleChannelReader."""
    assert slide_io.get_slide_reader(slide_f) is slide_io.VipsSlideReader
    assert full.metadata.channel_names == NAMES
    assert full.metadata.slide_dimensions.tolist() == [[301, 201], [151, 101], [76, 51]]
    for level in range(N_LEVELS):
        stored = np.moveaxis(synthetic.pyramid_level(_planes(), level), 0, -1)
        read = full.slide2image(level)
        assert read.dtype == np.uint16
        assert np.array_equal(read, stored), level
    bio_formats = slide_io.BioFormatsSlideReader(slide_f)  # it follows the TiffData entries, the others do not
    assert bio_formats.metadata.channel_names == NAMES
    assert np.array_equal(bio_formats.slide2image(0), full.slide2image(0))


@pytest.mark.parametrize("index", range(len(NAMES)))
def test_same_pixels_as_the_normal_reader(slide_f, full, index):
    for channel in (NAMES[index], index):
        reader = SingleChannelReader(slide_f, channel=channel)
        for level in range(N_LEVELS):
            expected = full.slide2image(level)[..., index]
            assert np.array_equal(reader.slide2image(level), expected), (channel, level)
            for xywh in ((0, 0, 20, 10), (13, 7, 60, 41)):
                crop = full.slide2image(level, xywh=xywh)[..., index]
                assert crop.shape == (xywh[3], xywh[2])
                assert np.array_equal(reader.slide2image(level, xywh=xywh), crop), (channel, level, xywh)
                assert np.array_equal(reader.slide2vips(level, xywh=xywh).numpy(), crop), (channel, level, xywh)


def test_metadata(slide_f, full):
    reader = SingleChannelReader(slide_f, channel="DAPI")
    meta = reader.metadata
    assert (meta.n_channels, meta.channel_names, meta.is_rgb) == (1, ["DAPI"], False)
    assert np.array_equal(meta.slide_dimensions, full.metadata.slide_dimensions)
    assert meta.pixel_physical_size_xyu == full.metadata.pixel_physical_size_xyu == (0.5, 0.5, "µm")
    assert meta.bf_datatype == full.metadata.bf_datatype == "uint16"
    img = reader.slide2vips(0)
    # "b-w" as from VipsSlideReader for a file with one channel
    assert (img.bands, img.format, img.interpretation) == (1, full.slide2vips(0).format, "b-w")
    pixels = slide_io.get_ome_obj(meta.original_xml).images[0].pixels
    assert [c.name for c in pixels.channels] == ["DAPI"]
    assert (pixels.size_x, pixels.size_y, pixels.size_c, pixels.type.value) == (301, 201, 1, "uint16")
    assert (pixels.physical_size_x, pixels.physical_size_y) == (0.5, 0.5)


@pytest.mark.parametrize(("dtype", "ome_type", "vips_format"), [
    (np.uint8, "uint8", "uchar"), (np.int16, "int16", "short"), (np.float32, "float", "float")], ids=["uint8", "int16", "float"])
def test_other_data_type_and_pixel_size(tmp_path, dtype, ome_type, vips_format):
    planes = (_planes() / 256).astype(dtype)  # at most 156. As float not whole numbers
    xml = synthetic.ome_xml(SHAPE_RC, NAMES, um_xy=(0.25, 0.75), dtype=ome_type)
    f = str(synthetic.write_pages(tmp_path / "slide.ome.tif", planes, xml, N_LEVELS))
    normal, reader = slide_io.VipsSlideReader(f), SingleChannelReader(f, channel="DAPI")
    for level in range(N_LEVELS):
        stored = synthetic.pyramid_level(planes[DAPI], level)
        for img in (normal.slide2image(level)[..., DAPI], reader.slide2image(level), reader.slide2vips(level).numpy()):
            assert img.dtype == dtype
            assert np.array_equal(img, stored), level
    assert reader.slide2vips(0).format == normal.slide2vips(0).format == vips_format
    meta = reader.metadata
    assert meta.pixel_physical_size_xyu == normal.metadata.pixel_physical_size_xyu == (0.25, 0.75, "µm")
    assert meta.bf_datatype == normal.metadata.bf_datatype == ome_type
    assert meta.bf_pixel_type == normal.metadata.bf_pixel_type
    pixels = slide_io.get_ome_obj(meta.original_xml).images[0].pixels
    assert (pixels.physical_size_x, pixels.physical_size_y, pixels.type.value) == (0.25, 0.75, ome_type)


def test_reads_only_the_pages_of_the_channel(slide_f, monkeypatch):
    reader = SingleChannelReader(slide_f, channel="DAPI")
    opened, new_from_file = [], pyvips.Image.new_from_file

    def recorded(f, **kwargs):
        opened.append((f, kwargs.get("page"), kwargs.get("n", 1)))
        return new_from_file(f, **kwargs)

    monkeypatch.setattr(pyvips.Image, "new_from_file", recorded)
    for level in range(N_LEVELS):
        reader.slide2image(level)
    assert opened == [(slide_f, DAPI, 1)] * N_LEVELS


@pytest.mark.parametrize("channel", ["dapi", "Dapi", np.str_("DAPI"), np.int64(DAPI), np.uint8(DAPI)], ids=repr)
def test_case_is_ignored_and_numpy_types_are_taken(slide_f, channel):
    reader = SingleChannelReader(slide_f, channel=channel)
    assert reader.metadata.channel_names == ["DAPI"]
    assert np.array_equal(reader.slide2image(0), _planes()[DAPI])


def _assert_refused(f, match, names=None, **kwargs):
    """names: must all be in the message, which is returned."""
    with pytest.raises(ValueError, match=match) as error:
        SingleChannelReader(f, **kwargs)
    message = str(error.value)
    assert f in message
    if "channel" in kwargs:
        assert repr(kwargs["channel"]) in message
    if names is not None:
        assert all(f"{i}: {name!r}" in message for i, name in enumerate(names))
    return message


@pytest.mark.parametrize("channel", ["DAPPI", "DAP", "CD", "DAPI ", " DAPI", "PanCK DAPI", "2", " "], ids=repr)
def test_name_must_match(slide_f, channel):
    _assert_refused(slide_f, "no channel has this name", NAMES, channel=channel)


def test_name_that_is_part_of_another(slide_f):
    assert SingleChannelReader(slide_f, channel="cd3").channel_index == 0


@pytest.mark.parametrize("channel", [-1, -4, 4, np.int64(4), 10**20], ids=repr)
def test_index_must_exist(slide_f, channel):
    _assert_refused(slide_f, "from 0 to 3", NAMES, channel=channel)


@pytest.mark.parametrize("channel", [None, "", True, False, np.True_, 2.0, np.float64(2), b"DAPI", ["DAPI"], (2,)], ids=repr)
def test_neither_name_nor_index(slide_f, channel):
    _assert_refused(slide_f, "name or 0-based index", NAMES, channel=channel)


def test_no_channel_given(slide_f):
    _assert_refused(slide_f, "name or 0-based index", NAMES)


@pytest.mark.parametrize("names", [["CD3", "DAPI", "DAPI"], ["CD3", "DAPI", "Dapi"]], ids=repr)
def test_name_of_two_channels(tmp_path, names):
    f = _write(tmp_path, names)
    _assert_refused(f, "2 channels have this name", names, channel="DAPI")
    assert np.array_equal(SingleChannelReader(f, channel=2).slide2image(0), _planes()[2])


def test_channels_without_a_name(tmp_path):
    f = _write(tmp_path, ["CD3", None, "DAPI"])
    assert slide_io.VipsSlideReader(f).metadata.channel_names == ["CD3", "C2", "DAPI"]  # VALIS makes up "C2"
    _assert_refused(f, "no channel has this name", ["CD3", None, "DAPI"], channel="C2")
    reader = SingleChannelReader(f, channel=1)
    assert reader.metadata.channel_names == ["C2"]
    assert np.array_equal(reader.slide2image(0), _planes()[1])
    assert np.array_equal(SingleChannelReader(f, channel="DAPI").slide2image(0), _planes()[2])


def test_channels_that_the_xml_does_not_describe(tmp_path):
    xml = synthetic.ome_xml(SHAPE_RC, NAMES)
    none_described = xml[: xml.index("<Channel")] + xml[xml.index("<TiffData") :]
    f = str(synthetic.write_pages(tmp_path / "none.ome.tif", _planes(), none_described, N_LEVELS))
    _assert_refused(f, "no channel has this name", [None] * 4, channel="DAPI")
    assert np.array_equal(SingleChannelReader(f, channel=DAPI).slide2image(0), _planes()[DAPI])

    last_missing = xml[: xml.index('<Channel ID="Channel:0:3"')] + xml[xml.index("<TiffData") :]
    f = str(synthetic.write_pages(tmp_path / "three.ome.tif", _planes(), last_missing, N_LEVELS))
    for channel in ("DAPI", DAPI):
        _assert_refused(f, "describes 3 of 4 channels", NAMES[:3], channel=channel)


def test_file_with_one_channel(tmp_path):
    f = _write(tmp_path, ["DAPI"])
    for channel in ("DAPI", 0):
        assert np.array_equal(SingleChannelReader(f, channel=channel).slide2image(1), synthetic.pyramid_level(_planes(1)[0], 1))


def test_file_without_a_pyramid(tmp_path):
    f = str(synthetic.write_pages(tmp_path / "flat.ome.tif", _planes(), synthetic.ome_xml(SHAPE_RC, NAMES), n_levels=1))
    reader = SingleChannelReader(f, channel="DAPI")
    assert reader.metadata.slide_dimensions.tolist() == [[301, 201]]
    assert np.array_equal(reader.slide2image(0), _planes()[DAPI])


# Every way in which the OME-XML can say that page i is channel i, or say nothing about the pages. Bio-Formats, which
# follows these elements, is the oracle.
@pytest.mark.parametrize("planes", [
    synthetic.tiff_data([0, 1, 2, 3]),
    '<TiffData IFD="3" FirstC="3"/><TiffData IFD="1" FirstC="1" PlaneCount="2"/><TiffData IFD="0" PlaneCount="1"/>',
    '<TiffData IFD="0" PlaneCount="4"/>',
    "<TiffData/>",
    "<MetadataOnly/>",
    "",
], ids=["one per channel", "unsorted", "one for all", "empty element", "MetadataOnly", "none"])
def test_pages_in_channel_order(tmp_path, planes):
    f = _write(tmp_path, planes=planes)
    assert np.array_equal(slide_io.BioFormatsSlideReader(f).slide2image(0)[..., DAPI], _planes()[DAPI])
    assert np.array_equal(SingleChannelReader(f, channel="DAPI").slide2image(0), _planes()[DAPI])


@pytest.mark.parametrize("channel", ["DAPI", DAPI, 1])
def test_pages_in_another_order(tmp_path, channel):
    f = _write(tmp_path, planes=synthetic.tiff_data([3, 1, 0, 2]))
    assert np.array_equal(slide_io.BioFormatsSlideReader(f).slide2image(0)[..., DAPI], _planes()[0])  # not page 2
    _assert_refused(f, "page i = channel i", NAMES, channel=channel)


@pytest.mark.parametrize("planes", [
    synthetic.tiff_data([3, 2, 1, 0]),
    synthetic.tiff_data([0, 1, 2]),
    synthetic.tiff_data([0, 1, 2, 2]),
    synthetic.tiff_data([0, 1, 2, 3]) + '<TiffData IFD="0" FirstC="2"/>',
    '<TiffData IFD="0"/>',
    '<TiffData IFD="1" PlaneCount="3"/>',
    '<TiffData IFD="1" FirstC="0" PlaneCount="3"/><TiffData IFD="0" FirstC="3"/>',
], ids=["reversed", "one channel missing", "one page twice", "one channel twice", "only the first", "shifted", "rotated"])
def test_other_page_orders(tmp_path, planes):
    _assert_refused(_write(tmp_path, planes=planes), "page i = channel i", NAMES, channel="DAPI")


OWN, OTHER = (f"urn:uuid:{i * 8}-0000-4000-8000-{'ab' * 6}" for i in "12")


def test_channel_in_another_file(tmp_path):
    """Two files with as many pages as channels each. The OME-XML of the first puts DAPI on page 2 of the second."""
    files = [(OWN, "slide.ome.tif"), (OWN, "slide.ome.tif"), (OTHER, "other.ome.tif"), (OWN, "slide.ome.tif")]
    planes = synthetic.tiff_data(range(4), files)
    f = _write(tmp_path, planes=planes, uuid=OWN)
    other_planes = _planes()[::-1]
    synthetic.write_pages(tmp_path / "other.ome.tif", other_planes,
                          synthetic.ome_xml(SHAPE_RC, NAMES, planes=planes, uuid=OTHER), N_LEVELS)
    assert np.array_equal(slide_io.BioFormatsSlideReader(f).slide2image(0)[..., DAPI], other_planes[DAPI])
    for channel in ("DAPI", "CD3"):  # the file is refused, also for a channel that it holds
        _assert_refused(f, f"{OTHER} .*other.ome.tif.* is not the UUID of this file, {OWN}, .*may be in another file", NAMES,
                        channel=channel)


@pytest.mark.parametrize("given", [[None, None, OTHER, None], [OTHER] * 4], ids=["one channel", "all channels"])
def test_uuid_that_is_not_the_one_of_the_file(tmp_path, given):
    files = [None if u is None else (u, "slide.ome.tif") for u in given]  # the name alone does not make it the same file
    _assert_refused(_write(tmp_path, planes=synthetic.tiff_data(range(4), files), uuid=OWN),
                    f"{OTHER} .*slide.ome.tif.* is not the UUID of this file, {OWN}, .*may be in another file", NAMES,
                    channel="DAPI")


@pytest.mark.parametrize("given", [[OWN] * 4, [OWN, OWN, OTHER, OWN]], ids=["one file", "two files"])
def test_uuid_in_a_file_that_states_none(tmp_path, given):
    """The entries name the file that is read, but without its UUID that can't be checked."""
    f = _write(tmp_path, planes=synthetic.tiff_data(range(4), [(u, "slide.ome.tif") for u in given]))
    message = _assert_refused(f, f"{OWN} .*slide.ome.tif.* states no UUID of its own, so it cannot be told whether the page "
                                 "is in this file", NAMES, channel="DAPI")
    assert "another file" not in message
    assert "None" not in message


@pytest.mark.parametrize("own", [OWN, OWN.replace("ab", "AB")], ids=["same", "upper case"])
@pytest.mark.parametrize("name", ["slide.ome.tif", "renamed.ome.tif"])
def test_file_that_names_itself(tmp_path, own, name):
    """As Bio-Formats writes it. The name in the OME-XML stays the same if the file is renamed."""
    f = _write(tmp_path, planes=synthetic.tiff_data(range(4), [(OWN, "slide.ome.tif")] * 4), uuid=own, name=name)
    assert np.array_equal(SingleChannelReader(f, channel="DAPI").slide2image(0), _planes()[DAPI])


@pytest.mark.parametrize(("names", "n_pages", "xml"), [
    (NAMES[:2], 4, {"size_z": 2}),
    (NAMES[:2], 4, {"size_t": 2}),
    (NAMES, 3, {}),
    (NAMES[1:], 4, {}),
    (NAMES, 4, {"n_images": 2}),
], ids=["z-stack", "time series", "too few pages", "too many pages", "two images"])
@pytest.mark.parametrize("planes", [None, ""], ids=["TiffData", "no TiffData"])
def test_other_layouts(tmp_path, names, n_pages, xml, planes):
    f = _write(tmp_path, names, n_pages, planes=planes, **xml)
    _assert_refused(f, "one image with one z plane, one time point and one grey page per channel", names, channel="DAPI")


def test_z_planes_in_as_many_pages_as_channels(tmp_path):
    """The number of pages alone does not show it."""
    for size in ({"size_z": 2}, {"size_t": 2}):
        f = _write(tmp_path, planes="", **size)
        _assert_refused(f, "one z plane, one time point", NAMES, channel="DAPI")


def test_rgb(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    f = str(tmp_path / "rgb.ome.tif")
    tifffile.imwrite(f, rgb, photometric="rgb", metadata={"axes": "YXS"})
    assert slide_io.VipsSlideReader(f).metadata.is_rgb
    for channel in ("DAPI", 0):
        _assert_refused(f, "one grey page per channel", channel=channel)


def test_rgb_pages_in_as_many_as_channels(tmp_path):
    f = str(tmp_path / "rgb_pages.ome.tif")
    rgb = np.random.default_rng(0).integers(0, 256, (3, 64, 80, 3), dtype=np.uint8)
    xml = synthetic.ome_xml((64, 80), NAMES[:3], dtype="uint8")
    tifffile.imwrite(f, rgb, photometric="rgb", description=xml.encode(), metadata=None, ome=False)
    _assert_refused(f, "one grey page per channel", NAMES[:3], channel="DAPI")


def test_grey_pages_that_valis_takes_for_rgb(tmp_path):
    """uint8, three channels, none of them described in the OME-XML."""
    xml = synthetic.ome_xml(SHAPE_RC, ["a", "b", "c"], dtype="uint8")
    xml = xml[: xml.index("<Channel")] + xml[xml.index("<TiffData") :]
    f = str(synthetic.write_pages(tmp_path / "grey.ome.tif", (_planes(3) % 256).astype(np.uint8), xml, N_LEVELS))
    assert slide_io.VipsSlideReader(f).metadata.is_rgb
    _assert_refused(f, "RGB", channel=1)


@pytest.mark.parametrize("name", ["plain.tif", "plain.ome.tif"])
def test_not_ome(tmp_path, name):
    f = str(tmp_path / name)
    tifffile.imwrite(f, _planes(), photometric="minisblack", metadata=None, ome=False)
    _assert_refused(f, "not an OME-TIFF", channel=0)


def test_file_that_valis_reads_with_openslide(slide_f, monkeypatch):
    """VipsSlideReader.slide2vips would then not ask for the page of the channel."""
    monkeypatch.setattr(slide_io, "check_to_use_openslide", lambda f: True)
    _assert_refused(slide_f, "not an OME-TIFF", channel="DAPI")


@pytest.mark.parametrize("content", [None, b"not an image"], ids=["missing", "unreadable"])
def test_no_image(tmp_path, content):
    f = tmp_path / "slide.ome.tif"
    if content is not None:
        f.write_bytes(content)
    with pytest.raises(pyvips.Error, match="slide.ome.tif"):
        SingleChannelReader(str(f), channel="DAPI")


def test_file_written_by_valis(tmp_path, full):
    f = str(tmp_path / "valis.ome.tiff")
    xml = slide_io.create_ome_xml((301, 201, 1, 4, 1), "uint16", is_rgb=False, channel_names=NAMES).to_xml()
    slide_io.save_ome_tiff(full.slide2vips(0), f, ome_xml=xml, tile_wh=64)
    written = slide_io.VipsSlideReader(f)
    reader = SingleChannelReader(f, channel="DAPI")
    assert len(written.metadata.slide_dimensions) > 1
    for level in range(len(written.metadata.slide_dimensions)):
        assert np.array_equal(reader.slide2image(level), written.slide2image(level)[..., DAPI])
    assert np.array_equal(reader.slide2image(0), _planes()[DAPI])


@pytest.fixture(scope="module")
def register(tmp_path_factory):
    """run(channel): registers "moving" to the channel of a multi-channel "ref", read by SingleChannelReader. With
    channel=None, to a copy of only its DAPI channel, read by VALIS's normal reader."""
    tissue, moving = synthetic.tissue_image(), synthetic.tissue_image(synthetic.deformation())
    # CD3 shows the tissue too, but deformed: a registration to it works and gives something else
    others = [synthetic.tissue_image(synthetic.deformation(seed=s)) for s in (5, 6, 7)]
    channels = (np.stack([others[0], others[1], tissue, others[2]]) * 60000).astype(np.uint16)

    def run(channel):
        # Same file names and order in both cases
        src = tmp_path_factory.mktemp("one_channel" if channel is None else "all_channels")
        names, pages = (["DAPI"], channels[[DAPI]]) if channel is None else (NAMES, channels)
        ref_f = str(synthetic.write_pages(src / "ref.ome.tif", pages, synthetic.ome_xml(synthetic.SHAPE_RC, names)))
        synthetic.write_pages(src / "moving.ome.tif", (moving[None] * 60000).astype(np.uint16),
                              synthetic.ome_xml(synthetic.SHAPE_RC, ["DAPI"]))
        # max_image_dim_px=512: VALIS reads the slides at level 1
        registrar = registration.Valis(str(src), str(tmp_path_factory.mktemp("channel_results")), reference_img_f=ref_f,
                                       align_to_reference=True, max_image_dim_px=512, max_processed_image_dim_px=512,
                                       max_non_rigid_registration_dim_px=512)
        reader_dict = None if channel is None else {ref_f: (SingleChannelReader, {"channel": channel})}
        rigid, _, _ = registrar.register(reader_dict=reader_dict)
        assert rigid is not None  # register() catches its own errors
        return registrar
    return run


@pytest.fixture(scope="module")
def through_reader(register):
    return register("DAPI")


def _transforms(registrar):
    return {(name, a): getattr(slide, a) for name, slide in registrar.slide_dict.items() for a in ("M", "bk_dxdy", "fwd_dxdy")}


def test_registration_equals_that_of_a_one_channel_copy(register, through_reader):
    ref = through_reader.get_ref_slide()
    assert (type(ref.reader), ref.reader.src_f) == (SingleChannelReader, ref.src_f)
    assert ref.slide2vips(0).bands == 1
    copy = register(None)
    assert type(copy.get_ref_slide().reader) is slide_io.VipsSlideReader
    assert np.array_equal(ref.image, copy.get_ref_slide().image)
    got, expected = _transforms(through_reader), _transforms(copy)
    assert got.keys() == expected.keys()
    assert not [k for k in got if not np.array_equal(got[k], expected[k])]
    assert np.any(expected["moving", "bk_dxdy"] != 0)


def test_registration_to_channel_0_differs(register, through_reader):
    """Otherwise the test above could not tell the channels apart."""
    got, other = _transforms(through_reader), _transforms(register(0))
    for a in ("M", "bk_dxdy", "fwd_dxdy"):
        assert not np.array_equal(got["moving", a], other["moving", a]), a


# Runs in a Python process that has not imported the tests
LOAD_PICKLES = """
import pickle, sys
import numpy as np
from valis import registration
reader_f, registrar_f, points_f, out_f = sys.argv[1:]
reader = pickle.load(open(reader_f, "rb"))
registrar = registration.load_registrar(registrar_f)
ref, moving = registrar.get_ref_slide(), registrar.get_slide("moving")
xy = np.load(points_f)
np.savez(out_f, level0=reader.slide2image(0), level1=reader.slide2image(1), names=reader.metadata.channel_names,
         ref_image=ref.slide2image(1), to_moving=ref.warp_xy_from_to(xy, moving), to_ref=moving.warp_xy_from_to(xy, ref),
         reader_module=type(ref.reader).__module__, valis_file=registration.__file__, path=sys.path,
         test_modules=[m for m in sys.modules if m.split(".")[0] == "tests"])
"""


def test_pickles_load_in_a_fresh_process(slide_f, through_reader, tmp_path):
    reader = SingleChannelReader(slide_f, channel="DAPI")
    (tmp_path / "reader.pickle").write_bytes(pickle.dumps(reader))
    ref, moving = through_reader.get_ref_slide(), through_reader.get_slide("moving")
    x0, y0 = synthetic.TISSUE_XY
    x, y = np.meshgrid(np.linspace(x0, x0 + synthetic.TISSUE_SIZE, 20), np.linspace(y0, y0 + synthetic.TISSUE_SIZE, 20))
    xy = np.column_stack([x.ravel(), y.ravel()])
    np.save(tmp_path / "xy.npy", xy)

    # The only folder added to the path has nothing but the valis package, the one that this session tests
    valis_dir = Path(registration.__file__).parent
    (tmp_path / "path").mkdir()
    (tmp_path / "path" / "valis").symlink_to(valis_dir)
    out_f = tmp_path / "out.npz"
    done = subprocess.run([sys.executable, "-c", LOAD_PICKLES, tmp_path / "reader.pickle", through_reader.reg_f,
                           tmp_path / "xy.npy", out_f], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path / "path")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    out = np.load(out_f)
    assert Path(str(out["valis_file"])).resolve().parent == valis_dir.resolve()
    assert out["test_modules"].tolist() == []
    assert str(out["reader_module"]) == "valis.channel_reader"

    assert out["names"].tolist() == ["DAPI"]
    assert np.array_equal(out["level0"], _planes()[DAPI])
    assert np.array_equal(out["level1"], synthetic.pyramid_level(_planes()[DAPI], 1))
    assert np.array_equal(out["ref_image"], ref.slide2image(1))
    for name, expected in (("to_moving", ref.warp_xy_from_to(xy, moving)), ("to_ref", moving.warp_xy_from_to(xy, ref))):
        assert np.isfinite(expected).all() and not np.allclose(expected, xy, atol=1)  # 1 px: the points are moved
        assert np.array_equal(out[name], expected), name
