"""Saving the Bio-Formats list: only if it differs from the file, also on a read-only install."""

import os
import re

import pytest

from valis import slide_io

SAVED = [".tif", ".svs", ".czi"]
OLD_TIME = 10**9


def as_text(formats):
    return "".join(f"{x}\n" for x in formats)


@pytest.fixture
def list_file(monkeypatch, tmp_path):
    """The list file, with the formats SAVED and an old time, so that every write changes the time"""
    f = tmp_path / "data" / "bf_formats.txt"
    f.parent.mkdir()
    f.write_text(as_text(SAVED))
    os.utime(f, ns=(OLD_TIME, OLD_TIME))
    monkeypatch.setattr(slide_io, "BF_FORMAT_F", str(f))
    yield f
    f.parent.chmod(0o700)


def make_read_only(f):
    f.chmod(0o444)
    f.parent.chmod(0o500)


@pytest.mark.parametrize("read_only", [False, True])
def test_equal_list_is_not_written(list_file, recwarn, read_only):
    if read_only:
        make_read_only(list_file)
    slide_io._save_bf_formats(list(SAVED))
    assert list_file.stat().st_mtime_ns == OLD_TIME
    assert list_file.read_text() == as_text(SAVED)
    assert not recwarn.list


@pytest.mark.parametrize("formats", [
    pytest.param([".tif", ".svs", ".vsi"], id="same number of lines and characters"),
    pytest.param([".czi", ".svs", ".tif"], id="other order"),
    pytest.param([".tif", ".svs", ".CZI"], id="other case"),
    pytest.param([".tif", ".svs"], id="one less"),
    pytest.param([".tif", ".svs", ".czi", ".vsi"], id="one more"),
    pytest.param([".tif", ".svs", ".czi", ".czi"], id="one twice"),
])
def test_different_list_is_written(list_file, recwarn, formats):
    slide_io._save_bf_formats(formats)
    assert list_file.read_text() == as_text(formats)
    assert not recwarn.list


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to a read-only file")
def test_different_list_on_a_read_only_install_warns(list_file):
    make_read_only(list_file)
    with pytest.warns(UserWarning, match=re.escape(str(list_file))):
        slide_io._save_bf_formats([".tif", ".svs", ".vsi"])
    assert list_file.read_text() == as_text(SAVED)
