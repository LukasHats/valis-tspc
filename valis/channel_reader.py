"""Slide reader that shows one channel of a multi-channel OME-TIFF

Pickled registrars refer to `valis.channel_reader.SingleChannelReader`. If the module or
the class got another name, they could not be loaded anymore.
"""

import numbers

import pyvips

from . import slide_io


class SingleChannelReader(slide_io.VipsSlideReader):
    """Read one channel of an OME-TIFF as if the file had no other channels

    To register a slide by one of its channels, without a copy of that channel:

    >>> reader_dict = {slide_f: (SingleChannelReader, {"channel": "DAPI"})}
    >>> registrar.register(reader_dict=reader_dict)

    `VipsSlideReader` opens the pages of all channels to read pixels, this reader only the
    pages of the one channel. Size, pyramid levels, pixel size and data type are those of the file.

    Attributes
    ----------
    channel : str, int
        Channel as it was asked for.

    channel_index : int
        0-based index of the channel in the file.

    Notes
    -----
    The file must be an OME-TIFF that holds one image, with one z plane, one time point and
    one grey page per channel, in channel order: page i = channel i. This is checked against the
    `TiffData` elements of the OME-XML. If there are none, the OME-XML does not say which page
    holds which channel, and the pages are taken to be in channel order. Other files are refused,
    also if a `TiffData` element has a UUID that is not the one of the file, given in the `OME`
    element: that page may be in another file. If a `TiffData` element has a UUID but the file
    states none of its own, it cannot be told whether the page is in this file, and the file is
    refused too.

    A registrar that used this reader

    * sees a slide with one channel. Warping that slide with the registrar gives this channel
      only. Warping points does not depend on the channels.
    * can only be loaded where this module can be imported, because its pickle refers to the
      class. Upstream VALIS 1.2.0 does not have it.

    """

    def __init__(self, src_f, channel=None, *args, **kwargs):
        """
        Parameters
        ----------
        src_f : str
            Path to slide

        channel : str, int
            Name or index of the channel. A name must be that of exactly one channel in the
            OME-XML. Case is ignored, but there is no search for similar names. An index is 0-based:
            the first channel is 0, not 1 as in marker tables that count from 1.

        """
        # Set before, because super().__init__ calls create_metadata
        self.channel = channel
        self.channel_index = None
        super().__init__(src_f, *args, **kwargs)

    def create_metadata(self):
        """Metadata of the file, reduced to the one channel

        Returns
        -------
        slide_meta : MetaData
            MetaData object containing metadata about the channel

        """
        channel_names = self._check_layout()
        self.channel_index = self._find_channel(channel_names)

        slide_meta = super().create_metadata()
        if slide_meta.is_rgb:
            raise self._error("VALIS takes this file for RGB", channel_names)

        slide_meta.n_channels = 1
        slide_meta.channel_names = [slide_meta.channel_names[self.channel_index]]
        level_0_wh = [int(n) for n in slide_meta.slide_dimensions[0]]
        slide_meta.original_xml = slide_io.create_ome_xml(slide_io.get_shape_xyzct(level_0_wh, 1),
                                                          slide_meta.bf_datatype,
                                                          is_rgb=False,
                                                          pixel_physical_size_xyu=slide_meta.pixel_physical_size_xyu,
                                                          channel_names=slide_meta.channel_names,
                                                          colormap=None).to_xml()

        return slide_meta

    def _error(self, reason, channel_names=None):
        msg = f"Cannot read channel {self.channel!r} of {self.src_f}: {reason}"
        if channel_names is not None:
            available = ", ".join(f"{i}: {name!r}" for i, name in enumerate(channel_names))
            msg += f". Available channels (0-based index: name): {available}"

        return ValueError(msg)

    def _check_layout(self):
        """Raise an error unless page i of the file is channel i

        Returns
        -------
        channel_names : list
            Names in the OME-XML, `None` for a channel without a name

        """
        vips_img = pyvips.Image.new_from_file(self.src_f)
        vips_fields = vips_img.get_fields()
        ome_obj = None
        if self.is_ome and not self.use_openslide and "image-description" in vips_fields:
            ome_obj = slide_io.get_ome_obj(vips_img.get("image-description"))

        if ome_obj is None or len(ome_obj.images) == 0:
            raise self._error("not an OME-TIFF")

        pixels = ome_obj.images[0].pixels
        n_channels = pixels.size_c
        channel_names = [channel.name for channel in pixels.channels]
        n_pages = vips_img.get("n-pages") if "n-pages" in vips_fields else 1
        one_page_per_channel = (len(ome_obj.images) == pixels.size_z == pixels.size_t == vips_img.bands == 1
                                and n_pages == n_channels)
        if not one_page_per_channel:
            raise self._error(f"expected one image with one z plane, one time point and one grey page per channel, "
                              f"but the file has {n_pages} page(s) with {vips_img.bands} band(s) and its OME-XML "
                              f"{len(ome_obj.images)} image(s), the first with {n_channels} channel(s), "
                              f"{pixels.size_z} z plane(s) and {pixels.size_t} time point(s)", channel_names)

        if len(channel_names) == 0:
            channel_names = [None] * n_channels
        if len(channel_names) != n_channels:
            raise self._error(f"the OME-XML describes {len(channel_names)} of {n_channels} channels", channel_names)

        # Pairs of channel and page. With one z plane and one time point, consecutive pages are consecutive channels
        channel_pages = set()
        for block in pixels.tiff_data_blocks:
            # Compare UUIDs, not file names, because the names in the OME-XML are out of date once a file is renamed
            if block.uuid is not None and (ome_obj.uuid is None or block.uuid.value.lower() != ome_obj.uuid.lower()):
                raise self._error(f"a `TiffData` entry of the OME-XML has the UUID {block.uuid.value} (file name in the entry: "
                                  f"{block.uuid.file_name}), but the file states no UUID of its own, so it cannot be told "
                                  f"whether the page is in this file" if ome_obj.uuid is None else
                                  f"the UUID in a `TiffData` entry of the OME-XML, {block.uuid.value} (file name in the entry: "
                                  f"{block.uuid.file_name}), is not the UUID of this file, {ome_obj.uuid}, so the page may be "
                                  f"in another file", channel_names)

            n_planes = block.plane_count
            if n_planes is None:
                # Defaults of the OME schema: one page if the first is given, otherwise all pages
                n_planes = 1 if "ifd" in block.model_fields_set else n_pages
            channel_pages.update((block.first_c + i, block.ifd + i) for i in range(n_planes))

        if len(pixels.tiff_data_blocks) > 0 and channel_pages != {(i, i) for i in range(n_channels)}:
            raise self._error(f"expected page i = channel i, but the OME-XML gives these pairs of channel and page: "
                              f"{sorted(channel_pages)}", channel_names)

        return channel_names

    def _find_channel(self, channel_names):
        """0-based index of `channel`"""
        if isinstance(self.channel, str) and self.channel != "":
            matches = [i for i, name in enumerate(channel_names)
                       if name is not None and name.upper() == self.channel.upper()]
            if len(matches) == 0:
                raise self._error("no channel has this name", channel_names)
            if len(matches) > 1:
                raise self._error(f"{len(matches)} channels have this name", channel_names)

            return matches[0]

        # bool is a subclass of int
        if isinstance(self.channel, numbers.Integral) and not isinstance(self.channel, bool):
            if not 0 <= self.channel < len(channel_names):
                raise self._error(f"the index must be from 0 to {len(channel_names) - 1}", channel_names)

            return int(self.channel)

        raise self._error("`channel` must be a name or 0-based index", channel_names)

    def _slide2vips_ome_one_series(self, level, *args, **kwargs):
        """Open the page of the channel. Level 0 is the page itself, level n is its SubIFD n - 1"""
        page = pyvips.Image.new_from_file(self.src_f, page=self.channel_index, subifd=level-1, access="random")

        return page.copy(interpretation="b-w")
