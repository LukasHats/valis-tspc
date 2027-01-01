# Changes against upstream VALIS

The changes on the branch `fixes` against upstream VALIS 1.2.0 (`MathOnco/valis`, commit `325828c`): all borrowed
commits, and our own commits that change VALIS code, its version or the container image, oldest first. Our commits that only
change this file or our own tests (`tests/tspc/`) are not listed.
The list keeps track of our patches when they are rebased onto a new VALIS release.

## Borrowed from `josenimo/valis`

Cherry-picked with `git cherry-pick -x`, authors and messages unchanged. "Fix n" is the number used in that fork.

| Commit | Original | What and why |
|---|---|---|
| `cf2ff84` | `79111e0` | Tests only: scaffold in `tests/histo/` with synthetic images. Also set the version to 1.2.1, replaced below |
| `eac4dc5` | `d350cb3` | Fix 11: per-axis scale through `AffineTransform`; scikit-image 0.26 raises on an array scale in `SimilarityTransform` |
| `5220b8b` | `c64004e` | Fix 1: large non-rigid registration (used by `register_micro`) warps each slide with its own field; it used the last slide's field for all |
| `7fe1717` | `f90fed1` | Fix 2: tiled micro-registration without a mask keeps its fields; it raised `UnboundLocalError` |
| `875dc2e` | `474a635` | Fix 4: an error in a tile is raised at once; it was returned and the run failed later on the missing tile |
| `24c04f6` | `4274474` | Fix 3: the RGB tile edge test runs only if both tiles are RGB; an H&E tile against a grey tile raised `AxisError` |
| `46a65d7` | `5bd8294` | Fix 5: `measure_error` drops the reference's zero field if it is on another grid, and raises if that field is not zero; padding it crashed on whole slides |
| `22b1942` | `c124941` | Tests only: stricter tests of fixes 1 and 2 |
| `9dbdbb1` | `0172237` | Tests only: the test of fix 4 no longer depends on the number of CPUs |
| `034bdc4` | `097a1ca` | Docstring and test comment of fix 5: it acts after every non-rigid `register()`, not only after tiled micro-registration |
| `904c8f5` | `5c3194d` | Fix 6: worker pools use `SLURM_CPUS_PER_TASK` (at least 2); they counted every core of a shared node |
| `bd37d67` | `d6b14bf` | Fix 9: rigid-only registration finishes; `cleanup` raised `AttributeError` and `register()` returned `None, None, None` |
| `2e882a1` | `2f74d97` | Fix 10: a read-only install skips saving the Bio-Formats list with a warning; it raised `OSError` |
| `cd3cdf9` | `414065c` | Fix 7: tensors go to the CPU before `.numpy()`, which raises on a CUDA tensor (upstream PR #239) |
| `559f89c` | `b1e8efd` | Fix 8: LightGlue inputs are cast to float32; float64 inputs raised a dtype error |
| `e93bfc0` | `2c8003d` | GPU transfers that PR #239 missed (DeDoDe, brute-force rotation) |
| `6721140` | `5a30c83` | Taken after `1.2.0+tspc.3`. The shipped list of file extensions that Bio-Formats can read is the one of Bio-Formats 8.5.0, with six more extensions |
| `4d28fff` | `bc52abb` | Taken after `1.2.0+tspc.3`. The Java start saves this list only if it differs from the file; it rewrote the file on every start. On a read-only install with an equal list, the warning of `2e882a1` no longer appears. More tests: `tests/tspc/test_bf_formats.py` |
| `bcd18d4` | `d51d758` | Taken after `1.2.0+tspc.4`. Container image, in `docker/histo/`: one Dockerfile for CPU and CUDA, Bio-Formats and weights inside, a check that runs offline |
| `a39c719` | `65196c6` | Taken after `1.2.0+tspc.4`. The image records its versions; the check fails if the Bio-Formats list could not be saved |
| `7406c33` | `436c6a9` | Taken after `1.2.0+tspc.4`. `ps` in the image: Nextflow runs it in every task |

## Our own

A commit cannot contain its own hash, so later commits are named by their subject.

| Commit | What and why |
|---|---|
| `f551919` | Version `1.2.0+tspc.1`: VALIS 1.2.0 plus selected fixes, not the 1.2.1 of `josenimo/valis` |
| `Read full-size displacement fields once` | `Slide.get_bk_dxdy` and `get_fwd_dxdy` compare rows and columns of the stored field with the full grid; they compared rows only. After `register_micro()` in memory, on a non-square grid, the full-size field was embedded a second time at the mask box offset. After `register()`, if the grid is square and the mask box spans its full height, the cropped field was returned without being embedded. Tests: `tests/tspc/test_displacement_fields.py` |
| `measure_error: convert with the reference's pixel size` | The `*_D` columns are converted to physical units with the reference's resolution; they used the moving slide's, although the distances are in level-0 px of the reference. No change for slides with equal pixel size. The `*_rTRE` columns are unchanged. Tests: `tests/tspc/test_error_units.py` |
| `Limit the canvas of the rigid re-matching` | New parameter `max_rigid_canvas_px` of `Valis`, default `None` (no limit). Before the rigid step matches a second time, it warps the moving image with a first fit; nothing limited the size of that image, so a wrong first fit could use up the memory. With a limit N, the registration fails with a message before the warp if height x width is more than N squared. Tests: `tests/tspc/test_rigid_canvas.py` |
| `Denoise before the rigid step with a given weight` | New parameters of `Valis`: `rigid_denoise_weight` (default `None`: estimated by VALIS) and `renormalize_after_denoise` (default `False`). They act only with `denoise_rigid=True`. VALIS always estimated the weight from the noise and did not normalize the denoised images together again. With weight 0.05 and the normalization, the rigid step gets the same images as with the function by which our script replaced `Valis.denoise_images`. `processed_img` stays as it is without denoising. Tests: `tests/tspc/test_rigid_denoise.py` |
| `Version 1.2.0+tspc.2` | The version that has `max_rigid_canvas_px`, `rigid_denoise_weight` and `renormalize_after_denoise` |
| `Reader for one channel of an OME-TIFF` | New module `valis/channel_reader.py` with the class `SingleChannelReader`, for `Valis.register(reader_dict={file: (SingleChannelReader, {"channel": name or 0-based index})})`. The slide is registered by this channel without a copy of it, and to read pixels only the pages of this channel are opened; `VipsSlideReader`, which VALIS uses otherwise for such files, opens those of all channels. Names match exactly, ignoring case. Files in which page i is not channel i are refused, as far as the `TiffData` entries of the OME-XML say so, and also if one of them has a UUID that is not the one of the file: that page may be in another file, or, if the file states no UUID of its own, it cannot be told whether the page is in this file. A registrar made with it shows the slide with one channel, and its pickle can only be loaded with this fork. Tests: `tests/tspc/test_channel_reader.py` |
| `Stop if a slide can't be opened` | `Valis.create_img_reader_dict` raises an error that names the file and has the message of the reader. `BioFormatsSlideReader` catches its own error, and `CziJpgxrReader` an error while it reads its metadata; the error then says that this reader did not open the file, and the message of the reader is only in the warning that it prints. A `.czi` that cannot be read at all raises in `CziJpgxrReader`, and the error has the message of the reader. VALIS printed a warning and carried on: if the slide was the first one, the run ended in an unrelated `UnboundLocalError`; if not, the slide got the reader of the slide before it, so with two slides one was registered to itself. A reader object or a class without arguments in `reader_dict` is now used for every slide. For the first slide, only a reader object worked; a class was taken as the reader without opening the slide. For a later slide, the class of the slide before was used in place of either. `register()` handles errors as before. Tests: `tests/tspc/test_reader_errors.py` |
| `Check the values of our parameters` | `Valis(...)` raises a `ValueError` if `max_rigid_canvas_px` or `rigid_denoise_weight` is neither `None` nor a positive number, or if `renormalize_after_denoise` is `True` and `norm_method` is `None`. Most such values made `register()` fail during the run; a negative limit acted like the positive one, and NaN like no limit. Registrars are not checked when they are loaded. Tests: `tests/tspc/test_parameter_checks.py` |
| `Version 1.2.0+tspc.3` | The version that has `SingleChannelReader`, stops if a slide can't be opened and checks the values of our parameters |
| `Review of 1.2.0+tspc.3: readers that hide their error, channels in other files, more tests` | Adds to the two entries above on the reader and on slides that can't be opened, which describe the result: a reader without metadata counts as one that did not open the file, the error names the reader class, and `SingleChannelReader` checks the UUIDs. The version stays the same. Tests: `tests/tspc/test_reader_errors.py`, `tests/tspc/test_channel_reader.py` |
| `Reader texts: say what is known about the UUIDs` | Texts only: the error and the docstring of `SingleChannelReader` tell a file that states no UUID of its own from one whose UUID differs from that of a `TiffData` entry; the error claimed a page in another file for both. The same files are refused. Tests: `tests/tspc/test_channel_reader.py` |
| `Version 1.2.0+tspc.4` | The version that ships the format list of Bio-Formats 8.5.0 and saves the list only if it changed |
| `Move histo's image recipe to docker/tspc` | `docker/histo/` becomes `docker/tspc/`, unchanged |
| `Image recipe for this fork` | The versions of our validated environment (Python 3.10) instead of those of `josenimo/valis`, all pinned; only linux/amd64; Bio-Formats from its GitHub release; weights with checksums; the commit is recorded; CUDA 13.2 instead of 13.0, because torchvision 0.29.2 has no wheel for 13.0; no pytest in the image; no entrypoint. Users who are not root can import VALIS, as after `f654e1c` of that fork, which we did not take because it also changes files that we do not have |
| `Check the image against the pinned versions` | `check_image.py` also compares the packages, the jar, the weights and the installed files of VALIS with their pins or hashes, opens a slide with OpenSlide, loads the weights, compares the format list of the running Bio-Formats with ours, registers with `denoise_rigid` and the default non-rigid step, and fails on every message on the error stream (but progress bars and one line of torch), on lines with words like "failed" on the normal output, and on everything written below `/opt` or downloaded for Java |
| `README of the image` | `docker/tspc/README.md` |
| `Image with CUDA 12.6, workflow that builds and publishes the images` | CUDA 12.6 replaces 13.2, which was never built; torch stays 2.14.1, torchvision is 0.29.1 in the CUDA image, because 0.29.2 has no wheel for 12.6. `check_image.py` compares the CUDA version of torch with the variant. Labels for the source, the version and the licences. `.github/workflows/container.yml` builds and checks both images on GitHub, only when started by hand, and publishes them only if that is ticked. The CPU image has the same packages as before |
