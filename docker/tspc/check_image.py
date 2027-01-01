"""Check the image: versions, pinned files, OpenSlide, the Java start, a registration. How to run it: README.md

Stops with an error if something does not hold, if something was written below /opt or downloaded for Java, if there is any
message on the error stream, or a line with a word like "failed" on the normal output. The checks run in a second process, so that
this one also sees what libraries print by themselves.
"""

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import distribution, distributions, version
from pathlib import Path

IMAGE = Path("/opt/valis-image")
CHECKPOINTS = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints"
# sha256, as in the Dockerfile
JAR = "c6e60665d53a334b66e4d635340151f403dfe57a64704c573dd4c03b873befb9"
WEIGHTS = {
    "depth-save.pth": "9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe",
    "disk_lightglue_v0-1_arxiv-pth": "b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335",
    "raft_large_C_T_SKHT_V2-ff5fadd5.pth": "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322",
}
# All that may be on the error stream: progress bars, and a line that torch prints for a convolution if the CPU is not a real
# Intel/AMD one, e.g. under Docker's translation on a Mac.
PROGRESS = re.compile(r"[A-Za-z |:-]*\d+%\|[^|\n]*\| \d+/\d+ \[[^]\n]*\]")
KNOWN = re.compile(r"\[W[\d .:]+ NNPACK\.cpp:\d+\] Could not initialize NNPACK! Reason: Unsupported hardware\.")
# VALIS also prints to the normal output, e.g. "Measuring error". There, only these words count.
SUSPICIOUS = re.compile(r"warn|fail|cannot|could not|unable to|download|traceback|read-only", re.IGNORECASE)


def snapshot(folders):
    """Size and time of all files, folders and links. Links are not followed: one may point to nothing."""
    paths = [p for folder in folders for p in (folder, *folder.rglob("*")) if os.path.lexists(p)]
    return {(str(p), p.lstat().st_size, p.lstat().st_mtime_ns) for p in paths}


def check_installation():
    dist = distribution("valis-wsi")
    folder = Path(dist.locate_file("valis"))
    print("fork", dist.version, "| commit", (IMAGE / "commit.txt").read_text().strip(), "|", folder)
    assert "editable" not in (dist.read_text("direct_url.json") or ""), "the fork is not installed as a normal package"

    def name(s):
        return re.sub(r"[-_.]+", "-", s).lower()

    lines = "\n".join((IMAGE / f).read_text() for f in ("requirements.txt", "torch.txt")).splitlines()
    pins = {name(line.split("==")[0]): line.split("==")[1] for line in lines if "==" in line and line[0] != "#"}
    conda = {p.stem for p in Path("/opt/conda/conda-meta").glob("*.json")}
    locked = set(re.findall(r"/([^/]+)\.(?:conda|tar\.bz2)#", (IMAGE / "conda-linux-64.lock").read_text()))
    from_conda = {name(p.rsplit("-", 2)[0]) for p in conda}
    installed = {name(d.metadata["Name"]): d.version for d in distributions()}
    installed = {n: v for n, v in installed.items() if n in pins or n not in from_conda | {"valis-wsi"}}
    assert conda == locked, conda ^ locked
    assert installed == pins, set(installed.items()) ^ set(pins.items())
    print(len(conda), "conda and", len(pins), "Python packages, all in the pinned versions")
    for pkg in ("torch", "torchvision", "kornia", "numpy", "scipy", "scikit-image", "opencv-contrib-python-headless", "pyvips"):
        print("  ", pkg, version(pkg))
    # Nextflow runs `ps` in every task container and fails the task without it.
    for tool in ("bash", "ps"):
        assert shutil.which(tool), f"no {tool} in the image: Nextflow tasks would fail"

    # Checked before VALIS is imported, which would download what is missing.
    jar = folder / "bioformats_package.jar"
    for f, sha256 in {jar: JAR, **{CHECKPOINTS / w: s for w, s in WEIGHTS.items()}}.items():
        assert f.is_file(), f"missing {f}"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sha256, f"not the pinned file: {f}"
    # pip recorded a hash for each file that it installed.
    for f in dist.files:
        digest = base64.urlsafe_b64encode(hashlib.sha256(f.locate().read_bytes()).digest()).decode().rstrip("=")
        assert f.hash is None or f.hash.value == digest, f"changed since the installation: {f.locate()}"
    print("the jar and the weights are the pinned files, VALIS is as pip installed it")
    return folder, jar


def check_openslide(slide_io, tmp):
    import numpy as np
    import pyvips
    import tifffile

    print("libvips", ".".join(str(pyvips.version(i)) for i in range(3)), "| conda", *(
        p.stem for p in Path("/opt/conda/conda-meta").glob("openslide-*.json")))
    assert pyvips.type_find("VipsForeignLoad", "openslideload"), "libvips was built without OpenSlide"
    # A small file with the layout of an Aperio slide. Without OpenSlide, libvips would open it as a plain TIFF.
    f = str(tmp / "slide.svs")
    tifffile.imwrite(f, np.full((512, 512, 3), 200, np.uint8), photometric="rgb", tile=(256, 256), metadata=None,
                     description="Aperio Image Library v1.0\n512x512 [0,0 512x512] (256x256)|AppMag = 40|MPP = 0.25")
    loader, reader = pyvips.Image.new_from_file(f).get("vips-loader"), slide_io.get_slide_reader(f)
    print("an .svs file is opened by", loader, "and", reader.__name__)
    assert loader == "openslideload" and reader is slide_io.VipsSlideReader


def check_java(slide_io, jar):
    import jpype

    shipped = Path(slide_io.BF_FORMAT_F).read_text()
    slide_io.init_jvm()
    running = "".join(f"{x}\n" for x in slide_io.BF_READABLE_FORMATS)
    print("Java", jpype.java.lang.System.getProperty("java.version"), "| Bio-Formats", slide_io.get_bioformats_version(),
          "|", jpype.getClassPath())
    assert str(jar) in jpype.getClassPath(), "Java did not start from the bundled jar"
    assert running == shipped, "the format list of the running Bio-Formats is not the shipped one"


def check_registration(registration, tmp):
    """The rigid step on denoised images and VALIS's default non-rigid step, on two images with a known deformation."""
    import numpy as np
    import tifffile
    from scipy.ndimage import gaussian_filter, map_coordinates

    def in_grey(xy):                                                   # where a point of the H&E is in the grey image
        return xy + [23, 17] + 5 * np.sin(xy[..., ::-1] / 40)

    # One textured field, seen as a grey (IF-like) and as a deformed RGB (H&E-like) image.
    rng = np.random.default_rng(0)
    field = gaussian_filter(rng.random((600, 600)), 3) + gaussian_filter(rng.random((600, 600)), 10)
    field = (field - field.min()) / np.ptp(field)
    # VALIS masks out background, so the texture sits in a lobed (non-convex) tissue blob.
    yy, xx = np.mgrid[:600, :600] - 290.0
    theta = np.arctan2(yy, xx)
    field *= np.hypot(yy, xx) < 160 + 40 * np.sin(3 * theta) + 25 * np.cos(5 * theta)
    grey = (field[:512, :512] * 255).astype(np.uint8)
    he_xy = np.stack(np.meshgrid(np.arange(512.0), np.arange(512.0)), -1)
    deformed = map_coordinates(field, np.moveaxis(in_grey(he_xy)[..., ::-1], -1, 0), order=1)
    rgb = (255 - deformed[..., None] * np.array([60, 140, 90])).astype(np.uint8)
    src = tmp / "src"
    src.mkdir()
    tifffile.imwrite(src / "if.tif", grey)
    tifffile.imwrite(src / "he.tif", rgb, photometric="rgb")

    registrar = registration.Valis(
        str(src),
        str(tmp / "out"),
        reference_img_f=str(src / "if.tif"),
        align_to_reference=True,
        denoise_rigid=True,
        max_non_rigid_registration_dim_px=512,
    )
    _, non_rigid, _ = registrar.register()
    assert non_rigid is not None, "register() failed; see the message above"
    he, ref = registrar.get_slide("he"), registrar.get_slide("if")
    xy = he_xy[160:400:40, 160:400:40].reshape(-1, 2)
    errors = [np.linalg.norm(he.warp_xy_from_to(xy, ref, non_rigid=n) - in_grey(xy), axis=1) for n in (False, True)]
    print("median error (px) after the rigid step %.2f, after the non-rigid step %.2f" % tuple(np.median(errors, axis=1)))
    assert errors[0].max() < 10, errors[0]                             # the images are 29 px apart, the deformation is up to 7
    assert np.median(errors[1]) < 1, errors[1]


def checks():
    folder, jar = check_installation()

    import torch
    import valis
    from valis import non_rigid_registrars, registration, slide_io     # loads DISK and LightGlue

    assert valis.__version__ == version("valis-wsi") and Path(valis.__file__).parent == folder
    # torch.txt has e.g. torch==2.14.1+cu126 or torch==2.14.1+cpu
    variant = re.search(r"^torch==.*\+(\w+)$", (IMAGE / "torch.txt").read_text(), re.MULTILINE)[1]
    cuda = None if variant == "cpu" else f"{variant[2:-1]}.{variant[-1]}"
    print("Python", sys.version.split()[0], "| CUDA of torch", torch.version.cuda, "| CUDA available", torch.cuda.is_available())
    assert torch.version.cuda == cuda, f"torch was built for CUDA {torch.version.cuda}, the image is for {cuda}"
    non_rigid_registrars.RAFTWarper()                                  # loads RAFT
    with tempfile.TemporaryDirectory() as tmp:
        check_openslide(slide_io, Path(tmp))
        check_java(slide_io, jar)
        check_registration(registration, Path(tmp))
    registration.kill_jvm()


if __name__ == "__main__":
    if sys.argv[1:] == ["checks"]:
        checks()
        sys.exit()
    home = Path.home()
    if not os.access(home, os.W_OK):
        sys.exit(f"FAILED: the home folder {home} is not writable. Set HOME to a folder that is, e.g. with -e HOME=/tmp")
    folders = [Path("/opt"), home / ".m2", home / ".jgo", home / ".cache/cjdk"]     # the image, the download caches for Java
    before = snapshot(folders)
    out = subprocess.run([sys.executable, __file__, "checks"], capture_output=True, text=True)
    written = {f for f, *_ in before ^ snapshot(folders)}
    print(out.stdout)
    print("known, no problem:", KNOWN.findall(out.stderr))
    messages = [line for line in KNOWN.sub("", PROGRESS.sub("", out.stderr)).splitlines() if line.strip()]
    messages += [line for line in out.stdout.splitlines() if SUSPICIOUS.search(line)]
    if out.returncode or messages or written:
        sys.exit("\n".join([f"FAILED (exit code {out.returncode})", *messages, *(f"written: {f}" for f in sorted(written))]))
    print("ok")
