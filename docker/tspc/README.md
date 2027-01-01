# Container image of this fork

The image holds this VALIS fork and everything it needs, so that a registration runs without internet, with the image read-only and
as a normal user. The script that runs a registration is not in it; mount it. The design comes from `josenimo/valis` (`TSPC_CHANGES.md`).

## Load

The published images are for linux/amd64 and need no login. `<version>` is the version of the fork with `-` instead of `+`, and `-rc1`, `-rc2` ...
as long as it is a test version; the versions are listed under "Packages" of this repository on GitHub.

```bash
docker pull ghcr.io/lukashats/valis-tspc:<version>-cpu                # or -cuda, with CUDA 12.6
apptainer pull docker://ghcr.io/lukashats/valis-tspc:<version>-cuda   # not tested yet
```

**The CUDA image was not tested on a GPU yet.** Without a GPU it works on the CPU.

The images are built, checked and published by `.github/workflows/container.yml`, with the commands below. It only starts by hand (Actions >
Container > Run workflow) and publishes only if "publish" is ticked and both images passed the check. A published tag is never overwritten.
If only one of the two images got published, take the next `-rc` number; for a final version, first delete the published one on GitHub by hand.

## Build

From the root of the repository. With this command the files come from the commit whose hash is written into the image. So the hash
is the right one, and changes that are not committed cannot get in.

```bash
COMMIT=$(git rev-parse HEAD)
git archive "$COMMIT" pyproject.toml LICENSE.txt valis docker/tspc |
  docker buildx build --platform linux/amd64 --provenance=false --load -t valis-tspc:1.2.0-tspc.4-cpu \
    --label org.opencontainers.image.version=1.2.0-tspc.4 \
    --build-arg VALIS_COMMIT="$COMMIT" -f docker/tspc/Dockerfile -
```

For CUDA 12.6, add `--build-arg TORCH=cu126` and use another name. The build stops if the hash is missing, or if the Bio-Formats jar or
a weight file is not the pinned one. The name of the image is the version of the fork with `-` instead of `+`.

## Check

```bash
docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp -e HOME=/tmp --user 12345:12345 \
  valis-tspc:1.2.0-tspc.4-cpu python /opt/valis-image/check_image.py
```

It prints the versions and the commit, compares the packages, the CUDA version of torch, the jar, the weights and the files of VALIS
with what was pinned or installed, opens a small slide with OpenSlide, starts Java, loads the weights and registers two synthetic images
with a known deformation (rigid with `denoise_rigid=True`, then the default non-rigid step). It ends with `ok`, or with an error if
something does not hold, if something was written below `/opt` or into Java's download folders, if anything but a progress bar appears
on the error stream, or a line with a word like "warning" or "failed" on the normal output. One message is known and allowed: torch's
`Could not initialize NNPACK! Reason: Unsupported hardware` on a CPU that is not a real Intel/AMD one.

## Use

- Run it like the check: any user, no network, read-only. It needs a writable `/tmp`, `HOME` set to a writable folder, and a
  writable folder for the results. Without `--user`, it runs as root.
- `JAVA_HOME` and `TORCH_HOME` must keep the values of the image. If they are set from outside, Java does not start or the weights are
  not found. Apptainer passes on the variables of the host, so clear both there (not tested with Apptainer).
- It has no entrypoint: `docker run <image> <command>` runs the command.
- In the image are the weights of DISK, LightGlue and RAFT. DeDoDe and other models would have to be downloaded and fail offline.

## Files

| File | What |
|---|---|
| `Dockerfile` | the recipe; `Dockerfile.dockerignore` limits what enters a build from a folder (above, `git archive` does it) |
| `conda-linux-64.lock` | conda packages with checksums: Python, libvips, OpenSlide, Java, `ps` |
| `requirements.txt` | Python packages |
| `torch-cpu.txt`, `torch-cu126.txt` | torch and torchvision for `TORCH=cpu` or `TORCH=cu126` |
| `build-constraints.txt` | what pip builds the wheels of VALIS and pyvips with |
| `check_image.py` | the check, in the image as `/opt/valis-image/check_image.py` |

The versions are those of the environment in which the fork was validated on a Mac (Apple Silicon), with these differences:

- `libglib` and `glib-tools` are 2.90.1, not 2.90.0, because the Linux builds of libvips and pango need it.
- Bio-Formats is 8.5.0. On the Mac it was 9.0.0-rc2 whenever Java was started.
- In the CUDA image, torchvision is 0.29.1, not 0.29.2, which does not exist for CUDA 12.6. VALIS uses it only for RAFT.

To change a version, change it in these files, build, run the check and compare a registration again. A new `conda-linux-64.lock` comes
from the packages that we ask for directly. All others then get the newest versions that fit, so more than one version changes:

```bash
docker run --rm --platform linux/amd64 valis-tspc:1.2.0-tspc.4-cpu \
  micromamba create -n new --dry-run --json --override-channels -c conda-forge \
    python=3.10.22 libvips=8.18.7 openslide=4.0.1 openjdk=17.0.18 maven=3.10.0 procps-ng=4.0.6 pip |
  python3 -c 'import json, sys
print("@EXPLICIT")
for p in json.load(sys.stdin)["actions"]["LINK"]: print(p["url"] + "#sha256:" + p["sha256"])' > new.lock
```

## Licences

What the packages state about themselves; not legal advice. Everything in the CPU image is open source, except Intel's MKL, which is
built into `torch`. The CUDA image also holds NVIDIA's CUDA libraries, which are not open source either. Some parts are under the GPL or
AGPL: whoever passes the image on has to name the licence and where the source is.

| Licence | Parts |
|---|---|
| MIT | VALIS |
| GPL-2.0 or later | Bio-Formats, `fftw`, `poppler`, `x265`, `lzo`, `procps-ng`, `hicolor-icon-theme`; `poppler-data` in part (GPL-2.0 or GPL-3.0); `openjdk` with the Classpath exception |
| GPL-3.0 | `aicspylibczi` (or later), `readline`, `ld_impl_linux-64`; `libgcc`, `libgfortran`, `libgomp` and `libstdcxx` with the GCC exception |
| AGPL-3.0 | `ghostscript`, `imagemagick` |
| LGPL | `libvips`, `openslide`, `glib`, `gtk3`, `pango`, `cairo`, `libheif` and others |
| Apache-2.0 | the weights of DISK and LightGlue, `kornia`, `opencv-contrib-python-headless`, `simpleitk` and others |
| BSD-3-Clause | `torchvision` and its RAFT weights, `scipy`, `scikit-image` and others |
| NVIDIA's own ("NVIDIA Proprietary Software") | only in the CUDA image, as far as we found: the `nvidia-*` packages, except `nvidia-nvtx-cu12` (Apache-2.0); NVIDIA's programs and libraries in `triton/backends/nvidia` (`ptxas`, `nvdisasm`, `cuobjdump`, `libdevice`, CUPTI), although `triton` states MIT, and in `torchvision.libs` (`libnvjpeg`, `libcudart`), although `torchvision` states BSD. Most `nvidia-*` packages have the text as `License.txt` in their `.dist-info` folder. `cuda-toolkit` states no licence |
| Debian's, in `/usr/share/doc/*/copyright` | the base image (Debian 13), with GPL parts such as `bash` and `coreutils` |

The other packages are under MIT, BSD, MPL, EPL and similar licences. The exact versions are in `conda-linux-64.lock` (with download
addresses), `requirements.txt` and `torch-*.txt` (from PyPI and the address in the file, which leads to pypi.nvidia.com for the `nvidia-*`
packages) and the `Dockerfile` (Bio-Formats, the weights, the base image). The source of this fork is this repository; the commit is in the image.

## Limits

- Only linux/amd64. `aicspylibczi` has no linux/arm64 wheel.
- Tested on a Mac under Docker's translation of Intel/AMD programs. Not tested: a real Intel/AMD computer, Apptainer.
- The CUDA variant was only tested on a CPU: the check above, and one registration, which gave the same errors as the CPU image. No GPU was
  tested.
- The micro-rigid step gives slightly different results on Linux than on a Mac, also in a linux/arm64 container; the reason is not known. In
  the registration that we compared, the error measured at the same landmarks agreed within 0.5 µm. Away from the landmarks,
  the two results differ more.
