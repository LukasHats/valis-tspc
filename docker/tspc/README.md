# Container image of this fork

The image holds this VALIS fork and everything it needs, so that a registration runs without internet, with the image read-only and
as a normal user. The script that runs a registration is not in it; mount it. The design comes from `josenimo/valis` (`TSPC_CHANGES.md`).

## Build

From the root of the repository. With this command the files come from the commit whose hash is written into the image. So the hash
is the right one, and changes that are not committed cannot get in.

```bash
COMMIT=$(git rev-parse HEAD)
git archive "$COMMIT" pyproject.toml LICENSE.txt valis docker/tspc |
  docker buildx build --platform linux/amd64 --provenance=false --load -t valis-tspc:1.2.0-tspc.4-cpu \
    --build-arg VALIS_COMMIT="$COMMIT" -f docker/tspc/Dockerfile -
```

For CUDA 13.2, add `--build-arg TORCH=cu132` and use another name. The build stops if the hash is missing, or if the Bio-Formats jar or
a weight file is not the pinned one. The name of the image is the version of the fork with `-` instead of `+`.

## Check

```bash
docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp -e HOME=/tmp --user 12345:12345 \
  valis-tspc:1.2.0-tspc.4-cpu python /opt/valis-image/check_image.py
```

It prints the versions and the commit, compares the packages, the jar, the weights and the files of VALIS with what was pinned or
installed, opens a small slide with OpenSlide, starts Java, loads the weights and registers two synthetic images with a known
deformation (rigid with `denoise_rigid=True`, then the default non-rigid step). It ends with `ok`, or with an error if something does
not hold, if something was written below `/opt` or into Java's download folders, if anything but a progress bar appears on the
error stream, or a line with a word like "warning" or "failed" on the normal output. One message is known and allowed: torch's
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
| `torch-cpu.txt`, `torch-cu132.txt` | torch and torchvision for `TORCH=cpu` or `TORCH=cu132` |
| `build-constraints.txt` | what pip builds the wheels of VALIS and pyvips with |
| `check_image.py` | the check, in the image as `/opt/valis-image/check_image.py` |

The versions are those of the environment in which the fork was validated on a Mac (Apple Silicon), with two differences:

- `libglib` and `glib-tools` are 2.90.1, not 2.90.0, because the Linux builds of libvips and pango need it.
- Bio-Formats is 8.5.0. On the Mac it was 9.0.0-rc2 whenever Java was started.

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

## Limits

- Only linux/amd64. `aicspylibczi` has no linux/arm64 wheel.
- Tested on a Mac under Docker's translation of Intel/AMD programs. Not tested: a real Intel/AMD computer, Apptainer.
- The CUDA variant was never built; only its versions were resolved. No GPU was tested.
- The micro-rigid step gives slightly different results on Linux than on a Mac, also in a linux/arm64 container; the reason is not known. In
  the registration that we compared, the error measured at the same landmarks agreed within 0.5 µm. Away from the landmarks,
  the two results differ more.
