# check=skip=FromPlatformFlagConstDisallowed
# VALIS (this fork) with everything it needs to run offline, read-only and as any user. How to build and use it: README.md
# Only linux/amd64: aicspylibczi has no linux/arm64 wheel, and the pins below are for amd64.
FROM --platform=linux/amd64 mambaorg/micromamba:2.10.0@sha256:e1476182cd40eb1f7c0cfae4adec9bfd78f3d7f05c61368306abfdc8939c1198

USER root
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# cpu or cu126: which torch-<TORCH>.txt is installed.
ARG TORCH=cpu

# Apptainer and Nextflow skip entrypoints, so nothing activates the conda environment: PATH does it.
# Apptainer mounts the user's home folder: PYTHONNOUSERSITE keeps packages in ~/.local from replacing the pinned ones.
ENV PATH=/opt/conda/bin:$PATH \
    JAVA_HOME=/opt/conda/lib/jvm \
    TORCH_HOME=/opt/torch \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1

# The versions stay in the image, for check_image.py.
COPY docker/tspc/conda-linux-64.lock docker/tspc/requirements.txt docker/tspc/build-constraints.txt /opt/valis-image/
COPY docker/tspc/torch-${TORCH}.txt /opt/valis-image/torch.txt

# Python, libvips with OpenSlide, Java, ps. The font cache that the installation leaves is not valid; without fc-cache, the first
# use as root would write a new one. The base image leaves some folders writable for everyone.
# In every step, /root/.cache is a mount: what lands there does not stay in the image.
RUN --mount=type=tmpfs,target=/root/.cache test "$(uname -m)" = x86_64 \
    && micromamba install -y -n base -f /opt/valis-image/conda-linux-64.lock \
    && fc-cache \
    && rm -rf /opt/conda/pkgs /root/.mamba \
    && chmod -R go-w /opt/conda /home /etc/arg_mamba_user

# The Python packages. Only wheels, except pyvips, which has none.
# mkdir: ADD below would create the folder with the permissions 644 of the file, and then only root could open it.
RUN --mount=type=tmpfs,target=/root/.cache pip install --no-cache-dir --only-binary=:all: --no-binary=pyvips \
        --build-constraint /opt/valis-image/build-constraints.txt \
        -r /opt/valis-image/requirements.txt -r /opt/valis-image/torch.txt \
    && mkdir -p /opt/torch/hub/checkpoints

# The weights of DISK, LightGlue and RAFT, under the names that kornia and torchvision look for in TORCH_HOME.
ADD --chmod=644 --checksum=sha256:9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe \
    https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth \
    /opt/torch/hub/checkpoints/depth-save.pth
ADD --chmod=644 --checksum=sha256:b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335 \
    https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth \
    /opt/torch/hub/checkpoints/disk_lightglue_v0-1_arxiv-pth
ADD --chmod=644 --checksum=sha256:ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322 \
    https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth \
    /opt/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth

# VALIS itself. Bind mount, not COPY: the source does not stay in a layer.
RUN --mount=type=tmpfs,target=/root/.cache --mount=type=bind,source=.,target=/src,rw \
    pip install --no-cache-dir --no-deps --build-constraint /opt/valis-image/build-constraints.txt /src \
    && pip check

# VALIS starts Java with a jar that lies next to slide_io.py. Without it, it would download Java and Bio-Formats at run time.
ADD --chmod=644 --checksum=sha256:c6e60665d53a334b66e4d635340151f403dfe57a64704c573dd4c03b873befb9 \
    https://github.com/ome/bioformats/releases/download/v8.5.0/bioformats_package.jar \
    /opt/conda/lib/python3.10/site-packages/valis/bioformats_package.jar

COPY docker/tspc/check_image.py /opt/valis-image/

# The commit that VALIS was built from. The build stops if it is not given.
ARG VALIS_COMMIT
RUN --mount=type=tmpfs,target=/root/.cache [[ "${VALIS_COMMIT:-}" =~ ^[0-9a-f]{40}$ ]] || { echo "give the full hash: --build-arg VALIS_COMMIT=... (README.md)"; exit 1; }; \
    echo "$VALIS_COMMIT" > /opt/valis-image/commit.txt \
    && chmod -R go-w /opt/valis-image

# The empty labels would otherwise describe the base image. The version comes with the build command (README.md).
# licenses: VALIS, then the main other ones of both variants; the list is in README.md.
LABEL org.opencontainers.image.title=valis-tspc \
      org.opencontainers.image.description="VALIS fork with its dependencies, for offline use. The CUDA variant also holds libraries under NVIDIA's own licence" \
      org.opencontainers.image.revision=$VALIS_COMMIT \
      org.opencontainers.image.version="" \
      org.opencontainers.image.created="" \
      org.opencontainers.image.source=https://github.com/LukasHats/valis-tspc \
      org.opencontainers.image.url="" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0 AND BSD-3-Clause AND LGPL-2.1-or-later AND GPL-2.0-or-later AND GPL-3.0-or-later AND AGPL-3.0-only"

# No entrypoint: the image runs the command that it is given.
ENTRYPOINT []
CMD ["bash"]
