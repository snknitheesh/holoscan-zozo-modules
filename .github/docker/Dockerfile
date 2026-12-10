# syntax=docker/dockerfile:1

# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0
#
# The CI and development image for every lane: x86_64 with a discrete GPU, and
# Jetson Thor and Jetson Orin (JetPack 7.2, aarch64). One Dockerfile for linux/amd64 and
# linux/arm64: NVIDIA's CUDA 13.2 image, plus the Holoscan SDK 5.1.0 Debian
# packages and Python bindings, TensorRT for CUDA 13.2, VPI 4, CMake 4 and the
# Holoscan CLI. A CUDA 13.2 user space needs a driver for CUDA 13.2: R595 or newer
# with a discrete GPU, and JetPack 7.2 (L4T R39.2) on Jetson. See .github/RUNNERS.md
# for why this is not the official SDK image.
#
#   docker build --force-rm -f .github/docker/Dockerfile -t holoscan-modules-ci:local \
#     .github/docker
#
# Published as ghcr.io/snknitheesh/holoscan-zozo-modules. Run it with `--gpus all` on
# x86_64, and with `--runtime nvidia --privileged` and without DISPLAY on Jetson.

ARG BASE_IMAGE=nvcr.io/nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/snknitheesh/holoscan-zozo-modules" \
      org.opencontainers.image.description="Build and test environment for Holoscan SDK 5.1 Modules: CUDA 13.2, Holoscan SDK 5.1.0, TensorRT, VPI 4 and CMake 4, for x86_64 and Jetson Thor and Jetson Orin with JetPack 7.2." \
      org.opencontainers.image.licenses="Apache-2.0 AND LicenseRef-NVIDIA-Proprietary"

ARG DEBIAN_FRONTEND=noninteractive
# A failing command anywhere in a pipe fails the build.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Set by BuildKit to the platform being built, and unset by Docker's legacy builder.
# The packages below are picked from the image's own architecture, which must agree
# with it when it is set.
ARG TARGETARCH

# The base image's CUDA forward-compatibility driver (cuda-compat, in
# /usr/local/cuda/compat) goes: every lane has a driver for CUDA 13.2, so nothing
# needs it, and on JetPack 7.2 the NVIDIA Container Toolkit's cuda-compat hook
# (1.19) fails to read the 13.2 one and refuses to start the container at all.
RUN set -eux; \
    packages="$(dpkg-query -W -f '${Package}\n' 'cuda-compat-*')"; \
    test -n "${packages}"; \
    printf '%s\n' "${packages}" | xargs dpkg --purge; \
    if [ -n "$(find /usr/local -path '/usr/local/cuda*/compat/libcuda.so*')" ]; then \
      echo "a CUDA forward-compatibility driver is left in /usr/local/cuda*/compat" >&2; exit 1; \
    fi

# NVIDIA's Jetson package repository, release r39.2 (JetPack 7.2): its x86_64/noble
# component on amd64, for VPI; on arm64 its common component, for VPI and TensorRT,
# whose Jetson builds support every Jetson GPU (the CUDA repository's sbsa TensorRT
# does not support Orin's SM 87). The build accepts the repository's signing key only
# with the fingerprint below, and apt verifies every package against that key.
# The fingerprint's awk reads all of gpg's output: under pipefail, exiting at the first
# match could fail gpg, and the build, on EPIPE.
ARG JETSON_REPOSITORY_RELEASE=r39.2
ARG JETSON_REPOSITORY_FINGERPRINT=3C6D1FF3100C8C3ABB0869C0E6543461A9996195
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    if [ -n "${TARGETARCH:-}" ] && [ "${TARGETARCH:-}" != "${arch}" ]; then \
      echo "TARGETARCH ${TARGETARCH:-} does not match the image's architecture ${arch}" >&2; exit 1; \
    fi; \
    case "${arch}" in \
      amd64) component=x86_64/noble ;; \
      arm64) component=common ;; \
      *) echo "unsupported architecture ${arch}" >&2; exit 1 ;; \
    esac; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl gnupg; \
    GNUPGHOME="$(mktemp -d)"; \
    export GNUPGHOME; \
    key="${GNUPGHOME}/nvidia-jetson.asc"; \
    curl -fsSL https://repo.download.nvidia.com/jetson/jetson-ota-public.asc -o "${key}"; \
    keys="$(gpg --show-keys --with-colons "${key}" | awk -F: '$1 == "pub"' | wc -l)"; \
    fingerprint="$(gpg --show-keys --with-colons "${key}" | awk -F: '$1 ~ /^fp/ && !n++ { print $10 }')"; \
    if [ "${keys}" != 1 ] || [ "${fingerprint}" != "${JETSON_REPOSITORY_FINGERPRINT}" ]; then \
      echo "unexpected Jetson repository signing key: ${keys} key(s), ${fingerprint}" >&2; exit 1; \
    fi; \
    gpg --dearmor < "${key}" > /usr/share/keyrings/nvidia-jetson.gpg; \
    rm -rf "${GNUPGHOME}"; \
    echo "deb [signed-by=/usr/share/keyrings/nvidia-jetson.gpg] https://repo.download.nvidia.com/jetson/${component} ${JETSON_REPOSITORY_RELEASE} main" \
      > /etc/apt/sources.list.d/nvidia-jetson.list; \
    rm -rf /var/lib/apt/lists/*

# Holoscan SDK 5.1.0 from NVIDIA's ubuntu2404 CUDA repository (x86_64 or sbsa), each
# package checked against its SHA-256 from that repository's index. The packages
# depend on CUDA 13, not on one minor release, and run on the CUDA 13.2 user space.
# TensorRT (for the inference component, with its headers and trtexec) is pinned per
# architecture to its newest CUDA 13.2 build: on amd64 from the CUDA repository, on
# arm64 from the Jetson repository above. VPI 4 is pinned too; on Jetson it links
# Jetson Linux's own libraries (libnvrm_*, libnvmedia, libnvbufsurface, libnvvic,
# libnvos, the EGL driver), which the nvidia runtime mounts from the board: there,
# building against VPI, not only running it, needs `--runtime nvidia`. It also needs
# the EGL loader (libegl1). The NVIDIA Vulkan driver that HoloViz renders with, which
# the nvidia runtime mounts from the host, needs libX11 and libXext even when it renders
# offscreen; without them Vulkan finds no driver. apt verifies every package against
# the key of its repository.
ARG HOLOSCAN_REPOSITORY=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404
# The core package is at revision -2 of 5.1.0.1.0, the others at -1.
ARG HOLOSCAN_CORE_DEB_VERSION=5.1.0.1.0-2
ARG HOLOSCAN_DEB_VERSION=5.1.0.1.0-1
ARG TENSORRT_VERSION_AMD64=10.16.1.11-1+cuda13.2
ARG TENSORRT_VERSION_ARM64=10.16.2.10-1+cuda13.2
ARG VPI_VERSION=4.1.4
# The packages are downloaded to, and installed from, a folder this step removes.
WORKDIR /tmp/holoscan-debs
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    case "${arch}" in \
      amd64) \
        repository="${HOLOSCAN_REPOSITORY}/x86_64"; \
        tensorrt="${TENSORRT_VERSION_AMD64}"; \
        printf '%s  %s\n' \
          4cdc86c01d2643cd4ec7a230baba5e1e90e8be8a506816117297e292932640d6 "holoscan-core-cuda-13_${HOLOSCAN_CORE_DEB_VERSION}_amd64.deb" \
          010a682d0f6b46ce91e348c0912c40f662ca2d6ecf315757e85a0fe1da7cedc9 "libholoscan-visualization-cuda-13_${HOLOSCAN_DEB_VERSION}_amd64.deb" \
          952b116a280b6162dc0e06498536174c0cb85f722eeed69417a44e3effc559be "libholoscan-visualization-dev-cuda-13_${HOLOSCAN_DEB_VERSION}_amd64.deb" \
          f85a95b9b15ea260c7afcaddd15a28de65e134b4a6105a184bf86aebc8084201 "libholoscan-inference-cuda-13_${HOLOSCAN_DEB_VERSION}_amd64.deb" \
          89dcfc2b2eda180e7e752066d1ca727ae36176c7f322bca4c206196e33023c9c "libholoscan-inference-dev-cuda-13_${HOLOSCAN_DEB_VERSION}_amd64.deb" \
          > SHA256SUMS ;; \
      arm64) \
        repository="${HOLOSCAN_REPOSITORY}/sbsa"; \
        tensorrt="${TENSORRT_VERSION_ARM64}"; \
        printf '%s  %s\n' \
          071ed7f9572adb696375809ef80e4f2086b82c017126c153a8d0c59bcc01d05c "holoscan-core-cuda-13_${HOLOSCAN_CORE_DEB_VERSION}_arm64.deb" \
          eda632fa3395bceef04d7e9559d5b6497d0dacc958cbaa2f690393ea5298f627 "libholoscan-visualization-cuda-13_${HOLOSCAN_DEB_VERSION}_arm64.deb" \
          13f4a6a01f3d981e5b49bc931eadb38c419917f3d5ecf3fecedd01d989f6c01c "libholoscan-visualization-dev-cuda-13_${HOLOSCAN_DEB_VERSION}_arm64.deb" \
          b24fedb142d4d843d4cb63558725dc43a10432c2307cc440dd0607c9ff6fc384 "libholoscan-inference-cuda-13_${HOLOSCAN_DEB_VERSION}_arm64.deb" \
          91450da50dc44edb1f6aa37e00929f053194498ecfd5d784810b3ce8967706c1 "libholoscan-inference-dev-cuda-13_${HOLOSCAN_DEB_VERSION}_arm64.deb" \
          > SHA256SUMS ;; \
      *) echo "unsupported architecture ${arch}" >&2; exit 1 ;; \
    esac; \
    awk '{ print $2 }' SHA256SUMS | while read -r deb; do \
      curl -fsSLO "${repository}/${deb}"; \
    done; \
    sha256sum -c SHA256SUMS; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      ./*.deb \
      "libnvinfer10=${tensorrt}" \
      "libnvinfer-plugin10=${tensorrt}" \
      "libnvonnxparsers10=${tensorrt}" \
      "libnvinfer-dev=${tensorrt}" \
      "libnvinfer-headers-dev=${tensorrt}" \
      "libnvinfer-safe-headers-dev=${tensorrt}" \
      "libnvinfer-plugin-dev=${tensorrt}" \
      "libnvinfer-headers-plugin-dev=${tensorrt}" \
      "libnvonnxparsers-dev=${tensorrt}" \
      "libnvinfer-bin=${tensorrt}" \
      "libnvinfer-lean10=${tensorrt}" \
      "libnvinfer-vc-plugin10=${tensorrt}" \
      "libnvinfer-dispatch10=${tensorrt}" \
      "libnvvpi4=${VPI_VERSION}" "vpi4-dev=${VPI_VERSION}" libegl1 \
      git libvulkan-dev libx11-6 libxext6 ninja-build python3 python3-pip; \
    rm -rf /tmp/holoscan-debs /var/lib/apt/lists/*
WORKDIR /

# From PyPI: CMake 4, the Holoscan CLI, and the SDK's Python bindings, which SDK 5.1
# ships only as wheels (holoscan-*-cu13). requirements.txt pins every package and
# its dependencies to a version and to the SHA-256 of each of its files, and pip
# refuses anything else; it is generated from requirements.in. `import holoscan`
# loads the driver's libcuda, so it works in a container with a GPU, not here.
COPY requirements.txt /tmp/holoscan-modules-ci/requirements.txt
RUN set -eux; \
    python3 -m pip install --no-cache-dir --break-system-packages --require-hashes \
      -r /tmp/holoscan-modules-ci/requirements.txt; \
    rm -rf /tmp/holoscan-modules-ci; \
    holoscan version; \
    cmake --version

# Holoviz needs the graphics and display capabilities, not only compute and utility.
ENV NVIDIA_DRIVER_CAPABILITIES=all

# Images built FROM this one get Docker's default shell back, not this file's pipefail.
SHELL ["/bin/sh", "-c"]
