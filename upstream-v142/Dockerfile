# Multi-stage minimal CUDA runtime Dockerfile for Qwen3.8-Flash-Next TP=2 (TensorFold v1.4.2)
# Target platform: linux/arm64 (NVIDIA GB10 sm_121)

ARG BUILDER_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3
ARG RUNTIME_IMAGE=nvidia/cuda:13.5.0-runtime-ubuntu24.04

# ---------------------------------------------------------------------------
# Stage 1a: Pinned image & PDF codecs (libjpeg-turbo, libwebpdecoder, PDFium)
# ---------------------------------------------------------------------------
FROM ${BUILDER_IMAGE} AS codecs

ARG BUILD_JOBS=8
ARG WITH_PDF=1
ARG LIBJPEG_TURBO_VERSION=3.1.4.1
ARG LIBJPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG LIBWEBP_VERSION=1.6.0
ARG LIBWEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
ARG PYPDFIUM2_WHEEL_URL=https://files.pythonhosted.org/packages/92/b4/0c31aa51887cd6cd032191dfe010a6d01ed43cf03204cfbd2184ebe4b715/pypdfium2-5.14.0-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
ARG PYPDFIUM2_AARCH64_SHA256=f1b696e6901e16f114a2ec6332e5e3f8f5033a901614ead28499ab18ca6024f5

RUN set -eux; \
    mkdir -p /src /opt/codecs/jpeg /opt/codecs/webp /opt/codecs/pdfium/lib /opt/codecs/pdfium/licenses; \
    cd /src; \
    curl -fsSL -o jt.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz"; \
    echo "${LIBJPEG_TURBO_SHA256}  jt.tar.gz" | sha256sum -c -; \
    tar -xzf jt.tar.gz; \
    cmake -S "libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B jt-build -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON \
      -DCMAKE_INSTALL_PREFIX=/opt/codecs/jpeg -DCMAKE_INSTALL_LIBDIR=lib; \
    cmake --build jt-build -j"${BUILD_JOBS}"; \
    cmake --install jt-build; \
    test -e /opt/codecs/jpeg/lib/libturbojpeg.so.0; \
    rm -rf /src/jt.tar.gz "/src/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" /src/jt-build

RUN set -eux; \
    cd /src; \
    curl -fsSL -o webp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz"; \
    echo "${LIBWEBP_SHA256}  webp.tar.gz" | sha256sum -c -; \
    tar -xzf webp.tar.gz; \
    cd "libwebp-${LIBWEBP_VERSION}"; \
    ./configure --prefix=/opt/codecs/webp --enable-libwebpdecoder --disable-static \
      --disable-gl --disable-sdl --disable-png --disable-jpeg --disable-tiff --disable-gif --disable-wic; \
    make -j"${BUILD_JOBS}"; \
    make install; \
    test -e /opt/codecs/webp/lib/libwebpdecoder.so.3; \
    rm -rf /src/webp.tar.gz "/src/libwebp-${LIBWEBP_VERSION}"

RUN set -eux; \
    if [ "${WITH_PDF}" = "1" ]; then \
      cd /src; \
      curl -fsSL -o pypdfium2.whl "${PYPDFIUM2_WHEEL_URL}"; \
      echo "${PYPDFIUM2_AARCH64_SHA256}  pypdfium2.whl" | sha256sum -c -; \
      python3 -c 'import os, zipfile; z = zipfile.ZipFile("pypdfium2.whl"); open("/opt/codecs/pdfium/lib/libpdfium.so", "wb").write(z.read("pypdfium2_raw/libpdfium.so")); [[os.makedirs(os.path.dirname(p) or ".", exist_ok=True), open(p, "wb").write(z.read(n))] for n in z.namelist() if "/licenses/" in n for p in [os.path.join("/opt/codecs/pdfium/licenses", n.split("/licenses/", 1)[1])]]'; \
      test -s /opt/codecs/pdfium/lib/libpdfium.so; \
      test -s /opt/codecs/pdfium/licenses/LICENSES/BSD-3-Clause.txt; \
      rm -f /src/pypdfium2.whl; \
    fi

# ---------------------------------------------------------------------------
# Stage 1b: Pinned libtfgrammar.so from TensorFold release archive
# ---------------------------------------------------------------------------
FROM ${BUILDER_IMAGE} AS grammar

ARG TF_RELEASE_VERSION=1.3.10
ARG TF_RELEASE_AARCH64_SHA256=7273f32282456f31ae7fc0c5300dde14aedb1c15b28137a98084ad698f77bb1f

RUN set -eux; \
    mkdir -p /opt/tfrel; \
    cd /tmp; \
    curl -fsSL -o tf-rel.tar.gz "https://github.com/ashhart/TensorFold/releases/download/v${TF_RELEASE_VERSION}/tensorfold-${TF_RELEASE_VERSION}-linux-aarch64.tar.gz"; \
    echo "${TF_RELEASE_AARCH64_SHA256}  tf-rel.tar.gz" | sha256sum -c -; \
    tar -xzf tf-rel.tar.gz -C /opt/tfrel --strip-components=1 \
      "tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/lib/libtfgrammar.so" \
      "tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/xgrammar-Apache-2.0.txt" \
      "tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/xgrammar-NOTICE.txt" \
      "tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/dlpack-Apache-2.0.txt"; \
    test -s /opt/tfrel/lib/libtfgrammar.so; \
    rm -f /tmp/tf-rel.tar.gz

# ---------------------------------------------------------------------------
# Stage 1c: TensorFold native binary, CUDA sm_121 fatbins, optional libtfvideo
# ---------------------------------------------------------------------------
FROM ${BUILDER_IMAGE} AS builder

ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG BUILD_JOBS=8
ARG SM_TARGETS=121
ARG WITH_VIDEO=1
ARG APPLY_PATCHES=1
ARG FFMPEG_VERSION=9.0.2
ARG FFMPEG_SHA256=8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e

COPY vendor/ /tmp/vendor/
RUN set -eux; \
    tarball="/tmp/vendor/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; \
    if [ ! -s "${tarball}" ]; then \
      tarball="/tmp/zig.tar.xz"; \
      curl -fsSL -o "${tarball}" "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; \
    fi; \
    echo "${ZIG_SHA256}  ${tarball}" | sha256sum -c -; \
    mkdir -p /opt/zig; \
    tar -xJf "${tarball}" -C /opt/zig --strip-components=1; \
    rm -rf /tmp/zig.tar.xz /tmp/vendor; \
    /opt/zig/zig version

COPY src /tensorfold
COPY patches /opt/tf-patches

RUN set -eux; \
    cd /tensorfold; \
    if [ "${APPLY_PATCHES}" = "1" ]; then \
      for p in /opt/tf-patches/*.patch; do \
        [ -e "$p" ] || continue; \
        echo "applying $p"; \
        git apply --check "$p" && git apply "$p"; \
      done; \
    fi

RUN set -eux; \
    if [ "${WITH_VIDEO}" = "1" ]; then \
      mkdir -p /tmp/ffmpeg; \
      cd /tmp/ffmpeg; \
      curl -fsSL -o ffmpeg.tar.xz "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"; \
      echo "${FFMPEG_SHA256}  ffmpeg.tar.xz" | sha256sum -c -; \
      tar -xJf ffmpeg.tar.xz; \
      /tensorfold/tools/zig/build_ffmpeg.sh /opt/ffmpeg /tmp/ffmpeg; \
      mkdir -p /opt/ffmpeg/share/doc/ffmpeg/objects; \
      cp "ffmpeg-${FFMPEG_VERSION}/COPYING.LGPLv2.1" "ffmpeg-${FFMPEG_VERSION}/LICENSE.md" /opt/ffmpeg/share/doc/ffmpeg/; \
      cp /opt/ffmpeg/lib/*.a /opt/ffmpeg/share/doc/ffmpeg/objects/; \
      rm -rf /tmp/ffmpeg; \
    fi

RUN set -eux; \
    cd /tensorfold; \
    ffmpeg_arg=""; \
    targets="fatbins native"; \
    if [ "${WITH_VIDEO}" = "1" ]; then \
      ffmpeg_arg="-Dffmpeg=/opt/ffmpeg"; \
      targets="fatbins native video"; \
    fi; \
    /opt/zig/zig build \
      -Dnvcc=/usr/local/cuda/bin/nvcc \
      -Dsm="${SM_TARGETS}" \
      -Doptimize=fast \
      -Dstrip=true \
      ${ffmpeg_arg} \
      --prefix /opt/tensorfold \
      -j"${BUILD_JOBS}" \
      ${targets}; \
    test -x /opt/tensorfold/native/bin/tensorfold-native; \
    if [ "${WITH_VIDEO}" = "1" ]; then \
      test -s /opt/tensorfold/native/lib/libtfvideo.so; \
      mkdir -p /opt/tensorfold/libexec/tfvideo; \
      mv /opt/tensorfold/native/lib/libtfvideo.so /opt/tensorfold/libexec/tfvideo/libtfvideo.so; \
      test ! -e /opt/tensorfold/native/lib/libtfvideo.so; \
    fi; \
    mkdir -p /opt/tensorfold/share/doc/tensorfold; \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/; fi; \
    done; \
    if [ "${WITH_VIDEO}" = "1" ]; then \
      cp -a /opt/ffmpeg/share/doc/ffmpeg /opt/tensorfold/share/doc/ffmpeg; \
    fi

# ---------------------------------------------------------------------------
# Stage 1d: Slim isolated Python venv (built separately to avoid pip/wheel pkgs in runtime)
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS venv-builder

RUN set -eux; \
    export DEBIAN_FRONTEND=noninteractive; \
    apt-get update; \
    apt-get install -y --no-install-recommends python3 python3-venv; \
    python3 -m venv /opt/tf-venv; \
    /opt/tf-venv/bin/python3 -m pip install --no-cache-dir --upgrade pip; \
    /opt/tf-venv/bin/pip install --no-cache-dir \
      "huggingface_hub>=2.6.0" \
      "pillow>=13.0.0" \
      "certifi>=2026.11.20" \
      "pyyaml" \
      "requests" \
      "filelock" \
      "fsspec" \
      "packaging"; \
    /opt/tf-venv/bin/python3 -m pip uninstall -y pip setuptools wheel || true; \
    find /opt/tf-venv -name '__pycache__' -type d -exec rm -rf {} +; \
    rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Stage 2: Minimal CUDA + NCCL + RoCEv2 runtime image
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

ARG WITH_PDF=1
ARG WITH_VIDEO=1
ARG TF_REF=4781e2836
ARG PATCHES_HASH=unknown
ARG TF_VERSION=1.4.2

RUN set -eux; \
    export DEBIAN_FRONTEND=noninteractive; \
    apt-get update; \
    apt-get -y -o Dpkg::Options::=--force-confold upgrade; \
    apt-get install -y --no-install-recommends --allow-change-held-packages \
      ca-certificates \
      libnccl2 \
      libibverbs1 \
      ibverbs-providers \
      libgomp1 \
      python3; \
    apt-get -y purge linux-libc-dev 'nsight-*' python3-pip python3-setuptools python3-pip-whl python3-setuptools-whl || true; \
    apt-get -y autoremove --purge; \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/jpeg/lib/libturbojpeg.so* /opt/tensorfold/lib/
COPY --from=codecs /opt/codecs/webp/lib/libwebpdecoder.so* /opt/tensorfold/lib/
COPY --from=codecs /opt/codecs/pdfium/lib/ /opt/tensorfold/lib/
COPY --from=codecs /opt/codecs/pdfium/licenses/ /opt/tensorfold/share/doc/tensorfold/LICENSES-pdfium/
COPY --from=grammar /opt/tfrel/lib/libtfgrammar.so /opt/tensorfold/native/lib/libtfgrammar.so
COPY --from=grammar /opt/tfrel/LICENSES/ /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/
COPY --from=venv-builder /opt/tf-venv /opt/tf-venv

RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native

ENV PATH="/opt/tf-venv/bin:/opt/tensorfold/native/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/tensorfold/native/lib:/opt/tensorfold/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
    HF_HOME="/root/.cache/huggingface" \
    CUDA_CACHE_PATH="/cache/nv" \
    TENSORFOLD_LIBTURBOJPEG="/opt/tensorfold/lib/libturbojpeg.so.0" \
    TENSORFOLD_LIBWEBP="/opt/tensorfold/lib/libwebpdecoder.so.3" \
    TENSORFOLD_LIBPDFIUM="/opt/tensorfold/lib/libpdfium.so" \
    TENSORFOLD_NO_UPDATE_CHECK="1"

LABEL tf.ref="${TF_REF}" \
      tf.patches="${PATCHES_HASH}" \
      tf.version="${TF_VERSION}" \
      tf.kernels="embedded" \
      org.opencontainers.image.title="tensorfold-qwen38-tp2"

# Final runtime self-check: binary, shared libraries, NCCL/RDMA/cuBLASLt, slim venv, no kernel headers
RUN set -eux; \
    test -x /opt/tensorfold/native/bin/tensorfold-native; \
    /opt/tensorfold/native/bin/tensorfold-native --help >/dev/null 2>&1; \
    /opt/tensorfold/native/bin/tensorfold-native serve --help >/dev/null 2>&1; \
    test -f /opt/tensorfold/native/lib/libtfgrammar.so; \
    test -f /opt/tensorfold/lib/libturbojpeg.so.0; \
    test -f /opt/tensorfold/lib/libwebpdecoder.so.3; \
    if [ "${WITH_PDF}" = "1" ]; then test -f /opt/tensorfold/lib/libpdfium.so; fi; \
    if [ "${WITH_VIDEO}" = "1" ]; then test -f /opt/tensorfold/libexec/tfvideo/libtfvideo.so; fi; \
    for bin in /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/native/lib/libtfgrammar.so /opt/tensorfold/lib/*.so*; do \
      [ -e "$bin" ] || continue; \
      if ldd "$bin" | grep -q "not found"; then \
        echo "missing shared library for $bin:"; \
        ldd "$bin"; \
        exit 1; \
      fi; \
    done; \
    if [ "${WITH_VIDEO}" = "1" ] && ldd /opt/tensorfold/libexec/tfvideo/libtfvideo.so | grep -q "not found"; then \
      ldd /opt/tensorfold/libexec/tfvideo/libtfvideo.so; \
      exit 1; \
    fi; \
    test -f /etc/libibverbs.d/mlx5.driver; \
    python3 -c "import ctypes; ctypes.CDLL('libnccl.so.2'); ctypes.CDLL('libibverbs.so.1'); ctypes.CDLL('libcublasLt.so.13')"; \
    python3 -c "import yaml, requests, filelock, fsspec, packaging, huggingface_hub, PIL, certifi"; \
    command -v hf >/dev/null; \
    hf --help >/dev/null; \
    ! dpkg -s linux-libc-dev >/dev/null 2>&1; \
    ! dpkg -s python3-pip >/dev/null 2>&1; \
    ! dpkg -s python3-setuptools >/dev/null 2>&1; \
    echo "runtime boot self-check ok"

WORKDIR /workspace
