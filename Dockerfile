# syntax=docker/dockerfile:1
# PAC's backend: its API, PACo and sigpipe on uv's Python 3.14, and SPECFEM2D, which models the
# Modeling page's profiles. As published, the arguments empty: Debian, SPECFEM2D's release sigpipe
# is tested on, for the CPU. Built from a clone: another release (SPECFEM2D_VERSION at
# SPECFEM2D_COMMIT), NVIDIA's GPUs (docker-compose.cuda.yml: NVIDIA's CUDA images and SPECFEM2D's
# CUDA generation, SPECFEM2D_CUDA), or a build of one's own in place of the specfem2d stage
# (docker build --build-context specfem2d=<its folder>), which must run on RUN_BASE's system.
# The Silex model sigpipe bundles, from a silex checkout given in place of the silex stage
# (docker build --build-context silex=<its folder>), as published; without one, none bundled.
ARG BUILD_BASE=debian:stable-slim
ARG RUN_BASE=debian:stable-slim

# PAC's dependencies, sigpipe's SPECFEM2D command among them.
FROM ${BUILD_BASE} AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /bin/uv
# git: uv clones sigpipe and PACo; build-essential: obspy builds from source where it has no wheel
# for Python 3.14 (on ARM).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git build-essential \
    && rm -rf /var/lib/apt/lists/*
# Python 3.14, uv's (neither base has it), where the image's user reads it.
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

# SPECFEM2D built by sigpipe's command into /opt/specfem2d (its programs in bin, the install's
# record beside them): the release given at its commit, for CUDA's generation given, with Open
# MPI (a run then shares the cores it is given).
FROM dependencies AS specfem2d-build
ARG SPECFEM2D_VERSION=
ARG SPECFEM2D_COMMIT=
ARG SPECFEM2D_CUDA=
# The tools build.sh needs, Open MPI's Fortran compiler and mpirun among them.
RUN apt-get update && apt-get install -y --no-install-recommends gfortran gcc g++ make git \
        libopenmpi-dev openmpi-bin \
    && rm -rf /var/lib/apt/lists/*
RUN .venv/bin/python -m sigpipe.specfem2d install --folder /opt/specfem2d \
    ${SPECFEM2D_VERSION:+--version "${SPECFEM2D_VERSION}"} \
    ${SPECFEM2D_COMMIT:+--commit "${SPECFEM2D_COMMIT}"} \
    ${SPECFEM2D_CUDA:+--cuda "${SPECFEM2D_CUDA}"}

# SPECFEM2D's install folder as its root: the stage a named context specfem2d takes the place of.
FROM scratch AS specfem2d
COPY --from=specfem2d-build /opt/specfem2d /

# The Silex models sigpipe bundles, whose one home is silex's models/ (a git install of sigpipe
# holds none): empty, the stage a named context silex, a silex checkout, takes the place of.
FROM scratch AS silex

FROM dependencies AS builder
COPY src ./src
# The test profiles, field records baked in once: the entrypoint seeds an empty data/records with
# them. The data folders themselves are the user's, mounted; data/settings keeps the agent's
# settings.
COPY data/records ./data_demo_records
RUN mkdir -p data/records data/processing data/modeling data/settings data/silex_models
RUN uv sync --locked --no-dev
# Copied by sigpipe's command into the folder SIGPIPE_SILEX_MODELS names where a silex checkout is
# given; without one, that folder is empty and PAC lists the models a site imports alone.
ENV SIGPIPE_SILEX_MODELS=/opt/sigpipe/silex
RUN --mount=type=bind,from=silex,target=/silex \
    mkdir -p "${SIGPIPE_SILEX_MODELS}" \
    && if [ -d /silex/models ]; then .venv/bin/python -m sigpipe.silex bundle /silex; fi

FROM ${RUN_BASE} AS runtime
# What SPECFEM2D's programs (gfortran's runtime, Open MPI's mpirun and libraries) and Gmsh's
# library (OpenGL and its GLU, X's libraries, OpenMP) need, and curl for the health check: no
# compiler.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
        libgfortran5 openmpi-bin libfontconfig1 libgl1 libglu1-mesa libgomp1 libx11-6 \
        libxcursor1 libxext6 libxfixes3 libxft2 libxinerama1 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user matching the typical first Linux user (uid/gid 1000)
# so files written into the bind-mounted data folders (e.g. computation
# results) are owned by the host user, not root -- override
# with --build-arg APP_UID/APP_GID if your host user differs.
ARG APP_UID=1000
ARG APP_GID=1000
# A user or group of the base with these ids (ubuntu, on NVIDIA's images) gives way to PAC's.
RUN getent passwd "${APP_UID}" | cut -d: -f1 | xargs -r userdel --remove \
    && getent group "${APP_GID}" | cut -d: -f1 | xargs -r groupdel \
    && groupadd -g "${APP_GID}" app && useradd -u "${APP_UID}" -g app -M app

COPY --from=builder /opt/python /opt/python
COPY --from=specfem2d / /opt/specfem2d
COPY --from=builder /opt/sigpipe /opt/sigpipe
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
# WORKDIR above creates /app as root before the COPY runs, so --chown only
# covers the copied contents, not the /app directory entry itself -- sigpipe
# writes a relative "logs" dir from the current working directory at
# runtime, which needs the cwd itself to be writable by `app`.
RUN chown app:app /app
COPY --chown=app:app docker-entrypoint.sh ./docker-entrypoint.sh
# SPECFEM2D found where SIGPIPE_SPECFEM2D names its bin, the Silex models where
# SIGPIPE_SILEX_MODELS names their folder. The app user has no home: SPECFEM2D's runs and
# Matplotlib's cache in /tmp.
ENV PATH="/app/.venv/bin:$PATH" SIGPIPE_SPECFEM2D=/opt/specfem2d/bin \
    SIGPIPE_SILEX_MODELS=/opt/sigpipe/silex \
    SIGPIPE_SPECFEM2D_CACHE=/tmp/sigpipe/specfem2d MPLCONFIGDIR=/tmp/matplotlib
# SPECFEM2D's license, source and change: the commit built named by its install's record
# (/opt/specfem2d/sigpipe-specfem2d.json), changed by sigpipe's fix where the record says so.
LABEL specfem2d.license="GPL-3.0-or-later" specfem2d.source="https://github.com/SPECFEM/specfem2d" \
    specfem2d.modified="2026-12-20: sigpipe's fix to its C-PML under attenuation (its build.sh)"
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["uvicorn", "pac.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
