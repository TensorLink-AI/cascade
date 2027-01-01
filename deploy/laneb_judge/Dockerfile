# Lane B v2 (Track A) judge pod image ([lane_b_arch] pod_image).
#
# What the judge pod needs (cascade/laneb_arch/pod.py, pod_job.py):
# * docker-in-docker: the pinned base model runs in its OWN runtime image
#   (deploy/laneb_base) through `docker run` on the pod. Lium grants DinD
#   to its "-dind-lium1" images, so this image is built FROM one, pinned by
#   digest (the 2026-12-10 / 12-11 e2e and dry runs ran on this template);
# * the judge environment at /opt/cascade/.venv: `uv sync --frozen` of this
#   repo's uv.lock (torch 2.4.1+cu124, Python 3.11 — the reproducibility
#   contract; never a different resolver result);
# * NO cascade code and NO credentials: the box pushes its release tree to
#   /workspace/laneb_arch/code (Transport.push_code) and the handshake proves
#   it (git HEAD + package hash). A .pth file puts that pushed tree on the
#   venv's path, so the image never supplies `cascade` itself;
# * model files are not baked in: the trusted parent fetches each pinned
#   public file at its pinned revision and checks its sha256
#   (pod_job.ensure_pinned).
#
# Built and pushed by .github/workflows/publish-laneb.yml (tag laneb-v*); pin
# the printed digest as [lane_b_arch] pod_image = "<repo>@sha256:<64 hex>".
ARG BASE=daturaai/pytorch:2.11.0-py3.12-cuda12.8-devel-ubuntu24.04-dind-lium1@sha256:a9df49132bd7bc9b39a4df4a77c3f33f02deac626927f3ffd7a92de186523e3a
FROM ${BASE}

COPY --from=ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b /uv /bin/uv

WORKDIR /opt/cascade
COPY pyproject.toml uv.lock /opt/cascade/
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/cascade/.venv
RUN uv venv --python 3.11 /opt/cascade/.venv \
 && uv sync --frozen --no-dev --all-extras --no-install-project \
 && .venv/bin/python -c "import torch, sys; v = torch.__version__; print(v); sys.exit(v != '2.4.1+cu124')" \
 && sp=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
 && echo /workspace/laneb_arch/code > "$sp/cascade-laneb-code.pth" \
 && sha256sum uv.lock > /opt/cascade/uv.lock.sha256 \
 && uv pip freeze --python /opt/cascade/.venv/bin/python > /opt/cascade/judge-freeze.txt

RUN mkdir -p /opt/cascade-base-models /opt/cascade-encoders /workspace/laneb_arch
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
