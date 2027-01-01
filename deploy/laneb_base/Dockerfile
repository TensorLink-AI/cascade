# Lane B v2 base model runtime (owner 2026-12-10, option A).
#
# Chronos-3 (chronos-forecasting 3.x) needs torch >= 2.7 / transformers >= 5,
# so it runs in THIS image, never in the judge environment (torch 2.4.1+cu124,
# the reproducibility contract). Only the base forecasts (base_q) come from
# here; every contestant model still runs on the pinned 2.4.1 stack.
#
# The contract is the pushed image DIGEST, pinned as [lane_b_arch.base_model]
# runtime = "<repo>@sha256:<64 hex>" (base_pin_problems refuses anything else).
# Build once, push, record the digest + `pip freeze` in the OPSLOG; never
# rebuild under the same pin. Model weights are NOT baked in: the pod stages the
# pinned files (sha256-checked) from CASCADE_LANEB_BASE_MODELS and mounts them
# read-only with no network (cascade/laneb_arch/pod_job.py compute_base).
#
# Built and pushed by .github/workflows/publish-laneb.yml (tag laneb-v*); the
# run summary prints the digest to pin. Never hand-build a pinned image.
ARG BASE=pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
FROM ${BASE}
# Exact versions (the 2026-12-10 e2e pod's: chronos-forecasting 3.0.0,
# transformers 5.27.0, torch 2.7.1+cu126 from the base image).
ARG CHRONOS_VERSION=3.0.0
ARG TRANSFORMERS_VERSION=5.27.0
RUN pip install --no-cache-dir "chronos-forecasting==${CHRONOS_VERSION}" \
        "transformers==${TRANSFORMERS_VERSION}" "numpy<3" \
 && pip freeze > /opt/base-runtime-freeze.txt
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
# the runner's mount points must exist: the container runs with --read-only
RUN mkdir -p /job/bin /job/in /job/out
WORKDIR /job
