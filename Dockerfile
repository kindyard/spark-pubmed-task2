# Build requires network access only to pull the pinned base image.
FROM python:3.13-slim-bookworm@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7 AS build

ENV PYTHONDONTWRITEBYTECODE=0 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_INDEX=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY spark/ /build/spark/
COPY config.json /build/config.json
RUN python -m compileall -q /build/spark && cd /build && python -m spark.container smoke

FROM python:3.13-slim-bookworm@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7 AS runtime

LABEL org.opencontainers.image.title="NIH SPARK PubMed/PMC Task 2" \
      org.opencontainers.image.authors="Aariah Nash <aariahno@gmail.com>"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_INDEX=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    HOME=/tmp \
    TMPDIR=/tmp

RUN groupadd --gid 10001 spark \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin spark \
    && mkdir -p /app /data /ids /output \
    && chown 10001:10001 /output

WORKDIR /app
COPY --from=build --chown=0:0 --chmod=755 /build/spark/ /app/spark/
COPY --from=build --chown=0:0 --chmod=644 /build/config.json /app/config.json
COPY --chown=0:0 --chmod=644 LICENSE /app/LICENSE

USER 10001:10001
ENTRYPOINT ["python", "-m", "spark.container"]
CMD ["smoke"]
