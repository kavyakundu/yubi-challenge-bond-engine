# Reproducible image: base pinned by tag *and* multi-arch digest; every Python
# dependency installed from a hash-locked file with --require-hashes --no-deps,
# so the build either reproduces exactly or fails loudly.
FROM python:3.14.6-slim@sha256:7bec7ddcddeff7975d6ba9b4be7dd6f6b2f55e7491539145e2978f7f97ce9144

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dev lock is a superset of the runtime lock; it adds pytest/hypothesis/QuantLib
# so the invariant suite can run inside the same image the demo runs in.
COPY requirements.lock requirements-dev.lock ./
RUN pip install --require-hashes --no-deps -r requirements-dev.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home --uid 10001 engine \
    && mkdir -p /app/out && chmod 0777 /app/out
USER engine

ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["demo"]
