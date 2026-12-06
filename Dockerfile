# syntax=docker/dockerfile:1
# Reproducible build: pinned interpreter line, fully pinned lockfile installed with --no-deps
# (so pip can never silently resolve a different transitive version), no network at runtime.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock && pip check

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data
ENV PYTHONPATH=/app/src

# Default: run the invariant test suite, then the end-to-end pipeline + benchmark.
CMD ["sh", "-c", "python -m pytest -q -p no:cacheprovider && python -m bondengine all --data data --out out --n 50000"]
