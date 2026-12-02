# Vercel Daemon image for the durable ML training worker.
#
# The daemon polls the Vercel Queues "training-jobs" topic, claims training
# jobs atomically in PostgreSQL, runs training, and durably records results.
#
# Build context is the repository root (daemon root = "."), so the ml_project
# package can be copied into the image.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Runtime dependencies for the backend plus the Vercel Queues Python SDK.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && pip install --no-cache-dir vercel-queue

COPY worker ./worker

# DATABASE_URL, ML_ARTIFACT_*, and VERCEL_* variables are supplied by the
# Vercel deployment environment (project settings / secrets).
CMD ["python", "worker/entrypoint.py"]
