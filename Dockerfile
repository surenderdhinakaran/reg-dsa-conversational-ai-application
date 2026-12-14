# Base image pinned by digest so builds (and Snyk's Dockerfile scan) use a
# specific, recently patched image. Dependabot (docker ecosystem) bumps it.
FROM python:3.11-slim@sha256:e41613d42d4891e4930f79523f93f81bbc7632584ec65e36ab055f41a800b41e AS builder

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./requirements.txt

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt


FROM python:3.11-slim@sha256:e41613d42d4891e4930f79523f93f81bbc7632584ec65e36ab055f41a800b41e

# AWS Secrets Manager secret (name or ARN) that holds the app settings. The
# entrypoint reads it at startup with the VM's IAM role, so no .env file is
# needed. Set at build time by the Docker workflow, or override at run time with
# `docker run -e APP_SECRETS_NAME=...`. Leave empty to use --env-file instead.
ARG APP_SECRETS_NAME=""

ENV APP_SECRETS_NAME=${APP_SECRETS_NAME}     APP_ENV_FILE=/app/.env \
    GOOGLE_APPLICATION_CREDENTIALS=/app/credentials/service-account.json \
    WEB_CONCURRENCY=4 \
    GUNICORN_TIMEOUT=600 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Pull in Debian security updates on top of the base image. The upstream
# python:*-slim tag can lag behind Debian's patched packages (perl, openssl,
# util-linux, glibc, ...), which is what the Snyk Container findings flag.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

RUN useradd --create-home --shell /bin/bash appuser
RUN mkdir -p /app/credentials

COPY app ./app
COPY data ./data
COPY docker/entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN mkdir -p /app/data/chroma /app/data/vector_data /app/data/history /app/credentials \
    && chmod +x /usr/local/bin/docker-entrypoint.sh \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["sh", "-c", "gunicorn app.api:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000 --workers ${WEB_CONCURRENCY} --timeout ${GUNICORN_TIMEOUT} --keep-alive 5 --max-requests 1000 --max-requests-jitter 100 --access-logfile - --error-logfile -"]
