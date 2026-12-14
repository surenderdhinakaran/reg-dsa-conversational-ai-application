#!/bin/sh
set -eu

mkdir -p "${CHROMA_DIR:-/app/data/chroma}"
mkdir -p "${VECTOR_DATA_DIR:-/app/data/vector_data}"
mkdir -p "$(dirname "${CHAT_HISTORY_DB:-/app/data/history/chat_history.db}")"
mkdir -p /app/credentials

# Load settings from AWS Secrets Manager when APP_SECRETS_NAME is set (it does
# nothing otherwise), then replace this process with the command.
exec python -m app.aws_secrets "$@"
