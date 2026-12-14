"""Load application settings from AWS Secrets Manager into the environment.

When ``APP_SECRETS_NAME`` (a secret name or full ARN) is set, the secret is read
once and every setting in it is exported as an environment variable, so the
container needs no ``.env`` file. AWS credentials come from boto3's default
chain, which on an EC2 instance is the instance's IAM role.

The secret can be stored either as ``.env`` text (``KEY=value`` lines) or as a
JSON object of ``"KEY": value`` pairs, using the names in ``.env.example``.

Precedence: a variable that is already set to a non-empty value in the process
environment (for example ``docker run -e``) wins over the secret. Empty values in
the secret are skipped.

The region used to read the secret comes from the ARN, then
``APP_SECRETS_REGION``, then ``AWS_REGION`` / ``AWS_DEFAULT_REGION``. It is
resolved before the secret is loaded, so an ``AWS_REGION`` inside the secret
(used for the Snowflake key-pair secret) does not affect it.

The optional key ``GOOGLE_APPLICATION_CREDENTIALS_JSON`` holds the Google
service-account JSON, as JSON text or base64. It is written to the path in
``GOOGLE_APPLICATION_CREDENTIALS`` with owner-only permissions.

In the Docker image the entrypoint runs ``python -m app.aws_secrets <command>``,
which loads the secret and then replaces itself with the command (Gunicorn), so
every worker inherits the settings. ``app.config`` also calls
``load_app_secrets()`` so scripts run outside Docker get the same settings; the
``APP_SECRETS_LOADED`` marker stops the secret being fetched twice.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

SECRET_NAME_ENV = "APP_SECRETS_NAME"
SECRET_REGION_ENV = "APP_SECRETS_REGION"
LOADED_MARKER_ENV = "APP_SECRETS_LOADED"
GOOGLE_CREDENTIALS_JSON_KEY = "GOOGLE_APPLICATION_CREDENTIALS_JSON"
GOOGLE_CREDENTIALS_PATH_ENV = "GOOGLE_APPLICATION_CREDENTIALS"
DEFAULT_GOOGLE_CREDENTIALS_PATH = "/app/credentials/service-account.json"

SecretFetcher = Callable[[str, str], str]


def _region_for(secret_id: str) -> str:
    # arn:aws:secretsmanager:<region>:<account>:secret:<name>
    parts = secret_id.split(":")
    if secret_id.startswith("arn:") and len(parts) > 3 and parts[3]:
        return parts[3]
    for name in (SECRET_REGION_ENV, "AWS_REGION", "AWS_DEFAULT_REGION"):
        region = (os.getenv(name) or "").strip()
        if region:
            return region
    raise RuntimeError(
        f"{SECRET_NAME_ENV} is set but no AWS region is known. "
        f"Use the secret's full ARN, or set {SECRET_REGION_ENV}."
    )


def _fetch_secret_string(secret_id: str, region: str) -> str:
    import boto3  # Imported lazily so the dependency is only needed when used.

    client = boto3.client("secretsmanager", region_name=region)
    response = client.get_secret_value(SecretId=secret_id)
    secret_string = response.get("SecretString")
    if not secret_string:
        raise RuntimeError("the secret has no SecretString (binary secrets are not supported)")
    return secret_string


def parse_secret(raw: str) -> dict[str, Any]:
    """Parse a secret stored as a JSON object or as .env text."""
    text = raw.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("the secret looks like JSON but could not be parsed") from exc
        if not isinstance(data, dict):
            raise RuntimeError("a JSON secret must be an object of settings")
        return data

    from dotenv import dotenv_values

    # Lines without "=" come back with a None value; they are not settings.
    data = {key: value for key, value in dotenv_values(stream=io.StringIO(raw)).items() if value is not None}
    if not data:
        raise RuntimeError("the secret contains no settings (expected KEY=value lines or a JSON object)")
    return data


def _as_env_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value)


def _google_credentials_content(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(value)
    text = str(value).strip()
    if text.startswith("{"):
        return text
    try:
        return base64.b64decode(text, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise RuntimeError(f"{GOOGLE_CREDENTIALS_JSON_KEY} must be JSON or base64-encoded JSON") from exc


def _write_google_credentials(content: str) -> str:
    path = Path(os.environ.get(GOOGLE_CREDENTIALS_PATH_ENV) or DEFAULT_GOOGLE_CREDENTIALS_PATH)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
    except OSError as exc:
        raise RuntimeError(
            f"Could not write Google credentials from the AWS secret to {path}: {exc}. "
            "Make sure the directory is writable (do not mount it read-only)."
        ) from exc
    return str(path)


def load_app_secrets(fetch: SecretFetcher | None = None) -> list[str]:
    """Export the settings in the secret named by APP_SECRETS_NAME as environment variables.

    Returns the names of the variables that were set. Does nothing when
    APP_SECRETS_NAME is not set or the secret was already loaded in this process
    tree. Raises RuntimeError when the secret is named but cannot be read or
    parsed, so the app fails fast instead of running with missing configuration.
    """
    secret_id = os.getenv(SECRET_NAME_ENV, "").strip()
    if not secret_id or os.getenv(LOADED_MARKER_ENV) == secret_id:
        return []

    region = _region_for(secret_id)
    try:
        raw = (fetch or _fetch_secret_string)(secret_id, region)
    except Exception as exc:
        raise RuntimeError(f"Could not read AWS secret {secret_id!r} in {region}: {exc}") from exc

    try:
        data = parse_secret(raw)
    except RuntimeError as exc:
        raise RuntimeError(f"AWS secret {secret_id!r}: {exc}") from exc

    loaded: list[str] = []
    kept: list[str] = []
    for key, value in data.items():
        if key == GOOGLE_CREDENTIALS_JSON_KEY or value is None or value == "":
            continue
        if os.environ.get(key):
            kept.append(key)
            continue
        os.environ[key] = _as_env_value(value)
        loaded.append(key)

    credentials = data.get(GOOGLE_CREDENTIALS_JSON_KEY)
    if credentials:
        os.environ[GOOGLE_CREDENTIALS_PATH_ENV] = _write_google_credentials(_google_credentials_content(credentials))
        loaded.append(GOOGLE_CREDENTIALS_PATH_ENV)
    else:
        credentials_path = os.environ.get(GOOGLE_CREDENTIALS_PATH_ENV, "")
        if credentials_path and not Path(credentials_path).is_file():
            logger.warning(
                "%s points to %s, which does not exist. Mount the file or add %s to the secret.",
                GOOGLE_CREDENTIALS_PATH_ENV,
                credentials_path,
                GOOGLE_CREDENTIALS_JSON_KEY,
            )

    os.environ[LOADED_MARKER_ENV] = secret_id
    # Log names only, never values.
    logger.info("Loaded %d settings from AWS secret %s: %s", len(loaded), secret_id, ", ".join(sorted(loaded)))
    if kept:
        logger.info("Kept existing environment values for: %s", ", ".join(sorted(kept)))
    return loaded


def main(argv: list[str]) -> None:
    """Load the secret, then replace this process with the given command."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        load_app_secrets()
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    # Checked after the secret is loaded, because it can set CHAT_HISTORY_DB.
    from .data_volume import check as check_data_volume

    problem = check_data_volume()
    if problem:
        logger.error("Refusing to start: %s", problem)
        sys.exit(1)
    if argv:
        os.execvp(argv[0], argv)


if __name__ == "__main__":
    main(sys.argv[1:])
