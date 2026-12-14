import base64
import json
import os
import stat
import sys

import pytest

from app.aws_secrets import load_app_secrets, parse_secret

ARN = "arn:aws:secretsmanager:eu-west-1:123456789012:secret:dsa-chatbot-dev-AbCdEf"

DOTENV_SECRET = """\
GEMINI_API_KEY=gem-key
GOOGLE_API_KEY=
SNOWFLAKE_ACCOUNT=acme-xy123.ap-south-1.aws
SNOWFLAKE_AUTH_METHOD=aws_secrets_key_pair
AWS_REGION=ap-south-1
MAX_ROWS=70
SCHEMA_TABLE_ALLOWLIST=HEXA_DEV.V1,HEXA_DEV.V2
"""


@pytest.fixture
def clean_env(monkeypatch):
    for key in (
        "APP_SECRETS_NAME",
        "APP_SECRETS_REGION",
        "APP_SECRETS_LOADED",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_AUTH_METHOD",
        "SNOWFLAKE_PASSWORD",
        "MAX_ROWS",
        "USE_VERTEXAI",
        "SCHEMA_TABLE_ALLOWLIST",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def _fetcher(payload, calls=None):
    def fetch(secret_id, region):
        if calls is not None:
            calls.append((secret_id, region))
        return payload if isinstance(payload, str) else json.dumps(payload)

    return fetch


def test_does_nothing_without_secret_name(clean_env):
    calls = []
    assert load_app_secrets(fetch=_fetcher(DOTENV_SECRET, calls)) == []
    assert calls == []
    assert "GEMINI_API_KEY" not in os.environ


def test_loads_dotenv_format_secret(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    loaded = load_app_secrets(fetch=_fetcher(DOTENV_SECRET))
    assert "GOOGLE_API_KEY" not in loaded  # empty values are skipped
    assert os.environ["GEMINI_API_KEY"] == "gem-key"
    assert os.environ["SNOWFLAKE_ACCOUNT"] == "acme-xy123.ap-south-1.aws"
    assert os.environ["MAX_ROWS"] == "70"
    assert os.environ["SCHEMA_TABLE_ALLOWLIST"] == "HEXA_DEV.V1,HEXA_DEV.V2"
    assert "GOOGLE_API_KEY" not in os.environ


def test_loads_json_format_secret(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    load_app_secrets(fetch=_fetcher({"SNOWFLAKE_ACCOUNT": "acme", "MAX_ROWS": 500, "USE_VERTEXAI": True, "X": None}))
    assert os.environ["SNOWFLAKE_ACCOUNT"] == "acme"
    assert os.environ["MAX_ROWS"] == "500"
    assert os.environ["USE_VERTEXAI"] == "true"
    assert "X" not in os.environ


def test_region_comes_from_arn_not_the_secrets_own_aws_region(clean_env):
    # AWS_REGION in the secret is for the Snowflake key-pair secret, and an
    # AWS_REGION already in the environment must not override the ARN either.
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    clean_env.setenv("AWS_REGION", "ap-south-1")
    calls = []
    load_app_secrets(fetch=_fetcher(DOTENV_SECRET, calls))
    assert calls == [(ARN, "eu-west-1")]


def test_region_for_plain_name(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", "dsa/chatbot/dev")
    clean_env.setenv("APP_SECRETS_REGION", "eu-west-1")
    clean_env.setenv("AWS_REGION", "ap-south-1")
    calls = []
    load_app_secrets(fetch=_fetcher("A=1", calls))
    assert calls == [("dsa/chatbot/dev", "eu-west-1")]


def test_missing_region_fails_clearly(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", "dsa/chatbot/dev")
    with pytest.raises(RuntimeError, match="AWS region"):
        load_app_secrets(fetch=_fetcher("A=1"))


def test_existing_env_values_win(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    clean_env.setenv("SNOWFLAKE_ACCOUNT", "override")
    clean_env.setenv("MAX_ROWS", "")  # empty values are filled from the secret
    loaded = load_app_secrets(fetch=_fetcher(DOTENV_SECRET))
    assert os.environ["SNOWFLAKE_ACCOUNT"] == "override"
    assert os.environ["MAX_ROWS"] == "70"
    assert "SNOWFLAKE_ACCOUNT" not in loaded


def test_secret_is_fetched_once_per_process_tree(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    calls = []
    load_app_secrets(fetch=_fetcher(DOTENV_SECRET, calls))
    assert os.environ["APP_SECRETS_LOADED"] == ARN
    assert load_app_secrets(fetch=_fetcher(DOTENV_SECRET, calls)) == []
    assert len(calls) == 1


def test_unreadable_secret_fails_fast(clean_env):
    clean_env.setenv("APP_SECRETS_NAME", ARN)

    def failing(_secret_id, _region):
        raise PermissionError("AccessDeniedException")

    with pytest.raises(RuntimeError, match="Could not read AWS secret"):
        load_app_secrets(fetch=failing)
    assert "APP_SECRETS_LOADED" not in os.environ


@pytest.mark.parametrize("payload", ["", "   \n", "{not json", "[1, 2]"])
def test_unparseable_secret_fails_fast(clean_env, payload):
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    with pytest.raises(RuntimeError, match="AWS secret"):
        load_app_secrets(fetch=_fetcher(payload))


def test_parse_secret_handles_quotes_and_comments():
    data = parse_secret('# comment\nA="x y"\nexport B=2\nC=\n')
    assert data == {"A": "x y", "B": "2", "C": ""}


@pytest.mark.parametrize("encode", [False, True])
def test_google_credentials_are_written_to_a_private_file(clean_env, tmp_path, encode):
    target = tmp_path / "creds" / "service-account.json"
    service_account = {"type": "service_account", "project_id": "demo"}
    text = json.dumps(service_account)
    value = base64.b64encode(text.encode()).decode() if encode else text
    clean_env.setenv("APP_SECRETS_NAME", ARN)
    clean_env.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(target))
    loaded = load_app_secrets(fetch=_fetcher(f"GOOGLE_APPLICATION_CREDENTIALS_JSON='{value}'\n"))
    assert "GOOGLE_APPLICATION_CREDENTIALS" in loaded
    assert "GOOGLE_APPLICATION_CREDENTIALS_JSON" not in os.environ
    assert json.loads(target.read_text(encoding="utf-8")) == service_account
    if sys.platform != "win32":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
