from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:
    def load_dotenv(*_args, **_kwargs) -> None:
        return None

from .aws_secrets import load_app_secrets

# Pull settings from AWS Secrets Manager when APP_SECRETS_NAME is set. This runs
# before the .env file is read so the secret wins over a stale .env; in the Docker
# image the entrypoint has already loaded it and this call does nothing.
load_app_secrets()

_app_env_file = os.getenv("APP_ENV_FILE", "").strip()
if _app_env_file:
    load_dotenv(_app_env_file)
else:
    load_dotenv()


def _get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default)

def _get_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}

def _get_path_prefix(name: str, default: str) -> str:
    """URL path prefix with one leading slash and no trailing slash ("" means root)."""
    value = os.getenv(name, default).strip().strip("/")
    return f"/{value}" if value else ""

def _get_env_list(name: str) -> list[str]:
    value = os.getenv(name, "")
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = _get_env("GEMINI_API_KEY", "")
    google_api_key: str = _get_env("GOOGLE_API_KEY", "") or gemini_api_key
    gemini_fast_model: str = _get_env("GEMINI_FAST_MODEL", "gemini-2.5-flash")
    gemini_complex_model: str = _get_env("GEMINI_COMPLEX_MODEL", "gemini-2.5-pro")
    embedding_model: str = _get_env("GEMINI_EMBEDDING_MODEL", "models/embedding-001")
    use_vertexai: bool = _get_bool("USE_VERTEXAI", _get_bool("GOOGLE_GENAI_USE_VERTEXAI", False))
    vertex_project: str = _get_env("VERTEX_PROJECT", "") or _get_env("GOOGLE_CLOUD_PROJECT", "")
    vertex_location: str = _get_env("VERTEX_LOCATION", "") or _get_env("GOOGLE_CLOUD_LOCATION", "")

    # Explicit Gemini context caching for the static prompt prefix (system
    # instruction + schema), which is byte-identical on every request.
    gemini_cache_enabled: bool = _get_bool("GEMINI_CACHE_ENABLED", True)
    gemini_cache_ttl_seconds: int = int(_get_env("GEMINI_CACHE_TTL_SECONDS", "3600"))
    # Caches below the backend's minimum are rejected outright; skip the round-trip
    # for prompts we can already tell are too small. Roughly 4 chars per token.
    gemini_cache_min_chars: int = int(_get_env("GEMINI_CACHE_MIN_CHARS", "16384"))
    # Billing labels sent with every Gemini request (app, env, step, model tier,
    # department, country; never user or turn ids). They appear on the Cloud
    # Billing export so the dashboard can be reconciled with the invoice. If the
    # backend rejects labels, the worker stops sending them and logs a warning.
    gemini_request_labels_enabled: bool = _get_bool("GEMINI_REQUEST_LABELS_ENABLED", True)
    analytics_label_app: str = _get_env("ANALYTICS_LABEL_APP", "text2sql-chatbot")
    analytics_label_env: str = _get_env("ANALYTICS_LABEL_ENV", "prod")

    # Let the LLM choose which charts to offer. Falls back to the deterministic
    # presets whenever it is off, errors, or returns nothing renderable.
    chart_llm_enabled: bool = _get_bool("CHART_LLM_ENABLED", True)

    max_rows: int = int(_get_env("MAX_ROWS", "200"))
    # Rows pulled from the warehouse to feed the insight step. Independent of
    # max_rows, which governs only what is displayed and stored in history.
    insight_fetch_rows: int = int(_get_env("INSIGHT_FETCH_ROWS", "2000"))
    # Size ceiling for the serialized rows handed to the insight LLM. Budgeting in
    # characters rather than rows is deliberate: result width varies ~4x, so a row
    # count over- or under-shoots depending on shape. Well below the model's context
    # window; it exists to bound latency and keep the model's attention focused.
    insight_char_budget: int = int(_get_env("INSIGHT_CHAR_BUDGET", "60000"))
    # Rows kept at each end when a result overflows the budget and is aggregated.
    insight_edge_rows: int = int(_get_env("INSIGHT_EDGE_ROWS", "25"))
    chroma_dir: str = _get_env("CHROMA_DIR", "data/chroma")
    schema_file: str = _get_env("SCHEMA_FILE", "data/schema/schema_example.json")
    few_shot_file: str = _get_env("FEW_SHOT_FILE", "data/few_shots.json")
    schema_table_allowlist: list[str] = field(
        default_factory=lambda: _get_env_list("SCHEMA_TABLE_ALLOWLIST")
    )
    cors_allow_origins: list[str] = field(default_factory=lambda: _get_env_list("CORS_ALLOW_ORIGINS"))
    # Path prefix for every API endpoint, e.g. POST {api_prefix}/chat. Set API_PREFIX=/api
    # to serve the old paths. Normalised to a leading slash and no trailing slash.
    api_prefix: str = _get_path_prefix("API_PREFIX", "/api/chatbot")
    # How hierarchy filters reach the data_query SQL prompt.
    #   "prefilter" - regex-extracted filters are injected and the model is told to
    #                 apply them verbatim (historical behaviour).
    #   "llm"       - the model picks the filter columns itself from the question;
    #                 literal values are corrected afterwards by
    #                 FilterValueResolver.canonicalize_sql_filter_literals.
    # Forecast and recommendation always keep structured filters: those paths build
    # SQL deterministically rather than through the model.
    hierarchy_filter_mode: str = _get_env("HIERARCHY_FILTER_MODE", "prefilter").strip().lower()
    schema_top_k: int = int(_get_env("SCHEMA_TOP_K", "4"))
    example_top_k: int = int(_get_env("EXAMPLE_TOP_K", "2"))
    history_max_turns: int = int(_get_env("HISTORY_MAX_TURNS", "5"))
    history_max_rows: int = int(_get_env("HISTORY_MAX_ROWS", _get_env("MAX_ROWS", "200")))
    chat_history_db: str = _get_env("CHAT_HISTORY_DB", "data/chat_history.db")
    # Per-user profile that personalizes how insights are framed (never SQL).
    user_profile_enabled: bool = _get_bool("USER_PROFILE_ENABLED", True)
    user_profile_history_limit: int = int(_get_env("USER_PROFILE_HISTORY_LIMIT", "20"))
    # Rebuild the LLM summary every N interactions (kept off the request path).
    user_profile_refresh_every: int = int(_get_env("USER_PROFILE_REFRESH_EVERY", "3"))
    qdrant_url: str = _get_env("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = _get_env("QDRANT_COLLECTION", "question_query_examples")
    redis_url: str = _get_env("REDIS_URL", "redis://localhost:6379/0")
    filter_cache_redis_key: str = _get_env("FILTER_CACHE_REDIS_KEY", "filter:value_cache")
    filter_alias_redis_key: str = _get_env("FILTER_ALIAS_REDIS_KEY", "filter:value_aliases")
    # Polled chat jobs (POST /chat/jobs). The store must be shared by every worker:
    # "redis", "file" (CHAT_JOB_DIR, one container only), or "auto" (Redis if it answers).
    chat_job_store: str = _get_env("CHAT_JOB_STORE", "auto").strip().lower()
    chat_job_dir: str = _get_env("CHAT_JOB_DIR", "/tmp/chat_jobs")
    chat_job_ttl_seconds: int = int(_get_env("CHAT_JOB_TTL_SECONDS", "3600"))
    # A running job that has not checked in for this long is reported as failed.
    chat_job_stale_seconds: int = int(_get_env("CHAT_JOB_STALE_SECONDS", "120"))
    chat_job_poll_interval_ms: int = int(_get_env("CHAT_JOB_POLL_INTERVAL_MS", "1000"))
    filter_cache_refresh_user_email: str = _get_env("FILTER_CACHE_REFRESH_USER_EMAIL", "")
    filter_cache_max_values_per_column: int = int(_get_env("FILTER_CACHE_MAX_VALUES_PER_COLUMN", "20000"))
    filter_match_min_confidence: float = float(_get_env("FILTER_MATCH_MIN_CONFIDENCE", "0.72"))

    snowflake_account: str = _get_env("SNOWFLAKE_ACCOUNT", "")
    snowflake_user: str = _get_env("SNOWFLAKE_USER", "")
    snowflake_password: str = _get_env("SNOWFLAKE_PASSWORD", "")
    snowflake_warehouse: str = _get_env("SNOWFLAKE_WAREHOUSE", "")
    snowflake_database: str = _get_env("SNOWFLAKE_DATABASE", "")
    snowflake_schema: str = _get_env("SNOWFLAKE_SCHEMA", "")
    snowflake_role: str = _get_env("SNOWFLAKE_ROLE", "")
    snowflake_authenticator: str = _get_env("SNOWFLAKE_AUTHENTICATOR", "")
    snowflake_auth_method: str = _get_env("SNOWFLAKE_AUTH_METHOD", "password")
    snowflake_statement_timeout_seconds: int = int(_get_env("SNOWFLAKE_STATEMENT_TIMEOUT_SECONDS", "600"))
    aws_region: str = _get_env("AWS_REGION", _get_env("AWS_DEFAULT_REGION", ""))
    aws_secret_name: str = _get_env("AWS_SECRET_NAME", "")
    aws_access_key_id: str = _get_env("AWS_ACCESS_KEY_ID", "")
    aws_secret_access_key: str = _get_env("AWS_SECRET_ACCESS_KEY", "")
    aws_session_token: str = _get_env("AWS_SESSION_TOKEN", "")

    request_timeout_s: int = int(_get_env("REQUEST_TIMEOUT_S", "90"))
    genai_retry_attempts: int = int(_get_env("GENAI_RETRY_ATTEMPTS", "2"))
    # Gemini 2.5 "thinking" budget (tokens). 0 disables thinking (huge latency
    # win for structured tasks); -1 leaves the model default (dynamic thinking).
    # Flash supports 0; Pro requires >=128, so 0 is treated as "leave default".
    gemini_thinking_budget_fast: int = int(_get_env("GEMINI_THINKING_BUDGET_FAST", "0"))
    gemini_thinking_budget_pro: int = int(_get_env("GEMINI_THINKING_BUDGET_PRO", "-1"))
    forecast_llm_temperature: float = float(_get_env("FORECAST_LLM_TEMPERATURE", "0"))
    forecast_llm_top_p: float = float(_get_env("FORECAST_LLM_TOP_P", "1"))
    forecast_llm_top_k: int = int(_get_env("FORECAST_LLM_TOP_K", "1"))
    forecast_llm_seed: int = int(_get_env("FORECAST_LLM_SEED", "7"))
    forecast_enabled: bool = _get_bool("FORECAST_ENABLED", True)
    forecast_horizon_years: int = int(_get_env("FORECAST_HORIZON_YEARS", "2"))
    forecast_min_history_points: int = int(_get_env("FORECAST_MIN_HISTORY_POINTS", "3"))
    forecast_min_non_zero_points: int = int(_get_env("FORECAST_MIN_NON_ZERO_POINTS", "6"))
    forecast_min_non_zero_ratio: float = float(_get_env("FORECAST_MIN_NON_ZERO_RATIO", "0.15"))
    forecast_rank_tie_mae_pct: float = float(_get_env("FORECAST_RANK_TIE_MAE_PCT", "0.02"))
    forecast_confidence_level: int = int(_get_env("FORECAST_CONFIDENCE_LEVEL", "80"))
    forecast_model_type: str = _get_env("FORECAST_MODEL_TYPE", "exponential_smoothing")

    jwt_secret: str = _get_env("JWT_SECRET", "")
    jwt_algorithm: str = _get_env("JWT_ALGORITHM", "HS256")
    jwt_expiry_minutes: int = int(_get_env("JWT_EXPIRY_MINUTES", "60"))
    user_access_table: str = _get_env("USER_ACCESS_TABLE", "T_EMPACCESS_DASHBOARD")
    # Snowflake table/view with one or more rows per employee: EMAILID, EMPLOYEENAME,
    # DEPARTMENT, WORKCOUNTRY. Analytics reads name, department and work country from
    # it by the asking employee's email. Empty disables the lookup.
    employee_directory_table: str = _get_env("EMPLOYEE_DIRECTORY_TABLE", "T_EMPACCESS_DASHBOARD_ACCESS")

    # Usage analytics report days and time-of-day slots in this fixed UTC offset.
    # Default 240 = UTC+4 (Gulf Standard Time, no daylight saving).
    analytics_utc_offset_minutes: int = int(_get_env("ANALYTICS_UTC_OFFSET_MINUTES", "240"))
    # Crash-safe telemetry journal directory. Default: <CHAT_HISTORY_DB dir>/analytics_journal.
    # Must be on the same persistent volume as the database.
    analytics_journal_dir: str = _get_env("ANALYTICS_JOURNAL_DIR", "")
    # Delete analytics turns older than this many days. 0 keeps everything.
    analytics_retention_days: int = int(_get_env("ANALYTICS_RETENTION_DAYS", "0"))

    # Model price registry (llm_model_prices table): manual prices + seed/catalog fallbacks.
    # Every worker reloads it this often, so prices added through the API apply without a restart.
    pricing_registry_enabled: bool = _get_bool("PRICING_REGISTRY_ENABLED", True)
    pricing_reload_seconds: float = float(_get_env("PRICING_RELOAD_SECONDS") or "60")
    # JSON file of default prices inserted (once) as source='seed'.
    # Empty = the bundled app/analytics/pricing/default_model_prices.json; "none" = no seeding.
    pricing_seed_file: str = (
        ""
        if _get_env("PRICING_SEED_FILE").lower() in {"none", "off", "0", "false"}
        else _get_env("PRICING_SEED_FILE")
        or str(Path(__file__).resolve().parent / "analytics" / "pricing" / "default_model_prices.json")
    )
    # Emails (comma separated, case-insensitive) allowed to add prices/aliases and trigger
    # repricing through /analytics/pricing/*. Empty = those write endpoints are disabled.
    analytics_admin_emails: list[str] = field(
        default_factory=lambda: [e.lower() for e in _get_env_list("ANALYTICS_ADMIN_EMAILS")]
    )

    # Automatic price updates: Google's official list prices from the Cloud Billing Catalog
    # API, read in the background and stored as a new dated 'catalog' price only when a price
    # changes. Without credentials it logs once and the seed/manual prices stay in use.
    pricing_catalog_enabled: bool = _get_bool("PRICING_CATALOG_ENABLED", True)
    # API key allowed to call the Cloud Billing API (cloudbilling.googleapis.com).
    # Empty = Application Default Credentials (e.g. the VM's service account).
    pricing_catalog_api_key: str = _get_env("PRICING_CATALOG_API_KEY", "")
    # A file holding just the key, re-read every few minutes so a key added after
    # deployment works without a restart. Default: next to CHAT_HISTORY_DB (data volume).
    pricing_catalog_api_key_file: str = _get_env("PRICING_CATALOG_API_KEY_FILE", "") or str(
        Path(_get_env("CHAT_HISTORY_DB", "data/chat_history.db")).resolve().parent / "pricing_catalog_api_key"
    )
    # How often to look for a new/changed key (local read only; no network without a key).
    pricing_catalog_key_check_seconds: float = float(_get_env("PRICING_CATALOG_KEY_CHECK_SECONDS") or "300")
    # Billing services to read (display name or service id). "Vertex AI" prices are stored
    # as provider google_vertex, "Gemini API" prices as provider google.
    pricing_catalog_services: list[str] = field(
        default_factory=lambda: _get_env_list("PRICING_CATALOG_SERVICES") or ["Vertex AI"]
    )
    # How often to read the catalog (a few small free requests). Each read asks for the price
    # timeline since the last one, so a change is dated from when Google made it and the calls
    # made since then are re-costed; reading every 6 h keeps the live dashboard close behind.
    pricing_refresh_hours: float = float(_get_env("PRICING_REFRESH_HOURS") or "6")
    # Safety check: a catalog price more than this many times higher or lower than the stored
    # price is treated as a misread SKU and not stored (logged as an error). 0 = no check.
    pricing_catalog_max_change: float = float(_get_env("PRICING_CATALOG_MAX_CHANGE") or "5")
    # Optional: a catalog price that moves more than this fraction (0.25 = 25%) is held for a person
    # to confirm (listed on /pricing/status as held_catalog_prices). Default 0: every real price
    # change applies automatically; only misreads (cached > input > output, MAX_CHANGE) are held.
    pricing_catalog_hold_change: float = float(_get_env("PRICING_CATALOG_HOLD_CHANGE") or "0")

    # Azure AD (Entra ID) sign-in verification for /auth/login. When tenant and
    # client id are set, a posted id_token is verified against Microsoft's keys.
    azure_ad_tenant_id: str = _get_env("AZURE_AD_TENANT_ID", "")
    azure_ad_client_id: str = _get_env("AZURE_AD_CLIENT_ID", "")
    # When true, /auth/login refuses requests without a valid Azure AD id_token.
    auth_require_azure_token: bool = _get_bool("AUTH_REQUIRE_AZURE_TOKEN", False)

    # Ship logs to S3 (see app/s3_logging.py). Off unless LOG_S3_BUCKET is set.
    log_s3_bucket: str = _get_env("LOG_S3_BUCKET", "")
    log_s3_prefix: str = _get_env("LOG_S3_PREFIX", "dsa-chatbot")
    log_s3_region: str = _get_env("LOG_S3_REGION", "")
    log_s3_flush_seconds: float = float(_get_env("LOG_S3_FLUSH_SECONDS", "60"))
    # Optional keys used only for log uploads; leave empty to use the IAM role.
    log_s3_access_key_id: str = _get_env("LOG_S3_ACCESS_KEY_ID", "")
    log_s3_secret_access_key: str = _get_env("LOG_S3_SECRET_ACCESS_KEY", "")


settings = Settings()
