# Distribution Dashboard Text2SQL Chatbot: Architecture

This document describes how the application is built, deployed and connected, so that a
CI/CD pipeline can be designed for it. It reflects the `development` branch of
`RedingtonGulfFZE/reg-dsa-conversational-ai-application` as of 29 September 2026.

## 1. What the application does

Business users sign in with their company email and ask questions in plain English
about distribution data (revenue, gross margin, inventory, receivables, backlog,
working capital). The backend turns each question into a read-only Snowflake SQL query,
runs it, and returns a written answer with the result rows, chart suggestions and
follow-up questions. It can also produce forecasts and partner recommendations from the
same data.

## 2. System context

```mermaid
flowchart LR
    user(["Business user<br/>(browser)"])
    fe["Web frontend<br/>React 18 + Vite SPA"]
    api["Backend API<br/>FastAPI on Gunicorn + Uvicorn<br/>port 8000"]
    sf[("Snowflake<br/>HEXA_DEV.VW_GENAI_* views<br/>user access table")]
    gem["Google Gemini<br/>API key or Vertex AI"]
    qd[("Qdrant<br/>example question and SQL pairs")]
    rd[("Redis<br/>filter value cache")]
    sq[("SQLite file<br/>chat history, user profiles")]
    aws["AWS Secrets Manager<br/>app settings, Snowflake key pair"]
    s3logs[("Amazon S3<br/>application logs")]

    user --> fe
    fe -- "HTTPS JSON, Bearer JWT" --> api
    api -- "read-only SQL" --> sf
    api -- "LLM calls, embeddings" --> gem
    api -- "similarity search" --> qd
    api -- "filter values, aliases" --> rd
    api -- "read and write" --> sq
    api -. "read settings and private key at startup" .-> aws
    api -. "upload logs every minute" .-> s3logs
```

## 3. Components

| Component | Technology | Where it lives in the repo | Runtime | Holds state? |
| --- | --- | --- | --- | --- |
| Web frontend | React 18, Vite 8, Chart.js | `frontend/` | Static files in a browser | No |
| Backend API | Python 3.11, FastAPI, LangGraph, LangChain | `app/` | Docker container, Gunicorn with 4 Uvicorn workers, port 8000 | Yes, SQLite file on a volume |
| Text2SQL pipeline | LangGraph state graph | `app/graph.py`, `app/pipeline.py` | Inside the backend | No |
| Forecast engine | statsmodels, statsforecast, XGBoost | `app/forecasting.py` | Inside the backend, CPU only | No |
| Data warehouse | Snowflake | External | Managed service | Source of truth |
| Language models | Gemini 2.5 Flash and Pro, Gemini embeddings | External | Google API or Vertex AI | No |
| Vector store | Qdrant | External container | Port 6333 | Yes, example pairs |
| Cache | Redis 7 | External container | Port 6379 | Yes, rebuildable cache |
| Developer scripts | Python CLI tools | `scripts/` | Run by hand, not in the image | No |

Only the backend is containerised. The Docker image contains `app/` and `data/`; it does
not contain `frontend/`, `scripts/` or `tests/`.

## 4. How a request flows

### 4.1 Sign-in

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as Backend API
    participant S as Snowflake
    B->>A: POST /api/chatbot/auth/login {email}
    A->>S: Look up email in USER_ACCESS_TABLE
    S-->>A: Access row (tabs, reports)
    A-->>B: JWT (HS256, JWT_EXPIRY_MINUTES) + access claims
    Note over B: Token stored in browser localStorage
    B->>A: POST /api/chatbot/auth/refresh (Bearer token, may be expired)
    A-->>B: New JWT
```

### 4.2 Asking a question

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as Backend API
    participant G as Gemini
    participant R as Redis
    participant Q as Qdrant
    participant S as Snowflake
    participant L as SQLite
    B->>A: POST /api/chatbot/chat or /api/chatbot/chat/stream (Bearer JWT)
    A->>L: Load recent turns for the session
    A->>G: Classify intent and resolve follow-ups
    A->>R: Match filter values (company, country, category...)
    A->>G: Embed the question
    A->>Q: Find similar example questions and SQL
    A->>G: Generate read-only SQL
    A->>A: Validate SQL (SELECT/WITH only, allowed views, row limit)
    A->>S: Run SQL
    S-->>A: Rows
    A->>G: Write the answer, follow-ups and chart options
    A->>L: Store the turn and update the user profile
    A-->>B: Answer, SQL, rows, charts, follow-ups
```

`/api/chatbot/chat/stream` returns the same result as newline-delimited JSON progress events.
Some corporate proxies (Netskope, for example) hold a streamed response until it ends, so
those events arrive all at once. `POST /api/chatbot/chat/jobs` runs the same pipeline in the
background and returns a job id; the browser then polls `GET /api/chatbot/chat/jobs/{id}?since=N`
for the events produced since its last poll. Job state is kept in Redis when it is reachable,
otherwise in `CHAT_JOB_DIR` on local disk, which is shared by one container's workers only.

### 4.3 Text2SQL pipeline

The pipeline is a LangGraph state graph. Every question enters at `classify_intent`.

```mermaid
flowchart TD
    start([Question]) --> classify[classify_intent]
    classify -- restricted --> restricted[restricted] --> done([End])
    classify -- not about data --> nondata[non_data] --> done
    classify -- needs clarification --> clarify[clarify]
    classify -- follow-up answerable from history --> fua[follow_up_answer]
    classify -- data, forecast or recommendation --> filters[resolve_hierarchy_filters]
    filters -- ambiguous filter --> clarify
    filters --> retrieve[retrieve_context]
    retrieve --> gen[generate_sql]
    gen -- ambiguous or no matching data --> clarify
    gen --> validate[validate_sql]
    validate -- invalid --> repair[repair_sql]
    repair -- no matching data --> clarify
    repair --> validate
    validate -- valid --> exec[execute_sql]
    validate -- still invalid, recommendation --> recfb[recommendation_fallback_sql]
    validate -- still invalid --> error[error] --> done
    recfb --> validate
    exec -- SQL error --> repair
    exec -- error after repairs --> error
    exec -- forecast --> forecast[forecast] --> fans[generate_forecast_answer]
    exec -- result too large --> refine[refine]
    exec -- ok --> format[format_results] --> answer[generate_answer]
    answer --> follow[suggest_followups]
    fans --> follow
    fua --> follow
    follow --> chart[chart] --> store[store_history] --> done
    clarify --> store
    refine --> store
```

Safety controls in the pipeline:

- Only `SELECT` and `WITH` statements are executed; DDL and DML are rejected.
- Queries may only reference the views in `SCHEMA_TABLE_ALLOWLIST`.
- A failing query is repaired up to twice, the second time with the stronger model.
- Results above `MAX_ROWS` are not displayed in full; very large results ask the user to narrow the question.
- Users see a plain error message; raw database errors stay in the logs.

Schema context comes from the JSON file in `SCHEMA_FILE` (`data/schema/schema_example.json`),
which is baked into the image. Qdrant supplies only the few-shot example pairs.

## 5. Data stores and persistence

| Store | What it holds | How it is filled | If it is lost |
| --- | --- | --- | --- |
| Snowflake | Business data views and the user access table | Owned by the data team | Application cannot work |
| Qdrant collection `QDRANT_COLLECTION` | Example question and SQL pairs with embeddings | `scripts/ingest_question_query_qdrant.py` from the Excel workbook in `data/`, plus `POST /api/chatbot/vector/examples/ingest` | SQL quality drops; re-run the ingest script |
| Redis keys `FILTER_CACHE_REDIS_KEY`, `FILTER_ALIAS_REDIS_KEY` | Distinct filter values read from Snowflake, and learned aliases | `POST /api/chatbot/filters/cache/refresh` | Filter matching degrades until refreshed; learned aliases are lost |
| SQLite file `CHAT_HISTORY_DB` | Chat history per session, per-user profiles | Written by the backend on every turn | Users lose conversation context and personalisation |

The SQLite file lives on the `/app/data` volume. Because it is a local file, the backend
must run as a single instance per volume. Running several backend replicas behind a load
balancer would need this store moved to a shared database first.

## 6. Current deployment

Today the application runs on one Linux server with Docker, as described in
`data/DOCKER_OPERATIONS.md`. All three containers use host networking, so the backend
reaches Redis and Qdrant on `localhost`.

```mermaid
flowchart TB
    subgraph host["Linux server, Docker with host networking"]
        be["distribution-db-chatbot<br/>backend image, port 8000"]
        rd["redington-redis<br/>redis:7-alpine, port 6379"]
        qd["redington-qdrant<br/>port 6333"]
        env["APP_SECRETS_NAME<br/>baked into the image, or an --env-file"]
        dv[("./data bind mount<br/>to /app/data")]
        cv[("./credentials bind mount<br/>to /app/credentials, read-only")]
        rv[("redington-redis-data volume")]
        qv[("Qdrant data volume")]
        env --> be
        dv --- be
        cv --- be
        rv --- rd
        qv --- qd
        be --> rd
        be --> qd
    end
    be --> ext["Snowflake, Gemini, AWS Secrets Manager"]
```

The image is currently built on the server with `docker build`. The GitHub workflow in
section 8 also publishes images to GitHub Container Registry, but nothing deploys those
images yet. How the frontend is hosted today is not recorded in the repository.

### 6.1 Settings from AWS Secrets Manager

The container does not need an `.env` file. When `APP_SECRETS_NAME` is set, the
entrypoint (`docker/entrypoint.sh`, which runs `python -m app.aws_secrets`) reads that
secret before Gunicorn starts and exports every setting in it as an environment variable,
so all workers inherit them. AWS credentials come from the VM's IAM role.

```mermaid
flowchart LR
    vm["EC2 VM with IAM role"] --> be["Backend container<br/>env: APP_SECRETS_NAME"]
    be -- "GetSecretValue via the role" --> sm[("App settings secret<br/>dsa-AI-chatbot-dev, eu-west-1")]
    be -- "key-pair login" --> sk[("Snowflake key secret<br/>AWS_SECRET_NAME, AWS_REGION")]
```

- **Which secret.** The Docker workflow bakes the ARN into the image as the
  `APP_SECRETS_NAME` build argument; `development` images use
  `arn:aws:secretsmanager:eu-west-1:354918382818:secret:dsa-AI-chatbot-dev-Y1ER0O`.
  Add a line to the "Select Settings Secret" step when staging or production get their
  own secret. `docker run -e APP_SECRETS_NAME=...` overrides the baked value.
- **Format.** The secret holds `.env` text (`KEY=value` lines, as in `.env.example`) or a
  JSON object with the same names. Empty values are skipped.
- **Region.** Taken from the ARN. `AWS_REGION` inside the secret is only for the Snowflake
  key secret and does not affect this lookup. For a plain secret name, set
  `APP_SECRETS_REGION`.
- **Precedence.** A variable already set on the container (`docker run -e`) wins over the
  secret, and the secret wins over an `/app/.env` file.
- **Google service account.** Vertex AI embeddings need the file named in
  `GOOGLE_APPLICATION_CREDENTIALS`. Either mount it, or add
  `GOOGLE_APPLICATION_CREDENTIALS_JSON` (the JSON on one line, or base64) to the secret and
  the entrypoint writes it with owner-only permissions. Do not mount `/app/credentials`
  read-only in that case.
- **Start-up settings.** `WEB_CONCURRENCY` and `GUNICORN_TIMEOUT` are read by the start
  command before Python runs, so they must be set on the container, not in the secret.
- **Failures.** If the secret cannot be read or parsed, the container stops at startup and
  logs the reason. Only setting names are logged, never values.

The VM's IAM role needs read access to both secrets:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "secretsmanager:GetSecretValue",
      "Resource": [
        "arn:aws:secretsmanager:eu-west-1:354918382818:secret:dsa-AI-chatbot-dev-*",
        "arn:aws:secretsmanager:ap-south-1:<account-id>:secret:redington-snowflake-keypair-chatbot-app-*"
      ]
    }
  ]
}
```

If the secrets use a customer-managed KMS key, also allow `kms:Decrypt` on it. Once the
role can read the Snowflake key secret, remove `AWS_ACCESS_KEY_ID` and
`AWS_SECRET_ACCESS_KEY` from the settings secret so no long-lived AWS keys are stored.

With host networking, as used today, the container reaches the IAM role directly. With
bridge networking, set the EC2 instance metadata hop limit to 2 or the container cannot
get the role's credentials.

## 7. Configuration and secrets

The backend reads environment variables. They come from, in order of precedence, the
process environment (for example `docker run -e`), the AWS secret named in
`APP_SECRETS_NAME` (see 6.1), and the file named in `APP_ENV_FILE` (the image sets
`/app/.env`). `.env.example` lists them all.

### 7.1 Secrets (store in a secret manager, never in the image)

| Variable | Used for |
| --- | --- |
| `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Gemini API access |
| `GOOGLE_APPLICATION_CREDENTIALS` file | Vertex AI service account JSON, mounted at `/app/credentials/service-account.json` |
| `SNOWFLAKE_PASSWORD` | Password authentication to Snowflake |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_SECRET_NAME` | Key-pair authentication to Snowflake via AWS Secrets Manager |
| `JWT_SECRET` | Signing user tokens; the API refuses to issue tokens without it |

### 7.2 Environment-specific settings

| Group | Variables |
| --- | --- |
| Snowflake | `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_DATABASE`, `SNOWFLAKE_SCHEMA`, `SNOWFLAKE_ROLE`, `SNOWFLAKE_AUTHENTICATOR`, `SNOWFLAKE_AUTH_METHOD`, `USER_ACCESS_TABLE`, `SCHEMA_TABLE_ALLOWLIST` |
| Google | `USE_VERTEXAI`, `VERTEX_PROJECT`, `VERTEX_LOCATION`, `GEMINI_FAST_MODEL`, `GEMINI_COMPLEX_MODEL`, `GEMINI_EMBEDDING_MODEL` |
| Dependencies | `QDRANT_URL`, `QDRANT_COLLECTION`, `REDIS_URL` |
| Web | `CORS_ALLOW_ORIGINS` (all origins are allowed when empty), `JWT_EXPIRY_MINUTES` |
| Runtime | `WEB_CONCURRENCY` (default 4), `GUNICORN_TIMEOUT` (default 600 s), `REQUEST_TIMEOUT_S`, `MAX_ROWS`, `CHAT_HISTORY_DB` |

### 7.3 Frontend build-time settings

Vite bakes these into the JavaScript bundle at build time, so each environment needs its
own frontend build. When unset, they point to `http://127.0.0.1:8000`.

| Variable | Purpose |
| --- | --- |
| `VITE_CHAT_ENDPOINT`, `VITE_CHAT_STREAM_ENDPOINT` | Chat API URLs |
| `VITE_AUTH_LOGIN_ENDPOINT`, `VITE_AUTH_REFRESH_ENDPOINT` | Sign-in API URLs |
| `VITE_HIDE_FORECAST_PANEL`, `VITE_FORECAST_SHOW_TOP_ONLY` | Feature switches |

### 7.4 Network access

| Direction | From | To | Port |
| --- | --- | --- | --- |
| Inbound | Users' browsers | Frontend host | 443 |
| Inbound | Users' browsers | Backend API | 8000, or 443 behind a reverse proxy |
| Outbound | Backend | Snowflake account (`*.snowflakecomputing.com`) | 443 |
| Outbound | Backend | Gemini API or Vertex AI (`*.googleapis.com`) | 443 |
| Outbound | Backend | AWS Secrets Manager, for the settings secret and the Snowflake key | 443 |
| Outbound | Backend | Amazon S3, when `LOG_S3_BUCKET` is set | 443 |
| Internal | Backend | Redis | 6379 |
| Internal | Backend | Qdrant | 6333 |

### 7.5 API endpoints

Every endpoint is served under `API_PREFIX`, which defaults to `/api/chatbot`, so the
full address is `http://<server>:8000/api/chatbot/<path>`. Setting `API_PREFIX=/api`
serves the older paths such as `/api/chat`. `/health` is also served at the root for
container and load-balancer health checks. A proxy that routes by path should forward
`/api/chatbot/*` to port 8000.

| Method and path | Auth | Purpose |
| --- | --- | --- |
| `GET /health`, `GET /api/chatbot/health` | None | Liveness check; returns `{"status": "ok"}` without checking dependencies |
| `GET /api/chatbot/docs` | None | Interactive API documentation |
| `POST /api/chatbot/auth/login` | None | Issue a JWT for an authorised email |
| `POST /api/chatbot/auth/refresh` | JWT, may be expired | Issue a fresh JWT |
| `POST /api/chatbot/chat` | JWT | Ask a question |
| `POST /api/chatbot/chat/stream` | JWT | Ask a question with streamed progress |
| `POST /api/chatbot/chat/jobs` | JWT | Ask a question in the background; returns a job id to poll |
| `GET /api/chatbot/chat/jobs/{job_id}?since=N` | JWT | Progress events for a job since cursor `N` |
| `GET /api/chatbot/filters/companies` | JWT | Company list for the filter dropdown |
| `POST /api/chatbot/filters/cache/refresh` | JWT | Rebuild the Redis filter cache from Snowflake |
| `POST /api/chatbot/vector/examples/ingest` | JWT | Add an example question and SQL pair to Qdrant |

### 7.7 Logs

The backend logs every HTTP request (Gunicorn access log), each chat request with the
user's email, a question preview, the generated SQL, the pipeline route and timings, and
every error with its stack trace. `LOG_LEVEL` sets the detail level (default `INFO`).

Logs go to two places:

- **Container output,** readable with `docker logs`. This copy is lost when the container
  is removed, for example on every redeploy.
- **Amazon S3,** when `LOG_S3_BUCKET` is set. Each backend worker uploads its log lines as
  a gzip-compressed object every `LOG_S3_FLUSH_SECONDS` (default 60), sooner when a lot of
  logs build up, and once more when the worker stops. Objects are laid out by UTC date:

```text
s3://<LOG_S3_BUCKET>/<LOG_S3_PREFIX>/YYYY/MM/DD/<HHMMSS>-<host>-<pid>-<seq>.log.gz
```

| Variable | Purpose |
| --- | --- |
| `LOG_S3_BUCKET` | Bucket name; S3 shipping is off when empty |
| `LOG_S3_PREFIX` | Folder inside the bucket, for example `dsa-chatbot/prod` |
| `LOG_S3_REGION` | Bucket region; defaults to `AWS_REGION` |
| `LOG_S3_FLUSH_SECONDS` | Upload interval |
| `LOG_S3_ACCESS_KEY_ID`, `LOG_S3_SECRET_ACCESS_KEY` | Optional keys used only for log uploads. Leave empty to use the VM's IAM role. If used, keep them in the deployment's secret store, never in the repository |

If S3 cannot be reached, the backend keeps running. Unsent lines are kept in memory, up to
50 MB per worker with the oldest dropped first, and retried on the next upload. Lines from
the last interval before a worker is killed abruptly can be lost; the container output
still has them.

With the IAM role, add this statement to the role's policy:

```json
{
  "Effect": "Allow",
  "Action": "s3:PutObject",
  "Resource": "arn:aws:s3:::<log-bucket>/dsa-chatbot/*"
}
```

The logs contain user emails, questions and SQL, so the bucket should block public access,
use default encryption, and have a lifecycle rule that deletes objects after the agreed
retention period.

## 8. Build and release today

| Branch or tag | Purpose |
| --- | --- |
| `development` | Integration branch |
| `staging` | Pre-production |
| `production` | Production |
| `v*` tags | Releases |

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `docker.yml` | Push to `development`, `staging`, `production`, `v*` tags; pull requests | Builds the backend image for `linux/amd64`. On push, publishes it to `ghcr.io/<repo>` tagged with the branch name, the short commit SHA and `latest` |
| `tests.yml` | Push and pull requests | Intended to run Ruff and pytest with `uv` |
| `trivy.yml` | Push, pull requests, weekly | Scans the repository for Critical and High vulnerabilities and secrets |
| `release.yml` | `v*` tags | Creates a GitHub release from the tag message |
| Dependabot | Weekly | Proposes pip, Docker base image and GitHub Actions updates |

The Dockerfile uses a multi-stage build. A builder stage installs `requirements.txt` into
a virtual environment, and the final stage copies only that environment and the
application. The base image is `python:3.11-slim`, pinned by digest. The container runs
as the non-root user `appuser`.

## 9. Gaps to address in the CI/CD pipeline

1. **The test workflow cannot pass as written.** `tests.yml` runs `uv sync --frozen`, but
   the repository has no `pyproject.toml` or `uv.lock`. It lints a `src/` folder that does
   not exist, and it uses Python 3.14 while the image uses 3.11. The tests live in `tests/`
   and can run with `pip install -r requirements.txt pytest` then `pytest tests/`.
   `test_schema_columns.py` skips itself unless Snowflake credentials are provided.
2. **The frontend has no build or deployment pipeline.** It needs `npm ci` and
   `npm run build` in `frontend/`, with the `VITE_*` settings for each environment. The
   output in `frontend/dist/` can be served by any static web host.
3. **Every branch overwrites the `latest` image tag.** Deployments should use the commit
   SHA or branch tag, not `latest`.
4. **Nothing deploys the published image.** Today the server builds its own image, which
   means production does not run exactly what CI built and scanned.
5. **The filter cache needs a refresh after a first deployment or a Redis reset.** Call
   `POST /api/chatbot/filters/cache/refresh` with a valid JWT.
   `scripts/refresh_filter_redis_cache.py` does not send a token, so it is rejected by the
   current API.
6. **Qdrant examples are loaded by hand.** When the example workbook changes, someone must
   run `scripts/ingest_question_query_qdrant.py` against the target Qdrant.
7. **The backend cannot be scaled out yet.** Chat history is a local SQLite file, so run
   one backend instance per data volume.
8. **The health check does not cover dependencies.** `/health` reports `ok` even when
   Snowflake, Redis or Qdrant are unreachable, so deployment smoke tests should also call
   an authenticated endpoint.

## 10. Security notes for reviewers

- **Sign-in checks only that the email is in the access table.** There is no password or
  single sign-on step, so anyone who knows an authorised email address can get a token.
- **Expired tokens can be refreshed without an age limit.** `/api/chatbot/auth/refresh` accepts
  any correctly signed token, however old, so a leaked token can be renewed indefinitely.
- **CORS allows every origin when `CORS_ALLOW_ORIGINS` is empty.** Set it per environment.
- **A Google API key was previously committed to this repository.** It has been removed
  from the code but remains in git history. It must be revoked in Google Cloud.
- **All Snowflake access is read-only by design,** enforced by SQL validation and a view
  allowlist. The Snowflake role used should also be read-only.
