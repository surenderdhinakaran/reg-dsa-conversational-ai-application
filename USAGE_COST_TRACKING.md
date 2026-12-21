# LLM Usage & Cost Tracking

How the usage dashboard API (`/api/chatbot/analytics/...`) records tokens, models
and cost for every LLM call, for any provider (Google Gemini, OpenAI, Anthropic,
AWS Bedrock, …), and keeps working when the model changes.

## The rule

> **Cost is computed on the model that answered, at the price in effect when the call was made.**

Every call stores three model names (they map to the OpenTelemetry GenAI
conventions `gen_ai.request.model` / `gen_ai.response.model`):

| Field | Meaning | Example |
|---|---|---|
| `requested_model` | What the app asked for (config: `GEMINI_FAST_MODEL`, …) | `gemini-2.5-flash` |
| `response_model` | What the provider reports as having answered | `gemini-3-flash-preview` |
| `billed_model` | `response_model`, or `requested_model` when the provider does not say | `gemini-3-flash-preview` |

So when a provider retires a model and routes requests to a successor, the call
is charged at the successor's price and the dashboard shows the reroute
(`rerouted = true`). Dated builds of the same model (`gpt-4o` →
`gpt-4o-2024-08-06`, `gemini-2.5-flash` → `gemini-2.5-flash-001`) are not a
reroute and resolve to the base model's price.

Where the answering model comes from:

| Provider | Field read |
|---|---|
| google-genai (Vertex / Gemini API) | `response.model_version` |
| OpenAI (chat completions & responses) | `response.model` |
| Anthropic | `response.model` (cache reads/writes counted separately) |
| AWS Bedrock Converse | not returned → requested model id is billed |
| LangChain chat models | `response_metadata.model_name` / `model` / `model_id` |

The billing tier is read too and stored as `service_tier`:
`standard`, `flex`, `priority`, `batch`, `offpeak`, or `provisioned`. For Gemini it
comes from `usage_metadata.traffic_type` / `service_tier`; for OpenAI from
`service_tier`. List prices are **standard (on-demand) rates**: flex, priority,
batch and off-peak calls are priced at the standard rate, logged once as a warning
and counted in `non_standard_tier_calls` on `/pricing/status`, so the gap is visible.
Today the chatbot only sends standard-tier requests.
Provisioned-throughput calls run on prepaid capacity: they are recorded with
cost 0 and `price_source = provisioned_throughput`. Gemini tool-use prompt
tokens (`tool_use_prompt_token_count`) are counted as input.

Code: `app/analytics/providers.py`.

### Code layout

| Module | Responsibility |
| --- | --- |
| `app/analytics/tracker.py` | Per-turn telemetry: times each graph step, records every LLM call and its cost |
| `app/analytics/providers.py` | Reads tokens, answering model and tier from any provider's response |
| `app/analytics/writer.py` | Background thread that copies finished turns into SQLite |
| `app/analytics/journal.py` | Crash-safe per-process journal and recovery of journals left by dead workers |
| `app/analytics/store.py` | Row writes: turn + steps + calls, ratings, retention |
| `app/analytics/schema.py` | Tables, in-place migrations, backfill of call rows |
| `app/analytics/db.py` | SQLite connection and transaction helpers |
| `app/analytics/pricing/book.py` | In-memory price book and cost calculation (no I/O; chat path) |
| `app/analytics/pricing/registry.py` | Versioned price and alias tables |
| `app/analytics/pricing/sync.py` | Per-worker reload of the price book when the tables change |
| `app/analytics/pricing/catalog.py` | Daily read of Google's official prices (Cloud Billing Catalog API) |
| `app/analytics/pricing/repricing.py` | Fills in the cost of calls recorded before their model had a price |
| `app/analytics/queries/` | Read-only dashboard queries: `overview`, `cost`, `conversations`, `pricing` |
| `app/routers/analytics.py` | HTTP endpoints; no SQL of its own |

## What is counted

Every Google charge a question causes is a row in `chatbot_llm_call_analytics`,
attached to that question, so it is in every dashboard total. `call_kind` says what
the row is:

| `call_kind` | What Google bills | How it is priced | Recorded on step |
|---|---|---|---|
| `llm` | a chat request | tokens × the model's input / cached / output rates | the node that made it |
| `profile_refresh` | the background user-profile summary (every Nth question) | as `llm` | `store_history` of the question that triggered it |
| `embedding` | the query embedding | `text-embedding-005`/`004`: characters (whitespace excluded) × rate per 1M characters. `gemini-embedding-001` (billed per token): an estimated ceil(characters / 4) tokens × the token rate, marked `estimated` in the call's price | `retrieve_context` |
| `cache_create` | writing the static prompt into a context cache | cached tokens × the input rate | the call that created the cache |
| `cache_storage` | keeping that cache alive | tokens × hours × `storage_per_million_hour` | same as `cache_create` |

* **Late calls.** The profile refresh runs on a thread pool after the answer is sent.
  It is bound to its question's `store_history` step; when it lands after the turn
  was written, the whole turn is written again (an idempotent upsert), so its cost
  still reaches that question's total. The turn's latency is the one measured at
  answer time.
* **Cache storage** is recorded for the full TTL when the cache is created. On a
  graceful worker shutdown (deploy, gunicorn `--max-requests` recycle) the worker
  deletes its caches, which stops the billing, and shortens the recorded storage to
  the hours the cache actually lived. A worker killed without shutdown leaves the
  cache to expire, which is billed for the full TTL, as recorded.
* **Admin example ingest** (`POST .../examples`) also embeds text. It belongs to no
  question, so it is stored under `turn_id = 'standalone'`, outside the dashboard
  totals, and reported in `/pricing/status → outside_totals`.
* **Calls outside any question are never dropped.** An LLM, embedding or cache call
  made with no tracked step (a new call site without `track_node`, a thread started
  without `bind_to_current_step`) is stored under `turn_id = 'standalone'` as step
  `unattributed_call` and logged as a warning. It shows in
  `/pricing/status → outside_totals.by_step`; a non-zero `unattributed_call` means a
  call site to fix, not lost money.
* **A cache created without a token count** (no `usage_metadata` returned) is costed
  on an estimate of ceil(characters / 4) tokens, with a warning, instead of $0.
* **Calls** in the dashboard count requests: cache storage rows add cost but not a
  call.
* **Failed and timed-out calls** are recorded with no tokens and no cost (Google
  does not report usage for them) and counted in `failed_calls_24h`.
* **Billing labels.** Every Gemini request carries labels `app`, `env`, `step`,
  `model_tier`, `department`, `country` (`GEMINI_REQUEST_LABELS_ENABLED`,
  `ANALYTICS_LABEL_APP`, `ANALYTICS_LABEL_ENV`). No user or turn ids: labels must stay
  low-cardinality. On Vertex pay-as-you-go they appear in the Cloud Billing export,
  so a month can be reconciled per step and department. If the backend refuses
  labels, the worker stops sending them and logs one warning; requests are not
  affected.

## Data model (SQLite, `CHAT_HISTORY_DB`)

```
chatbot_turn_analytics      1 row per question        total_cost_usd = Σ steps
  └─ chatbot_step_analytics 1 row per pipeline step   cost_usd       = Σ calls
       └─ chatbot_llm_call_analytics  1 row per billed item  ← source of truth for cost
            call_id, step_id, turn_id, provider, call_kind,
            billed_units (characters / token-hours), unit_price_per_million,
            requested_model, response_model, billed_model, rerouted,
            status, latency, tokens (uncached / cached / cache-write / thinking / answer),
            cost_usd + breakdown (input / cached / cache-write / output),
            priced, price_id, price_source, rates applied (USD per 1M)

llm_model_prices    insert-only price versions (model, provider, source, effective_from, effective_to,
                    rates…, storage_per_million_hour, billing_unit token|character)
llm_model_price_holds  catalog prices held for a person to confirm (see below)
llm_pricing_state   shared state, e.g. when the catalog was last read
llm_model_aliases   alias → model (bill a new model id at an existing price)
```

* Every call row carries the exact rates used, so any cost on the dashboard can
  be explained and audited later.
* On first start after upgrade, the call table is **backfilled** from existing step
  history. Calls stored at $0 because no price was known are **repriced
  automatically** from the bundled Vertex prices, and their step and conversation
  totals are updated. This was tested on data written by the previous version: every
  $0 call was priced, and it was done once even with 4 workers starting together.

## Prices

Prices are never fetched on a chat request: a call's cost is an in-memory lookup
(about 0.04 ms). All prices live in one table, `llm_model_prices`, per model and
**provider**. In order of precedence:

1. **manual**: rates added by an admin through the API, e.g. contract rates or a
   correction. Wins while it is in effect. Give it an `effective_to` when it should
   end (e.g. a contract period); after that date the catalog/seed price applies
   again. An open-ended manual price that a newer, different catalog price exists for
   is logged and listed in `/pricing/status → manual_prices_behind_catalog`.
2. **catalog**: Google's official list prices, read automatically from the
   [Cloud Billing Catalog API](https://cloud.google.com/billing/docs/how-to/get-pricing-information-api)
   by a background thread (`app/analytics/pricing/catalog.py`). It runs shortly after
   startup, then every `PRICING_REFRESH_HOURS` (default 6). It reads token prices,
   context-cache storage rates and the text-embedding rate. When a price differs
   from the last one stored, it is inserted as a new dated version and a
   `Google changed the ... price` warning is logged. **Real changes apply
   automatically.** Only a misread is **held**, not applied: a price that breaks
   `cached ≤ input ≤ output` or is more than `PRICING_CATALOG_MAX_CHANGE` times
   (default 5) away from the stored one. Held prices are listed in
   `/pricing/status → held_catalog_prices` with the reason. Set
   `PRICING_CATALOG_HOLD_CHANGE` (e.g. 0.25) only if every change over that size
   should wait for a person instead.
3. **seed**: bundled defaults (`app/analytics/pricing/default_model_prices.json`), so a server
   without Billing API access still prices every call.

Price versions are insert-only and effective-dated. A call is costed at the price
in effect at its own timestamp, so a price change never rewrites past costs. Each
call row also stores the rates and source used (`manual`, `catalog`, `seed`), so
any cost can be explained later.

Model names are matched exactly, then via aliases, then with version decorations
stripped (`-001`, `-2024-08-06`, `@20240620`, Bedrock `us.anthropic.…-v1:0`).
Sibling models (`gemini-2.5-flash-lite` vs `gemini-2.5-flash`) never match each
other, so nothing is guessed.

Every worker reloads the table every `PRICING_RELOAD_SECONDS` (default 60), so a
price added on any worker, or by the catalog sync, applies everywhere without a
restart.

### Automatic updates: setup

The catalog has Google's public list prices, so no billing-account access is needed:
only an API key for the Cloud Billing API.

1. **Pick a project.** In the Google Cloud console, select a project you own. It can
   be the chatbot's project.
2. **Enable the API.** Open *APIs & Services → Library*, search for **Cloud Billing
   API**, and click **Enable**. With gcloud:
   `gcloud services enable cloudbilling.googleapis.com --project=PROJECT_ID`
3. **Create the key.** Open *APIs & Services → Credentials → Create credentials →
   API key*.
4. **Restrict the key.** Edit it and, under *API restrictions*, choose **Restrict key**
   and **Cloud Billing API** only. Optionally, under *Application restrictions*, choose
   **IP addresses** and add the server's outbound IP. Save. With gcloud, steps 3 and 4
   are:
   `gcloud services api-keys create --project=PROJECT_ID --display-name="chatbot pricing" --api-target=service=cloudbilling.googleapis.com`
5. **Store it. No restart is needed.** Every worker re-reads the key every
   `PRICING_CATALOG_KEY_CHECK_SECONDS` (default 300). This is a local file read; there
   is no network call while no key is set. When a key appears or changes, Google's
   prices are read at once, without waiting for the daily refresh. Use either:
   - **`.env`**: add `PRICING_CATALOG_API_KEY=<key>`. The running app re-reads `.env`
     from its working directory (or `APP_ENV_FILE`). In Docker, start the container with
     `-v "$PWD/.env:/app/.env:ro"` as well as `--env-file .env`; `--env-file` alone is
     read only when the container is created.
   - **The key file**: write only the key to `pricing_catalog_api_key`, next to the
     chat history database on the data volume (for example
     `data/history/pricing_catalog_api_key` on the VM). Use this when settings come
     from AWS Secrets Manager, or when the container has no `.env` mount.
   Keep `PRICING_CATALOG_ENABLED=1`.
6. **Dry-run.** Run `python scripts/check_price_catalog.py` on the server. It reads
   the catalog with that key, prints the Vertex prices it found next to the bundled
   defaults, and writes nothing. Exit code 0 means everything matched.
7. **Confirm.** Within 5 minutes, `GET /analytics/pricing/status` should show
   `catalog.last_success_at` set and `catalog.last_error` empty. The log shows
   "catalog API key added or changed; reading Google's prices now".

Notes:

- **Don't reuse the chat key, and don't use an AI Studio key.** The key must be a
  standard API key from *Google Cloud console → APIs & Services → Credentials*; these
  start with `AIza`. Keys created in AI Studio or Vertex express mode start with `AQ.`,
  and the Cloud Billing API refuses them with "API keys are not supported by this API"
  (tested). The Vertex key used for chat (`GOOGLE_API_KEY`) is that kind of key.
- **Service account instead of a key.** Application Default Credentials, such as a
  service account, also work, with no key needed.
- **Network.** The server needs outbound HTTPS to `cloudbilling.googleapis.com`.
- **Key handling.** The key is sent in the `X-Goog-Api-Key` header, never in the URL,
  so it doesn't appear in proxy logs.

**How often it checks, and no gap after a change.** Every `PRICING_REFRESH_HOURS`, 6
by default (a few small, free requests). Each read asks the catalog for the price
timeline since the previous successful read (`startTime`, stored in
`llm_pricing_state` so every worker and a restart share it). A changed price is
stored **effective from the moment Google changed it** (the SKU's `effectiveTime`),
and every call made since then is re-costed at the new price, along with its step,
question and dashboard totals. So no call keeps an outdated price, even though the
change is noticed up to 6 hours later. If the API refuses the time range, the read
falls back to the latest prices, stored effective from the moment they are seen.
(The API limits a timeline to one calendar month in Los Angeles time, so a read
crossing a month start dates the change no earlier than that month start.)

**Safety check.** A catalog price more than `PRICING_CATALOG_MAX_CHANGE` times (default
5) above or below the stored price, or with cached > input or input > output, is not
stored. It is logged as an error and listed as held, since it is almost certainly a
SKU that Google reworded and that was parsed wrong. If it's a real change, add it by
hand. Cache-storage and embedding SKUs have undocumented units, so their catalog
value is used only when it is within that range of the stored rate; otherwise the
stored (seed) rate stays in use.

**Without access.** The app logs one warning ("prices will not update
automatically"), keeps using the seed and manual prices, and retries every
`PRICING_REFRESH_HOURS`. To skip automatic updates completely, set
`PRICING_CATALOG_ENABLED=0`.

**Bundled default prices** are in `app/analytics/pricing/default_model_prices.json`. They are
inserted once into `llm_model_prices` with source `seed`. To change a default in
code, add a new entry with a later `effective_from` rather than editing a number, so
past costs stay as billed.

## Vertex AI vs the Gemini Developer API

Google bills the same Gemini model name on two separate price lists. This chatbot
calls **Vertex AI**: `DirectGenAIChat` always uses `vertexai=True`, and gemini-2.5
models always use that client. Calls are recorded with provider `google_vertex`.

- **Gemini Developer API (`google`).** From 2026-12-01 it reroutes gemini-2.5-pro to
  Gemini 3.8 Flash ($0.75/$3.75) and gemini-2.5-flash to Gemini 3.5 Flash-Lite, and
  bills at those models' rates. The 3.8 Flash rates double on 2027-01-01. These
  dated prices are in the seed.
- **Vertex AI (`google_vertex`).** Has its own price list and lifecycle, and the
  Developer API's reroute pricing does not apply. Prices come from the Vertex AI
  billing service in the catalog (`PRICING_CATALOG_SERVICES=Vertex AI`) and, until
  that runs, from the seed:
  - gemini-2.5-pro $1.25 / $0.125 cached / $10, rising above 200k prompt tokens to
    $2.50 / $0.25 / $15
  - gemini-2.5-flash $0.30 / $0.03 / $2.50
- A call is only priced with its own provider's prices. If a model has no
  `google_vertex` price, its Vertex calls stay **unpriced** (listed on
  `/pricing/status`) until one is added; a Gemini Developer API price is never
  borrowed, because the two lists differ.
- Seeded Vertex rates for the other billed items: context-cache storage $4.50 (2.5
  Pro) and $1.00 (2.5 Flash, Flash-Lite) per 1M token-hours; `text-embedding-005`
  $0.025 per 1M characters. The catalog keeps them current when it can read
  them (see the safety check); check them against the Vertex AI pricing page.

**Check before relying on the numbers.** Compare the seed's Vertex prices with the
Vertex AI pricing page or the GCP billing report. Google's model-versions page lists
gemini-2.5-pro and gemini-2.5-flash with a Vertex retirement date of 2026-10-20. To
see which model Vertex actually serves, run:

    python scripts/check_served_model.py

on the server. It shows each requested model, the model that answered, and any
request error.

### When Google changes a price

With automatic updates set up, nothing is needed: the next catalog read (within
`PRICING_REFRESH_HOURS`) stores the new price effective from when Google changed it
and re-costs the calls made since then.

Without catalog access, or to record a change in advance with its exact date, add
a dated version. Nothing is edited and there is no redeploy: every worker reloads
the price book within `PRICING_RELOAD_SECONDS`.

    curl -X POST "$API/api/chatbot/analytics/pricing/models" \
      -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" \
      -d '{"model":"gemini-2.5-pro","provider":"google_vertex","effective_from":"2027-02-01T00:00:00Z",
           "input_per_million":2.0,"cached_input_per_million":0.2,"output_per_million":12.0,
           "long_context_threshold":200000,"long_input_per_million":4.0,
           "long_cached_input_per_million":0.4,"long_output_per_million":18.0}'

- Calls before the effective date keep the price they were billed at. Calls after it
  use the new price.
- If the change is recorded late, re-cost the affected window with
  `POST /pricing/reprice` (`force` plus a model and date range).
- To ship a price with the code instead, add a dated entry to
  `default_model_prices.json`. On the first start with the new file, calls made since
  that entry's `effective_from` are re-costed automatically (logged as
  "new seed price ... re-costed N calls").
- **Regional endpoints.** Gemini 3 and later cost 1.1× on regional Vertex endpoints.
  When `VERTEX_LOCATION` is a region (not `global`) and no express-mode API key is
  used, the catalog's "Regional" SKU prices are used; otherwise the global ones.
  The bundled seed prices are global prices.
- **Stale prices.** `/pricing/status → catalog.stale` is true when automatic updates
  are on but no catalog read succeeded in max(24 h, 2 × `PRICING_REFRESH_HOURS`)
  (`catalog.last_successful_read_at`). Costs keep working on the last known prices;
  fix the key or network.

## Calls stored at $0 by an older version

On every start, calls stored as priced but at $0 although they have tokens (left by
an older version whose price lookup failed) are re-costed with the price in effect
on their call date, and their step and question totals are updated (logged as
"re-costed N calls stored at $0 although they had tokens"). A call with no tokens
stays at $0: there is nothing to price.

## When a model has no price

Chat is never affected. The call is stored with its tokens and `priced = 0`
(cost $0), and the dashboard lists it under *unpriced models*. As soon as a
price exists (a catalog read, a manual price or an alias), every worker reprices those calls with the price in effect at
their call time, and step and turn totals are updated.

## API

All routes need a valid chatbot JWT. Write routes also need the caller's email
in `ANALYTICS_ADMIN_EMAILS` (403 otherwise; disabled when empty).

| Method & path | Purpose |
|---|---|
| `GET  /analytics/filters` | now also returns `providers` |
| `GET  /analytics/cost/*` | all accept `provider=` in addition to `model=` (billed model) |
| `GET  /analytics/cost/model-routing` | **new**: requested → answering model, calls, tokens, cost, current price, reroute insight |
| `GET  /analytics/cost/kpis` | adds **Avg Cost / Conversation** (per user + session) |
| `GET  /analytics/cost/model-mix` | rows now include `provider`, `requested_models`, `unpriced_calls`, `tokens_in/out`, `current_price` |
| `GET  /analytics/conversations/{turn_id}` | each step now lists its `calls` with models, tokens, cost breakdown and rates |
| `GET  /analytics/pricing/status` | adds `catalog` (automatic updates: enabled, last success, last error, last price stored), `unpriced_calls`, `unpriced_models`, `aliases`; cost health: `failed_calls_24h`, `non_standard_tier_calls`, `cost_by_kind`, `cache_cost_by_day`, `outside_totals`, `held_catalog_prices`, `manual_prices_behind_catalog` |
| `GET  /analytics/pricing/models` | one row per model and provider (current rate, versions, usage) + unpriced models |
| `GET  /analytics/pricing/models/{model}/history` | all price versions of a model |
| `POST /analytics/pricing/models` | *admin*: add a price version (reprices waiting calls); optional `effective_to`, `storage_per_million_hour`, `billing_unit` |
| `PUT  /analytics/pricing/aliases/{alias}` | *admin*: bill `alias` at `model`'s price |
| `DELETE /analytics/pricing/aliases/{alias}` | *admin* |
| `POST /analytics/pricing/reprice` | *admin*: price waiting calls now; `force=true` + model/date range recomputes priced calls (price correction) |

All existing response fields are unchanged; new fields are additive.

## Runbook

**Switching models** (e.g. `GEMINI_FAST_MODEL=gemini-3-flash-preview`, or moving to OpenAI / Bedrock):
change the config and redeploy. Gemini models on the configured billing services
are priced by the catalog sync. Only if a model shows up under
`GET /analytics/pricing/status → unpriced_models`, add its price:

```bash
curl -X POST "$API/api/chatbot/analytics/pricing/models" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"gemini-3-flash-preview","provider":"google","input_per_million":0.5,"cached_input_per_million":0.05,"output_per_million":3.0,"effective_from":"2026-12-01"}'
```

**Provider rerouted a retired model**: the answering model is priced if it has a
price (catalog, seed or manual). Otherwise add one (above), or alias it to an
equally priced model:

```bash
curl -X PUT "$API/api/chatbot/analytics/pricing/aliases/gemini-flash-next" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"gemini-2.5-flash"}'
```

**A price was wrong**: add the right price with the correct `effective_from`,
then `POST /analytics/pricing/reprice` with `{"model": "...", "start_date": "...", "force": true}`.

**Adding a new provider in code**: call
`record_llm_response(requested_model, response, latency, provider="openai")`
inside a tracked step (or attach `build_usage_callback(model, provider=...)` to
a LangChain model). The response parser picks up usage and the answering model.

**Network:** automatic price updates need outbound HTTPS to
`cloudbilling.googleapis.com`. Chat never depends on it.

**Exact invoice amounts:** costs here are list prices × tokens. Discounts,
credits and free tiers appear only in the Google Cloud Billing export (BigQuery).
Compare the two monthly if you need invoice-level figures.

## Employee name, department and work country

Read from Snowflake `EMPLOYEE_DIRECTORY_TABLE` (default `T_EMPACCESS_DASHBOARD_ACCESS`,
columns `EMAILID, EMPLOYEENAME, DEPARTMENT, WORKCOUNTRY`) by the asking employee's
email, cached an hour per email, with a 10 s query limit. If several rows exist for an
email, the most common value is used. A failed lookup never affects chat; the fields
stay empty. At startup one worker backfills questions stored with empty fields, so
rows stored before access was granted are filled after the next restart.

The chatbot role needs read access:

```sql
GRANT SELECT ON TABLE REDINGTON.HEXA_DEV.T_EMPACCESS_DASHBOARD_ACCESS TO ROLE REG_CHATBOT_APP_ROLE;
```
