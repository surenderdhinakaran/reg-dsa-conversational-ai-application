# Open-source LLM gateways/proxies for per-employee spend tracking (LiteLLM, Helicone, Portkey)

Context for this research: a FastAPI + LangGraph chatbot that calls Gemini 2.5 Pro/Flash on Vertex AI directly with the google-genai Python SDK. It uses explicit context caching (`caches.create` + `cached_content`) and Vertex `text-embedding-005`. It runs on a client VM (Docker, gunicorn with 4 workers, SQLite). The dashboard UI is fixed, so any tool would only be a data source over an API.

Research date: 2026-12-16. Versions checked: LiteLLM 1.113.5 on PyPI (uploaded 2026-12-15); the LiteLLM pricing JSON from the `main` branch, downloaded 2026-12-16. GitHub API and issue search were blocked in this session, so GitHub issue coverage comes from web search only.

## Q1. Can google-genai (Vertex mode) traffic be routed through the gateway with little code change, and does it handle explicit context caching and cache costs?

### Takeaway
LiteLLM is the only one with a documented native Vertex pass-through. You change the SDK's base URL to `PROXY/vertex_ai`, and cost tracking applies to `/generateContent`. However, no source confirms that `cachedContents` creation or cache storage costs are tracked. The LiteLLM pricing map has no Gemini cache-storage (per-hour) price field at all. Helicone documents a google-genai Vertex setup that uses a target-URL header. Portkey lists Gemini, but its README does not name Vertex.

### Cited Findings
- LiteLLM Vertex pass-through: "Just replace `https://REGION-aiplatform.googleapis.com` with `LITELLM_PROXY_BASE_URL/vertex_ai`". The LiteLLM key goes in an `x-litellm-api-key` header. The docs show a Node example, not a Python google-genai example. — [LiteLLM Vertex AI pass-through](https://docs.litellm.ai/docs/pass_through/vertex_ai)
- On the same page, cost tracking "supports all models on `/generateContent` endpoint". Logging and streaming are supported. **End-user tracking on the Vertex pass-through is marked not supported ("Tell us if you need this")**. Tags can be sent in a comma-separated `tags` header and are "tracked in the LiteLLM DB". An embeddings example (`textembedding-gecko@001:predict`) is shown, but the page does not say whether embedding costs are tracked on pass-through. The page does not mention `cachedContents`. — [LiteLLM Vertex AI pass-through](https://docs.litellm.ai/docs/pass_through/vertex_ai)
- LiteLLM also documents pointing the Google GenAI SDK at the proxy with a custom base URL, keeping Gemini's native format. It tracks spend "from the usage that Gemini returns" and returns `x-litellm-response-cost`. — [LiteLLM Google GenAI SDK tutorial](https://docs.litellm.ai/docs/tutorials/google_genai_sdk); [LiteLLM generateContent](https://docs.litellm.ai/docs/generateContent); [AI Studio pass-through](https://docs.litellm.ai/docs/pass_through/google_ai_studio)
- Pricing map, Vertex `gemini-2.5-pro` entry (provider `vertex_ai-language-models`). It has cache *read* fields only: `cache_read_input_token_cost` 1.25e-07 and `cache_read_input_token_cost_above_200k_tokens` 2.5e-07, plus priority/flex variants. There is no `cache_creation_*` field and no storage field. I searched every entry in the file: no key containing "storage" exists. The `cache_creation_*` keys exist only for other providers' token-based cache writes. — [model_prices_and_context_window.json (main, fetched 2026-12-16)](https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json)
- Helicone: "when `GOOGLE_GENAI_USE_VERTEXAI=True` is set, the target URL must be changed to point at the Vertex AI endpoint". The example builds `helicone-user-id` and `helicone-property-<key>` headers by hand. — [Helicone Gemini Python](https://docs.helicone.ai/integrations/gemini/api/python); [Helicone Vertex Python](https://docs.helicone.ai/integrations/gemini/vertex/python.md)
- Helicone self-host: "Jawn no longer proxies LLM traffic: the `/v1/gateway/*` routes have been removed". Proxying needs a separate AI Gateway deployment. — [Helicone self-host Docker](https://docs.helicone.ai/getting-started/self-host/docker)
- Portkey OSS README: the providers table lists Google Gemini with streaming. Vertex AI is not named in the README. — [Portkey-AI/gateway](https://github.com/Portkey-AI/gateway)
- Google-side caveat: a user reports 0 cached tokens on Vertex while getting decent cache hits on the Gemini API. That would make any proxy's cached-token cost reflect only what Vertex reports. — [Google AI forum](https://discuss.ai.google.dev/t/issues-with-inconsistent-caching-between-vertex-endpoints-and-gemini-api-endpoints/176445.md)

### Inferences
- With LiteLLM, cached-input discounts on `generateContent` calls are likely priced correctly if Vertex returns `cachedContentTokenCount`. However, the cost of **creating** a cache (input tokens billed at `caches.create`) and **storage per token-hour** would not be captured. The app would still need its own accounting for those.
- Routing google-genai in Vertex mode through any proxy means overriding `http_options.base_url` and adding auth headers. The Google OAuth token handling (ADC) has to be reconciled with the proxy's auth. LiteLLM can hold the Vertex credentials itself.

### Gaps
- Unverified: whether `POST .../cachedContents` passes through LiteLLM, Helicone, or Portkey without errors. No doc mentions it, and a live test is needed.
- Unverified: whether LiteLLM pass-through tracks `:predict` embedding cost for text-embedding-005.
- Unverified: whether Portkey OSS supports Vertex with google-genai native format (versus its OpenAI-compatible interface).

## Q2. Spend per end-user, team, and custom tags (department, country); spend logs and aggregation API for an external dashboard

### Takeaway
LiteLLM has the richest API: per-key, user, team, and customer spend, `/spend/logs/v2`, and daily-activity aggregates. **Tag-based spend tracking/budgets and "Generate Spend Reports" (`/global/spend/report`) are listed as Enterprise-only**, and end-user attribution does not work on the Vertex pass-through. Helicone supports `Helicone-User-Id` and `Helicone-Property-*` custom properties with cost grouped by property.

### Cited Findings
- LiteLLM tracks spend per key, user, team, and customer. Every request is written to `LiteLLM_SpendLogs`, and an `x-litellm-response-cost` header is returned. From v1.111, customer reporting moved to "Customer Management". — [LiteLLM spend tracking](https://docs.litellm.ai/docs/proxy/cost_tracking)
- LiteLLM endpoints:
  - `/user/info?user_id=`
  - `/spend/keys` and `/spend/users`
  - `/spend/logs` (truncated to 10,000 rows)
  - `/spend/logs/v2` (paginated, `page_size` ≤1000, filters `api_key`/`team_id`/`model`/`min_spend`, `total` capped at 10,000)
  - `/user/daily/activity` and `/aggregated`
  - team and `/organization/daily/activity/aggregated`
  - `/global/spend/report` (grouped by team/customer, heading marked Enterprise)

  — [LiteLLM spend tracking](https://docs.litellm.ai/docs/proxy/cost_tracking)
- LiteLLM tags can be set via `metadata.tags` or `x-litellm-tags`, and `spend_logs_metadata` via body or the `x-litellm-spend-logs-metadata` header. The docs label tag tracking as Enterprise in code comments. A caveat: users can self-declare `user` in request bodies, so LiteLLM recommends one key per user with `user_id` set. — [LiteLLM spend tracking](https://docs.litellm.ai/docs/proxy/cost_tracking)
- LiteLLM Enterprise feature list includes:
  - "Tag-based Budgets: Budgets and spend tracking by custom tag"
  - "Generate Spend Reports: Programmatic access to spend by key, team, tag, or model"
  - Model-specific budgets per key
  - Soft budget email alerts
  - Audit logs
  - SSO for the Admin UI

  Base budgets, spend tracking, and the Admin UI are in the OSS tier. — [LiteLLM Enterprise](https://docs.litellm.ai/docs/enterprise)
- Vertex pass-through: end-user tracking ❌, tags ✅ (via header). — [LiteLLM Vertex pass-through](https://docs.litellm.ai/docs/pass_through/vertex_ai)
- Helicone custom properties are `Helicone-Property-[Name]` headers and can be used to calculate costs grouped by property. `Helicone-User-Id` gives per-user cost and usage metrics. — [Helicone custom properties](https://docs.helicone.ai/observability/custom-properties); [Helicone Gemini Python](https://docs.helicone.ai/integrations/gemini/api/python)
- Portkey Gateway 2.0 OSS (March 2026) claims "budget limits, model catalog, metadata governance" are now open source with "No license keys". — [GlobeNewswire 2026-03-24 (via search snippet)](https://www.globenewswire.com/news-release/2026/03/24/3261574/0/en/Portkey-s-Gateway-is-Now-Fully-Open-Source-Processing-over-1-Trillion-Tokens-Every-Day.html); [Portkey discussion #1576](https://github.com/Portkey-AI/gateway/discussions/1576). Braintrust says org-level governance remains in managed plans. — [Braintrust Portkey alternatives](https://www.braintrust.dev/articles/portkey-alternatives-2026)

### Inferences
- With LiteLLM OSS, per-employee spend is achievable by issuing one virtual key per employee, or one per team for department rollups. Department/country slicing by **tags** may need Enterprise. Free alternatives are mapping employee→team in LiteLLM, or pulling `/spend/logs/v2` (with `spend_logs_metadata`) and aggregating in the app's own backend. The 10,000-row `total` cap means paginating by date windows.
- Issuing per-employee LiteLLM keys from a server-side chatbot is awkward. The app would hold all keys and pick one per request, or pass a `user`/header, which the Vertex pass-through ignores for end-user tracking.

### Gaps
- I could not open Helicone's REST query API docs (request/aggregate endpoints) this session, so the exact endpoints for an external dashboard are unverified.
- It is unclear whether Portkey OSS 2.0 exposes an analytics/aggregation API, or only a local console with logs.

## Q3. Pricing source: LiteLLM model_prices_and_context_window.json (updates, Gemini 2.5 tiers, cached input, embeddings, custom pricing, effective dates, recompute)

### Takeaway
By default the map is fetched remotely from the hosted list. It is bundled in the package as a fallback, or pinned with `LITELLM_LOCAL_MODEL_COST_MAP=True`. It does cover:
- Gemini 2.5 Pro's >200k tier, including cached-read rates above 200k
- Flash's flat rates
- priority/flex/batch variants
- text-embedding-005 per-character pricing

Custom per-model pricing is supported in config. There are **no effective dates and no documented historical recompute**.

### Cited Findings
- `cost_per_token` "Uses the live list from `api.litellm.ai`". A local copy is used with `export LITELLM_LOCAL_MODEL_COST_MAP="True"`. With that set, "you will need to upgrade to get updated pricing, and newer models". `register_model` accepts a cost dict or "a url to a hosted json blob". — [LiteLLM token usage](https://docs.litellm.ai/docs/completion/token_usage)
- The proxy can "sync pricing from GitHub". Provider tier metadata (Vertex etc.) is applied automatically. Zero-cost requests with usage raise a warning and the Prometheus counter `litellm_zero_cost_requests_total`. — [LiteLLM spend tracking](https://docs.litellm.ai/docs/proxy/cost_tracking)
- JSON as of 2026-12-16:
  - `gemini-2.5-pro` (vertex_ai-language-models): input 1.25e-06, input_above_200k 2.5e-06, output 1e-05, output_above_200k 1.5e-05, cache_read 1.25e-07 / above_200k 2.5e-07, `deprecation_date` "2026-10-20".
  - `gemini-2.5-flash`: input 3e-07, output 2.5e-06, cache_read 3e-08, with no above-200k text tier; it does have audio and priority/flex/batch fields; `deprecation_date` "2026-10-20".
  - `text-embedding-005`: `input_cost_per_character` 2.5e-08, `input_cost_per_token` 1e-07, `deprecation_date` "2027-04-01", `successor_model` "gemini-embedding-2".

  Vertex entries use bare keys (`gemini-2.5-pro`). `vertex_ai/gemini-2.5-pro` does not exist as a key. — [pricing JSON](https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json)
- Custom pricing via `model_info`:
  - `input_cost_per_token`, `output_cost_per_token`
  - `cache_creation_input_token_cost`, `cache_read_input_token_cost`
  - `input_cost_per_character`
  - `*_above_200k_tokens` (including cache variants)
  - `cost_per_second`

  Per-deployment rates override the map. The page says nothing about effective dates, recomputing historical spend logs, or a reload interval. — [LiteLLM custom pricing](https://docs.litellm.ai/docs/proxy/custom_pricing)
- Known bug report (#27191): with custom pricing, `cache_read_input_token_cost` was ignored and cached tokens were billed at the full input rate (about 67% overstatement in the example). It is not confirmed to be Vertex-specific, and its status was not verified. — [LiteLLM issue #27191](https://github.com/BerriAI/litellm/issues/27191)

### Inferences
- Spend is computed once at request time and stored as a number in SpendLogs. A price correction does not change past rows, so any recompute would have to be done externally from stored token counts.
- Because the cost map is fetched remotely by default, the same tokens can be priced differently over time without a code change. To control this on a client VM, pin with `LITELLM_LOCAL_MODEL_COST_MAP=True` or use custom pricing.
- The map's `deprecation_date` 2026-10-20 for Gemini 2.5 Pro and Flash suggests the app's models are past Vertex's listed retirement date, so check Google's model-versions page.

### Gaps
- The update cadence of the hosted map is not documented. GitHub commit history was blocked this session.
- Not verified: whether LiteLLM applies the >200k tier based on total prompt tokens including cached tokens, matching Vertex's billing rule.

## Q4. Does the SDK (non-proxy) mode offer cost calculation as a pure library?

### Takeaway
Yes. `litellm.completion_cost()` and `litellm.cost_per_token()` work without the proxy or a database. They depend on LiteLLM's response objects or token counts, and on the cost map (remote fetch by default).

### Cited Findings
- `completion_cost` "returns the overall cost (in USD) for a given LLM API Call". It accepts a `completion()` response or prompt/completion strings. `cost_per_token` returns input/output USD for a token count. `register_model` overrides prices. — [LiteLLM token usage](https://docs.litellm.ai/docs/completion/token_usage)
- Supply-chain incident: litellm **1.82.7 and 1.82.8** on PyPI were malicious (credential stealer, `.pth` auto-exec). They were published 2026-03-24 from 10:39 UTC, live about 40 minutes per LiteLLM (about 3 hours per Snyk). 1.82.6 was the last clean release before them, and 1.83.0 was the clean follow-up. — [LiteLLM security update](https://docs.litellm.ai/blog/security-update-march-2026); [OSV MAL-2026-2144](https://osv.dev/MAL-2026-2144); [Snyk](https://snyk.io/articles/poisoned-security-scanner-backdooring-litellm)

### Inferences
- With the existing google-genai calls, the app could pass `usage_metadata` token counts into `cost_per_token` instead of routing traffic. This avoids the proxy but pulls in a large dependency for a pricing table. Pin hashes given the March 2026 incident.

### Gaps
- Exact `cost_per_token` parameter names for cached and >200k inputs (e.g. `cache_read_input_tokens`) were not verified in docs this session.

## Q5. Infrastructure footprint

### Takeaway
- **LiteLLM proxy:** Postgres for spend tracking; Redis once there is more than one instance; about 1 vCPU / 4 GiB per worker as a starting point.
- **Helicone self-host:** Web, Jawn, Worker, Postgres/Supabase, ClickHouse, MinIO, plus a separate AI Gateway.
- **Portkey OSS:** a light Node/Docker gateway with a local log console. Persistent spend storage and analytics in OSS remain unclear.

### Cited Findings
- LiteLLM: PostgreSQL is "our primary supported database for production deployments". "Run Redis (7.0 or newer) as soon as you run more than one proxy instance". "Start load testing with 1 vCPU and 4Gi of memory per worker". Batch spend writes with `proxy_batch_write_at: 60`. — [LiteLLM prod](https://docs.litellm.ai/docs/proxy/prod)
- Helicone README: Web (Next.js), Worker (Cloudflare Workers), Jawn (Express + Tsoa), Supabase, ClickHouse, Minio. — [Helicone GitHub](https://github.com/Helicone/helicone)
- Helicone all-in-one image: web 3000, Jawn 8585, MinIO 9080, Postgres 5432, ClickHouse 8123. There is no email service, so users must be verified manually in Postgres. Organizations must be added by hand. No CPU/RAM requirements are stated. — [Helicone self-host Docker](https://docs.helicone.ai/getting-started/self-host/docker)
- Portkey: "Blazing fast (<1ms latency) with a tiny footprint (122kb)". It deploys via `npx @portkey-ai/gateway`, Docker, Node, or Cloudflare Workers. A local console at `http://localhost:8787/public/` shows local logs. — [Portkey-AI/gateway](https://github.com/Portkey-AI/gateway)

### Inferences
- The app uses SQLite with no Postgres. Adopting LiteLLM proxy adds Postgres, and Helicone adds at least ClickHouse, Postgres, and MinIO on the client VM. That is a big footprint relative to the app.

### Gaps
- Whether Portkey OSS 2.0 persists logs/costs to a database (and which one) could not be confirmed. The Portkey blog `gateway-2-0` returned 404 and GlobeNewswire returned 403 to direct fetch.

## Q6. Licensing

### Takeaway
- **LiteLLM:** OSS core plus a commercial Enterprise license. Tag budgets/tracking, spend reports, SSO, and audit logs are Enterprise.
- **Helicone:** Apache-2.0, but in maintenance mode after the Mintlify acquisition (2026-03-03), with reports of a later sale.
- **Portkey gateway:** MIT, with the "production gateway" open-sourced on 2026-03-24.

### Cited Findings
- LiteLLM Enterprise-only items are listed in Q2. — [LiteLLM Enterprise](https://docs.litellm.ai/docs/enterprise)
- The LiteLLM PyPI license field is empty in metadata (checked 2026-12-16, v1.113.5). — [PyPI JSON](https://pypi.org/pypi/litellm/json)
- Helicone "is licensed under the Apache v2.0 License". — [Helicone GitHub](https://github.com/Helicone/helicone)
- Helicone joined Mintlify. Services stay live "in maintenance mode": security updates, new models, and bug fixes, with no new features. — [Mintlify acquires Helicone](https://www.mintlify.com/blog/mintlify-acquires-helicone); [Helicone blog (404 on direct fetch)](https://helicone.ai/blog/joining-mintlify)
- Dealroom reports Experiential Labs later acquired Helicone. This is single-source and unverified, with no date found. — [Dealroom](https://dealroom.co/news/179168-experiential-labs-acquires-llm-observability-startup-helicone/)
- Portkey gateway is under the MIT license. The README says the "core enterprise gateway is merging into open-source with our 2.0 release". — [Portkey-AI/gateway](https://github.com/Portkey-AI/gateway)

### Inferences
- Helicone's maintenance-mode status is a material risk for a new client deployment. Model pricing updates continue only as long as the owner keeps shipping them.

### Gaps
- The exact LiteLLM license file wording (MIT core plus `enterprise/` directory license) was not re-verified this session.

## Q7. Latency overhead and single point of failure

### Takeaway
LiteLLM's published overhead is about 2 ms p50 / 8 ms p95 / 13 ms p99 at 1,170 RPS on 4 instances. p99 degrades sharply above about 150 RPS per pod (v1.110.0, 2026-11-20). Portkey claims under 1 ms, as a vendor figure. Any inline proxy becomes a single point of failure. LiteLLM has a DB-down fallback mode.

### Cited Findings
- LiteLLM benchmarks:
  - 1,170 RPS across 4 instances: 2/8/13 ms (p50/p95/p99). No version or date recorded for this test.
  - Per pod, v1.110.0, 2026-11-20: p99 overhead 47 ms at 100 RPS, 91 ms at 150 RPS, 651 ms at 200 RPS.

  — [LiteLLM benchmarks](https://docs.litellm.ai/docs/benchmarks)
- `allow_requests_on_db_unavailable: True`:
  - Connection errors allow requests as restricted `INTERNAL_USER`.
  - Query errors return 401.
  - Cached keys work for `user_api_key_cache_ttl` (60 s).
  - The docs warn to use this only on a private VPC.

  — [LiteLLM prod](https://docs.litellm.ai/docs/proxy/prod)
- Portkey "<1ms latency" is the vendor's claim with no benchmark details. — [Portkey-AI/gateway](https://github.com/Portkey-AI/gateway)

### Inferences
- For a chatbot whose Gemini calls take seconds, single-digit milliseconds is negligible. The bigger risks are an extra container plus Postgres, and the proxy's availability being in the critical path of every chat turn.

### Gaps
- No Helicone self-hosted gateway latency figures were found.

## Q8. Known issues with Vertex/Gemini cost accuracy (2025-2026)

### Takeaway
I found no confirmed open 2026 LiteLLM issue specific to Vertex Gemini cached-token cost (GitHub search was blocked here). The evidence found:
- a custom-pricing cache-read bug (#27191)
- a streaming fix for `response_cost` of 0.0 (v1.108.25)
- structural gaps: no cache storage pricing, and no end-user tracking on the Vertex pass-through

### Cited Findings
- Issue #27191: custom pricing ignored `cache_read_input_token_cost`, overstating cost. — [GitHub #27191](https://github.com/BerriAI/litellm/issues/27191)
- Release v1.108.25 fixed streamed SDK calls reporting `response_cost` 0.0. — [LiteLLM v1.108.25 notes](https://docs.litellm.ai/release_notes/v1.108.25/v1-108-25.md)
- Langfuse fixed "a critical bug in Gemini/Vertex AI cached token calculation" (LangChain path), which shows that cross-tool Gemini cache accounting is error-prone. — [langfuse-python PR #1451](https://github.com/langfuse/langfuse-python/pull/1451)
- Vertex sometimes reports 0 cached tokens (Google forum). — [Google AI forum](https://discuss.ai.google.dev/t/issues-with-inconsistent-caching-between-vertex-endpoints-and-gemini-api-endpoints/176445.md)

### Inferences
- None of the three tools has evidence of accounting for Gemini explicit-cache **storage** (token-hours) or cache-creation charges. Per-employee cost that includes caching would still need app-side logic.

### Gaps
- A systematic review of BerriAI/litellm and Helicone GitHub issues for 2025-2026 could not be done (GitHub API access denied in this session).
