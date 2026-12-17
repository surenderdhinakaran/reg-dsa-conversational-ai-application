# Open-source self-hostable LLM observability platforms as a per-employee cost backend (Langfuse, Arize Phoenix, Opik, Lunary, MLflow Tracing)

Context: FastAPI + LangGraph chatbot calling Gemini 2.5 Pro/Flash on Vertex AI through google-genai (explicit context caching), some LangChain. Deployed on a client VM (Docker, gunicorn 4 workers, SQLite). The dashboard UI is a fixed Figma design, so the tool would only be a data source via API. Research date: 2026-12-16. Notes come from docs pages fetched that day; most docs pages carry no publish date. The GitHub API was not reachable from this session, so latest release tags and repo activity were NOT checked (except where a docs page names a version).

## Q1. Auto-instrumentation of google-genai (Vertex mode) and LangGraph/LangChain; cached tokens, thinking tokens, responding model version

### Takeaway
Every tool can trace google-genai and LangChain, mostly through OpenInference/OTel instrumentors. No fetched doc says that Gemini `cached_content_token_count`, `thoughts_token_count` or `model_version` get mapped into priced usage buckets. Treat that as unverified for all five tools: the app would have to set usage/cost explicitly to be sure.

### Cited Findings
- **Langfuse (google-genai):** uses OpenInference `openinference-instrumentation-google-genai` (`GoogleGenAIInstrumentor().instrument()`). The setup mentions Vertex ADC, but the code sample only uses `GOOGLE_API_KEY`. Cached tokens, thoughts tokens and model version are not mentioned. "Some attributes may be stored in the observation's metadata rather than mapped to Langfuse's data model" (open a GitHub issue if a mapping fails). Spans from other OTel libraries count toward billable units. — [Langfuse Gemini integration](https://langfuse.com/integrations/model-providers/google-gemini)
- **Langfuse (Vertex):** the separate Vertex page uses `openinference-instrumentation-vertexai`, which wraps the older Vertex SDK, not google-genai. Token, cache and thinking mapping are not documented. — [Langfuse Vertex AI integration](https://langfuse.com/integrations/model-providers/google-vertex-ai)
- **Langfuse usage-key model:** usage types are mutually exclusive buckets (`input`, `output`, `cache_read_input_tokens`, `input_cached_tokens`, `output_reasoning_tokens`, custom keys), and `total` is their sum. OpenAI-style detail counts are subtracted from the parent bucket. OTel `gen_ai.usage.*` cache reads and writes are subtracted from `input`. Flat `usage_details` are stored as-is and "must already be exclusive". Keys must exactly match the price keys, or that usage stays unpriced. — [Langfuse token & cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)
- **Langfuse (2026-11-06 change):** Langfuse no longer estimates tokens from input/output text. If neither usage nor cost is submitted, no cost is computed. — [Langfuse token & cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking) (cites the changelog "retiring-tokenization", 2026-11-06)
- **Phoenix:** lists `openinference-instrumentation-google-genai`, `openinference-instrumentation-vertexai` and `openinference-instrumentation-google-adk`. — [Phoenix GitHub README](https://github.com/Arize-ai/phoenix)
- **Phoenix token types:** prompt cache read, cache write, audio (plus image and video in advanced pricing); completion reasoning and audio. Model lookup "prefers the provider-reported response model, then the requested model". This is the only tool whose docs explicitly say the responding model is used. — [Phoenix cost tracking](https://arize.com/docs/phoenix/tracing/how-to-tracing/cost-tracking)
- **Opik:** automatic cost for the Python SDK integrations Google ADK, LangChain, Google AI, LiteLLM, OpenAI and others. Provider values include `google_ai` and `google_vertexai`. "google-genai" is not named, and cached and thinking tokens are not covered on the cost page. Manual spans take `usage` with only `prompt_tokens`, `completion_tokens` and `total_tokens`. — [Opik cost tracking](https://www.comet.com/docs/opik/tracing/cost_tracking)
- **MLflow:** token usage needs MLflow ≥3.2.0 and cost needs ≥3.10.0. Supported for "most MLflow tracing integrations", without naming Gemini or LangGraph. Fields are `input_tokens`, `output_tokens` and `total_tokens` only. Cached and reasoning tokens are not mentioned. — [MLflow token usage & cost](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)

### Inferences
- For Gemini on Vertex with explicit caching, the most reliable route with any of these tools is manual instrumentation. The app reads `usage_metadata` (prompt, cached_content, thoughts, candidates, tool_use_prompt) and `model_version` from the google-genai response and sends exclusive usage buckets plus a precomputed cost. Then auto-mapping gaps don't matter.
- Gemini's `prompt_token_count` includes cached tokens. For Langfuse, cached tokens must be subtracted from `input` before sending flat `usage_details` ("must already be exclusive"), or the cost is double-counted.

### Gaps
- Whether OpenInference google-genai instrumentation emits `gen_ai.usage.cache_read_input_tokens` or reasoning-token attributes for Gemini, and whether it records `response.model_version`: not verified (no source fetched).
- LangGraph-specific integrations (Langfuse CallbackHandler, Opik LangGraph tracker, MLflow langchain autolog) were not fetched. Assume they exist, but treat as unverified.

## Q2. Per-user cost attribution (user_id) and custom metadata (department, country), filtered/aggregated via API

### Takeaway
Langfuse is the strongest fit: native `userId`, propagated metadata, and a Metrics API with `userId` as a dimension. But `userId` is a "high-cardinality" dimension (top-N only, max 1,000 rows, no time dimension), and metadata is not confirmed as a metrics group-by dimension. Phoenix, Opik and MLflow docs don't document cost aggregation by user or metadata.

### Cited Findings
- **Langfuse:** `propagate_attributes()` applies `user_id`, `session_id`, `tags`, `metadata` and `version` to all spans in scope, and works with `@observe()` and as a context manager. — [Langfuse Gemini integration](https://langfuse.com/integrations/model-providers/google-gemini)
- **Langfuse metadata constraints:** each propagated value must be ≤200 chars as JSON, and longer values are dropped with a warning. Keys should be alphanumeric. Python SDK v5 / JS v6 (Langfuse v4.59.0+) accept non-string values and flatten nested objects to dotted paths, but values are "stored as strings". Metadata is filterable in the UI and API, with numeric comparisons in the UI and Observations API. The docs say to check whether a field is supported as a breakdown dimension before relying on it for grouping. — [Langfuse metadata](https://langfuse.com/docs/observability/features/metadata)
- **Langfuse Metrics API v2:** dimensions include `providedModelName`, `userId`, `sessionId` and `traceId`. `id`, `traceId`, `userId` and `sessionId` are high-cardinality. They can only be grouped in top-N queries that set `config.row_limit`, order by a metric descending and omit `timeDimension`. All of them are usable as filters. Default row_limit is 100, max 1,000. Tags and metadata are not mentioned as dimensions. — [Langfuse Metrics API](https://langfuse.com/docs/metrics/features/metrics-api)
- **Phoenix:** costs roll up to trace, session, experiment and project. Dashboards show cost over time and by model. No aggregation by user or metadata is mentioned. — [Phoenix cost tracking](https://arize.com/docs/phoenix/tracing/how-to-tracing/cost-tracking)
- **Opik:** cost at span, trace and project level (Metrics tab trends). `search_spans` accepts filter strings such as `total_estimated_cost=0`. No user or metadata aggregation is documented. — [Opik cost tracking](https://www.comet.com/docs/opik/tracing/cost_tracking)
- **MLflow:** trace-level totals (`trace.info.cost`) and experiment Overview charts. Aggregation by user, session or tags is not covered on the cost page. — [MLflow token usage & cost](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)
- **Lunary:** README claims cost/token analytics and "user tracking". No API detail found. — [Lunary GitHub](https://www.github.com/lunary-ai/lunary)

### Inferences
- A per-employee daily-cost chart in Langfuse means either one top-N query per day (no time dimension when grouping by userId), or filtering by `userId` with a time dimension, one query per user. Department or country breakdowns may need per-value filtered queries, or pulling raw observations and aggregating client-side.
- With Phoenix, Opik or MLflow, the app would export spans or traces and aggregate them in its own store. That defeats the point of using them as a cost backend.

### Gaps
- Whether Langfuse v4 Metrics API supports `metadata.*` or `tags` as dimensions: not stated in docs.
- Phoenix GraphQL/REST cost query capability: not verified.

## Q3. Pricing: built-in Gemini/Vertex prices, custom prices, tiered (>200k), dated prices, compute-at-ingestion, historical recompute

### Takeaway
All tools that compute cost do it at ingestion and do NOT recompute history when prices change. Langfuse is the only one with documented conditional pricing tiers (Gemini 2.5 Pro >200K input is a cited example). Phoenix has per-token-type custom prices with a start date, but no tiers. Opik and MLflow rely on LiteLLM-style price lists, with manual cost override as the escape hatch.

### Cited Findings
- **Langfuse precedence:** ingested `cost_details` take priority over inferred cost. Inferred cost = model definition (Postgres regex match) × usage. Resolution order is project > organization > Langfuse default. Within a level, the latest start date wins, then the most recently updated definition. "The start date is only a sort key and is not compared to the generation timestamp." So there are no true effective-dated prices. — [Langfuse token & cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)
- **Langfuse tiers:** each tier has a name, priority (0 = default), conditions and prices. Conditions can be a sum of regex-matched usage keys (e.g. `input > 200000` for Gemini 2.5 Pro), a model parameter, or a metadata key. Only one definition is used, and usage types missing from the chosen tier stay unpriced. — same source
- **Langfuse built-in prices:** default definitions ship per release for OpenAI, Anthropic and Google models. A daily audit opens PRs when prices change. Self-hosted instances get the prices shipped with their installed version. Vertex is not named separately. — same source
- **Langfuse history:** "Price changes do not recalculate existing data … Stored generations keep the cost from ingestion time." — same source
- **Langfuse Models API:** `GET/POST /api/public/models`, `GET/PUT/DELETE /api/public/models/{id}`. Only `PROJECT`-scope models are modifiable. — same source
- **Phoenix:** cost is calculated when a span is ingested and stored. The built-in table is generated from LiteLLM's price list and covers Google Gemini 1.x–3.x; Vertex is not named. Custom models take a name regex, provider, input/output per 1M, an optional start date, and advanced per-token-type rates. Custom entries override built-ins and are never auto-changed. The server fetches price updates from GitHub daily; disable with `PHOENIX_DISABLE_MODEL_COST_AUTO_UPDATE=true` or `PHOENIX_ALLOW_EXTERNAL_RESOURCES=false`. No tiered pricing. "Costs are not recalculated." — [Phoenix cost tracking](https://arize.com/docs/phoenix/tracing/how-to-tracing/cost-tracking)
- **Opik:** estimated USD from `model_prices_and_context_window.json` (LiteLLM-format file on GitHub). Custom pricing is only a user-written script that sets `total_cost` via `client.update_span(...)`, suggested as a cron job on spans with `total_estimated_cost=0`. No tiers or effective dates documented. — [Opik cost tracking](https://www.comet.com/docs/opik/tracing/cost_tracking)
- **MLflow:** "calculated based on model pricing" (source not named on the page; on Databricks it requires LiteLLM client-side). Custom pricing config is not supported. Override is possible via the span attributes `mlflow.chat.tokenUsage` and `mlflow.llm.cost`. Unmatched model names show $0.00. — [MLflow token usage & cost](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)

### Inferences
- None of the tools can retroactively reprice historical usage. Langfuse's start_date does not do point-in-time pricing either. If the dashboard needs auditable or recomputable cost, the app must keep its own dated price registry and raw usage, and push precomputed cost (`cost_details` / `total_cost` / `mlflow.llm.cost`). The tool's price tables then become irrelevant.
- The Langfuse tier condition is evaluated per generation, which matches Gemini's per-request >200K rule. The cached-input tier and thinking-output rates would need matching usage keys in each tier.

### Gaps
- Exact built-in Gemini 2.5 / Vertex price rows and whether they include cached-input rates per tool: not checked.

## Q4. Non-token costs (cache storage per token-hour, cache creation, embeddings per character)

### Takeaway
None of the tools documents a first-class concept for time-based cache storage or per-character billing. Langfuse's arbitrary custom usage keys plus `cost_details`, Opik's `total_cost`, and MLflow's `mlflow.llm.cost` allow recording any precomputed amount. Phoenix only supports token-type prices.

### Cited Findings
- **Langfuse:** custom usage keys are allowed, and `cost_details` can be ingested per key and `total`. Only `generation` and `embedding` observations carry usage and cost. — [Langfuse token & cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)
- **Opik:** `total_cost` can be set on any span. — [Opik cost tracking](https://www.comet.com/docs/opik/tracing/cost_tracking)
- **MLflow:** the `mlflow.llm.cost` attribute can override cost. — [MLflow token usage & cost](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)
- **Phoenix:** embedding spans are priced on input tokens only. Price types are token-based (cache read/write, reasoning, audio, image, video). — [Phoenix cost tracking](https://arize.com/docs/phoenix/tracing/how-to-tracing/cost-tracking)

### Inferences
- Cache storage accrues over time, not per request. It would have to be emitted as a synthetic generation or embedding observation (e.g. at cache delete or expiry) carrying a custom key like `cache_storage_token_hours` and an explicit cost. Possible in Langfuse; awkward elsewhere.

### Gaps
- No source found on how any tool handles Vertex per-character embedding billing.

## Q5. Background threads (ThreadPoolExecutor) and context propagation

### Takeaway
These tools are OTel-based, so contextvars don't flow into `ThreadPoolExecutor` workers automatically. Langfuse documents the fix: the OTel `ThreadingInstrumentor`.

### Cited Findings
- **Langfuse:** "Use the OpenTelemetry threading instrumentor so context flows across worker threads": `ThreadingInstrumentor().instrument()` from `opentelemetry.instrumentation.threading`. For multiprocessing, follow the OTel guidance. — [Langfuse advanced features](https://langfuse.com/docs/observability/sdk/advanced-features)
- **Langfuse masking:** `mask_otel_spans` runs on the OTel BatchSpanProcessor worker thread, but on the caller thread during `flush()` and shutdown. — same source

### Inferences
- The same issue applies to Phoenix (OpenInference/OTel) and very likely to MLflow and Opik (contextvar-based). Alternatives: wrap submissions with `contextvars.copy_context().run`, or pass the trace context explicitly. Unverified for Opik and MLflow.
- With gunicorn 4 workers, each process has its own exporter and buffer. Flush on worker shutdown (gunicorn `worker_exit` hook) to avoid losing spans.

### Gaps
- No Opik, MLflow or Lunary threading docs were fetched.

## Q6. Public API for aggregated metrics; rate limits

### Takeaway
Langfuse has the only purpose-built aggregation API (Metrics API v2, requires self-hosted v4+). On self-hosted it has no documented rate limits. Cloud limits are 100/day (Hobby) up to 500/hour (Pro/Enterprise). Others offer only span/trace retrieval APIs.

### Cited Findings
- **Langfuse v2:** `GET /api/public/v2/metrics`. Views: `observations`, `scores-*`, `billable-units` (the `traces` view was removed). Metrics are `{measure, aggregation}` (e.g. `totalCost`/`sum` → `sum_totalCost`). Queries take filters, `fromTimestamp`/`toTimestamp`, `timeDimension` and `orderBy`. Self-hosted v2 requires Langfuse v4+. v1 (`/api/public/metrics`, `/api/public/metrics/daily`) is deprecated. Data from langfuse-python <4.7.0, langfuse-js <5.4.0, or OTEL exporters without the `x-langfuse-ingestion-version: 4` header can be delayed up to 15 minutes. — [Langfuse Metrics API](https://langfuse.com/docs/metrics/features/metrics-api)
- **Langfuse limits:** Cloud Metrics v2 allows Hobby 100 req/day, Core 100/hour, Pro/Enterprise 500/hour, in fixed windows (HTTP 429 + `Retry-After`). "Self-hosted instances: The docs list no hard limits." — [Langfuse API limits](https://langfuse.com/faq/all/api-limits)
- **Opik:** Python SDK `get_span_content`, `get_trace_content` (`total_estimated_cost`) and `search_spans(filter)`. No aggregation API documented. — [Opik cost tracking](https://www.comet.com/docs/opik/tracing/cost_tracking)
- **MLflow:** `mlflow.get_trace()`, `trace.info.cost`, `span.llm_cost`. TS SDK cost is "coming soon". — [MLflow token usage & cost](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)
- **Phoenix:** the cost page describes no cost API. — [Phoenix cost tracking](https://arize.com/docs/phoenix/tracing/how-to-tracing/cost-tracking)

### Inferences
- For a fixed Figma dashboard, the up-to-15-minute freshness lag and the top-N restriction on userId are relevant UX constraints with Langfuse.

### Gaps
- Phoenix GraphQL/REST aggregate endpoints and Opik REST project-metrics endpoints were not verified.

## Q7. Infra footprint, license, enterprise gating, data privacy

### Takeaway
Langfuse v4 is the heaviest: web + worker + Postgres + ClickHouse ≥25.12 + Redis + S3. Phoenix is lightest (single container; the storage claim is unverified). Licensing ranges from MIT (Langfuse core) and Apache (Lunary per README; MLflow and Opik per training knowledge, unverified) to ELv2 (Phoenix, which restricts offering it as a managed service).

### Cited Findings
- **Langfuse v4 components:** Web (`langfuse/langfuse`), Worker (`langfuse/worker`), optional AI Gateway, PostgreSQL, Redis/Valkey, ClickHouse, S3/blob. Docker Compose is for "a single VM without high availability, scaling, or backups". EE-marked features: Organization Creators, Instance Management API, UI Customization. — [Langfuse self-hosting](https://langfuse.com/self-hosting)
- **Langfuse v4 GA:** changelog dated 2026-08-17. Observations-first wide ClickHouse table. Requires ClickHouse ≥25.12 (26.4 recommended), vs ≥24.3 for v3. v3 gets security patches through January 2027. — [Langfuse v4 changelog](https://langfuse.com/changelog/2026-08-17-langfuse-v4); [v3→v4 upgrade guide](https://langfuse.com/self-hosting/upgrade-guides/upgrade-v3-to-v4)
- **Langfuse self-host pricing page:** MIT-licensed, with User Tracking and Token & Cost Tracking in the free self-host tier (per search-result summary of the page). — [Langfuse self-host pricing](https://langfuse.com/pricing-self-host)
- **Phoenix:** Elastic License 2.0. Deploy via Docker or Helm. No gated features identified in the README. — [Phoenix GitHub README](https://github.com/Arize-ai/phoenix)
- **Phoenix price auto-update:** contacts GitHub daily unless `PHOENIX_ALLOW_EXTERNAL_RESOURCES=false`. Relevant for air-gapped or privacy-restricted VMs. — [Phoenix cost tracking](https://arize.com/docs/phoenix/tracing/how-to-tracing/cost-tracking)
- **Opik self-host:** local install ("not production-ready") or Kubernetes. Includes all features but no user management or authentication. — [Opik self-host overview](https://www.comet.com/docs/opik/self-host/overview)
- **Lunary:** README says Apache 2.0. The Docker Compose self-host docs require `LICENSE_KEY` (Enterprise Edition). The Kubernetes guide is only for "Self-hosted Advanced" customers. A 2026 third-party review could not find a license file. Conflicting signals. — [Lunary GitHub](https://www.github.com/lunary-ai/lunary); [Lunary Docker Compose docs](https://lunary.ai/docs/self-host/docker-compose); [Lunary K8s docs](https://lunary.ai/docs/self-host/kubernetes); [developersdigest review](https://www.developersdigest.tech/llm-observability/lunary)
- **MLflow:** cost tracking needs the tracking server installed with the `[genai]` extra. — [MLflow token usage & cost](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)

### Inferences
- Adding Langfuse v4 to a client VM that currently runs SQLite means at least 5 extra containers, including ClickHouse. That's a significant ops and security-review burden for a cost-only use case. Phoenix or MLflow are lighter but lack per-user aggregation APIs.
- All five tools store prompts and outputs by default. To keep only cost metadata, masking (Langfuse `mask_otel_spans`) or not sending I/O is needed.

### Gaps
- Unverified (training knowledge, not fetched): Opik self-host stack (MySQL, ClickHouse, Redis, MinIO, Zookeeper, Java backend, Python backend, frontend) and Apache-2.0 license; Phoenix storage (SQLite default or PostgreSQL); MLflow Apache-2.0 license; minimum RAM/CPU for any tool.
- Latest version tags and dates (GitHub API blocked in this session). Only the Langfuse v4 GA (2026-08-17), v4.59.0 metadata feature, and MLflow 3.2.0 / 3.10.0 thresholds are confirmed.

## Q8. Performance impact on request latency (async batching)

### Takeaway
The OTel-based SDKs export through a background BatchSpanProcessor, so the hot path costs little apart from span creation and masking. Explicit `flush()` calls or per-request awaited export add a round trip.

### Cited Findings
- **Langfuse:** masking runs on the BatchSpanProcessor worker thread ("keep the function fast to avoid backing up the export queue"). Awaiting per-request export in JS "adds a round trip to every request", and removing the await moves export to the background. Short-lived apps should call `langfuse.flush()`. Sampling is available via `sample_rate` / `LANGFUSE_SAMPLE_RATE`, but sampling would break cost completeness. — [Langfuse advanced features](https://langfuse.com/docs/observability/sdk/advanced-features)

### Inferences
- Never sample when the tool is the cost system of record. Don't call `flush()` per request in FastAPI; flush at worker shutdown.

### Gaps
- No published latency benchmarks found for any of the five SDKs. Opik, MLflow and Lunary batching internals were not fetched.
