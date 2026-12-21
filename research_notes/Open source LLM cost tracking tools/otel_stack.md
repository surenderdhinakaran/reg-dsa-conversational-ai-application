# OpenTelemetry-based LLM instrumentation for per-employee cost tracking (OpenLIT, OpenLLMetry, OTel GenAI semconv, official google-genai instrumentation, backends)

Research date: 2026-12-16. Method: I read the source repositories directly with shallow `git clone` (HEAD commit dates are given below), checked PyPI JSON metadata for versions and release dates, and read a few official doc pages.
Repositories read at HEAD:
- open-telemetry/semantic-conventions-genai @ 2026-12-15
- open-telemetry/opentelemetry-python-genai (HEAD, Dec 2026)
- openlit/openlit @ 2026-12-11
- traceloop/openllmetry @ 2026-12-15

Versions on PyPI as of 2026-12-16:
- opentelemetry-instrumentation-google-genai 1.3b0 (2026-10-23)
- opentelemetry-util-genai 1.3b0 (2026-10-23)
- openlit 1.45.0 (2026-08-03)
- traceloop-sdk 0.64.1 (2026-12-14)
- opentelemetry-instrumentation-google-generativeai (Traceloop) 0.64.1 (2026-12-14)
- opentelemetry-instrumentation-langchain (Traceloop) 0.64.1 (2026-12-14)
- opentelemetry-instrumentation-threading 0.67b1 (2026-12-04)
- opentelemetry-processor-baggage 0.67b1 (2026-12-04)

Sources: [PyPI google-genai instr.](https://pypi.org/project/opentelemetry-instrumentation-google-genai/), [PyPI openlit](https://pypi.org/project/openlit/), [PyPI traceloop-sdk](https://pypi.org/project/traceloop-sdk/), [PyPI threading](https://pypi.org/project/opentelemetry-instrumentation-threading/), [PyPI baggage processor](https://pypi.org/project/opentelemetry-processor-baggage/).

## Q1. Which instrumentations support google-genai (Vertex mode) and LangGraph/LangChain? Do they record cached input tokens, thinking tokens and the response model?

### Takeaway
All three options wrap `google.genai.models.Models.generate_content` (sync, async and stream), so they cover Vertex mode:
- the official OTel package (now in a new repo)
- OpenLIT
- OpenLLMetry

All three read `cached_content_token_count` and `thoughts_token_count`.

The official package also records `response.model_version` as `gen_ai.response.model` and instruments `embed_content`. OpenLLMetry's Google package does not wrap `embed_content`, and OpenLIT's `google_ai_studio` module does not either.

None of the three instruments `client.caches.create`, so cache storage (token-hours) is never seen.

### Cited Findings
**Official OTel packages (repo move and versions)**
- The official google-genai instrumentation has moved out of opentelemetry-python-contrib. PyPI now points to `open-telemetry/opentelemetry-python-genai/instrumentation/opentelemetry-instrumentation-google-genai`. The latest release is 1.3b0 (2026-10-23, beta), and it supports `google-genai >= 1.32.0, <4`. — [PyPI](https://pypi.org/pypi/opentelemetry-instrumentation-google-genai/json); [repo README](https://github.com/open-telemetry/opentelemetry-python-genai)
- The same repo ships `opentelemetry-instrumentation-genai-langchain` 1.3b0 (langchain-core >= 0.3.49, < 2). Its README lists LangGraph as supported, and the package tests use `langgraph.graph.StateGraph`. — [opentelemetry-python-genai](https://github.com/open-telemetry/opentelemetry-python-genai/tree/main/instrumentation/opentelemetry-instrumentation-genai-langchain)
- The contrib `opentelemetry-instrumentation-vertexai` package (2.2b0, 2025-12-19) is deprecated. Its CHANGELOG says it "will not be replaced — it only receives security patches", because Google deprecated the generative AI modules of the Vertex AI SDK. It is not relevant to a google-genai app. — [contrib CHANGELOG](https://github.com/open-telemetry/opentelemetry-python-contrib/blob/main/instrumentation-genai/opentelemetry-instrumentation-vertexai/CHANGELOG.md)

**Official google-genai instrumentation (code behaviour)**
- In `generate_content.py`, `_apply_response_attributes` does the following:
  - sets `response_model_name = response.model_version`
  - sets input tokens from `prompt_token_count`
  - sets `cache_read_input_tokens` from `cached_content_token_count`
  - sets `thinking_tokens` from `thoughts_token_count`
  - computes `output_tokens = candidates_token_count + thoughts_token_count`, with the comment "output_tokens must be the full output count including reasoning tokens"
  - records per-modality token details

  It detects Vertex mode through `client.vertexai`. — [generate_content.py](https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/instrumentation/opentelemetry-instrumentation-google-genai/src/opentelemetry/instrumentation/google_genai/generate_content.py)
- The same package wraps `Models.embed_content` and `AsyncModels.embed_content`. It records `input_tokens` from `usage_metadata.prompt_token_count`. For google-genai < 3.1.0 it falls back to parsing the raw body, because that SDK version discarded `usageMetadata` (googleapis/python-genai#2658). — [embeddings.py](https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/instrumentation/opentelemetry-instrumentation-google-genai/src/opentelemetry/instrumentation/google_genai/embeddings.py)
- The google-genai conformance scenario in the semconv repo lists these expected gaps for embeddings: "The Gemini embedContent response does not include a model" (so no `gen_ai.response.model`), and "The SDK does not expose usage for embedContent" (so no `gen_ai.usage.input_tokens`). This means embedding token counts may be missing, depending on the SDK version and backend. — [conformance.yaml](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/reference/scenarios/google-genai/conformance.yaml)

**Semconv conformance matrix (caveat)**
- The semconv conformance matrix lists google-genai as supporting the following on inference spans:
  - `gen_ai.response.model`
  - `gen_ai.usage.cache_read.input_tokens`
  - `gen_ai.usage.reasoning.output_tokens`
  - text, image and audio token splits
  - all `gen_ai.client.inference.usage.*` counters except `cache_write`

  Caveat: the scenario's `instrumentation_library` is `reference`, so it validates reference implementations in that repo, not necessarily the published PyPI package. — [reference/README.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/reference/README.md); [inference-span report](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/reference/reports/inference-span.md)

**OpenLIT**
- OpenLIT 1.45.0 has `instrumentation/google_ai_studio`. It wraps `google.genai.models` `Models.generate_content`, `generate_content_stream` and their async variants. It has no `embed_content` wrapper (grep count 0). It reads `prompt_token_count`, `candidates_token_count`, `thoughts_token_count` (as `_reasoning_tokens`) and `cached_content_token_count`.
- OpenLIT also has `langchain`, `langgraph` and `vertexai` modules. The `vertexai` module targets the old SDK. — [openlit/sdk/python/src/openlit/instrumentation](https://github.com/openlit/openlit/tree/main/sdk/python/src/openlit/instrumentation)

**OpenLLMetry (Traceloop)**
- `opentelemetry-instrumentation-google-generativeai` 0.64.1 wraps `google.genai.models.Models/AsyncModels.generate_content`. It adds `thoughts_token_count` to output tokens and sets `gen_ai.usage.reasoning_tokens`. It reads `cached_content_token_count`. It has no `embed_content` wrapper (grep found none). — [openllmetry google_generativeai](https://github.com/traceloop/openllmetry/tree/main/packages/opentelemetry-instrumentation-google-generativeai)

### Inferences
- For this app (google-genai with direct Vertex calls plus LangGraph), the official `opentelemetry-instrumentation-google-genai` package captures all the raw billing inputs needed for chat: total input, cached input, output including thinking, and response model. The data is attached to spans.
- Embeddings token data is less reliable: it depends on the SDK version. It also matters whether the app calls `embed_content` through google-genai, which only the official package instruments.
- If both the LangChain/LangGraph instrumentation and the google-genai instrumentation are enabled, the same LLM call may appear twice (one LangChain span and one SDK span). Cost aggregation must count only one span type. This is an inference and has not been tested.

### Gaps
- I did not verify end to end whether OpenLIT labels Vertex-mode google-genai calls as `gcp.vertex_ai` or as Gemini/AI Studio. The code sets `GEN_AI_SYSTEM_GEMINI`. Unverified.
- None of the packages records `tool_use_prompt_token_count` (grep in the official package found no match). Grounding/tool-use token billing would be missed. Unverified for OpenLIT and OpenLLMetry.

## Q2. Does the GenAI semconv define cost attributes? How do OpenLIT and OpenLLMetry compute cost (pricing source, custom files, updates), and do they handle Gemini tiered pricing, embeddings and cache storage?

### Takeaway
The OTel GenAI semconv defines no cost attribute and no cost metric. It defines only token counts, and calls the usage counters a "proxy for cost approximation".

OpenLIT is the only one of the options that computes cost in the SDK. It writes the vendor attribute and metric `gen_ai.usage.cost`, using a flat per-1K-token `pricing.json` that it fetches from GitHub at init by default, or a custom file or URL. It has no >200K long-context tier and no cache-storage cost.

OpenLLMetry's SDK computes no cost.

### Cited Findings
**Semconv status and structure**
- The GenAI semantic conventions have moved out of the main semconv repo. The opentelemetry.io gen-ai pages now say they "have moved to the OpenTelemetry GenAI semantic conventions repository" and are "no longer maintained in this repository". — [opentelemetry.io gen-ai spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/); [semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai)
- The first standalone release is v0.1.0 (tag dated 2026-11-21). Its changes are listed relative to semantic-conventions v1.41.0, and it depends on semantic-conventions v1.45.0. Spans and almost all `gen_ai.*` attributes are still at status **Development**. Only borrowed attributes such as `error.type` and `server.port` are Stable. — [CHANGELOG](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/CHANGELOG.md); [gen-ai-spans.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)

**Token attributes**
- Defined usage attributes:
  - `gen_ai.usage.input_tokens`
  - `gen_ai.usage.output_tokens`
  - `gen_ai.usage.cache_read.input_tokens`: "SHOULD be included in `gen_ai.usage.input_tokens`"
  - `gen_ai.usage.cache_write.input_tokens`: renamed from `cache_creation` in v0.1.0
  - `gen_ai.usage.reasoning.output_tokens`: "SHOULD be included in `gen_ai.usage.output_tokens`"
  - per-modality variants such as `gen_ai.usage.text.input_tokens` and `gen_ai.usage.text.cache_read.input_tokens`

  v0.1.0 also adds `gen_ai.request.reasoning.level`. — [registry gen-ai.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md)
- Well-known `gen_ai.provider.name` values include `gcp.vertex_ai`, `gcp.gemini` and `gcp.gen_ai` (all Development). — [registry](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md)

**Metrics**
- v0.1.0 replaced the `gen_ai.client.token.usage` histogram and its `gen_ai.token.type` attribute with:
  - histograms `gen_ai.client.inference.operation.input_tokens` and `.output_tokens`
  - counters `gen_ai.client.inference.usage.{input_tokens, output_tokens, cache_read.input_tokens, cache_write.input_tokens, reasoning.output_tokens}`
  - embeddings now use `gen_ai.client.embeddings.operation.input_tokens`

  — [CHANGELOG v0.1.0](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/CHANGELOG.md); [gen-ai-token-metrics.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md)
- The semconv README says the usage counters "serve as a proxy for cost approximation", and that the histograms "should not be used for total usage or cost calculations". A grep of `docs/` and `model/` finds "cost" only in that kind of prose (plus the storage-cost note about content capture). No cost attribute exists. — [docs/README.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/README.md); [token-metrics-design.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/token-metrics-design.md)

**OpenLIT cost computation**
- OpenLIT defines `GEN_AI_USAGE_COST = "gen_ai.usage.cost"` with the comment "OpenLIT vendor extension; not OTel GenAI semconv", plus `gen_ai.usage.cost.currency`. It emits a histogram `gen_ai.usage.cost` (unit USD), described as "OpenLIT vendor extension; not part of OTel GenAI semconv". — [semcov/__init__.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/semcov/__init__.py); [otel/metrics.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/otel/metrics.py)
- `fetch_pricing_info(pricing_json=None)` works as follows:
  - Default: an HTTP GET of `https://raw.githubusercontent.com/openlit/openlit/main/assets/pricing.json` at init.
  - `pricing_json` can be a local file path or a URL (an `init(pricing_json=...)` parameter or env config).
  - On failure it logs and returns `{}`, and cost becomes 0.

  There is no periodic refresh in this function. — [__helpers.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/__helpers.py)
- For models missing from `pricing.json`, an optional `llm-prices` package (extra `openlit[pricing]`, offline) is used as a fallback. It supports Vertex ids. — [__helpers.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/__helpers.py)
- `get_chat_model_cost(model, pricing_info, prompt, completion, cache_read, cache_creation, prompt_tokens_include_cache)` computes `(billable_prompt/1000)*promptPrice + (completion/1000)*completionPrice + cache cost`. It uses a single flat rate per model, with no context-length tiers. Exceptions give cost 0. — [__helpers.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/__helpers.py)
- In the `google_ai_studio` module:
  - Cost is computed with **`request_model`**, not the response model.
  - Completion = `candidates + thoughts`, so thinking tokens are billed at the output rate.
  - It sets `prompt_tokens_include_cache=True`, with the comment "Gemini usage_metadata.prompt_token_count includes cached_content_token_count".

  — [google_ai_studio/utils.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/instrumentation/google_ai_studio/utils.py)
- `assets/pricing.json` (HEAD 2026-12-11) has these entries, in USD per 1K tokens:

  | Model | prompt | completion | cacheRead | cacheCreation |
  |---|---|---|---|---|
  | gemini-2.5-pro | 0.00125 | 0.01 | 0.000125 | 0.00125 |
  | gemini-2.5-flash | 0.0003 | 0.0025 | 0.00003 | 0.0003 |

  There are no >200K-tier fields. The top-level sections are embeddings, images, videos, audio and chat. — [pricing.json](https://github.com/openlit/openlit/blob/main/assets/pricing.json)

**Vertex AI list prices (for comparison)**
- Vertex AI list prices for Gemini 2.5 Pro, per 1M tokens:

  | Item | ≤200K | >200K |
  |---|---|---|
  | Input | $1.25 | $2.50 |
  | Output (including reasoning) | $10 | $15 |
  | Cached input | $0.125 | $0.25 |

  The pricing page says that if a request's input exceeds 200K tokens, all its tokens are billed at the long-context rate. Gemini 2.5 Flash is flat: $0.30 input, $2.50 output, $0.03 cached.

  Explicit cache storage is $0.0000045 per token-hour (2.5 Pro) and $0.000001 per token-hour (2.5 Flash). Gemini Embedding is $0.00015 per 1K tokens (online). Non-Gemini text embeddings are $0.000025 per 1K **characters**. — [Vertex AI pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) (fetched 2026-12-16)
- OpenLIT embedding cost is `(prompt_tokens/1000)*unit_cost`, which is token-based. — [__helpers.py](https://github.com/openlit/openlit/blob/main/sdk/python/src/openlit/__helpers.py)

**OpenLLMetry**
- A grep for "cost" in the `traceloop-sdk` Python source returned no cost computation. The association-properties docs do not mention cost either. — [traceloop-sdk](https://github.com/traceloop/openllmetry/tree/main/packages/traceloop-sdk); [Traceloop docs: association](https://www.traceloop.com/docs/openllmetry/tracing/association)

**Official OTel instrumentation**
- The official google-genai instrumentation and `opentelemetry-util-genai` set tokens only. There is no cost field in `_apply_response_attributes`. — [generate_content.py](https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/instrumentation/opentelemetry-instrumentation-google-genai/src/opentelemetry/instrumentation/google_genai/generate_content.py)

### Inferences
- OpenLIT will undercharge Gemini 2.5 Pro calls with more than 200K input tokens: about 2x low on input and 1.5x low on output.
- OpenLIT never accounts for explicit cache storage, because `caches.create` and TTL are not instrumented.
- OpenLIT will misprice text-embedding-005, which is priced per character rather than per token.
- Because cost uses `request_model`, aliases such as `gemini-2.5-flash` are priced as the alias. That is fine for stable aliases, but it matters if the served `model_version` differs.
- Any semconv-pure pipeline needs its own pricing step: in the app, a collector processor, or at query time in ClickHouse.

### Gaps
- I found no OpenLIT documentation of an automatic pricing refresh in the SDK beyond the init-time fetch. Server-side "Manage Models" pricing exists (see Q4).
- The Traceloop commercial platform may compute cost server-side. I did not verify this, and it is out of scope for self-hosting.

## Q3. How can user_id, department and country be attached, and how is cost aggregated per user in the backend?

### Takeaway
Two mechanisms attach per-request user dimensions to every LLM span:
- Standard OTel: Baggage plus `BaggageSpanProcessor`, or a custom `SpanProcessor.on_start` that reads a contextvar.
- OpenLLMetry: `Traceloop.set_association_properties({...})`, emitted under `traceloop.association.properties.*`.

The semconv token **metrics** carry no user attributes. Per-employee aggregation therefore has to come from span-level data in ClickHouse (SQL over `SpanAttributes`), or from a collector span-to-metrics conversion. Putting user_id into Prometheus labels creates high cardinality.

### Cited Findings
- `opentelemetry-processor-baggage` (0.67b1, 2026-12-04): "reads entries stored in Baggage from the parent context and adds the baggage entries' keys and values to the span as attributes on span start". It supports `ALLOW_ALL_BAGGAGE_KEYS` or a key predicate. It warns: "Do not put sensitive information in Baggage… the keys and values will appear in all outgoing HTTP headers from the application." — [PyPI opentelemetry-processor-baggage](https://pypi.org/project/opentelemetry-processor-baggage/)
- OpenLLMetry: `Traceloop.set_association_properties({"user_id": "user12345", "chat_id": "chat12345"})`. Keys are arbitrary, and keys and values must be strings. — [Traceloop docs](https://www.traceloop.com/docs/openllmetry/tracing/association)
- In the SDK, properties are stored in the OTel context value `association_properties`, and the semconv constant is `TRACELOOP_ASSOCIATION_PROPERTIES = "traceloop.association.properties"`. — [tracing.py](https://github.com/traceloop/openllmetry/blob/main/packages/traceloop-sdk/traceloop/sdk/tracing/tracing.py); [semconv_ai](https://github.com/traceloop/openllmetry/blob/main/packages/opentelemetry-semantic-conventions-ai/opentelemetry/semconv_ai/__init__.py)
- The semconv defines `gen_ai.conversation.id` (Development). Application developers "MAY add conversation id to GenAI and other spans". — [registry](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md)
- The OpenLIT platform stores traces in the ClickHouse table `otel_traces`, with a `SpanAttributes` Map column. Cost is read and written as the `SpanAttributes['gen_ai.usage.cost']` key. — [openlit pricing/index.ts](https://github.com/openlit/openlit/blob/main/src/client/src/lib/platform/pricing/index.ts)

### Inferences
- Example per-employee query against OpenLIT's ClickHouse. This is illustrative and has not been executed:

  ```sql
  SELECT SpanAttributes['user.id'] AS uid,
         SpanAttributes['department'] AS dept,
         sum(toFloat64OrZero(SpanAttributes['gen_ai.usage.cost'])) AS usd
  FROM otel_traces
  WHERE Timestamp >= ... AND SpanAttributes['gen_ai.operation.name'] IN ('chat', 'generate_content')
  GROUP BY uid, dept
  ```

  The fixed Figma dashboard would then call a FastAPI endpoint that runs this kind of query.
- Baggage leaking user ids in outgoing HTTP headers is a real concern only if HTTP client instrumentation (requests/httpx/aiohttp) with the W3C baggage propagator is active. Outgoing calls to Vertex would then carry the headers. A custom `SpanProcessor` that reads an app contextvar avoids that leak.
- Since the app already knows the authenticated employee at request time, it can write the per-call row itself. That is simpler than recovering the data from traces.

### Gaps
- I found no first-party Grafana dashboard for per-user GenAI cost. Grafana can query ClickHouse through the ClickHouse data source plugin. Not verified in this pass.

## Q4. Is retroactive cost recomputation possible, i.e. is raw token data retained?

### Takeaway
Yes, if spans are retained. Token counts (input, cache_read, output, reasoning) and model are stored as span attributes. OpenLIT's platform has a "Recalculate" / "Auto Pricing" feature that rewrites `gen_ai.usage.cost` in ClickHouse using current model prices. Its retention and correctness are bounded by trace TTL and by the same flat-rate model, so it still has no tiers and no storage cost.

### Cited Findings
- OpenLIT UI strings: "Recalculate the cost of LLM traces using the current model pricing in Manage Models. Updates the `gen_ai.usage.cost` attribute on existing traces", and "Auto Pricing can backfill gen_ai.usage.cost for spans that arrived without a price." — [en.ts messages](https://github.com/openlit/openlit/blob/main/src/client/src/constants/messages/en.ts)
- The implementation reads the cache read and creation token keys from the span and looks up the model in `openlit_provider_models`. It then runs `ALTER TABLE otel_traces UPDATE SpanAttributes = mapUpdate(SpanAttributes, map('gen_ai.usage.cost', ...)) WHERE SpanId = ...`, which is a ClickHouse mutation for each span. — [pricing/index.ts](https://github.com/openlit/openlit/blob/main/src/client/src/lib/platform/pricing/index.ts)

### Inferences
- Running `ALTER TABLE ... UPDATE` for every span is a heavy ClickHouse mutation. It is acceptable for occasional backfills, but it is not a ledger.
- Recompute is only as good as the token attributes captured. Embedding tokens may be missing (Q1), and cache storage is never captured.

### Gaps
- Default trace TTL in OpenLIT's ClickHouse schema: not verified.

## Q5. How does context propagate across ThreadPoolExecutor threads in Python OTel?

### Takeaway
Python OTel context lives in contextvars, which are not copied into `ThreadPoolExecutor` workers by default. `opentelemetry-instrumentation-threading` patches `Thread`, `Timer` and `ThreadPoolExecutor` to capture context at submit time and re-attach it in the worker. Traceloop's SDK enables it automatically. Otherwise use manual `context.attach(ctx)` / `detach`, or `contextvars.copy_context().run`.

### Cited Findings
- The threading instrumentation covers `threading.Thread`, `threading.Timer` and `futures.ThreadPoolExecutor`. The docs say "this context will be re-activated in the thread's run method or the executor's worker thread." — [contrib threading docs](https://opentelemetry-python-contrib.readthedocs.io/en/latest/instrumentation/threading/threading.html)
- traceloop-sdk calls `ThreadingInstrumentor().instrument()`, with the comment "this makes sure otel context is propagated so we always want it". — [tracing.py](https://github.com/traceloop/openllmetry/blob/main/packages/traceloop-sdk/traceloop/sdk/tracing/tracing.py)
- Tests for the official LangChain instrumentation exercise `context.attach(baggage.set_baggage("request", ...))` and assert that baggage is preserved. — [test_execution_context.py](https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/instrumentation/opentelemetry-instrumentation-genai-langchain/tests/test_execution_context.py)

### Inferences
- LangGraph and LangChain run sync nodes and tools in executors. Without threading instrumentation, user attributes from Baggage or contextvars would be missing on LLM spans made in worker threads. This is an inference from general contextvars semantics.

### Gaps
- I did not test the interaction between asyncio, `run_in_executor` and LangGraph here.

## Q6. Infrastructure footprint, license, latency impact and gunicorn multi-process caveats

### Takeaway
- **OpenLIT self-hosted:** three containers: ClickHouse 24.4.1, NATS 2.10 and the OpenLIT app, which includes an OTLP receiver. Apache-2.0.
- **OpenLLMetry:** Apache-2.0 SDK only. It needs some OTLP backend, for example an OTel Collector plus ClickHouse/Grafana, or Tempo/Prometheus.
- **Official OTel packages:** Apache-2.0, all beta.

Export is asynchronous through `BatchSpanProcessor`. Under gunicorn's pre-fork model, initialize the providers in `post_fork` in each worker.

### Cited Findings
- OpenLIT `docker-compose.yml` services: `clickhouse` (image `clickhouse/clickhouse-server:24.4.1`), `nats` (`nats:2.10-alpine`) and `openlit` (`ghcr.io/openlit/openlit:latest`), with volumes `clickhouse-data`, `openlit-data` and `nats-data`. — [docker-compose.yml](https://github.com/openlit/openlit/blob/main/docker-compose.yml)
- OpenLIT README: "Self-hosted OpenLIT is free under Apache 2.0, with no license key and no per-trace fee". Custom roles, audit logs and alerts are OpenLIT Enterprise features. — [openlit README](https://github.com/openlit/openlit)
- traceloop-sdk `pyproject.toml`: `license = "Apache-2.0"`. — [pyproject](https://github.com/traceloop/openllmetry/blob/main/packages/traceloop-sdk/pyproject.toml)
- OTel Python fork docs: "Forking a multithreaded process can leave a child with locks held by threads that no longer exist." The current SDK reinitializes BatchSpanProcessor's lock, thread and queue in the child, but exporters may hold connections that are unsafe across fork. The docs recommend creating the TracerProvider, BatchSpanProcessor and OTLP exporter in gunicorn's `post_fork(server, worker)`. — [fork-process-model](https://opentelemetry-python.readthedocs.io/en/latest/examples/fork-process-model/README.html)
- The official instrumentation's content capture (prompts and responses) is opt-in. The semconv says instrumentations "SHOULD NOT capture them by default". — [docs/README.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/README.md)
- Contrib instrumentations use `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` to switch to the latest GenAI conventions (stated in the vertexai 2.1b0 changelog). — [contrib vertexai CHANGELOG](https://github.com/open-telemetry/opentelemetry-python-contrib/blob/main/instrumentation-genai/opentelemetry-instrumentation-vertexai/CHANGELOG.md)

### Inferences
- With 4 gunicorn workers, each worker has its own exporter and batch queue. Metrics from per-process cumulative counters are aggregated correctly only in the backend (OTLP to Collector to Prometheus, with per-process resource attributes). This is an inference.
- On a client-controlled VM, OpenLIT adds ClickHouse (memory-heavy) plus two more containers next to a SQLite app. That is a substantial footprint compared with writing per-call cost rows to the app's own DB.
- Cost data sent through an async batch exporter can be dropped on queue overflow or crash. Default `BatchSpanProcessor` behaviour drops spans when the queue is full. That default is general OTel knowledge and was not re-verified here. It makes tracing unsuitable as the authoritative billing ledger.
- Semconv churn (Development status, breaking renames in v0.1.0 such as `cache_creation` to `cache_write` and the `gen_ai.client.token.usage` removal) means queries keyed on attribute names may break on upgrades.

### Gaps
- No published, measured latency overhead figures for OpenLIT, OpenLLMetry or the official google-genai instrumentation were found or checked. Unverified.
- ClickHouse memory and CPU sizing for OpenLIT: not verified.
