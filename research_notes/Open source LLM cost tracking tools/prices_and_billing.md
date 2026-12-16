# LLM price data sources and Google billing tools for exact Vertex AI Gemini cost

Research date: 2026-12-16. All repo and JSON contents below were read live on that date: raw GitHub files, PyPI JSON, models.dev and OpenRouter APIs. Google docs were fetched the same day; none of the Google pages showed a "last updated" date.

## 1. pydantic genai-prices: license, Vertex coverage, tiers, caching, dated prices, updates

### Takeaway
This is the most capable open-source price source. It is MIT-licensed, models >200k tiers and cache reads, has dated prices (`constraint.start_date`, queried with `genai_request_timestamp`), and can auto-update hourly over HTTP (opt-in). But it has one `google` provider covering both the Gemini API and Vertex AI, and its rows follow Gemini API prices. Vertex AI matches into the same provider (`provider_match` includes `contains: vertex`). From 2026-12-01 its gemini-2.5-pro row encodes Gemini API rerouting prices ($0.75/$3.75, then $1.50/$7.50 from 2027-01-01). The file itself says Vertex is unaffected by that change. So for Vertex 2.5 Pro calls on or after 2026-12-01 it gives wrong prices unless overridden. It has no cache storage price and no Vertex per-character text-embedding pricing.

### Cited Findings
- License: MIT. The README says "Support for historic prices and prices changes" and "tiered pricing for Gemini models". It also says the project pulls price updates from Helicone, OpenRouter and LiteLLM. — [github.com/pydantic/genai-prices](https://github.com/pydantic/genai-prices)
- PyPI: latest version is 0.3.0, uploaded 2026-12-04. Earlier releases were 0.2.5 on 2026-11-19 and 0.2.4 on 2026-11-17, so releases come out frequently. — [pypi.org/pypi/genai-prices/json](https://pypi.org/pypi/genai-prices/json)
- Provider list in `prices/new_data/v2/data.json` (47 providers) has `google` but no separate `google-vertex` or `vertex` provider. — [data.json](https://raw.githubusercontent.com/pydantic/genai-prices/refs/heads/main/prices/new_data/v2/data.json)
- `google.yml` header:
  - `id: google`.
  - `pricing_urls` lists both ai.google.dev/gemini-api/docs/pricing and cloud.google.com/vertex-ai/generative-ai/pricing.
  - `provider_match: or: [contains: google, contains: vertex, contains: gemini]`.
  - The extractor maps `usageMetadata.promptTokenCount` to input and `cachedContentTokenCount` to cache_read_tokens.
  - Source: [google.yml](https://raw.githubusercontent.com/pydantic/genai-prices/main/prices/providers/google.yml)
- gemini-2.5-pro entry (`prices_checked: 2026-11-26`):
  - Default: input base 1.25 with a tier at `start: 200000` of 2.5; cache_read 0.125 (tier 0.25); output 10 (tier 15); `web_searches_kcount: 35`.
  - `constraint: {start_date: 2026-12-01}`: input 0.75, cache_read 0.075, output 3.75.
  - `constraint: {start_date: 2027-01-01}`: input 1.5, cache_read 0.15, output 7.5.
  - Batch is modelled under `price_variants` (`when: {processing: batch}`).
  - Its price_comments say: "From 2026-12-01 the Gemini API routes gemini-2.5-pro requests to Gemini 3.8 Flash and bills them at that model's rates … Vertex AI pricing is separate and unaffected by this Gemini API rerouting."
  - Source: [google.yml](https://raw.githubusercontent.com/pydantic/genai-prices/main/prices/providers/google.yml)
- gemini-2.5-flash entry:
  - Default: input 0.3, audio 1.0, cache_read 0.03, output 2.5.
  - From 2026-12-01: audio drops to 0.3. The comment says the Gemini API reroutes it to Gemini 3.5 Flash-Lite and that "Vertex AI pricing is separate and unaffected". No >200k tier (correct for Flash).
  - Source: [google.yml](https://raw.githubusercontent.com/pydantic/genai-prices/main/prices/providers/google.yml)
- Cache storage is not modelled. Comments in google.yml say the storage price "has no unit in prices/units.yml and is not represented here". — [google.yml](https://raw.githubusercontent.com/pydantic/genai-prices/main/prices/providers/google.yml)
- Embeddings:
  - gemini-embedding-001: input_mtok 0.15.
  - gemini-embedding-2: 0.2 text, plus image, audio and video rates.
  - No text-embedding-005 or text-multilingual-embedding-002 entries.
  - Source: [google.yml](https://raw.githubusercontent.com/pydantic/genai-prices/main/prices/providers/google.yml)
- Time-dependent prices: `calc_price(..., genai_request_timestamp=datetime(...))` selects the price in force at that time. `price_context` (e.g. `service_tier`) selects request-specific variants. — [Python README](https://raw.githubusercontent.com/pydantic/genai-prices/main/packages/python/README.md)
- Update mechanism (Python README):
  - `UpdatePrices` is "explicitly opt-in".
  - By default it downloads from `https://genai-prices.pydantic.dev/v1/prices`, a Pydantic-run service that logs the User-Agent client name and version. A GitHub raw URL or a custom URL can be passed instead.
  - It downloads at start and then every hour. It uses ETag/304.
  - "a failed download keeps the prices already in use; there is no fallback URL".
  - Payload is about 51KB compressed.
  - Without `UpdatePrices`, the prices bundled in the installed package release are used.
  - Source: [Python README](https://raw.githubusercontent.com/pydantic/genai-prices/main/packages/python/README.md)

### Inferences
- For a Vertex-only deployment, genai-prices is a good engine (tiers, cache reads, dated rows) but its data is currently wrong for Vertex gemini-2.5-pro from 2026-12-01. It would underprice Vertex calls by 40% before 2027-01-01 (0.75 vs 1.25 input) and misprice output after that date. It would also drop the >200k tier. A Vertex dashboard must override these rows, for example with a custom `UpdatePrices` URL or a local price table, or pin the price data.
- On a client-controlled VM, the default auto-update calls a third-party (Pydantic) endpoint. Pointing it at a self-hosted mirror or the GitHub raw URL, or not using it at all, is a deployment decision.

### Gaps
- Whether genai-prices plans a separate Vertex provider. No issue or PR was found; not checked.
- Whether the extractor reads `trafficType` (priority or flex on Vertex) automatically. Unverified.

## 2. AgentOps tokencost and LiteLLM model_prices_and_context_window.json

### Takeaway
tokencost is MIT-licensed. Its data is a copy of LiteLLM's JSON (`PRICES_URL` points to the LiteLLM raw file). Its last PyPI release was 0.1.26 on 2025-08-13, so it is effectively stale. Its cost function only knows input, output and cached per-token rates, with no >200k tiers. The LiteLLM JSON itself is rich: it has >200k, batch, flex and priority and cache-read fields for Gemini 2.5. But it has no price history or effective dates (only `deprecation_date`), no cache-storage price, and it is updated via repo commits with no dated versions.

### Cited Findings
- tokencost:
  - License: MIT. The cost table is in `pricing_table.md`.
  - Many entries are `nan`, `--` or `$0`. Some values look wrong (e.g. `gemini/gemini-1.5-pro-latest` output below input).
  - Source: [github.com/AgentOps-AI/tokencost](https://github.com/AgentOps-AI/tokencost)
- `tokencost/constants.py`:
  - `PRICES_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"`.
  - On import, `TOKEN_COSTS` is loaded from the bundled `model_prices.json`.
  - `refresh_prices()` fetches LiteLLM's JSON on demand and falls back to static prices on error.
  - Source: [constants.py](https://raw.githubusercontent.com/AgentOps-AI/tokencost/main/tokencost/constants.py)
- `tokencost/costs.py`:
  - `TokenType = Literal["input", "output", "cached"]`, mapping to `input_cost_per_token`, `output_cost_per_token` and `cache_read_input_token_cost`.
  - No above_200k handling. Cost is `cost_per_token * num_tokens`.
  - Source: [costs.py](https://raw.githubusercontent.com/AgentOps-AI/tokencost/main/tokencost/costs.py)
- tokencost on PyPI: latest is 0.1.26, uploaded 2025-08-13. Before that, 0.1.25 on 2025-07-22. — [pypi.org/pypi/tokencost/json](https://pypi.org/pypi/tokencost/json)
- LiteLLM JSON, key `gemini-2.5-pro` (litellm_provider `vertex_ai-language-models`):
  - input 1.25e-06; `input_cost_per_token_above_200k_tokens` 2.5e-06; output 1e-05; above_200k 1.5e-05.
  - cache_read 1.25e-07; above_200k 2.5e-07.
  - batch, flex and priority variants (e.g. priority input 2.25e-06).
  - `source: https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing`; `deprecation_date: 2026-10-20`.
  - The `gemini/gemini-2.5-pro` key (Gemini API) still shows 1.25/10 on 2026-12-16. It does not reflect the 2026-12-01 Gemini API change that genai-prices records.
  - Source: [model_prices_and_context_window.json](https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json)
- LiteLLM JSON, key `gemini-2.5-flash` (vertex): input 3e-07, output 2.5e-06, cache_read 3e-08, `deprecation_date: 2026-10-20`.
  - Data oddity: `input_cost_per_audio_token_above_200k_tokens: 3e-07`, below the base audio rate of 1e-06. The Vertex pricing page shows the same inconsistency (see section 3).
  - Source: [LiteLLM JSON](https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json)
- LiteLLM JSON, embeddings:
  - `text-embedding-005` and `text-multilingual-embedding-002`: `input_cost_per_character` 2.5e-08 (= $0.000025/1K chars), plus `input_cost_per_token` 1e-07.
  - `gemini-embedding-001`: 1.5e-07 per token, batch 1.2e-07.
  - Source: [LiteLLM JSON](https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json)
- Across all Gemini keys in the LiteLLM JSON, the only date-type fields are `deprecation_date` and `deprecation_source`. There are no storage or per-hour fields, so cache storage is not represented. — [LiteLLM JSON](https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json) (field scan, 2026-12-16)

### Inferences
- The LiteLLM JSON is a decent current-snapshot data source for Vertex Gemini 2.5 tokens, including the 200k tier and Vertex per-character embedding pricing. It has no history, so the dashboard must snapshot it with dates itself.
- tokencost adds nothing over the raw LiteLLM JSON for this use case and silently ignores tiers. Not recommended.
- `deprecation_date: 2026-10-20` on the Vertex gemini-2.5-pro/flash keys suggests these models are past or near retirement on Vertex. This is unverified against Google's model lifecycle page.

### Gaps
- Not verified against Google's model versions or lifecycle page: whether Gemini 2.5 Pro/Flash on Vertex were retired or rerouted on 2026-10-20. This is critical for the project.
- LiteLLM repo license (MIT for the non-enterprise part) was not re-checked this session.

## 3. OpenRouter and models.dev feeds; Google's own Vertex price list

### Takeaway
Neither feed is a reliable Vertex Gemini 2.5 source. On 2026-12-16, models.dev's `google-vertex` provider has no gemini-2.5-pro or gemini-2.5-flash entries. OpenRouter lists only gemini-2.5-flash-image, gemini-2.5-flash-lite and gemini-2.5-pro-preview, at its own resale prices with no dates or history. Google's Vertex pricing page is the authoritative source. It confirms current Vertex 2.5 rates, the 200k rule, cache storage per token-hour, and per-character embedding pricing.

### Cited Findings
- models.dev `api.json`:
  - The `google-vertex` provider (doc URL cloud.google.com/vertex-ai/generative-ai/docs/models) contains gemini-2.5-flash-image and the 2.5 TTS models, Gemini 3.x and 4.x, and gemini-embedding-001 (input 0.15, last_updated 2025-07-14). It has no gemini-2.5-pro, gemini-2.5-flash or text-embedding-005.
  - The `google` provider lists gemini-2.5-pro at input 0.75 / output 3.75 / cache_read 0.075, which matches Gemini API post-2026-12-01 pricing, with `last_updated` 2025-06-17. So `last_updated` is not a reliable price date.
  - The cost schema has input, output, cache_read and cache_write fields. No >200k tier appeared in these entries.
  - Source: [models.dev/api.json](https://models.dev/api.json)
- OpenRouter `/api/v1/models`:
  - Gemini 2.5 ids present: `google/gemini-2.5-flash-image` (prompt 3e-07, completion 2.5e-06, cache read 3e-08), `google/gemini-2.5-flash-lite`, `google/gemini-2.5-pro-preview` (1.25e-06 / 1e-05 / 1.25e-07).
  - There are no `google/gemini-2.5-pro` or `google/gemini-2.5-flash` ids.
  - The pricing keys sampled were prompt, completion and request. No date or tier fields.
  - Source: [openrouter.ai/api/v1/models](https://openrouter.ai/api/v1/models)
- Google Vertex pricing page (now titled "Gemini platform pricing"; links reference a "Gemini Enterprise Agent Platform" rename):
  - Gemini 2.5 Pro: input $1.25 (≤200K) / $2.50 (>200K); cached $0.125 / $0.25; output $10 / $15 per 1M.
  - Gemini 2.5 Flash: input $0.30 (audio $1.00); cached $0.03; output $2.50.
  - Priority is 1.8x (Pro $2.25 / $18). Flex/Batch is 50%.
  - "If a request's input exceeds 200K tokens, all input and output tokens are charged at long-context rates."
  - Context cache storage: 2.5 Pro $0.0000045 per token-hour (≈$4.50/1M tok/hr); 2.5 Flash $0.000001 per token-hour (≈$1.00/1M tok/hr).
  - Embeddings: Gemini Embedding $0.00015/1K tokens (batch $0.00012). Non-Gemini text embeddings $0.000025/1K characters (batch $0.00002). The rows are not named by model ID.
  - No Gemini 2.5 price changes are announced. Other dated changes are listed, e.g. Gemini 3.6–3.8 Flash introductory pricing through 2026-12-31.
  - Source: [cloud.google.com/vertex-ai/generative-ai/pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)

### Inferences
- For Vertex, the price-list sources rank as follows: Google's page or Catalog API (authoritative), then the LiteLLM JSON (good Vertex-specific keys), then genai-prices (good engine but Gemini API-biased data). models.dev and OpenRouter are not suitable.

### Gaps
- The rest of the Vertex pricing page (76k characters) was not read. The 2.5 Flash audio >200K value ($0.30 vs $1.00) looks inconsistent on Google's own page.

## 4. Cloud Billing Catalog API: Gemini 2.5 SKUs, price history, authentication, quotas

### Takeaway
Google provides an official, machine-readable price list in two versions:
- The GA v1 `services.skus.list` supports `startTime`/`endTime` ranges for past pricing versions. Ranges are limited to one calendar month in America/Los_Angeles time, and future times are not allowed. The latest pricing is "up to 12 hours old". It needs OAuth scopes.
- The newer Pricing API (v2beta skus, v1beta prices) is Pre-GA. It uses an API key for public prices and IAM for account or contract prices. Its docs do not show a history parameter.

That Gemini 2.5 SKUs (including cache storage and embeddings) are present is unverified because no SKU listing was fetched.

### Cited Findings
- v1 `services.skus.list` parameters:
  - `startTime`/`endTime` are an inclusive/exclusive range "for pricing versions". "Future timestamps are not allowed". The range must fall within one calendar month in America/Los_Angeles time. If omitted, the latest pricing is returned, "up to 12 hours old at most".
  - `currencyCode` is converted at the rate as of startTime; defaults to USD. `pageSize` defaults to 5000.
  - Scopes: cloud-platform, cloud-billing, or cloud-billing.readonly.
  - Source: [services.skus/list](https://docs.cloud.google.com/billing/docs/reference/rest/v1/services.skus/list)
- Pricing API how-to:
  - Endpoints: `GET /v2beta/services`, `GET /v2beta/skus`, `GET /v1beta/skus/SKU_ID/prices`, and account-specific `/v1beta/billingAccounts/{id}/skus/{sku}/price(s)` returning `contractPrice` and `effectiveDiscountPercent`.
  - Public calls: "you must create an API key". Account calls need `billing.billingAccountPrice.get`.
  - Pre-GA warning. The page does not document historical pricing or quotas.
  - Source: [get-pricing-information-api](https://docs.cloud.google.com/billing/docs/how-to/get-pricing-information-api)
- Billing export also offers a "Pricing data" table with account pricing (services, SKUs, units). It is "not added retroactively". — [export-data-bigquery](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery)

### Inferences
- A dashboard can build its own dated price table by polling the v1 Catalog API daily. It can also backfill per month with startTime/endTime. This gives automatic, dated, Google-authoritative prices. Mapping SKUs to token types is done by matching SKU descriptions and is fragile.
- Account endpoints matter if the client has negotiated discounts. List prices would then overstate cost.

### Gaps
- Not verified: the actual Vertex AI service ID and SKU descriptions for Gemini 2.5 Pro/Flash input, output, >200k, cached input, cache storage, and text-embedding characters. This needs an authenticated call.
- Catalog API quota numbers were not found.

## 5. Billing export to BigQuery: latency, granularity, labels, cache storage, privacy

### Takeaway
Billing export is the only Google source of actual billed cost, including discounts and credits. Vertex AI request labels on `generateContent` and `streamGenerateContent` are forwarded to Cloud Billing on PayGo only (Provisioned Throughput silently ignores them). This allows cost per label value, e.g. per user or employee ID. But:
- Data is hourly aggregates, not per-request rows, and typically arrives within a day (sometimes more than 24h).
- Vertex AI is not listed among detailed-export resource-level services.
- Each label key can have at most 1000 unique values over the billing account's life. Beyond that the key "might be dropped without notice", which caps per-employee labelling at about 1000 employees for all time.
- `CachedContent` has no labels field, so cache storage charges cannot be labelled per user.

### Cited Findings
- Vertex labels:
  - Supported methods are `generateContent`, `streamGenerateContent`, `predictLongRunning`, `interactions.create` (Google models), and `rawPredict`/`streamRawPredict` (partner). Cached contents and embeddings are not mentioned.
  - "Information about labels is forwarded to the logging and billing system that lets you break down your usage and billed charges by label."
  - Labels go to billing only on PayGo: "Requests using the Provisioned Throughput consumption option silently ignore labels sent in the request."
  - Up to 64 labels per call (32 for partner models). Keys are 1–63 characters; values are up to 63 characters and may be empty. Allowed characters are lowercase letters, digits, underscores and dashes (international characters allowed). Keys must start with a lowercase letter or international character.
  - "Each label key can have up to 1000 unique values across all requests over the life of the associated billing account … The label key might be dropped without notice."
  - "Typically, your costs are available within a day, but can sometimes take more than 24 hours."
  - The google-genai SDK passes labels via `types.GenerateContentConfig(labels=...)`.
  - Source: [add-labels-to-api-calls](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls)
- The `CachedContent` REST resource fields are name, displayName, model, systemInstruction, contents, tools, toolConfig, create and update time, usageMetadata, encryptionSpec, and expireTime or ttl. There is no `labels` field. — [cachedContents reference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/projects.locations.cachedContents)
- Export types:
  - Standard export has labels, cost, usage and credits.
  - Detailed export adds "resource-level cost data".
  - Pricing export is separate.
  - Export runs "automatically throughout the day".
  - Multi-region (US/EU) datasets get retroactive data for the current and previous month (up to 5 days to complete). Regional datasets get no backfill.
  - Source: [export-data-bigquery](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery)
- Detailed schema:
  - "The usage and costs for all services is displayed with hourly granularity."
  - Has `labels`, `system_labels`, `resource.name` and `resource.global_name`, a `price` struct (list and effective price, tier start), and `export_time`.
  - The resource-level services list does not include Vertex AI. Vertex AI appears only in the reservation context.
  - Latency: "Typically … within a day … sometimes more than 24 hours". Some charges can post "5 to 15 minutes after usage".
  - Source: [detailed-usage schema](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery-tables/detailed-usage)

### Inferences
- Per-employee attribution with labels (e.g. `user_id=<pseudonym>`) is technically possible, but only with these limits:
  - Hourly label totals, delayed about a day.
  - At most 1000 distinct values per key for the life of the billing account. A rotating or per-session ID would exhaust it quickly.
  - No coverage for cache storage, and probably none for embeddings (unverified).
- Privacy: label values are copied into Google's billing and logging systems and into the BigQuery export, readable by anyone with billing data access. Using raw employee IDs or emails is a personal-data flow. Pseudonymous or department-level labels are safer, and the uppercase and character restrictions rule out emails anyway.
- Labels are best used for reconciliation (app or feature or department level, a small set of values). Use them to calibrate a local per-request estimate (tokens × dated price), not as the primary per-employee source.

### Gaps
- Not verified: whether Vertex text embedding (`predict`/`embedContent`) requests accept labels that reach billing.
- Not verified: how explicit cache storage charges appear in export (SKU name, resource attribution).
- Not verified: whether request labels appear in the standard export `labels` column versus elsewhere. Google says "use labels to query billing data exports" but the schema mapping was not confirmed.

## 6. Is there any per-request exact cost from Google?

### Takeaway
No. The Vertex `GenerateContentResponse.usageMetadata` has token counts and `trafficType` but no cost, price or billing field. Billing export is aggregated hourly, so no Google source gives exact per-request cost. Per-request cost must be computed as tokens × dated price. It should account for the >200k rule (whole request at long-context rates), cached tokens, thinking tokens billed as output, `trafficType` (on-demand, priority, flex, provisioned), and separately accrued cache storage token-hours.

### Cited Findings
- `UsageMetadata` fields: promptTokenCount, candidatesTokenCount, totalTokenCount, toolUsePromptTokenCount, thoughtsTokenCount, cachedContentTokenCount, plus per-modality details and `trafficType` (`ON_DEMAND`, `ON_DEMAND_PRIORITY`, `ON_DEMAND_FLEX`, `PROVISIONED_THROUGHPUT`). The page has no cost or price field. The response also includes `modelVersion`, `createTime` and `responseId`. — [GenerateContentResponse reference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/GenerateContentResponse)
- `CachedContent.usageMetadata` has totalTokenCount and modality counts, which is what is needed to compute storage token-hours = tokens × TTL. — [cachedContents reference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/projects.locations.cachedContents)
- Billing export is hourly granularity; see section 5. — [detailed-usage schema](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery-tables/detailed-usage)

### Inferences
- Recommended architecture:
  - Compute per-request cost locally from usageMetadata and a dated price table. Source the table from the Google Catalog API (authoritative, dated) or the LiteLLM JSON, with genai-prices as the engine only if Vertex rows are overridden.
  - Allocate cache storage cost to whoever created the cache, from token count × lifetime.
  - Reconcile daily against BigQuery billing export, filtered by service, SKU and a low-cardinality label.
- Watch for model rerouting or retirement: `modelVersion` in responses should be stored and used for pricing, because LiteLLM marks the 2.5 models `deprecation_date: 2026-10-20` and genai-prices records Gemini API rerouting.

### Gaps
- Whether Vertex now reroutes retired 2.5 model IDs, and at what price. No Google source was confirmed this session.
