# LLM Usage & Cost Tracking

How the usage dashboard API (`/api/chatbot/analytics/...`) records tokens, models
and cost for every LLM call, for any provider (Google Gemini, OpenAI, Anthropic,
AWS Bedrock, …), and keeps working when the model changes.

## The rule

> **Cost is computed on the model that answered, at the price in effect when the call was made.**

Every call stores three model names:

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

Code: `app/analytics/providers.py`.

## Data model (SQLite, `CHAT_HISTORY_DB`)

```
chatbot_turn_analytics      1 row per question        total_cost_usd = Σ steps
  └─ chatbot_step_analytics 1 row per pipeline step   cost_usd       = Σ calls
       └─ chatbot_llm_call_analytics  1 row per LLM request  ← source of truth for cost
            call_id, step_id, turn_id, provider,
            requested_model, response_model, billed_model, rerouted,
            status, latency, tokens (uncached / cached / cache-write / thinking / answer),
            cost_usd + breakdown (input / cached / cache-write / output),
            priced, price_id, price_source, rates applied (USD per 1M)

llm_model_prices    insert-only price versions (model, provider, source, effective_from, rates…)
llm_model_aliases   alias → model (bill a new model id at an existing price)
```

* Every call row carries the exact rates used, so any cost on the dashboard can
  be explained and audited later.
* On first start after upgrade the call table is **backfilled** from existing
  step history, and calls stored at $0 because no price was known are
  **repriced automatically** from the seed prices.

## Prices

Three sources, highest precedence first:

1. **manual** — added by an admin through the API.
2. **catalog** — Google Cloud Billing Catalog (`PRICING_CATALOG_ENABLED=1`, needs Billing API access). Optional.
3. **seed** — `app/analytics/default_model_prices.json`, inserted once at startup.

For a call made at time *T*: among versions with `effective_from ≤ T`, the
highest-precedence source wins, then the latest `effective_from`. A new price
therefore never changes the cost of earlier calls.

Model names are matched exactly, then via aliases, then with version
decorations stripped (`-001`, `-2024-08-06`, `@20240620`, Bedrock
`us.anthropic.…-v1:0`). Sibling models (`gemini-2.5-flash-lite` vs
`gemini-2.5-flash`) never match each other — nothing is guessed.

Every worker reloads the registry every `PRICING_RELOAD_SECONDS` (default 60),
so a price added on one worker applies everywhere without a restart.

> The seed numbers are public list prices. Verify them against your contract /
> region and add a manual price where they differ.

## When a model has no price

Chat is never affected. The call is stored with its tokens and `priced = 0`
(cost $0), and the dashboard lists it under *unpriced models*. As soon as a
price (or alias) exists, every worker reprices those calls with the price in
effect at their call time, and step and turn totals are updated.

## API

All routes need a valid chatbot JWT. Write routes also need the caller's email
in `ANALYTICS_ADMIN_EMAILS` (403 otherwise; disabled when empty).

| Method & path | Purpose |
|---|---|
| `GET  /analytics/filters` | now also returns `providers` |
| `GET  /analytics/cost/*` | all accept `provider=` in addition to `model=` (billed model) |
| `GET  /analytics/cost/model-routing` | **new**: requested → answering model, calls, tokens, cost, current price, reroute insight |
| `GET  /analytics/cost/model-mix` | rows now include `provider`, `requested_models`, `unpriced_calls`, `tokens_in/out`, `current_price` |
| `GET  /analytics/conversations/{turn_id}` | each step now lists its `calls` with models, tokens, cost breakdown and rates |
| `GET  /analytics/pricing/status` | adds `unpriced_calls`, `unpriced_models`, `aliases`, price `source` / `effective_from` |
| `GET  /analytics/pricing/models` | every priced model (current rate, versions, usage) + unpriced models |
| `GET  /analytics/pricing/models/{model}/history` | all price versions of a model |
| `POST /analytics/pricing/models` | *admin*: add a price version (reprices waiting calls) |
| `PUT  /analytics/pricing/aliases/{alias}` | *admin*: bill `alias` at `model`'s price |
| `DELETE /analytics/pricing/aliases/{alias}` | *admin* |
| `POST /analytics/pricing/reprice` | *admin*: price waiting calls now; `force=true` + model/date range recomputes priced calls (price correction) |

All existing response fields are unchanged; new fields are additive.

## Runbook

**Switching models** (e.g. `GEMINI_FAST_MODEL=gemini-3-flash-preview`, or moving to OpenAI / Bedrock):
change the config and redeploy. If the new model is not in the seed file, it
shows up under `GET /analytics/pricing/status → unpriced_models`; add its price:

```bash
curl -X POST "$API/api/chatbot/analytics/pricing/models" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"gemini-3-flash-preview","provider":"google","input_per_million":0.5,"cached_input_per_million":0.05,"output_per_million":3.0,"effective_from":"2026-12-01"}'
```

**Provider rerouted a retired model**: nothing to do if the successor has a
price. Otherwise add one (above), or alias it to an equally-priced model:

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
