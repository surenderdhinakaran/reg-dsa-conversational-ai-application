# Gemini 2.5 Pro / Flash / Flash-Lite lifecycle on Vertex AI vs Gemini API, and billing-export treatment of cache storage and embeddings (as of 2026-12-16)

Method note: pages were fetched through a tool that summarizes them. Quotes marked "verbatim" are the tool's exact-quote output. Google pages showed no "last updated" date. The cached Vertex release-notes page only went up to May 26, 2026, so later Vertex release notes may exist that I could not see.

## 1. What does Google's Vertex AI model versions / lifecycle page say?

### Takeaway
Vertex AI's model versions page gives a **retirement date of October 20, 2026** for `gemini-2.5-pro`, `gemini-2.5-flash` and `gemini-2.5-flash-lite`. That date is now past. The page lists replacements but says no extension. The Vertex release notes say an earlier change moved the date to October 16, 2026, which conflicts with the October 20 date on the lifecycle page.

### Cited Findings
- The Vertex model-versions table "Models available for at least 12 months" has these rows — [Vertex AI model versions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions) (redirected from cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions):
  - `gemini-2.5-pro`: released June 17, 2025. Retires **October 20, 2026**. Replacement: `gemini-3.8-flash` or `gemini-3.5-flash`.
  - `gemini-2.5-flash`: released June 17, 2025. Retires **October 20, 2026**. Replacement: `gemini-3.8-flash` or `gemini-3.5-flash-lite`.
  - `gemini-2.5-flash-lite`: released July 22, 2025. Retires **October 20, 2026**. Replacement: `gemini-3.8-flash`, `gemini-3.5-flash-lite`, or Gemma 4.
- The page has no `-001` builds for any of the three 2.5 models. The stable IDs have no suffix — [Vertex AI model versions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions)
- Verbatim policy text: "While retirement timelines may be extended, they won't be moved to an earlier date than what is listed." — [Vertex AI model versions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions)
- The Vertex release note dated **April 02, 2026**, titled "Gemini 2.5 model retirement dates updated", says verbatim: "The retirement dates for Gemini 2.5 Pro, Gemini 2.5 Flash-Lite, and Gemini 2.5 Flash have been updated to October 16, 2026." — [Vertex AI release notes](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/release-notes). This conflicts with the October 20, 2026 date on the lifecycle page.
- Third-party trackers agree that Vertex uses October 20 rather than October 16. Examples are "Gemini 2.5 Shutdown: Oct 20 on Vertex, Not Oct 16" — [tokencost.app](https://tokencost.app/blog/gemini-2-5-shutdown-october-20-migration-cost), and "Google Cloud (Vertex AI) only: Gemini 2.5 Pro, 2.5 Flash and 2.5 Flash-Lite retire 2026-10-20 (Gemini API unaffected)" — [ModelCanary](https://modelcanary.com/event/985). Another example is [developersdigest.tech](https://www.developersdigest.tech/blog/vertex-ai-shutdowns-october-2026), published Oct 18, 2026.
- An older blog post reports the move to October 16 as an extension: "Google Extends Gemini 2.5 Retirement on Vertex AI to October 2026" — [simoncarter.ai](http://simoncarter.ai/posts/google-extends-gemini-2-5-retirement-on-vertex-ai-to-october-2026/)
- An open-source project changed its code because of this date: "fix(models): retire Vertex Gemini 2.5 (2026-10-20); pinned chats move to Gemini 3.8 Flash" — [reliant-labs PR #724](https://github.com/reliant-labs/reliant/pull/724)
- The 2.5 models still appear in the "available" table, not the "retired models" table, even though the retirement date has passed — [Vertex AI model versions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions)
- Vertex is now also called "Gemini Enterprise Agent Platform (formerly Vertex AI)" — [agentdeals.dev](https://agentdeals.dev/shutdowns/google-gemini-api-2026-10-20-gemini-2-5-pro-2-5-flash-and-2-5-flash-lite-on-gemini-enterprise-agent-platform-formerly-vertex-ai)

### Inferences
- October 20, 2026 is the most likely effective Vertex retirement date, because it is the current lifecycle page value. The April release note's October 16 looks superseded, which fits the "may be extended, not moved earlier" policy. I found no Google release note announcing the change from October 16 to October 20.
- LiteLLM's `deprecation_date: 2026-10-20` matches the Vertex lifecycle page.
- Google gave no further extension past October 20 on any source I found.

### Gaps
- I could not see a Google release note dated after May 26, 2026 that confirms the retirement actually happened or announces an extension. The cached release-notes page ended at May 26, 2026.
- The page gives no time of day or time zone for retirement ([developersdigest.tech](https://www.developersdigest.tech/blog/vertex-ai-shutdowns-october-2026)).

## 2. If retired, what happens to requests? (error vs reroute, modelVersion, billing SKU)

### Takeaway
**Vertex AI documents no automatic reroute for Gemini 2.5.** After October 20, 2026, calls to these model IDs are expected to fail, but no Google source confirms the HTTP status code. The **Gemini API (AI Studio) behaves differently**: since December 1, 2026 it silently reroutes `gemini-2.5-pro` and `gemini-2.5-flash` to newer models and bills them at the newer models' rates.

### Cited Findings
- The Vertex lifecycle page does not say what happens to requests sent to a retired model. It gives no error code and mentions no aliases or automatic upgrades. Its only guidance is that the quickest fix for "errors caused by models reaching their retirement dates" is to point the application to the recommended upgrade — [Vertex AI model versions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions)
- One secondary source says "No automatic redirect is documented" for Vertex Gemini 2.5, and that the lifecycle page "does not spell out the failure mode for Gemini models". It contrasts this with the rule for open MaaS models: "API requests calling a retired model ID will fail." — [developersdigest.tech, Oct 18 2026](https://www.developersdigest.tech/blog/vertex-ai-shutdowns-october-2026)
- An aggregator says calls targeting gemini-2.5-flash on Vertex have failed since Oct 20, 2026 — [manifest.build](https://manifest.build/models/vertex-ai/gemini-2.5-flash/) (secondary source, not verified with a live test)
- Gemini API (not Vertex), changelog entry **Nov 2, 2026**, verbatim: "Effective December 1, 2026, all API requests to `gemini-2.5-pro` will automatically route to" [gemini-3.8-flash], billed at Gemini 3.8 Flash rates. A matching entry for `gemini-2.5-flash` routes it to gemini-3.5-flash-lite at Gemini 3.5 Flash-Lite rates — [Gemini API changelog](https://aistudio.google.com/docs/changelog) (redirected from ai.google.dev/gemini-api/docs/changelog)
- The Gemini API deprecations page says verbatim: "`gemini-2.5-pro` is deprecated and is no longer available to select in Google AI Studio." and "API requests to `gemini-2.5-pro` automatically route to the replacement model," "at Gemini 3.8 Flash rates". Its table says: "Effective December 1, 2026, the endpoint automatically routes API requests to `gemini-3.8-flash`." For `gemini-2.5-flash` the replacement is `gemini-3.5-flash-lite` "at Gemini 3.5 Flash-Lite rates" — [Gemini API deprecations](https://aistudio.google.com/docs/deprecations)
- The Gemini API page says verbatim: "`gemini-2.5-flash-lite` is not deprecated and remains available through the API until further notice." and "Access to `gemini-2.5-flash-lite` requires prior Gemini 2.5 model usage." — [Gemini API deprecations](https://aistudio.google.com/docs/deprecations)
- The Gemini API deprecations table gives shutdown dates of December 1, 2026 for `gemini-2.5-pro` and `gemini-2.5-flash`, and "No shutdown date announced" for `gemini-2.5-flash-lite` — [Gemini API deprecations](https://aistudio.google.com/docs/deprecations)
- After a reroute, "Nothing errors. A different model answers." — [zeroic.in, updated Dec 4 2026](https://zeroic.in/blog/gemini-2-5-flash-deprecation)
- Vertex pricing says: "Charges apply only to requests returning HTTP 200." — [Vertex/Gemini platform pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)

### Inferences
- If the chatbot calls Vertex with `gemini-2.5-*`, expect errors after Oct 20, 2026, most likely 404 NOT_FOUND (unverified), and no charges for failed calls. Model IDs should be migrated explicitly.
- If the chatbot calls the Gemini API with `gemini-2.5-pro` or `gemini-2.5-flash`, requests succeed but are served and billed as gemini-3.8-flash or gemini-3.5-flash-lite. A cost tracker that prices by the *requested* model will be wrong: it will overcharge for 2.5-pro (2.5-pro list price $1.25/$10 vs 3.8-flash intro $0.75/$3.75). It should price by the *responded* model (`modelVersion`) or by the routing table.

### Gaps
- No Google source says what `modelVersion` a rerouted Gemini API response reports, i.e. whether it is `gemini-3.8-flash` or still echoes `gemini-2.5-pro`. This needs an empirical test.
- No Google source gives the exact HTTP error for retired Vertex Gemini models.
- I found no Google statement on whether Vertex billing exports would show old or new SKUs after a reroute. This does not apply to Vertex because Vertex does not reroute. For the Gemini API, the documentation only says "at ... rates".

## 3. What is the Gemini API 2.5 Pro "rerouting" from 2026-12-01, and does it affect Vertex?

### Takeaway
It is a Gemini API (AI Studio) only change. Google announced it on Nov 2, 2026 and it took effect Dec 1, 2026. Requests to `gemini-2.5-pro` go to `gemini-3.8-flash`, and requests to `gemini-2.5-flash` go to `gemini-3.5-flash-lite`, each billed at the destination model's rates. Google's pages give no sign that it applies to Vertex AI, which retired these models instead on Oct 20, 2026.

### Cited Findings
- The Gemini API deprecations page describes itself as covering "stable (GA) ... and preview models and for managed agents in the Gemini API" and does not mention Vertex AI — [Gemini API deprecations](https://aistudio.google.com/docs/deprecations)
- No Gemini API changelog entry from October to December 2026 mentions Vertex — [Gemini API changelog](https://aistudio.google.com/docs/changelog)
- The Dec 1 reroute notices are "not your schedule" for Vertex users — [zeroic.in](https://zeroic.in/blog/gemini-2-5-flash-deprecation)
- ModelCanary describes the Vertex retirement as "(Gemini API unaffected)" — [ModelCanary](https://modelcanary.com/event/985)
- Conflict: an Oct 18, 2026 article says the Gemini API page then showed "No shutdown date announced" for these models — [developersdigest.tech](https://www.developersdigest.tech/blog/vertex-ai-shutdowns-october-2026). The Nov 2 changelog later added the Dec 1 date, so this is a timeline change rather than a true contradiction.

### Inferences
- genai-prices' "rerouting" price change from 2026-12-01 corresponds to this Gemini API change. It should be scoped to the Gemini API (google-gla) provider only, not to Vertex (google-vertex).

### Gaps
- None material.

## 4. What are the recommended replacements and their Vertex prices?

### Takeaway
Vertex recommends `gemini-3.8-flash` (all three models), `gemini-3.5-flash` (Pro), `gemini-3.5-flash-lite` (Flash, Flash-Lite) and Gemma 4 (Flash-Lite). On global endpoints, gemini-3.8-flash has intro pricing of $0.75 input / $0.075 cached / $3.75 output per 1M tokens through Dec 31, 2026, and doubles to $1.50 / $0.15 / $7.50 from Jan 1, 2027. Cache storage is about $1.00 per 1M tokens per hour for every replacement model.

### Cited Findings (Vertex / "Gemini platform pricing", USD per 1M tokens, standard tier) — [Vertex pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)
| Model | Input | Cached input | Output | Cache storage |
|---|---|---|---|---|
| gemini-3.8-flash (global) | $0.75 intro through Dec 31, 2026; $1.50 from Jan 1, 2027 | $0.075 intro; $0.15 | $3.75 intro; $7.50 | $0.000001/token-hr (~$1.00 per 1M tokens per hour) |
| gemini-3.5-flash (global) | $1.50 | $0.15 | $9.00 | ~$1.00 per 1M tokens per hour |
| gemini-3.5-flash-lite (global) | $0.30 | $0.03 | $2.50 | ~$1.00 per 1M tokens per hour |
| gemini-2.5-pro (≤200K / >200K) | $1.25 / $2.50 | $0.125 / $0.25 | $10.00 / $15.00 | $0.0000045/token-hr (~$4.50 per 1M tokens per hour) |
| gemini-2.5-flash | $0.30 text, $1.00 audio | $0.03 text, $0.10 audio | $2.50 | ~$1.00 per 1M tokens per hour |
| gemini-2.5-flash-lite | $0.10 text, $0.30 audio | $0.01 text, $0.03 audio | $0.40 | ~$1.00 per 1M tokens per hour |

- Prices on **non-global (regional) endpoints** are 10% higher. gemini-3.8-flash costs $0.825 / $0.0825 / $4.125 during the intro period and $1.65 / $0.165 / $8.25 from 2027. gemini-3.5-flash costs $1.65 / $0.165 / $9.90, and gemini-3.5-flash-lite costs $0.33 / $0.033 / $2.75. "Starting July 1, 2026, non-global endpoints use the non-global price for GA Gemini 3+ models." — [Vertex pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)
- Other tiers: gemini-3.5-flash Priority costs $2.70 / $0.27 / $16.20. Flex/Batch (global) costs $0.75 / $0.075 / $4.50 for 3.5-flash and $0.15 / $0.015 / $1.25 for 3.5-flash-lite — [Vertex pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)
- For the 2.5 models, "Requests over 200K tokens are billed at long-context rates for all tokens". The 3.x models listed have flat pricing across the 200K tier — [Vertex pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)
- Gemini API rates for rerouted traffic: 3.5-flash-lite costs $0.30 in / $2.50 out. 3.8-flash costs $0.75 / $3.75 through Dec 31, 2026 and $1.50 / $7.50 from Jan 1, 2027 — [zeroic.in](https://zeroic.in/blog/gemini-2-5-flash-deprecation), citing Gemini API pricing
- The next Vertex retirements are reportedly gemini-3.6-flash and gemini-3.7-flash on January 28, 2027 — [manifest.build / search summary](https://manifest.build/models/vertex-ai/gemini-2.5-flash/) (unverified against Google's page)

### Inferences
- The 3.8-flash price doubles on 2027-01-01. Any price registry needs a dated price change for that day.
- Moving 2.5-flash to 3.5-flash-lite keeps text input/cached/output prices the same ($0.30 / $0.03 / $2.50).

### Gaps
- Cache storage for 3.x models was converted from token-hour figures by the fetch tool. I did not see the exact per-token-hour value for each 3.5 model. Gemma 4 prices were not gathered.

## 5. Billing export: SKU descriptions for context cache storage and embeddings; do labels apply?

### Takeaway
I could not get the exact current SKU description strings from public pages. The SKU group page renders nothing useful without sign-in. The labels documentation lists only generation-style methods (`generateContent`, `streamGenerateContent`, etc.) and pay-as-you-go traffic. It does not mention context cache creation/storage or embeddings, so labels should **not be assumed** to appear on cache storage or embedding billing rows (unverified).

### Cited Findings
- The Billing export field `sku.description` is "a description of the resource type used by the service" (e.g. "Standard Storage US"). `service.description` names the service, and `labels.key`/`labels.value` hold resource labels — [Billing standard export schema](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery-tables/standard-usage)
- The SKU catalog has separate caching SKUs and caching *storage* SKUs per model. Example descriptions: "Gemini 2.0 Flash Input Text Caching Storage" and "Gemini 2.0 Flash Input Video Caching" (added February 15, 2025) — search-result summary of [cloud.google.com/skus](https://cloud.google.com/skus/sku-groups/gen-ai). The page body did not render in fetch, so this is unverified.
- Forum advice: explicit cache creation is billed as input tokens, and storage is billed separately over time. Search the SKU catalog for "cache storage" / "caching storage" to find exact names — [Google AI forum](https://discuss.ai.google.dev/t/gemini-explicit-context-cache-creation-billing/172194) (unofficial)
- Methods that support request labels: `generateContent`, `streamGenerateContent`, `predictLongRunning` (Veo), `interactions.create`, `rawPredict`, `streamRawPredict`. Verbatim: "Labels are only forwarded to Cloud Billing when the request uses the" PayGo consumption option. "Requests using the Provisioned Throughput consumption option silently ignore labels sent in the request." "Header labels never reach Cloud Billing." — [Vertex custom metadata labels](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls)
- The labels page does not mention `cachedContents`, embeddings or batch — [Vertex custom metadata labels](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls)
- The context cache creation page does not mention labels or storage billing. It says: "The cached content is stored in the region where you make the request to create the cache." and "The default expiration time of a context cache is 60 minutes after it's created." — [Vertex context cache create](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-create)
- Embedding prices: Gemini Embedding costs $0.00015 per 1K tokens online ($0.15 per 1M) and $0.12 per 1M in batch, with free output. Non-Gemini text embeddings cost $0.000025 per 1K characters online ($0.025 per 1M characters). The page does not name `gemini-embedding-001` or `text-embedding-005` explicitly — [Vertex pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing)

### Inferences
- Cache storage charges accrue per token-hour, independent of any request. For reconciliation, they will probably appear as unlabeled "... Caching Storage" SKU rows under the Vertex AI service. A per-request cost tracker therefore cannot attribute them through labels and needs its own cache-lifetime accounting.
- The non-Gemini text-embedding SKUs are priced per character, not per token. A token-based tracker will mis-price them unless it converts.

### Gaps
- I did not obtain the exact SKU description strings for Gemini 2.5 / 3.x cache storage or for embeddings. The SKU catalog requires an interactive or signed-in view; running `gcloud billing` SKU listing or querying a real billing export would confirm them.
- Google does not document whether `labels` set on a `cachedContents` resource propagate to the storage SKU rows in the billing export.
- Google does not document whether embedding (`predict`/`embedContent`) calls carry labels to billing.
