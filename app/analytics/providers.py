"""Provider-agnostic reading of LLM responses: token usage and the model that answered.

Every provider reports usage differently, and the model that actually served a
call can differ from the one requested: providers retire models and route
requests to a successor, aliases such as ``gemini-2.5-flash`` resolve to a
dated build, and OpenAI returns ``gpt-4o-2024-08-06`` for ``gpt-4o``. Cost must
follow the model that answered, so this module returns both.

Supported response shapes (raw SDK objects, dicts, or LangChain messages):

=====================  =====================================  ==========================
Provider               Responding model                        Usage
=====================  =====================================  ==========================
google-genai           ``response.model_version``              ``usage_metadata``
OpenAI chat/responses  ``response.model``                      ``usage``
Anthropic              ``response.model``                      ``usage``
AWS Bedrock Converse   (not returned: requested id is used)    ``usage`` (camelCase)
LangChain AIMessage    ``response_metadata.model_name`` etc.   ``usage_metadata``
=====================  =====================================  ==========================

Nothing here raises on an unknown shape: it returns empty usage and no model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .pricing.book import TokenUsage

GOOGLE = "google"  # Gemini Developer API (AI Studio) price list
# Vertex AI bills Gemini on its own price list and lifecycle, separate from the
# Gemini Developer API (e.g. the API's 1 Dec 2026 reroute pricing does not apply).
GOOGLE_VERTEX = "google_vertex"
OPENAI = "openai"
ANTHROPIC = "anthropic"
AWS_BEDROCK = "aws_bedrock"
AZURE_OPENAI = "azure_openai"
UNKNOWN = "unknown"

_BEDROCK_HINT_RE = re.compile(
    r"(^arn:aws:bedrock|^(us|eu|apac|global|us-gov|ca|jp|au)\.[a-z]|"
    r"^(anthropic|amazon|meta|mistral|cohere|ai21|deepseek|qwen|openai|writer)\.|:\d+$)",
    re.IGNORECASE,
)
_OPENAI_RE = re.compile(r"^(gpt-|o\d(-|$)|chatgpt|text-embedding|davinci|babbage|omni-)", re.IGNORECASE)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Attribute or mapping access, whichever the object supports."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _str(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


# Which Google platform a bare Gemini model name is billed on in this deployment.
# The app sets it at startup from its LLM settings (app.llm); "google" by default.
_default_google_provider = GOOGLE


def set_default_google_provider(provider: str) -> None:
    """Bill Gemini models whose platform is not recorded on ``provider``."""
    global _default_google_provider
    _default_google_provider = GOOGLE_VERTEX if provider == GOOGLE_VERTEX else GOOGLE


def default_google_provider() -> str:
    return _default_google_provider


def infer_provider(model: str | None) -> str:
    """Best guess at who bills for ``model`` from its name alone."""
    name = (model or "").strip().lower()
    if not name:
        return UNKNOWN
    if _BEDROCK_HINT_RE.search(name):
        return AWS_BEDROCK
    tail = name.rsplit("/", 1)[-1]
    if "gemini" in tail or "gemma" in tail or "publishers/google" in name:
        return _default_google_provider
    if tail.startswith("claude") or "publishers/anthropic" in name:
        return ANTHROPIC
    if _OPENAI_RE.search(tail):
        return OPENAI
    return UNKNOWN


@dataclass(frozen=True)
class ResponseInfo:
    usage: TokenUsage
    response_model: str | None
    # Normalized billing tier: standard | flex | priority | batch | offpeak |
    # provisioned (prepaid capacity, not billed per token) | None (not reported).
    service_tier: str | None = None


def _enum_value(value: Any) -> str:
    value = getattr(value, "value", value)
    return str(value).strip() if value is not None else ""


def normalize_service_tier(service_tier: Any = None, traffic_type: Any = None) -> str | None:
    """One tier name from a provider's service tier and/or Gemini traffic type."""
    traffic = _enum_value(traffic_type).upper()
    if "PROVISIONED" in traffic:
        return "provisioned"
    tier = _enum_value(service_tier).lower()
    if tier.startswith("servicetier."):
        tier = tier.split(".", 1)[1]
    if tier in {"default", "on_demand"}:
        tier = "standard"
    if tier and tier not in {"unspecified", "service_tier_unspecified", "auto", "none"}:
        return tier
    for marker, name in (("PRIORITY", "priority"), ("FLEX", "flex"), ("OFFPEAK", "offpeak"), ("ON_DEMAND", "standard")):
        if marker in traffic:
            return name
    return None


# --------------------------------------------------------------------------- usage readers


def usage_from_genai(meta: Any) -> TokenUsage:
    """google-genai ``usage_metadata``.

    The prompt count includes cached tokens. Thinking tokens and tool-use prompt
    tokens (input fed back from tool calls) are reported separately; tool-use
    tokens are billed as input.
    """
    if meta is None:
        return TokenUsage()
    prompt = _int(_get(meta, "prompt_token_count"))
    cached = min(prompt, _int(_get(meta, "cached_content_token_count")))
    tool_use = _int(_get(meta, "tool_use_prompt_token_count"))
    return TokenUsage(
        input_uncached=prompt - cached + tool_use,
        input_cached=cached,
        output_thinking=_int(_get(meta, "thoughts_token_count")),
        output_answer=_int(_get(meta, "candidates_token_count")),
    )


def usage_from_langchain(meta: Mapping[str, Any] | None) -> TokenUsage:
    """LangChain ``usage_metadata``: input includes cache reads/writes; output includes reasoning."""
    if not meta:
        return TokenUsage()
    input_total = _int(meta.get("input_tokens"))
    output_total = _int(meta.get("output_tokens"))
    in_details = meta.get("input_token_details") or {}
    out_details = meta.get("output_token_details") or {}
    cached = min(input_total, _int(in_details.get("cache_read")))
    written = min(input_total - cached, _int(in_details.get("cache_creation")))
    thinking = min(output_total, _int(out_details.get("reasoning")))
    return TokenUsage(
        input_uncached=input_total - cached - written,
        input_cached=cached,
        input_cache_write=written,
        output_thinking=thinking,
        output_answer=output_total - thinking,
    )


def usage_from_openai(usage: Any) -> TokenUsage:
    """OpenAI Chat Completions (prompt/completion) or Responses API (input/output)."""
    if usage is None:
        return TokenUsage()
    if _get(usage, "prompt_tokens") is not None:
        prompt = _int(_get(usage, "prompt_tokens"))
        completion = _int(_get(usage, "completion_tokens"))
        in_details = _get(usage, "prompt_tokens_details")
        out_details = _get(usage, "completion_tokens_details")
    else:
        prompt = _int(_get(usage, "input_tokens"))
        completion = _int(_get(usage, "output_tokens"))
        in_details = _get(usage, "input_tokens_details")
        out_details = _get(usage, "output_tokens_details")
    cached = min(prompt, _int(_get(in_details, "cached_tokens")))
    reasoning = min(completion, _int(_get(out_details, "reasoning_tokens")))
    return TokenUsage(
        input_uncached=prompt - cached,
        input_cached=cached,
        output_thinking=reasoning,
        output_answer=completion - reasoning,
    )


def usage_from_anthropic(usage: Any) -> TokenUsage:
    """Anthropic ``usage``: input_tokens excludes cache reads and cache writes."""
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_uncached=_int(_get(usage, "input_tokens")),
        input_cached=_int(_get(usage, "cache_read_input_tokens")),
        input_cache_write=_int(_get(usage, "cache_creation_input_tokens")),
        output_answer=_int(_get(usage, "output_tokens")),
    )


def usage_from_bedrock(usage: Any) -> TokenUsage:
    """Bedrock Converse ``usage``: inputTokens excludes cache reads and writes."""
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_uncached=_int(_get(usage, "inputTokens")),
        input_cached=_int(_get(usage, "cacheReadInputTokens")),
        input_cache_write=_int(_get(usage, "cacheWriteInputTokens")),
        output_answer=_int(_get(usage, "outputTokens")),
    )


# --------------------------------------------------------------------------- dispatch


def _langchain_model(metadata: Any) -> str | None:
    for key in ("model_name", "model", "model_id", "model_version"):
        value = _str(_get(metadata, key))
        if value:
            return value
    return None


def read_response(response: Any) -> ResponseInfo:
    """Usage and responding model from any supported response object. Never raises."""
    try:
        return _read_response(response)
    except Exception:
        return ResponseInfo(TokenUsage(), None)


def _read_response(response: Any) -> ResponseInfo:
    if response is None:
        return ResponseInfo(TokenUsage(), None)

    # LangChain AIMessage: usage_metadata is a dict, model in response_metadata.
    usage_metadata = _get(response, "usage_metadata")
    response_metadata = _get(response, "response_metadata")
    if isinstance(usage_metadata, Mapping) and ("input_tokens" in usage_metadata or "output_tokens" in usage_metadata):
        return ResponseInfo(
            usage_from_langchain(usage_metadata),
            _langchain_model(response_metadata),
            normalize_service_tier(_get(response_metadata, "service_tier"), _get(response_metadata, "traffic_type")),
        )

    # google-genai GenerateContentResponse.
    if usage_metadata is not None and _get(usage_metadata, "prompt_token_count") is not None:
        tier = normalize_service_tier(_get(usage_metadata, "service_tier"), _get(usage_metadata, "traffic_type"))
        return ResponseInfo(usage_from_genai(usage_metadata), _str(_get(response, "model_version")), tier)

    usage = _get(response, "usage")
    model = _str(_get(response, "model")) or _str(_get(response, "modelId"))
    tier = normalize_service_tier(_get(response, "service_tier") or _get(usage, "service_tier"))

    if usage is not None:
        # Bedrock Converse (camelCase keys).
        if _get(usage, "inputTokens") is not None or _get(usage, "outputTokens") is not None:
            return ResponseInfo(usage_from_bedrock(usage), model, tier)
        # Anthropic (cache_* fields, or a Message object).
        if (
            _get(usage, "cache_read_input_tokens") is not None
            or _get(usage, "cache_creation_input_tokens") is not None
            or _get(response, "type") == "message"
        ):
            return ResponseInfo(usage_from_anthropic(usage), model, tier)
        # OpenAI chat completions / responses.
        if _get(usage, "prompt_tokens") is not None or _get(usage, "input_tokens") is not None:
            return ResponseInfo(usage_from_openai(usage), model, tier)

    # Bare usage_metadata without input/output keys (empty LangChain message, etc.).
    if response_metadata is not None:
        return ResponseInfo(
            TokenUsage(),
            _langchain_model(response_metadata),
            normalize_service_tier(_get(response_metadata, "service_tier")),
        )
    return ResponseInfo(TokenUsage(), model, tier)
