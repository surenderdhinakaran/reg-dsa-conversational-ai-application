from __future__ import annotations

from types import SimpleNamespace
import hashlib
import json
import logging
import os
import threading
import time

from google import genai
from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from .analytics.tracker import build_usage_callback, record_llm_failure, record_llm_response
from .analytics.providers import GOOGLE, GOOGLE_VERTEX, set_default_google_provider
from .config import Settings


logger = logging.getLogger(__name__)

RESOURCE_EXHAUSTED_RETRY_DELAY_S = 1.5


def _is_resource_exhausted(exc: Exception) -> bool:
    text = str(exc).upper()
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def _is_cache_missing(exc: Exception) -> bool:
    """True when a cache handle we hold is no longer valid on the backend."""
    text = str(exc).upper()
    return "CACHEDCONTENT" in text.replace("_", "") or "NOT_FOUND" in text or "404" in text


class DirectGenAIChat:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        project: str | None,
        location: str | None,
        temperature: float,
        request_timeout_s: int,
        retry_attempts: int,
        thinking_budget: int | None = None,
        cache_enabled: bool = False,
        cache_ttl_seconds: int = 3600,
        cache_min_chars: int = 16384,
    ) -> None:
        http_options = types.HttpOptions(
            timeout=request_timeout_s * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._client = genai.Client(
            vertexai=True,
            api_key=api_key or None,
            project=project or None,
            location=location or None,
            http_options=http_options,
        )
        self._model = model
        self._temperature = temperature
        # None -> leave the model's default (dynamic) thinking untouched.
        self._thinking_budget = thinking_budget
        self._cache_enabled = cache_enabled
        self._cache_ttl_seconds = max(60, cache_ttl_seconds)
        self._cache_min_chars = cache_min_chars
        # digest -> (cache_name, expires_at). Keyed by content, so editing a prompt
        # creates a new cache instead of silently serving the old text.
        self._cache_registry: dict[str, tuple[str, float]] = {}
        # Digests the backend refused, so creation is attempted once, not per request.
        self._cache_rejected: set[str] = set()
        self._cache_lock = threading.Lock()

    def _cached_content_name(self, system_instruction: str | None) -> str | None:
        """Get-or-create a context cache for this static system instruction.

        Returns None when caching is off, the content is too small to be worth
        caching, or the backend refuses - callers then send the instruction inline
        exactly as before, so this can never break a request.
        """
        if not self._cache_enabled or not system_instruction:
            return None
        if len(system_instruction) < self._cache_min_chars:
            return None
        # Cache key only, not a password/security hash.
        digest = hashlib.sha256(system_instruction.encode("utf-8"), usedforsecurity=False).hexdigest()
        now = time.time()
        with self._cache_lock:
            if digest in self._cache_rejected:
                return None
            entry = self._cache_registry.get(digest)
            # Refresh slightly early so a request never races the expiry.
            if entry and entry[1] - 30 > now:
                return entry[0]
            try:
                cache = self._client.caches.create(
                    model=self._model,
                    config=types.CreateCachedContentConfig(
                        system_instruction=system_instruction,
                        ttl=f"{self._cache_ttl_seconds}s",
                        display_name=f"text2sql-{digest[:12]}",
                    ),
                )
            except Exception as exc:
                self._cache_rejected.add(digest)
                logger.warning(
                    "Context cache unavailable (falling back to inline): model=%s chars=%d err=%s",
                    self._model,
                    len(system_instruction),
                    str(exc)[:200],
                )
                return None
            name = getattr(cache, "name", None)
            if not name:
                self._cache_rejected.add(digest)
                return None
            usage = getattr(cache, "usage_metadata", None)
            logger.info(
                "Context cache created: model=%s name=%s chars=%d tokens=%s ttl=%ds",
                self._model,
                name,
                len(system_instruction),
                getattr(usage, "total_token_count", "?"),
                self._cache_ttl_seconds,
            )
            self._cache_registry[digest] = (name, now + self._cache_ttl_seconds)
            return name

    def _forget_cache(self, name: str) -> None:
        with self._cache_lock:
            for digest, (cached, _) in list(self._cache_registry.items()):
                if cached == name:
                    del self._cache_registry[digest]

    @staticmethod
    def _coerce_content(value: object) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=True)
        except Exception:
            return str(value)

    @staticmethod
    def _preview(value: str | None, limit: int = 240) -> str:
        if not value:
            return ""
        if len(value) <= limit:
            return value.replace("\n", "\\n")
        return value[: limit - 3].replace("\n", "\\n") + "..."

    def _build_prompt(self, messages: list) -> tuple[str | None, list[str]]:
        system_parts: list[str] = []
        contents: list[str] = []
        for msg in messages:
            role = getattr(msg, "type", None) or getattr(msg, "role", None)
            role = role.lower() if isinstance(role, str) else msg.__class__.__name__.lower()
            content = getattr(msg, "content", msg)
            text = self._coerce_content(content)
            if role.startswith("system"):
                system_parts.append(text)
            elif role in {"human", "user", "humanmessage"}:
                contents.append(text)
            elif role in {"ai", "assistant", "aimessage"}:
                contents.append(f"Assistant: {text}")
            else:
                contents.append(text)
        system_instruction = "\n".join(system_parts) if system_parts else None
        if not contents:
            contents = [""]
        return system_instruction, contents

    def invoke(self, messages: list, generation_overrides: dict[str, object] | None = None) -> SimpleNamespace:
        system_instruction, contents = self._build_prompt(messages)
        config_kwargs: dict[str, object] = {"temperature": self._temperature}
        cached_name = self._cached_content_name(system_instruction)
        if cached_name:
            # The instruction lives in the cache; sending it inline as well would
            # duplicate the tokens and defeat the point.
            config_kwargs["cached_content"] = cached_name
        else:
            config_kwargs["system_instruction"] = system_instruction
        logger.info(
            "LLM request (direct): model=%s system=%s messages=%d cached=%s",
            self._model,
            bool(system_instruction),
            len(contents),
            cached_name or "no",
        )
        if generation_overrides:
            for key in ("temperature", "top_p", "top_k", "seed"):
                value = generation_overrides.get(key)
                if value is not None:
                    config_kwargs[key] = value
        if self._thinking_budget is not None:
            # thinking_budget=0 disables thinking on Gemini 2.5 Flash, cutting
            # 10-30s of latency for structured tasks (intent, SQL, follow-ups).
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self._thinking_budget,
                include_thoughts=False,
            )
        config = types.GenerateContentConfig(**config_kwargs)
        call_started = time.perf_counter()
        try:
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if cached_name and _is_cache_missing(exc):
                    # Cache expired or was deleted underneath us: drop it and retry
                    # inline so the request still succeeds.
                    logger.warning("Context cache missing; retrying inline: name=%s", cached_name)
                    self._forget_cache(cached_name)
                    config = types.GenerateContentConfig(
                        **{k: v for k, v in config_kwargs.items() if k != "cached_content"},
                        system_instruction=system_instruction,
                    )
                    response = self._client.models.generate_content(
                        model=self._model,
                        contents=contents,
                        config=config,
                    )
                elif not _is_resource_exhausted(exc):
                    raise
                else:
                    logger.warning(
                        "LLM resource exhausted; retrying once after %.1fs: model=%s",
                        RESOURCE_EXHAUSTED_RETRY_DELAY_S,
                        self._model,
                    )
                    time.sleep(RESOURCE_EXHAUSTED_RETRY_DELAY_S)
                    response = self._client.models.generate_content(
                        model=self._model,
                        contents=contents,
                        config=config,
                    )
        except Exception as exc:
            # Retries above are exhausted: count it as one failed call, then re-raise.
            record_llm_failure(self._model, exc, time.perf_counter() - call_started, provider=GOOGLE_VERTEX)
            raise
        # The analytics layer reads response.model_version: when Google serves a
        # retired/rerouted model with a successor, cost follows the successor.
        record_llm_response(self._model, response, time.perf_counter() - call_started, provider=GOOGLE_VERTEX)
        text = getattr(response, "text", None) or str(response)
        logger.info(
            "LLM response (direct): model=%s served_by=%s text=%s",
            self._model,
            getattr(response, "model_version", None) or self._model,
            self._preview(text),
        )
        return SimpleNamespace(content=text)


def _use_direct_genai(settings: Settings) -> bool:
    if os.getenv("USE_DIRECT_GENAI", "").strip().lower() in {"1", "true", "yes"}:
        return True
    models = [settings.gemini_fast_model, settings.gemini_complex_model]
    uses_vertex_only_model = any(model.strip().startswith("gemini-2.5") for model in models)
    if uses_vertex_only_model and settings.google_api_key:
        return True
    return settings.use_vertexai and bool(settings.google_api_key)


def google_billing_provider(settings: Settings) -> str:
    """Price list the chat models are billed on: Vertex AI or the Gemini Developer API.

    DirectGenAIChat always calls Vertex AI; the LangChain client does when USE_VERTEXAI is on.
    """
    vertex = _use_direct_genai(settings) or settings.use_vertexai
    provider = GOOGLE_VERTEX if vertex else GOOGLE
    set_default_google_provider(provider)  # so stored/legacy calls without a provider match
    return provider


def _vertex_kwargs(settings: Settings) -> dict:
    if not settings.use_vertexai:
        return {}
    kwargs: dict = {"vertexai": True}
    if settings.vertex_project:
        kwargs["project"] = settings.vertex_project
    if settings.vertex_location:
        kwargs["location"] = settings.vertex_location
    return kwargs


def _embedding_vertex_kwargs(settings: Settings) -> dict:
    if settings.use_vertexai:
        return _vertex_kwargs(settings)
    model = (settings.embedding_model or "").strip()
    if model and not model.startswith("models/"):
        kwargs: dict = {"vertexai": True}
        if settings.vertex_project:
            kwargs["project"] = settings.vertex_project
        if settings.vertex_location:
            kwargs["location"] = settings.vertex_location
        return kwargs
    return {}


def _api_key_kwargs(settings: Settings) -> dict:
    if not settings.google_api_key:
        return {}
    return {"google_api_key": settings.google_api_key}


def _resolve_thinking_budget(model: str, budget: int) -> int | None:
    """Return a safe thinking budget for the model, or None to leave the default.

    - budget < 0  -> None (keep the model's dynamic default)
    - budget == 0 -> disable thinking on Flash; Pro cannot disable, so keep default
    - budget > 0  -> use as-is (Pro is clamped up to its 128-token minimum)
    """
    if budget < 0:
        return None
    is_pro = "pro" in (model or "").lower()
    if budget == 0:
        return None if is_pro else 0
    if is_pro and budget < 128:
        return 128
    return budget


def get_fast_llm(settings: Settings) -> DirectGenAIChat | ChatGoogleGenerativeAI:
    google_billing_provider(settings)
    if _use_direct_genai(settings):
        logger.info("LLM backend: direct genai (fast) model=%s", settings.gemini_fast_model)
        return DirectGenAIChat(
            model=settings.gemini_fast_model,
            api_key=settings.google_api_key,
            project=settings.vertex_project,
            location=settings.vertex_location,
            temperature=0,
            request_timeout_s=settings.request_timeout_s,
            retry_attempts=settings.genai_retry_attempts,
            thinking_budget=_resolve_thinking_budget(settings.gemini_fast_model, settings.gemini_thinking_budget_fast),
            cache_enabled=settings.gemini_cache_enabled,
            cache_ttl_seconds=settings.gemini_cache_ttl_seconds,
            cache_min_chars=settings.gemini_cache_min_chars,
        )
    logger.info(
        "LLM backend: langchain (fast) model=%s vertex=%s",
        settings.gemini_fast_model,
        settings.use_vertexai,
    )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_fast_model,
        temperature=0,
        request_timeout=settings.request_timeout_s,
        callbacks=[build_usage_callback(settings.gemini_fast_model, provider=google_billing_provider(settings))],
        **_vertex_kwargs(settings),
        **_api_key_kwargs(settings),
    )


def get_pro_llm(settings: Settings) -> DirectGenAIChat | ChatGoogleGenerativeAI:
    google_billing_provider(settings)
    if _use_direct_genai(settings):
        logger.info("LLM backend: direct genai (pro) model=%s", settings.gemini_complex_model)
        return DirectGenAIChat(
            model=settings.gemini_complex_model,
            api_key=settings.google_api_key,
            project=settings.vertex_project,
            location=settings.vertex_location,
            temperature=0,
            request_timeout_s=settings.request_timeout_s,
            retry_attempts=settings.genai_retry_attempts,
            thinking_budget=_resolve_thinking_budget(settings.gemini_complex_model, settings.gemini_thinking_budget_pro),
            cache_enabled=settings.gemini_cache_enabled,
            cache_ttl_seconds=settings.gemini_cache_ttl_seconds,
            cache_min_chars=settings.gemini_cache_min_chars,
        )
    logger.info(
        "LLM backend: langchain (pro) model=%s vertex=%s",
        settings.gemini_complex_model,
        settings.use_vertexai,
    )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_complex_model,
        temperature=0,
        request_timeout=settings.request_timeout_s,
        callbacks=[build_usage_callback(settings.gemini_complex_model, provider=google_billing_provider(settings))],
        **_vertex_kwargs(settings),
        **_api_key_kwargs(settings),
    )


def get_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    vertex_kwargs = _embedding_vertex_kwargs(settings)
    api_kwargs = _api_key_kwargs(settings)
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        **vertex_kwargs,
        **api_kwargs,
    )
