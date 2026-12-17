from __future__ import annotations

from typing import Any, Dict
import logging
from uuid import uuid4
import json
import time
from urllib import error, parse, request

from .analytics.tracker import StandaloneStep, record_embedding
from .config import Settings
from .llm import embedding_billing_provider, get_embeddings
from .utils import build_http_url


logger = logging.getLogger(__name__)

# Building the embeddings client re-does auth/token minting; cache it so the
# hot retrieval path only pays for the actual embed call, not client setup.
_EMBEDDINGS_CLIENT = None


def _cached_embeddings(settings: Settings):
    global _EMBEDDINGS_CLIENT
    if _EMBEDDINGS_CLIENT is None:
        _EMBEDDINGS_CLIENT = get_embeddings(settings)
    return _EMBEDDINGS_CLIENT


def _embed(settings: Settings, embeddings: Any, text: str) -> list[float]:
    """Embed one text and record its (per-character) cost on the current analytics step."""
    started = time.perf_counter()
    vector = embeddings.embed_query(text)
    record_embedding(
        settings.embedding_model,
        text,
        time.perf_counter() - started,
        provider=embedding_billing_provider(settings),
    )
    return vector


def _preview(value: str, limit: int = 240) -> str:
    if len(value) <= limit:
        return value.replace("\n", "\\n")
    return value[: limit - 3].replace("\n", "\\n") + "..."


def _qdrant_request(
    base_url: str,
    method: str,
    endpoint: str,
    payload: dict | None = None,
    timeout_s: int = 30,
) -> dict:
    url = build_http_url(base_url, endpoint)
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = request.Request(url=url, data=body, headers=headers, method=method)
    try:
        with request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qdrant HTTP {exc.code} {method} {endpoint}: {detail}") from exc


def _collection_exists(settings: Settings) -> bool:
    endpoint = f"/collections/{parse.quote(settings.qdrant_collection)}"
    try:
        _qdrant_request(settings.qdrant_url, "GET", endpoint)
        return True
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return False
        raise


def _ensure_collection(settings: Settings, vector_size: int) -> None:
    if _collection_exists(settings):
        return
    endpoint = f"/collections/{parse.quote(settings.qdrant_collection)}"
    payload = {"vectors": {"size": vector_size, "distance": "Cosine"}}
    _qdrant_request(settings.qdrant_url, "PUT", endpoint, payload)
    logger.info(
        "Qdrant collection created: url=%s collection=%s vector_size=%d",
        settings.qdrant_url,
        settings.qdrant_collection,
        vector_size,
    )


def ingest_example_record(
    settings: Settings,
    question: str,
    sql: str,
    metadata: Dict[str, Any] | None = None,
    record_id: str | None = None,
) -> str:
    _ = metadata
    question_clean = question.strip()
    sql_clean = sql.strip()
    if not question_clean or not sql_clean:
        raise ValueError("Both question and sql are required.")

    embeddings = get_embeddings(settings)
    # Admin ingest belongs to no question: billed, but kept out of the dashboard totals.
    with StandaloneStep("admin_ingest_example", settings.chat_history_db):
        vector = [float(x) for x in _embed(settings, embeddings, question_clean)]
    _ensure_collection(settings, len(vector))

    doc_id = record_id or str(uuid4())
    endpoint = f"/collections/{parse.quote(settings.qdrant_collection)}/points?wait=true"
    payload = {
        "points": [
            {
                "id": doc_id,
                "vector": vector,
                "payload": {
                    "question": question_clean,
                    "query": sql_clean,
                },
            }
        ]
    }
    _qdrant_request(settings.qdrant_url, "PUT", endpoint, payload)
    logger.info("Qdrant example ingested: id=%s question=%s", doc_id, _preview(question_clean, 180))
    return doc_id


def retrieve_examples_from_qdrant(settings: Settings, question: str, k: int) -> str:
    if not question.strip():
        return ""
    top_k = max(1, int(k))
    embeddings = _cached_embeddings(settings)
    query_vec = _embed(settings, embeddings, question)
    payload = {
        "vector": [float(x) for x in query_vec],
        "limit": top_k,
        "with_payload": True,
        "with_vector": False,
    }
    endpoint = f"/collections/{parse.quote(settings.qdrant_collection)}/points/search"
    try:
        res = _qdrant_request(settings.qdrant_url, "POST", endpoint, payload)
    except Exception as exc:
        logger.warning("Qdrant example retrieval failed: %s", exc)
        return ""
    hits = res.get("result") or []
    logger.info(
        "Qdrant example retrieval: url=%s collection=%s k=%d hits=%d",
        settings.qdrant_url,
        settings.qdrant_collection,
        top_k,
        len(hits),
    )
    lines: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        meta = hit.get("payload") or {}
        q = str(meta.get("question") or "").strip()
        query = str(meta.get("query") or meta.get("sql") or "").strip()
        if not q and not query:
            continue
        lines.append(f"Question: {q}\nSQL: {query}")
        logger.info(
            "Qdrant example hit %d: score=%s question=%s sql=%s",
            idx,
            hit.get("score"),
            _preview(q, 220),
            _preview(query, 320),
        )
    return "\n\n".join(lines)
