from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
from typing import Iterable
from urllib import error, parse, request
from defusedxml import ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils import build_http_url, resolve_path_within  # noqa: E402

logger = logging.getLogger(__name__)

QUESTION_ALIASES = (
    "report name",
    "logic",
    "question",
)
QUERY_ALIASES = (
    "report query",
    "sql query",
    "query",
    "sql",
)
TARGET_SHEETS = (
    "REVENUE",
    "Revenue YOY Growth",
    "Revenue Wallet Share",
    "REVENUE vs BUDGET",
    "RECEIVABLES & PAYABLES",
    "INVENTORY",
    "DIO",
    "Partner Backlog",
    "Vendor Backlog",
    "BilledQuantity",
    "GrossMargin",
    "NWC",
)


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").strip().lower()).strip()


def _col_ref_to_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(idx - 1, 0)


def _iter_batches(items: list, batch_size: int) -> Iterable[list]:
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]


def _parse_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    values: list[str] = []
    for si in root.findall("a:si", ns):
        texts = [node.text or "" for node in si.findall(".//a:t", ns)]
        values.append("".join(texts))
    return values


def _sheet_name_to_path_map(zf: zipfile.ZipFile) -> dict[str, str]:
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    ns_main = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ns_pkg = {"p": "http://schemas.openxmlformats.org/package/2006/relationships"}

    rid_to_target: dict[str, str] = {}
    for rel in rels.findall("p:Relationship", ns_pkg):
        rid = rel.attrib.get("Id", "")
        target = rel.attrib.get("Target", "")
        if rid and target:
            rid_to_target[rid] = target

    mapping: dict[str, str] = {}
    for sheet in wb.findall("a:sheets/a:sheet", ns_main):
        name = sheet.attrib.get("name", "")
        rid = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
        target = rid_to_target.get(rid, "")
        if not name or not target:
            continue
        target_path = f"xl/{target}" if not target.startswith("xl/") else target
        mapping[name] = target_path
    return mapping


def _cell_value(cell: ET.Element, shared_strings: list[str], ns: dict[str, str]) -> str:
    cell_type = cell.attrib.get("t", "")
    if cell_type == "inlineStr":
        texts = [t.text or "" for t in cell.findall(".//a:t", ns)]
        return "".join(texts).strip()

    v = cell.find("a:v", ns)
    if v is None or v.text is None:
        return ""
    raw = v.text.strip()
    if cell_type == "s":
        try:
            return shared_strings[int(raw)].strip()
        except Exception:
            return raw
    return raw


def _read_sheet_rows(zf: zipfile.ZipFile, sheet_path: str, shared_strings: list[str]) -> list[list[str]]:
    root = ET.fromstring(zf.read(sheet_path))
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows: list[list[str]] = []
    for row in root.findall(".//a:sheetData/a:row", ns):
        cells: dict[int, str] = {}
        max_idx = -1
        for cell in row.findall("a:c", ns):
            ref = cell.attrib.get("r", "")
            idx = _col_ref_to_index(ref) if ref else len(cells)
            value = _cell_value(cell, shared_strings, ns)
            cells[idx] = value
            max_idx = max(max_idx, idx)
        if max_idx < 0:
            continue
        values = [cells.get(i, "").strip() for i in range(max_idx + 1)]
        rows.append(values)
    return rows


def _find_header_row(rows: list[list[str]]) -> int:
    for idx, row in enumerate(rows):
        non_empty = [v for v in row if v]
        if len(non_empty) >= 2:
            return idx
    return 0


def _find_col_index(headers: list[str], aliases: tuple[str, ...]) -> int | None:
    norm_to_index = {_normalize(name): idx for idx, name in enumerate(headers) if name}
    for alias in aliases:
        alias_norm = _normalize(alias)
        if alias_norm in norm_to_index:
            return norm_to_index[alias_norm]
    alias_norms = {_normalize(alias) for alias in aliases}
    for norm_name, idx in norm_to_index.items():
        if any(alias in norm_name for alias in alias_norms):
            return idx
    return None


def _read_workbook(path: Path) -> dict[str, list[dict[str, str]]]:
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings = _parse_shared_strings(zf)
        sheet_map = _sheet_name_to_path_map(zf)
        out: dict[str, list[dict[str, str]]] = {}
        for sheet_name, sheet_path in sheet_map.items():
            try:
                rows = _read_sheet_rows(zf, sheet_path, shared_strings)
            except KeyError:
                out[sheet_name] = []
                continue
            if not rows:
                out[sheet_name] = []
                continue
            header_idx = _find_header_row(rows)
            headers = rows[header_idx]
            q_idx = _find_col_index(headers, QUESTION_ALIASES)
            sql_idx = _find_col_index(headers, QUERY_ALIASES)
            if q_idx is None or sql_idx is None:
                out[sheet_name] = []
                continue

            records: list[dict[str, str]] = []
            for row in rows[header_idx + 1 :]:
                question = row[q_idx].strip() if q_idx < len(row) else ""
                query = row[sql_idx].strip() if sql_idx < len(row) else ""
                if not question or not query:
                    continue
                if question.lower() == "nan" or query.lower() == "nan":
                    continue
                records.append({"question": question, "query": query})
            out[sheet_name] = records
        return out


def _log_sheet_coverage(sheet_data: dict[str, list[dict[str, str]]]) -> None:
    names_norm = {_normalize(name): name for name in sheet_data.keys()}
    for target in TARGET_SHEETS:
        present = _normalize(target) in names_norm
        logger.info("Target sheet check: %s -> %s", target, "FOUND" if present else "MISSING")


def _open_embeddings():
    from app.config import settings
    from app.llm import get_embeddings

    return get_embeddings(settings)


def _embed_questions(questions: list[str]) -> list[list[float]]:
    embeddings = _open_embeddings()
    try:
        vectors = embeddings.embed_documents(questions)
    except Exception:
        vectors = [embeddings.embed_query(q) for q in questions]
    return [[float(x) for x in vec] for vec in vectors]


def _qdrant_request(
    base_url: str,
    method: str,
    endpoint: str,
    payload: dict | None = None,
    timeout_s: int = 60,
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


def _collection_exists(base_url: str, collection: str) -> bool:
    try:
        _qdrant_request(base_url, "GET", f"/collections/{parse.quote(collection)}")
        return True
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return False
        raise


def _recreate_collection(base_url: str, collection: str, vector_size: int) -> None:
    if _collection_exists(base_url, collection):
        _qdrant_request(base_url, "DELETE", f"/collections/{parse.quote(collection)}")
    payload = {"vectors": {"size": vector_size, "distance": "Cosine"}}
    _qdrant_request(base_url, "PUT", f"/collections/{parse.quote(collection)}", payload)


def _ensure_collection(base_url: str, collection: str, vector_size: int, reset: bool) -> None:
    if reset:
        _recreate_collection(base_url, collection, vector_size)
        return
    if _collection_exists(base_url, collection):
        return
    payload = {"vectors": {"size": vector_size, "distance": "Cosine"}}
    _qdrant_request(base_url, "PUT", f"/collections/{parse.quote(collection)}", payload)


def _point_id(sheet_name: str, question: str, query: str) -> int:
    # Stable point id, not a password/security hash.
    digest = hashlib.sha256(f"{sheet_name}|{question}|{query}".encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:8], "big", signed=False) & ((1 << 63) - 1)


def _ingest_to_qdrant(
    sheet_data: dict[str, list[dict[str, str]]],
    base_url: str,
    collection: str,
    batch_size: int,
    reset: bool,
) -> None:
    rows: list[tuple[str, str, str]] = []
    processed_sheets = 0
    for sheet_name, records in sheet_data.items():
        if not records:
            logger.info("Sheet skipped (no valid question/query columns or rows): %s", sheet_name)
            continue
        processed_sheets += 1
        logger.info("Sheet ingest: %s rows=%d", sheet_name, len(records))
        for item in records:
            rows.append((sheet_name, item["question"], item["query"]))

    if not rows:
        logger.info("No valid rows found to ingest.")
        return

    questions = [q for _, q, _ in rows]
    vectors = _embed_questions(questions)
    if not vectors:
        raise RuntimeError("No embeddings generated.")

    _ensure_collection(base_url, collection, len(vectors[0]), reset)

    all_points: list[dict] = []
    for (sheet_name, question, query), vector in zip(rows, vectors):
        all_points.append(
            {
                "id": _point_id(sheet_name, question, query),
                "vector": vector,
                "payload": {"question": question, "query": query},
            }
        )

    total = len(all_points)
    upserted = 0
    for chunk in _iter_batches(all_points, batch_size):
        payload = {"points": chunk}
        _qdrant_request(
            base_url,
            "PUT",
            f"/collections/{parse.quote(collection)}/points?wait=true",
            payload,
        )
        upserted += len(chunk)
        logger.info("Upsert progress: %d/%d", upserted, total)

    logger.info(
        "Ingest complete: collection=%s sheets=%d rows=%d",
        collection,
        processed_sheets,
        total,
    )


def _search_qdrant(base_url: str, collection: str, query_text: str, top_k: int) -> None:
    query_vec = _embed_questions([query_text])[0]
    payload = {
        "vector": query_vec,
        "limit": top_k,
        "with_payload": True,
        "with_vector": False,
    }
    res = _qdrant_request(
        base_url,
        "POST",
        f"/collections/{parse.quote(collection)}/points/search",
        payload,
    )
    hits = res.get("result") or []
    logger.info("Search results: query=%s hits=%d", query_text, len(hits))
    for idx, hit in enumerate(hits, start=1):
        payload = hit.get("payload") or {}
        score = hit.get("score")
        question = str(payload.get("question") or "").strip()
        query = str(payload.get("query") or "").strip()
        print(f"[{idx}] score={score}")
        print(f"    question: {question}")
        print(f"    query: {query}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest question/query pairs from Excel into Qdrant. "
            "Embeddings are created from question only; payload stores only question/query."
        )
    )
    parser.add_argument(
        "--path",
        default=str(ROOT / "data" / "Distribution_dashboard_GEN_AI_queries.xlsx"),
        help="Path to Excel file (must be inside the project directory).",
    )
    parser.add_argument("--qdrant-url", default="http://localhost:6333", help="Qdrant URL.")
    parser.add_argument("--collection", default="question_query_examples", help="Qdrant collection name.")
    parser.add_argument("--batch-size", type=int, default=200, help="Upsert batch size.")
    parser.add_argument("--reset", action="store_true", help="Recreate collection before ingest.")
    parser.add_argument("--list-only", action="store_true", help="Only inspect workbook and sheet coverage.")
    parser.add_argument("--search", default="", help="Search text to retrieve relevant question/query.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k search results.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    path = resolve_path_within(ROOT, args.path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")

    sheet_data = _read_workbook(path)
    _log_sheet_coverage(sheet_data)
    logger.info("Workbook sheets discovered: %d", len(sheet_data))
    for sheet, rows in sheet_data.items():
        logger.info("Sheet summary: %s valid_rows=%d", sheet, len(rows))

    if not args.list_only:
        _ingest_to_qdrant(
            sheet_data=sheet_data,
            base_url=args.qdrant_url,
            collection=args.collection,
            batch_size=args.batch_size,
            reset=args.reset,
        )

    if args.search.strip():
        _search_qdrant(
            base_url=args.qdrant_url,
            collection=args.collection,
            query_text=args.search.strip(),
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
