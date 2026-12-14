# Text2SQL Backend Pipeline

This folder contains a LangGraph + LangChain backend pipeline for text-to-SQL over Snowflake.

## Quick start

1) Install dependencies

```bash
python -m pip install -r requirements.txt
```

2) Configure environment

Update `.env` with your Gemini and Snowflake credentials.
For Vertex AI (ADC or API key), set `USE_VERTEXAI=1` and provide `VERTEX_PROJECT`
and `VERTEX_LOCATION`. For embeddings on Vertex, set `GEMINI_EMBEDDING_MODEL=text-embedding-005`.

3) Ingest schema/examples into the vector store

```bash
python scripts/ingest_schema.py --source file
```

4) Run the CLI

```bash
python scripts/run_chat.py
```

## Run the API (FastAPI)

```bash
python -m pip install -r requirements.txt
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

## Notes

- Schema and few-shot examples live in `data/schema/schema_example.json` and `data/few_shots.json`.
- To ingest from Snowflake instead of a local schema file, use `--source snowflake`.
