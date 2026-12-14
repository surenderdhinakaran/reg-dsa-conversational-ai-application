# Tasks and Tests

| Task | Description | Assign | Status |
| --- | --- | --- | --- |
| Quadrant (Qdrant) integration | Connect vector DB and configure collections for schema/examples. | TBD | pending |
| Get schema and query store in Quadrant | Ingest schema and few-shot SQL examples into Qdrant with metadata. | TBD | pending |
| Snowflake integration | Verify credentials, connection pooling, and read-only query execution. | TBD | pending |
| Work on SQL prompt | Tighten rules for Snowflake syntax, limits, and safe columns. | TBD | pending |
| Work on classification prompt | Improve follow-up vs new retrieval detection using history. | TBD | pending |
| Work on graph and insight prompt | Improve answer and chart prompts to produce insight + chart metadata. | TBD | pending |
| Work on follow-up prompt | Ensure answers use history or request clarification when needed. | TBD | pending |
| Test retrieval logic for few-shot prompting | Validate top-k example retrieval with realistic queries. | TBD | pending |
| Test conversational | Multi-turn chat with follow-ups using stored history. | TBD | pending |
| Test diversion | Detect topic change and re-route to retrieval/SQL path. | TBD | pending |
| Test query generation | Validate SQL generation against schema and constraints. | TBD | pending |
| Test graph generation | Validate chart_type, title, and axes selection. | TBD | pending |
| Test follow-up question | Generate 2-3 suggested follow-up questions with output. | TBD | pending |
| Test SQL validation | Reject DDL/DML keywords and non-SELECT queries. | TBD | pending |
| Test row limit + refine flow | If rows > MAX_ROWS, ask the user to refine the query. | TBD | pending |
| Test history limits | Ensure history keeps last 5 turns and caps row samples. | TBD | pending |
| Test Snowflake error handling | Graceful error messaging and no crash on SQL errors. | TBD | pending |
| Test vector store ingestion (file) | Build Qdrant index from local schema/examples. | TBD | pending |
| Test vector store ingestion (Snowflake) | Build index using live Snowflake schema. | TBD | pending |
| Test Vertex AI embeddings | Confirm embeddings run with ADC and vertexai mode. | TBD | pending |
| Test chart title fallback | Ensure chart title is always set when chart_type != none. | TBD | pending |
