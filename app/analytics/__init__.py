"""Usage analytics for the chatbot: who asked what, which model answered, and what it cost.

Write path (never blocks or fails a chat turn):
    tracker -> writer -> journal (fsync'd file) -> store -> SQLite tables (schema)

Read path (the dashboard API in ``app/routers/analytics.py``):
    queries.{overview, cost, conversations, pricing} -> schemas (response models)

Prices (``pricing``):
    book (in-memory, used on the chat path) <- sync <- registry (price tables)
    catalog (Google Cloud Billing, daily) -> registry;  repricing fills in unpriced calls

Supporting modules: ``db`` (SQLite helpers), ``providers`` (usage parsing per LLM
provider), ``user_directory`` (employee attributes for analytics).

Dependencies point one way: queries and the write path depend on pricing; pricing
depends only on ``db``, ``providers`` and the app settings; nothing imports the router.
"""
