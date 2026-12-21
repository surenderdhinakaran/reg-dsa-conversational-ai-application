"""LLM list prices and the cost of each call.

- ``book``: the in-memory price book and cost calculation (no I/O; safe on the chat path).
- ``registry``: the versioned ``llm_model_prices`` / ``llm_model_aliases`` tables.
- ``sync``: per-worker thread that reloads the book when the tables change.
- ``catalog``: reads Google's official prices from the Cloud Billing Catalog API.
- ``repricing``: fills in the cost of calls recorded before their model had a price.

Dependencies only point down this list's reverse order: ``catalog`` -> ``sync``
-> ``repricing`` / ``registry`` -> ``book``.
"""
