"""Ask Google which model actually answers the chatbot's configured Gemini models.

Run on the server, with the same environment as the app:

    python scripts/check_served_model.py

For GEMINI_FAST_MODEL and GEMINI_COMPLEX_MODEL it sends one tiny prompt through the
same client the app uses (Vertex AI for gemini-2.5 models) and prints the model Google
reports in the response (``model_version``), the token usage and the price list the
dashboard bills it on. If ``model_version`` differs from the requested model, Google
is rerouting the requests. Each call costs a fraction of a cent.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from google.genai import types  # noqa: E402

from app.analytics.providers import read_response  # noqa: E402
from app.config import settings  # noqa: E402
from app.llm import DirectGenAIChat, get_fast_llm, get_pro_llm, google_billing_provider  # noqa: E402


def main() -> int:
    provider = google_billing_provider(settings)
    print(f"Billing price list: {provider}  (google_vertex = Vertex AI, google = Gemini Developer API)")
    failed = False
    for label, build in (("fast", get_fast_llm), ("pro", get_pro_llm)):
        llm = build(settings)
        requested = settings.gemini_fast_model if label == "fast" else settings.gemini_complex_model
        if not isinstance(llm, DirectGenAIChat):
            print(f"[{label}] {requested}: LangChain client in use; check the app log line 'served_by' instead")
            continue
        try:
            response = llm._client.models.generate_content(
                model=requested,
                contents="Reply with the single word OK.",
                config=types.GenerateContentConfig(temperature=0, max_output_tokens=256),
            )
        except Exception as exc:  # surface retirement / permission errors verbatim
            failed = True
            print(f"[{label}] {requested}: REQUEST FAILED -> {type(exc).__name__}: {exc}")
            continue
        info = read_response(response)
        served = info.response_model or "(not reported)"
        note = "REROUTED" if info.response_model and not info.response_model.startswith(requested) else "same model"
        print(
            f"[{label}] requested={requested} served={served} ({note}) tier={info.service_tier} "
            f"tokens in={info.usage.input_total} out={info.usage.output_thinking + info.usage.output_answer}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
