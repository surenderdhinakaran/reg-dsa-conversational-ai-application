import os

from google import genai

# The API key is read from the environment; never hardcode it here.
api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise SystemExit("Set GOOGLE_API_KEY (or GEMINI_API_KEY) before running this script.")

client = genai.Client(vertexai=True, api_key=api_key)
model = "gemini-2.5-pro"
response = client.models.generate_content(
    model=model,
    contents=[
        "write hello world in python",
    ],
)
print(response.text, end="")
