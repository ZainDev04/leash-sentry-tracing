"""Uses up today's free quota of the first model in LLM_MODEL with tiny requests, so the quota runs meet real refusals.

Gemini 3.5 Flash allows 20 requests a day on the free tier, at most 5 a minute. Only for the project made for
these runs: never point it at a key that something live depends on.
"""
import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()
model = os.getenv("LLM_MODEL", "").split(",")[0].strip()
for i in range(1, 61):
    t = time.monotonic()
    try:
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                       headers={"x-goog-api-key": os.environ["LLM_API_KEY"]}, timeout=60,
                       json={"contents": [{"role": "user", "parts": [{"text": f"Say {i}"}]}], "generationConfig": {"maxOutputTokens": 5}})
        code, gone = r.status_code, r.status_code == 429 and "PerDay" in r.text
    except httpx.TimeoutException:
        code, gone = "no reply", False
    print(f"request {i}: {code} in {time.monotonic() - t:.1f}s", flush=True)
    if gone:
        print(f"The daily quota of {model} is used up.")
        break
    time.sleep(13)
