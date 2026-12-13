"""Does the GEMINI_API_KEY secret work? Lists usable models and makes one tiny call. Never prints the key."""
import json
import os
import urllib.request

key = os.environ.get("GEMINI_API_KEY", "")
print("RESULT key_present", bool(key), "len_ok", len(key) > 20, flush=True)
base = "https://generativelanguage.googleapis.com/v1beta"
H = {"x-goog-api-key": key, "Content-Type": "application/json"}
try:
    with urllib.request.urlopen(urllib.request.Request(f"{base}/models?pageSize=200", headers=H), timeout=30) as r:
        ms = json.load(r).get("models", [])
    names = [m["name"].split("/")[-1] for m in ms if "generateContent" in m.get("supportedGenerationMethods", [])]
    print("RESULT models", [n for n in names if "flash" in n or "pro" in n][:30], flush=True)
except urllib.error.HTTPError as e:
    print("RESULT models_error", e.code, e.read().decode()[:300], flush=True)
for model in ("gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": "Answer in Hebrew, one short sentence: is 'Teva shares jump after FDA approval' good news?"}]}],
                       "generationConfig": {"maxOutputTokens": 200}}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base}/models/{model}:generateContent", data=body, headers=H, method="POST"), timeout=60) as r:
            js = json.load(r)
        txt = js["candidates"][0]["content"]["parts"][0].get("text", "")
        print("RESULT", model, "OK", txt[:120].replace("\n", " "), js.get("usageMetadata"), flush=True)
    except urllib.error.HTTPError as e:
        print("RESULT", model, e.code, e.read().decode()[:300].replace("\n", " "), flush=True)
    except Exception as e:
        print("RESULT", model, "ERR", type(e).__name__, str(e)[:200], flush=True)
