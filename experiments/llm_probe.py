"""Is a free LLM reachable from GitHub Actions (GitHub Models, auth = the workflow's GITHUB_TOKEN)?"""
import json
import os
import urllib.request

tok = os.environ.get("GITHUB_TOKEN", "")
print("RESULT token present:", bool(tok), flush=True)
for model in ("openai/gpt-4.1-mini", "openai/gpt-4o-mini"):
    body = json.dumps({"model": model, "messages": [
        {"role": "system", "content": "ענה בעברית קצרה."},
        {"role": "user", "content": "כותרת: 'Teva shares jump after FDA approves new drug'. האם זה חדשות טובות או רעות למניה? משפט אחד."}],
        "max_tokens": 80}).encode()
    req = urllib.request.Request("https://models.github.ai/inference/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
        raw = resp.read()
        print(f"RESULT RAW {model}: status {resp.status} {resp.headers.get('Content-Type')} {raw[:200]!r}", flush=True)
        r = json.loads(raw)
        print(f"RESULT OK {model}: {r['choices'][0]['message']['content']!r}", flush=True)
    except Exception as e:
        msg = e.read().decode()[:300] if hasattr(e, "read") else str(e)
        print(f"RESULT FAIL {model}: {type(e).__name__} {msg}", flush=True)
