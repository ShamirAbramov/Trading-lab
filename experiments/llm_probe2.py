"""Free LLM from GitHub Actions (GitHub Models, auth = the workflow's GITHUB_TOKEN): full response + rate-limit headers."""
import json
import os
import urllib.request

tok = os.environ.get("GITHUB_TOKEN", "")
for model in ("openai/gpt-4.1-mini", "openai/gpt-4.1", "openai/gpt-4o-mini"):
    body = json.dumps({"model": model, "max_tokens": 80, "messages": [
        {"role": "system", "content": "You are a stock analyst. Answer in Hebrew, one sentence."},
        {"role": "user", "content": "Is 'Teva shares jump after FDA approval' good news for the stock?"}]}).encode()
    req = urllib.request.Request("https://models.github.ai/inference/chat/completions", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json",
                                          "Accept": "application/json", "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            h = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower() or k.lower() == "content-type"}
            txt = r.read().decode()[:600]
            print("RESULT", model, r.status, h, txt.replace("\n", " "), flush=True)
    except urllib.error.HTTPError as e:
        print("RESULT", model, e.code, e.read().decode()[:400].replace("\n", " "), flush=True)
    except Exception as e:
        print("RESULT", model, "ERR", type(e).__name__, e, flush=True)
