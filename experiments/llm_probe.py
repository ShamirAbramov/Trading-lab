"""Is a free LLM reachable from GitHub Actions (GitHub Models, auth = the workflow's GITHUB_TOKEN)? Uses curl."""
import json
import os
import subprocess

tok = os.environ.get("GITHUB_TOKEN", "")
body = json.dumps({"model": "openai/gpt-4.1-mini", "messages": [
    {"role": "user", "content": "בעברית, משפט אחד: האם 'Teva shares jump after FDA approval' זו חדשה טובה למניה?"}], "max_tokens": 60})
for url in ("https://models.github.ai/inference/chat/completions", "https://models.inference.ai.azure.com/chat/completions"):
    b = body if "github.ai" in url else body.replace("openai/gpt-4.1-mini", "gpt-4o-mini")
    out = subprocess.run(["curl", "-sS", "-i", "-X", "POST", url, "-H", f"Authorization: Bearer {tok}",
                          "-H", "Content-Type: application/json", "-H", "Accept: application/json", "-d", b],
                         capture_output=True, text=True, timeout=90)
    print("RESULT", url, (out.stdout or out.stderr)[:700].replace("\r", "").replace("\n", " | "), flush=True)
