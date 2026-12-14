"""Is the owner's Gemini key working for the desk's two models? One tiny call each; prints only status, never the key."""
import os
import sys
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import agents  # noqa: E402

g = agents.Gemini(usage={}, sleep=lambda s: None)
print("RESULT key present", g.available, flush=True)
for m in (agents.MODEL_FAST, agents.MODEL_JUDGE):
    try:
        out = g.ask(m, "Reply with JSON only.", 'Say {"ok": true}', 50)
        print("RESULT", m, "OK", out[:80].replace("\n", " "), flush=True)
    except Exception as e:
        print("RESULT", m, "FAILED", type(e).__name__, str(e)[:200], flush=True)
