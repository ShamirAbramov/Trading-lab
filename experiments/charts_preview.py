"""Preview of the candle charts (feat/charts) on real data, for the owner's look before any merge (22.12).
Builds chart files from Yahoo/Coinbase with main's robot/Tel Aviv/crypto state, builds the site, and saves phone-size
screenshots of the chart sheet (Tel Aviv, New York, crypto) to out/. Read-only: nothing is published or committed."""
import glob, json, os, subprocess, sys, threading, time, http.server, functools
sh = lambda *a: subprocess.run(list(a), check=True)
sh("git", "fetch", "-q", "origin", "main", "feat/charts")
sh("git", "checkout", "-q", "origin/feat/charts", "--", "tradinglab", ".github/scripts")
sh("git", "checkout", "-q", "origin/main", "--", "lab")
sys.path.insert(0, os.getcwd())
from tradinglab import charts
from tradinglab.data.providers import YahooProvider
os.makedirs("out", exist_ok=True)
res = charts.run("lab", YahooProvider(), budget_sec=600)
print("CHARTS", json.dumps(res), flush=True)
for f in sorted(glob.glob("lab/market/charts/*.json"))[:60]:
    d = json.load(open(f))
    if "m1" in d or "d1" in d:
        print("FILE", os.path.basename(f), {k: len(d.get(k) or []) for k in ("m1", "m5", "h1", "d1")}, len(d.get("marks") or []),
              d.get("errors"), flush=True)
sh(sys.executable, "-m", "tradinglab", "cloud", "site", "--home", "lab", "--out", "/tmp/site")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], check=True)
subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True, capture_output=True)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(http.server.SimpleHTTPRequestHandler, directory="/tmp/site"))
threading.Thread(target=srv.serve_forever, daemon=True).start()
from playwright.sync_api import sync_playwright
idx = json.load(open("lab/market/charts/index.json"))["charts"]
pick = [k for k in ("ORA.TA", "GILT.TA", "NVMI.TA") if k in idx][:2] + [k for k, v in idx.items() if v["market"] == "us"][:1] + \
       [k for k, v in idx.items() if v["market"] == "crypto"][:2]
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 400, "height": 820}, device_scale_factor=1.5, locale="he-IL", timezone_id="Asia/Jerusalem")
    pg.goto("http://127.0.0.1:8765/index.html"); pg.wait_for_timeout(4000)
    for key in pick:
        for tf in ("m5", "d1", "m1", "h1"):
            pg.evaluate(f"chartTf='{tf}'; openChart('{key}', '{key}')"); pg.wait_for_timeout(2500)
            pg.screenshot(path=f"out/{key}_{tf}.jpg", type="jpeg", quality=72)
    pg.evaluate("closeStock()"); pg.wait_for_timeout(500); pg.screenshot(path="out/home.png", full_page=False)
    b.close()
print("SHOTS", sorted(os.listdir("out")), flush=True)
import base64
for f in sorted(os.listdir("out")):
    if f.endswith(".jpg") and any(x in f for x in ("_m5", "_d1")):
        print("IMG", f, base64.b64encode(open(f"out/{f}", "rb").read()).decode(), flush=True)
