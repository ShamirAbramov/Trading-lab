import io
import json
import os
import tempfile
import unittest
import urllib.error

from tradinglab.knowledge import ingest, store

ABS = ("Opening range breakout and intraday momentum in stock markets: volume, liquidity and trading returns of "
       "equity breakouts. Stock trading returns, market price and portfolio results.")
ATOM = f"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2501.00001v2</id><published>2025-03-01T00:00:00Z</published>
<title>Intraday momentum after the opening breakout</title><summary>{ABS}</summary>
<author><name>A. Author</name></author></entry></feed>""".encode()


def cr_work(doi, updated=None):
    w = {"DOI": doi, "title": ["Opening breakout returns in stock markets"], "abstract": f"<jats:p>{ABS}</jats:p>",
         "published": {"date-parts": [[2024, 5, 2]]}, "container-title": ["J. Test"],
         "author": [{"given": "B", "family": "Writer"}], "license": [{"URL": "https://creativecommons.org/by/4.0"}]}
    if updated:
        w["updated-by"] = [{"type": updated, "DOI": "10.1/notice"}]
    return w


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Ingest(unittest.TestCase):
    def setUp(self):
        ingest._last[0] = 0.0

    def test_norm_id(self):
        self.assertEqual(ingest.norm_id("http://arxiv.org/abs/2501.00001v2"), ("arxiv:2501.00001", "v2"))
        self.assertEqual(ingest.norm_id("https://arxiv.org/abs/2501.00001")[0], "arxiv:2501.00001")
        self.assertEqual(ingest.norm_id("https://doi.org/10.1016/J.X.2020.1")[0], "doi:10.1016/j.x.2020.1")

    def test_retry_after_then_ok(self):
        calls, slept = [], []

        def opener(req, timeout):
            calls.append(1)
            if len(calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "slow", {"Retry-After": "7"}, None)
            return Resp(b"ok")
        self.assertEqual(ingest._get("https://x/a", 0.0, opener=opener, sleep=slept.append), b"ok")
        self.assertEqual(len(calls), 2)
        self.assertIn(7.0, slept)

    def test_no_retry_on_404_and_gives_up(self):
        def gone(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 404, "no", {}, None)
        with self.assertRaises(urllib.error.HTTPError):
            ingest._get("https://x/b", 0.0, opener=gone, sleep=lambda s: None)
        n = []

        def down(req, timeout):
            n.append(1)
            raise urllib.error.HTTPError(req.full_url, 503, "down", {}, None)
        with self.assertRaises(urllib.error.HTTPError):
            ingest._get("https://x/c", 0.5, opener=down, sleep=lambda s: None)
        self.assertEqual(len(n), ingest.MAX_TRIES)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            n = []

            def op(req, timeout):
                n.append(1)
                return Resp(b"body")
            ingest._get("https://x/d", 0.0, cache_dir=d, opener=op, sleep=lambda s: None)
            self.assertEqual(ingest._get("https://x/d", 0.0, cache_dir=d, opener=op, sleep=lambda s: None), b"body")
            self.assertEqual(len(n), 1)

    def test_parse_and_status(self):
        it = ingest.parse_arxiv(ATOM, "2024-01-01")[0]
        self.assertEqual((it["ext_id"], it["version"]), ("arxiv:2501.00001", "v2"))
        self.assertEqual(ingest.parse_arxiv(ATOM, "2026-01-01"), [])
        cr = ingest.parse_crossref({"message": {"items": [cr_work("10.1234/A", "retraction"), cr_work("10.1234/B")]}})
        self.assertEqual([x["record_status"] for x in cr], ["retracted", "current"])
        self.assertTrue(cr[0]["limits"].startswith("RETRACTED"))
        self.assertEqual(cr[1]["license"], "https://creativecommons.org/by/4.0")
        store.validate(cr[0])

    def test_run_dedup_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as home:
            old = ingest.parse_arxiv(ATOM, "2024-01-01")[0]
            old["url"] = "https://arxiv.org/abs/2501.00001v1"  # another version of the same paper
            store.upsert(home, [old])
            seen = {}

            def fa(q, since, cache_dir=None):
                seen.setdefault("a", []).append(since)
                return ingest.parse_arxiv(ATOM, since)

            def fc(q, since, cache_dir=None):
                if q == "volatility targeting":
                    raise urllib.error.URLError("down")
                return ingest.parse_crossref({"message": {"items": [cr_work("10.1234/C")]}})
            r = ingest.run(home, "2024-01-01", fetchers={"arxiv": fa, "crossref": fc}, today="2026-12-14")
            self.assertEqual([x["ext_id"] for x in r["items"]], ["doi:10.1234/c"])
            self.assertEqual(r["errors"], 1)
            self.assertNotIn("crossref|volatility targeting", r["state"])
            self.assertEqual(r["state"]["arxiv|volatility targeting"], "2026-12-14")
            ingest.save_state(home, r["state"])
            seen.clear()
            ingest.run(home, "2024-01-01", fetchers={"arxiv": fa, "crossref": fc}, today="2026-12-15")
            self.assertEqual(set(seen["a"]), {"2026-12-14"})
            self.assertTrue(os.path.exists(ingest.state_path(home)))
            json.load(open(ingest.state_path(home)))


if __name__ == "__main__":
    unittest.main()
