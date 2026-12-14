"""Items 25-27 and 32 of the 41-item list: one identity per work, revisions kept, retractions and unreviewed metadata
kept out of trade lookups, theory separate from evidence, and nothing known before it was published or fetched."""
import json
import os
import tempfile
import unittest

from tradinglab.knowledge import ingest, store

ABS = ("Opening range breakout and intraday momentum in stock markets: volume, liquidity and trading returns of "
       "equity breakouts. Stock trading returns, market price and portfolio results.")


def crossref_work(doi, title, updated=None):
    w = {"DOI": doi, "title": [title], "abstract": f"<jats:p>{ABS}</jats:p>",
         "published": {"date-parts": [[2024, 5, 2]]}, "container-title": ["J. Test"],
         "author": [{"given": "B", "family": "Writer"}]}
    if updated:
        w["updated-by"] = [{"type": updated, "DOI": "10.9999/notice"}]
    return w


def arxiv_feed(arxiv_id, title, doi=""):
    d = f"<arxiv:doi xmlns:arxiv='http://arxiv.org/schemas/atom'>{doi}</arxiv:doi>" if doi else ""
    return f"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/{arxiv_id}</id><published>2024-03-01T00:00:00Z</published>
<title>{title}</title><summary>{ABS}</summary><author><name>A. Author</name></author>{d}</entry></feed>""".encode()


class Identity(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()

    def run_ingest(self, cr=None, ax=None, today="2026-12-14"):
        fc = (lambda q, since, cache_dir=None: ingest.parse_crossref({"message": {"items": cr}})) if cr else \
            (lambda q, since, cache_dir=None: [])
        fa = (lambda q, since, cache_dir=None: ingest.parse_arxiv(ax, "2023-01-01")) if ax else \
            (lambda q, since, cache_dir=None: [])
        r = ingest.run(self.home, "2023-01-01", fetchers={"crossref": fc, "arxiv": fa}, today=today)
        return store.upsert(self.home, r["items"] + r["updates"], today=today), r

    def test_same_doi_two_providers_revision_repeat_retraction(self):
        n, _ = self.run_ingest(cr=[crossref_work("10.1234/abc", "Opening breakout returns in stock markets")])
        self.assertEqual(n, 1)
        # the arXiv version of the same work carries the journal DOI and a revised title
        n, r = self.run_ingest(ax=arxiv_feed("2403.00001v2", "Opening breakout returns in US stock markets",
                                             "10.1234/ABC"), today="2026-12-15")
        self.assertEqual((len(r["items"]), len(r["updates"]), n), (0, 1, 1))
        items = store.load(self.home)
        self.assertEqual(len(items), 1)
        x = items[0]
        self.assertEqual(x["id"], store.make_id("", "", "doi:10.1234/abc"))
        self.assertEqual(x["title"], "Opening breakout returns in US stock markets")
        self.assertEqual(x["revisions"][0]["title"], "Opening breakout returns in stock markets")
        self.assertEqual(x["first_seen"], "2026-12-14")
        # unchanged repeat the next day: no change at all
        n, _ = self.run_ingest(ax=arxiv_feed("2403.00001v2", "Opening breakout returns in US stock markets",
                                             "10.1234/abc"), today="2026-12-16")
        self.assertEqual(n, 0)
        # retraction notice arrives through Crossref
        n, _ = self.run_ingest(cr=[crossref_work("10.1234/abc", "Opening breakout returns in US stock markets",
                                                 "retraction")], today="2026-12-17")
        self.assertEqual(n, 1)
        x = store.load(self.home)[0]
        self.assertEqual(x["record_status"], "retracted")
        self.assertTrue(x["limits"].startswith("RETRACTED"))
        self.assertEqual(len(x["revisions"]), 2)
        items = store.load(self.home)
        self.assertEqual(store.search(items, "opening breakout", include_unreviewed=True), [])
        self.assertEqual(store.for_trade(items, "orb5", ["ctx_opening"]), [])

    def test_unreviewed_metadata_kept_out_of_trade_lookup(self):
        self.run_ingest(cr=[crossref_work("10.1234/def", "Opening breakout returns in stock markets")])
        items = store.load(self.home)
        self.assertEqual(items[0]["status"], "metadata_only")
        self.assertEqual(items[0]["claim_basis"], "metadata_only")
        self.assertEqual(store.search(items, "opening breakout"), [])
        self.assertEqual(len(store.search(items, "opening breakout", include_unreviewed=True)), 1)
        self.assertEqual(store.for_trade(items, "orb5", ["ctx_opening"]), [])
        self.assertEqual(store.hypotheses(items), [])

    def test_claim_basis_and_point_in_time(self):
        base = dict(kind="paper", topics=["opening_momentum"], source="S", published="2025-06-01",
                    reliability="B", findings="f", limits="l", relevance="r", applies_to=["orb5"])
        raw = [dict(base, title="ours", kind="own_experiment", reliability="A", evidence="1"),
               dict(base, title="theirs"), dict(base, title="idea", kind="method", reliability="D")]
        self.assertEqual([store.validate(x)["claim_basis"] for x in raw], ["tested_here", "external_evidence", "theory"])
        store.upsert(self.home, raw, today="2026-01-10")
        items = store.load(self.home)
        self.assertEqual(store.for_trade(items, "orb5", as_of="2025-05-31"), [])        # not published yet
        self.assertEqual(len(store.for_trade(items, "orb5", as_of="2026-02-01")), 3)
        self.assertEqual(store.for_trade(items, "orb5", as_of="2025-12-31"), [])        # published, not yet fetched

    def test_bad_status_refused(self):
        with self.assertRaises(ValueError):
            store.validate(dict(title="t", kind="paper", topics=["quant"], source="s", published="2024-01-01",
                                reliability="B", findings="f", limits="l", relevance="r", status="proven"))

    def test_stored_items_still_readable(self):
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lab")
        items = store.load(here)
        self.assertGreater(len(items), 50)
        ids = set()
        for x in items:
            v = store.validate(x)
            self.assertEqual(v["id"], x["id"])
            ids.add(x["id"])
        self.assertEqual(len(ids), len(items))
        json.dumps(items)


if __name__ == "__main__":
    unittest.main()
