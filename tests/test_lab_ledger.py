"""27.12: the published site carries the paper scoreboard and the research ledger."""
import json
import os

from tradinglab import cloud


def test_ledger_is_valid_and_honest():
    p = os.path.join(os.path.dirname(cloud.__file__), "research_ledger.json")
    doc = json.load(open(p, encoding="utf-8"))
    assert doc["items"] and doc["about_he"]
    for x in doc["items"]:
        assert x["status"] in {"paper", "live", "used", "rejected", "not_chosen"}
        assert x["idea_he"] and x["result_he"] and x["test"] and x["status_he"]


def test_site_publishes_scoreboard_and_ledger(tmp_path):
    home, out = tmp_path / "lab", tmp_path / "site"
    home.mkdir()
    (home / "robot.json").write_text(json.dumps({"trades": [{"market": "תל אביב", "pnl_ils": 30, "size_ils": 3000}]}))
    cloud.build_site(str(home), str(out))
    data = out / "data"
    sb = json.loads((data / "scoreboard.json").read_text())
    assert sb["books"]["robot_tase"]["n"] == 1
    assert json.loads((data / "research_ledger.json").read_text())["items"]
