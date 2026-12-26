import json
import os
import tempfile

from tradinglab import scoreboard as sb


def test_verdicts():
    assert sb.stats([1.0] * 5)["verdict"] == "few"
    assert sb.stats([-0.5 + 0.01 * (i % 3) for i in range(30)])["verdict"] == "losing"
    assert sb.stats([0.5 + 0.01 * (i % 3) for i in range(30)])["verdict"] == "winning"
    assert sb.stats([(-1) ** i * 1.0 for i in range(30)])["verdict"] == "unclear"
    assert sb.stats([])["n"] == 0


def test_build_reads_the_books_and_changes_none():
    with tempfile.TemporaryDirectory() as h:
        trades = [dict(market="תל אביב", pnl_ils=-30.5, size_ils=9131), dict(market=None, pnl_ils=50, size_ils=5000)]
        json.dump(dict(trades=trades), open(os.path.join(h, "robot.json"), "w"))
        os.makedirs(os.path.join(h, "crypto_paper"))
        json.dump(dict(closed=[dict(ret_pct=-8.18, pnl_ils=-545.33)]), open(os.path.join(h, "crypto_paper", "limit.json"), "w"))
        before = open(os.path.join(h, "robot.json")).read()
        doc = sb.build(h)
        b = doc["books"]
        assert b["robot_tase"]["n"] == 1 and abs(b["robot_tase"]["mean_pct"] + 0.334) < 1e-3
        assert b["robot_ny"]["n"] == 1 and b["crypto_limit"]["mean_pct"] == -8.18 and b["smallcap"]["n"] == 0
        assert open(os.path.join(h, "robot.json")).read() == before and os.path.exists(os.path.join(h, "scoreboard.json"))
        assert "מעט מדי" in sb.line_he(b["robot_tase"])
