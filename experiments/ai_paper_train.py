"""Freeze the AI paper-book model (owner 19.12 "כן, להוסיף").

Same model and universe as experiments/ai_daily_edge.py --top 500 (HistGradientBoostingClassifier defaults,
random_state 0, label = beats the median over 20 days), trained ONCE on every Friday whose label matured at least
5 trading days before the end of the dataset (2017..~2026-10). From here on it is never retrained or tuned: the paper
book (tradinglab/ai_paper.py) judges it on forward data only.

Output: the trees as JSON (pure-python predictor in tradinglab/ai_paper.py), with 200 self-test rows scored by
sklearn itself, printed as zlib+base64 chunks (MODEL_CHUNK i n data) and saved to out/.
"""
import base64
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_common as A  # noqa: E402
import numpy as np  # noqa: E402


def export(m, feats, X_check):
    trees = []
    for it in m._predictors:
        nodes = it[0].nodes
        trees.append([[int(n["is_leaf"]), float(n["value"]), int(n["feature_idx"]), float(n["num_threshold"]),
                       int(n["missing_go_to_left"]), int(n["left"]), int(n["right"])] for n in nodes])
    p = m.predict_proba(X_check)[:, 1]
    return dict(name="ai_paper_v3_top500", features=feats, baseline=float(np.ravel(m._baseline_prediction)[0]),
                trees=trees, selftest=[dict(x=[float(v) for v in x], p=float(q)) for x, q in zip(X_check, p)])


def main():
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    C, spy, dates, fridays, pos, P = A.build()
    cut = dates[len(dates) - 1 - 5 - 20]
    tr = P[(P["date"] <= cut) & P["y20"].notna()]
    m = HistGradientBoostingClassifier(random_state=0).fit(tr[A.FEATS], tr["y20"].astype(int))
    rng = np.random.default_rng(0)
    X_check = tr[A.FEATS].values[rng.choice(len(tr), 200, replace=False)]
    doc = export(m, A.FEATS, X_check)
    doc.update(trained_through=str(cut.date()), train_rows=int(len(tr)), train_dates=int(tr["date"].nunique()),
               data_end=str(dates[-1].date()), sklearn=sklearn.__version__, universe_top=500, label_days=20)
    # self-check of the export with the same pure-python walk the paper book uses
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tradinglab.ai_paper import TreeModel
    TreeModel(doc).check()
    print(f"export ok: {len(doc['trees'])} trees, trained through {doc['trained_through']}, rows {doc['train_rows']}",
          flush=True)
    os.makedirs("out", exist_ok=True)
    raw = json.dumps(doc, separators=(",", ":"))
    open("out/ai_paper_model.json", "w").write(raw)
    blob = base64.b64encode(zlib.compress(raw.encode(), 9)).decode()
    step = 8000
    parts = [blob[i:i + step] for i in range(0, len(blob), step)]
    for i, p in enumerate(parts):
        print(f"MODEL_CHUNK {i} {len(parts)} {p}", flush=True)
    print(f"MODEL_DONE bytes={len(raw)} b64={len(blob)}")


if __name__ == "__main__":
    main()
