"""Synthetic tests for partialref.perception.tooth_classifier.score_all (no real data)."""
import numpy as np
import pandas as pd

from partialref.perception import tooth_classifier as tc


def _teeth(cases, rng):
    rows = []
    for c in cases:
        for f in (11, 16, 26, 36, 46):
            rows.append({"case_id": c, "fdi_report": f, "x1": rng.normal(), "x2": rng.normal()})
    return pd.DataFrame(rows)


def test_score_all_covers_every_tooth_and_matches_evaluate():
    rng = np.random.default_rng(0)
    dev = [f"P{i:03d}" for i in range(40)] + [f"F{i:03d}" for i in range(20)]
    folds = {c: i % 5 for i, c in enumerate(dev)}
    train = _teeth(dev, rng)
    for t in tc.TYPES:
        y = (train["x1"] + rng.normal(0, 0.5, len(train)) > 0).astype(float)
        y[rng.random(len(train)) < 0.2] = np.nan                    # unknown labels
        train[t] = y
    others = _teeth(["A001", "A002", "P900"], rng)                  # centre A + a test case (no fold)
    unlabelled_dev = train[train["case_id"] == "P000"].drop(columns=tc.TYPES)
    teeth = pd.concat([train.drop(columns=tc.TYPES), others], ignore_index=True)
    s = tc.score_all(train, teeth, folds, ["x1", "x2"])
    per_type = s.groupby("finding_type").size()
    assert (per_type == len(teeth)).all()                           # every tooth, labelled or not, every type
    assert set(s.loc[s["case_id"].isin(["A001", "A002", "P900"]), "source"]) == {"all_dev"}
    assert set(s.loc[s["case_id"] == "P000", "source"]) == {"fold0"}
    assert len(unlabelled_dev) == 5
    preds = []
    tc.evaluate(train, folds, features=["x1", "x2"], preds=preds, set_name="basic+histogram")
    ref = pd.concat(preds)
    ref = ref[ref["feature_set"] == "basic+histogram"]
    k = ["case_id", "fdi_report", "finding_type"]
    m = ref.merge(s, on=k, suffixes=("_e", "_s"))
    assert len(m) == len(ref) and np.array_equal(m["p_e"].to_numpy(), m["p_s"].to_numpy())
