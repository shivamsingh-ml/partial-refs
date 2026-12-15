"""Synthetic tests for partialref.system.thresholds (no real data)."""
import json

import numpy as np
import pandas as pd
import pytest

from partialref.system import thresholds as th

TYPES = list(th.FIELDS)


def test_choose_filters_false_alarms_with_midpoints():
    y = np.array([1, 1, 0, 0, 0, 1], bool)
    yes = np.array([1, 1, 1, 1, 0, 0], bool)
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.5, 0.7])
    t, best, curve = th.choose(y, yes, p)
    assert curve.iloc[0]["t"] == 0.0 and curve.iloc[0]["fp"] == 2          # model alone
    assert t == pytest.approx(0.5) and best["fp"] == 0 and best["tp"] == 2  # midpoint between 0.2 and 0.8


def test_choose_tie_goes_to_smallest_t():
    y = np.array([1, 0], bool)
    yes = np.array([1, 0], bool)                                            # no false alarm: filtering cannot help
    t, best, _ = th.choose(y, yes, np.array([0.3, 0.9]))
    assert t == 0.0 and best["f1"] == 1.0


def _tooth(fdi, fill, endo, crown, post):
    return {"detected": "yes",
            f"tooth_{fdi}_morphology": {"with_fillings": fill, "with_caries": False, "with_endo": endo,
                                        "with_full_crown": crown, "with_post_and_core": post},
            f"tooth_{fdi}_endodontic_treatment": {"periapical_lesion": False}}


def _setup(tmp_path, cases=("P001",), write=("P001",)):
    d = tmp_path / "ans" / "system" / "predictions"
    d.mkdir(parents=True)
    for c in write:
        pred = {"case_id": c, "teeth": {"tooth_36": _tooth(36, True, False, False, True),     # post-and-core only
                                        "tooth_37": _tooth(37, True, False, False, False)}}
        (d / f"{c}_pred.json").write_text(json.dumps(pred))
    labels = pd.DataFrame({"case_id": ["P001"] * 3, "fdi_report": [36, 37, 38],
                           "ConservativeRestoration": [1.0, 0.0, 1.0], "ProstheticDevice": [1.0, 0.0, 0.0],
                           "EndodonticTreatment": [1.0, 0.0, np.nan], "PeriapicalLesion": [0.0, 0.0, 0.0],
                           "Caries": [np.nan, np.nan, np.nan]})
    scores = pd.DataFrame([{"case_id": "P001", "fdi_report": f, "finding_type": t, "p": p, "source": "fold0"}
                           for f, p in ((36, 0.9), (37, 0.1)) for t in TYPES])
    return labels, scores


def test_run_post_and_core_counts_and_filter(tmp_path):
    labels, scores = _setup(tmp_path)
    res, extra = th.run(tmp_path / "ans", labels, scores, ["system"], ["P001"])
    r = res.set_index("finding_type")
    assert r.loc["ProstheticDevice", "model_yes"] == 1 and r.loc["ProstheticDevice", "alone_tp"] == 1
    assert r.loc["EndodonticTreatment", "model_yes"] == 1 and r.loc["EndodonticTreatment", "alone_tp"] == 1
    assert r.loc["ConservativeRestoration", "alone_fp"] == 1 and r.loc["ConservativeRestoration", "with_t_fp"] == 0
    assert "Caries" not in r.index
    assert not r.loc["PeriapicalLesion", "t_chosen"]
    assert extra["counts"]["system"]["labelled_without_answer"] == 3          # tooth 38


def test_missing_prediction_stops(tmp_path):
    labels, scores = _setup(tmp_path, write=())
    with pytest.raises(SystemExit):
        th.run(tmp_path / "ans", labels, scores, ["system"], ["P001"])


def test_scores_not_fold0_stop(tmp_path):
    labels, scores = _setup(tmp_path)
    with pytest.raises(SystemExit):
        th.run(tmp_path / "ans", labels, scores.assign(source="fold3"), ["system"], ["P001"])
