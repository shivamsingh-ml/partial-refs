"""Synthetic tests for partialref.system.score_final (no real data)."""
import json

import numpy as np
import pandas as pd

from partialref.system import score_final as sf

T = sf.TYPES


def test_report_findings_parses_templates():
    txt = ("Destructive caries involving tooth 24. Endodontic treatment involving teeth 15, 25, and 26. "
           "Periapical lesions at teeth 26 and 36. Prosthetic crown(s) on teeth 25, 26 and 27. "
           "Conservative composite restoration(s) on tooth 16. Prosthetic bridge exists. Absence of 18 and 28.")
    f = sf.report_findings(txt)
    assert f["Caries"] == {24} and f["EndodonticTreatment"] == {15, 25, 26}
    assert f["PeriapicalLesion"] == {26, 36} and f["ProstheticDevice"] == {25, 26, 27}
    assert f["ConservativeRestoration"] == {16}


def test_missing_report_predicts_nothing(tmp_path):
    (tmp_path / "A001.txt").write_text("Destructive caries involving tooth 36.")
    p = sf.predictions(tmp_path, ["A001", "A002"])
    assert len(p) == 2 * 32 * len(T)
    assert p.loc[(p.case_id == "A001") & (p.fdi == 36) & (p.finding_type == "Caries"), "pred"].item() == 1
    assert p.loc[p.case_id == "A002", "pred"].sum() == 0


def _d(rows):
    return pd.DataFrame(rows, columns=["case_id", "fdi", "finding_type", "y", "pred"])


def test_pooled_and_per_case():
    rows = [("C1", 11, "Caries", 1, 1), ("C1", 12, "Caries", 0, 1), ("C2", 11, "Caries", 1, 0),
            ("C3", 11, "Caries", 0, 0)]
    d = _d(rows)
    r = sf.pooled(d).set_index("finding_type")
    assert r.loc["Caries", "precision"] == 0.5 and r.loc["Caries", "recall"] == 0.5
    pc = sf.per_case_f1(d).set_index("finding_type")
    assert pc.loc["Caries", "cases"] == 2                       # C1, C2 have a positive label
    assert np.isclose(pc.loc["Caries", "per_case_f1"], (2 / 3 + 0) / 2)


def test_paired_bootstrap_identical_is_zero_and_detects_gain():
    rng = np.random.default_rng(0)
    rows_a, rows_b = [], []
    for c in range(30):
        for f in (11, 12):
            for t in T:
                y = int(rng.random() < 0.3)
                rows_a.append((f"C{c}", f, t, y, int(rng.random() < 0.3)))
                rows_b.append((f"C{c}", f, t, y, y))           # b is perfect
    a, b = _d(rows_a), _d(rows_b)
    same = sf.paired_bootstrap(a, a, n_boot=200)
    assert np.allclose(same[["diff_f1", "ci_low", "ci_high"]].to_numpy(), 0)
    gain = sf.paired_bootstrap(a, b, n_boot=200).set_index("finding_type")
    assert gain.loc["macro", "diff_f1"] > 0 and gain.loc["macro", "ci_low"] > 0


def test_unanswered_positives(tmp_path):
    (tmp_path / "C1_pred.json").write_text(json.dumps({"case_id": "C1", "teeth": {
        "tooth_35": {"detected": "yes"}, "tooth_36": {"detected": "no"}}}))
    lab = pd.DataFrame({"case_id": ["C1"] * 3, "fdi": [35, 36, 37], "finding_type": ["ProstheticDevice"] * 3,
                        "y": [1, 1, 0]})
    u = sf.unanswered_positives(lab, tmp_path)
    assert u["ProstheticDevice"] == {"positives": 2, "at_unanswered_positions": 1}


def test_crown_only_and_breakdowns():
    d = _d([("C1", 34, "ProstheticDevice", 1, 1), ("C1", 36, "ProstheticDevice", 1, 0),
            ("C1", 11, "ProstheticDevice", 0, 1), ("C1", 26, "EndodonticTreatment", 1, 1),
            ("C1", 26, "PeriapicalLesion", 1, 1), ("C1", 11, "EndodonticTreatment", 0, 0),
            ("C1", 11, "PeriapicalLesion", 0, 1)])
    kinds = {("C1", 34): {"Crown"}, ("C1", 36): {"FixedBridge"}}
    c = sf.crown_only(d, kinds)
    assert set(zip(c.fdi, c.y)) == {(34, 1), (11, 0)}                    # bridge-only positive 36 left out
    h = sf.hits_by_prosthesis_type(d, kinds).set_index("prosthesis_type")
    assert h.loc["Crown", "hits"] == 1 and h.loc["FixedBridge", "hits"] == 0
    p = sf.periapical_by_root_filling(d).set_index("subset")
    assert p.loc["root_filled", "f1"] == 1.0 and p.loc["not_root_filled", "predicted"] == 1


def test_per_case_f1_uses_cases_with_a_positive():
    d = _d([("C1", 11, "Caries", 1, 1), ("C2", 11, "Caries", 0, 1), ("C3", 11, "Caries", 0, 0)])
    pc = sf.per_case_f1(d).set_index("finding_type")
    assert pc.loc["Caries", "cases"] == 1 and pc.loc["Caries", "per_case_f1"] == 1.0
