"""Synthetic tests for partialref.system.score_extras (no real data)."""
import numpy as np
import pandas as pd

from partialref.metrics.corrected import p_present_given_unmentioned
from partialref.perception.tooth_classifier import TYPES, _author, tooth_labels
from partialref.system import score_extras as se
from partialref.system.score_final import POSITIONS


def _synthetic_reports():
    # two cases: C1 read by authors 1 and 2, C2 by author 1 only; author 2 is silent on Caries
    reps = pd.DataFrame({"case_id": ["P001", "P001", "P002"], "report_id": ["r1", "r2", "r3"],
                         "report_x": [1, 2, 1]})
    inst = pd.DataFrame({"case_id": ["P001", "P001", "P001", "P002", "P001"],
                         "report_id": ["r1", "r2", "r1", "r3", "r2"],
                         "finding_type": ["Caries", "Caries", "EndodonticTreatment", "Caries", "EndodonticTreatment"],
                         "slot": ["36", "36", "16", "11", "16"]})
    return reps, inst


def test_counts_match_tooth_labels():
    reps, inst = _synthetic_reports()
    silent = {("P", _author(2), "Caries")}
    cnt = se.counts_from(reps, inst, silent)
    teeth = pd.DataFrame([{"case_id": c, "fdi_report": f} for c in ("P001", "P002") for f in POSITIONS])
    lab = tooth_labels(teeth, reps, inst, silent).rename(columns={"fdi_report": "fdi"})
    lab = lab.melt(id_vars=["case_id", "fdi"], value_vars=TYPES, var_name="finding_type", value_name="y").dropna()
    m = cnt.merge(lab, on=["case_id", "fdi", "finding_type"], how="outer", validate="one_to_one")
    assert not m.isna().any().any()
    assert ((m["k"] >= 1).astype(int) == m["y"]).all()
    c = cnt.set_index(["case_id", "fdi", "finding_type"])
    assert c.loc[("P001", 36, "Caries"), "n"] == 1 and c.loc[("P001", 36, "Caries"), "k"] == 1   # author 2 silent
    assert c.loc[("P001", 16, "EndodonticTreatment"), "n"] == 2
    assert c.loc[("P001", 16, "EndodonticTreatment"), "k"] == 2


def test_fit_rates_recovers_simulated_values():
    rng = np.random.default_rng(1)
    p, pi, rows = 0.1, 0.6, []
    for i in range(4000):
        n = 2 if i % 2 else 1
        present = rng.random() < p
        k = int(rng.binomial(n, pi)) if present else 0
        for t in TYPES:
            rows.append((f"C{i}", 11, t, n, k))
    r = se.fit_rates(pd.DataFrame(rows, columns=["case_id", "fdi", "finding_type", "n", "k"]))
    assert np.allclose(r["p"], p, atol=0.02) and np.allclose(r["pi"], pi, atol=0.06)


def test_corrected_table_credits_unmatched_with_q0():
    rates = pd.DataFrame({"finding_type": TYPES, "p": 0.2, "pi": 0.5})
    d = pd.DataFrame({"case_id": ["C1"] * 4, "fdi": [11, 12, 13, 14], "finding_type": "Caries",
                      "y": [1, 0, 0, 0], "pred": [1, 1, 1, 0], "n": [1, 1, 2, 2]})
    t = se.corrected_table(d, rates).set_index("finding_type").loc["Caries"]
    q = p_present_given_unmentioned(0.2, 0.5, 1) + p_present_given_unmentioned(0.2, 0.5, 2)
    assert t["matched"] == 1 and t["unmatched"] == 2 and np.isclose(t["precision_raw"], 1 / 3)
    assert np.isclose(t["precision_corrected"], (1 + q) / 3)


def test_choose_cutoff_and_outline_truth():
    feats = pd.DataFrame({"case_id": ["P001"] * 4, "fdi_report": [11, 12, 13, 14],
                          "prosthetic_label_near_crown": [0.0, 0.005, 0.3, 0.15], "error": [None] * 4})
    lab = pd.DataFrame({"case_id": ["P001"] * 4, "fdi": [11, 12, 13, 14], "finding_type": "ProstheticDevice",
                        "y": [0, 0, 1, 1]})
    cut, tab = se.choose_cutoff(feats, lab)
    assert cut in (0.01, 0.02, 0.05, 0.10) and tab.loc[tab["cutoff"] == cut, "f1"].item() == 1.0
    tr = se.outline_truth(feats, cut).set_index("fdi")
    assert list(tr["y"]) == [0, 0, 1, 1] and (tr["finding_type"] == "ProstheticDevice").all()


def test_breakdowns_by_centre_and_reads():
    d = pd.DataFrame({"case_id": ["P001", "F001", "F002"], "fdi": 11, "finding_type": "Caries",
                      "y": [1, 1, 0], "pred": [1, 0, 1]})
    b = se.breakdowns(d, {"P001": 2, "F001": 1, "F002": 1})
    car = b[b["finding_type"] == "Caries"].set_index(["breakdown", "group"])
    assert car.loc[("centre", "P"), "recall"] == 1.0 and car.loc[("centre", "F"), "recall"] == 0.0
    assert car.loc[("reads", "multi"), "cases"] == 1 and car.loc[("reads", "single"), "cases"] == 2
