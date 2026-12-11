"""Step 4 inputs: change B mask rule (build_sft_targets.is_unread), reader coverage, scores on rows. Synthetic only."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "odin2026" / "vqa" / "code"))
B = pytest.importorskip("build_sft_targets")

from partialref.system import reader_coverage as rc  # noqa: E402
from partialref.system import tooth_score_rows as tsr  # noqa: E402


def test_is_unread_only_absent_values_of_uncovered_types():
    k = "tooth_{fdi}_morphology.with_caries"
    assert B.is_unread(k, False, set())
    assert not B.is_unread(k, True, set())                     # a reported finding is never masked
    assert not B.is_unread(k, None, set())
    assert not B.is_unread(k, False, {"Caries"})               # someone who writes about caries read it
    assert not B.is_unread(k, False, None)                     # change B off
    assert not B.is_unread("tooth_{fdi}_eruption.eruption_state", "absent", set())   # not mapped
    assert B.is_unread("implants_mandible.implants", [], {"Caries"})
    assert B.is_unread("implants_maxilla.quadrant_1_implant_count", 0, set())
    assert not B.is_unread("implants_maxilla.quadrant_1_implant_count", 2, set())
    assert not B.is_unread("implants_mandible.quadrant_1_implant_count", 0, set())   # wrong quadrant: not a field
    assert B.UNREAD_TYPES["tooth_{fdi}_morphology.with_post_and_core"] == "ProstheticDevice"
    assert B.UNREAD_TYPES["bone_quality_maxilla.present"] == "PathologicalLesion"


def test_coverage_union_over_reports_and_silence_rule():
    prof = pd.DataFrame([
        # author 1 at P: silent on Caries (enough data, rate_hi < 0.1); author 2 at P: writes about Caries
        {"centre": "P", "author": 1, "finding_type": "Caries", "both": 5, "only_partner": 10, "rate_hi": 0.05},
        {"centre": "P", "author": 2, "finding_type": "Caries", "both": 8, "only_partner": 4, "rate_hi": 0.9},
        {"centre": "P", "author": 1, "finding_type": "ProstheticDevice", "both": 2, "only_partner": 3, "rate_hi": 0.01},
    ])
    reps = pd.DataFrame({"case_id": ["P001", "P002", "P002"], "report_x": [1.0, 1.0, 2.0]})
    cov = rc.coverage(reps, prof, ["P001", "P002", "P003"], min_n=10)
    assert cov["P001"] == ["ProstheticDevice"]                 # silent on caries; too little data to call silent on PD
    assert cov["P002"] == ["Caries", "ProstheticDevice"]       # author 2 covers caries
    assert cov["P003"] == []                                   # no report


def test_scores_on_rows():
    s = pd.DataFrame([{"case_id": "P001", "fdi_report": 36, "finding_type": t, "p": 0.123456} for t in tsr.TYPES]
                     + [{"case_id": "P001", "fdi_report": 37, "finding_type": "Caries", "p": 0.5}])  # incomplete
    t = tsr.score_table(s)
    assert list(t) == ["P001"] and list(t["P001"]) == ["36"] and t["P001"]["36"]["Caries"] == 0.1235
    rows = [{"case_id": "P001", "fdi": 36, "call": {}}, {"case_id": "P001", "fdi": 37, "call": {}},
            {"case_id": "P001", "kind": "arch", "call_key": "x", "call": {}}]
    n = tsr.score_rows(rows, t)
    assert n == {"tooth_rows": 2, "scored": 1, "arch_rows": 1}
    assert "tooth_scores" in rows[0]["call"] and "tooth_scores" not in rows[1]["call"]
