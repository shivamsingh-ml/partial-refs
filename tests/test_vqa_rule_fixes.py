"""Audit V10 fixes in external/odin2026/vqa/code (postprocess_pred.py, source_rules.py): synthetic summaries only.
Each fix is off by default (submitted behaviour); every test checks both settings."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "odin2026" / "vqa" / "code"))
sr = pytest.importorskip("source_rules")
pp = pytest.importorskip("postprocess_pred")


# ---- (a) one "not_included" answer deletes a maxilla the mask carries
def _pred_maxilla_not_included():
    return {"case_id": "P999", "global": {"maxilla_scope": {"maxilla_included": "not_included"}},
            "teeth": {f"tooth_{f}": {"detected": "yes"} for f in (11, 16, 21, 36, 46)}}


@pytest.mark.parametrize("fix", [False, True])
def test_mask_keeps_maxilla(monkeypatch, fix):
    calls = []
    orig = pp.drop_excluded_maxilla
    monkeypatch.setattr(pp, "drop_excluded_maxilla", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    monkeypatch.setattr(pp, "MASK_KEEPS_MAXILLA", fix)
    pp.postprocess_prediction(_pred_maxilla_not_included(), quiet=True)
    assert bool(calls) is (not fix)


def test_mask_keeps_maxilla_never_overrides_a_mask_without_maxilla(monkeypatch):
    calls = []
    orig = pp.drop_excluded_maxilla
    monkeypatch.setattr(pp, "drop_excluded_maxilla", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    monkeypatch.setattr(pp, "MASK_KEEPS_MAXILLA", True)
    pred = _pred_maxilla_not_included()
    pred["teeth"] = {"tooth_36": {"detected": "yes"}}                 # no upper tooth in the mask
    pp.postprocess_prediction(pred, quiet=True)
    assert calls


# ---- (b) absent-teeth pattern left stale after the list is rewritten
@pytest.mark.parametrize("fix", [False, True])
def test_absent_pattern_rederived(monkeypatch, fix):
    monkeypatch.setattr(sr, "FIX_ABSENT_PATTERN", fix)
    summary = {"mandible": {"arch_findings": {"absent_teeth": {"pattern": "quadrant_edentulous_one", "quadrant": "III",
                                                               "teeth": list(range(31, 39))}}},
               "maxilla": {"arch_findings": {"absent_teeth": {"pattern": "none"}}}}
    sr.apply_absent(summary, {"structured": {"teeth_absent": [36]}}, [])
    block = summary["mandible"]["arch_findings"]["absent_teeth"]
    assert block["teeth"] == [36]
    if fix:
        assert block["pattern"] != "quadrant_edentulous_one" and "quadrant" not in block
    else:
        assert block["pattern"] == "quadrant_edentulous_one"                # submitted: stale pattern


# ---- (c) an impacted canine deleted by the wisdom-only impaction rule
@pytest.mark.parametrize("fix", [False, True])
def test_nonwisdom_impaction_kept(monkeypatch, fix):
    monkeypatch.setattr(sr, "FIX_KEEP_NONWISDOM_IMPACTION", fix)
    summary = {"maxilla": {"impacted_teeth": [{"tooth": 13, "impacted": "mesial"}]}, "mandible": {}}
    sr.apply_impaction(summary, {"global": {}, "teeth": {}}, [])
    assert [e["tooth"] for e in summary["maxilla"]["impacted_teeth"]] == ([13] if fix else [])


# ---- (d) a mask with no crowns / implants lets every VLM claim through
@pytest.mark.parametrize("fix", [False, True])
def test_mask_none_crowns(monkeypatch, fix):
    monkeypatch.setattr(sr, "FIX_MASK_NONE_PROSTHETICS", fix)
    summary = {"mandible": {"restoration_summary": {"groups": {"crown": [36]}}}}
    sr.apply_restorations(summary, {"teeth": {}}, {"structured": {"crowns": []}}, [])
    assert summary["mandible"]["restoration_summary"]["groups"]["crown"] == ([] if fix else [36])


@pytest.mark.parametrize("fix", [False, True])
def test_mask_none_implants(monkeypatch, fix):
    monkeypatch.setattr(sr, "FIX_MASK_NONE_PROSTHETICS", fix)
    summary = {"mandible": {"prosthetics": {"implants": [{"fdi_number": 36}]}}}
    sr.apply_implants(summary, {"structured": {"implants": []}}, [])
    assert len(summary["mandible"]["prosthetics"]["implants"]) == (0 if fix else 1)


def test_mask_none_needs_the_list_in_the_facts(monkeypatch):
    monkeypatch.setattr(sr, "FIX_MASK_NONE_PROSTHETICS", True)
    summary = {"mandible": {"restoration_summary": {"groups": {"crown": [36]}},
                            "prosthetics": {"implants": [{"fdi_number": 36}]}}}
    sr.apply_restorations(summary, {"teeth": {}}, {"structured": {}}, [])      # facts without the lists
    sr.apply_implants(summary, {"structured": {}}, [])
    assert summary["mandible"]["restoration_summary"]["groups"]["crown"] == [36]
    assert len(summary["mandible"]["prosthetics"]["implants"]) == 1
