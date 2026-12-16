"""Step 4 change C switches in external/odin2026/vqa/code (VQA_CLASSIFIER_FINAL + VQA_FINAL_SCORES in source_rules /
postprocess_pred, VQA_RENDER_FIVE in synthesize_report). Synthetic predictions only, no model, no data."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "odin2026" / "vqa" / "code"))
T = {"ConservativeRestoration": 0.5, "ProstheticDevice": 0.5, "EndodonticTreatment": 0.5, "PeriapicalLesion": 0.5,
     "Caries": 0.5}


@pytest.fixture(autouse=True)
def _restore_modules():
    """Reloaded modules keep the switch values read at import: reload them with the switches unset afterwards, so
    other tests see the submitted behaviour."""
    yield
    import os
    saved = {k: os.environ.pop(k) for k in ("VQA_CLASSIFIER_FINAL", "VQA_FINAL_SCORES", "VQA_RENDER_FIVE")
             if k in os.environ}
    for name in ("source_rules", "synthesize_report"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    sys.modules["source_rules"]._FINAL_CACHE.clear()
    os.environ.update(saved)


def _tooth(fdi, **kw):
    m = {"with_fillings": False, "with_full_crown": False, "with_endo": False, "with_caries": False,
         "with_post_and_core": False, "is_remnant": False}
    m.update({k: v for k, v in kw.items() if k in m})
    return {"detected": "yes", f"tooth_{fdi}_morphology": m,
            f"tooth_{fdi}_endodontic_treatment": {"periapical_lesion": kw.get("peri", False)}}


def _load(monkeypatch, tmp_path, final: bool, render: bool, scores: dict | None = None):
    for k in ("VQA_CLASSIFIER_FINAL", "VQA_FINAL_SCORES", "VQA_RENDER_FIVE"):
        monkeypatch.delenv(k, raising=False)
    if final:
        (tmp_path / "t.json").write_text(json.dumps(T))
        (tmp_path / "s.json").write_text(json.dumps(scores or {}))
        monkeypatch.setenv("VQA_CLASSIFIER_FINAL", str(tmp_path / "t.json"))
        monkeypatch.setenv("VQA_FINAL_SCORES", str(tmp_path / "s.json"))
    if render:
        monkeypatch.setenv("VQA_RENDER_FIVE", "1")
    sr = importlib.reload(importlib.import_module("source_rules"))
    sr._FINAL_CACHE.clear()
    syn = importlib.reload(importlib.import_module("synthesize_report"))
    return sr, syn


def _p(**t):
    return {f"ConservativeRestoration": t.get("fill", 0.0), "ProstheticDevice": t.get("crown", 0.0),
            "EndodonticTreatment": t.get("endo", 0.0), "PeriapicalLesion": t.get("peri", 0.0), "Caries": t.get("car", 0.0)}


def test_switches_off_are_submitted(monkeypatch, tmp_path):
    sr, syn = _load(monkeypatch, tmp_path, final=False, render=False)
    assert not sr.classifier_final_on() and not syn.RENDER_FIVE
    assert syn.render_morphology_findings([{"fdi": 36, "morphology": {"caries": True}}], True) == []
    assert syn.render_endodontic_summary({"teeth": [36], "periapical_teeth": [36]}, True) == \
        ["Endodontic treatment involving teeth 36."]
    out = syn.render_restoration_summary({"groups": {"crown": [11], "fillings": [36]}}, True)
    assert len(out) == 1 and out[0].startswith("Conservative composite restoration(s)")
    s, _ = sr.apply({"mandible": {}, "maxilla": {}}, {"case_id": "X", "teeth": {}}, {"structured": {}})
    assert "classifier_final" not in s["source_rules"]["applied"]


def test_render_five(monkeypatch, tmp_path):
    _, syn = _load(monkeypatch, tmp_path, final=False, render=True)
    assert syn.render_morphology_findings([{"fdi": 36, "morphology": {"caries": True}}], True)[0].startswith(
        "Destructive caries involving tooth 36")
    assert syn.render_morphology_findings([{"fdi": 36, "morphology": {"caries": True}}], False) == []   # fail closed
    e = syn.render_endodontic_summary({"teeth": [36], "periapical_teeth": [36, 37]}, True)
    assert e[1] == "Periapical lesions at teeth 36 and 37."
    assert syn.render_endodontic_summary({"periapical_teeth": [36]}, True) == ["Periapical lesion at tooth 36."]
    r = syn.render_restoration_summary({"groups": {"crown": [11], "fillings": [36], "post_and_core": [12]}}, True)
    assert r[0].startswith("Prosthetic crown(s) on tooth 11") and len(r) == 2


def test_classifier_final_pred(monkeypatch, tmp_path):
    scores = {"X": {"36": _p(fill=0.9, endo=0.7, peri=0.6), "37": _p(crown=0.8, car=0.9)}}
    sr, _ = _load(monkeypatch, tmp_path, final=True, render=True, scores=scores)
    pred = {"case_id": "X", "teeth": {"tooth_36": _tooth(36, with_post_and_core=True, with_caries=True),
                                      "tooth_37": _tooth(37, with_fillings=True),
                                      "tooth_38": {"detected": "no"}}}
    out = sr.classifier_final_pred(pred)
    m36, m37 = out["teeth"]["tooth_36"]["tooth_36_morphology"], out["teeth"]["tooth_37"]["tooth_37_morphology"]
    assert (m36["with_fillings"], m36["with_endo"], m36["with_caries"], m36["with_post_and_core"]) == (True, True, False, False)
    assert out["teeth"]["tooth_36"]["tooth_36_endodontic_treatment"]["periapical_lesion"] is True
    assert (m37["with_full_crown"], m37["with_caries"], m37["with_fillings"]) == (True, True, False)
    assert out["vqa_raw_five"]["36"]["with_post_and_core"] is True and out["vqa_raw_five"]["37"]["with_fillings"] is True
    assert pred["teeth"]["tooth_36"]["tooth_36_morphology"]["with_caries"] is True       # input untouched
    with pytest.raises(RuntimeError):
        sr.classifier_final_pred({"case_id": "X", "teeth": {"tooth_41": _tooth(41)}})    # answered, no score


def test_apply_classifier_final_rebuilds_lists(monkeypatch, tmp_path):
    scores = {"X": {"36": _p(fill=0.9, crown=0.9, endo=0.7, peri=0.6), "37": _p(car=0.9)}}
    sr, _ = _load(monkeypatch, tmp_path, final=True, render=True, scores=scores)
    pred = sr.classifier_final_pred({"case_id": "X", "teeth": {"tooth_36": _tooth(36), "tooth_37": _tooth(37)}})
    summary = {"mandible": {"endodontic_summary": {"teeth": [46]},
                            "restoration_summary": {"groups": {"crown": [46], "fillings": [47], "post_and_core": [45]}},
                            "tooth_findings": [{"fdi": 37, "restoration": "filling"}]},
               "maxilla": None}
    notes: list = []
    sr.apply_classifier_final(summary, pred, notes)
    mb = summary["mandible"]
    assert mb["endodontic_summary"]["teeth"] == [36] and mb["endodontic_summary"]["periapical_teeth"] == [36]
    assert mb["restoration_summary"]["groups"] == {"crown": [36], "fillings": [36], "post_and_core": []}
    f = {e["fdi"]: e for e in mb["tooth_findings"]}
    assert f[37]["morphology"]["caries"] is True and f[37]["restoration"] == "filling"
    assert f[36]["endodontic"]["periapical_lesion"] is True and f[36]["morphology"]["caries"] is False
    assert summary["maxilla"] is None                                                     # absent arch untouched


def test_absence_gate_covers_caries_and_periapical(monkeypatch, tmp_path):
    summary = lambda: {"mandible": {"endodontic_summary": {"teeth": [36, 37], "periapical_teeth": [36, 37]},
                                    "tooth_findings": [{"fdi": 36, "morphology": {"caries": True}},
                                                       {"fdi": 37, "morphology": {"caries": True}}]},
                       "maxilla": {}}
    sr, _ = _load(monkeypatch, tmp_path, final=False, render=False)            # submitted: the gate misses them
    s = summary(); sr._gate_on_absent(s, {36}, [])
    assert s["mandible"]["endodontic_summary"]["periapical_teeth"] == [36, 37]
    assert len(s["mandible"]["tooth_findings"]) == 2 and s["mandible"]["endodontic_summary"]["teeth"] == [37]
    sr, _ = _load(monkeypatch, tmp_path, final=False, render=True)             # VQA_RENDER_FIVE: covered
    s = summary(); sr._gate_on_absent(s, {36}, [])
    assert s["mandible"]["endodontic_summary"]["periapical_teeth"] == [37]
    assert [e["fdi"] for e in s["mandible"]["tooth_findings"]] == [37]
