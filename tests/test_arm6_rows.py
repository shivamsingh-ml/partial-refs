"""Synthetic test of partialref.baseline.arm6_rows (made-up rows, no real data)."""

from __future__ import annotations

import json

from partialref.baseline import arm6_rows as A


def _tooth(case, fdi, ev, cap=None):
    return {"case_id": case, "fdi": fdi, "arch": "upper", "prefix": "p",
            "call": {"images": {"ax": f"img/{case}_{fdi}.png"}},
            "target": {f"tooth_{fdi}_x": {"visual_evidence": ev, "with_caries": False}},
            "mask": {f"tooth_{fdi}_x": {"visual_evidence": None if ev else "evidence", "with_caries": cap}},
            "supervised": (1 if cap is None else 0) + bool(ev),
            "masked": {"evidence": 0 if ev else 1, **({"capped": 1} if cap else {})}}


def _arch(case, key):
    return {"case_id": case, "call_key": key, "kind": "global", "prefix": "q",
            "call": {"images": {"pano": f"img/{case}_pano.png"}},
            "target": {"maxilla": {"visual_evidence": "", "scope": "partially_included"}},
            "mask": {"maxilla": {"visual_evidence": "evidence", "scope": None}},
            "supervised": 1, "masked": {"evidence": 1}}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_check_counts_and_differences(tmp_path):
    ref = [_tooth("X1", 11, ""), _tooth("X1", 12, ""), _arch("X1", "pano")]
    reb = [_tooth("X1", 11, "a radiopaque band"), _tooth("X1", 12, ""), _arch("X1", "pano")]
    _write(tmp_path / "ref.jsonl", ref)
    _write(tmp_path / "reb.jsonl", reb)
    res = A.check(tmp_path / "ref.jsonl", tmp_path / "reb.jsonl")
    assert res["same_row_order"] and res["rows_differing_outside_visual_evidence"] == 0
    assert res["rebuilt_counts"] == {"tooth_rows": 2, "arch_rows": 1, "tooth_ev_prose": 1, "tooth_ev_empty": 1,
                                     "arch_ev_prose": 0, "arch_ev_empty": 1}
    assert res["ref_ev_prose"] == 0 and res["duplicate_keys_rebuilt"] == 0
    # evidence-only bookkeeping that does not match the prose count is flagged
    bad = [dict(reb[0], supervised=1)] + reb[1:]
    _write(tmp_path / "bad.jsonl", bad)
    assert A.check(tmp_path / "ref.jsonl", tmp_path / "bad.jsonl")["fields_differing_outside_visual_evidence"] == {
        "supervised": 1}
    # a difference outside visual_evidence is found and named
    reb[1] = _tooth("X1", 12, "", cap="capped")
    _write(tmp_path / "reb.jsonl", reb)
    res = A.check(tmp_path / "ref.jsonl", tmp_path / "reb.jsonl")
    assert res["rows_differing_outside_visual_evidence"] == 1
    assert res["fields_differing_outside_visual_evidence"] == {"mask": 1, "supervised": 1, "masked": 1}
    # a missing row is counted
    _write(tmp_path / "reb.jsonl", reb[:2])
    res = A.check(tmp_path / "ref.jsonl", tmp_path / "reb.jsonl")
    assert res["rows_only_in_ref"] == 1 and not res["same_row_order"]


def test_stage_makes_placeholders_and_links(tmp_path):
    backup = tmp_path / "backup"
    (backup / "schema").mkdir(parents=True)
    (backup / "dataset/validate/images").mkdir(parents=True)
    (backup / "dataset/validate/images/V001_0000.nii.gz").symlink_to("/nonexistent/volume.nii.gz")  # dangling, as in the backup
    _write(tmp_path / "ref.jsonl", [_tooth("X1", 11, ""), _arch("X1", "pano"), _arch("X1", "sinus")])
    root = tmp_path / "root"
    schema = tmp_path / "schema_pinned.json"
    schema.write_text('{"a": 1}')
    info = A.stage(tmp_path / "ref.jsonl", backup, root, schema)
    assert {k: info[k] for k in ("image_paths", "placeholders_made", "validate_cases")} == {
        "image_paths": 2, "placeholders_made": 2, "validate_cases": 1}
    assert (root / "img/X1_11.png").stat().st_size == 0
    assert (root / "schema/schema.json").read_text() == '{"a": 1}'
    assert A.stage(tmp_path / "ref.jsonl", backup, root, schema)["placeholders_made"] == 0      # idempotent
