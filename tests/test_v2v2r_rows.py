"""Synthetic test of partialref.baseline.v2v2r_rows (made-up cases and files, no real data)."""

from __future__ import annotations

import json

import pytest

from partialref.baseline import v2v2r_rows as V


def _questions(tmp, case, tmpdir="/tmp/vqarun_x1"):
    d = tmp / "q" / case
    (d / "images").mkdir(parents=True)
    for n in ("pano.png", "t11.png"):
        (d / "images" / n).write_bytes(b"")
    rec = {"case_id": case,
           "global": {"pano": {"images": {"pano": f"{tmpdir}/out/images/pano.png"}}},
           "dental_elements": {"tooth_11": {"images": {"ax": f"{tmpdir}/out/images/t11.png", "co": None}}}}
    (d / "qa_pairs.jsonl").write_text(json.dumps(rec) + "\n")


def _setup(tmp):
    for c in ("X1", "X2", "X3"):
        _questions(tmp, c)
    (tmp / "gt_train").mkdir()
    (tmp / "validate" / "gt").mkdir(parents=True)
    (tmp / "gt_train" / "X1_gt.json").write_text("{}")
    (tmp / "validate" / "gt" / "X2_gt.json").write_text("{}")
    (tmp / "schema.json").write_text('{"s": 1}')


def test_assemble(tmp_path):
    _setup(tmp_path)
    res = V.assemble(tmp_path / "q", ["X1", "X2", "X3", "X4"], tmp_path / "gt_train", tmp_path / "validate" / "gt",
                     tmp_path / "schema.json", tmp_path / "rows")
    assert res["payload_cases"] == 3 and res["images_rewritten"] == 6
    assert res["missing_questions"] == ["X4"] and res["missing_gt"] == ["X3"]
    assert res["gt_from_train"] == 1 and res["gt_from_val"] == ["X2"]
    recs = [json.loads(ln) for ln in (tmp_path / "rows" / "qa_pairs.jsonl").read_text().splitlines()]
    assert recs[0]["dental_elements"]["tooth_11"]["images"] == {"ax": "X1/images/t11.png", "co": None}
    assert recs[0]["global"]["pano"]["images"]["pano"] == "X1/images/pano.png"
    assert (tmp_path / "rows" / "gt" / "X2_gt.json").resolve() == (tmp_path / "validate" / "gt" / "X2_gt.json").resolve()
    assert (tmp_path / "rows" / "SCHEMA.sha256").read_text().split()[0] == V.sha256_file(tmp_path / "schema.json")


def test_rewrite_refuses_missing_image(tmp_path):
    _questions(tmp_path, "X1")
    (tmp_path / "q" / "X1" / "images" / "t11.png").unlink()
    rec = json.loads((tmp_path / "q" / "X1" / "qa_pairs.jsonl").read_text())
    with pytest.raises(FileNotFoundError):
        V.rewrite_images(rec, "X1", tmp_path / "q")


def test_count_groups(tmp_path):
    _setup(tmp_path)
    V.assemble(tmp_path / "q", ["X1", "X2"], tmp_path / "gt_train", tmp_path / "validate" / "gt",
               tmp_path / "schema.json", tmp_path / "rows")
    (tmp_path / "ev").mkdir()
    (tmp_path / "ev" / "X1_pred.json").write_text("{}")
    rows = [{"case_id": "X1", "fdi": 11, "target": {"t": {"visual_evidence": "band"}}},
            {"case_id": "X1", "call_key": "pano", "target": {"m": {"visual_evidence": ""}}},
            {"case_id": "X2", "fdi": 11, "target": {"t": {"visual_evidence": ""}}}]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = V.count(tmp_path / "r.jsonl", tmp_path / "rows" / "gt", tmp_path / "ev")
    assert res["as_arm6"] == {"cases": 1, "tooth_rows": 1, "tooth_ev_prose": 1, "arch_rows": 1, "arch_ev_empty": 1}
    assert res["val"] == {"cases": 1, "tooth_rows": 1, "tooth_ev_empty": 1}
    assert res["total"] == {"cases": 2, "rows": 3}
