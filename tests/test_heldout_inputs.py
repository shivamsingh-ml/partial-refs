"""Synthetic test for partialref.system.heldout_inputs (no real data)."""
import json

import pandas as pd
import pytest

from partialref.system import heldout_inputs as hi
from partialref.system.tooth_score_rows import TYPES


def _case(q, c):
    (q / c / "images").mkdir(parents=True)
    (q / c / "images" / f"{c}_t36.png").write_bytes(b"x")
    (q / c / "facts").mkdir()
    (q / c / "facts" / f"{c}.json").write_text("{}")
    rec = {"case_id": c, "global": {}, "dental_elements": {"tooth_36": {"images": {"a": f"/tmp/w/out/images/{c}_t36.png"}}}}
    (q / c / "qa_pairs.jsonl").write_text(json.dumps(rec) + "\n")


def _scores(cases, source="all_dev"):
    return pd.DataFrame([{"case_id": c, "fdi_report": 36, "finding_type": t, "p": 0.5, "source": source}
                         for c in cases for t in TYPES])


def test_build(tmp_path):
    q = tmp_path / "q"
    for c in ("A001", "P900"):
        _case(q, c)
    info = hi.build(q, _scores(["A001", "P900", "P001"]), ["A001", "P900"], tmp_path / "out")
    assert info["images"] == 2 and info["cases_with_scores"] == 2 and info["scored_teeth"] == 2
    rec = json.loads((tmp_path / "out" / "qa_pairs.jsonl").read_text().splitlines()[0])
    assert rec["dental_elements"]["tooth_36"]["images"]["a"] == "A001/images/A001_t36.png"
    assert (tmp_path / "out" / "facts" / "P900.json").is_symlink()
    assert set(json.loads((tmp_path / "out" / "tooth_scores.json").read_text())) == {"A001", "P900"}


def test_fold_scores_rejected_and_missing_case_stops(tmp_path):
    q = tmp_path / "q"
    _case(q, "A001")
    with pytest.raises(SystemExit):
        hi.build(q, _scores(["A001"], source="fold0"), ["A001"], tmp_path / "o1")
    with pytest.raises(SystemExit):
        hi.build(q, _scores(["A001", "A002"]), ["A001", "A002"], tmp_path / "o2")


def test_imaged_tooth_without_score_stops(tmp_path):
    q = tmp_path / "q"
    _case(q, "A001")
    s = _scores(["A001"]).assign(fdi_report=37)            # scored tooth 37, imaged tooth 36
    with pytest.raises(SystemExit):
        hi.build(q, s, ["A001"], tmp_path / "o")
