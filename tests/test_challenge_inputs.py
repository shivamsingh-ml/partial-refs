"""Synthetic tests for partialref.system.challenge_inputs (no real data)."""
import json
import sys
from pathlib import Path

from partialref.system import challenge_inputs as ci

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external/odin2026/vqa/code"))
import split_dataset_v03 as v2v2r


def test_order_matches_v2v2r_and_numeric(tmp_path):
    names = ["cbct_30_1531.txt", "cbct_14_432.txt", "cbct_9_77.txt"]
    ps = [Path(n) for n in names]
    assert sorted(ps, key=ci.report_sort_key) == sorted(ps, key=v2v2r.report_sort_key)
    assert [p.name for p in sorted(ps, key=ci.report_sort_key)] == ["cbct_9_77.txt", "cbct_14_432.txt", "cbct_30_1531.txt"]


def test_build_references(tmp_path):
    tf4 = tmp_path / "tf4"
    for c, files in {"P001": {"cbct_30_1.txt": "second", "cbct_14_2.txt": "first"}, "A002": {"cbct_5_5.txt": "only"},
                     "F003": {}}.items():
        d = tf4 / c / "reports_en"
        d.mkdir(parents=True)
        for n, t in files.items():
            (d / n).write_text(t)
    info = ci.build_references(tf4, ["P001", "A002", "F003"], tmp_path / "refs")
    assert (tmp_path / "refs" / "P001_1.txt").read_text() == "first"
    assert (tmp_path / "refs" / "P001_2.txt").read_text() == "second"
    assert (tmp_path / "refs" / "A002_1.txt").read_text() == "only"
    assert info["cases_without_reports"] == ["F003"] and info["files"] == 3 and info["cases_with_2plus"] == 1
    assert json.loads((tmp_path / "refs_manifest.json").read_text())["mapping"]["P001_1.txt"] == "cbct_14_2.txt"


def test_rank2_puts_the_other_reader_first(tmp_path):
    tf4 = tmp_path / "tf4"
    for c, files in {"P001": {"cbct_30_1.txt": "second", "cbct_14_2.txt": "first"}, "A002": {"cbct_5_5.txt": "only"}}.items():
        d = tf4 / c / "reports_en"
        d.mkdir(parents=True)
        for n, t in files.items():
            (d / n).write_text(t)
    info = ci.build_references(tf4, ["P001", "A002"], tmp_path / "refs2", rank=2)
    assert (tmp_path / "refs2" / "P001_1.txt").read_text() == "second"
    assert not (tmp_path / "refs2" / "P001_2.txt").exists() and not (tmp_path / "refs2" / "A002_1.txt").exists()
    assert info["cases_without_reports"] == ["A002"] and info["files"] == 1
