"""Audit V8 in external/odin2026/vqa/code/run_vqa_inference.py: failed calls (synthetic calls, no model, no data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "odin2026" / "vqa" / "code"))
rvi = pytest.importorskip("run_vqa_inference")


def _jobs():
    def ok(v):
        return lambda: {"k": v}

    def bad():
        raise RuntimeError("server said no")
    return [("a", ok(1)), ("b", bad), ("c", ok(3))]


@pytest.mark.parametrize("workers", [1, 4])
def test_failures_are_recorded_and_order_kept(workers):
    failed: list = []
    res = rvi.run_calls_concurrently(_jobs(), workers, progress_every=0, failures=failed)
    assert res == [{"k": 1}, {}, {"k": 3}]
    assert failed == [("b", "server said no")]


@pytest.mark.parametrize("workers", [1, 4])
def test_default_unchanged_without_failure_list(workers):
    assert rvi.run_calls_concurrently(_jobs(), workers, progress_every=0) == [{"k": 1}, {}, {"k": 3}]


def _record():
    img = {"images": ["x.png"], "captions": [], "questions": []}
    return {"case_id": "P999", "dental_elements": {"tooth_11": img, "tooth_16": img}}


def _fake_infer(client, model, call_data, *a, label="", **k):
    if label == "tooth 16":
        raise RuntimeError("timeout")
    return {"x": 1}


def test_strict_case_with_a_failed_call_gets_no_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(rvi, "STRICT_CALLS", True)
    monkeypatch.setattr(rvi, "CALL_FAILURES", [])
    monkeypatch.setattr(rvi, "infer_call", _fake_infer)
    pred = rvi.process_case(None, "m", _record(), str(tmp_path), debug=False, max_concurrency=2)
    assert not (tmp_path / "P999_pred.json").exists()
    rec = json.loads((tmp_path / "P999_pred.failed.json").read_text())
    assert rec["call_status"]["failed"] == [{"call": "tooth 16", "error": "timeout"}]
    assert rvi.CALL_FAILURES == [("P999", 1)] and pred["call_status"]["failed"]


def test_default_writes_the_failed_tooth_as_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(rvi, "STRICT_CALLS", False)
    monkeypatch.setattr(rvi, "CALL_FAILURES", [])
    monkeypatch.setattr(rvi, "infer_call", _fake_infer)
    rvi.process_case(None, "m", _record(), str(tmp_path), debug=False, max_concurrency=2)
    pred = json.loads((tmp_path / "P999_pred.json").read_text())
    assert pred["teeth"]["tooth_16"] == {"detected": "yes"}          # submitted behaviour: failure looks like a read
    assert "call_status" not in pred and rvi.CALL_FAILURES == []


def test_strict_missing_images_count_as_a_failed_call(monkeypatch):
    monkeypatch.setattr(rvi, "STRICT_CALLS", True)
    monkeypatch.setattr(rvi, "build_call_prompt", lambda *a, **k: (None, None))
    with pytest.raises(RuntimeError, match="no images found on disk"):
        rvi.infer_call(None, "m", {}, "sys", "user", label="tooth 11")


# ---- audit V7: optional per-request decoding seed
class _FakeClient:
    def __init__(self):
        self.kwargs = []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.kwargs.append(kw)

        class _M:
            content = '{"a": 1}'
            reasoning_content = None

        class _C:
            message = _M()
            finish_reason = "stop"

        class _R:
            choices = (_C(),)
        return _R()


def test_decode_seed_off_by_default(monkeypatch):
    monkeypatch.setattr(rvi, "DECODE_SEED", "")
    c = _FakeClient()
    rvi.call_vllm(c, "m", "sys", [{"type": "text", "text": "q"}])
    assert "seed" not in c.kwargs[0]


def test_decode_seed_replayable_and_fresh_on_resend(monkeypatch):
    monkeypatch.setattr(rvi, "DECODE_SEED", "7")
    c = _FakeClient()
    for resend in (0, 0, 1):
        rvi.call_vllm(c, "m", "sys", [{"type": "text", "text": "q"}], resend=resend)
    rvi.call_vllm(c, "m", "sys", [{"type": "text", "text": "other question"}])
    s = [k["seed"] for k in c.kwargs]
    assert s[0] == s[1] and s[2] != s[0] and s[3] != s[0] and all(0 <= x < 2 ** 31 for x in s)
