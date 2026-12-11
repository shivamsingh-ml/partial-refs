"""Synthetic tests for partialref.baseline.merge_check (no real data)."""
import json

from partialref.baseline import merge_check as mc


def _row(case, fdi, target, mask, kind=None):
    r = {"case_id": case, "fdi": fdi, "target": target, "mask": mask, "call": {}}
    if kind:
        r["kind"], r["call_key"] = kind, "pano_x"
        r.pop("fdi")
    return r


def _write(d, name, items):
    (d / name).write_text("".join(json.dumps(x) + "\n" for x in items))


def test_select_and_compare(tmp_path):
    t = {"tooth_11_m": {"visual_evidence": "x", "a": True, "b": False, "c": "y"}}
    m = {"tooth_11_m": {"visual_evidence": "evidence", "c": "refused"}}      # supervised: a, b
    rows = [_row("X1", 11, t, m), _row("X1", 12, t, m), _row("X1", None, t, m, kind="arch"), _row("X2", 11, t, m)]
    _write(tmp_path, "all.jsonl", rows)
    sel = mc.select(tmp_path / "all.jsonl", ["X1"], per_case=1, out=tmp_path / "d")
    assert [(r["case_id"], r.get("fdi"), r.get("kind")) for r in sel] == [("X1", 11, None), ("X1", None, "arch")]
    keys = [mc._key(r) for r in sel]
    same = {"tooth_11_m": {"visual_evidence": "other", "a": True, "b": False, "c": "z"}}
    flip = {"tooth_11_m": {"visual_evidence": "other", "a": False, "b": False}}
    _write(tmp_path / "d", "hf.jsonl", [{"key": k, "raw": "```json\n" + json.dumps(same) + "\n```"} for k in keys])
    _write(tmp_path / "d", "vllm.jsonl", [{"key": keys[0], "raw": json.dumps(flip), "n_prompt_served": 100},
                                          {"key": keys[1], "raw": "{bad", "n_prompt_served": 7}])
    _write(tmp_path / "d", "hf_base.jsonl", [{"key": keys[0], "raw": json.dumps(flip)}, {"key": keys[1], "raw": json.dumps(same)}])
    hf = [dict(json.loads(l), n_prompt=100) for l in (tmp_path / "d" / "hf.jsonl").read_text().splitlines()]
    _write(tmp_path / "d", "hf.jsonl", hf)
    res = mc.compare(tmp_path / "d")
    assert res["all"]["fields"] == 4                     # 2 supervised fields x 2 rows; evidence and masked left out
    assert res["all"]["hf_eq_target"] == 4
    assert res["all"]["vllm_eq_target"] == 1             # b on row 1; row 2 unparsed
    assert res["all"]["hf_eq_vllm"] == 1
    assert res["unparsed"] == {"hf": 0, "hf_base": 0, "vllm": 1}
    assert res["all"]["vllm_missing"] == 2
    assert res["by_kind"]["arch"]["fields"] == 2
    # adapter changed only field a of row 1 (hf True vs base False); vllm (False) disagrees with hf there
    assert res["adapter_changed"]["fields"] == 1 and res["adapter_changed"]["hf_eq_vllm"] == 0
    assert res["prompt_tokens_compared"] == 2 and res["prompt_tokens_equal"] == 1 and res["prompt_tokens_diff_max"] == 93
