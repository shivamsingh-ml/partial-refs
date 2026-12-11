"""Step 4 change A in external/odin2026/vqa/code/run_vqa_inference.py: per-tooth classifier block in the tooth prompt
(synthetic calls and images, no model, no data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "odin2026" / "vqa" / "code"))
rvi = pytest.importorskip("run_vqa_inference")

SCORES = {"ConservativeRestoration": 0.823, "ProstheticDevice": 0.03, "EndodonticTreatment": 0.914,
          "PeriapicalLesion": 0.12, "Caries": 0.041}


def _call(tmp_path, scores=None):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    c = {"images": {"axial": str(img)}, "captions": {"axial": "cap"},
         "questions": {"output_schema": "{}", "questions": "Q?", "json_schema": {"type": "object"}}}
    if scores is not None:
        c["tooth_scores"] = scores
    return c


def _text(blocks):
    return blocks[-1]["text"]


def test_without_scores_prompt_is_the_submitted_one(tmp_path):
    extra = {"fdi": 36, "tooth_reading": "\n" + rvi.HOW_TO_READ_A_TOOTH}
    blocks, _ = rvi.build_call_prompt(_call(tmp_path), rvi.TOOTH_USER_TEMPLATE, extra_fmt=extra)
    submitted = rvi.TOOTH_USER_TEMPLATE.replace("{tooth_reading}{tooth_scores}", "{tooth_reading}")
    assert submitted != rvi.TOOTH_USER_TEMPLATE
    kw = {"output_schema": "{}", "questions": "Q?", "guidance": "", "n_images": 1,
          "images_intro": rvi.build_images_intro(["axial"]), "fdi_tags": rvi.build_fdi_tag_block(["axial"]), **extra}
    assert _text(blocks) == submitted.format(**kw)
    assert "PER-TOOTH CLASSIFIER" not in _text(blocks)


def test_with_scores_block_follows_tooth_reading(tmp_path):
    extra = {"fdi": 36, "tooth_reading": "\n" + rvi.HOW_TO_READ_A_TOOTH}
    t = _text(rvi.build_call_prompt(_call(tmp_path, SCORES), rvi.TOOTH_USER_TEMPLATE, extra_fmt=extra)[0])
    assert ("filling 0.82 · crown, bridge or implant 0.03 · root canal filling 0.91 · periapical lesion 0.12 · "
            "caries 0.04") in t
    assert t.index("HOW TO READ A TOOTH") < t.index("PER-TOOTH CLASSIFIER") < t.index("OUTPUT SCHEMA")
    plain = _text(rvi.build_call_prompt(_call(tmp_path), rvi.TOOTH_USER_TEMPLATE, extra_fmt=extra)[0])
    assert t.replace(rvi.render_tooth_scores(SCORES), "") == plain       # the block is the only difference


def test_missing_type_raises(tmp_path):
    bad = {k: v for k, v in SCORES.items() if k != "Caries"}
    with pytest.raises(ValueError):
        rvi.build_call_prompt(_call(tmp_path, bad), rvi.TOOTH_USER_TEMPLATE, extra_fmt={"fdi": 36})


def test_attach_from_table():
    rec = {"case_id": "X1", "dental_elements": {"tooth_36": {"images": {}}, "tooth_37": {"images": {}}}}
    n = rvi.attach_tooth_scores(rec, {"X1": {"36": SCORES}, "X2": {"37": SCORES}})
    assert n == 1 and rec["dental_elements"]["tooth_36"]["tooth_scores"] == SCORES
    assert "tooth_scores" not in rec["dental_elements"]["tooth_37"]
    assert json.dumps(rec)                                                # stays serialisable
