"""Synthetic test of partialref.baseline.seg_numbering.classify (made-up label volumes)."""

from __future__ import annotations

import numpy as np

from partialref.baseline.seg_numbering import classify, position


def _vol(teeth=(33, 34, 35, 36)):
    ref = np.zeros((10, 10, 10 * len(teeth)), np.int16)
    for j, t in enumerate(teeth):                     # teeth side by side
        ref[2:8, 2:8, j * 10 + 1:j * 10 + 9] = t
    return ref


def test_position_continuous_across_midline():
    assert position(11) == 0 and position(21) == 1 and position(18) == -7 and position(28) == 8
    assert position(41) == 0 and position(31) == 1
    assert position(21) - position(11) == 1 and position(12) - position(11) == -1


def test_classes():
    ref = _vol()
    pred = ref.copy()
    pred[ref == 34] = 35            # 34 numbered as 35 ...
    pred[ref == 35] = 36            # ... and 35 as 36: a shift by one
    pred[ref == 36] = 9             # 36 labelled as crown
    pred[0, 0, 0:3] = 47            # a predicted tooth on background
    rows, extra = classify(ref, pred)
    by = {r["ref_tooth"]: r for r in rows}
    assert by[33]["class"] == "correct" and by[33]["dice_same_label"] == 1.0
    assert by[34]["class"] == "renumbered" and by[34]["pred_tooth"] == 35 and by[34]["offset"] == 1
    assert by[35]["class"] == "renumbered" and by[35]["offset"] == 1
    assert by[36]["class"] == "other_label" and by[36]["top_label"] == 9 and by[36]["top_frac"] == 1.0
    assert extra == [{"pred_tooth": 47, "pred_vox": 3, "ref_label_under": 0, "ref_frac": 1.0}]


def test_missed_merged_mirrored_midline():
    ref = _vol((11, 21, 33, 34))
    pred = ref.copy()
    pred[ref == 11] = 21            # 11 numbered as its neighbour across the midline, 21 correct -> merged
    pred[ref == 33] = 43            # mirror error, other side of the lower jaw
    pred[ref == 34] = 0             # missed (background)
    rows, _ = classify(ref, pred)
    by = {r["ref_tooth"]: r for r in rows}
    assert by[11]["class"] == "merged" and by[11]["offset"] is None
    assert by[33]["class"] == "renumbered" and by[33]["mirrored"] and by[33]["offset"] == position(43) - position(33)
    assert by[34]["class"] == "missed" and by[34]["top_label"] == 0
    pred2 = ref.copy()
    pred2[ref == 11] = 21
    pred2[ref == 21] = 22           # the whole pair shifted by one: 11 -> 21 is +1 across the midline
    rows2, _ = classify(ref, pred2)
    b2 = {r["ref_tooth"]: r for r in rows2}
    assert b2[11]["class"] == "renumbered" and b2[11]["offset"] == 1 and b2[21]["offset"] == 1


def test_extra_on_crown():
    ref = _vol((33,))
    ref[2:8, 2:8, 0] = 9            # reference crown slab
    pred = ref.copy()
    pred[ref == 9] = 34             # predicted tooth where the reference says crown
    _, extra = classify(ref, pred)
    assert extra[0]["pred_tooth"] == 34 and extra[0]["ref_label_under"] == 9
