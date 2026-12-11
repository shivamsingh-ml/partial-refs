"""Synthetic tests for the segmentation-outline path of partialref.perception.tooth_features (no real data)."""
import numpy as np

from partialref.perception import tooth_features as tf


def test_pred_labels_numbering_and_pulp():
    P = np.zeros((30, 20, 20), np.int16)
    P[2:12, 5:15, 5:15] = 11                 # tooth 11 (report numbering), pulp in its middle
    P[5:9, 8:12, 8:12] = tf.PRED_PULP
    P[16:26, 5:15, 5:15] = 21                # tooth 21, pulp touching its edge
    P[16:18, 9:11, 9:11] = tf.PRED_PULP
    P[29, 0, 0] = tf.PRED_PULP               # stray pulp voxel far from any tooth
    P[0, 0, 0] = 9                           # crown label kept
    L, info = tf.pred_labels(P, np.array([1.0, 1.0, 1.0]))
    assert set(np.unique(L[P == 11])) == {tf.mirror(11)}
    assert set(np.unique(L[P == 21])) == {tf.mirror(21)}
    assert set(np.unique(L[5:9, 8:12, 8:12])) == {100 + tf.mirror(11)}
    assert set(np.unique(L[16:18, 9:11, 9:11])) == {100 + tf.mirror(21)}
    assert L[29, 0, 0] == 0 and L[0, 0, 0] == 9
    assert info == {"pulp_vox": 64 + 8 + 1, "pulp_unassigned": 1}


def test_measure_reports_segmentation_numbers():
    rng = np.random.default_rng(0)
    I = rng.normal(1000, 50, (40, 30, 30)).astype(np.float32)
    P = np.zeros(I.shape, np.int16)
    P[:, :, :] = 1                           # jaw bone everywhere around
    P[5:30, 10:20, 10:20] = 36
    P[12:20, 13:17, 13:17] = tf.PRED_PULP
    I[P == 36] = 2000
    L, info = tf.pred_labels(P, np.ones(3))
    rows = tf.measure("X001", I, L, np.ones(3), extra=info)
    assert len(rows) == 1 and rows[0]["fdi_report"] == 36 and rows[0]["pulp_vox"] == 128
    assert rows[0]["pulp_share"] > 0
