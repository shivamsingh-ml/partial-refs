"""Synthetic test of audit S9 side outputs in external/odin2026/task1_inference.py (no real data, tiny CPU network).

Needs torch + nnunetv2 (the umamba2 environment); skipped elsewhere. Run there with
    ~/miniconda3/envs/umamba2/bin/python tests/test_s9_side_outputs.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nnunetv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "odin2026"))
import task1_inference as ti

C, F, PATCH = 4, 3, (8, 8, 8)


class _Net(torch.nn.Module):
    """features = relu(conv3x3(x)); output = decoder.seg_layers[-1](features), like the real decoder's last layer."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.enc = torch.nn.Conv3d(1, F, 3, padding=1)
        self.decoder = torch.nn.Module()
        self.decoder.seg_layers = torch.nn.ModuleList([torch.nn.Conv3d(F, C, 1)])

    def features(self, x):
        return torch.relu(self.enc(x))

    def forward(self, x):
        return self.decoder.seg_layers[-1](self.features(x))


def _predictor(side: bool, mirror: bool = True):
    p = ti.CustomPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirror,
                           perform_everything_on_device=False, device=torch.device("cpu"), verbose=False,
                           allow_tqdm=False, tta_batch_size=1, lr_mapping=[(1, 2)], n_class=C)
    p.network = _Net().eval()
    p.configuration_manager = SimpleNamespace(patch_size=list(PATCH), spacing=[0.5, 0.4, 0.4])
    p.label_manager = SimpleNamespace(num_segmentation_heads=C)
    p.allowed_mirroring_axes = (1, 2)
    p.side_outputs_enabled = side
    return p


def _image(shape=(1, 13, 11, 10)):
    rng = np.random.default_rng(1)
    return torch.from_numpy(rng.normal(size=shape).astype(np.float32))      # not a multiple of the patch: padding


def test_mask_path_unchanged():
    off = _predictor(False).predict_preprocessed_image(_image())
    p_on = _predictor(True)
    on = p_on.predict_preprocessed_image(_image())
    assert torch.equal(off, on)                                              # bit-identical accumulator -> same mask
    assert p_on.side_outputs is not None and _predictor(False).side_outputs is None
    assert p_on._s9_hook is None and not p_on.network.decoder.seg_layers[-1]._forward_pre_hooks


def test_side_outputs_match_brute_force():
    """Recompute every statistic in numpy from the same patches and compare."""
    p = _predictor(True)
    img = _image()
    so = p.predict_preprocessed_image(img) is not None and p.side_outputs
    # brute force: same padding, slicers, TTA prediction, Gaussian
    data, rev = ti.pad_nd_image(img, PATCH, "constant", {"value": 0}, True, None)
    sls = p._internal_get_sliding_window_slicers(data.shape[1:])
    g = ti.compute_gaussian(PATCH, sigma_scale=1. / 8, value_scaling_factor=1, device="cpu",
                            dtype=torch.float32).numpy()
    acc = np.zeros((C, *data.shape[1:]))
    valid = np.zeros(data.shape[1:], bool)
    valid[tuple(rev[1:])] = True
    fw, f1, f2 = np.zeros(C), np.zeros((C, F)), np.zeros((C, F))
    with torch.no_grad(), torch.autocast("cpu", enabled=True):              # as predict_preprocessed_image
        for sl in sls:
            x = data[sl][None]
            pr = p._internal_maybe_mirror_and_predict(x)[0].float().numpy()
            e = np.exp(pr - pr.max(0))
            prob = e / e.sum(0)
            acc[sl] += prob * g
            feat = p.network.features(x)[0].float().numpy()                 # plain pass
            lab = prob.argmax(0)
            w = g * valid[tuple(sl[1:])]
            for c in range(C):
                m = lab == c
                fw[c] += w[m].sum()
                f1[c] += (feat[:, m] * w[m]).sum(1)
                f2[c] += (feat[:, m] ** 2 * w[m]).sum(1)
    P = acc[(slice(None), *rev[1:])]
    P = P / P.sum(0)
    vox = 0.5 * 0.4 * 0.4
    am, pmax = P.argmax(0), P.max(0)
    ent = -(P * np.log(np.clip(P, 1e-12, None))).sum(0)
    rows = {r["net_class"]: r for r in so["rows"]}
    assert sorted(rows) == list(range(1, C))
    for c in range(1, C):
        r, m = rows[c], am == c
        assert r["exp_vol_mm3"] == pytest.approx(P[c].sum() * vox, rel=2e-3)
        assert r["argmax_vox"] == m.sum()
        if m.any():
            assert r["mean_p"] == pytest.approx(pmax[m].mean(), rel=2e-3)
            assert r["frac_p_lt_0.5"] == pytest.approx((pmax[m] < 0.5).mean(), abs=1e-9)
            assert r["mean_entropy"] == pytest.approx(ent[m].mean(), rel=5e-3, abs=1e-3)
        if fw[c] > 0:
            mean = f1[c] / fw[c]
            std = np.sqrt(np.clip(f2[c] / fw[c] - mean ** 2, 0, None))
            assert [r[f"feat_mean_{j}"] for j in range(F)] == pytest.approx(mean, rel=1e-4, abs=1e-5)
            assert [r[f"feat_std_{j}"] for j in range(F)] == pytest.approx(std, rel=1e-3, abs=1e-4)
    assert so["meta"]["grid_shape"] == list(img.shape[1:]) and so["meta"]["n_features"] == F
    assert so["meta"]["voxel_mm3"] == pytest.approx(vox)


def test_label_map_applied():
    p = _predictor(True)
    p.orig_mapping = np.array([0, 11, 21, 50], np.uint8)
    p.predict_preprocessed_image(_image())
    assert [r["label"] for r in p.side_outputs["rows"]] == [11, 21, 50]


def test_tta_batch_refused():
    p = _predictor(True)
    p.tta_batch_size = 2
    with pytest.raises(RuntimeError, match="tta_batch_size=1"):
        p.predict_preprocessed_image(_image())


if __name__ == "__main__":                       # the umamba2 env has no pytest runner configured
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
