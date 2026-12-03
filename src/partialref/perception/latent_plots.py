"""2D maps of the segmentation network's per-structure features (exploratory figures, 2026-12-03).

Input: the S9 pass folder (<case>.side.csv per scan: per network label, mean/std of the 32 last-layer features).
One point per structure present in a scan (the network has at least one voxel as most probable label), 64 numbers,
standardised, PCA to 30 dimensions, then t-SNE to 2D (fixed seed). Figures:

  1_all_structures.png      development scans, all structures, coloured by structure group (sanity check: the last
                            layer is built to tell structures apart, so clean islands are expected)
  2_teeth_by_type.png       development teeth by tooth type and by upper/lower jaw
  3_teeth_by_finding.png    development teeth, one panel per finding type: positive / negative / unknown, labels
                            from the per-tooth classifier run (reports, silent authors left out); development only
  4_by_centre.png           jawbones and airway (all sets incl. centre A) and teeth, coloured by centre
  5_teeth_by_split.png      teeth coloured by development / test / centre A (membership only: no test labels)

The locked test set and centre A contribute only their network features and set membership, never report labels.

    python -m partialref.perception.latent_plots --side data/seg_eval/<S9 folder> \\
        --splits configs/splits/v1/splits.csv --labels results/perception/<classifier run>/tooth_labels.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from partialref.provenance import make_run_id, write_provenance

GROUPS = {1: "jawbone", 2: "jawbone", 3: "nerve canal", 4: "nerve canal", 5: "sinus", 6: "sinus", 7: "airway",
          8: "bridge", 9: "crown", 10: "implant", 50: "pulp", 51: "incisive/lingual canal", 52: "incisive/lingual canal",
          53: "incisive/lingual canal"}
TOOTH_TYPE = {1: "incisor", 2: "incisor", 3: "canine", 4: "premolar", 5: "premolar", 6: "molar", 7: "molar", 8: "molar"}
FINDINGS = ["ConservativeRestoration", "ProstheticDevice", "EndodonticTreatment", "PeriapicalLesion", "Caries"]
FINDING_NAME = {"ConservativeRestoration": "filling", "ProstheticDevice": "crown/bridge/post",
                "EndodonticTreatment": "root canal filling", "PeriapicalLesion": "root-tip infection", "Caries": "caries"}


def is_tooth(label: pd.Series) -> pd.Series:
    return (label // 10).isin([1, 2, 3, 4]) & (label % 10).between(1, 8)


def load(side_dir: Path, splits: pd.DataFrame) -> pd.DataFrame:
    """All structures present in all scans of the split (dev, test, external_A); fails on missing tables."""
    s = splits[splits["role"].isin(["dev", "test", "external_A"])]
    missing = [c for c in s["case_id"] if not (side_dir / f"{c}.side.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} scans without a side table, e.g. {missing[:5]}")
    rows = []
    for c, role, centre in s[["case_id", "role", "centre"]].itertuples(index=False):
        t = pd.read_csv(side_dir / f"{c}.side.csv")
        t = t[t["argmax_vol_mm3"] > 0]
        rows.append(t.assign(case_id=c, role=role, centre=centre))
    d = pd.concat(rows, ignore_index=True)
    tooth = is_tooth(d["label"])
    d["group"] = np.where(tooth, "tooth", d["label"].map(GROUPS).fillna("other"))
    d["tooth_type"] = np.where(tooth, (d["label"] % 10).map(TOOTH_TYPE), None)
    d["jaw"] = np.where(tooth, np.where((d["label"] // 10).isin([1, 2]), "upper", "lower"), None)
    return d


def embed(X: np.ndarray, seed: int = 0) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    Z = PCA(n_components=min(30, Z.shape[1]), random_state=seed).fit_transform(Z)
    return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(Z)


def _scatter(ax, xy, cat, title, order=None, size=3):
    import matplotlib.pyplot as plt
    cats = order or sorted(pd.unique(cat[pd.notna(cat)]))
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    for i, k in enumerate(cats):
        m = np.asarray(cat == k)
        ax.scatter(xy[m, 0], xy[m, 1], s=size, alpha=0.6, color=cmap(i % cmap.N), label=f"{k} ({m.sum()})", linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=4, fontsize=7, frameon=False, loc="best")


def main(argv: list[str] | None = None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path, help="tooth_labels.parquet of a classifier run (dev only)")
    ap.add_argument("--results-dir", default=Path("results"), type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = load(a.side, pd.read_csv(a.splits))
    feat = [c for c in d.columns if c.startswith(("feat_mean_", "feat_std_"))]
    if len(feat) != 64 or d[feat].isna().any().any():
        raise ValueError(f"expected 64 complete feature columns, got {len(feat)}")
    out = a.results_dir / "perception" / make_run_id("latent-plots")
    out.mkdir(parents=True, exist_ok=False)
    counts = {}

    dev = d[d["role"] == "dev"].reset_index(drop=True)                      # 1: all structures, development
    xy = embed(dev[feat].to_numpy(), a.seed)
    fig, ax = plt.subplots(figsize=(8, 7))
    _scatter(ax, xy, dev["group"], "Development scans: all structures (network last-layer features, t-SNE)")
    fig.tight_layout(); fig.savefig(out / "1_all_structures.png", dpi=150); plt.close(fig)
    counts["all_structures_dev"] = len(dev)

    teeth = d[d["group"] == "tooth"].reset_index(drop=True)                 # one map for all teeth, all sets
    xy_t = embed(teeth[feat].to_numpy(), a.seed)
    tdev = (teeth["role"] == "dev").to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))                         # 2: tooth type, jaw (development)
    _scatter(axs[0], xy_t[tdev], teeth.loc[tdev, "tooth_type"], "Development teeth by type",
             ["incisor", "canine", "premolar", "molar"])
    _scatter(axs[1], xy_t[tdev], teeth.loc[tdev, "jaw"], "Development teeth by jaw", ["upper", "lower"])
    fig.tight_layout(); fig.savefig(out / "2_teeth_by_type.png", dpi=150); plt.close(fig)

    lab = pd.read_parquet(a.labels)                                          # 3: findings (development only)
    tk = teeth.loc[tdev, ["case_id", "label"]].rename(columns={"label": "fdi_report"}).reset_index()
    m = tk.merge(lab, on=["case_id", "fdi_report"], how="left", validate="one_to_one")
    fig, axs = plt.subplots(2, 3, figsize=(17, 11))
    for ax, f in zip(axs.flat, FINDINGS):
        cat = pd.Series(np.where(m[f] == 1, "positive", np.where(m[f] == 0, "negative", "unknown / not in classifier")))
        order = ["unknown / not in classifier", "negative", "positive"]
        pts = xy_t[tdev]
        for i, (k, col, s) in enumerate(zip(order, ["#cccccc", "#7aa6c2", "#d62728"], [2, 2, 6])):
            sel = (cat == k).to_numpy()
            ax.scatter(pts[sel, 0], pts[sel, 1], s=s, color=col, alpha=0.7 if k == "positive" else 0.4,
                       label=f"{k} ({sel.sum()})", linewidths=0, zorder=i)
        ax.set_title(f"Development teeth: {FINDING_NAME[f]}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.legend(markerscale=3, fontsize=7, frameon=False)
    axs.flat[-1].axis("off")
    fig.tight_layout(); fig.savefig(out / "3_teeth_by_finding.png", dpi=150); plt.close(fig)
    counts["teeth_dev_with_classifier_label"] = int(m[FINDINGS].notna().any(axis=1).sum())

    bones = d[d["group"].isin(["jawbone", "airway"])].reset_index(drop=True)  # 4: centre fingerprint
    xy_b = embed(bones[feat].to_numpy(), a.seed)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.5))
    for ax, g in zip(axs[:2], ["jawbone", "airway"]):
        sel = (bones["group"] == g).to_numpy()
        _scatter(ax, xy_b[sel], bones.loc[sel, "centre"], f"{g} (all sets) by centre", ["P", "F", "S", "A"], size=8)
    _scatter(axs[2], xy_t, teeth["centre"], "Teeth (all sets) by centre", ["P", "F", "S", "A"])
    fig.tight_layout(); fig.savefig(out / "4_by_centre.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))                                    # 5: set membership only
    _scatter(ax, xy_t, teeth["role"].map({"dev": "development", "test": "test", "external_A": "centre A"}),
             "Teeth by set (network trained on development scans)", ["development", "test", "centre A"])
    fig.tight_layout(); fig.savefig(out / "5_teeth_by_split.png", dpi=150); plt.close(fig)
    counts.update({"teeth_all_sets": len(teeth), "jawbone_airway": len(bones),
                   "scans": int(d["case_id"].nunique())})

    summ = {"run_id": out.name, "counts": counts, "method": "standardise -> PCA 30 -> t-SNE (perplexity 30, seed "
            f"{a.seed}); each map fitted on the points it shows"}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    write_provenance(out, extra={**summ, "side": str(a.side), "splits": str(a.splits), "labels": str(a.labels)},
                     packages=["numpy", "pandas", "scikit-learn", "matplotlib"])
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
