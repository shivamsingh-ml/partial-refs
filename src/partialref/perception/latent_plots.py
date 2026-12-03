"""2D maps of the segmentation network's per-structure features (exploratory figures, 2026-12-03).

Input: the S9 pass folder (<case>.side.csv per scan: per network label, mean/std of the 32 last-layer features).
One point per structure present in a scan (the network has at least one voxel as most probable label), 64 numbers,
standardised, PCA to 30 dimensions, then t-SNE to 2D (fixed seed). t-SNE keeps neighbourhoods but distorts distances
and cluster sizes, so every figure that suggests a claim comes with a number computed in the 30-dimensional space
(not on the map), written to summary.json.

Basic maps
  01_all_structures.png      development scans, all structures by structure group (sanity check: the last layer is
                             built to tell structures apart, so clean islands are expected)
  02_teeth_by_type.png       development teeth by tooth type and jaw
  03_teeth_by_finding.png    development teeth per finding type: positive / negative / unknown (classifier labels)
  04_by_centre.png           jawbones, airway and teeth by centre
  05_teeth_by_split.png      teeth by development / test / centre A (membership only)
Story maps (development cases; reports of development cases only)
  06_silence_map.png         per finding: positives, negatives, and negatives whose 20 nearest teeth labelled for that
                             finding (other scans) are mostly positive ("probably omitted"); number: positive share
                             among those neighbours
  07_silence_by_author.png   teeth the per-tooth classifier calls clearly positive (out-of-fold p >= 0.9, from image
                             intensity features, not from the network): share each report author (per centre)
                             mentions, per type. Predictions exist only for teeth with a known label, i.e. cases with
                             at least one report by an author who reports the type: authors flagged silent are seen
                             only on scans a non-silent partner also read (selection; their bars are greyed)
  08_disagreement.png        double-read teeth in the classifier (both reports by authors who report the type): both
                             yes / both no / one yes; number: positive share among labelled neighbours per group
  09_gallery.png             map of development teeth with tooth slices (saved slice run) from 12 regions around it
  10_tooth_arc.png           teeth by position 1-8 and by quadrant; number: share whose nearest neighbour (other scan)
                             has the same position, and the same position on the other side
  11_confidence.png          teeth by the network's mean probability and share of uncertain voxels
  12_familiarity.png         distance from each tooth to the nearest development tooth of another scan, development
                             vs test vs centre A, and the test-minus-development density on the map
The locked test set and centre A contribute only network features and set membership, never report labels.

    python -m partialref.perception.latent_plots --side data/seg_eval/<S9 folder> \\
        --splits configs/splits/v1/splits.csv --classifier-run results/perception/<classifier run with predictions> \\
        --slices results/perception/<tooth slices run>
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
K = 20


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


def reduce(X: np.ndarray, fit_rows: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Standardise + PCA to 30 dimensions, fitted on fit_rows (default all), applied to all rows."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    fit = X if fit_rows is None else X[fit_rows]
    sc = StandardScaler().fit(fit)
    pca = PCA(n_components=min(30, X.shape[1]), random_state=seed).fit(sc.transform(fit))
    return pca.transform(sc.transform(X))


def tsne(Z: np.ndarray, seed: int = 0) -> np.ndarray:
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(Z)


def neighbours_other_scans(Z: np.ndarray, cases: np.ndarray, ref: np.ndarray, k: int = K):
    """For every row: indices (into the ref rows) and distances of its k nearest ref rows from other scans."""
    from sklearn.neighbors import NearestNeighbors
    ridx = np.flatnonzero(ref)
    nn = NearestNeighbors(n_neighbors=min(len(ridx), k + 40)).fit(Z[ridx])
    dist, ind = nn.kneighbors(Z)
    out_i, out_d = np.full((len(Z), k), -1), np.full((len(Z), k), np.nan)
    for r in range(len(Z)):
        keep = cases[ridx[ind[r]]] != cases[r]
        ii, dd = ridx[ind[r][keep]][:k], dist[r][keep][:k]
        out_i[r, :len(ii)], out_d[r, :len(dd)] = ii, dd
    return out_i, out_d


def _scatter(ax, xy, cat, title, order=None, size=3, colors=None):
    import matplotlib.pyplot as plt
    cat = pd.Series(np.asarray(cat, dtype=object))
    cats = order or sorted(cat.dropna().unique())
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    for i, k in enumerate(cats):
        m = (cat == k).to_numpy()
        col = colors[i] if colors else cmap(i % cmap.N)
        ax.scatter(xy[m, 0], xy[m, 1], s=size, alpha=0.6, color=col, label=f"{k} ({m.sum()})", linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=4, fontsize=7, frameon=False, loc="best")


def _bg(ax, xy):
    ax.scatter(xy[:, 0], xy[:, 1], s=1, color="#e3e3e3", linewidths=0, zorder=0)
    ax.set_xticks([]); ax.set_yticks([])


def report_tooth_labels(teeth: pd.DataFrame, reps: pd.DataFrame, inst: pd.DataFrame, silent: set) -> pd.DataFrame:
    """Per report and tooth: 1 / 0 per finding type (NaN where the report's author is silent on the type, if the
    silent set is given). Columns case_id, fdi_report, report_id, author, FINDINGS."""
    from partialref.perception.tooth_classifier import _author, tooth_labels
    out = []
    for rid, r in reps.groupby("report_id"):
        lab = tooth_labels(teeth[teeth["case_id"].isin(r["case_id"])], r, inst, silent)
        out.append(lab.assign(report_id=rid, author=_author(r["report_x"].iloc[0])))
    return pd.concat(out, ignore_index=True)


def render_tooth(case_id: str, fdi_report: int, tf3_dir: Path) -> tuple[np.ndarray, bool]:
    """Slice along the tooth axis (crown up, 28 mm, 0.25 mm pixels) from the ToothFairy3 image, as in tooth_slices,
    but unwindowed: NaN outside the scan. Returns (plane, truncated). Manual masks are in the mirrored convention."""
    import nibabel as nib
    from scipy import ndimage

    from partialref.audit.tf3_link import tf3_paths
    from partialref.perception.tooth_features import mirror
    from partialref.perception.tooth_slices import sample_plane, tooth_frame
    img_p, lab_p = tf3_paths(case_id, tf3_dir)
    I = np.asarray(nib.load(str(img_p)).dataobj, dtype=np.float32)
    lab = nib.load(str(lab_p))
    L = np.asarray(lab.dataobj).astype(np.int16)
    spacing = np.asarray(lab.header.get_zooms()[:3], dtype=float)
    fdi = mirror(int(fdi_report))
    mb_full = (L == fdi) | (L == 100 + fdi)
    bb = ndimage.find_objects(mb_full.astype(np.int8))[0]
    truncated = any(sl.start == 0 or sl.stop == n for sl, n in zip(bb, L.shape))
    pad = int(np.ceil(3.0 / spacing.min())) + 2
    box = tuple(slice(max(sl.start - pad, 0), min(sl.stop + pad, n)) for sl, n in zip(bb, L.shape))
    centre_box, (u, v, _w), *_ = tooth_frame(mb_full[box], L[box], spacing)
    centre = centre_box + np.array([sl.start for sl in box]) * spacing
    return sample_plane(I, centre, u, v, spacing), truncated


def show_plane(ax, plane: np.ndarray) -> None:
    """Window per image (1st-99.5th percentile inside the scan); outside the scan in dark blue."""
    inside = np.isfinite(plane)
    lo, hi = (np.percentile(plane[inside], [1, 99.5]) if inside.any() else (0, 1))
    img = np.clip((np.nan_to_num(plane, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.repeat(img[..., None], 3, axis=2)
    rgb[~inside] = (0.12, 0.16, 0.35)
    ax.imshow(rgb)
    ax.set_xticks([]); ax.set_yticks([])


def main(argv: list[str] | None = None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from partialref.perception.tooth_classifier import EXCLUDE, _author, silent_authors
    from partialref.propensity.agreement import select_reports
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--classifier-run", required=True, type=Path,
                    help="tooth_classifier run with tooth_labels.parquet, predictions.parquet, provenance.json")
    ap.add_argument("--slices", required=True, type=Path, help="tooth_slices run folder (slices.npz)")
    ap.add_argument("--tf3-dir", type=Path, default=None,
                    help="ToothFairy3 folder: gallery slices re-sampled from the images (window per image, outside "
                         "the scan marked) instead of the saved, scan-windowed slices")
    ap.add_argument("--results-dir", default=Path("results"), type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = load(a.side, pd.read_csv(a.splits))
    feat = [c for c in d.columns if c.startswith(("feat_mean_", "feat_std_"))]
    if len(feat) != 64 or d[feat].isna().any().any():
        raise ValueError(f"expected 64 complete feature columns, got {len(feat)}")
    out = a.results_dir / "perception" / make_run_id("latent-plots")
    out.mkdir(parents=True, exist_ok=False)
    S: dict = {}

    def save(fig, name):
        fig.tight_layout(); fig.savefig(out / name, dpi=150); plt.close(fig)

    # ---- 01 all structures (development)
    dev_all = d[d["role"] == "dev"].reset_index(drop=True)
    xy = tsne(reduce(dev_all[feat].to_numpy(), seed=a.seed), a.seed)
    fig, ax = plt.subplots(figsize=(8, 7))
    _scatter(ax, xy, dev_all["group"], "Development scans: all structures (network last-layer features, t-SNE)")
    save(fig, "01_all_structures.png")
    S["n_structures_dev"] = len(dev_all)

    # ---- one tooth map for all sets; reduction fitted on development teeth only
    teeth = d[d["group"] == "tooth"].reset_index(drop=True).rename(columns={"label": "fdi_report"})
    tdev = (teeth["role"] == "dev").to_numpy()
    Zt = reduce(teeth[feat].to_numpy(), tdev, a.seed)
    xyt = tsne(Zt, a.seed)
    cases_t = teeth["case_id"].to_numpy()
    S["n_teeth"] = {"all": len(teeth), "dev": int(tdev.sum()), "test": int((teeth.role == "test").sum()),
                    "centre_A": int((teeth.role == "external_A").sum())}
    xd, Td = xyt[tdev], teeth[tdev].reset_index(drop=True)

    # ---- 02 type / jaw
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
    _scatter(axs[0], xd, Td["tooth_type"], "Development teeth by type", ["incisor", "canine", "premolar", "molar"])
    _scatter(axs[1], xd, Td["jaw"], "Development teeth by jaw", ["upper", "lower"])
    save(fig, "02_teeth_by_type.png")

    # ---- labels: classifier labels (union over non-silent authors), out-of-fold predictions, reports
    lab = pd.read_parquet(a.classifier_run / "tooth_labels.parquet")
    L = Td[["case_id", "fdi_report"]].merge(lab, on=["case_id", "fdi_report"], how="left", validate="one_to_one")
    P = pd.read_parquet(a.classifier_run / "predictions.parquet")
    P = P[P["feature_set"] == "basic+histogram"]
    prov = json.loads((a.classifier_run / "provenance.json").read_text())

    # ---- 03 findings
    fig, axs = plt.subplots(2, 3, figsize=(17, 11))
    for ax, f in zip(axs.flat, FINDINGS):
        _bg(ax, xd)
        for k, col, s, z in (("negative", "#7aa6c2", 2, 1), ("positive", "#d62728", 6, 2)):
            sel = (L[f] == (1 if k == "positive" else 0)).to_numpy()
            ax.scatter(xd[sel, 0], xd[sel, 1], s=s, color=col, alpha=0.6, label=f"{k} ({sel.sum()})", linewidths=0, zorder=z)
        ax.set_title(f"Development teeth: {FINDING_NAME[f]} (grey: unknown / not in classifier)", fontsize=9)
        ax.legend(markerscale=3, fontsize=7, frameon=False)
    axs.flat[-1].axis("off")
    save(fig, "03_teeth_by_finding.png")

    # ---- 04 centre
    bones = d[d["group"].isin(["jawbone", "airway"])].reset_index(drop=True)
    xyb = tsne(reduce(bones[feat].to_numpy(), seed=a.seed), a.seed)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.5))
    for ax, g in zip(axs[:2], ["jawbone", "airway"]):
        sel = (bones["group"] == g).to_numpy()
        _scatter(ax, xyb[sel], bones.loc[sel, "centre"], f"{g} (all sets) by centre", ["P", "F", "S", "A"], size=8)
    _scatter(axs[2], xyt, teeth["centre"], "Teeth (all sets) by centre", ["P", "F", "S", "A"])
    save(fig, "04_by_centre.png")

    # ---- 05 split
    role_name = teeth["role"].map({"dev": "development", "test": "test", "external_A": "centre A"})
    fig, ax = plt.subplots(figsize=(8, 7))
    _scatter(ax, xyt, role_name, "Teeth by set (network trained on development scans)", ["development", "test", "centre A"])
    save(fig, "05_teeth_by_split.png")

    # ---- neighbours among development teeth of other scans (30-d space)
    Zd = Zt[tdev]
    cases_d = Td["case_id"].to_numpy()
    nb_i, _ = neighbours_other_scans(Zd, cases_d, np.ones(len(Td), bool))
    share_of = {}                     # per finding: positive share among the K nearest teeth labelled for it
    for f in FINDINGS:
        y = L[f].to_numpy()
        ni, _ = neighbours_other_scans(Zd, cases_d, ~np.isnan(y))
        share_of[f] = np.array([np.mean(y[r[r >= 0]]) if (r >= 0).any() else np.nan for r in ni])

    # ---- 06 silence map
    fig, axs = plt.subplots(2, 3, figsize=(17, 11))
    S["silence_map"] = {}
    for ax, f in zip(axs.flat, FINDINGS):
        y = L[f].to_numpy()
        share = share_of[f]
        prev = float(np.nanmean(y))
        omit = (y == 0) & (share >= 0.5)
        _bg(ax, xd)
        ax.scatter(xd[y == 0, 0], xd[y == 0, 1], s=2, color="#7aa6c2", alpha=0.5, linewidths=0, zorder=1,
                   label=f"not mentioned ({int((y == 0).sum())})")
        ax.scatter(xd[y == 1, 0], xd[y == 1, 1], s=5, color="#d62728", alpha=0.6, linewidths=0, zorder=2,
                   label=f"mentioned ({int((y == 1).sum())})")
        ax.scatter(xd[omit, 0], xd[omit, 1], s=14, marker="x", color="black", linewidths=0.7, zorder=3,
                   label=f"not mentioned, neighbours mostly mentioned ({int(omit.sum())})")
        ax.set_title(f"{FINDING_NAME[f]}: prevalence {prev:.3f}", fontsize=10)
        ax.legend(markerscale=2, fontsize=7, frameon=False)
        S["silence_map"][f] = {"prevalence": prev,
                               "mean_pos_share_among_neighbours": {"mentioned": float(np.nanmean(share[y == 1])),
                                                                   "not_mentioned": float(np.nanmean(share[y == 0]))},
                               "n_not_mentioned_with_mostly_mentioned_neighbours": int(omit.sum()),
                               "n_not_mentioned": int((y == 0).sum())}
    axs.flat[-1].axis("off")
    fig.suptitle(f"Reports vs the network's view: {K} nearest labelled development teeth from other scans (30-d space)",
                 fontsize=11)
    save(fig, "06_silence_map.png")

    # ---- reports of development cases (frozen parse), per report and tooth; silent authors kept here
    parse_run, manifest = Path(prov["parse_run"]), Path(prov["manifest"])
    reps, bad = select_reports(manifest, parse_run, "en", "PFS", EXCLUDE)
    reps = reps[~reps["case_id"].isin({c for c, _ in bad}) & reps["case_id"].isin(set(Td["case_id"]))]
    reps = reps[["case_id", "report_id", "report_x"]]
    inst = pd.read_parquet(parse_run / "instances_en.parquet")
    keys = Td[["case_id", "fdi_report"]]
    R_all = report_tooth_labels(keys, reps, inst, set())
    silent = silent_authors(pd.read_csv(Path(prov["readers"]) / "profiles.csv"), int(prov["min_n"]))

    # ---- 07 silence by author: teeth the intensity classifier calls clearly positive
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    S["silence_by_author"] = {}
    for ax, f in zip(axs, ["EndodonticTreatment", "ProstheticDevice", "ConservativeRestoration"]):
        pf = P[(P["finding_type"] == f) & (P["p"] >= 0.9)][["case_id", "fdi_report"]]
        m = R_all.merge(pf, on=["case_id", "fdi_report"]).assign(centre=lambda x: x["case_id"].str[0])
        g = m.groupby(["centre", "author"])[f].agg(["mean", "size"])
        g = g[g["size"] >= 10].sort_values("mean")
        is_sil = [(c, _author(au), f) in silent for c, au in g.index]
        ax.bar(range(len(g)), g["mean"], color=["#999999" if s else "#4c72b0" for s in is_sil])
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{c}{au}\n(n={n})" for (c, au), n in zip(g.index, g["size"])], fontsize=7)
        ax.set_ylim(0, 1); ax.set_ylabel("share mentioned")
        ax.set_title(f"{FINDING_NAME[f]}: teeth with classifier p >= 0.9 ({len(pf)}); grey = flagged silent", fontsize=9)
        S["silence_by_author"][f] = {"n_teeth": len(pf), "by_centre_author": {
            f"{c}{au}": {"share": float(r["mean"]), "n": int(r["size"]), "flagged_silent": bool(sl)}
            for ((c, au), r), sl in zip(g.iterrows(), is_sil)}}
    save(fig, "07_silence_by_author.png")

    # ---- 08 double-read disagreement (authors who report the type only)
    R_ok = report_tooth_labels(keys, reps[reps.groupby("case_id")["report_id"].transform("nunique") >= 2], inst, silent)
    fig, axs = plt.subplots(2, 3, figsize=(17, 11))
    S["disagreement"] = {}
    for ax, f in zip(axs.flat, FINDINGS):
        agg = R_ok.dropna(subset=[f]).groupby(["case_id", "fdi_report"])[f].agg(["sum", "size"]).reset_index()
        agg = agg[agg["size"] >= 2]
        agg["state"] = np.where(agg["sum"] == 0, "both no", np.where(agg["sum"] == agg["size"], "both yes", "disagree"))
        in_clf = L[FINDINGS].notna().any(axis=1).to_numpy()            # teeth the classifier saw
        m = keys[in_clf].reset_index().merge(agg, on=["case_id", "fdi_report"])
        _bg(ax, xd)
        S["disagreement"][f] = {}
        for st, col, s in (("both no", "#7aa6c2", 2), ("both yes", "#d62728", 6), ("disagree", "black", 12)):
            idx = m.loc[m["state"] == st, "index"].to_numpy()
            ax.scatter(xd[idx, 0], xd[idx, 1], s=s, color=col, alpha=0.7, linewidths=0, label=f"{st} ({len(idx)})",
                       zorder={"both no": 1, "both yes": 2, "disagree": 3}[st])
            sh = share_of[f][idx]
            S["disagreement"][f][st] = {"n": len(idx),
                                        "mean_pos_share_among_neighbours": float(np.nanmean(sh)) if len(sh) else None}
        ax.set_title(f"Double-read teeth: {FINDING_NAME[f]}", fontsize=10)
        ax.legend(markerscale=2, fontsize=7, frameon=False)
    axs.flat[-1].axis("off")
    save(fig, "08_disagreement.png")

    # ---- 09 gallery
    from sklearn.cluster import KMeans
    z = np.load(a.slices / "slices.npz")
    slices = z["slices"]                                                    # decompress once
    skey = {(str(c), int(f)): i for i, (c, f) in enumerate(zip(z["case_id"], z["fdi_report"]))}
    has = np.array([(c, int(f)) in skey for c, f in zip(Td["case_id"], Td["fdi_report"])])
    km = KMeans(n_clusters=12, n_init=10, random_state=a.seed).fit(xd)
    fig = plt.figure(figsize=(16, 12.8))
    axm = fig.add_axes([0.25, 0.25, 0.5, 0.48])
    axm.scatter(xd[:, 0], xd[:, 1], s=1, c=km.labels_, cmap="tab20", alpha=0.5, linewidths=0)
    axm.set_xticks([]); axm.set_yticks([])
    pos = [(0.02 + 0.24 * i, 0.74) for i in range(4)] + [(0.02 + 0.24 * i, 0.02) for i in range(4)] + \
          [(0.02, 0.50), (0.02, 0.26), (0.78, 0.50), (0.78, 0.26)]
    order = np.argsort(np.arctan2(km.cluster_centers_[:, 1] - xd[:, 1].mean(), km.cluster_centers_[:, 0] - xd[:, 0].mean()))
    S["gallery"] = []
    for (px, py), cl in zip(pos, order):
        cand = np.flatnonzero((km.labels_ == cl) & has)
        if not len(cand):
            continue
        r = cand[np.argmin(np.linalg.norm(xd[cand] - km.cluster_centers_[cl], axis=1))]
        cid, fr = Td.at[r, "case_id"], int(Td.at[r, "fdi_report"])
        axi = fig.add_axes([px, py, 0.2, 0.2])
        if a.tf3_dir is not None:
            plane, trunc = render_tooth(cid, fr, a.tf3_dir)
            show_plane(axi, plane)
        else:
            axi.imshow(slices[skey[(cid, fr)], 0], cmap="gray", vmin=0, vmax=255)
            axi.set_xticks([]); axi.set_yticks([])
            trunc = bool(z["truncated"][skey[(cid, fr)]])
        tags = [FINDING_NAME[f] for f in FINDINGS if L.at[r, f] == 1]
        axi.set_title(f"{cid} tooth {fr}{' (cut by field of view)' if trunc else ''}\n{', '.join(tags) or 'nothing reported'}",
                      fontsize=7)
        axm.annotate(str(len(S["gallery"]) + 1), xd[r], fontsize=9, weight="bold")
        axi.text(3, 12, str(len(S["gallery"]) + 1), color="yellow", fontsize=10, weight="bold")
        S["gallery"].append({"case_id": cid, "fdi_report": fr, "cluster_size": int((km.labels_ == cl).sum()),
                             "reported": tags, "cut_by_field_of_view": bool(trunc)})
    fig.text(0.5, 0.985, "Development teeth: 12 regions of the map, tooth nearest each region centre (slice along the "
             "tooth axis, crown up, 28 mm" + ("; dark blue = outside the scan" if a.tf3_dir is not None else "") + ")",
             ha="center", va="top", fontsize=10)
    fig.savefig(out / "09_gallery.png", dpi=150); plt.close(fig)

    # ---- 10 tooth arc
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
    _bg(axs[0], xd)
    sc = axs[0].scatter(xd[:, 0], xd[:, 1], s=2, c=(Td["fdi_report"] % 10).to_numpy(), cmap="viridis", linewidths=0)
    fig.colorbar(sc, ax=axs[0], label="position (1 central incisor ... 8 wisdom tooth)")
    axs[0].set_title("Development teeth by position", fontsize=10)
    _scatter(axs[1], xd, (Td["fdi_report"] // 10).astype(str), "Development teeth by quadrant", ["1", "2", "3", "4"])
    save(fig, "10_tooth_arc.png")
    f0 = Td["fdi_report"].to_numpy()
    ok = nb_i[:, 0] >= 0
    first, f0 = f0[nb_i[ok, 0]], f0[ok]
    contra = {1: 2, 2: 1, 3: 4, 4: 3}
    twin = np.array([contra[q] * 10 + p for q, p in zip(f0 // 10, f0 % 10)])
    S["tooth_arc"] = {"n_teeth": int(ok.sum()), "nearest_same_tooth_number": float(np.mean(first == f0)),
                      "nearest_same_position_other_side": float(np.mean(first == twin)),
                      "nearest_same_position_any_quadrant": float(np.mean(first % 10 == f0 % 10)),
                      "nearest_same_jaw": float(np.mean(np.isin(first // 10, [1, 2]) == np.isin(f0 // 10, [1, 2])))}

    # ---- 11 confidence
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, col, lab_, vmin, vmax in ((axs[0], "mean_p", "mean probability in the tooth", 0.85, 1.0),
                                      (axs[1], "frac_p_lt_0.5", "share of voxels with p < 0.5", 0.0, 0.05)):
        sc = ax.scatter(xyt[:, 0], xyt[:, 1], s=2, c=teeth[col].to_numpy(), cmap="magma", vmin=vmin, vmax=vmax, linewidths=0)
        fig.colorbar(sc, ax=ax, label=lab_)
        ax.set_title(f"Teeth (all sets): {lab_}", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "11_confidence.png")
    S["confidence"] = {r: {"median_mean_p": float(teeth.loc[teeth.role == r, "mean_p"].median()),
                           "share_mean_p_below_0.9": float((teeth.loc[teeth.role == r, "mean_p"] < 0.9).mean())}
                       for r in ["dev", "test", "external_A"]}

    # ---- 12 familiarity: nearest development tooth of another scan (30-d space)
    _, dist_all = neighbours_other_scans(Zt, cases_t, tdev, k=1)
    dist = dist_all[:, 0]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    bins = np.linspace(0, np.nanpercentile(dist, 99), 60)
    for r, col in (("dev", "#4c72b0"), ("test", "#dd8452"), ("external_A", "#55a868")):
        axs[0].hist(dist[(teeth.role == r).to_numpy()], bins=bins, density=True, histtype="step", lw=1.5, color=col,
                    label={"dev": "development (other scans)", "test": "test", "external_A": "centre A"}[r])
    axs[0].set_xlabel("distance to nearest development tooth (30-d)"); axs[0].legend(frameon=False)
    axs[0].set_title("How familiar each tooth looks to the network", fontsize=10)
    H = lambda sel: np.histogram2d(xyt[sel, 0], xyt[sel, 1], bins=60, range=[[xyt[:, 0].min(), xyt[:, 0].max()],
                                                                                [xyt[:, 1].min(), xyt[:, 1].max()]], density=True)[0]
    diff = H((teeth.role == "test").to_numpy()) - H(tdev)
    v = np.abs(diff).max()
    im = axs[1].imshow(diff.T, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    fig.colorbar(im, ax=axs[1], label="test minus development density")
    axs[1].set_title("Where test teeth are over/under-represented on the map", fontsize=10)
    axs[1].set_xticks([]); axs[1].set_yticks([])
    save(fig, "12_familiarity.png")
    S["familiarity_median_distance"] = {r: float(np.nanmedian(dist[(teeth.role == r).to_numpy()]))
                                        for r in ["dev", "test", "external_A"]}

    S |= {"run_id": out.name, "k_neighbours": K,
          "method": f"standardise -> PCA 30 (tooth map: fitted on development teeth) -> t-SNE (perplexity 30, seed {a.seed}); "
                    "numbers computed in the 30-d space, neighbours from other scans only"}
    (out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    write_provenance(out, extra={"run_id": out.name, "side": str(a.side), "splits": str(a.splits),
                                 "classifier_run": str(a.classifier_run), "slices": str(a.slices),
                                 "tf3_dir": str(a.tf3_dir) if a.tf3_dir else None},
                     packages=["numpy", "pandas", "scikit-learn", "matplotlib"])
    print(json.dumps(S, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
