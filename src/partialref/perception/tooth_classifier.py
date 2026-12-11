"""Do per-tooth intensity features detect fillings, crowns, root canal fillings, root-tip infection and
caries? (PAPER_PLAN step 1, decision D1; 2026-11-12)

Labels come from the reports, per tooth and finding type:
- positive: at least one report of the case, by an author who reports this type, mentions it on this tooth;
- negative: at least one such report exists for the case and none of them mentions it;
- unknown (left out): the case has no report by an author who reports this type.
"Author who reports this type" = not flagged silent in the reader profiles (rate_hi < 0.10 with at least
--min-n partner mentions; partialref.propensity.readers). So a report by an author who never writes about
fillings is never used as a "no filling" example.

Evaluation: the five development folds of the split (cases of fold k are scored by a model trained on the
other folds), per type and per centre: AUC and average precision of (a) gradient boosting on all features +
reference variables, (b) the reference only: tooth position, upper/lower and centre (knows nothing about
the image). Truncated teeth and the default exclusions are left out. The reader profiles must come from
development cases only (partialref.propensity.readers --splits ... --role dev). Labels from reports
are incomplete, so these numbers are lower bounds on what the features can do; that is stated, not fixed.

    python -m partialref.perception.tooth_classifier --features results/perception/<run> \\
        --parse-run results/extract/<run> --manifest results/manifest/<run> --readers results/propensity/<run> \\
        --splits configs/splits/v1/splits.csv [--net-side data/seg_eval/<S9 pass folder>]

Step 2 (candidate 2, DECISIONS 2026-11-17): with --net-side, the per-tooth tables of the retrained segmentation
network (<case>.side.csv, audit S9: mean/std of the 32 last-layer features, and the network's confidence) are
joined by tooth number and two more feature sets are scored on the same teeth and folds: 'basic+histogram+net'
(+ the 64 feature columns) and 'basic+histogram+net+conf' (+ confidence). A tooth the network did not find keeps
missing values (gradient boosting handles them), so all sets use exactly the same teeth as 'basic+histogram'.
The network was trained on the development scans, so its features there are in-sample in every fold: gains of
B/C over A on the development folds are an upper bound until the locked test set is scored (PAPER_PLAN step 5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from partialref.propensity.agreement import select_reports
from partialref.provenance import make_run_id, write_provenance

TYPES = ["ConservativeRestoration", "ProstheticDevice", "EndodonticTreatment", "PeriapicalLesion", "Caries"]
FEATURES = ["n_vox", "pulp_share", "length_mm", "tooth_median_rel_max", "bright_crown", "bright_root",
            "bright_crown_surface", "bright_crown_interior", "bright_pulp", "bright_root_pulp", "bright_root_inner",
            "dark_crown", "prosthetic_label_near_crown", "implant_label_near_root", "apex_p20_rel_bone",
            "apex_dark_share", "apex_rel_local", "apex_dark_share_local", "bright_crown_deep",
            "largest_deep_bright_mm3", "end_bone_contrast", "n_saturated"]
REFERENCE = ["pos_in_quadrant", "upper", "centre_code"]
EXCLUDE = ["P116", "P117", "P260", "P261", "S0015"]


def _author(x) -> str:
    """Author ids as plain strings ('14', not '14.0')."""
    try:
        return str(int(float(x)))
    except (TypeError, ValueError):
        return str(x)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """FEATURES plus the histogram and level features present in the table."""
    extra = [c for c in df.columns if any(c.startswith(f"{r}_") for r in ("crown_deep", "crown_surface", "root", "apex", "midroot"))
             and c.split("_")[-1] in ("p5", "p25", "p50", "p75", "p95", "iqr", "skew", "dense2", "dense3")]
    extra += [c for c in ("crown_deep_dense_share", "crown_deep_at_ceiling") if c in df.columns]
    # scan-level constants (levels, clip share) are NOT features: they identify the scanner (and so readers)
    return [c for c in FEATURES if c in df.columns] + [c for c in extra if c not in FEATURES]


def silent_authors(profiles: pd.DataFrame, min_n: int) -> set[tuple[str, str, str]]:
    """(centre, author, type) that clearly do not report the type."""
    p = profiles[(profiles["both"] + profiles["only_partner"]) >= min_n]
    p = p[p["rate_hi"] < 0.10]
    return {(c, _author(a), t) for c, a, t in p[["centre", "author", "finding_type"]].itertuples(index=False)}


def tooth_labels(teeth: pd.DataFrame, reps: pd.DataFrame, inst: pd.DataFrame, silent: set) -> pd.DataFrame:
    """teeth: case_id, fdi_report. reps: case_id, report_id, report_x. inst: parser instances.
    Returns teeth x TYPES with 1 / 0 / NaN (unknown)."""
    r = reps.assign(author=reps["report_x"].map(_author), centre=reps["case_id"].str[0])
    ment = inst[inst["finding_type"].isin(TYPES)][["case_id", "report_id", "finding_type", "slot"]].drop_duplicates()
    ment = ment[ment["slot"].astype(str).str.fullmatch(r"\d\d")].assign(fdi=lambda x: x["slot"].astype(int))
    ment = ment.merge(r[["case_id", "report_id", "author", "centre"]], on=["case_id", "report_id"])
    out = teeth[["case_id", "fdi_report"]].copy()
    for t in TYPES:
        ok_reports = r.loc[np.array([(c, a, t) not in silent for c, a in zip(r["centre"], r["author"])], dtype=bool)]
        covered = set(ok_reports["case_id"])
        okm = ment[(ment["finding_type"] == t)]
        okm = okm.loc[np.array([(c, a, t) not in silent for c, a in zip(okm["centre"], okm["author"])], dtype=bool)]
        pos = set(zip(okm["case_id"], okm["fdi"]))
        out[t] = [1.0 if (c, f) in pos else (0.0 if c in covered else np.nan)
                  for c, f in zip(out["case_id"], out["fdi_report"])]
    return out


def evaluate(df: pd.DataFrame, folds: dict[str, int], seed: int = 0, features: list[str] | None = None,
             preds: list | None = None, set_name: str = "") -> pd.DataFrame:
    """preds: optional list; out-of-fold predictions are appended as DataFrames (case_id, fdi_report,
    finding_type, feature_set, y, p) for the reference ('<set_name>|reference') and the features."""
    features = features or [c for c in FEATURES if c in df.columns]
    df = df.assign(fold=df["case_id"].map(folds), pos_in_quadrant=df["fdi_report"] % 10,
                   upper=(df["fdi_report"] // 10).isin([1, 2]).astype(int),
                   centre_code=df["case_id"].str[0].map({"F": 0, "P": 1, "S": 2}))
    rows = []
    for t in TYPES:
        d = df[df[t].notna() & df["fold"].notna()]
        if d[t].nunique() < 2:
            continue
        pred_full, pred_pos = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for k in sorted(d["fold"].unique()):
            tr, te = d["fold"] != k, d["fold"] == k
            if d.loc[tr, t].nunique() < 2:
                continue
            for cols, store in ((features + REFERENCE, pred_full), (REFERENCE, pred_pos)):
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
                m.fit(d.loc[tr, cols], d.loc[tr, t])
                store[te.to_numpy()] = m.predict_proba(d.loc[te, cols])[:, 1]
        ok = ~np.isnan(pred_full)
        if preds is not None:
            base = d.loc[ok, ["case_id", "fdi_report"]].assign(finding_type=t, y=d[t].to_numpy()[ok])
            preds.append(base.assign(feature_set=set_name, p=pred_full[ok]))
            preds.append(base.assign(feature_set=f"{set_name}|reference", p=pred_pos[ok]))
        cen = d["case_id"].str[0].to_numpy()
        for centre in ["all", "F", "P", "S"]:
            sel = ok & ((cen == centre) if centre != "all" else True)
            y = d[t].to_numpy()[sel]
            if len(y) == 0 or len(np.unique(y)) < 2:
                continue
            rows.append({"finding_type": t, "centre": centre, "n_teeth": int(sel.sum()), "n_pos": int(y.sum()),
                         "prevalence": float(y.mean()),
                         "auc_features": roc_auc_score(y, pred_full[sel]), "ap_features": average_precision_score(y, pred_full[sel]),
                         "auc_reference": roc_auc_score(y, pred_pos[sel]), "ap_reference": average_precision_score(y, pred_pos[sel]),
                         "n_unknown_teeth": int(df[t].isna().sum()) if centre == "all" else None})
    return pd.DataFrame(rows)


def _with_reference(df: pd.DataFrame, folds: dict[str, int]) -> pd.DataFrame:
    return df.assign(fold=df["case_id"].map(folds), pos_in_quadrant=df["fdi_report"] % 10,
                     upper=(df["fdi_report"] // 10).isin([1, 2]).astype(int),
                     # centre A was never trained on: NaN here; score_all averages its prediction over the three
                     # training centres' codes instead of letting sklearn route NaN to the larger child per split
                     centre_code=df["case_id"].str[0].map({"F": 0, "P": 1, "S": 2}))


def score_all(train: pd.DataFrame, teeth: pd.DataFrame, folds: dict[str, int], features: list[str],
              seed: int = 0) -> pd.DataFrame:
    """Step 4.1: a probability for EVERY tooth, per finding type, from models that never saw that tooth's case.
    train: labelled development teeth (TYPES columns 1/0/NaN; the same teeth `evaluate` uses). teeth: all teeth to
    score (any role). A development tooth (its case has a fold) is scored by the model trained on the other folds,
    labelled or not; any other tooth (test, centre A) by one model trained on all development folds. Same model and
    settings as `evaluate`, so on labelled development teeth the scores equal evaluate's out-of-fold predictions.
    Returns case_id, fdi_report, finding_type, p, source ('fold<k>' or 'all_dev')."""
    tr_all = _with_reference(train, folds)
    te_all = _with_reference(teeth, folds)
    cols = features + REFERENCE
    out = []
    for t in TYPES:
        d = tr_all[tr_all[t].notna() & tr_all["fold"].notna()]
        if d[t].nunique() < 2:
            continue
        groups = [(f"fold{int(k)}", d[d["fold"] != k], te_all[te_all["fold"] == k]) for k in sorted(d["fold"].unique())]
        groups.append(("all_dev", d, te_all[te_all["fold"].isna()]))
        for name, tr, te in groups:
            if len(te) == 0 or tr[t].nunique() < 2:
                continue
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
            m.fit(tr[cols], tr[t])
            p = m.predict_proba(te[cols])[:, 1]
            unseen = te["centre_code"].isna().to_numpy()
            if unseen.any():                                # centre A: mean over the training centres' codes
                p[unseen] = np.mean([m.predict_proba(te.loc[unseen, cols].assign(centre_code=c))[:, 1]
                                     for c in (0, 1, 2)], axis=0)
            out.append(te[["case_id", "fdi_report"]].assign(finding_type=t, p=p, source=name))
    return pd.concat(out, ignore_index=True)


CONF = ["net_mean_p", "net_frac_p_lt_0.5", "net_mean_entropy", "net_exp_vol_mm3", "net_argmax_vol_mm3"]


def _mirror_fdi(f: int) -> int:
    """Left/right mirror of an FDI tooth number (quadrant 1<->2, 3<->4)."""
    return {1: 2, 2: 1, 3: 4, 4: 3}[f // 10] * 10 + f % 10


def load_side(side_dir: Path, cases: list[str]) -> pd.DataFrame:
    """Per-tooth rows (case_id, fdi_report, net_*) from the S9 tables. The network's labels are FDI numbers in
    the report convention (run_segmentation output). Fails if a case has no table."""
    missing = [c for c in cases if not (side_dir / f"{c}.side.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cases without a side table, e.g. {missing[:5]}")
    out = []
    for c in cases:
        t = pd.read_csv(side_dir / f"{c}.side.csv")
        t = t[(t["label"] // 10).isin([1, 2, 3, 4]) & (t["label"] % 10).between(1, 8)]      # teeth only
        feat = [x for x in t.columns if x.startswith(("feat_mean_", "feat_std_"))]
        r = t[["label"] + feat].rename(columns={"label": "fdi_report", **{x: f"net_{x}" for x in feat}})
        for x in ("mean_p", "frac_p_lt_0.5", "mean_entropy", "exp_vol_mm3", "argmax_vol_mm3"):
            r[f"net_{x}"] = t[x].to_numpy()
        out.append(r.assign(case_id=c))
    side = pd.concat(out, ignore_index=True)
    side["fdi_report"] = side["fdi_report"].astype(int)
    if side.duplicated(["case_id", "fdi_report"]).any():
        raise ValueError("duplicate teeth in the side tables")
    return side


def attach_side(df: pd.DataFrame, side: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Left-join the network's per-tooth rows onto the classifier teeth (same rows, same order). Teeth the
    network did not find (no voxel as most probable label) get missing features. Also returns how many
    classifier teeth the network found under the report numbering and under its left/right mirror: the first
    must be clearly higher, else the numbering conventions disagree (error)."""
    key = ["case_id", "fdi_report"]
    found = side[side["net_argmax_vol_mm3"] > 0]
    fset = set(zip(found["case_id"], found["fdi_report"]))
    direct = sum((c, f) in fset for c, f in zip(df["case_id"], df["fdi_report"]))
    mirrored = sum((c, _mirror_fdi(int(f))) in fset for c, f in zip(df["case_id"], df["fdi_report"]))
    if direct <= mirrored:
        raise ValueError(f"network finds {direct} classifier teeth as numbered and {mirrored} mirrored: "
                         "numbering conventions disagree")
    cols = [c for c in side.columns if c.startswith("net_")]
    s = side.copy()
    s.loc[s["net_argmax_vol_mm3"] <= 0, [c for c in cols if c.startswith("net_feat_") or c in
                                         ("net_mean_p", "net_frac_p_lt_0.5", "net_mean_entropy")]] = np.nan
    out = df.merge(s[key + cols], on=key, how="left", validate="one_to_one")
    assert len(out) == len(df) and (out["case_id"].to_numpy() == df["case_id"].to_numpy()).all()
    info = {"teeth": len(df), "found_by_network": int(direct), "found_if_mirrored": int(mirrored),
            "not_found_by_centre": df.loc[[(c, f) not in fset for c, f in zip(df["case_id"], df["fdi_report"])],
                                          "case_id"].str[0].value_counts().to_dict()}
    return out, cols, info


def align_embeddings(df: pd.DataFrame, z) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Match embedding rows to classifier rows by (case_id, fdi_report). Fails on duplicate keys. The two
    lengthwise slices (planes 0 and 1 follow the scan's axes, not anatomy) are averaged; plane 2 is kept:
    emb (n, 3 * 2d) -> (n, 2 * 2d). Returns matched rows, embeddings and match counts per centre."""
    keys = [(str(c), int(f)) for c, f in zip(z["case_id"], z["fdi_report"])]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (case_id, fdi_report) in embeddings")
    key = {k: i for i, k in enumerate(keys)}
    idx = np.array([key.get((str(c), int(f)), -1) for c, f in zip(df["case_id"], df["fdi_report"])])
    keep = idx >= 0
    E = np.asarray(z["emb"])[idx[keep]]
    if E.shape[1] % 3 == 0 and E.shape[1] > 0:
        e = E.reshape(len(E), 3, -1)
        E = np.concatenate([(e[:, 0] + e[:, 1]) / 2, e[:, 2]], axis=1)
    cen = df["case_id"].str[0]
    info = {"matched": int(keep.sum()), "dropped": int((~keep).sum()),
            "dropped_by_centre": cen[~keep].value_counts().to_dict()}
    return df[keep].reset_index(drop=True), E, info


def _reference_onehot(d: pd.DataFrame) -> np.ndarray:
    """Tooth position (1-8), upper/lower and centre as 0/1 columns (fair for a linear model)."""
    pos = np.stack([(d["pos_in_quadrant"] == k).to_numpy() for k in range(1, 9)], axis=1)
    cen = np.stack([(d["centre_code"] == k).to_numpy() for k in range(3)], axis=1)
    return np.hstack([pos, d[["upper"]].to_numpy(), cen]).astype(float)


def evaluate_embeddings(df: pd.DataFrame, emb: np.ndarray, folds: dict[str, int], features: list[str],
                        n_pca: int = 32, seed: int = 0, preds: list | None = None) -> pd.DataFrame:
    """Three more rows on the same folds: 'reference (linear)' (logistic regression on the one-hot reference
    only), 'dino' (standardise -> PCA -> logistic regression on embeddings + one-hot reference) and
    'basic+histogram+dino' (gradient boosting on the features + reference + PCA components). Scaling and PCA
    are fitted on the training folds only. emb rows align with df rows (see align_embeddings)."""
    df = df.assign(fold=df["case_id"].map(folds), pos_in_quadrant=df["fdi_report"] % 10,
                   upper=(df["fdi_report"] // 10).isin([1, 2]).astype(int),
                   centre_code=df["case_id"].str[0].map({"F": 0, "P": 1, "S": 2}))
    rows = []
    for t in TYPES:
        sel = (df[t].notna() & df["fold"].notna()).to_numpy()
        d, E = df[sel], emb[sel]
        if d[t].nunique() < 2:
            continue
        p_dino, p_comb, p_ref = (np.full(len(d), np.nan) for _ in range(3))
        R = _reference_onehot(d)
        for k in sorted(d["fold"].unique()):
            tr, te = (d["fold"] != k).to_numpy(), (d["fold"] == k).to_numpy()
            y = d[t].to_numpy()
            if len(np.unique(y[tr])) < 2:
                continue
            pca = make_pipeline(StandardScaler(), PCA(n_components=min(n_pca, E.shape[1], tr.sum() - 1), random_state=seed))
            Ztr, Zte = pca.fit_transform(E[tr]), pca.transform(E[te])
            lr = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
            lr.fit(np.hstack([Ztr, R[tr]]), y[tr])
            p_dino[te] = lr.predict_proba(np.hstack([Zte, R[te]]))[:, 1]
            lr0 = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(R[tr], y[tr])
            p_ref[te] = lr0.predict_proba(R[te])[:, 1]
            hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
            Xtr = np.hstack([d.loc[tr, features + REFERENCE].to_numpy(dtype=float), Ztr])
            Xte = np.hstack([d.loc[te, features + REFERENCE].to_numpy(dtype=float), Zte])
            hgb.fit(Xtr, y[tr])
            p_comb[te] = hgb.predict_proba(Xte)[:, 1]
        ok = ~np.isnan(p_dino)
        y = d[t].to_numpy()[ok]
        if len(np.unique(y)) < 2:
            continue
        for name, p in (("reference (linear)", p_ref), ("dino", p_dino), ("basic+histogram+dino", p_comb)):
            if preds is not None:
                preds.append(d.loc[ok, ["case_id", "fdi_report"]].assign(finding_type=t, feature_set=name, y=y, p=p[ok]))
            rows.append({"finding_type": t, "centre": "all", "n_teeth": int(ok.sum()), "n_pos": int(y.sum()),
                         "prevalence": float(y.mean()), "auc_features": roc_auc_score(y, p[ok]),
                         "ap_features": average_precision_score(y, p[ok]), "feature_set": name})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--parse-run", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--readers", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--embeddings", type=Path, default=None, help="folder with embeddings.npz (dino_embed.py)")
    ap.add_argument("--net-side", type=Path, default=None, help="S9 pass folder with <case>.side.csv (step 2)")
    ap.add_argument("--results-dir", default=Path("results"), type=Path)
    ap.add_argument("--tag", default="tooth-classifier")
    ap.add_argument("--score-all", action="store_true",
                    help="step 4.1: also write scores.parquet, a 'basic+histogram' probability for every tooth in "
                         "--features (development teeth out of fold; test and centre A teeth from a model trained on "
                         "all development folds). Labels are built for development teeth only")
    a = ap.parse_args(argv)
    feats = pd.read_parquet(a.features / "tooth_features.parquet")
    feats = feats[feats["error"].isna() & feats["fdi_mask"].notna()].copy()
    feats["fdi_report"] = feats["fdi_report"].astype(int)
    feats_all = feats.copy()                                              # every tooth, for --score-all
    sp = pd.read_csv(a.splits)
    dev = sp[sp["role"] == "dev"]
    feats = feats[feats["case_id"].isin(set(dev["case_id"]))]            # never the locked test set
    reps, bad = select_reports(a.manifest, a.parse_run, "en", "PFS", EXCLUDE)
    reps = reps[reps["case_id"].isin(set(dev["case_id"]))]                # reports of development cases only
    bad_cases = {c for c, _ in bad}
    reps = reps[~reps["case_id"].isin(bad_cases)][["case_id", "report_id", "report_x"]]
    feats = feats[~feats["case_id"].isin(bad_cases | set(EXCLUDE)) & ~feats["truncated"].astype(bool)]
    inst = pd.read_parquet(a.parse_run / "instances_en.parquet")
    inst = inst[inst["case_id"].isin(set(dev["case_id"]))]
    silent = silent_authors(pd.read_csv(a.readers / "profiles.csv"), a.min_n)
    labels = tooth_labels(feats, reps, inst, silent)
    df = feats.merge(labels, on=["case_id", "fdi_report"])
    folds = dict(zip(dev["case_id"], dev["fold"]))
    match_info = None
    base = [c for c in FEATURES if c in df.columns]
    preds: list = []
    res = pd.concat([evaluate(df, folds, features=base, preds=preds, set_name="basic").assign(feature_set="basic"),
                     evaluate(df, folds, features=feature_columns(df), preds=preds,
                              set_name="basic+histogram").assign(feature_set="basic+histogram")],
                    ignore_index=True)
    if a.embeddings is not None:
        z = np.load(a.embeddings / "embeddings.npz")
        dfe, E, match_info = align_embeddings(df, z)
        common = pd.concat([evaluate(dfe, folds, features=feature_columns(dfe), preds=preds,
                                     set_name="basic+histogram (same teeth)").assign(feature_set="basic+histogram (same teeth)"),
                            evaluate_embeddings(dfe, E, folds, feature_columns(dfe), preds=preds)], ignore_index=True)
        res = pd.concat([res, common], ignore_index=True)
    side_info = None
    if a.net_side is not None:
        dfn, cols, side_info = attach_side(df, load_side(a.net_side, sorted(df["case_id"].unique())))
        net = [c for c in cols if c.startswith("net_feat_")]
        conf = [c for c in cols if c in CONF]
        hist = feature_columns(df)
        res = pd.concat([res] + [evaluate(dfn, folds, features=f, preds=preds, set_name=n).assign(feature_set=n)
                                 for n, f in (("basic+histogram+net", hist + net),
                                              ("basic+histogram+net+conf", hist + net + conf))], ignore_index=True)
        print(json.dumps({"net_side": side_info}), flush=True)
    scores, score_info = None, None
    if a.score_all:
        hist = feature_columns(df)
        scores = score_all(df, feats_all, folds, hist)
        role = dict(zip(sp["case_id"], sp["role"]))
        # on labelled development teeth the scores must equal evaluate's out-of-fold predictions
        k = ["case_id", "fdi_report", "finding_type"]
        ref = pd.concat(preds, ignore_index=True)
        ref = ref[ref["feature_set"] == "basic+histogram"][k + ["p"]]
        chk = ref.merge(scores[k + ["p"]], on=k, how="left", suffixes=("_eval", "_score"))
        if chk["p_score"].isna().any() or not np.array_equal(chk["p_eval"].to_numpy(), chk["p_score"].to_numpy()):
            raise SystemExit("score_all does not reproduce evaluate's out-of-fold predictions")
        n_teeth = feats_all.groupby(feats_all["case_id"].map(role)).size().to_dict()
        n_scored = scores.drop_duplicates(["case_id", "fdi_report"]).groupby(
            scores.drop_duplicates(["case_id", "fdi_report"])["case_id"].map(role)).size().to_dict()
        score_info = {"teeth_in_features_by_role": n_teeth, "teeth_scored_by_role": n_scored,
                      "labelled_dev_scores_equal_evaluate": len(chk), "sources": scores["source"].value_counts().to_dict()}
        print(json.dumps({"score_all": score_info}), flush=True)
    run_id = make_run_id(a.tag)
    out = a.results_dir / "perception" / run_id
    out.mkdir(parents=True, exist_ok=False)
    if scores is not None:
        scores.to_parquet(out / "scores.parquet", index=False)
    res.to_csv(out / "auc_by_type.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    labels.to_parquet(out / "tooth_labels.parquet", index=False)
    summ = {"run_id": run_id, "n_teeth": len(df), "n_cases": int(df["case_id"].nunique()), "silent_cells_used": len(silent),
            "embedding_match": match_info if a.embeddings is not None else None, "net_side_match": side_info,
            "score_all": score_info,
            "note": "rows without auc_reference: compare with 'reference (linear)' and the '(same teeth)' rows"}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    write_provenance(out, extra={**summ, "features": str(a.features), "readers": str(a.readers), "splits": str(a.splits),
                                 "parse_run": str(a.parse_run), "manifest": str(a.manifest), "min_n": a.min_n,
                                 "excluded": EXCLUDE, "embeddings": str(a.embeddings) if a.embeddings else None,
                                 "net_side": str(a.net_side) if a.net_side else None})
    print(res.round(3).to_string(index=False))
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
