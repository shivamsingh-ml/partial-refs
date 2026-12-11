#!/usr/bin/env bash
#SBATCH --job-name=pr-teeth-seg
#SBATCH --partition=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Step 4.1 (reports/STEP4_DESIGN.md; DECISIONS 2026-12-11): the per-tooth classifier ('basic+histogram', D2) on the
# OUTLINES OUR SYSTEM HAS AT TEST TIME -- the retrained segmentation's masks, the same ones V2V2R's images are drawn
# from -- instead of the reference outlines it was developed on.
#   1. refactor check: reference-outline features of 5 development scans (F, P, S; 2 with label fixes) must equal the reference run
#      (20261117-1210-ba799a2) bit for bit (measure() was split out of case_rows)
#   2. features on segmentation outlines, every scan of the split (development, test, centre A); no reports read
#   3. sanity: for development teeth found in both, segmentation- vs reference-outline features (Spearman per
#      feature), and how many teeth match as numbered vs left/right mirrored
#   4. classifier on segmentation-outline features: development AUCs (labels from the reports, development only, as
#      before) and --score-all: a probability for every tooth (development out of fold; test + centre A from a
#      model trained on all development folds; reports of test/centre A are never read)
#   MODE=check sbatch --time=00:30:00 jobs/tooth_scores_seg.sbatch   # steps 1-3 on 5 scans; no classifier
#   MODE=full  sbatch jobs/tooth_scores_seg.sbatch                   # step 1 as in check, steps 2-4 on all
set -euo pipefail
cd /msc/home/ssingh54/partial-refs
MODE=${MODE:?MODE=check|full}
PY=$HOME/miniconda3/envs/cbct_partialref/bin/python
export PYTHONPATH=$PWD/src PYTHONHASHSEED=0 OMP_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs configs)" ] && echo "-dirty" || true)
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} mode=$MODE sha=$SHA start=$(date -Is)"
REF_FEAT=results/perception/20261117-1210-ba799a2-tooth-features-dense-fixed
REF_CLF=results/perception/20261210-1102-dc17caa-tooth-classifier-net
MASKS=data/seg_eval/ours-a7036317a084-all-side
TF4=/msc/home/ssingh54/Datasets/ToothFairy4
TF3=/msc/home/ssingh54/sae_tooth/data/raw/toothfairy3
SPLITS=configs/splits/v1/splits.csv
# check: 5 scans, one per centre and role (P/F/S development, one test, one centre A)
# refactor check on one F, P and S scan, two of them with label fixes (P041, S0002)
REFCASES=F001,P001,P041,S0000,S0002
if [ "$MODE" = check ]; then SEL=(--cases P001,F001,S0000,"$("$PY" -c "import pandas as p; s=p.read_csv('$SPLITS'); print(s[s.role=='test'].case_id.min())")",A003); else SEL=(); fi
run_id() { grep -o '"run_id": "[^"]*"' | head -1 | cut -d'"' -f4; }

# 1. refactor check
R1=results/perception/$("$PY" -m partialref.perception.tooth_features --splits "$SPLITS" --tf3-dir "$TF3" --workers 8 \
   --cases "$REFCASES" --tag tooth-features-refactor-check --fixes configs/seg/label_fixes_v1.json | run_id)
"$PY" - "$REF_FEAT" "$R1" <<'PY'
import sys, pandas as pd
k = ["case_id", "fdi_mask"]
b = pd.read_parquet(f"{sys.argv[2]}/tooth_features.parquet")
a = pd.read_parquet(f"{sys.argv[1]}/tooth_features.parquet")
a = a[a["case_id"].isin(set(b["case_id"]))].sort_values(k).reset_index(drop=True)
b = b.sort_values(k).reset_index(drop=True)
same = a.shape == b.shape and list(a.columns) == list(b.columns) and a.equals(b)
print(f"refactor check: {b['case_id'].nunique()} scans, reference {a.shape}, new {b.shape}, bit-identical: {same}")
if not same:
    sys.exit("refactor changed the reference-outline features")
PY

# 2. segmentation-outline features
TAG=tooth-features-seg$([ "$MODE" = check ] && echo -check || true)
FEAT=results/perception/$("$PY" -m partialref.perception.tooth_features --splits "$SPLITS" --masks "$MASKS" \
   --tf4-dir "$TF4" --workers 8 "${SEL[@]}" --tag "$TAG" | tee /dev/stderr | run_id)
echo "features: $FEAT"

# 3. sanity: segmentation vs reference outlines, development teeth found in both
"$PY" - "$REF_FEAT" "$FEAT" <<'PY'
import sys, numpy as np, pandas as pd
from partialref.perception.tooth_classifier import feature_columns
from partialref.perception.tooth_features import mirror
ref = pd.read_parquet(f"{sys.argv[1]}/tooth_features.parquet"); ref = ref[ref["error"].isna()]
seg = pd.read_parquet(f"{sys.argv[2]}/tooth_features.parquet"); seg = seg[seg["error"].isna()]
print(f"segmentation features: {seg['case_id'].nunique()} scans, {len(seg)} teeth; errors: "
      f"{sorted(set(pd.read_parquet(sys.argv[2] + '/tooth_features.parquet').query('error.notna()')['case_id']))}")
ref = ref[ref["case_id"].isin(set(seg["case_id"]))]
k = ["case_id", "fdi_report"]
direct = len(ref.merge(seg[k], on=k))
mirr = len(ref.merge(seg[k].assign(fdi_report=seg["fdi_report"].map(lambda f: mirror(int(f)))), on=k))
print(f"reference teeth {len(ref)}: matched as numbered {direct}, if mirrored {mirr}")
if direct < mirr:
    sys.exit("numbering conventions disagree")
m = ref.merge(seg, on=k, suffixes=("_ref", "_seg"))
rows = []
for f in feature_columns(ref):
    x, y = m[f + "_ref"].astype(float), m[f + "_seg"].astype(float)
    ok = x.notna() & y.notna()
    rows.append({"feature": f, "n": int(ok.sum()), "spearman": x[ok].corr(y[ok], method="spearman") if ok.sum() > 2 else np.nan,
                 "median_ref": x[ok].median(), "median_seg": y[ok].median()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
PY
[ "$MODE" = check ] && { echo "check done=$(date -Is)"; exit 0; }

# 4. classifier on segmentation outlines + scores for every tooth
export OMP_NUM_THREADS=8
CLF=results/perception/$("$PY" -m partialref.perception.tooth_classifier --features "$FEAT" \
   --parse-run results/extract/20261110-2029-f4df9e5-parse-qwen3-32b-v32-n0-615806 \
   --manifest results/manifest/20261107-1830-c2aa718-manifest --readers results/propensity/20261111-2146-73f16cd-readers-dev \
   --splits "$SPLITS" --score-all --tag tooth-classifier-seg | tee /dev/stderr | run_id)
echo "classifier: $CLF"
"$PY" - "$REF_CLF" "$CLF" <<'PY'
import sys, pandas as pd
a = pd.read_csv(f"{sys.argv[1]}/auc_by_type.csv"); b = pd.read_csv(f"{sys.argv[2]}/auc_by_type.csv")
sel = lambda d: d[(d["feature_set"] == "basic+histogram") & (d["centre"] == "all")].set_index("finding_type")
t = sel(a)[["n_teeth", "auc_features", "auc_reference"]].join(sel(b)[["n_teeth", "auc_features"]], lsuffix="_refoutl", rsuffix="_segoutl")
print("development AUCs, 'basic+histogram', reference vs segmentation outlines (auc_reference = tooth position only):")
print(t.round(3).to_string())
print("(not the same teeth: the segmentation finds, misses and numbers teeth differently)")
PY
# score distributions per role (no labels): development outlines are in-sample for the segmentation network
"$PY" - "$CLF" "$SPLITS" <<'PY'
import sys, pandas as pd
s = pd.read_parquet(f"{sys.argv[1]}/scores.parquet")
role = dict(pd.read_csv(sys.argv[2])[["case_id", "role"]].itertuples(index=False))
s["role"] = s["case_id"].map(role)
q = s.groupby(["finding_type", "role"])["p"].describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%"]]
print("score distributions by role:"); print(q.round(3).to_string())
PY
echo "done=$(date -Is)"
