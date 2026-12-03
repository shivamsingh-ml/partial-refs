#!/usr/bin/env bash
#SBATCH --job-name=pr-teeth-net
#SBATCH --partition=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# PAPER_PLAN step 2 / decision D2 (candidate 2, DECISIONS 2026-11-17): does the retrained segmentation network's view
# of each tooth (audit S9 side tables: mean/std of 32 last-layer features + confidence) improve the per-tooth
# classifier, above all for caries and root-tip infection? Same features, labels, folds, teeth and settings as the
# reference run of 2026-11-17 (A = 'basic+histogram'); new: B = A + network features, C = B + confidence.
#   1. classifier with --net-side            -> results/perception/<run>
#   2. A must reproduce the reference predictions bit for bit (same code path, one thread)
#   3. paired case-bootstrap intervals B-A, C-A, C-B (compare_auc)
#   4. second-dentist comparison for A, B, C (human_reference)
# Development scans only; the locked test set is never read.
#   LIMIT_CHECK=1 sbatch --dependency=afterok:<S9 job> jobs/tooth_module_net.sbatch
#       quick run: steps 1-3 on all development teeth (the classifier needs all folds), 100 bootstrap draws,
#       no step 4; minutes of CPU
#   sbatch jobs/tooth_module_net.sbatch                   (full: 1000 draws + step 4)
# Needs a side table for every development case (fails otherwise). The network was trained on these scans, so
# development-fold gains of B/C over A are an upper bound until the locked test set is scored (PAPER_PLAN step 5).
set -euo pipefail
cd /msc/home/ssingh54/partial-refs
PY=$HOME/miniconda3/envs/cbct_partialref/bin/python
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs configs)" ] && echo "-dirty" || true)
echo "node=$(hostname) job=$SLURM_JOB_ID sha=$SHA check=${LIMIT_CHECK:-0} start=$(date -Is)"
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
FEAT=results/perception/20261117-1210-ba799a2-tooth-features-dense-fixed
REF=results/perception/20261117-1211-ba799a2-tooth-classifier-dense-fixed
SIDE=data/seg_eval/ours-a7036317a084-all-side            # S9 pass, job 630992 (retrained network)
NB=$([ "${LIMIT_CHECK:-0}" = 1 ] && echo 100 || echo 1000)
TAG=tooth-classifier-net$([ "${LIMIT_CHECK:-0}" = 1 ] && echo -check || true)

CLF_ID=$("$PY" -m partialref.perception.tooth_classifier --features "$FEAT" \
  --parse-run results/extract/20261110-2029-f4df9e5-parse-qwen3-32b-v32-n0-615806 \
  --manifest results/manifest/20261107-1830-c2aa718-manifest --readers results/propensity/20261111-2146-73f16cd-readers-dev \
  --splits configs/splits/v1/splits.csv --net-side "$SIDE" --tag "$TAG" | tee /dev/stderr \
  | grep -o '"run_id": "[^"]*"' | head -1 | cut -d'"' -f4)
CLF=results/perception/$CLF_ID; echo "classifier: $CLF"
[ -d "$CLF" ] || { echo "classifier run folder not found"; exit 1; }

"$PY" - "$REF" "$CLF" <<'PY'
import sys, pandas as pd
ref, new = (pd.read_parquet(f"{d}/predictions.parquet") for d in sys.argv[1:])
k = ["case_id", "fdi_report", "finding_type", "feature_set"]
for fs in ("basic+histogram", "basic+histogram|reference"):
    a = ref[ref.feature_set == fs].sort_values(k).reset_index(drop=True)
    b = new[new.feature_set == fs].sort_values(k).reset_index(drop=True)
    same = len(a) == len(b) and a[k + ["y"]].equals(b[k + ["y"]]) and (a["p"].to_numpy() == b["p"].to_numpy()).all()
    print(f"{fs}: reference {len(a)} rows, new {len(b)} rows, identical: {same}")
    if not same:
        sys.exit(f"'{fs}' does not reproduce the reference run")
for fs in ("basic+histogram+net", "basic+histogram+net+conf"):
    b = new[new.feature_set == fs]
    print(f"{fs}: {len(b)} rows; same teeth as A: "
          f"{set(map(tuple, b[k[:3]].to_numpy())) == set(map(tuple, new[new.feature_set == 'basic+histogram'][k[:3]].to_numpy()))}")
PY

"$PY" -m partialref.perception.compare_auc --run "$CLF" --n-boot "$NB" \
  --pairs "basic+histogram+net:basic+histogram,basic+histogram+net+conf:basic+histogram,basic+histogram+net+conf:basic+histogram+net"
if [ "${LIMIT_CHECK:-0}" != 1 ]; then
  for FS in basic+histogram basic+histogram+net basic+histogram+net+conf; do
    "$PY" -m partialref.perception.human_reference --classifier-run "$CLF" --feature-set "$FS"
  done
fi
echo "done=$(date -Is)"
