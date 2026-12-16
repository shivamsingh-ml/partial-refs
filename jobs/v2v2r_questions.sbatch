#!/usr/bin/env bash
#SBATCH --job-name=pr-v2v2r-q
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Baseline training questions, step 1 (DECISIONS 2026-12-04): facts, rendered images and qa_pairs.jsonl per case,
# made by the SUBMITTED pipeline (external/odin2026/inference.py -> competition_runner.py --no-server) on the masks
# of OUR retrained segmentation (data/seg_eval/ours-a7036317a084-all-side), as V2V2R made its training images from
# its own segmentation's masks. CPU only: segmentation skipped (PRECOMPUTED_MASK), no vLLM (VLM_STOP_BEFORE_INFERENCE).
# Off-by-default switches used: PRECOMPUTED_MASK, KEEP_VQA_DIR, KEEP_VQA_IMAGES, VLM_STOP_BEFORE_INFERENCE.
# Output per case (outside the repo, derived from scans): $OUT/<case>/{facts,images,qa_pairs.jsonl,...}
#   diagnostic: CASE_IDS=A,B,C sbatch jobs/v2v2r_questions.sbatch
#   full:       sbatch --array=0-19 jobs/v2v2r_questions.sbatch          (development cases split in NPARTS=20 parts;
#               retry failed parts with e.g. --array=3,7 -- finished cases are skipped)
#   step 5 (DECISIONS 2026-12-16): ROLES=test,external_A OUT=data/v2v2r_questions/ours-a7036317a084-heldout \
#               NPARTS=4 sbatch --array=0-3 jobs/v2v2r_questions.sbatch   (the 202 held-out cases; scans only, no
#               report or label is read)
# Prints only status, timings and counts.
set -euo pipefail
PROJECT_DIR=/msc/home/ssingh54/partial-refs; cd "$PROJECT_DIR"
DATA_DIR=/msc/home/ssingh54/Datasets/ToothFairy4
APP=$PROJECT_DIR/external/odin2026
MASKS=$PROJECT_DIR/data/seg_eval/ours-a7036317a084-all-side
OUT=${OUT:-$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084}
case "$OUT" in /*) ;; *) OUT=$PROJECT_DIR/$OUT ;; esac
ROLES=${ROLES:-dev}
PR_PY=$HOME/miniconda3/envs/cbct_partialref/bin/python
# NPARTS is fixed (not the number of submitted tasks), so a retry with --array=3,7 runs exactly parts 3 and 7
NPARTS=${NPARTS:-20}; PART=${SLURM_ARRAY_TASK_ID:-0}
[ "$PART" -lt "$NPARTS" ] || { echo "part $PART >= NPARTS $NPARTS"; exit 2; }
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external)" ] && echo "-dirty" || true)
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} part=$PART/$NPARTS sha=$SHA start=$(date -Is)"

if [ -n "${CASE_IDS:-}" ]; then
  CASES=${CASE_IDS//,/ }; NPARTS=1
else   # cases of the split roles in ROLES (default: development), sorted, every NPARTS-th starting at PART
  CASES=$("$PR_PY" - "$NPARTS" "$PART" "$ROLES" <<'PY'
import csv, sys
n, k, roles = int(sys.argv[1]), int(sys.argv[2]), set(sys.argv[3].split(","))
dev = sorted(r["case_id"] for r in csv.DictReader(open("configs/splits/v1/splits.csv")) if r["role"] in roles)
print(" ".join(dev[k::n]))
PY
)
fi
[ -n "$CASES" ] || { echo "no cases for ROLES=$ROLES"; exit 2; }
echo "cases: $(echo $CASES | wc -w)"
mkdir -p "$OUT"; echo "$(date -Is) job=${SLURM_JOB_ID:-none} part=$PART sha=$SHA roles=$ROLES masks=$MASKS" >> "$OUT/RUNS.txt"

export VLM_PYTHON=$HOME/miniconda3/envs/pr_serve/bin/python
export VLM_CODE_DIR=$APP/vqa/code VLM_SCHEMA=$APP/vqa/schema/schema.json VLM_MODEL_PATH=/dev/null
export VLM_STOP_BEFORE_INFERENCE=1 KEEP_VQA_IMAGES=1 REPORT_FALLBACK_ON_ERROR=0 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 TMPDIR=${SLURM_TMPDIR:-/tmp}
set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate umamba2; set -u

n_ok=0; n_fail=0
for CID in $CASES; do
  if [ -s "$OUT/$CID/qa_pairs.jsonl" ]; then echo "SKIP $CID (done)"; n_ok=$((n_ok+1)); continue; fi
  W=$(mktemp -d); IN=$W/input/images/cbct; mkdir -p "$IN" "$OUT"
  t0=$(date +%s)
  # success = pipeline exit 0, a non-empty qa_pairs.jsonl, and no silent facts fallback (the submitted runner only
  # warns when the facts audit fails or the facts file is missing; training data must not carry that)
  if python -c "import SimpleITK as s,sys; s.WriteImage(s.ReadImage(sys.argv[1]), sys.argv[2])" \
        "$DATA_DIR/$CID/cbct/volume.nii.gz" "$IN/$CID.mha" > "$W/log.txt" 2>&1 \
     && (cd "$APP" && CASE_ID=$CID PRECOMPUTED_MASK=$MASKS/$CID.nii.gz KEEP_VQA_DIR=$W/keep INPUT_DIR=$W/input \
        OUTPUT_DIR=$W/output python inference.py) >> "$W/log.txt" 2>&1 && [ -s "$W/keep/qa_pairs.jsonl" ] \
     && ! grep -qE "audit_facts failed|upstream facts file missing" "$W/log.txt"; then
    cp "$W/log.txt" "$W/keep/pipeline_log.txt"
    # copy to a temp name on the output filesystem, then rename: a case dir exists only when complete
    rm -rf "${OUT:?}/.tmp_$CID"; cp -r "$W/keep" "$OUT/.tmp_$CID"
    rm -rf "${OUT:?}/$CID"; mv "$OUT/.tmp_$CID" "$OUT/$CID"
    n_img=$(find "$OUT/$CID/images" -name '*.png' | wc -l)
    echo "OK $CID seconds=$(( $(date +%s) - t0 )) images=$n_img"; n_ok=$((n_ok+1))
  else
    mkdir -p "$OUT/_failed"; cp "$W/log.txt" "$OUT/_failed/$CID.log"
    echo "FAILED $CID seconds=$(( $(date +%s) - t0 )) log=$OUT/_failed/$CID.log"; n_fail=$((n_fail+1))
  fi
  rm -rf "$W"
done
echo "done=$(date -Is) ok=$n_ok failed=$n_fail"
[ "$n_fail" -eq 0 ]
