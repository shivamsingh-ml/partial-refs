#!/usr/bin/env bash
#SBATCH --job-name=pr-v2v2r-rows
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Baseline training rows, step 2 (DECISIONS 2026-12-04): the development cases' questions (step 1,
# jobs/v2v2r_questions.sbatch) + V2V2R's August answers + V2V2R's screened teacher prose -> training rows with
# the submitted build_sft_targets.py and the arm-6 recipe reproduced exactly by job 632009.
# Rows stay outside the repo (data/, gitignored); counts go to results/baseline/.
#   sbatch jobs/v2v2r_rows.sbatch
set -euo pipefail
source /msc/home/ssingh54/partial-refs/jobs/env.sh
cd "$PROJECT_DIR"
BACKUP=${BACKUP:-$HOME/TF4_Chen_Backup}
P=$BACKUP/extract/project_ToothFairy4
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084
ROWS=$PROJECT_DIR/data/v2v2r_rows/ours-a7036317a084
SCHEMA=$PROJECT_DIR/external/odin2026/vqa/schema/schema.json          # = V2V2R e6d1216 schema (sha256 8a91c0a7cf39)
EVID=$P/outputs/training_results/vsft_pool_training/evidence_27b_screened
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is) sha=$(git rev-parse --short HEAD)"

# V2V2R's August answers for its validation cases (not extracted yet)
if [ ! -d "$P/dataset/validate/outputs/ground_truth" ]; then
  zstd -dc "$BACKUP/project_ToothFairy4_final.tar.zst" | tar -xf - -C "$BACKUP/extract" --wildcards \
    "project_ToothFairy4/dataset/validate/outputs/ground_truth/*"
fi

python -m partialref.baseline.v2v2r_rows assemble --questions "$Q" \
  --gt-train "$P/dataset/training/outputs/ground_truth_human" --gt-val "$P/dataset/validate/outputs/ground_truth" \
  --schema "$SCHEMA" --out "$ROWS"

# arm-6 recipe (V2V2R f0bfd0c; reproduced by job 632009). VQA_SFT_ROOT = the questions folder (image paths are
# <case>/images/...); it has no dataset/validate/images, so V2V2R's validation-case refusal is empty: our 22 V2V2R
# validation cases are development cases here (DECISIONS option A).
( cd "$Q" && VQA_SFT_ROOT="$Q" python "$PROJECT_DIR/external/odin2026/vqa/code/build_sft_targets.py" \
    --qa-jsonl "$ROWS/qa_pairs.jsonl" --gt-dir "$ROWS/gt" --schema "$SCHEMA" \
    --include-arch --evidence-from "$EVID" \
    --supervise maxilla_sinus_left.scope maxilla_sinus_right.scope \
    --neg-cap 6.0 --seed 42 \
    --out "$ROWS/sft_targets.jsonl" )

RUN=$(python -c "from partialref.provenance import make_run_id; print(make_run_id('v2v2r-rows-${SLURM_JOB_ID:-none}'))")
python -m partialref.baseline.v2v2r_rows count --rows "$ROWS/sft_targets.jsonl" --gt-dir "$ROWS/gt" \
  --evidence "$EVID" --out "results/baseline/$RUN"
cp "$ROWS/assemble.json" "results/baseline/$RUN/assemble.json"
echo "results: results/baseline/$RUN"
echo "done=$(date -Is)"
