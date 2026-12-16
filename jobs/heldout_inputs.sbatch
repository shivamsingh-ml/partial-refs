#!/usr/bin/env bash
#SBATCH --job-name=pr-heldout-inputs
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Step 5 inputs, part 2 (reports/EVAL_PLAN.md): after the held-out questions (jobs/v2v2r_questions.sbatch with
# ROLES=test,external_A), assemble one qa_pairs.jsonl with relative image paths, a facts folder and the classifier
# score table (all-development model) for the 202 held-out cases (partialref.system.heldout_inputs). Stops if any
# case lacks questions or facts. No report or label of a held-out case is read.
#   sbatch --dependency=afterok:<questions array job> jobs/heldout_inputs.sbatch
set -euo pipefail
source /msc/home/ssingh54/partial-refs/jobs/env.sh
cd "$PROJECT_DIR"
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084-heldout
OUT=$PROJECT_DIR/data/system_inputs/heldout-ours-a7036317a084
SCORES=$PROJECT_DIR/results/perception/20261211-1557-0cf78b2-tooth-classifier-seg/scores.parquet
RUN=$(python -c "from partialref.provenance import make_run_id; print(make_run_id('heldout-inputs-${SLURM_JOB_ID:-none}'))")
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is) run=$RUN"
python -m partialref.system.heldout_inputs --questions "$Q" --scores "$SCORES" --splits configs/splits/v1/splits.csv \
  --roles test,external_A --out "$OUT" --results "results/system/$RUN"
echo "results: results/system/$RUN  inputs: $OUT done=$(date -Is)"
