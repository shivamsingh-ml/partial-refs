#!/usr/bin/env bash
#SBATCH --job-name=pr-v2v2r-merge
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=uzk
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Baseline report model, step 3b: merge the trained LoRA adapter (jobs/v2v2r_train.sbatch, MODE=full) into the AWQ
# checkpoint that serves reports, with the submitted merge_vision_lora.py, as V2V2R did for arm 6 (V2V2R job
# 556543: 65 s, CPU, "all 214 merged tensors bit-identical ... the merge is exact"). No GPU, no model loaded:
# safetensors shards in, shards out. The script checks the arm/rank against train_meta.json (beside adapter/),
# that every merged tensor is identical in bf16 and AWQ, and the size of the change (median ||dW||/||W||).
# It does NOT check that the merged model answers like the adapter-applied one: that is the next, GPU, check.
#   TRAIN_RUN=<folder in data/v2v2r_baseline> sbatch jobs/v2v2r_merge.sbatch
# Dry run on the check-run adapter (proves the job works before the real adapter exists; delete OUT after):
#   TRAIN_RUN=20261210-1040-c122add-v2v2r-train-check-635389 OUT=$PWD/data/merge_dryrun sbatch jobs/v2v2r_merge.sbatch
# Our system / ablation (step 4.4): TRAIN_DIR=data/system_train TRAIN_RUN=<run> OUT=$PWD/models/<name> sbatch ...
# Checkpoint -> models/Qwen3.5-9B-AWQ-v2v2r-baseline (gitignored); log copied to results/baseline/<run>.
set -euo pipefail
PROJECT_DIR=/msc/home/ssingh54/partial-refs; cd "$PROJECT_DIR"
TRAIN_RUN=${TRAIN_RUN:?TRAIN_RUN=<folder in data/v2v2r_baseline>}
TRAIN_DIR=${TRAIN_DIR:-data/v2v2r_baseline}                # data/system_train for our system and its ablation
ADAPTER=$PROJECT_DIR/$TRAIN_DIR/$TRAIN_RUN/adapter
OUT=${OUT:-$PROJECT_DIR/models/Qwen3.5-9B-AWQ-v2v2r-baseline}   # OUT=... only for the dry run on the check adapter
PY=$HOME/miniconda3/envs/pr_train/bin/python
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "[FAIL] no adapter in $ADAPTER"; exit 1; }
[ -f "$ADAPTER/../train_meta.json" ]        || { echo "[FAIL] no train_meta.json beside $ADAPTER"; exit 1; }
[ -e "$OUT" ] && { echo "[FAIL] $OUT exists; move it away first (no --force here)"; exit 1; }
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external)" ] && echo "-dirty" || true)
RUN=$(date +%Y%m%d-%H%M)-${SHA}-v2v2r-merge-${SLURM_JOB_ID:-none}
RES=$PROJECT_DIR/results/$([ "$TRAIN_DIR" = data/v2v2r_baseline ] && echo baseline || echo system)/$RUN
mkdir -p "$RES"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} sha=$SHA start=$(date -Is) adapter=$ADAPTER out=$OUT"

set +e
(cd "$PROJECT_DIR/external/odin2026/vqa" && "$PY" code/merge_vision_lora.py --adapter "$ADAPTER" --out "$OUT" \
    --train-base "$PROJECT_DIR/models/Qwen3.5-9B" --target-base "$PROJECT_DIR/models/Qwen3.5-9B-AWQ") \
    2>&1 | tee "$RES/merge.log"
rc=${PIPESTATUS[0]}
set -e
echo "train_run=$TRAIN_RUN" > "$RES/inputs.txt"
(cd "$OUT" 2>/dev/null && sha256sum *.safetensors) >> "$RES/inputs.txt" || true
echo "exit=$rc results: $RES done=$(date -Is)"
exit "$rc"
