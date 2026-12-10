#!/usr/bin/env bash
#SBATCH --job-name=pr-v2v2r-train
#SBATCH --partition=gpu
#SBATCH --qos=a100
#SBATCH --account=uzk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# Baseline report model, step 3 (DECISIONS 2026-12-04): V2V2R's report model retrained on OUR development cases
# only, with the submitted train_vision_lora.py and the released arm-6 settings (V2V2R jobs/vision_sft.sh at
# 05209fe, job 556541): --arm vision+language, bf16 Qwen3.5-9B, evidence weight 0.04, 2 epochs, lr 1e-4,
# grad-accum 16 (defaults), max length 8192, seed 42, 30 eval cases, 6 workers. Rows: data/v2v2r_rows (step 2).
# Added, both audit switches (DECISIONS 2026-12-03, baseline definition): --forbid-cases (locked test set +
# centre A; the run stops if any is in the rows) and --seed-init (reproducible LoRA initialisation).
#   MODE=check sbatch --time=00:40:00 jobs/v2v2r_train.sbatch    # 32 rows, 1 epoch, 2 eval cases: does it run?
#   MODE=full  sbatch jobs/v2v2r_train.sbatch                    # the baseline (~10 A100-hours)
# Adapter + train_meta.json under data/ (gitignored); log lines and train_meta.json copied to results/baseline/.
set -euo pipefail
PROJECT_DIR=/msc/home/ssingh54/partial-refs; cd "$PROJECT_DIR"
MODE=${MODE:?MODE=check|full}
ROWS_DIR=$PROJECT_DIR/data/v2v2r_rows/ours-a7036317a084
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084          # image root of the rows (<case>/images/...)
MODEL=$PROJECT_DIR/models/Qwen3.5-9B
PY=$HOME/miniconda3/envs/pr_train/bin/python
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external)" ] && echo "-dirty" || true)
RUN=$(date +%Y%m%d-%H%M)-${SHA}-v2v2r-train-${MODE}-${SLURM_JOB_ID:-none}
OUT=$PROJECT_DIR/data/v2v2r_baseline/$RUN
RES=$PROJECT_DIR/results/baseline/$RUN
mkdir -p "$OUT" "$RES"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} mode=$MODE sha=$SHA start=$(date -Is) out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch,transformers,peft;print('torch',torch.__version__,'transformers',transformers.__version__,'peft',peft.__version__)"

# locked test set + centre A, from the split
"$PY" - "$RES/forbid_cases.txt" <<'PY'
import csv, sys
ids = sorted(r["case_id"] for r in csv.DictReader(open("configs/splits/v1/splits.csv")) if r["role"] in ("test", "external_A"))
open(sys.argv[1], "w").write("\n".join(ids) + "\n")
print(f"forbid list: {len(ids)} cases")
PY

ARGS=(--arm vision+language --rows "$ROWS_DIR/sft_targets.jsonl" --model "$MODEL" --evidence-weight 0.04
      --workers 6 --forbid-cases "$RES/forbid_cases.txt" --seed-init --out "$OUT")
if [ "$MODE" = check ]; then ARGS+=(--limit 32 --epochs 1 --eval-cases 2); else ARGS+=(--epochs 2 --eval-cases 30); fi

export VQA_SFT_ROOT=$Q PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$PROJECT_DIR/.cache/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "train_vision_lora.py ${ARGS[*]}"
t0=$(date +%s)
set +e      # a failed run must still write its summary below
(cd "$PROJECT_DIR/external/odin2026/vqa" && "$PY" code/train_vision_lora.py "${ARGS[@]}") 2>&1 | tee "$OUT/train.log"
rc=${PIPESTATUS[0]}
set -e
echo "exit=$rc seconds=$(( $(date +%s) - t0 ))"

# [DROP] lines come from the dataloader workers: train_meta.json's "dropped" stays empty with --workers > 0
grep -E "^\[(INFO|PASS|WARN|FAIL|DROP)\]|'eval_loss'|'train_loss'|train_runtime" "$OUT/train.log" > "$RES/train_log_summary.txt" || true
for f in "$OUT"/train_meta.json "$OUT"/*/train_meta.json; do [ -f "$f" ] && cp "$f" "$RES/" && break; done
echo "results: $RES  adapter: $OUT"
echo "done=$(date -Is)"
exit "$rc"
