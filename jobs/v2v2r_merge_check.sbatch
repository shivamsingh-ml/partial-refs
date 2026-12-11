#!/usr/bin/env bash
#SBATCH --job-name=pr-v2v2r-mcheck
#SBATCH --partition=gpu
#SBATCH --qos=a100
#SBATCH --account=uzk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Baseline report model, step 3c (partialref.baseline.merge_check): does the merged AWQ checkpoint, served by the
# submitted vLLM server, answer like the trained model (bf16 + adapter, the training path)? 30 rows (22 tooth,
# 8 arch) of 4 of the training run's eval cases (held out of training; development cases only), greedy on both
# sides; plus bf16 with the adapter switched off (control) and served-vs-training prompt length. Order: select (CPU) -> hf (transformers, frees the GPU) -> vLLM server on the merged model -> vllm ->
# compare. Counts only in the log and results; raw answers stay under data/ (gitignored).
#   sbatch jobs/v2v2r_merge_check.sbatch
set -euo pipefail
PROJECT_DIR=/msc/home/ssingh54/partial-refs; cd "$PROJECT_DIR"
TRAIN_RUN=20261210-1048-c122add-v2v2r-train-full-635394
ADAPTER=$PROJECT_DIR/data/v2v2r_baseline/$TRAIN_RUN/adapter
MERGED=$PROJECT_DIR/models/Qwen3.5-9B-AWQ-v2v2r-baseline
BASE=$PROJECT_DIR/models/Qwen3.5-9B
ROWS=$PROJECT_DIR/data/v2v2r_rows/ours-a7036317a084/sft_targets.jsonl
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084
CASES=F016,P005,P015,S0000                   # eval cases of $TRAIN_RUN (train_meta.json eval_cases); centres F, P, S
APP=$PROJECT_DIR/external/odin2026
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external)" ] && echo "-dirty" || true)
RUN=$(date +%Y%m%d-%H%M)-${SHA}-v2v2r-merge-check-${SLURM_JOB_ID:-none}
D=$PROJECT_DIR/data/v2v2r_baseline/merge_check/$RUN
RES=$PROJECT_DIR/results/baseline/$RUN
mkdir -p "$D" "$RES"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} sha=$SHA start=$(date -Is) dir=$D"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export PYTHONPATH=$PROJECT_DIR/src PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export HF_HOME=$PROJECT_DIR/.cache/hf VLLM_CACHE_ROOT=$PROJECT_DIR/.cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_DIR/.cache/inductor TRITON_CACHE_DIR=$PROJECT_DIR/.cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN_PY=$HOME/miniconda3/envs/pr_train/bin/python
SERVE_PY=$HOME/miniconda3/envs/pr_serve/bin/python

"$TRAIN_PY" -m partialref.baseline.merge_check select --rows "$ROWS" --cases "$CASES" --per-case 8 --out "$D"
t0=$(date +%s)
"$TRAIN_PY" -m partialref.baseline.merge_check hf --sel "$D/rows.jsonl" --model "$BASE" --adapter "$ADAPTER" \
  --root "$Q" --out "$D/hf.jsonl"
echo "hf seconds=$(( $(date +%s) - t0 ))"

# the submitted server, same settings as the pipeline (jobs/v2v2r_vlm_check.sbatch)
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))
(cd "$APP/vqa" && exec "$SERVE_PY" code/competition_runner.py --serve-only --case-id SERVER --volume /dev/null \
   --mask /dev/null --out-dir "$D/server" --model "$MERGED" --port "$PORT" --max-model-len 32768 \
   --gpu-memory-utilization 0.85 --max-images-per-prompt 3) > "$D/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  grep -q "\[serve-only\] ready" "$D/server.log" && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; tail -5 "$D/server.log"; exit 1; }
  sleep 5
done
grep "\[serve-only\]" "$D/server.log" || { echo "server not ready"; exit 1; }
t0=$(date +%s)
"$SERVE_PY" -m partialref.baseline.merge_check vllm --sel "$D/rows.jsonl" --port "$PORT" --root "$Q" --out "$D/vllm.jsonl"
echo "vllm seconds=$(( $(date +%s) - t0 ))"
grep -iE "content.format|chat template" "$D/server/vllm_startup.log" "$D/server.log" 2>/dev/null | head -5 || true

"$SERVE_PY" -m partialref.baseline.merge_check compare --dir "$D"
cp "$D/compare.json" "$RES/"
echo "results: $RES done=$(date -Is)"
