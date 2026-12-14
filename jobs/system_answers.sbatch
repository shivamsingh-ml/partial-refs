#!/usr/bin/env bash
#SBATCH --job-name=pr-system-answers
#SBATCH --partition=gpu
#SBATCH --qos=a100
#SBATCH --account=uzk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Step 4.5 (reports/STEP4_DESIGN.md; D4.1 b, D4.2 a): per-question answers of our system and of the ablation on the
# threshold fold (development fold 0, 84 cases, held out of both trainings), to choose the thresholds of change C.
# The submitted run_vqa_inference.py on the questions already rendered from our segmentation (step 1; the same
# qa_pairs the training rows came from), behind the submitted vLLM server (competition_runner.py --serve-only), one
# server per model, both models in this one job:
#   system    models/Qwen3.5-9B-AWQ-system           + VQA_TOOTH_SCORES (out-of-fold classifier scores, change A)
#   ablation  models/Qwen3.5-9B-AWQ-system-ablation  (no scores)
# Decoding: the submitted default (sampled at the server's settings), replayable with VQA_DECODE_SEED=0 (audit V7);
# step 5 uses the same. Answers stay in data/ (gitignored); counts go to results/system/.
#   LIMIT=3 sbatch --time=00:40:00 jobs/system_answers.sbatch     # check: 3 cases per model
#   sbatch jobs/system_answers.sbatch                             # all 84
set -euo pipefail
PROJECT_DIR=/msc/home/ssingh54/partial-refs; cd "$PROJECT_DIR"
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084            # image root (<case>/images/...)
QA=$PROJECT_DIR/data/v2v2r_rows/ours-a7036317a084/qa_pairs.jsonl  # all development cases, relative image paths
CASES_FILE=$PROJECT_DIR/data/system_rows/ours-a7036317a084-fold0out/threshold_cases.txt
SCORES=$PROJECT_DIR/results/perception/20261211-1557-0cf78b2-tooth-classifier-seg/scores.parquet
APP=$PROJECT_DIR/external/odin2026
SERVE_PY=$HOME/miniconda3/envs/pr_serve/bin/python
PR_PY=$HOME/miniconda3/envs/cbct_partialref/bin/python
LIMIT=${LIMIT:-0}
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external)" ] && echo "-dirty" || true)
RUN=$(date +%Y%m%d-%H%M)-${SHA}-system-answers-fold0$([ "$LIMIT" != 0 ] && echo "-limit$LIMIT" || true)-${SLURM_JOB_ID:-none}
D=$PROJECT_DIR/data/system_answers/$RUN
RES=$PROJECT_DIR/results/system/$RUN
mkdir -p "$D" "$RES"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} sha=$SHA start=$(date -Is) dir=$D"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mapfile -t CASES < <(grep . "$CASES_FILE")
[ "$LIMIT" != 0 ] && CASES=("${CASES[@]:0:$LIMIT}")
echo "cases: ${#CASES[@]} (${CASES[*]:0:5} ...)"
printf "%s\n" "${CASES[@]}" > "$D/cases.txt"

# out-of-fold scores of these cases -> {case: {fdi: {type: p}}} (fold 0 teeth are scored by the fold-0 model)
PYTHONPATH=$PROJECT_DIR/src "$PR_PY" - "$SCORES" "$D/cases.txt" "$D/tooth_scores.json" <<'PY'
import json, sys, pandas as pd
from partialref.system.tooth_score_rows import score_table
s = pd.read_parquet(sys.argv[1]); cases = set(open(sys.argv[2]).read().split())
src = set(s[s.case_id.isin(cases)].source)
assert src == {"fold0"}, f"threshold-fold teeth must be scored out of fold by the fold-0 model, got {src}"
t = score_table(s, cases)
json.dump(t, open(sys.argv[3], "w"))
print(f"tooth scores: {len(t)} cases, {sum(len(v) for v in t.values())} teeth")
PY

# the score block must reach every scored, imaged tooth prompt of a case through the inference path
# (load_vqa_records -> attach -> build_call_prompt), and no prompt without VQA_TOOTH_SCORES
for SC in "$D/tooth_scores.json" ""; do
  (cd "$APP/vqa/code" && VQA_TOOTH_SCORES="$SC" "$SERVE_PY" - "$QA" "$Q" "${CASES[0]}" <<'PY'
import os, sys
import run_vqa_inference as R
rec = next(r for r in R.load_vqa_records(sys.argv[1], sys.argv[2]) if r["case_id"] == sys.argv[3])
with_block = scored = 0
for k, c in rec["dental_elements"].items():
    blocks = R.build_call_prompt(c, R.TOOTH_USER_TEMPLATE, {"fdi": int(k[6:])})[0]
    if blocks:
        scored += bool(c.get("tooth_scores"))
        with_block += "PER-TOOTH CLASSIFIER" in blocks[-1]["text"]
want = bool(os.environ.get("VQA_TOOTH_SCORES"))
print(f"prompt check ({'with' if want else 'without'} scores): {with_block} imaged tooth prompts carry the block, "
      f"{scored} imaged teeth have scores")
assert with_block == scored and (with_block > 0) == want
PY
  ) 2> "$D/prompt_check.err" | grep "prompt check" || { echo "prompt check failed"; tail -5 "$D/prompt_check.err"; exit 1; }
done

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONHASHSEED=0
export HF_HOME=$PROJECT_DIR/.cache/hf VLLM_CACHE_ROOT=$PROJECT_DIR/.cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_DIR/.cache/inductor TRITON_CACHE_DIR=$PROJECT_DIR/.cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VQA_DECODE_SEED=0
# audit V8: a case with a failed call gets <case>_pred.failed.json instead of a _pred.json whose failed teeth read as
# "nothing seen"; changes no answer
export VQA_STRICT_CALLS=1
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))

gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }

run_model() {   # $1 name, $2 model dir, $3 scores json or ""
  local NAME=$1 MODEL=$2 SC=$3 t0
  echo "== $NAME: $MODEL scores=${SC:-none} $(date -Is)"
  [ -f "$MODEL/config.json" ] || { echo "no model at $MODEL"; return 1; }
  gpu_free || { echo "GPU busy before $NAME"; nvidia-smi; return 1; }
  # setsid: the server and its vLLM children form one process group, stopped together below
  (cd "$APP/vqa" && exec setsid "$SERVE_PY" code/competition_runner.py --serve-only --case-id SERVER --volume /dev/null \
     --mask /dev/null --out-dir "$D/$NAME/server" --model "$MODEL" --port "$PORT" --max-model-len 32768 \
     --gpu-memory-utilization 0.85 --max-images-per-prompt 3) > "$D/$NAME.server.log" 2>&1 &
  SERVER_PGID=$!
  for i in $(seq 1 180); do
    grep -q "\[serve-only\] ready" "$D/$NAME.server.log" && break
    kill -0 $SERVER_PGID 2>/dev/null || { echo "server died"; tail -5 "$D/$NAME.server.log"; return 1; }
    sleep 5
  done
  grep "\[serve-only\]" "$D/$NAME.server.log" || { echo "server not ready"; stop_server; return 1; }
  t0=$(date +%s)
  (cd "$APP/vqa" && VQA_TOOTH_SCORES="$SC" "$SERVE_PY" code/run_vqa_inference.py --vqa-jsonl "$QA" \
     --out-dir "$D/$NAME/predictions" --base-dir "$Q" --model qwen3.5-vl --vllm-url "http://127.0.0.1:$PORT/v1" \
     --max-concurrency 26 --case-ids "${CASES[@]}") > "$D/$NAME.inference.log" 2>&1 || echo "inference rc=$?"
  {
    echo "$NAME seconds=$(( $(date +%s) - t0 ))"
    echo "$NAME pred files: $(ls "$D/$NAME/predictions" 2>/dev/null | grep -c '_pred.json$' || true)"
    echo "$NAME failed cases (pred.failed.json): $(ls "$D/$NAME/predictions" 2>/dev/null | grep -c '_pred.failed.json$' || true)"
    echo "$NAME [ERROR] lines: $(grep -c '\[ERROR\]' "$D/$NAME.inference.log" || true)"
  } | tee -a "$RES/counts.txt"
  grep -E "Traceback" "$D/$NAME.inference.log" | head -3 || true
  stop_server
}

stop_server() {   # stop the server's whole process group and wait until the GPU is free
  [ -n "${SERVER_PGID:-}" ] || return 0
  kill -TERM -- -"$SERVER_PGID" 2>/dev/null || true
  for i in $(seq 1 24); do gpu_free && break; sleep 5; done
  kill -KILL -- -"$SERVER_PGID" 2>/dev/null || true; sleep 5
  SERVER_PGID=
  gpu_free || { echo "GPU still busy after stopping the server"; nvidia-smi; return 1; }
}
trap 'stop_server || true' EXIT

run_model system "$PROJECT_DIR/models/Qwen3.5-9B-AWQ-system" "$D/tooth_scores.json"
run_model ablation "$PROJECT_DIR/models/Qwen3.5-9B-AWQ-system-ablation" ""

cp "$D/cases.txt" "$RES/"
echo "results: $RES done=$(date -Is)"
