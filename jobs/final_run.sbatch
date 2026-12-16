#!/usr/bin/env bash
#SBATCH --job-name=pr-final
#SBATCH --partition=gpu
#SBATCH --qos=a100
#SBATCH --account=uzk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Step 5, the final run (reports/EVAL_PLAN.md, locked 2026-12-16): the 202 held-out cases (locked test set + centre A),
# once. Two inference runs with the submitted run_vqa_inference.py behind the submitted vLLM server (as in
# jobs/system_answers.sbatch), then the four report versions with the submitted postprocess_pred.py and
# synthesize_report.py:
#   baseline  models/Qwen3.5-9B-AWQ-v2v2r-baseline (no scores in the prompt)
#   system    models/Qwen3.5-9B-AWQ-system + VQA_TOOTH_SCORES (all-development classifier scores)
#   V1 baseline answers, switches off (V2V2R as released)
#   V2 baseline answers, VQA_RENDER_FIVE=1
#   V3 baseline answers, VQA_RENDER_FIVE=1 + VQA_CLASSIFIER_FINAL (fold-0 thresholds) + VQA_FINAL_SCORES
#   V4 system answers, the same switches as V3
# Decoding: submitted default, VQA_DECODE_SEED=0; VQA_STRICT_CALLS=1; a case with a failed call is retried once with
# --resume; one that still fails gets no report in any version (counted). Prints counts only: this is the locked test
# set -- nobody reads report text or answers before scoring (EVAL_PLAN §5).
#   CASE_IDS=A003,F003,P002,S0003 sbatch --time=00:50:00 jobs/final_run.sbatch   # check: 1 case per centre; output deleted after
#   sbatch jobs/final_run.sbatch                                             # all 202
#   MODE=ablation ANSWERS=data/final/<run> sbatch jobs/final_run.sbatch
#       (DECISIONS 2026-12-16, before any output was seen) the no-hint model (models/Qwen3.5-9B-AWQ-system-ablation)
#       on the same cases into <run>/ablation, and version V5 = its answers + the V3/V4 switches; V1-V4 untouched
#   MODE=reports ANSWERS=data/final/<run> srun -p cpu --qos=cpu -c 2 --mem=8G bash jobs/final_run.sbatch
#       rebuild the four versions from an existing run's answers (CPU; srun ignores the #SBATCH lines)
set -euo pipefail
PROJECT_DIR=/msc/home/ssingh54/partial-refs; cd "$PROJECT_DIR"
IN=$PROJECT_DIR/data/system_inputs/heldout-ours-a7036317a084        # jobs/heldout_inputs.sbatch
Q=$PROJECT_DIR/data/v2v2r_questions/ours-a7036317a084-heldout        # image root (<case>/images/...)
QA=$IN/qa_pairs.jsonl
THRESH=$PROJECT_DIR/results/system/20261216-1041-9f05427-system-thresholds-fold0/classifier_thresholds.json
BASE_MODEL=$PROJECT_DIR/models/Qwen3.5-9B-AWQ-v2v2r-baseline
SYS_MODEL=$PROJECT_DIR/models/Qwen3.5-9B-AWQ-system
ABL_MODEL=$PROJECT_DIR/models/Qwen3.5-9B-AWQ-system-ablation
APP=$PROJECT_DIR/external/odin2026
SERVE_PY=$HOME/miniconda3/envs/pr_serve/bin/python
MODE=${MODE:-all}
case "$MODE" in
  all) [ -z "${ANSWERS:-}" ] || { echo "MODE=all writes a new run; do not set ANSWERS"; exit 2; } ;;
  reports|ablation) [ -n "${ANSWERS:-}" ] || { echo "MODE=$MODE needs ANSWERS=<existing run folder>"; exit 2; } ;;
  *) echo "MODE must be all, ablation or reports"; exit 2 ;;
esac
# nothing from the submitting shell may change decoding or a version: clear every switch these scripts read
for v in $(compgen -e | grep -E '^(VQA_|TEMPERATURE$|RETRY_TEMPERATURE$|STRUCTURED_OUTPUTS$|MAX_CONCURRENCY$)'); do
  unset "$v"
done
SHA=$(git rev-parse --short HEAD)$([ -n "$(git status --porcelain -- src jobs external)" ] && echo "-dirty" || true)
TAG=final$([ -n "${CASE_IDS:-}" ] && echo "-check" || true)
RUN=$(date +%Y%m%d-%H%M)-${SHA}-${TAG}-${SLURM_JOB_ID:-none}
D=${ANSWERS:-$PROJECT_DIR/data/final/$RUN}
case "$D" in /*) ;; *) D=$PROJECT_DIR/$D ;; esac
RES=$PROJECT_DIR/results/final/$RUN
[ "$MODE" = all ] || [ -d "$D" ] || { echo "no answers folder $D"; exit 2; }
mkdir -p "$D" "$RES"
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} mode=$MODE sha=$SHA start=$(date -Is) dir=$D"
echo "$D" > "$RES/answers_dir.txt"

if [ "$MODE" = all ]; then
  if [ -n "${CASE_IDS:-}" ]; then CASES=(${CASE_IDS//,/ }); else mapfile -t CASES < <(grep . "$IN/cases.txt"); fi
  printf "%s\n" "${CASES[@]}" > "$D/cases.txt"
else
  mapfile -t CASES < <(grep . "$D/cases.txt")          # the run's own case list
fi
echo "cases: ${#CASES[@]}"
for f in "$QA" "$IN/tooth_scores.json" "$THRESH" "$BASE_MODEL/config.json" "$SYS_MODEL/config.json" \
         "$ABL_MODEL/config.json"; do
  [ -e "$f" ] || { echo "missing input: $f"; exit 1; }
done
# frozen inputs, recorded
{ sha256sum "$QA" "$IN/tooth_scores.json" "$IN/cases.txt" "$THRESH" \
    "$PROJECT_DIR/results/perception/20261211-1557-0cf78b2-tooth-classifier-seg/scores.parquet"
  find -L "$IN/facts" -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum
  for M in "$BASE_MODEL" "$SYS_MODEL" "$ABL_MODEL"; do
    find "$M" -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.jinja' -o -name '*.txt' \) \
      -print0 | sort -z | xargs -0 sha256sum
  done; } | sed "s#$PROJECT_DIR/##" > "$RES/inputs.sha256"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONHASHSEED=0
export HF_HOME=$PROJECT_DIR/.cache/hf VLLM_CACHE_ROOT=$PROJECT_DIR/.cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_DIR/.cache/inductor TRITON_CACHE_DIR=$PROJECT_DIR/.cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VQA_DECODE_SEED=0 VQA_STRICT_CALLS=1
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))

gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
stop_server() {
  [ -n "${SERVER_PGID:-}" ] || return 0
  kill -TERM -- -"$SERVER_PGID" 2>/dev/null || true
  for i in $(seq 1 24); do gpu_free && break; sleep 5; done
  kill -KILL -- -"$SERVER_PGID" 2>/dev/null || true; sleep 5
  SERVER_PGID=
  gpu_free || { echo "GPU still busy after stopping the server"; nvidia-smi; return 1; }
}
trap 'stop_server || true' EXIT

infer() {   # $1 name, $2 model, $3 scores json or "", $4 extra args
  (cd "$APP/vqa" && VQA_TOOTH_SCORES="$3" "$SERVE_PY" code/run_vqa_inference.py --vqa-jsonl "$QA" \
     --out-dir "$D/$1/predictions" --base-dir "$Q" --model qwen3.5-vl --vllm-url "http://127.0.0.1:$PORT/v1" \
     --max-concurrency 26 --case-ids "${CASES[@]}" $4) >> "$D/$1.inference.log" 2>&1 || echo "$1 inference rc=$?"
}

run_model() {   # $1 name, $2 model dir, $3 scores json or ""
  local NAME=$1 MODEL=$2 SC=$3 t0
  echo "== $NAME: $(basename "$MODEL") scores=$([ -n "$SC" ] && echo yes || echo no) $(date -Is)"
  gpu_free || { echo "GPU busy before $NAME"; nvidia-smi; return 1; }
  # setsid: the server and its vLLM children form one process group, stopped together by stop_server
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
  infer "$NAME" "$MODEL" "$SC" ""
  local np; np=$(ls "$D/$NAME/predictions" 2>/dev/null | grep -c '_pred.json$' || true)
  if [ "$np" -lt "${#CASES[@]}" ]; then   # EVAL_PLAN: one retry of every case without a prediction (same seeded
    # requests: only transport/time-out failures can recover)
    echo "$NAME: $(( ${#CASES[@]} - np )) case(s) without a prediction -> one retry with --resume"
    rm -f "$D/$NAME/predictions"/*_pred.failed.json
    infer "$NAME" "$MODEL" "$SC" "--resume"
  fi
  {
    echo "$NAME seconds=$(( $(date +%s) - t0 ))"
    echo "$NAME pred files: $(ls "$D/$NAME/predictions" 2>/dev/null | grep -c '_pred.json$' || true) of ${#CASES[@]}"
    echo "$NAME failed cases after retry: $(ls "$D/$NAME/predictions" 2>/dev/null | grep -c '_pred.failed.json$' || true)"
    echo "$NAME [ERROR] lines: $(grep -c '\[ERROR\]' "$D/$NAME.inference.log" || true)"
  } | tee -a "$RES/counts.txt"
  grep -E "Traceback" "$D/$NAME.inference.log" | head -3 || true
  stop_server
}

if [ "$MODE" = all ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  # the score block reaches every scored, imaged tooth prompt through the inference path, and no prompt without it
  for SC in "$IN/tooth_scores.json" ""; do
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
  run_model baseline "$BASE_MODEL" ""
  run_model system "$SYS_MODEL" "$IN/tooth_scores.json"
fi
if [ "$MODE" = ablation ]; then
  [ ! -e "$D/ablation" ] || { echo "$D/ablation exists already"; exit 2; }
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  run_model ablation "$ABL_MODEL" ""
fi

# the four report versions (CPU, seconds)
version() {   # $1 version, $2 answers, then env assignments
  local V=$1 SRC=$2; shift 2
  rm -rf "${D:?}/$V"; mkdir -p "$D/$V"
  (cd "$APP/vqa" && env "$@" "$SERVE_PY" code/postprocess_pred.py --pred-dir "$D/$SRC/predictions" \
      --out-dir "$D/$V/summaries" --facts-dir "$IN/facts" > "$D/$V.post.log" 2>&1 \
   && env "$@" "$SERVE_PY" code/synthesize_report.py --summary-dir "$D/$V/summaries" --out-dir "$D/$V/reports" \
      > "$D/$V.syn.log" 2>&1) || { echo "$V failed"; tail -3 "$D/$V.post.log" "$D/$V.syn.log"; return 1; }
  local miss=(); for c in "${CASES[@]}"; do [ -f "$D/$V/reports/$c.txt" ] || miss+=("$c"); done
  echo "$V ($SRC): $(( ${#CASES[@]} - ${#miss[@]} )) of ${#CASES[@]} reports; missing: ${miss[*]:-none}" \
    | tee -a "$RES/counts.txt"
}
FINAL=(VQA_RENDER_FIVE=1 VQA_CLASSIFIER_FINAL="$THRESH" VQA_FINAL_SCORES="$IN/tooth_scores.json")
if [ "$MODE" = ablation ]; then
  version V5 ablation "${FINAL[@]}"
else
  version V1 baseline VQA_RENDER_FIVE=0
  version V2 baseline VQA_RENDER_FIVE=1
  version V3 baseline "${FINAL[@]}"
  version V4 system "${FINAL[@]}"
  # V5 is built only by MODE=ablation (it may run while this job does; no partial answers are ever read here)
fi
cp "$D/cases.txt" "$RES/"
echo "results: $RES  answers and reports: $D  done=$(date -Is)"
