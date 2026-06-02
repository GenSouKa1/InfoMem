#!/usr/bin/env bash
set -euo pipefail

# Unified evaluation entry.
#
# Each benchmark script writes one JSONL result file under OUTPUT_DIR. Each line
# corresponds to one evaluated sample and should include the original query,
# gold answer, model response, extracted prediction, judge metrics, usage stats,
# and optional error text. The script also prints aggregate metrics such as F1,
# EM, and sub-EM to stdout after the benchmark finishes.
#
# Example:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_TP=4 bash eval/run_eval.sh
#   DATA_FILE=/path/to/eval_800.json MODEL=/path/or/served-model bash eval/run_eval.sh
#
# vLLM serving:
#   START_VLLM=auto  Reuse BASE_URL for a single model if it is already serving; otherwise start local vLLM.
#   START_VLLM=0     Do not start vLLM; only connect to an existing OpenAI-compatible server.
#   START_VLLM=1     Force this script to start local vLLM when BASE_URL is not ready.

PROJ_ROOT="${PROJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
################################################## EDIT HERE ##################################################
# export CUDA_VISIBLE_DEVICES=4,5,6,7
export NCCL_NVLS_ENABLE=0
DATA_FILES=()
DEFAULT_MODELS=()

################################################## EDIT HERE ##################################################

if [[ -n "${DATA_FILE:-}" ]]; then
  DATA_FILES=("$DATA_FILE")
fi
if [[ -n "${MODEL:-}" ]]; then
  DEFAULT_MODELS=("$MODEL")
fi

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-}"
MODEL_PATH_OVERRIDE="${MODEL_PATH:-}"
TOKENIZER_OVERRIDE="${TOKENIZER:-}"
REQUEST_MODEL_OVERRIDE="${REQUEST_MODEL:-}"
VLLM_LOG_FILE_OVERRIDE="${VLLM_LOG_FILE:-}"
VLLM_PID_FILE_OVERRIDE="${VLLM_PID_FILE:-}"

SERVE_HOST="${SERVE_HOST:-127.0.0.1}"
SERVE_PORT="${SERVE_PORT:-8000}"
BASE_URL="${BASE_URL:-${OPENAI_BASE_URL:-${URL:-http://${SERVE_HOST}:${SERVE_PORT}/v1}}}"
API_KEY="${API_KEY:-${OPENAI_API_KEY:-123-abc}}"
MODELS_URL="${BASE_URL%/}/models"

START_VLLM="${START_VLLM:-auto}"
VLLM_TP="${VLLM_TP:-4}"
VLLM_DTYPE="${VLLM_DTYPE:-bfloat16}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.9}"
VLLM_WAIT_SECONDS="${VLLM_WAIT_SECONDS:-1800}"
VLLM_LOG_DIR="${VLLM_LOG_DIR:-$PROJ_ROOT/eval/outputs/_serve_logs}"
VLLM_LOG_FILE=""
VLLM_PID_FILE=""
VLLM_PID=""
VLLM_LAUNCHER_PID=""
MODEL_COUNT="${#DEFAULT_MODELS[@]}"

CONCURRENCY="${CONCURRENCY:-64}"
CHUNK_SIZE="${CHUNK_SIZE:-${RECURRENT_CHUNK_SIZE:-5000}}"
UPDATE_MAX_TOKENS="${UPDATE_MAX_TOKENS:-${RECURRENT_MAX_NEW:-1024}}"      # max memory len
FINAL_MAX_TOKENS="${FINAL_MAX_TOKENS:-${RECURRENT_FINAL_MAX_NEW:-$UPDATE_MAX_TOKENS}}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-0.95}"

if (( ${#DATA_FILES[@]} == 0 )); then
  echo "DATA_FILES is empty." >&2
  exit 2
fi
if (( MODEL_COUNT == 0 )); then
  echo "DEFAULT_MODELS is empty." >&2
  exit 2
fi
if (( MODEL_COUNT > 1 )) && [[ -n "$SERVED_MODEL_NAME" ]]; then
  echo "SERVED_MODEL_NAME cannot be shared across multiple DEFAULT_MODELS; output filenames would collide." >&2
  exit 2
fi

safe_name() {
  basename "$1" | sed -E 's/[^A-Za-z0-9_.-]+/_/g'
}

infer_benchmark() {
  local data_file="$1"
  local base
  base="$(basename "$data_file")"

  if [[ "$data_file" == *"/Tongyi-Zhiwen/CorpusQA/"* || "$base" =~ ^(128k|1m)_4domains\.jsonl$ ]]; then
    echo "corpusqa"
    return
  fi
  if [[ "$data_file" == *"/openai/mrcr/8needle_downsample"* || "$data_file" == *"/mrcr/8needle_downsample"* ]]; then
    echo "mrcr-8needle_downsample"
    return
  fi
  if [[ "$data_file" == *"/openai/mrcr/"* || "$data_file" == *"/mrcr/"* ]]; then
    echo "mrcr"
    return
  fi
  if [[ "$data_file" == *"/longmemeval-cleaned/"* || "$base" =~ ^longmemeval_.*cleaned\.json$ ]]; then
    echo "longmemeval"
    return
  fi
  if [[ "$data_file" == *"/BytedTsinghua-SIA/hotpotqa/"* || "$data_file" == *"/hotpotqa/"* ]]; then
    if [[ "$base" =~ ^eval_qa_1_[0-9]+\.json$ ]]; then
      echo "ruler-synthetic-qa"
      return
    fi
  fi

  echo "Cannot infer benchmark from DATA_FILE: $data_file" >&2
  exit 2
}

benchmark_script() {
  case "$1" in
    corpusqa) echo "$PROJ_ROOT/eval/benchmark/corpusqa.py" ;;
    ruler-synthetic-qa) echo "$PROJ_ROOT/eval/benchmark/ruler-synthetic-qa.py" ;;
    mrcr) echo "$PROJ_ROOT/eval/benchmark/mrcr.py" ;;
    mrcr-8needle_downsample) echo "$PROJ_ROOT/eval/benchmark/mrcr.py" ;;
    longmemeval) echo "$PROJ_ROOT/eval/benchmark/longmemeval.py" ;;
    *)
      echo "Unsupported benchmark: $1" >&2
      exit 2
      ;;
  esac
}

configure_model() {
  MODEL="$1"
  MODEL_PATH="${MODEL_PATH_OVERRIDE:-$MODEL}"
  TOKENIZER="${TOKENIZER_OVERRIDE:-$MODEL_PATH}"
  REQUEST_MODEL="${REQUEST_MODEL_OVERRIDE:-${SERVED_MODEL_NAME:-$MODEL}}"

  local model_label
  model_label="$(safe_name "$MODEL")"
  VLLM_LOG_FILE="${VLLM_LOG_FILE_OVERRIDE:-$VLLM_LOG_DIR/vllm_${model_label}_$(date +%Y%m%d_%H%M%S).log}"
  VLLM_PID_FILE="${VLLM_PID_FILE_OVERRIDE:-$VLLM_LOG_FILE.pid}"
  VLLM_PID=""
  VLLM_LAUNCHER_PID=""
}

server_ready() {
  curl -fsS -m 5 "$MODELS_URL" >/dev/null 2>&1
}

is_local_base_url() {
  [[ "$BASE_URL" == http://127.0.0.1:* || "$BASE_URL" == http://localhost:* || "$BASE_URL" == http://0.0.0.0:* ]]
}

wait_for_server() {
  local waited=0
  while (( waited < VLLM_WAIT_SECONDS )); do
    if server_ready; then
      echo "vLLM server is ready: $MODELS_URL"
      curl -fsS -m 5 "$MODELS_URL" || true
      echo
      return 0
    fi
    if [[ -n "$VLLM_PID" ]] && ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM process exited before server became ready: pid=$VLLM_PID" >&2
      echo "vLLM log: $VLLM_LOG_FILE" >&2
      if [[ -f "$VLLM_LOG_FILE" ]]; then
        tail -80 "$VLLM_LOG_FILE" >&2 || true
      fi
      exit 1
    fi
    sleep 5
    waited=$((waited + 5))
    echo "waiting for vLLM server... ${waited}s/${VLLM_WAIT_SECONDS}s"
  done

  echo "vLLM server did not become ready within ${VLLM_WAIT_SECONDS}s" >&2
  echo "vLLM log: $VLLM_LOG_FILE" >&2
  if [[ -f "$VLLM_LOG_FILE" ]]; then
    tail -80 "$VLLM_LOG_FILE" >&2 || true
  fi
  exit 1
}

cleanup_vllm() {
  if [[ -n "$VLLM_PID" ]]; then
    echo "stopping vLLM server pid=$VLLM_PID"
    kill -- "-$VLLM_PID" 2>/dev/null || kill "$VLLM_PID" 2>/dev/null || true
    for _ in {1..30}; do
      kill -0 "$VLLM_PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM did not stop after SIGTERM; sending SIGKILL to process group pid=$VLLM_PID"
      kill -9 -- "-$VLLM_PID" 2>/dev/null || kill -9 "$VLLM_PID" 2>/dev/null || true
    fi
  fi
  if [[ -n "$VLLM_PID_FILE" ]]; then
    rm -f "$VLLM_PID_FILE"
  fi
  VLLM_PID=""
  VLLM_LAUNCHER_PID=""
  VLLM_PID_FILE=""
}
trap cleanup_vllm EXIT

start_vllm() {
  command -v vllm >/dev/null 2>&1 || {
    echo "vllm command not found. Install vLLM or set START_VLLM=0 and provide BASE_URL." >&2
    exit 1
  }

  mkdir -p "$VLLM_LOG_DIR"
  local vllm_cmd=(
    vllm serve "$MODEL_PATH"
    --host "$SERVE_HOST"
    --port "$SERVE_PORT"
    --tensor_parallel_size "$VLLM_TP"
    --dtype "$VLLM_DTYPE"
    --gpu_memory_utilization "$VLLM_GPU_MEMORY_UTILIZATION"
  )
  if [[ -n "$SERVED_MODEL_NAME" ]]; then
    vllm_cmd+=(--served_model_name "$SERVED_MODEL_NAME")
  fi
  if [[ -n "${VLLM_MAX_MODEL_LEN:-}" ]]; then
    vllm_cmd+=(--max_model_len "$VLLM_MAX_MODEL_LEN")
  fi
  if [[ "${VLLM_TRUST_REMOTE_CODE:-0}" == "1" ]]; then
    vllm_cmd+=(--trust_remote_code)
  fi
  if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "$VLLM_EXTRA_ARGS"
    vllm_cmd+=("${extra_args[@]}")
  fi

  echo "starting vLLM server:"
  printf '  %q' "${vllm_cmd[@]}"
  echo
  echo "vLLM log: $VLLM_LOG_FILE"
  rm -f "$VLLM_PID_FILE"
  setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' \
    vllm-session "$VLLM_PID_FILE" "${vllm_cmd[@]}" >"$VLLM_LOG_FILE" 2>&1 &
  VLLM_LAUNCHER_PID=$!

  for _ in {1..100}; do
    if [[ -s "$VLLM_PID_FILE" ]]; then
      VLLM_PID="$(<"$VLLM_PID_FILE")"
      break
    fi
    if ! kill -0 "$VLLM_LAUNCHER_PID" 2>/dev/null; then
      break
    fi
    sleep 0.1
  done
  if [[ -z "$VLLM_PID" ]]; then
    echo "failed to get vLLM pid from pid file: $VLLM_PID_FILE" >&2
    if [[ -f "$VLLM_LOG_FILE" ]]; then
      tail -80 "$VLLM_LOG_FILE" >&2 || true
    fi
    exit 1
  fi
  echo "vLLM process pid=$VLLM_PID"
  wait_for_server
}

ensure_server() {
  case "$START_VLLM" in
    0|false|False|no|No)
      server_ready || {
        echo "BASE_URL is not ready and START_VLLM=0: $MODELS_URL" >&2
        exit 1
      }
      ;;
    auto)
      if server_ready; then
        if (( MODEL_COUNT > 1 )); then
          echo "BASE_URL is already serving, but multiple DEFAULT_MODELS are configured." >&2
          echo "Use START_VLLM=0 only when the existing server can serve every model name, or choose a free SERVE_PORT." >&2
          exit 2
        fi
        echo "reuse existing OpenAI-compatible server: $MODELS_URL"
      elif is_local_base_url; then
        start_vllm
      else
        echo "BASE_URL is not ready and does not look local: $BASE_URL" >&2
        echo "Fix BASE_URL or set START_VLLM=1 with a local SERVE_HOST/SERVE_PORT." >&2
        exit 1
      fi
      ;;
    1|true|True|yes|Yes)
      if server_ready; then
        if (( MODEL_COUNT > 1 )); then
          echo "BASE_URL is already serving, but multiple DEFAULT_MODELS are configured." >&2
          echo "Choose a free SERVE_PORT so the script can start one vLLM per model." >&2
          exit 2
        fi
        echo "reuse existing OpenAI-compatible server: $MODELS_URL"
      else
        start_vllm
      fi
      ;;
    *)
      echo "Unsupported START_VLLM=$START_VLLM; use auto, 0, or 1." >&2
      exit 2
      ;;
  esac
}

run_data_file() {
  local data_file="$1"
  local benchmark
  local script
  local output_dir
  benchmark="$(infer_benchmark "$data_file")"
  script="$(benchmark_script "$benchmark")"
  output_dir="${OUTPUT_DIR:-$PROJ_ROOT/eval/outputs/$benchmark}"

  local args=(
    --model "$REQUEST_MODEL"
    --tokenizer "$TOKENIZER"
    --base-url "$BASE_URL"
    --api-key "$API_KEY"
    --output-dir "$output_dir"
    --concurrency "$CONCURRENCY"
    --chunk-size "$CHUNK_SIZE"
    --update-max-tokens "$UPDATE_MAX_TOKENS"
    --final-max-tokens "$FINAL_MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
  )

  if [[ -n "${OUTPUT_FILE:-}" ]]; then
    args+=(--output-file "$OUTPUT_FILE")
  fi
  if [[ -n "${MAX_CONTEXT_TOKENS:-}" ]]; then
    args+=(--max-context-tokens "$MAX_CONTEXT_TOKENS")
  fi
  if [[ -n "${LIMIT:-}" ]]; then
    args+=(--limit "$LIMIT")
  fi
  if [[ -n "${SAMPLING:-}" ]]; then
    args+=(--sampling "$SAMPLING")
  fi
  if [[ "${FORCE:-0}" == "1" ]]; then
    args+=(--force)
  fi
  if [[ "${SAVE_STEPS:-0}" == "1" ]]; then
    args+=(--save-steps)
  fi
  if [[ "${RECORD_PROMPTS:-0}" == "1" ]]; then
    args+=(--record-prompts)
  fi

  case "$benchmark" in
    mrcr|mrcr-8needle_downsample)
      if [[ -d "$data_file" ]]; then
        args+=(--data-dir "$data_file")
      else
        args+=(--data-file "$data_file")
      fi
      ;;
    longmemeval)
      args+=(--data-file "$data_file")
      if [[ -n "${QUESTION_TYPE:-}" ]]; then
        args+=(--question-type "$QUESTION_TYPE")
      fi
      if [[ -n "${BATCH_SIZE:-}" ]]; then
        args+=(--batch-size "$BATCH_SIZE")
      fi
      ;;
    *)
      args+=(--data-file "$data_file")
      ;;
  esac

  echo "evaluating model=$REQUEST_MODEL benchmark=$benchmark data=$data_file"
  python "$script" "${args[@]}"
}

if (( MODEL_COUNT * ${#DATA_FILES[@]} > 1 )) && [[ -n "${OUTPUT_FILE:-}" ]]; then
  echo "OUTPUT_FILE cannot be used when evaluating multiple model/data combinations." >&2
  exit 2
fi

for current_model in "${DEFAULT_MODELS[@]}"; do
  configure_model "$current_model"
  echo "============================================================"
  echo "model: $MODEL"
  echo "request_model: $REQUEST_MODEL"
  echo "tokenizer: $TOKENIZER"
  echo "============================================================"
  ensure_server
  for data_file in "${DATA_FILES[@]}"; do
    run_data_file "$data_file"
  done
  cleanup_vllm
done
