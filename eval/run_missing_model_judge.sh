#!/usr/bin/env bash
set -euo pipefail

# Run LLM-as-judge for every eval output jsonl that does not already have
# a sibling *_model_judge.jsonl file.
#
# Example:
#   bash eval/run_missing_model_judge.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

##################################################
# User configuration.
# Paths can be absolute or relative to the repository root.
# OUTPUTS_DIR="eval/outputs"
OUTPUTS_DIR="${OUTPUTS_DIR:-eval/outputs/corpusqa}"
# OUTPUTS_DIR="eval/outputs/longmemeval"

# Optional substring filter on the original eval JSONL filename.
# Example: "_1m_4domains" only judges CorpusQA 1M outputs.
FILENAME_CONTAINS="${FILENAME_CONTAINS:-}"


# api: use an OpenAI-compatible API; local: use a local vLLM judge model.
JUDGE_BACKEND="${JUDGE_BACKEND:-api}"
# JUDGE_BACKEND="local"

# API judge configuration. API_KEY is read by model_judge_api.py from
# API_KEY or OPENAI_API_KEY.
API_MODEL_JUDGE_PY="eval/model_judge_api.py"
API_BASE_URL="${API_BASE_URL:-${BASE_URL:-${OPENAI_BASE_URL:-}}}"
API_JUDGE_MODEL="${API_JUDGE_MODEL:-${JUDGE_MODEL:-}}"
API_CONCURRENCY="${API_CONCURRENCY:-64}"
API_TIMEOUT="${API_TIMEOUT:-300}"
API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
API_RETRY_BASE_SECONDS="${API_RETRY_BASE_SECONDS:-1}"
API_RETRY_MAX_SECONDS="${API_RETRY_MAX_SECONDS:-30}"
API_MAX_TOKENS="${API_MAX_TOKENS:-6144}"

# Local vLLM judge configuration.
LOCAL_MODEL_JUDGE_PY="eval/model_judge.py"
JUDGE_MODEL="${JUDGE_MODEL:-}"
JUDGE_TP="${JUDGE_TP:-2}"
JUDGE_GPU_MEMORY_UTILIZATION="${JUDGE_GPU_MEMORY_UTILIZATION:-0.9}"
JUDGE_MAX_MODEL_LEN="${JUDGE_MAX_MODEL_LEN:-2048}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-1024}"
JUDGE_DTYPE="${JUDGE_DTYPE:-auto}"
JUDGE_LIMIT="${JUDGE_LIMIT:-}"

# Set to 1 to only print files that would be judged.
DRY_RUN="${DRY_RUN:-0}"
##################################################

cd "${REPO_ROOT}"

if [[ "${OUTPUTS_DIR}" != /* ]]; then
  OUTPUTS_DIR="${REPO_ROOT}/${OUTPUTS_DIR}"
fi

if [[ ! -d "${OUTPUTS_DIR}" ]]; then
  echo "ERROR: OUTPUTS_DIR does not exist: ${OUTPUTS_DIR}" >&2
  exit 1
fi

case "${JUDGE_BACKEND}" in
  api)
    if [[ -z "${API_BASE_URL}" ]]; then
      echo "ERROR: API_BASE_URL is required for JUDGE_BACKEND=api. Set API_BASE_URL, BASE_URL, or OPENAI_BASE_URL." >&2
      exit 2
    fi
    if [[ -z "${API_JUDGE_MODEL}" ]]; then
      echo "ERROR: API_JUDGE_MODEL is required for JUDGE_BACKEND=api. Set API_JUDGE_MODEL or JUDGE_MODEL." >&2
      exit 2
    fi
    if [[ -z "${API_KEY:-${OPENAI_API_KEY:-}}" ]]; then
      echo "ERROR: API_KEY is required for JUDGE_BACKEND=api. Set API_KEY or OPENAI_API_KEY." >&2
      exit 2
    fi
    MODEL_JUDGE_PY="${API_MODEL_JUDGE_PY}"
    judge_args=(
      --base-url "${API_BASE_URL}"
      --judge-model "${API_JUDGE_MODEL}"
      --concurrency "${API_CONCURRENCY}"
      --timeout "${API_TIMEOUT}"
      --max-retries "${API_MAX_RETRIES}"
      --retry-base-seconds "${API_RETRY_BASE_SECONDS}"
      --retry-max-seconds "${API_RETRY_MAX_SECONDS}"
      --max-tokens "${API_MAX_TOKENS}"
    )
    ;;
  local)
    MODEL_JUDGE_PY="${LOCAL_MODEL_JUDGE_PY}"
    judge_args=(
      --tensor-parallel-size "${JUDGE_TP}"
      --gpu-memory-utilization "${JUDGE_GPU_MEMORY_UTILIZATION}"
      --max-model-len "${JUDGE_MAX_MODEL_LEN}"
      --max-tokens "${JUDGE_MAX_TOKENS}"
      --dtype "${JUDGE_DTYPE}"
    )
    if [[ -n "${JUDGE_MODEL}" ]]; then
      judge_args+=(--judge-model "${JUDGE_MODEL}")
    fi
    ;;
  *)
    echo "ERROR: JUDGE_BACKEND must be api or local, got: ${JUDGE_BACKEND}" >&2
    exit 1
    ;;
esac

if [[ -n "${JUDGE_LIMIT}" ]]; then
  judge_args+=(--limit "${JUDGE_LIMIT}")
fi

if [[ "${MODEL_JUDGE_PY}" != /* ]]; then
  MODEL_JUDGE_PY="${REPO_ROOT}/${MODEL_JUDGE_PY}"
fi

if [[ ! -f "${MODEL_JUDGE_PY}" ]]; then
  echo "ERROR: MODEL_JUDGE_PY does not exist: ${MODEL_JUDGE_PY}" >&2
  exit 1
fi

mapfile -t input_files < <(
  find "${OUTPUTS_DIR}" \
    -type f \
    -name '*.jsonl' \
    ! -name '*_model_judge.jsonl' \
    ! -path '*/_serve_logs/*' \
    | sort
)

if [[ -n "${FILENAME_CONTAINS}" ]]; then
  filtered_input_files=()
  for input_file in "${input_files[@]}"; do
    if [[ "$(basename "${input_file}")" == *"${FILENAME_CONTAINS}"* ]]; then
      filtered_input_files+=("${input_file}")
    fi
  done
  input_files=("${filtered_input_files[@]}")
fi

needs_api_judge_retry() {
  local output_file="$1"
  python - "${output_file}" "${API_JUDGE_MODEL}" "${API_BASE_URL}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
judge_model = sys.argv[2]
base_url = sys.argv[3].rstrip("/")

try:
    with path.open(encoding="utf-8") as f:
        summary = json.loads(next(line for line in f if line.strip()))
except Exception:
    raise SystemExit(0)

if summary.get("record_type") != "summary" or "model_judge" not in summary:
    raise SystemExit(0)
if summary.get("judge_model") != judge_model:
    raise SystemExit(0)

config = summary.get("config")
if not isinstance(config, dict):
    raise SystemExit(0)
if config.get("backend") != "openai_compatible_api":
    raise SystemExit(0)
if str(config.get("base_url", "")).rstrip("/") != base_url:
    raise SystemExit(0)

judge = summary.get("model_judge")
if not isinstance(judge, dict):
    raise SystemExit(0)
invalid = judge.get("invalid", 0)
pending = summary.get("pending", judge.get("pending", 0))
try:
    invalid = int(invalid)
    pending = int(pending)
except Exception:
    raise SystemExit(0)

raise SystemExit(0 if invalid > 0 or pending > 0 else 1)
PY
}

needs_local_judge_retry() {
  local output_file="$1"
  python - "${output_file}" "${JUDGE_MODEL}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected_judge_model = sys.argv[2]

try:
    with path.open(encoding="utf-8") as f:
        summary = json.loads(next(line for line in f if line.strip()))
except Exception:
    raise SystemExit(0)

if summary.get("record_type") != "summary" or "model_judge" not in summary:
    raise SystemExit(0)
if expected_judge_model and summary.get("judge_model") != expected_judge_model:
    raise SystemExit(0)

config = summary.get("config")
if isinstance(config, dict) and config.get("backend") == "openai_compatible_api":
    raise SystemExit(0)

judge = summary.get("model_judge")
if not isinstance(judge, dict):
    raise SystemExit(0)
invalid = judge.get("invalid", 0)
pending = summary.get("pending", judge.get("pending", 0))
try:
    invalid = int(invalid)
    pending = int(pending)
except Exception:
    raise SystemExit(0)

raise SystemExit(0 if invalid > 0 or pending > 0 else 1)
PY
}

target_files=()
for input_file in "${input_files[@]}"; do
  output_file="${input_file%.jsonl}_model_judge.jsonl"
  if [[ ! -f "${output_file}" ]]; then
    target_files+=("${input_file}")
  elif [[ "${JUDGE_BACKEND}" == "api" ]] && needs_api_judge_retry "${output_file}"; then
    target_files+=("${input_file}")
  elif [[ "${JUDGE_BACKEND}" == "local" ]] && needs_local_judge_retry "${output_file}"; then
    target_files+=("${input_file}")
  fi
done

echo "outputs_dir: ${OUTPUTS_DIR}"
echo "judge_backend: ${JUDGE_BACKEND}"
echo "judge_script: ${MODEL_JUDGE_PY}"
echo "candidate eval files: ${#input_files[@]}"
echo "files to judge: ${#target_files[@]}"

if [[ "${#target_files[@]}" -eq 0 ]]; then
  exit 0
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%s\n' "${target_files[@]}"
  exit 0
fi

index=0
for input_file in "${target_files[@]}"; do
  index=$((index + 1))
  output_file="${input_file%.jsonl}_model_judge.jsonl"
  echo
  echo "[${index}/${#target_files[@]}] judging ${input_file}"
  echo "output: ${output_file}"
  python "${MODEL_JUDGE_PY}" --input "${input_file}" "${judge_args[@]}"
done
