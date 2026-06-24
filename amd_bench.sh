#!/usr/bin/env bash
# AMD low-concurrency sweep against a running vLLM (ROCm) server.
#
# AMD-only counterpart to bench.sh / bench_new.sh. Server config is auto-detected
# from the AMD serve dirs (output_amd_tp*/ written by amd_serve_tp*_*.sh) and the
# matching container name (vllm-tpN). Override via env vars:
#   RUN_DIR=<path>          override run directory (or pass as $1)
#   VLLM_CONTAINER=<name>   override container name (default vllm-<tpN>)
#   BENCH_IN_CONTAINER=0    use a host-installed vllm instead of docker exec
#   GPU_MEM_LOG=0           skip the in-container mlflow GPU-memory poller
#   GPU_MEM_INTERVAL=<s>    poller interval (default 0.5)
#   METRICS_URL=<url>       vLLM metrics endpoint (default http://localhost:8060/metrics)
#   MODEL=<hf-id>           model name passed to the bench client
#
# Every phase is retried up to 3x and the sweep never aborts on a single failure,
# so all families produce the SAME request count. Each bench client's
# stdout/stderr goes to bench_<key>.log for auditing.
#
# A completed run leaves these files in <run_dir>/:
#   mlflow_<key>.csv          (this script, GPU memory poller)
#   kvcache.csv               (this script, vLLM /metrics kv-cache series)
#   cudagraph.csv             (this script, vLLM /metrics cuda-graph series)
#   metrics.csv               (this script, all other vLLM /metrics series)
#   cudagraph_mem_<key>.log   (written by patched vLLM)
#   kvcache_<key>.log         (written by patched vLLM)
#   bench_<key>.log           (this script, bench client output)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
mkdir -p "${HF_HUB_CACHE}" 2>/dev/null || true

MODEL="${MODEL:-MiniMaxAI/MiniMax-M2.5}"

# ---------------------------------------------------------------------------
# Run-dir and server-key discovery (AMD serve dirs: output_amd_tp*/).
# ---------------------------------------------------------------------------
RUN_DIR="${RUN_DIR:-${1:-}}"
if [[ -z "${RUN_DIR}" ]]; then
  RUN_DIR="$(ls -dt "${SCRIPT_DIR}"/output_amd_tp*/ 2>/dev/null | head -1 || true)"
fi
if [[ -z "${RUN_DIR}" ]]; then
  echo "error: no AMD run directory found (output_amd_tp*/). Start a server first:" >&2
  echo "       amd_serve_tp{1,2,4}_{eager,short,moderate,long,full}.sh" >&2
  exit 1
fi
RUN_DIR="${RUN_DIR%/}"
[[ "${RUN_DIR}" = /* ]] || RUN_DIR="${SCRIPT_DIR}/${RUN_DIR}"
OUTPUT_DIR="${RUN_DIR}"
mkdir -p "${OUTPUT_DIR}"

# RUN_TAG e.g. tp2_full -> SRV_KEY = tp2
RUN_TAG="$(basename "${RUN_DIR}")"
RUN_TAG="${RUN_TAG#output_}"
if [[ "${RUN_TAG}" =~ (tp[0-9]+) ]]; then
  SRV_KEY="${BASH_REMATCH[1]}"
else
  SRV_KEY="${RUN_TAG}"
fi
echo "Run dir : ${RUN_DIR}  (tag ${RUN_TAG}, key ${SRV_KEY})"

# ---------------------------------------------------------------------------
# Container name: AMD serve scripts name the container vllm-<tpN>.
# ---------------------------------------------------------------------------
if [[ "${SRV_KEY}" =~ (tp[0-9]+) ]]; then
  CONTAINER_DEFAULT="vllm-${BASH_REMATCH[1]}"
else
  CONTAINER_DEFAULT="vllm-${SRV_KEY%%_*}"
fi
CONTAINER="${VLLM_CONTAINER:-${CONTAINER_DEFAULT}}"

# ---------------------------------------------------------------------------
# Output files.
# ---------------------------------------------------------------------------
MLFLOW_CSV="${OUTPUT_DIR}/mlflow_${SRV_KEY}.csv"
KVCACHE_CSV="${OUTPUT_DIR}/kvcache.csv"
CUDAGRAPH_CSV="${OUTPUT_DIR}/cudagraph.csv"
METRICS_CSV="${OUTPUT_DIR}/metrics.csv"
BENCH_LOG="${OUTPUT_DIR}/bench_${SRV_KEY}.log"
GPU_MEM_SRC="${SCRIPT_DIR}/config/gpu_mem_log.py"
GPU_MEM_INTERVAL="${GPU_MEM_INTERVAL:-0.5}"
GPU_MEM_LOG="${GPU_MEM_LOG:-1}"
GPU_MEM_PID=""

: > "${BENCH_LOG}"

# ---------------------------------------------------------------------------
# /metrics series selection for the per-category CSVs.
# ---------------------------------------------------------------------------
METRICS_URL="${METRICS_URL:-http://localhost:8060/metrics}"
METRICS_URL_INCONTAINER="${METRICS_URL_INCONTAINER:-${METRICS_URL}}"
KVCACHE_INCLUDE="${KVCACHE_INCLUDE:-kv_cache|prefix_cache|prompt_tokens_cached|num_requests_(running|waiting)|num_preemptions}"
CUDAGRAPH_INCLUDE="${CUDAGRAPH_INCLUDE:-cudagraph|graph}"
METRICS_INCLUDE="${METRICS_INCLUDE:-^vllm:}"

# ---------------------------------------------------------------------------
# Preflight: server must be up.
# ---------------------------------------------------------------------------
if ! curl -sf "${METRICS_URL}" >/dev/null; then
  echo "error: vLLM /metrics not reachable at ${METRICS_URL}" >&2
  echo "Start the server first: amd_serve_tp{1,2,4}_{eager,short,moderate,long,full}.sh" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Benchmark client: runs inside the serve container by default (no host vLLM
# required). Set BENCH_IN_CONTAINER=0 to fall back to a host-installed vllm.
# ---------------------------------------------------------------------------
BENCH_IN_CONTAINER="${BENCH_IN_CONTAINER:-1}"
if [[ "${BENCH_IN_CONTAINER}" == "1" ]] && ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
  echo "error: container '${CONTAINER}' not running; cannot run bench client inside it." >&2
  echo "       set VLLM_CONTAINER=<name>, or BENCH_IN_CONTAINER=0 to use a host vllm." >&2
  exit 1
fi
bench_serve() {
  if [[ "${BENCH_IN_CONTAINER}" == "1" ]]; then
    docker exec "${CONTAINER}" vllm bench serve "$@"
  else
    vllm bench serve "$@"
  fi
}

# ---------------------------------------------------------------------------
# In-container MLflow-style GPU memory poller + /metrics CSV splitter.
# ---------------------------------------------------------------------------
start_gpu_mem() {
  [[ "${GPU_MEM_LOG}" == "0" ]] && return 0
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    echo "note: container '${CONTAINER}' not running; skipping mlflow CSV." >&2
    echo "      (set VLLM_CONTAINER=<name> or GPU_MEM_LOG=0 to silence)" >&2
    GPU_MEM_LOG=0
    return 0
  fi
  if [[ ! -f "${GPU_MEM_SRC}" ]]; then
    echo "note: ${GPU_MEM_SRC} not found; skipping mlflow CSV." >&2
    GPU_MEM_LOG=0
    return 0
  fi
  cp "${GPU_MEM_SRC}" "${OUTPUT_DIR}/gpu_mem_log.py"
  rm -f "${MLFLOW_CSV}" "${KVCACHE_CSV}" "${CUDAGRAPH_CSV}" "${METRICS_CSV}"
  echo "=== mlflow GPU memory CSV -> ${MLFLOW_CSV} (container ${CONTAINER}) ==="
  echo "=== kvcache /metrics CSV  -> ${KVCACHE_CSV} ==="
  echo "=== cudagraph /metrics CSV-> ${CUDAGRAPH_CSV} ==="
  echo "=== all /metrics CSV      -> ${METRICS_CSV} ==="
  docker exec "${CONTAINER}" python3 /footprint/gpu_mem_log.py \
    -o "/footprint/$(basename "${MLFLOW_CSV}")" -i "${GPU_MEM_INTERVAL}" --with-processes \
    --metrics-url "${METRICS_URL_INCONTAINER}" \
    --metrics-file "/footprint/$(basename "${KVCACHE_CSV}")::${KVCACHE_INCLUDE}" \
    --metrics-file "/footprint/$(basename "${CUDAGRAPH_CSV}")::${CUDAGRAPH_INCLUDE}" \
    --metrics-file "/footprint/$(basename "${METRICS_CSV}")::${METRICS_INCLUDE}" &
  GPU_MEM_PID=$!
}

stop_gpu_mem() {
  [[ "${GPU_MEM_LOG}" == "0" ]] && return 0
  docker exec "${CONTAINER}" pkill -f /footprint/gpu_mem_log.py 2>/dev/null || true
  if [[ -n "${GPU_MEM_PID}" ]]; then
    kill "${GPU_MEM_PID}" 2>/dev/null || true
    wait "${GPU_MEM_PID}" 2>/dev/null || true
    GPU_MEM_PID=""
  fi
  rm -f "${OUTPUT_DIR}/gpu_mem_log.py"
}

cleanup() { stop_gpu_mem; }
trap cleanup EXIT

# ---------------------------------------------------------------------------
# One phase: retry up to 3x, never abort the sweep on failure.
# ---------------------------------------------------------------------------
FAILED_PHASES=0

run_phase() {
  local isl="$1" osl="$2" mc="$3" warmups="$4" seed="$5" attempt
  for attempt in 1 2 3; do
    echo "=== isl=${isl} osl=${osl} mc=${mc} warmups=${warmups} seed=${seed} (try ${attempt}) ===" \
      | tee -a "${BENCH_LOG}"
    if bench_serve \
        --backend vllm \
        --model "${MODEL}" \
        --base-url "http://localhost:8060" \
        --endpoint /v1/completions \
        --dataset-name random \
        --random-input-len "${isl}" \
        --random-output-len "${osl}" \
        --num-prompts 128 \
        --num-warmups "${warmups}" \
        --max-concurrency "${mc}" \
        --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el \
        --seed "${seed}" >>"${BENCH_LOG}" 2>&1; then
      return 0
    fi
    echo "WARN: phase failed (try ${attempt}); waiting for server to recover" | tee -a "${BENCH_LOG}"
    until curl -sf "${METRICS_URL}" >/dev/null; do sleep 2; done
  done
  echo "ERROR: isl=${isl} osl=${osl} mc=${mc} seed=${seed} FAILED after 3 retries" | tee -a "${BENCH_LOG}"
  FAILED_PHASES=$((FAILED_PHASES + 1))
  return 0
}

# ---------------------------------------------------------------------------
# 16 phases: 4 concurrency levels × 4 ISL/OSL shapes.
# ---------------------------------------------------------------------------
start_gpu_mem

echo "=== mc=4 ==="
run_phase 1000   100   4  16  0
run_phase 5000   500   4  16  8
run_phase 10000  1000  4  16  16
run_phase 256    32    4  16  42   # small-prefill (ISL<=512) -> PIECEWISE

echo "=== mc=8 ==="
run_phase 1000   100   8  16  1
run_phase 5000   500   8  16  9
run_phase 10000  1000  8  16  17
run_phase 256    32    8  16  43   # small-prefill (ISL<=512) -> PIECEWISE

echo "=== mc=16 ==="
run_phase 1000   100   16 32  0
run_phase 5000   500   16 32  8
run_phase 10000  1000  16 32  16
run_phase 256    32    16 32  44   # small-prefill (ISL<=512) -> PIECEWISE

echo "=== mc=32 ==="
run_phase 1000   100   32 32  0
run_phase 5000   500   32 32  8
run_phase 10000  1000  32 32  16
run_phase 256    32    32 32  44   # small-prefill (ISL<=512) -> PIECEWISE

stop_gpu_mem
trap - EXIT

echo "Sweep done: 16 phases, ${FAILED_PHASES} failed" | tee -a "${BENCH_LOG}"
echo "Done. Sources in ${OUTPUT_DIR}:"
echo "  mlflow:        ${MLFLOW_CSV}"
echo "  kvcache:       ${KVCACHE_CSV}"
echo "  cudagraph:     ${CUDAGRAPH_CSV}"
echo "  metrics:       ${METRICS_CSV}"
echo "  cudagraph log: ${OUTPUT_DIR}/cudagraph_mem_${SRV_KEY}.log"
echo "  kv-cache log:  ${OUTPUT_DIR}/kvcache_${SRV_KEY}.log"
echo "  bench:         ${BENCH_LOG}"

if [[ "${FAILED_PHASES}" -ne 0 ]]; then
  echo "WARNING: ${FAILED_PHASES} phase(s) failed -> request count will not match other runs." >&2
  exit 1
fi
