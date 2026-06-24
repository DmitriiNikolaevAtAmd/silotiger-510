#!/usr/bin/env bash
# Run low-concurrency sweeps against a running vLLM server.
#
# This script ONLY drives load and records the MLflow-style GPU memory CSV.
# Each serve run writes to its own dir (output_<tpN>_<family>/, mounted at
# /footprint). The other two data sources (kv-cache events and cudagraph events)
# are written directly by the patched vLLM inside the serve container:
#   <run_dir>/kvcache_<tpN>.log         (VLLM_KV_LOG)
#   <run_dir>/cudagraph_mem_<tpN>.log   (VLLM_CGMEM_LOG)
# So a completed run leaves these sources in <run_dir>/:
#   <run_dir>/mlflow.csv                (GPU/system VRAM, per-GPU columns)
#   <run_dir>/kvcache.csv               (vLLM /metrics: kv-cache series, time-series)
#   <run_dir>/cudagraph.csv             (vLLM /metrics: cuda-graph series, time-series)
#   <run_dir>/metrics.csv               (vLLM /metrics: all other series, time-series)
#   <run_dir>/cudagraph_mem_<tpN>.log   (raw cuda-graph event stream from vLLM)
#   <run_dir>/kvcache_<tpN>.log         (raw kv-cache event stream from vLLM)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
mkdir -p "${HF_HUB_CACHE}" 2>/dev/null || true

MODEL="${MODEL:-MiniMaxAI/MiniMax-M2.5}"

# Locate the run directory written by an amd_serve_tp*_*.sh script. Each run uses
# its own dir mounted at /footprint: output_<tpN>_<family>/ (e.g. output_tp1_eager).
# Override with RUN_DIR=... or pass it as $1; otherwise pick the most recently
# modified output_tp*/ directory.
RUN_DIR="${RUN_DIR:-${1:-}}"
if [[ -z "${RUN_DIR}" ]]; then
  # Pick the most recently modified run dir across the common output locations.
  # Matches local output_tp*/ as well as the nvd/amd serve dirs
  # (output_nvd_tp*, output_amd_tp*, ...) under footprint_distro / footprint.
  RUN_DIR="$(ls -dt \
    "${SCRIPT_DIR}"/output*tp*/ \
    /raid/home/dmnikola/footprint_distro/output*tp*/ \
    /home/dmnikola/footprint/output*tp*/ \
    2>/dev/null | head -1 || true)"
fi
if [[ -z "${RUN_DIR}" ]]; then
  echo "error: no run directory found (output_tp*/). Start a server first:" >&2
  echo "       amd_serve_tp{1,2,4}_{eager,short,moderate,long,full}.sh" >&2
  exit 1
fi
RUN_DIR="${RUN_DIR%/}"
[[ "${RUN_DIR}" = /* ]] || RUN_DIR="${SCRIPT_DIR}/${RUN_DIR}"
OUTPUT_DIR="${RUN_DIR}"
mkdir -p "${OUTPUT_DIR}"

# Run tag (e.g. tp1_eager) comes from the dir name; the file/container key is the
# tpN part, matching the kvcache_<tpN>.log / cudagraph_mem_<tpN>.log files inside.
RUN_TAG="$(basename "${RUN_DIR}")"
RUN_TAG="${RUN_TAG#output_}"
if [[ "${RUN_TAG}" =~ (tp[0-9]+) ]]; then
  SRV_KEY="${BASH_REMATCH[1]}"
else
  SRV_KEY="${RUN_TAG}"
fi
echo "Run dir: ${RUN_DIR}  (tag ${RUN_TAG}, key ${SRV_KEY})"

METRICS_URL="${METRICS_URL:-http://localhost:8060/metrics}"
if ! curl -sf "${METRICS_URL}" >/dev/null; then
  echo "error: vLLM /metrics not reachable at ${METRICS_URL}" >&2
  echo "Start the server first: amd_serve_tp{1,2,4}_{eager,short,moderate,long,full}.sh" >&2
  exit 1
fi

# The in-container poller scrapes vLLM's Prometheus /metrics each interval and
# splits the series into two per-category CSVs (kvcache.csv, cudagraph.csv)
# alongside the GPU VRAM mlflow.csv. The serve container runs with
# --network host, so localhost:8060 resolves the same inside the container.
# Override the per-file series selection with KVCACHE_INCLUDE / CUDAGRAPH_INCLUDE.
METRICS_URL_INCONTAINER="${METRICS_URL_INCONTAINER:-${METRICS_URL}}"
KVCACHE_INCLUDE="${KVCACHE_INCLUDE:-kv_cache|prefix_cache|prompt_tokens_cached|num_requests_(running|waiting)|num_preemptions}"
CUDAGRAPH_INCLUDE="${CUDAGRAPH_INCLUDE:-cudagraph|graph}"
# Catch-all CSV for every other vLLM series (throughput, latency histogram
# sum/count, token counters, etc.). Defaults to all vllm: metrics.
METRICS_INCLUDE="${METRICS_INCLUDE:-^vllm:}"

# ---------------------------------------------------------------------------
# MLflow-style GPU memory CSV (<run_dir>/mlflow_<tag>.csv).
#
# The poller runs INSIDE the serve container via `docker exec` (the host may
# lack amd-smi and the GPUs belong to the container), reusing
# config/gpu_mem_log.py. Column names mirror mlflow's system-metric naming.
# Disable with GPU_MEM_LOG=0.
# ---------------------------------------------------------------------------
GPU_MEM_LOG="${GPU_MEM_LOG:-1}"
if [[ "${SRV_KEY}" =~ (tp[0-9]+) ]]; then
  TP_KEY="${BASH_REMATCH[1]}"
else
  TP_KEY="${SRV_KEY%%_*}"
fi
if [[ -n "${VLLM_CONTAINER:-}" ]]; then
  CONTAINER="${VLLM_CONTAINER}"
else
  # Prefer a running vLLM container whose name carries the tpN key (covers
  # vllm-<tpN> and vllm-nvd-<tpN> / vllm-amd-<tpN>); fall back to vllm-<tpN>.
  CONTAINER="$(docker ps --format '{{.Names}}' 2>/dev/null \
    | grep -E "vllm.*${TP_KEY}|(^|[-_])${TP_KEY}\$" | head -1 || true)"
  CONTAINER="${CONTAINER:-vllm-${TP_KEY}}"
fi

# The host may not have `vllm` installed; the load generator (`vllm bench serve`)
# is run inside the serve container, which has vllm + the HF cache and shares the
# host network (--network host), so localhost:8060 resolves the same. Override
# with VLLM_BENCH_LOCAL=1 to use a host-installed vllm instead.
if [[ "${VLLM_BENCH_LOCAL:-0}" != "1" ]]; then
  vllm() { docker exec "${CONTAINER}" vllm "$@"; }
fi

GPU_MEM_SRC="${SCRIPT_DIR}/config/gpu_mem_log.py"
MLFLOW_CSV="${OUTPUT_DIR}/mlflow.csv"
KVCACHE_CSV="${OUTPUT_DIR}/kvcache.csv"
CUDAGRAPH_CSV="${OUTPUT_DIR}/cudagraph.csv"
METRICS_CSV="${OUTPUT_DIR}/metrics.csv"
GPU_MEM_INTERVAL="${GPU_MEM_INTERVAL:-0.5}"
GPU_MEM_PID=""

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
  # Stop the in-container poller (SIGTERM lets it flush), then the docker client.
  docker exec "${CONTAINER}" pkill -f /footprint/gpu_mem_log.py 2>/dev/null || true
  if [[ -n "${GPU_MEM_PID}" ]]; then
    kill "${GPU_MEM_PID}" 2>/dev/null || true
    wait "${GPU_MEM_PID}" 2>/dev/null || true
    GPU_MEM_PID=""
  fi
  rm -f "${OUTPUT_DIR}/gpu_mem_log.py"
}

cleanup() {
  stop_gpu_mem
}
trap cleanup EXIT

# Start the GPU memory poller once for the whole sweep.
start_gpu_mem

# ============================================================ mc=4
echo "=== mc=4 ==="

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 100 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 4 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 0

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 5000 \
  --random-output-len 500 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 4 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 8

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 10000 \
  --random-output-len 1000 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 4 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 16

# small-prefill block (ISL <= 512) -> PIECEWISE dispatches
vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 256 \
  --random-output-len 32 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 4 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 42

# ============================================================ mc=8
echo "=== mc=8 ==="

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 100 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 8 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 1

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 5000 \
  --random-output-len 500 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 8 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 9

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 10000 \
  --random-output-len 1000 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 8 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 17

# small-prefill block (ISL <= 512) -> PIECEWISE dispatches
vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 256 \
  --random-output-len 32 \
  --num-prompts 128 \
  --num-warmups 16 \
  --max-concurrency 8 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 43

# ============================================================ mc=16
echo "=== mc=16 ==="

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 100 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 16 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 0

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 5000 \
  --random-output-len 500 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 16 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 8

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 10000 \
  --random-output-len 1000 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 16 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 16

# small-prefill block (ISL <= 512) -> PIECEWISE dispatches
vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 256 \
  --random-output-len 32 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 16 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 44

# ============================================================ mc=32
echo "=== mc=32 ==="

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 100 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 32 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 0

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 5000 \
  --random-output-len 500 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 32 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 8

vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 10000 \
  --random-output-len 1000 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 32 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 16

# small-prefill block (ISL <= 512) -> PIECEWISE dispatches
vllm bench serve \
  --backend vllm \
  --model MiniMaxAI/MiniMax-M2.5 \
  --base-url http://localhost:8060 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 256 \
  --random-output-len 32 \
  --num-prompts 128 \
  --num-warmups 32 \
  --max-concurrency 32 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el \
  --seed 44

stop_gpu_mem
trap - EXIT

echo "Done. Sources in ${OUTPUT_DIR}:"
echo "  mlflow:        ${MLFLOW_CSV}"
echo "  kvcache:       ${KVCACHE_CSV}"
echo "  cudagraph:     ${CUDAGRAPH_CSV}"
echo "  metrics:       ${METRICS_CSV}"
echo "  cudagraph log: ${OUTPUT_DIR}/cudagraph_mem_${SRV_KEY}.log"
echo "  kv-cache log:  ${OUTPUT_DIR}/kvcache_${SRV_KEY}.log"
