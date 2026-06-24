#!/usr/bin/env bash
# Poll vLLM Prometheus /metrics for KV-cache and concurrency dynamics.
# Appends one row per cycle to OUT.csv with columns:
#   timestamp,mc,num_requests_running,kv_cache_usage,
#   pc_queries,pc_hits,prompt_tokens_cached,
#   kv_eviction_count,kv_block_lifetime_sum
#
# The `mc` column carries the max-concurrency level for the row so a single
# consolidated metrics_<srv>.csv can hold every concurrency block; downstream
# tooling groups rows by it.
#
# kv_cache_usage is a 0..1 fraction (vllm:kv_cache_usage_perc).
# pc_queries / pc_hits are cumulative counters; analysis must use deltas.
# kv_eviction_count is the cumulative `_count` of vllm:kv_block_lifetime_seconds
# (each evicted-and-sampled block adds one observation), so deltas give the
# eviction rate. Requires --kv-cache-metrics on the server.
set -euo pipefail

OUT="${1:?usage: scrape.sh OUT.csv MC [INTERVAL_SEC]}"
MC="${2:?usage: scrape.sh OUT.csv MC [INTERVAL_SEC]}"
INTERVAL="${3:-0.5}"
METRICS_URL="${METRICS_URL:-http://localhost:8060/metrics}"

mkdir -p "$(dirname "${OUT}")"
if [[ ! -f "${OUT}" ]]; then
  echo "timestamp,mc,num_requests_running,kv_cache_usage,pc_queries,pc_hits,prompt_tokens_cached,kv_eviction_count,kv_block_lifetime_sum" > "${OUT}"
fi

# Awk script extracts the numeric value (last field) of each metric we care
# about. The +0 coerces to a float and drops anything non-numeric.
awk_program='
  BEGIN { run=""; usage=""; pq=""; ph=""; ptc=""; evc=""; lts="" }
  /^vllm:num_requests_running\{/                  { run=$NF }
  /^vllm:kv_cache_usage_perc\{/                   { usage=$NF }
  /^vllm:prefix_cache_queries_total\{/            { pq=$NF }
  /^vllm:prefix_cache_hits_total\{/               { ph=$NF }
  /^vllm:prompt_tokens_cached_total\{/            { ptc=$NF }
  /^vllm:kv_block_lifetime_seconds_count\{/       { evc=$NF }
  /^vllm:kv_block_lifetime_seconds_sum\{/         { lts=$NF }
  END { printf "%s,%s,%s,%s,%s,%s,%s\n", run, usage, pq, ph, ptc, evc, lts }
'

while true; do
  TS="$(date +%s.%N)"
  ROW="$(curl -sf "${METRICS_URL}" 2>/dev/null | awk "${awk_program}" || true)"
  if [[ -n "${ROW}" ]]; then
    printf '%s,%s,%s\n' "${TS}" "${MC}" "${ROW}" >> "${OUT}"
  fi
  sleep "${INTERVAL}"
done
