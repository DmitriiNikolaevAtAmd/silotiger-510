#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p ${SCRIPT_DIR}/output_nvd_tp4_long
rm -f ${SCRIPT_DIR}/output_nvd_tp4_long/batching.log

docker run \
  --rm \
  -it \
  --init \
  --name vllm-nvd-tp4 \
  --gpus '"device=0,1,2,3"' \
  -e CUDA_VISIBLE_DEVICES="0,1,2,3" \
  -e VLLM_CGD_LOG="1" \
  -e VLLM_KV_LOG="1" \
  -e VLLM_KV_LOG_FILE=/footprint/kvcache_tp4.log \
  -e VLLM_KV_LOG_TIERS="1,2,3,4,5,6" \
  -e VLLM_KV_LOG_SAMPLE="1.0" \
  -e VLLM_KV_LOG_GAUGE_EVERY="50" \
  -e VLLM_KV_LOG_DUMP_SLOTS="1" \
  -e VLLM_CGMEM_LOG="1" \
  -e VLLM_CGMEM_LOG_FILE=/footprint/cudagraph_mem_tp4.log \
  --entrypoint "" \
  --ipc host \
  --network host \
  --security-opt seccomp=unconfined \
  --shm-size 64G \
  -v /data/hf_home:/root/.cache/huggingface/hub \
  -v ${SCRIPT_DIR}/output_nvd_tp4_long:/footprint \
  vllm/vllm-openai:v0.21.0 \
  vllm serve MiniMaxAI/MiniMax-M2.5 \
    --async_scheduling \
    --block_size 64 \
    --compilation-config '{"cudagraph_capture_sizes": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32]}' \
    --cudagraph-metrics \
    --gpu_memory_utilization 0.95 \
    --host 0.0.0.0 \
    --kv-cache-dtype fp8 \
    --kv-cache-metrics \
    --max-model-len 90000 \
    --max-num-batched-tokens 32768 \
    --max-num-seqs 512 \
    --no-enable_log_requests \
    --no-enable_prefix_caching \
    --performance-mode throughput \
    --port 8060 \
    --tensor_parallel_size 4 \
    --trust_remote_code \
    --kv-events-config '{"enable_kv_cache_events":true}' \
  2>&1 | tee ${SCRIPT_DIR}/output_nvd_tp4_long/log_tp4.log
