# VRAM footprint reports

VRAM footprint + CUDA-graph cost/benefit analysis for the vLLM capture sweeps,
per platform (AMD MI350 / NVIDIA B200).

## Layout

```
output_amd_tp1_<family>/   AMD MI350 (TP1) run dirs   (log_tp1.log, mlflow.csv, metrics.csv)
output_nvd_tp2_<family>/   NVIDIA B200 (TP2) run dirs  (log_tp2.log, mlflow.csv, metrics.csv)
data/                      machine-readable extracts (CSV)
report/                    human-readable outputs (PNG charts + markdown tables)
```

`<family>` is one of `eager`, `short`, `moderate`, `long`, `full`;
`<platform>` is `amd` or `nvd`.

## Capture families

Each family is a different CUDA-graph capture configuration:

| Family       | cudagraph_capture_sizes     |
| ------------ | --------------------------- |
| **eager**    | []                          |
| **short**    | [1,2,4,8,16,24,32]          |
| **moderate** | [1,2,3,…,16]                |
| **long**     | [1,2,3,…,32]                |
| **full**     | [1,2,4,8,16,24,32,40,…,512] |

## Stages and artifacts

Each input source feeds one script; every script skips a platform/family whose
run dir (or required log/CSV) is missing, so the pipeline works with the AMD
layout, the NVIDIA layout, or both.

| Script | Reads | Writes |
| ------ | ----- | ------ |
| `src/extract.py` | `output_<platform>_*/mlflow.csv` | `data/<platform>_total_vram.csv` |
| `src/plot_total_vram.py` | `data/<platform>_total_vram.csv` | `report/<platform>_total_vram.png` |
| `src/plot_components.py` | `output_<platform>_*/log_tp*.log` | `report/vram_components.png`, `data/vram_components.csv` |
| `src/padding_waste.py` | `output_<platform>_*/log_tp*.log` | `data/padding_waste.csv` |
| `src/table.py` | `output_<platform>_*/{log_tp*.log,metrics.csv}` | `report/table.md` |
| `src/ground_truth.py` | `output_<platform>_*/log_tp*.log` | `report/ground_truth.md` |

### `src/extract.py` — measured VRAM (stage 1)

Reads `system/gpu_<i>_memory_usage_megabytes` from each run dir's `mlflow.csv`
and writes one consolidated per-platform CSV (`family,gpu,t_rel_s,vram_gib`).
`--gpus amd=3 nvd=0,1` keeps only the GPU(s) that hold meaningful data
(AMD on GPU 3, NVIDIA on GPUs 0 and 1).

### `src/plot_total_vram.py` — measured VRAM charts (stage 2)

Turns each `data/<platform>_total_vram.csv` into a per-family × per-GPU measured
VRAM timeline chart, titled `GPU VRAM on MI350` / `GPU VRAM on B200`.

### `src/plot_components.py` — VRAM component breakdown

Stacked-bar chart of the per-GPU VRAM components (model weights / CUDA-graph
pool / KV-cache) for each capture family, one subplot per platform/TP. Weights =
`Checkpoint size / TP`, graph pool from the capture-finished line, KV from
`Available KV cache memory`.

### `src/padding_waste.py` — CUDA-graph padding waste

Parses the cumulative `CUDAGraph Stats` table (`--cudagraph-metrics`) from each
log and aggregates padding per platform/family: steps, padded steps,
padding tokens, and padding-waste %.

### `src/table.py` — cost/benefit summary

Builds a per-family summary table per platform (runtime + speedup, capture cost,
dispatch outcomes, memory trade-off, padding effects). Reserved VRAM is the
ground-truth composition: per-GPU weights (Checkpoint size / TP) + reserved
KV-cache + graph-pool VRAM.

### `src/ground_truth.py` — evidence trail

Greps the raw vLLM log lines (checkpoint size, available KV-cache memory,
CUDA-graph capture) behind the VRAM figures, grouped by platform.

## How to run

```bash
cd /home/dmnikola/footprint_v6

# VRAM extraction + charts
python3 src/extract.py --gpus amd=3 nvd=0,1   # -> data/<platform>_total_vram.csv
python3 src/plot_total_vram.py                # -> report/<platform>_total_vram.png
python3 src/plot_components.py                # -> report/vram_components.png

# analyses
python3 src/padding_waste.py                  # -> data/padding_waste.csv
python3 src/table.py                          # -> report/table.md
python3 src/ground_truth.py                   # -> report/ground_truth.md
```
