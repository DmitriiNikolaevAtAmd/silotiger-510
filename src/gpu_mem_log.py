#!/usr/bin/env python3
"""GPU/system memory poller emitting an MLflow-style system-metrics CSV.

Designed to run inside the vLLM serve container alongside `bench.sh`. The CSV
column names mirror what `mlflow.enable_system_metrics_logging()` writes when
exporting system metrics from a tracking server, so downstream tooling can
treat the output interchangeably:

    timestamp,step,
    system/cpu_utilization_percentage,
    system/system_memory_usage_megabytes,
    system/system_memory_usage_percentage,
    system/gpu_0_memory_usage_megabytes,
    system/gpu_0_memory_usage_percentage,
    system/gpu_0_utilization_percentage,
    system/gpu_0_power_usage_watts,
    system/gpu_0_memory_bandwidth_utilization_percentage,
    system/gpu_0_temperature_celsius,
    system/gpu_0_sm_clock_megahertz,
    system/gpu_0_memory_clock_megahertz,
    system/gpu_0_power_limit_watts,
    system/gpu_0_power_usage_percentage,
    system/gpu_0_energy_consumption_joules,
    system/gpu_0_memory_free_megabytes,
    system/gpu_0_memory_reserved_megabytes,
    system/gpu_0_compute_process_memory_megabytes,
    system/gpu_0_compute_process_count,
    system/gpu_0_pcie_tx_megabytes_per_second,
    system/gpu_0_pcie_rx_megabytes_per_second,
    system/gpu_0_nvlink_tx_megabytes_per_second,
    system/gpu_0_nvlink_rx_megabytes_per_second,
    system/gpu_0_throttle_reasons_bitmask,
    ...

The original four GPU columns come first for every GPU so existing parsers
(e.g. plot_gpu_mem.py) keep working; the rest are appended per GPU. On NVIDIA
the full set is populated via NVML; nvidia-smi fills everything except
PCIe/NVLink/energy/throttle; AMD backends fill the original four and leave the
extras at 0.

`timestamp` is ISO-8601 UTC; `step` is the monotonic sample index. One row per
sampling interval. The file is flushed every row so the host can `tail -f` it.

GPU sampling tries, in order:
    1. pynvml (NVIDIA, available in vllm-openai images)
    2. `nvidia-smi --query-gpu=...`
    3. `amd-smi metric` JSON (ROCm)
    4. `rocm-smi --showmeminfo vram --showuse --showpower --json`

If none of those work the GPU columns are simply omitted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None  # type: ignore

try:
    import pynvml  # type: ignore
except ImportError:
    pynvml = None  # type: ignore

try:
    from pyrsmi import rocml  # type: ignore
except ImportError:
    rocml = None  # type: ignore


# Extra per-GPU columns appended *after* the original four
# (memory_usage_megabytes, memory_usage_percentage, utilization_percentage,
# power_usage_watts) so existing parsers keep working. Each tuple is
# (csv_suffix, sample-row key, emit_as_int). Backends that can't supply a
# field simply omit the key and the writer emits 0.
_EXTRA_GPU_FIELDS: list[tuple[str, str, bool]] = [
    ("memory_bandwidth_utilization_percentage", "mem_util", False),
    ("temperature_celsius", "temp", False),
    ("sm_clock_megahertz", "sm_clock", False),
    ("memory_clock_megahertz", "mem_clock", False),
    ("power_limit_watts", "power_limit", False),
    ("power_usage_percentage", "power_pct", False),
    ("energy_consumption_joules", "energy_j", False),
    ("memory_free_megabytes", "free_mb", False),
    ("memory_reserved_megabytes", "reserved_mb", False),
    ("compute_process_memory_megabytes", "proc_mem", False),
    ("compute_process_count", "proc_count", True),
    ("pcie_tx_megabytes_per_second", "pcie_tx", False),
    ("pcie_rx_megabytes_per_second", "pcie_rx", False),
    ("nvlink_tx_megabytes_per_second", "nvlink_tx", False),
    ("nvlink_rx_megabytes_per_second", "nvlink_rx", False),
    ("throttle_reasons_bitmask", "throttle", True),
]


# --------------------------------------------------------------------------- #
# GPU backends
# --------------------------------------------------------------------------- #


class _NvmlBackend:
    name = "nvml"

    def __init__(self) -> None:
        pynvml.nvmlInit()
        self.handles = [
            pynvml.nvmlDeviceGetHandleByIndex(i)
            for i in range(pynvml.nvmlDeviceGetCount())
        ]
        # NVLink throughput counters are cumulative (KiB); remember the previous
        # reading per GPU so we can turn them into an instantaneous MB/s rate.
        self._prev_nvlink: dict[int, tuple[float, float, float]] = {}

    @staticmethod
    def _clock(h: Any, ctype: Any) -> float:
        try:
            return float(pynvml.nvmlDeviceGetClockInfo(h, ctype))
        except pynvml.NVMLError:
            return 0.0

    @staticmethod
    def _temperature(h: Any) -> float:
        try:
            return float(
                pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            )
        except pynvml.NVMLError:
            return 0.0

    @staticmethod
    def _power_limit(h: Any) -> float:
        try:
            return pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
        except pynvml.NVMLError:
            return 0.0

    @staticmethod
    def _energy_joules(h: Any) -> float:
        try:
            # Cumulative energy counter in millijoules since driver load.
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0
        except pynvml.NVMLError:
            return 0.0

    @staticmethod
    def _pcie_mb_s(h: Any) -> tuple[float, float]:
        tx = rx = 0.0
        try:
            tx = pynvml.nvmlDeviceGetPcieThroughput(
                h, pynvml.NVML_PCIE_UTIL_TX_BYTES
            ) / 1024.0  # reported in KB/s -> MB/s
        except pynvml.NVMLError:
            pass
        try:
            rx = pynvml.nvmlDeviceGetPcieThroughput(
                h, pynvml.NVML_PCIE_UTIL_RX_BYTES
            ) / 1024.0
        except pynvml.NVMLError:
            pass
        return tx, rx

    @staticmethod
    def _throttle(h: Any) -> int:
        # Renamed to ...ClocksEventReasons in newer NVML; fall back to the old
        # ...ClocksThrottleReasons name on older drivers.
        getter = getattr(
            pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None
        ) or getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        if getter is None:
            return 0
        try:
            return int(getter(h))
        except pynvml.NVMLError:
            return 0

    @staticmethod
    def _reserved_mb(h: Any) -> float:
        # nvmlMemory_v2 adds a `reserved` field (driver/CUDA-context reserve);
        # only available via the _v2 getter on newer NVML.
        getter = getattr(pynvml, "nvmlDeviceGetMemoryInfo_v2", None)
        if getter is None:
            return 0.0
        try:
            return float(getattr(getter(h), "reserved", 0)) / 1024.0 / 1024.0
        except pynvml.NVMLError:
            return 0.0

    @staticmethod
    def _compute_processes(h: Any) -> tuple[float, int]:
        """Sum per-PID GPU memory of compute processes on this device (MB) and
        their count. On a dedicated serve GPU this isolates the vLLM worker's
        resident VRAM (weights + KV pool + activations) from whole-device VRAM."""
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        except pynvml.NVMLError:
            return 0.0, 0
        total = 0.0
        count = 0
        # usedGpuMemory is None / a large sentinel when the driver can't report it.
        sentinel = 2 ** 64 - 1
        for p in procs:
            count += 1
            used = getattr(p, "usedGpuMemory", None)
            if used is None or used >= sentinel:
                continue
            total += float(used) / 1024.0 / 1024.0
        return total, count

    def _nvlink_mb_s(self, idx: int, h: Any) -> tuple[float, float]:
        tx_id = getattr(pynvml, "NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX", None)
        rx_id = getattr(pynvml, "NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX", None)
        if tx_id is None or rx_id is None:
            return 0.0, 0.0
        try:
            fvs = pynvml.nvmlDeviceGetFieldValues(h, [tx_id, rx_id])
        except pynvml.NVMLError:
            return 0.0, 0.0
        cur_tx = cur_rx = 0.0
        for fv in fvs:
            if getattr(fv, "nvmlReturn", 0) != 0:
                continue
            try:
                val = float(fv.value.ullVal)
            except Exception:  # noqa: BLE001
                continue
            if fv.fieldId == tx_id:
                cur_tx = val
            elif fv.fieldId == rx_id:
                cur_rx = val
        now = time.time()
        prev = self._prev_nvlink.get(idx)
        self._prev_nvlink[idx] = (cur_tx, cur_rx, now)
        if prev is None or now <= prev[2]:
            return 0.0, 0.0
        dt = now - prev[2]
        # Cumulative KiB delta over dt -> KiB/s -> MB/s.
        tx = max(0.0, (cur_tx - prev[0]) / dt) / 1024.0
        rx = max(0.0, (cur_rx - prev[1]) / dt) / 1024.0
        return tx, rx

    def sample(self) -> list[dict[str, float]]:
        rows = []
        for idx, h in enumerate(self.handles):
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
            except pynvml.NVMLError:
                power_w = 0.0
            used_mb = mem.used / 1024.0 / 1024.0
            total_mb = mem.total / 1024.0 / 1024.0
            free_mb = mem.free / 1024.0 / 1024.0
            reserved_mb = self._reserved_mb(h)
            proc_mem, proc_count = self._compute_processes(h)
            power_limit = self._power_limit(h)
            power_pct = (power_w / power_limit * 100.0) if power_limit else 0.0
            pcie_tx, pcie_rx = self._pcie_mb_s(h)
            nvlink_tx, nvlink_rx = self._nvlink_mb_s(idx, h)
            rows.append(
                {
                    "index": idx,
                    "used_mb": used_mb,
                    "total_mb": total_mb,
                    "util": float(util.gpu),
                    "power": power_w,
                    "mem_util": float(util.memory),
                    "temp": self._temperature(h),
                    "sm_clock": self._clock(h, pynvml.NVML_CLOCK_SM),
                    "mem_clock": self._clock(h, pynvml.NVML_CLOCK_MEM),
                    "power_limit": power_limit,
                    "power_pct": power_pct,
                    "energy_j": self._energy_joules(h),
                    "free_mb": free_mb,
                    "reserved_mb": reserved_mb,
                    "proc_mem": proc_mem,
                    "proc_count": proc_count,
                    "pcie_tx": pcie_tx,
                    "pcie_rx": pcie_rx,
                    "nvlink_tx": nvlink_tx,
                    "nvlink_rx": nvlink_rx,
                    "throttle": self._throttle(h),
                }
            )
        return rows

    def close(self) -> None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


class _NvidiaSmiBackend:
    name = "nvidia-smi"

    # PCIe/NVLink throughput, energy and throttle reasons aren't available via a
    # simple --query-gpu, so they fall through to 0 in the writer.
    _QUERY = (
        "index,memory.used,memory.total,utilization.gpu,power.draw,"
        "utilization.memory,temperature.gpu,clocks.sm,clocks.mem,"
        "power.limit,memory.free"
    )

    def sample(self) -> list[dict[str, float]]:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--query-gpu={self._QUERY}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 11:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            power_w = _to_float(parts[4])
            power_limit = _to_float(parts[9])
            rows.append(
                {
                    "index": idx,
                    "used_mb": _to_float(parts[1]),
                    "total_mb": _to_float(parts[2]),
                    "util": _to_float(parts[3]),
                    "power": power_w,
                    "mem_util": _to_float(parts[5]),
                    "temp": _to_float(parts[6]),
                    "sm_clock": _to_float(parts[7]),
                    "mem_clock": _to_float(parts[8]),
                    "power_limit": power_limit,
                    "power_pct": (power_w / power_limit * 100.0) if power_limit else 0.0,
                    "free_mb": _to_float(parts[10]),
                }
            )
        return rows

    def close(self) -> None:
        pass


class _PyrsmiBackend:
    """GPU backend using pyrsmi (ROCm SMI Python bindings).

    This is the library MLflow uses for AMD GPU metrics (via ROCMMonitor).
    Provides more reliable memory readings than CLI-based backends.
    """
    name = "pyrsmi"

    def __init__(self) -> None:
        rocml.smi_initialize()
        self.num_devices = rocml.smi_get_device_count()

    def sample(self) -> list[dict[str, float]]:
        rows = []
        for i in range(self.num_devices):
            # Memory in bytes
            used_bytes = rocml.smi_get_device_memory_used(i)
            total_bytes = rocml.smi_get_device_memory_total(i)
            used_mb = used_bytes / 1024.0 / 1024.0
            total_mb = total_bytes / 1024.0 / 1024.0
            free_mb = (total_bytes - used_bytes) / 1024.0 / 1024.0

            # Utilization (0-100)
            try:
                util = float(rocml.smi_get_device_utilization(i))
            except Exception:  # noqa: BLE001
                util = 0.0

            # Power in watts (pyrsmi returns microwatts on some versions)
            try:
                power_raw = rocml.smi_get_device_average_power(i)
                # If value is suspiciously high (> 10000), it's likely microwatts
                power_w = power_raw / 1_000_000.0 if power_raw > 10000 else float(power_raw)
            except Exception:  # noqa: BLE001
                power_w = 0.0

            # Temperature
            try:
                temp = float(rocml.smi_get_device_temp(i))
            except Exception:  # noqa: BLE001
                temp = 0.0

            # Clock speeds (MHz)
            try:
                # sclk = shader/compute clock, mclk = memory clock
                sclk = float(rocml.smi_get_device_current_clock_freq(i, "sclk"))
            except Exception:  # noqa: BLE001
                sclk = 0.0
            try:
                mclk = float(rocml.smi_get_device_current_clock_freq(i, "mclk"))
            except Exception:  # noqa: BLE001
                mclk = 0.0

            rows.append(
                {
                    "index": i,
                    "used_mb": used_mb,
                    "total_mb": total_mb,
                    "util": util,
                    "power": power_w,
                    "temp": temp,
                    "sm_clock": sclk,
                    "mem_clock": mclk,
                    "free_mb": free_mb,
                }
            )
        return rows

    def close(self) -> None:
        try:
            rocml.smi_shutdown()
        except Exception:
            pass


class _AmdSmiBackend:
    name = "amd-smi"

    def sample(self) -> list[dict[str, float]]:
        out = subprocess.check_output(
            ["amd-smi", "metric", "--mem-usage", "--usage", "--power", "--json"],
            text=True,
        )
        data = json.loads(out)
        if isinstance(data, dict):
            data = [data]
        rows = []
        for i, gpu in enumerate(data):
            mem = gpu.get("mem_usage") or gpu.get("memory_usage") or {}
            usage = gpu.get("usage") or {}
            power = gpu.get("power") or {}
            used_mb = _to_float(mem.get("used_vram", mem.get("vram_used")))
            total_mb = _to_float(mem.get("total_vram", mem.get("vram_total")))
            rows.append(
                {
                    "index": int(gpu.get("gpu", i)),
                    "used_mb": used_mb,
                    "total_mb": total_mb,
                    "util": _to_float(usage.get("gfx_activity", usage.get("gfx"))),
                    "power": _to_float(
                        power.get("average_socket_power", power.get("socket_power"))
                    ),
                }
            )
        return rows

    def close(self) -> None:
        pass


class _RocmSmiBackend:
    name = "rocm-smi"

    def sample(self) -> list[dict[str, float]]:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--showuse", "--showpower", "--json"],
            text=True,
        )
        data = json.loads(out)
        rows = []
        for key, gpu in sorted(data.items()):
            if not key.lower().startswith("card"):
                continue
            try:
                idx = int(key.replace("card", ""))
            except ValueError:
                idx = len(rows)
            used_b = _to_float(gpu.get("VRAM Total Used Memory (B)"))
            total_b = _to_float(gpu.get("VRAM Total Memory (B)"))
            rows.append(
                {
                    "index": idx,
                    "used_mb": used_b / 1024.0 / 1024.0,
                    "total_mb": total_b / 1024.0 / 1024.0,
                    "util": _to_float(gpu.get("GPU use (%)")),
                    "power": _to_float(
                        gpu.get("Average Graphics Package Power (W)")
                        or gpu.get("Current Socket Graphics Package Power (W)")
                    ),
                }
            )
        return rows

    def close(self) -> None:
        pass


def _to_float(v: Any) -> float:
    if v is None:
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().split()[0] if str(v).strip() else "0"
    try:
        return float(s)
    except ValueError:
        return 0.0


def _pick_backend() -> Any | None:
    # NVIDIA: prefer pynvml, fall back to nvidia-smi
    if pynvml is not None:
        try:
            return _NvmlBackend()
        except Exception as exc:  # noqa: BLE001
            print(f"gpu_mem_log: pynvml init failed ({exc}); trying SMI", file=sys.stderr)
    if shutil.which("nvidia-smi"):
        return _NvidiaSmiBackend()

    # AMD/ROCm: prefer pyrsmi (what MLflow uses), fall back to CLI tools
    if rocml is not None:
        try:
            return _PyrsmiBackend()
        except Exception as exc:  # noqa: BLE001
            print(f"gpu_mem_log: pyrsmi init failed ({exc}); trying SMI", file=sys.stderr)
    if shutil.which("amd-smi"):
        return _AmdSmiBackend()
    if shutil.which("rocm-smi"):
        return _RocmSmiBackend()
    return None


# --------------------------------------------------------------------------- #
# vLLM /metrics (Prometheus) scraper
# --------------------------------------------------------------------------- #

# A Prometheus exposition line: name{label="v",...} value [timestamp].
_PROM_LINE = re.compile(
    r'^(?P<name>[a-zA-Z_:][\w:]*)(?P<labels>\{.*\})?\s+'
    r'(?P<value>[-+]?(?:nan|inf|[0-9.eE+-]+))\s*(?:[0-9.eE+-]+)?$'
)
_PROM_LABEL = re.compile(r'([a-zA-Z_][\w]*)="((?:[^"\\]|\\.)*)"')

# Labels that only identify the engine/model and add no analytical value; they
# are dropped so series collapse to a single, stable column.
_PROM_DROP_LABELS = {"engine", "model_name"}


def _prom_value(raw: str) -> float:
    low = raw.lower()
    if low in ("+inf", "inf"):
        return float("inf")
    if low == "-inf":
        return float("-inf")
    if low == "nan":
        return float("nan")
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _prom_column(name: str, labels: str | None) -> str:
    """Build a stable CSV column key from a metric name + its label set,
    dropping engine/model labels. Distinguishing labels (reason, source, ...)
    are kept so e.g. num_requests_waiting_by_reason splits per reason."""
    kept = []
    if labels:
        for k, v in _PROM_LABEL.findall(labels):
            if k in _PROM_DROP_LABELS:
                continue
            kept.append(f"{k}={v}")
    short = name[len("vllm:"):] if name.startswith("vllm:") else name
    if kept:
        short = f"{short}[{','.join(sorted(kept))}]"
    return f"vllm/{short}"


def _scrape_metrics(url: str) -> dict[str, tuple[str, float]]:
    """Fetch the Prometheus /metrics text and return a {column: (name, value)}
    map for every scalar series. Histogram buckets and the *_created timestamps
    are skipped (noise); identical column keys are summed. The bare metric name
    is kept alongside each value so callers can route columns to per-file
    include filters."""
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, tuple[str, float]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line)
        if not m:
            continue
        name = m.group("name")
        # Skip histogram buckets, *_created timestamps, and *_info metrics
        # (constant 1.0 config snapshots with large, comma-laden label sets).
        if name.endswith(("_bucket", "_created", "_info")):
            continue
        col = _prom_column(name, m.group("labels"))
        prev = out.get(col)
        val = _prom_value(m.group("value"))
        out[col] = (name, (prev[1] if prev else 0.0) + val)
    return out


class _MetricsFile:
    """One per-category /metrics CSV (e.g. kvcache.csv). Owns its include
    regex, discovered column set (fixed from the first scrape for a stable
    header) and CSV writer."""

    def __init__(self, path: str, include: re.Pattern[str]) -> None:
        self.path = path
        self.include = include
        self.cols: list[str] = []
        self._file = None
        self._writer = None

    def discover(self, scraped: dict[str, tuple[str, float]]) -> None:
        self.cols = sorted(
            col for col, (name, _v) in scraped.items() if self.include.search(name)
        )

    def open(self) -> None:
        d = os.path.dirname(os.path.abspath(self.path))
        if d:
            os.makedirs(d, exist_ok=True)
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["timestamp", "step", *self.cols])
        self._file.flush()

    def write(self, ts: str, step: int, scraped: dict[str, tuple[str, float]]) -> None:
        if self._writer is None:
            return
        row: list[Any] = [ts, step]
        for col in self.cols:
            hit = scraped.get(col)
            row.append(f"{hit[1]:.6g}" if hit is not None else "")
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


# --------------------------------------------------------------------------- #
# Sampling loop
# --------------------------------------------------------------------------- #


def _build_header(num_gpus: int, with_processes: bool) -> list[str]:
    # mlflow.csv carries only per-GPU VRAM usage (MB), one column per GPU,
    # alongside timestamp/step so it stays a usable time series.
    cols = ["timestamp", "step"]
    for i in range(num_gpus):
        cols.append(f"system/gpu_{i}_memory_usage_megabytes")
    return cols


def _sample_system() -> dict[str, float]:
    if psutil is None:
        return {
            "system/cpu_utilization_percentage": 0.0,
            "system/system_memory_usage_megabytes": 0.0,
            "system/system_memory_usage_percentage": 0.0,
        }
    vm = psutil.virtual_memory()
    return {
        "system/cpu_utilization_percentage": float(psutil.cpu_percent(interval=None)),
        "system/system_memory_usage_megabytes": vm.used / 1024.0 / 1024.0,
        "system/system_memory_usage_percentage": float(vm.percent),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o", "--output", required=True, help="Path to write the CSV (overwritten)."
    )
    parser.add_argument(
        "-i",
        "--interval",
        type=float,
        default=0.5,
        help="Sampling interval in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--with-processes",
        action="store_true",
        help="Also log a coarse system/process_count column.",
    )
    parser.add_argument(
        "--metrics-url",
        default="",
        help="vLLM Prometheus /metrics URL to scrape each interval "
        "(e.g. http://localhost:8060/metrics). Empty disables scraping.",
    )
    parser.add_argument(
        "--metrics-file",
        action="append",
        default=[],
        metavar="PATH::REGEX",
        help="Write a separate /metrics CSV at PATH containing the series whose "
        "metric name matches REGEX (timestamp,step + one column per series). "
        "Repeatable, e.g. --metrics-file kvcache.csv::'kv_cache|prefix_cache'.",
    )
    args = parser.parse_args()

    metrics_url = args.metrics_url.strip()
    metrics_files: list[_MetricsFile] = []
    if metrics_url and args.metrics_file:
        for spec in args.metrics_file:
            if "::" not in spec:
                print(
                    f"gpu_mem_log: ignoring malformed --metrics-file '{spec}' "
                    "(expected PATH::REGEX)",
                    file=sys.stderr,
                )
                continue
            path, _, pat = spec.partition("::")
            metrics_files.append(_MetricsFile(path.strip(), re.compile(pat)))
        scraped = _scrape_metrics(metrics_url)
        for mf in metrics_files:
            mf.discover(scraped)
            print(
                f"gpu_mem_log: {mf.path}: {len(mf.cols)} /metrics series "
                f"matching /{mf.include.pattern}/",
                file=sys.stderr,
            )

    backend = _pick_backend()
    if backend is None:
        print(
            "gpu_mem_log: no GPU backend available (no pynvml, nvidia-smi, amd-smi, rocm-smi)",
            file=sys.stderr,
        )
        gpu_rows: list[dict[str, float]] = []
        num_gpus = 0
    else:
        try:
            gpu_rows = backend.sample()
        except Exception as exc:  # noqa: BLE001
            print(f"gpu_mem_log: initial GPU sample failed: {exc}", file=sys.stderr)
            gpu_rows = []
        num_gpus = len(gpu_rows)
        print(
            f"gpu_mem_log: backend={backend.name} gpus={num_gpus} interval={args.interval}s -> {args.output}",
            file=sys.stderr,
        )

    header = _build_header(num_gpus, args.with_processes)
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    stop = {"flag": False}

    def _handle(_signum: int, _frame: Any) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    if psutil is not None:
        psutil.cpu_percent(interval=None)

    step = 0
    for mf in metrics_files:
        mf.open()

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        f.flush()

        while not stop["flag"]:
            ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            row: list[Any] = [ts, step]

            if backend is not None:
                try:
                    gpu_rows = backend.sample()
                except Exception as exc:  # noqa: BLE001
                    print(f"gpu_mem_log: GPU sample failed: {exc}", file=sys.stderr)
                    gpu_rows = []
            by_idx = {int(r["index"]): r for r in gpu_rows}
            for i in range(num_gpus):
                r = by_idx.get(i, {})
                used_mb = float(r.get("used_mb", 0.0))
                row.append(f"{used_mb:.2f}")

            writer.writerow(row)
            f.flush()

            if metrics_files:
                scraped = _scrape_metrics(metrics_url)
                for mf in metrics_files:
                    mf.write(ts, step, scraped)

            step += 1

            t_end = time.time() + args.interval
            while not stop["flag"] and time.time() < t_end:
                time.sleep(min(0.1, max(0.0, t_end - time.time())))

    for mf in metrics_files:
        mf.close()
    if backend is not None:
        backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
