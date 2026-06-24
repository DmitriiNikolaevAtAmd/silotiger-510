#!/usr/bin/env python3
"""Build report/table.md: a per-family CUDA-graph cost/benefit summary table.

One table per platform (AMD MI350 / NVIDIA B200), with a column per capture
family (eager, short, moderate, long, full). Everything is parsed from each run
dir's `log_tp*.log` and `metrics.csv`.

Metric sources / definitions
----------------------------
runtime
  execution time (h)  span of metrics.csv timestamps where
                      `vllm/num_requests_running > 0`, in hours.
  speedup (%)         eager_time / family_time * 100 (eager = 100%).
capture cost
  capture sizes (n)   length of the `Capture sizes: [...]` list.
  captured graphs (n) 2 x capture sizes (a FULL and a PIECEWISE graph per size
                      under Mode FULL_AND_PIECEWISE).
  startup capture (s) `Graph capturing finished in N secs`.
dispatch outcomes     final (cumulative) `CUDAGraph Stats` table, summing Count
                      by Runtime Mode (FULL / PIECEWISE / NONE).
  graph coverage      (FULL + PIECEWISE) / total steps.
memory trade-off
  reserved VRAM       ground-truth components: per-GPU weights (Checkpoint size
                      / TP) + reserved KV-cache (Available KV cache memory)
                      + graph-pool VRAM.
  graph-pool VRAM     the `took Y GiB` from the capture-finished line.
padding effects       from the same stats table (Num Paddings x Count):
  padding rate        padding_tokens / padded_tokens.
  padding waste (MB)  padding_tokens * --pad-bytes-per-token / 1e6
                      (an estimate; default 6144 B = hidden 3072 x bf16 2 B).

A platform / family with no run dir is skipped.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAMILIES = ["eager", "short", "moderate", "long", "full"]

PLATFORMS = {
    "amd": dict(label="AMD MI350", device_total_gib=288.0),
    "nvd": dict(label="NVIDIA B200", device_total_gib=192.0),
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ROW_RE = re.compile(r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\w+)\s*\|\s*(\d+)\s*\|")
CAP_RE = re.compile(r"Capture sizes:\s*\[([^\]]*)\]")
FINISH_RE = re.compile(r"Graph capturing finished in\s+(\d+)\s+secs,\s+took\s+([\d.]+)\s+GiB")
CHECKPOINT_RE = re.compile(r"Checkpoint size:\s*([\d.]+)\s*GiB")
KV_RE = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB")
TP_RE = re.compile(r"tensor_parallel_size=(\d+)")


def _ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def find_log(run_dir: str) -> str | None:
    logs = sorted(glob.glob(os.path.join(run_dir, "log_tp*.log")))
    return logs[0] if logs else None


def parse_log(path: str) -> dict:
    """Pull capture config, capture-finished line, util, and the final stats table."""
    cap_sizes: list[str] | None = None
    finish_secs: int | None = None
    graph_pool: float | None = None
    checkpoint: float | None = None
    kv: float | None = None
    tp: int | None = None
    # The CUDAGraph Stats table is re-dumped per metrics interval (NOT cumulative
    # — interval counts can decrease), so aggregate rows across every dump.
    all_rows: list[tuple] = []
    collecting = False
    in_table = False

    with open(path, errors="replace") as fh:
        for raw in fh:
            line = ANSI_RE.sub("", raw)
            if checkpoint is None and (m := CHECKPOINT_RE.search(line)):
                checkpoint = float(m.group(1))
            if kv is None and (m := KV_RE.search(line)):
                kv = float(m.group(1))
            if tp is None and (m := TP_RE.search(line)):
                tp = int(m.group(1))
            if m := CAP_RE.search(line):
                inner = m.group(1).strip()
                cap_sizes = [x for x in inner.split(",") if x.strip()] if inner else []
            if m := FINISH_RE.search(line):
                finish_secs = int(m.group(1))
                graph_pool = float(m.group(2))
            if "**CUDAGraph Stats:**" in line:
                collecting, in_table = True, False
                continue
            if collecting:
                if m := ROW_RE.search(line):
                    all_rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                                     m.group(4), int(m.group(5))))
                    in_table = True
                elif in_table:
                    collecting, in_table = False, False
    return dict(cap_sizes=cap_sizes, finish_secs=finish_secs, graph_pool=graph_pool,
                checkpoint=checkpoint, kv=kv, tp=tp, rows=all_rows)


def parse_exec_secs(run_dir: str) -> float | None:
    """Benchmark wall time = span of metrics.csv where requests are running."""
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.isfile(path):
        return None
    col = "vllm/num_requests_running"
    lo = hi = None
    with open(path, errors="replace") as fh:
        reader = csv.DictReader(fh)
        has_running = bool(reader.fieldnames) and col in reader.fieldnames
        for row in reader:
            if has_running:
                try:
                    if float(row[col]) <= 0:
                        continue
                except (TypeError, ValueError):
                    continue
            t = _ts(row.get("timestamp"))
            if t is None:
                continue
            lo = t if lo is None else min(lo, t)
            hi = t if hi is None else max(hi, t)
    return (hi - lo) if lo is not None and hi is not None else None


def family_metrics(run_dir: str, device_total: float, pad_bytes: float) -> dict:
    log = find_log(run_dir)
    p = (parse_log(log) if log else
         dict(cap_sizes=None, finish_secs=None, graph_pool=None,
              checkpoint=None, kv=None, tp=None, rows=[]))

    total = full = piece = none = 0
    pad_tok = padded = 0
    for unp, pad, npad, mode, count in p["rows"]:
        total += count
        if mode == "FULL":
            full += count
        elif mode.startswith("PIECE"):
            piece += count
        elif mode == "NONE":
            none += count
        pad_tok += npad * count
        padded += pad * count

    n_sizes = len(p["cap_sizes"]) if p["cap_sizes"] is not None else None
    graph_pool = p["graph_pool"]
    # Reserved VRAM from the ground-truth components: per-GPU model weights
    # (checkpoint / TP) + reserved KV-cache pool + captured CUDA-graph pool.
    tp = p["tp"] or 1
    weights = p["checkpoint"] / tp if p["checkpoint"] is not None else None
    kv = p["kv"]
    if weights is not None and kv is not None:
        reserved = weights + kv + (graph_pool or 0.0)
    else:
        reserved = None

    return dict(
        exec_secs=parse_exec_secs(run_dir),
        n_sizes=n_sizes,
        captured_graphs=(2 * n_sizes if n_sizes is not None else None),
        finish_secs=p["finish_secs"],
        graph_pool=graph_pool,
        total=total, full=full, piece=piece, none=none,
        coverage=((full + piece) / total * 100 if total else 0.0),
        reserved=reserved,
        pad_rate=(pad_tok / padded * 100 if padded else 0.0),
        pad_mb=pad_tok * pad_bytes / 1e6,
        has_graphs=bool(n_sizes),
    )


def collect_platform(plat: str, root: str, pad_bytes: float) -> dict[str, dict]:
    """family -> metrics, for every run dir that exists for this platform."""
    device_total = PLATFORMS[plat]["device_total_gib"]
    out: dict[str, dict] = {}
    for fam in FAMILIES:
        dirs = sorted(glob.glob(os.path.join(root, f"output_{plat}_tp*_{fam}")))
        if not dirs:
            continue
        out[fam] = family_metrics(dirs[0], device_total, pad_bytes)
    return out


def _f(v, fmt, dash="—"):
    return dash if v is None else format(v, fmt)


def build_table(plat: str, fams: list[str], data: dict[str, dict]) -> str:
    label = PLATFORMS[plat]["label"]
    device_total = int(PLATFORMS[plat]["device_total_gib"])
    eager_secs = data.get("eager", {}).get("exec_secs")

    def speedup(fam):
        secs = data[fam]["exec_secs"]
        if not secs or not eager_secs:
            return "—"
        return f"{eager_secs / secs * 100:.0f}%"

    # Each entry: (label, fn(fam_metrics) -> str) or a section header (label, None).
    def cov(d):
        return "0%" if d["total"] == 0 else f"{d['coverage']:.1f}%"

    rows: list[tuple[str, object]] = [
        ("**— runtime —**", None),
        ("execution time (h)", lambda d: _f(d["exec_secs"] and d["exec_secs"] / 3600, ".2f")),
        ("speedup (%)", "SPEEDUP"),
        ("**— capture cost —**", None),
        ("capture sizes (n)", lambda d: _f(d["n_sizes"], "d")),
        ("captured graphs (n)", lambda d: _f(d["captured_graphs"], "d")),
        ("startup graph capture time (s)", lambda d: _f(d["finish_secs"], "d")),
        ("**— dispatch outcomes —**", None),
        ("total steps", lambda d: f"{d['total']:,}"),
        ("· FULL (decode graph)", lambda d: f"{d['full']:,}"),
        ("· PIECEWISE (mixed prefill)", lambda d: f"{d['piece']:,}"),
        ("· NONE (eager fallback)", lambda d: f"{d['none']:,}"),
        ("graph coverage", cov),
        (f"**— memory trade-off —**", None),
        (f"total reserved VRAM (< {device_total} GB)",
         lambda d: _f(d["reserved"], ".1f") + (" GiB" if d["reserved"] is not None else "")),
        ("graph-pool VRAM",
         lambda d: (_f(d["graph_pool"], ".2f") + " GiB") if d["graph_pool"] is not None else "—"),
        ("**— padding effects —**", None),
        ("padding rate", lambda d: f"{d['pad_rate']:.2f}%" if d["has_graphs"] else "—"),
        ("padding waste (MB)", lambda d: f"{d['pad_mb']:.0f}" if d["has_graphs"] else "—"),
    ]

    header = "| metric | " + " | ".join(fams) + " |"
    align = "| " + " | ".join(["------------"] + ["---------:"] * len(fams)) + " |"
    lines = [f"## {label}", "", header, align]
    for rlabel, fn in rows:
        if fn is None:
            lines.append(f"| {rlabel} |" + " |" * len(fams))
            continue
        cells = []
        for fam in fams:
            d = data[fam]
            cells.append(speedup(fam) if fn == "SPEEDUP" else fn(d))
        lines.append(f"| {rlabel} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=REPO,
                   help="dir holding the output_<platform>_tp*_<family> run dirs")
    p.add_argument("--out", help="output markdown (default <root>/report/table.md)")
    p.add_argument("--platforms", nargs="+", choices=sorted(PLATFORMS),
                   default=sorted(PLATFORMS))
    p.add_argument("--pad-bytes-per-token", type=float, default=6144.0,
                   help="bytes per padding token for the padding-waste MB estimate "
                        "(default 6144 = hidden 3072 x bf16 2 bytes)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_path = args.out or os.path.join(args.root, "report", "table.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    blocks: list[str] = []
    for plat in args.platforms:
        data = collect_platform(plat, args.root, args.pad_bytes_per_token)
        fams = [f for f in FAMILIES if f in data]
        if not fams:
            print(f"[{plat}] no run dirs found — skipping")
            continue
        blocks.append(build_table(plat, fams, data))
        print(f"[{plat}] {len(fams)} families: {', '.join(fams)}")

    if not blocks:
        print("No run dirs found; nothing written.")
        return 1

    md = "# CUDA-graph cost/benefit summary\n\n" + "\n\n".join(blocks) + "\n"
    with open(out_path, "w") as fh:
        fh.write(md)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
