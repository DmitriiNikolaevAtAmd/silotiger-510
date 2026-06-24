#!/usr/bin/env python3
"""Visualize the VRAM component breakdown per capture family, per platform/TP.

Components (per GPU), parsed from each run dir's ``log_tp*.log`` — the same
ground-truth figures behind ``report/ground_truth.md``:

  weights     = Checkpoint size / tensor_parallel_size
  cuda-graph  = captured CUDA-graph pool ("Graph capturing finished ... took Y
                GiB"); 0 for eager (no capture)
  kv-cache    = Available KV cache memory

One stacked bar per GPU (TP1 -> 1 bar, TP2 -> 2 bars) for each family, one
subplot per platform, so you can compare how the capture family trades
graph-pool VRAM against the fixed weights + KV footprint, and how that differs
across MI350 (TP1, single GPU) and B200 (TP2, two GPUs).

Outputs:
  report/vram_components.png   stacked bars (subplot per platform/TP)
  data/vram_components.csv     platform,tp,family,weights_gib,graph_pool_gib,
                               kv_gib,total_gib
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Prefer seaborn aesthetics; fall back to matplotlib's bundled seaborn style.
try:
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="talk")
    HAVE_SEABORN = True
except ImportError:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    HAVE_SEABORN = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAMILIES = ["eager", "short", "moderate", "long", "full"]

PLATFORMS = {
    "amd": dict(label="AMD MI350"),
    "nvd": dict(label="NVIDIA B200"),
}

def resolve_palette(name: str):
    """Three harmonic colors (dark -> light) for weights / graph / KV.

    Uses the named seaborn palette when seaborn is available (e.g. mako, crest,
    flare, rocket, viridis); otherwise samples the matching matplotlib colormap,
    falling back to YlGnBu for seaborn-only names.
    """
    if HAVE_SEABORN:
        return sns.color_palette(name, 3)
    cmap = plt.get_cmap(name) if name in plt.colormaps() else plt.get_cmap("YlGnBu")
    return [cmap(0.82), cmap(0.55), cmap(0.30)]


def _text_color(c) -> str:
    """Black on light fills, white on dark fills, for label legibility."""
    r, g, b = mcolors.to_rgb(c)
    return "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.6 else "white"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
CHECKPOINT_RE = re.compile(r"Checkpoint size:\s*([\d.]+)\s*GiB")
KV_RE = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB")
TP_RE = re.compile(r"tensor_parallel_size=(\d+)")
FINISH_RE = re.compile(r"Graph capturing finished in\s+\d+\s+secs,\s+took\s+([\d.]+)\s+GiB")


def parse_components(log_path: str) -> dict:
    checkpoint = kv = graph_pool = tp = None
    with open(log_path, errors="replace") as fh:
        for raw in fh:
            line = ANSI_RE.sub("", raw)
            if checkpoint is None and (m := CHECKPOINT_RE.search(line)):
                checkpoint = float(m.group(1))
            if kv is None and (m := KV_RE.search(line)):
                kv = float(m.group(1))
            if tp is None and (m := TP_RE.search(line)):
                tp = int(m.group(1))
            if graph_pool is None and (m := FINISH_RE.search(line)):
                graph_pool = float(m.group(1))
    return dict(checkpoint=checkpoint, kv=kv, graph_pool=graph_pool, tp=tp)


def parse_family(run_dir: str) -> str:
    m = re.search(r"tp\d+_(\w+)$", os.path.basename(run_dir.rstrip("/")))
    return m.group(1) if m else "?"


def collect(plat: str, root: str) -> dict[str, dict]:
    """family -> {weights, graph, kv, tp} for every run dir of this platform."""
    out: dict[str, dict] = {}
    run_dirs = sorted(glob.glob(os.path.join(root, f"output_{plat}_tp*")))
    by_family = {parse_family(d): d for d in run_dirs if os.path.isdir(d)}
    for fam in FAMILIES:
        run_dir = by_family.get(fam)
        if not run_dir:
            continue
        logs = sorted(glob.glob(os.path.join(run_dir, "log_tp*.log")))
        if not logs:
            continue
        c = parse_components(logs[0])
        if c["checkpoint"] is None or c["kv"] is None:
            continue
        tp = c["tp"] or 1
        out[fam] = dict(
            weights=c["checkpoint"] / tp,
            graph=c["graph_pool"] or 0.0,
            kv=c["kv"],
            tp=tp,
        )
    return out


def draw(ax, plat: str, fams_d: dict, colors) -> None:
    WEIGHTS_C, GRAPH_C, KV_C = colors
    fams = [f for f in FAMILIES if f in fams_d]
    tp = fams_d[fams[0]]["tp"]
    ngpu = max(tp, 1)  # one bar per GPU: TP1 -> 1 bar, TP2 -> 2 bars, ...

    group_w = 0.8
    bw = group_w / ngpu
    bar_kw = dict(width=bw, edgecolor="white", linewidth=0.8)

    bar_xs: list[float] = []
    gpu_labels: list[str] = []
    labeled = False
    for i, fam in enumerate(fams):
        d = fams_d[fam]
        # Components are per-GPU (weights already divided by TP, KV/graph are
        # per-worker), and replicated across the TP ranks, so each GPU bar is
        # the same stack — together they show the whole TP group's footprint.
        w, g, kv = d["weights"], d["graph"], d["kv"]
        base = i - group_w / 2 + bw / 2
        for gi in range(ngpu):
            x = base + gi * bw
            lab = (dict(wl="Model weights", gl="CUDA-graph pool", kl="KV-cache")
                   if not labeled else dict(wl=None, gl=None, kl=None))
            ax.bar(x, w, color=WEIGHTS_C, label=lab["wl"], **bar_kw)
            ax.bar(x, g, bottom=w, color=GRAPH_C, label=lab["gl"], **bar_kw)
            ax.bar(x, kv, bottom=w + g, color=KV_C, label=lab["kl"], **bar_kw)
            labeled = True

            segs = [(w / 2, w, WEIGHTS_C), (w + g / 2, g, GRAPH_C),
                    (w + g + kv / 2, kv, KV_C)]
            for ycenter, val, seg_c in segs:
                if val >= 0.5:
                    ax.text(x, ycenter, f"{val:.3f}", ha="center", va="center",
                            fontsize=8, color=_text_color(seg_c), fontweight="bold")
            total = w + g + kv
            ax.text(x, total + 2, f"{total:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
            bar_xs.append(x)
            gpu_labels.append(f"GPU {gi}")

    # Per-bar GPU labels as the x-ticks; family names on a lower line.
    ax.set_xticks(bar_xs)
    ax.set_xticklabels(gpu_labels, fontsize=8, color="0.35")
    for i, fam in enumerate(fams):
        ax.text(i, -0.075, fam, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=12, fontweight="bold")

    ax.set_title(f"{PLATFORMS[plat]['label']} (TP{tp})", fontsize=13, fontweight="bold")
    ax.set_ylabel("VRAM (GiB)")
    ax.margins(y=0.08)
    ax.grid(axis="x", visible=False)
    if HAVE_SEABORN:
        sns.despine(ax=ax, left=True)


def write_csv(out_csv: str, data: dict[str, dict]) -> None:
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["platform", "tp", "family", "weights_gib", "graph_pool_gib",
                    "kv_gib", "total_gib"])
        for plat, fams_d in data.items():
            for fam in FAMILIES:
                if fam not in fams_d:
                    continue
                d = fams_d[fam]
                total = d["weights"] + d["graph"] + d["kv"]
                w.writerow([plat, d["tp"], fam, f"{d['weights']:.3f}",
                            f"{d['graph']:.3f}", f"{d['kv']:.3f}", f"{total:.3f}"])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=REPO,
                   help="dir holding the output_<platform>_tp*_<family> run dirs")
    p.add_argument("--report-dir", default=os.path.join(REPO, "report"))
    p.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    p.add_argument("--platforms", nargs="+", choices=sorted(PLATFORMS),
                   default=sorted(PLATFORMS))
    p.add_argument("--palette", default="mako",
                   help="seaborn palette name (e.g. mako, crest, flare, rocket, "
                        "viridis); default mako")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    data = {plat: collect(plat, args.root) for plat in args.platforms}
    data = {p: d for p, d in data.items() if d}
    if not data:
        print(f"No run dirs with weights/KV log lines found under {args.root}.")
        return 1

    os.makedirs(args.report_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    colors = resolve_palette(args.palette)
    n = len(data)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 6.5), squeeze=False, sharey=True)
    for i, (plat, fams_d) in enumerate(data.items()):
        draw(axes[0][i], plat, fams_d, colors)

    # Title on top, legend just below it; bottom is reserved for the
    # per-bar GPU labels + family names.
    fig.suptitle("VRAM component breakdown by capture family", y=0.99,
                 fontsize=16, fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.93), frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.89))

    png = os.path.join(args.report_dir, "vram_components.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")

    out_csv = os.path.join(args.data_dir, "vram_components.csv")
    write_csv(out_csv, data)
    print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
