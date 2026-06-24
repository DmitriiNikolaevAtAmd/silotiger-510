#!/usr/bin/env python3
"""Stage 2 (plotting): turn the extracted VRAM CSVs into per-platform charts.

Reads the consolidated CSVs produced by ``src/extract.py``:

  data/<platform>_total_vram.csv   columns: family,gpu,t_rel_s,vram_gib

and, for every platform whose CSV is present, writes a per-family x per-GPU
measured-VRAM timeline chart into a single ``report/`` folder:

  report/<platform>_total_vram.png   the chart

A platform whose ``data/`` CSV is missing is skipped with a notice instead of
failing, so this works whether the AMD layout, the NVD layout, or both exist.

Examples
--------
  python src/extract.py          # stage 1: run dirs -> data/
  python src/plot_total_vram.py  # stage 2: data/ -> report/
  python src/plot_total_vram.py --platforms nvd
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMILIES = ["eager", "short", "moderate", "long", "full"]

GPU_COLORS = ["#c2185b", "#1f77b4", "#2ca02c", "#ff7f0e"]

# Per-platform chart metadata (device label + tensor-parallel size for titles).
PLATFORM_META = {
    "amd": dict(device_label="MI350", tp=1),
    "nvd": dict(device_label="B200", tp=2),
}


def load_csv(csv_path: Path) -> dict[str, dict[int, list[tuple[float, float]]]]:
    """Read family,gpu,t_rel_s,vram_gib -> {family: {gpu: [(t, vram), ...]}}."""
    data: dict[str, dict[int, list[tuple[float, float]]]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            fam = row["family"]
            g = int(row["gpu"])
            data.setdefault(fam, {}).setdefault(g, []).append(
                (float(row["t_rel_s"]), float(row["vram_gib"])))
    return data


def ordered_families(data: dict, wanted: list[str]) -> list[str]:
    """Wanted families that are present, in canonical order, then any extras."""
    fams = [f for f in wanted if f in data]
    fams += [f for f in data if f not in fams]
    return fams


def build_chart(platform: str, data: dict, families: list[str],
                out_png: Path) -> None:
    meta = PLATFORM_META.get(platform, {"device_label": platform, "tp": "?"})
    device_label, tp = meta["device_label"], meta["tp"]

    gpus = sorted({g for fam in families for g in data[fam]})
    if not gpus:
        gpus = [0]
    ncols = len(gpus)

    fig, axes = plt.subplots(len(families), ncols, figsize=(4.6 * ncols, 11.0),
                             sharex=False, squeeze=False)
    fig.suptitle(f"GPU VRAM on {device_label}",
                 fontsize=15, fontweight="bold", y=0.995)

    handles: dict[int, object] = {}
    for row, fam in enumerate(families):
        fam_series = data.get(fam, {})
        for col, g in enumerate(gpus):
            ax = axes[row][col]
            s = fam_series.get(g, [])
            color = GPU_COLORS[g % len(GPU_COLORS)]
            if s:
                t = [p[0] for p in s]
                v = [p[1] for p in s]
                (h,) = ax.plot(t, v, color=color, linewidth=1.2, alpha=0.9)
                handles.setdefault(g, h)
                ax.set_xlim(0, t[-1] if t else 1)
            ax.grid(True, alpha=0.3)
            if col == 0:
                ax.set_ylabel(f"{fam}\nVRAM (GiB)", fontsize=10)
            if row == 0:
                ax.set_title(f"TP{tp} \u00b7 GPU {g}", fontsize=12,
                             fontweight="bold")
            if row == len(families) - 1:
                ax.set_xlabel("Time (s)", fontsize=10)
    if handles:
        fig.legend([handles[g] for g in sorted(handles)],
                   [f"GPU {g} occupied" for g in sorted(handles)],
                   loc="upper center", ncol=len(handles),
                   bbox_to_anchor=(0.5, 0.965), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"[{platform}] wrote {out_png}")


def plot_platform(platform: str, data_dir: Path, report_dir: Path,
                  wanted_families: list[str]) -> bool:
    """Plot one platform from its data CSV. Returns True if produced."""
    csv_path = data_dir / f"{platform}_total_vram.csv"
    if not csv_path.is_file():
        print(f"[{platform}] {csv_path} not found "
              f"(run src/extract.py first) — skipping")
        return False

    data = load_csv(csv_path)
    if not data:
        print(f"[{platform}] {csv_path} has no rows — skipping")
        return False
    families = ordered_families(data, wanted_families)

    report_dir.mkdir(parents=True, exist_ok=True)
    out_png = report_dir / f"{platform}_total_vram.png"
    build_chart(platform, data, families, out_png)
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    repo_root = Path(__file__).resolve().parent.parent
    p.add_argument("--data-dir", type=Path, default=repo_root / "data",
                   help="dir with <platform>_total_vram.csv (default <repo>/data)")
    p.add_argument("--report-dir", type=Path, default=repo_root / "report",
                   help="dir where charts are written (default <repo>/report)")
    p.add_argument("--platforms", nargs="+", choices=sorted(PLATFORM_META),
                   default=sorted(PLATFORM_META),
                   help="which platforms to plot (default: all present)")
    p.add_argument("--families", nargs="+", default=list(FAMILIES))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    produced = 0
    for platform in args.platforms:
        if plot_platform(platform, args.data_dir, args.report_dir, args.families):
            produced += 1

    if produced == 0:
        print(f"No platform CSVs found in {args.data_dir}; nothing plotted.")
        return 1
    print(f"Done: {produced} platform chart(s) in {args.report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
