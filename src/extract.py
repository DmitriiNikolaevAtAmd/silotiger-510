#!/usr/bin/env python3
"""Stage 1 (extraction): pull measured GPU VRAM series out of the run dirs.

For the MLflow-based sweeps each run dir holds a Prometheus-style ``mlflow.csv``
with directly *measured* per-GPU memory columns:

  system/gpu_<i>_memory_usage_megabytes

This script reads those columns for every capture family of each platform and
writes one consolidated CSV per platform into a ``data/`` folder:

  data/<platform>_total_vram.csv   columns: family,gpu,t_rel_s,vram_gib

That CSV is the input for the plotting stage (``src/plot_vram.py``).

Layout
------
Run dirs live directly under ``--root`` (defaults to the repo root):

  amd : output_amd_tp1_<family>/   (AMD MI350, TP1)
  nvd : output_nvd_tp2_<family>/   (NVIDIA B200, TP2)

By default both platforms are extracted; a platform whose run dirs (or
``mlflow.csv`` files) are missing is skipped with a notice instead of failing.

Note: in the AMD MI350 runs the MLflow VRAM column may be all 0 (the AMD poller
recorded no GPU memory); the CSV is still emitted but every value is 0.

Examples
--------
  python src/extract.py                       # both platforms -> data/
  python src/extract.py --platforms nvd       # only NVIDIA
  python src/extract.py --gpus amd=3 nvd=0,1  # keep only the meaningful GPU(s)
  python src/extract.py --root output_v6/3.mi350-output-all
"""
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# MLflow reports memory in decimal megabytes (NVML bytes / 1e6); convert to GiB.
MB = 1_000_000
GiB = 1024 ** 3

FAMILIES = ["eager", "short", "moderate", "long", "full"]

MEM_COL_RE = re.compile(r"system/gpu_(\d+)_memory_usage_megabytes")


@dataclass
class Layout:
    """A platform sweep: how its run dirs are named."""

    key: str
    device_label: str
    dir_template: str  # `.format(tp=..., family=...)` -> run dir name under root
    tp: int
    families: list[str] = field(default_factory=lambda: list(FAMILIES))

    def run_dir(self, root: Path, family: str) -> Path:
        return root / self.dir_template.format(tp=self.tp, family=family)


LAYOUTS = {
    "amd": Layout(key="amd", device_label="AMD MI350",
                  dir_template="output_amd_tp{tp}_{family}", tp=1),
    "nvd": Layout(key="nvd", device_label="NVIDIA B200",
                  dir_template="output_nvd_tp{tp}_{family}", tp=2),
}


def _parse_ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def present_families(layout: Layout, root: Path, families: list[str]) -> list[str]:
    """Families whose run dir actually has an ``mlflow.csv`` under ``root``."""
    return [fam for fam in families
            if (layout.run_dir(root, fam) / "mlflow.csv").is_file()]


def parse_family(layout: Layout, root: Path, fam: str) -> dict:
    """Return {gpu_idx: [(t_rel_s, vram_gib), ...]} plus peak GiB seen."""
    path = layout.run_dir(root, fam) / "mlflow.csv"
    with path.open() as f:
        reader = csv.DictReader(f)
        mem_cols = {int(m.group(1)): col
                    for col in (reader.fieldnames or [])
                    if (m := MEM_COL_RE.fullmatch(col))}
        series: dict[int, list[tuple[float, float]]] = {g: [] for g in mem_cols}
        t0 = None
        for row in reader:
            t = _parse_ts(row["timestamp"])
            if t0 is None:
                t0 = t
            for g, col in mem_cols.items():
                try:
                    mb = float(row[col])
                except (TypeError, ValueError):
                    continue
                series[g].append((t - t0, mb * MB / GiB))
    max_gib = max((v for s in series.values() for _t, v in s), default=0.0)
    return {"series": series, "gpus": sorted(series), "max_gib": max_gib}


DESPIKE_WINDOW = 31  # samples; must exceed the width of any transient spike


def despike_series(series: list[tuple[float, float]], threshold: float,
                   window: int = DESPIKE_WINDOW) -> list[tuple[float, float]]:
    """Drop samples deviating from their local (rolling) median by > threshold GiB.

    A rolling median tracks the legitimate warmup ramp/plateau, so only short
    transient outliers (spikes) are removed; gradual changes are kept.
    """
    import statistics
    n = len(series)
    if n < window or threshold is None:
        return series
    vals = [v for _t, v in series]
    half = window // 2
    out: list[tuple[float, float]] = []
    for i, (t, v) in enumerate(series):
        med = statistics.median(vals[max(0, i - half):min(n, i + half + 1)])
        if abs(v - med) <= threshold:
            out.append((t, v))
    return out


def apply_despike(data: dict, families: list[str], threshold: float) -> int:
    """De-spike every per-GPU series in place; return number of samples dropped."""
    dropped = 0
    for fam in families:
        for g, s in data[fam]["series"].items():
            cleaned = despike_series(s, threshold)
            dropped += len(s) - len(cleaned)
            data[fam]["series"][g] = cleaned
    return dropped


def parse_gpus_spec(tokens: list[str] | None) -> tuple[list[int] | None, dict[str, list[int]]]:
    """Parse the --gpus tokens into (global_list, {platform: [indices]}).

    Each token is either a bare index applied to every platform (e.g. ``3``) or a
    per-platform spec ``<platform>=<idx>[,<idx>...]`` (e.g. ``amd=3``, ``nvd=0,1``).
    """
    if not tokens:
        return None, {}
    global_list: list[int] = []
    per: dict[str, list[int]] = {}
    for tok in tokens:
        if "=" in tok:
            plat, idxs = tok.split("=", 1)
            per[plat.strip()] = [int(x) for x in idxs.split(",") if x.strip() != ""]
        else:
            global_list.append(int(tok))
    return (global_list or None), per


def select_gpus(data: dict, families: list[str],
                gpus_arg: list[int] | None, min_gib: float | None) -> set[int]:
    """Decide which GPU indices to keep.

    --gpus wins if given; else --min-gib drops GPUs whose peak VRAM (across all
    families) is below the threshold (filters out idle devices); else keep all.
    """
    all_gpus = {g for fam in families for g in data[fam]["gpus"]}
    if gpus_arg:
        return set(gpus_arg) & all_gpus
    if min_gib is not None:
        peak: dict[int, float] = {}
        for g in all_gpus:
            peak[g] = max(
                (v for fam in families for _t, v in data[fam]["series"].get(g, [])),
                default=0.0)
        return {g for g, p in peak.items() if p >= min_gib}
    return all_gpus


def apply_gpu_filter(data: dict, families: list[str], selected: set[int]) -> None:
    """Prune each family's GPU list to the selected set (in place)."""
    for fam in families:
        data[fam]["gpus"] = [g for g in data[fam]["gpus"] if g in selected]


def write_csv(layout: Layout, families: list[str], data: dict,
              data_dir: Path) -> Path:
    csv_path = data_dir / f"{layout.key}_total_vram.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "gpu", "t_rel_s", "vram_gib"])
        for fam in families:
            d = data[fam]
            for g in d["gpus"]:
                for t, v in d["series"][g]:
                    w.writerow([fam, g, f"{t:.3f}", f"{v:.4f}"])
    return csv_path


def extract_platform(layout: Layout, root: Path, data_dir: Path,
                     args: argparse.Namespace) -> bool:
    """Extract one platform's VRAM series to data/. Returns True if written."""
    families = present_families(layout, root, args.families)
    if not families:
        print(f"[{layout.key}] no run dirs with mlflow.csv under {root} "
              f"(template '{layout.dir_template}') — skipping")
        return False
    missing = [f for f in args.families if f not in families]
    if missing:
        print(f"[{layout.key}] missing families skipped: {', '.join(missing)}")

    data = {fam: parse_family(layout, root, fam) for fam in families}
    g_global, g_per = parse_gpus_spec(args.gpus)
    gpus_for = g_per.get(layout.key, g_global)
    if gpus_for or args.min_gib is not None:
        selected = select_gpus(data, families, gpus_for, args.min_gib)
        apply_gpu_filter(data, families, selected)
        print(f"[{layout.key}] keeping GPUs: {sorted(selected)}")
    if args.despike is not None:
        dropped = apply_despike(data, families, args.despike)
        print(f"[{layout.key}] de-spiked: dropped {dropped} outlier sample(s) "
              f"(threshold {args.despike} GiB)")
    if all(d["max_gib"] == 0.0 for d in data.values()):
        print(f"[{layout.key}] WARNING: every MLflow memory series is 0 for "
              f"{layout.device_label}; extracted CSV will be all zeros.")
    csv_path = write_csv(layout, families, data, data_dir)
    print(f"[{layout.key}] wrote {csv_path}")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path,
                   default=Path(__file__).resolve().parent.parent,
                   help="sweep root dir holding the run dirs (default: repo root)")
    p.add_argument("--data-dir", type=Path,
                   help="output dir for extracted CSVs (default <root>/data)")
    p.add_argument("--platforms", nargs="+", choices=sorted(LAYOUTS),
                   default=sorted(LAYOUTS),
                   help="which platforms to extract (default: all present)")
    p.add_argument("--families", nargs="+", default=list(FAMILIES))
    p.add_argument("--gpus", nargs="+", metavar="SPEC",
                   help="GPU index/indices holding the meaningful data. Either "
                        "bare indices applied to every platform (e.g. --gpus 3) "
                        "or per-platform specs (e.g. --gpus amd=3 nvd=0,1). "
                        "Default: keep all GPUs seen.")
    p.add_argument("--min-gib", type=float,
                   help="drop GPUs whose peak VRAM is below this many GiB "
                        "(filters idle devices); ignored if --gpus is given")
    p.add_argument("--despike", type=float, nargs="?", const=1.0,
                   help="remove transient VRAM spikes: drop samples deviating "
                        "from their local median by more than this many GiB "
                        "(default 1.0 when given without a value)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root
    data_dir = args.data_dir or (root / "data")
    data_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for key in args.platforms:
        if extract_platform(LAYOUTS[key], root, data_dir, args):
            written += 1

    if written == 0:
        print(f"No platform layouts found under {root}; nothing written.")
        return 1
    print(f"Done: extracted {written} platform CSV(s) into {data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
