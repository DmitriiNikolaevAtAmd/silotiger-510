#!/usr/bin/env python3
"""Estimate CUDA-graph padding waste per family, into data/padding_waste.csv.

Padding waste = padding tokens added to round a decode batch up to a captured
CUDA-graph size. The figures come from the cumulative ``CUDAGraph Stats`` table
that ``--cudagraph-metrics`` dumps into ``log_tp*.log``:

  | Unpadded Tokens | Padded Tokens | Num Paddings | Runtime Mode | Count |

The table is re-dumped per metrics interval (not cumulative), so we aggregate
the rows across every dump in each run dir.

Layout
------
Run dirs live directly under the repo root:

  output_amd_tp1_<family>/   AMD MI350 (TP1)
  output_nvd_tp2_<family>/   NVIDIA B200 (TP2)

A platform / family with no run dir (or no stats table, e.g. pure eager) is
skipped. Output: data/padding_waste.csv.
"""
import csv
import glob
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data")

FAMILIES = ["eager", "short", "moderate", "long", "full"]

# platform label -> run-dir glob prefix
PLATFORMS = {
    "amd": "output_amd_tp*",
    "nvd": "output_nvd_tp*",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ROW_RE = re.compile(r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\w+)\s*\|\s*(\d+)\s*\|")


def parse_family(run_dir):
    m = re.search(r"tp\d+_(\w+)$", os.path.basename(run_dir.rstrip("/")))
    return m.group(1) if m else "?"


def all_stats_rows(log_path):
    """Return rows (unp, pad, npad, mode, count) aggregated across every dump.

    The CUDAGraph Stats table is re-dumped per metrics interval (NOT cumulative
    — interval counts can decrease), so we collect rows from all dumps.
    """
    rows = []
    collecting = False
    in_table = False
    with open(log_path, errors="replace") as fh:
        for raw in fh:
            line = ANSI_RE.sub("", raw)
            if "**CUDAGraph Stats:**" in line:
                collecting, in_table = True, False
                continue
            if collecting:
                m = ROW_RE.search(line)
                if m:
                    rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                                 m.group(4), int(m.group(5))))
                    in_table = True
                elif in_table:
                    collecting, in_table = False, False
    return rows


def analyze():
    rows = []
    for label, dir_glob in PLATFORMS.items():
        run_dirs = sorted(glob.glob(os.path.join(REPO, dir_glob)))
        by_family = {parse_family(d): d for d in run_dirs if os.path.isdir(d)}
        for family in FAMILIES:
            run_dir = by_family.get(family)
            if not run_dir:
                continue
            logs = sorted(glob.glob(os.path.join(run_dir, "log_tp*.log")))
            if not logs:
                continue
            stats = all_stats_rows(logs[0])
            steps = padded_steps = 0
            sum_unpadded = sum_padded = sum_paddings = 0
            for unp, pad, npad, _mode, count in stats:
                steps += count
                sum_unpadded += unp * count
                sum_padded += pad * count
                sum_paddings += npad * count
                if npad > 0:
                    padded_steps += count
            if steps == 0:
                continue
            waste_pct = 100.0 * sum_paddings / sum_padded if sum_padded else 0.0
            rows.append({
                "platform": label,
                "family": family,
                "steps": steps,
                "padded_steps": padded_steps,
                "padded_step_pct": round(100.0 * padded_steps / steps, 2),
                "tokens_unpadded": sum_unpadded,
                "tokens_padded": sum_padded,
                "padding_tokens": sum_paddings,
                "padding_waste_pct": round(waste_pct, 3),
            })
    return rows


def main():
    rows = analyze()
    os.makedirs(DATA_DIR, exist_ok=True)
    out_csv = os.path.join(DATA_DIR, "padding_waste.csv")
    cols = ["platform", "family", "steps", "padded_steps", "padded_step_pct",
            "tokens_unpadded", "tokens_padded", "padding_tokens", "padding_waste_pct"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    if not rows:
        print("No CUDAGraph Stats tables found in any run dir.")
        print(f"Wrote {out_csv} (header only)")
        return

    hdr = (f"{'platform':<9} {'family':<9} {'steps':>9} {'pad_steps':>9} "
           f"{'pad_step%':>9} {'tok_unpad':>12} {'tok_pad':>12} "
           f"{'pad_tok':>10} {'waste%':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['platform']:<9} {r['family']:<9} {r['steps']:>9,} "
              f"{r['padded_steps']:>9,} {r['padded_step_pct']:>9} "
              f"{r['tokens_unpadded']:>12,} {r['tokens_padded']:>12,} "
              f"{r['padding_tokens']:>10,} {r['padding_waste_pct']:>8}")
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
