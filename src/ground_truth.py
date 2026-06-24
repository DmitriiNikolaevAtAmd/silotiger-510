#!/usr/bin/env python3
"""Build report/ground_truth.md: the human-readable evidence trail for the VRAM
figures.

For each VRAM metric it shows the grep command and the matching raw vLLM log
lines, grouped by platform (MI350 vs B200), so the checkpoint / KV-cache /
CUDA-graph-pool figures can be audited at a glance.

Reads the run-dir logs of the current layout:

  output_amd_tp*/log_tp*.log   AMD MI350
  output_nvd_tp*/log_tp*.log   NVIDIA B200
"""
from __future__ import annotations

import argparse
from pathlib import Path

# (markdown heading, substring to match in the logs)
SECTIONS = [
    ("Model weights (checkpoint size)", "Checkpoint size"),
    ("KV-cache", "Available KV cache memory"),
    ("CUDA-graph pool", "Graph capturing finished in"),
]

# (heading label, run-dir platform prefix), emitted in this order.
PLATFORMS = [
    ("MI350", "amd"),
    ("B200", "nvd"),
]

LOG_GLOB = "log_tp*.log"


def grep_lines(root: Path, prefix: str, needle: str) -> list[str]:
    """All log lines containing `needle` across output_<prefix>_tp*/log_tp*.log."""
    hits: list[str] = []
    for log in sorted(root.glob(f"output_{prefix}_tp*/{LOG_GLOB}")):
        try:
            text = log.read_text(errors="replace")
        except OSError:
            continue
        hits.extend(
            line for line in text.splitlines() if needle in line
        )
    return hits


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=here.parent,
                    help="repo root containing the output_<platform>_tp*/ run dirs")
    ap.add_argument("--out", type=Path,
                    help="output markdown file (default <root>/report/ground_truth.md)")
    args = ap.parse_args()
    out_path = args.out or (args.root / "report" / "ground_truth.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parts: list[str] = []
    for heading, needle in SECTIONS:
        parts.append(f"# {heading}\n")
        parts.append("```")
        parts.append(f'grep -h "{needle}" {LOG_GLOB}')
        parts.append("```\n")
        for label, prefix in PLATFORMS:
            parts.append(f"## {label}")
            parts.append("```")
            parts.extend(grep_lines(args.root, prefix, needle))
            parts.append("```\n")

    out_path.write_text("\n".join(parts).rstrip() + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())