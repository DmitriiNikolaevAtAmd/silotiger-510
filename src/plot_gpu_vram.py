#!/usr/bin/env python3
"""Generate GPU VRAM usage charts from mlflow.csv data."""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

def plot_gpu_vram(csv_path: str, output_dir: str, run_name: str = "nvd_tp2_full"):
    """Plot GPU VRAM usage from mlflow.csv file."""
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Find which GPUs are actually in use (>1GB usage)
    gpu_cols = [c for c in df.columns if 'gpu_' in c and 'memory' in c]
    active_gpus = []
    for col in gpu_cols:
        if df[col].max() > 1000:  # >1GB means active
            active_gpus.append(col)
    
    if not active_gpus:
        print(f"No active GPUs found in {csv_path}")
        return
    
    # Convert MB to GB
    for col in active_gpus:
        df[col + '_gb'] = df[col] / 1024
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[2, 1])
    fig.suptitle(f'GPU VRAM Usage - {run_name}', fontsize=14, fontweight='bold')
    
    # Plot 1: Time series
    colors = plt.cm.tab10.colors
    for i, col in enumerate(active_gpus):
        gpu_num = col.split('_')[1]
        ax1.plot(df['timestamp'], df[col + '_gb'], 
                label=f'GPU {gpu_num}', color=colors[i], linewidth=1.5)
    
    ax1.set_xlabel('Time')
    ax1.set_ylabel('VRAM Usage (GB)')
    ax1.set_title('VRAM Usage Over Time')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Add horizontal line for total GPU memory (288 GB for MI300X)
    ax1.axhline(y=288, color='red', linestyle='--', alpha=0.5, label='MI300X Total (288 GB)')
    
    # Plot 2: Statistics bar chart
    stats = []
    gpu_labels = []
    for col in active_gpus:
        gpu_num = col.split('_')[1]
        gpu_labels.append(f'GPU {gpu_num}')
        stats.append({
            'min': df[col + '_gb'].min(),
            'max': df[col + '_gb'].max(),
            'avg': df[col + '_gb'].mean(),
        })
    
    x = range(len(gpu_labels))
    width = 0.25
    
    ax2.bar([i - width for i in x], [s['min'] for s in stats], width, label='Min', color=colors[0], alpha=0.7)
    ax2.bar([i for i in x], [s['avg'] for s in stats], width, label='Avg', color=colors[1], alpha=0.7)
    ax2.bar([i + width for i in x], [s['max'] for s in stats], width, label='Max', color=colors[2], alpha=0.7)
    
    ax2.set_xlabel('GPU')
    ax2.set_ylabel('VRAM (GB)')
    ax2.set_title('VRAM Statistics per GPU')
    ax2.set_xticks(x)
    ax2.set_xticklabels(gpu_labels)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, s in enumerate(stats):
        ax2.text(i, s['max'] + 2, f"{s['max']:.1f}", ha='center', fontsize=9)
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir) / f'gpu_vram_{run_name}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")
    
    # Print summary
    print(f"\nSummary for {run_name}:")
    print("-" * 50)
    for i, col in enumerate(active_gpus):
        gpu_num = col.split('_')[1]
        print(f"  GPU {gpu_num}: {stats[i]['avg']:.1f} GB avg, {stats[i]['max']:.1f} GB max ({stats[i]['max']/288*100:.1f}% of 288 GB)")


if __name__ == "__main__":
    import sys
    
    script_dir = Path(__file__).parent.parent
    report_dir = script_dir / "report"
    report_dir.mkdir(exist_ok=True)
    
    # Run dirs are now platform-prefixed: output_<amd|nvd>_tp<N>_<family>.
    # Default to the NVIDIA TP2 full run; pass e.g. "amd_tp1_full" to override.
    if len(sys.argv) > 1:
        run_name = sys.argv[1]
    else:
        run_name = "nvd_tp2_full"
    
    csv_path = script_dir / f"output_{run_name}" / "mlflow.csv"
    
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        available = sorted(p.name[len("output_"):]
                           for p in script_dir.glob("output_*")
                           if p.is_dir() and (p / "mlflow.csv").is_file())
        if available:
            print("Available runs (pass one as an argument):")
            for name in available:
                print(f"  {name}")
        sys.exit(1)
    
    plot_gpu_vram(str(csv_path), str(report_dir), run_name)
