#!/usr/bin/env python3
"""Plot our learned RD sweep, JPEG2000, and the saved MBT2018-mean result.

The MBT2018-mean evaluation script writes eight quality points, PSNR, and
MS-SSIM to results/rd_curve/mbt2018_mean_rd.csv.

Usage:
  python plot_rd_comparison.py
  python plot_rd_comparison.py --mbt-csv path/to/mbt_sweep.csv --out results/rd_comparison
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COLORS = {"ours": "#1677b8", "jp2k": "#e87522", "mbt": "#228b55"}


def read_table(path, name):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{name} CSV not found: {path}")
    df = pd.read_csv(path)
    required = {"actual_bpp", "psnr_db"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    df = df.sort_values("actual_bpp").reset_index(drop=True)
    if (df["actual_bpp"] <= 0).any():
        raise ValueError(f"{path} contains non-positive bpp")
    return df


def draw_series(ax, df, metric, ci_col, label, color, marker, *, line=True):
    x, y = df["actual_bpp"], df[metric]
    if ci_col in df.columns:
        ax.errorbar(x, y, yerr=df[ci_col], fmt=marker,
                    linestyle="-" if line else "none", color=color,
                    linewidth=2, markersize=5, capsize=2.5,
                    label=label, zorder=3)
    else:
        ax.plot(x, y, marker + ("-" if line else ""), color=color,
                linewidth=2, markersize=5, label=label, zorder=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours-csv", default="results/lightweight_table.csv")
    parser.add_argument("--jp2k-csv", default="results/jp2k_rd/jp2k_baseline_table.csv")
    parser.add_argument("--mbt-csv", default="results/rd_curve/mbt2018_mean_rd.csv",
                        help="MBT2018-mean sweep CSV written by eval_mbt2018.py")
    parser.add_argument("--out", default="results/rd_comparison",
                        help="output path without extension; writes PNG and PDF")
    args = parser.parse_args()

    ours = read_table(args.ours_csv, "Our model")
    jp2k = read_table(args.jp2k_csv, "JPEG2000")
    mbt = read_table(args.mbt_csv, "MBT2018-mean")
    if "msssim_db" not in mbt.columns:
        print("Warning: MBT CSV has no msssim_db; plotting its PSNR curve only. "
              "Re-run eval_mbt2018.py to include MBT in the MS-SSIM panel.")

    # Compare only the rate interval covered by all three measured curves.
    curves = (ours, jp2k, mbt)
    common_min = max(float(df["actual_bpp"].min()) for df in curves)
    common_max = min(float(df["actual_bpp"].max()) for df in curves)
    if common_min >= common_max:
        raise ValueError("The three RD curves have no common measured bitrate interval")
    print(f"Showing common measured range: {common_min:.3f}--{common_max:.3f} bpp")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "savefig.dpi": 300})
    panels = [("psnr_db", "psnr_ci95", "PSNR [dB]")]
    if "msssim_db" in mbt.columns:
        panels.append(("msssim_db", "msssim_db_ci95", "MS-SSIM [dB]"))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 4.8),
                             squeeze=False)
    axes = axes[0]
    for ax, (metric, ci, ylabel) in zip(axes, panels):
        draw_series(ax, ours, metric, ci, "Ours: depthwise, trained on UC Merced",
                    COLORS["ours"], "o")
        draw_series(ax, jp2k, metric, ci, "JPEG2000", COLORS["jp2k"], "s")
        if metric in mbt.columns:
            draw_series(ax, mbt, metric, ci, "MBT2018-mean: pretrained (qualities 1--8)",
                        COLORS["mbt"], "D")
        ax.set_xlabel("Bit-rate [bpp]")
        ax.set_ylabel(ylabel)
        ax.set_xlim(common_min, common_max)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.suptitle(f"Rate--distortion on UC Merced test split (n=210), "
                 f"common range {common_min:.2f}--{common_max:.2f} bpp", y=1.11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        target = out.with_suffix("." + ext)
        fig.savefig(target, bbox_inches="tight")
        print("Wrote", target)
    plt.close(fig)


if __name__ == "__main__":
    main()
