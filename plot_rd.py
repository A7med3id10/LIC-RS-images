#!/usr/bin/env python3
"""
Plot rate-distortion (RD) curves from the CSVs written by eval_jp2k.py.

Figures (written next to the input CSVs unless --out is given)
  rd_jp2k.png            PSNR vs bpp and MS-SSIM (dB) vs bpp, mean over the test
                         split with a 95% confidence band
  rd_jp2k_per_class.png  PSNR vs bpp for each of the 21 land-use classes
                         (small multiples, test-split mean curve in grey)

Other codecs can be overlaid on rd_jp2k.png with --codec NAME=path.csv. The CSV
needs one row per RD point with columns bpp (or actual_bpp), psnr_db and,
optionally, msssim_db. This lets Student C reuse the script for the
learned-codec vs. JPEG2000 comparison.

Usage
  python plot_rd.py --results results/jp2k_rd
  python plot_rd.py --results results/jp2k_rd --codec "Ours=results/ours_rd.csv"
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Fixed categorical order (slot 1 = JPEG2000). Colours are assigned by series,
# never by rank, so adding a codec never repaints JPEG2000.
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
REF = "#b3b3b3"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def load_other(spec):
    name, path = spec.split("=", 1)
    df = pd.read_csv(path)
    if "bpp" not in df.columns:
        df = df.rename(columns={"actual_bpp": "bpp"})
    return name, df.sort_values("bpp")


def plot_overall(agg, others, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = [("psnr_db", "psnr_ci95", "PSNR [dB]"),
              ("msssim_db", "msssim_db_ci95", "MS-SSIM [dB]")]
    for ax, (col, ci, label) in zip(axes, panels):
        x, y = agg["actual_bpp"], agg[col]
        ax.fill_between(x, y - agg[ci], y + agg[ci], color=SERIES[0],
                        alpha=0.18, linewidth=0)
        ax.plot(x, y, "-o", color=SERIES[0], lw=2, ms=4, label="JPEG2000",
                markeredgecolor="white", markeredgewidth=0.8)
        for k, (name, df) in enumerate(others, start=1):
            if col in df.columns:
                ax.plot(df["bpp"], df[col], "-s", color=SERIES[k % len(SERIES)],
                        lw=2, ms=4, label=name, markeredgecolor="white",
                        markeredgewidth=0.8)
        ax.set_xlabel("Bit-rate [bpp]")
        ax.set_ylabel(label)
        ax.set_xlim(0, x.max() * 1.03)
    if others:
        axes[0].legend(loc="lower right")
        title = "Rate-distortion on UC Merced test split (n=%d)" % agg["n"].iloc[0]
    else:
        title = ("JPEG2000 rate-distortion on UC Merced test split "
                 "(n=%d, mean ± 95%% CI)" % agg["n"].iloc[0])
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_per_class(per_class, agg, out, order_bpp=0.5):
    # Order panels from hardest to easiest class at a mid rate so the grid reads
    # as a ranking; the grey curve is the all-class mean for reference.
    key = (per_class[per_class["target_bpp"] == order_bpp]
           .set_index("class")["psnr_db"].sort_values())
    classes = list(key.index)
    ncol = 7
    nrow = -(-len(classes) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 1.75 * nrow + 0.4),
                             sharex=True, sharey=True)
    for ax, c in zip(axes.flat, classes):
        d = per_class[per_class["class"] == c].sort_values("actual_bpp")
        ax.plot(agg["actual_bpp"], agg["psnr_db"], color=REF, lw=1.2)
        ax.plot(d["actual_bpp"], d["psnr_db"], color=SERIES[0], lw=2)
        ax.set_title(f"{c}  {key[c]:.1f} dB", fontsize=8, color=INK, pad=3)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(classes):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("bpp", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("PSNR [dB]", fontsize=8)
    fig.suptitle(f"JPEG2000 PSNR vs. bit-rate per land-use class, ordered by "
                 f"PSNR at {order_bpp} bpp (grey: mean over all classes)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/jp2k_rd",
                   help="folder with jp2k_baseline_table.csv / jp2k_per_class.csv")
    p.add_argument("--codec", action="append", default=[],
                   help="overlay another codec: NAME=path.csv (repeatable)")
    p.add_argument("--out", default=None, help="output folder (default: --results)")
    args = p.parse_args()

    res = Path(args.results)
    out = Path(args.out) if args.out else res
    out.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(res / "jp2k_baseline_table.csv").sort_values("actual_bpp")
    per_class = pd.read_csv(res / "jp2k_per_class.csv")
    others = [load_other(s) for s in args.codec]

    plot_overall(agg, others, out / "rd_jp2k.png")
    plot_per_class(per_class, agg, out / "rd_jp2k_per_class.png")
    print("Wrote", out / "rd_jp2k.png", "and", out / "rd_jp2k_per_class.png")


if __name__ == "__main__":
    main()
