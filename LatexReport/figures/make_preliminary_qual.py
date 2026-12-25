"""Create qualitative examples for one learned-checkpoint operating point.

Run from the repository root in the Kaggle environment after making the project
files, checkpoint, test split, and UC Merced images available there:

    python LatexReport/figures/make_preliminary_qual.py \
        --root /kaggle/input/.../UCMerced_LandUse

The script selects the lowest-, median-, and highest-PSNR test images for the
requested lambda and writes full-frame and enlarged error-detail figures under
LatexReport/figures/.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from eval_lightweight import codec_roundtrip, load_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,
                        help="UC Merced image root containing class/image files")
    parser.add_argument(
        "--csv", default=str(REPO_ROOT / "results/lightweight_per_image.csv"),
        help="per-image evaluation CSV used to choose low/median/high PSNR examples")
    parser.add_argument(
        "--checkpoint", default=str(REPO_ROOT / "checkpoints/"
                                     "lightweight_mbt2018_N192_M320_lmbda0.05_seed42_200epochs.pth.zip"))
    parser.add_argument(
        "--output", default=str(REPO_ROOT / "LatexReport/figures/"
                                 "qualitative_l005_latest.png"))
    parser.add_argument(
        "--detail-output", default=str(REPO_ROOT / "LatexReport/figures/"
                                        "qualitative_l005_detail.png"),
        help="output for an enlarged crop and amplified absolute-error map")
    parser.add_argument("--lmbda", type=float, default=0.05,
                        help="select rows for this learned operating point")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    with open(args.csv, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if rows and "lmbda" in rows[0]:
        rows = [row for row in rows if abs(float(row["lmbda"]) - args.lmbda) < 1e-12]
    rows = sorted(rows, key=lambda row: float(row["psnr"]))
    if len(rows) < 3:
        raise ValueError("At least three per-image evaluation rows are required.")
    selected = [rows[0], rows[len(rows) // 2], rows[-1]]

    image_root = Path(args.root)
    for row in selected:
        image_path = image_root / row["path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing test image: {image_path}")

    torch.set_num_threads(1)
    model, _ = load_model(args.checkpoint, device)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 9.0), constrained_layout=True)
    axes[0, 0].set_title("Original")
    axes[0, 1].set_title("Learned codec reconstruction")

    examples = []
    for i, row in enumerate(selected):
        original = np.array(Image.open(image_root / row["path"]).convert("RGB"),
                            dtype=np.uint8, copy=True)
        reconstruction, actual_bpp, _, _ = codec_roundtrip(model, original, device)
        examples.append((original, reconstruction))
        axes[i, 0].imshow(original)
        axes[i, 1].imshow(reconstruction)
        axes[i, 0].set_ylabel(
            f"{row['class']} | {Path(row['path']).name}\n"
            f"PSNR {float(row['psnr']):.2f} dB | {actual_bpp:.3f} bpp",
            fontsize=9)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # The full-frame figure is useful for scene context, but small local errors
    # are hard to see at page scale. Show the same 64x64 crop from the lowest-
    # PSNR example and a four-times amplified mean absolute RGB error map.
    original, reconstruction = examples[0]
    y0, y1, x0, x1 = 96, 160, 96, 160
    original_crop = original[y0:y1, x0:x1]
    reconstruction_crop = reconstruction[y0:y1, x0:x1]
    error_x4 = np.mean(np.abs(original_crop.astype(np.float32) -
                              reconstruction_crop.astype(np.float32)), axis=2) * 4
    detail_fig, detail_axes = plt.subplots(1, 3, figsize=(8.4, 3.0),
                                          constrained_layout=True)
    detail_axes[0].imshow(original_crop, interpolation="nearest")
    detail_axes[0].set_title("Original crop (64×64)")
    detail_axes[1].imshow(reconstruction_crop, interpolation="nearest")
    detail_axes[1].set_title("Reconstruction crop")
    error_image = detail_axes[2].imshow(error_x4, cmap="inferno", vmin=0,
                                        vmax=255, interpolation="nearest")
    detail_axes[2].set_title("Mean absolute error ×4")
    for ax in detail_axes:
        ax.set_xticks([])
        ax.set_yticks([])
    detail_fig.colorbar(error_image, ax=detail_axes[2], fraction=0.046,
                        pad=0.04, label="Amplified RGB error")
    detail_output = Path(args.detail_output)
    detail_output.parent.mkdir(parents=True, exist_ok=True)
    detail_fig.savefig(detail_output, dpi=220, bbox_inches="tight")
    plt.close(detail_fig)
    print(f"Saved {output}")
    print(f"Saved {detail_output}")
    for row in selected:
        print(f"{row['class']}/{Path(row['path']).name}: PSNR={float(row['psnr']):.2f} dB, "
              f"bpp={float(row['bpp']):.3f}")


if __name__ == "__main__":
    main()
