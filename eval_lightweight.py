#!/usr/bin/env python3
"""
Evaluate the lightweight MBT2018-mean codec on the UC Merced TEST split.

Computes exactly the same metrics as eval_jp2k.py so the two can be plotted
on the same Rate-Distortion axes:
    bpp (real bitstream), PSNR, MS-SSIM, MS-SSIM (dB), enc_ms, dec_ms

Outputs (in --out, default results/), file names use --tag (default "lightweight"):
    <tag>_per_image.csv   one row per (checkpoint, image)
    <tag>_table.csv       mean / std / 95% CI per checkpoint (same columns as jp2k_baseline_table.csv)
    <tag>_per_class.csv   per land-use class, per checkpoint (for Milestone 3)
    <tag>_env.json        versions, parameter counts, settings

Usage
    py -3.12 eval_lightweight.py --root UCMerced_LandUse --ckpts checkpoints/best_lightweight_mbt2018.pth.tar
    py -3.12 eval_lightweight.py --root UCMerced_LandUse --ckpts lightweight_mbt2018_N192_M320_lmbda0.05_seed42_200epochs.pth.zip 

Several checkpoints (one per lambda) give several points on the RD curve.
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from para import LightweightMBT2018Mean, StandardMBT2018Mean


# --------------------------------------------------------------------------- #
# Data (same split files as the JPEG2000 baseline)
# --------------------------------------------------------------------------- #
def read_split(path: Path):
    with open(path) as fh:
        return [(r["path"], r["class"]) for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------- #
# Metrics (identical definitions to eval_jp2k.py, computed on uint8 images)
# --------------------------------------------------------------------------- #
def psnr(a: np.ndarray, b: np.ndarray):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def make_msssim():
    from pytorch_msssim import ms_ssim

    def f(a: np.ndarray, b: np.ndarray):
        ta = torch.from_numpy(a).permute(2, 0, 1)[None].float()
        tb = torch.from_numpy(b).permute(2, 0, 1)[None].float()
        return float(ms_ssim(ta, tb, data_range=255.0, size_average=True))
    return f


def msssim_db(v):
    return -10 * np.log10(max(1 - v, 1e-10))


# --------------------------------------------------------------------------- #
# Codec round trip
# --------------------------------------------------------------------------- #
def pad_to_multiple(x, multiple=64):
    h, w = x.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="replicate")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def codec_roundtrip(model, a: np.ndarray, device):
    """a: HxWx3 uint8. Returns (recon uint8 HxWx3, bpp, enc_seconds, dec_seconds).

    bpp counts only the entropy-coded bitstream (all latent strings), divided by
    the ORIGINAL h*w (not the padded size), like the raw j2k codestream.
    """
    x = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
    h, w = x.shape[-2:]
    x_pad = pad_to_multiple(x, 64)

    sync(device)
    t0 = time.perf_counter()
    out = model.compress(x_pad)
    sync(device)
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    rec = model.decompress(out["strings"], out["shape"])["x_hat"]
    sync(device)
    t_dec = time.perf_counter() - t0

    rec = rec[..., :h, :w].clamp(0, 1)
    rec_np = (rec.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    num_bytes = sum(len(s[0]) for s in out["strings"])
    bpp = 8.0 * num_bytes / (h * w)
    return rec_np, bpp, t_enc, t_dec


def load_model(ckpt_path, device, model_type="depthwise"):
    ckpt = torch.load(ckpt_path, map_location=device)
    model_type = ckpt.get("model_type", model_type)
    model_class = StandardMBT2018Mean if model_type == "standard" else LightweightMBT2018Mean
    model = model_class(N=ckpt["N"], M=ckpt["M"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.update(force=True)  # build CDF tables for the arithmetic coder
    return model, ckpt


# --------------------------------------------------------------------------- #
# Main evaluation
# --------------------------------------------------------------------------- #
def run_eval(args):
    import pandas as pd

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = read_split(Path(args.split))
    root = Path(args.root)
    classes = sorted({c for _, c in items})
    msssim = make_msssim()
    ckpts = args.ckpts
    if not ckpts:
        ckpts = sorted(Path(args.checkpoint_dir).glob("*.pth.zip"))
        if not ckpts:
            ckpts = sorted(Path(args.checkpoint_dir).glob("*.pth.tar"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {args.checkpoint_dir}; pass them with --ckpts")
    args.ckpts = [str(p) for p in ckpts]
    print(f"Test images: {len(items)} | classes: {len(classes)} | "
          f"device: {device} | threads: {args.threads} | checkpoints: {len(args.ckpts)}")

    # Load every test image once; reused for every checkpoint.
    images = [(np.asarray(Image.open(root / rel).convert("RGB")), c, rel) for rel, c in items]

    rows, model_info = [], []
    for ci, ckpt_path in enumerate(args.ckpts):
        model, ckpt = load_model(ckpt_path, device, args.model)
        lmbda = ckpt.get("lmbda", float("nan"))
        n_params = sum(p.numel() for p in model.parameters())
        model_info.append({"ckpt": str(ckpt_path), "model_type": ckpt.get("model_type", args.model),
                           "N": ckpt["N"], "M": ckpt["M"],
                           "lmbda": lmbda, "epoch": ckpt.get("epoch"),
                           "params": n_params,
                           "ckpt_file_mb": round(Path(ckpt_path).stat().st_size / 1e6, 2)})

        # Warm-up on the first image (not measured) so the first timing is not inflated.
        codec_roundtrip(model, images[0][0], device)

        for image_i, (a, cls, rel) in enumerate(images, start=1):
            rec, bpp, t_enc, t_dec = codec_roundtrip(model, a, device)
            ms = msssim(a, rec)
            rows.append(dict(path=rel, **{"class": cls}, lmbda=lmbda, ckpt=Path(ckpt_path).name,
                             bpp=bpp, psnr=psnr(a, rec), msssim=ms, msssim_db=msssim_db(ms),
                             enc_ms=1e3 * t_enc, dec_ms=1e3 * t_dec))
            if image_i % 10 == 0 or image_i == len(images):
                print(f"    checkpoint {ci + 1}/{len(args.ckpts)}: "
                      f"image {image_i}/{len(images)}", flush=True)
        print(f"  checkpoint {ci + 1}/{len(args.ckpts)} done "
              f"(lambda={lmbda}, params={n_params / 1e6:.3f}M)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / f"{args.tag}_per_image.csv", index=False)

    def ci95(x):
        return 1.96 * x.std(ddof=1) / np.sqrt(len(x))

    agg = (df.groupby(["lmbda", "ckpt"])
             .agg(actual_bpp=("bpp", "mean"), bpp_std=("bpp", "std"),
                  psnr_db=("psnr", "mean"), psnr_std=("psnr", "std"),
                  psnr_ci95=("psnr", ci95),
                  msssim=("msssim", "mean"),
                  msssim_db=("msssim_db", "mean"), msssim_db_std=("msssim_db", "std"),
                  msssim_db_ci95=("msssim_db", ci95),
                  enc_ms=("enc_ms", "median"), dec_ms=("dec_ms", "median"),
                  n=("path", "count"))
             .reset_index()
             .sort_values("actual_bpp"))
    agg.to_csv(out / f"{args.tag}_table.csv", index=False)

    # Save both standard RD views with 95% confidence intervals.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, metric, ci, ylabel in (
        (axes[0], "psnr_db", "psnr_ci95", "PSNR [dB]"),
        (axes[1], "msssim_db", "msssim_db_ci95", "MS-SSIM [dB]"),
    ):
        ax.errorbar(agg["actual_bpp"], agg[metric], yerr=agg[ci], fmt="o-",
                    capsize=3, linewidth=1.5, markersize=5)
        ax.set_xlabel("Bit-rate [bpp]")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Lightweight codec RD curve (test images n={len(items)})")
    fig.tight_layout()
    rd_path = out / f"{args.tag}_rd.png"
    fig.savefig(rd_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    per_class = (df.groupby(["class", "lmbda", "ckpt"])
                   .agg(actual_bpp=("bpp", "mean"), psnr_db=("psnr", "mean"),
                        psnr_std=("psnr", "std"), msssim_db=("msssim_db", "mean"),
                        n=("path", "count"))
                   .reset_index())
    per_class.to_csv(out / f"{args.tag}_per_class.csv", index=False)

    with open(out / f"{args.tag}_env.json", "w") as fh:
        json.dump({"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "device": str(device), "threads": args.threads,
                   "models": model_info,
                   "timing": "enc_ms/dec_ms = per-image median wall time of model.compress / "
                             "model.decompress (includes arithmetic coding), " + platform.processor(),
                   "split": str(args.split)}, fh, indent=2)

    print("\nLightweight codec (mean over test set)")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved to", out)
    print("RD figure:", rd_path)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="folder with <class>/<image> subfolders")
    p.add_argument("--split", default="splits/test.csv")
    p.add_argument("--ckpts", nargs="+", default=None,
                   help="checkpoints (default: discover .pth.zip/.pth.tar in --checkpoint-dir)")
    p.add_argument("--checkpoint-dir", default="checkpoints",
                   help="directory scanned when --ckpts is omitted")
    p.add_argument("--model", choices=("depthwise", "standard"), default="depthwise",
                   help="architecture for checkpoints without a model_type field")
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="lightweight")
    p.add_argument("--device", default="cpu",
                   help="cpu (default, comparable to the single-thread JPEG2000 timing) or cuda")
    p.add_argument("--threads", type=int, default=1, help="CPU threads for torch")
    run_eval(p.parse_args())


if __name__ == "__main__":
    main()
