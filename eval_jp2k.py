#!/usr/bin/env python3
"""
JPEG2000 baseline on UC Merced Land Use

Steps
  1. split : build a seeded, class-stratified train/val/test split -> splits/*.csv
  2. eval  : encode/decode the TEST split with JPEG2000 at several target rates,
             measure actual bpp, PSNR, MS-SSIM, MS-SSIM (dB) -> results/*.csv
"""

import argparse
import csv
import io
import json
import platform
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
EXPECTED_SIZE = (256, 256)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def list_images(root: Path):
    """Return sorted [(relative_path, class_name)] for root/<class>/<img>."""
    items = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cdir.iterdir()):
            if f.suffix.lower() in EXTS:
                items.append((f"{cdir.name}/{f.name}", cdir.name))
    if not items:
        sys.exit(f"No images found under {root}. Expected root/<class>/<image>.tif")
    return items


def sanity_check(root: Path, items):
    bad_count = 0
    for rel, _ in items:
        try:
            with Image.open(root / rel) as im:
                im.load()
                if im.size != EXPECTED_SIZE or im.convert("RGB").mode != "RGB":
                    bad_count += 1
        except Exception as e:
            sys.exit(f"[sanity ERROR] Corrupt file {rel}: {e}")
    print(f"[sanity] Found {bad_count} images requiring auto-resize to {EXPECTED_SIZE}. Proceeding...")


def make_split(args):
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = list_images(root)
    sanity_check(root, items)

    by_class = {}
    for rel, c in items:
        by_class.setdefault(c, []).append(rel)

    rng = random.Random(args.seed)
    split = {"train": [], "val": [], "test": []}
    for c, files in sorted(by_class.items()):
        files = sorted(files)
        rng.shuffle(files)
        n = len(files)
        n_test = max(1, round(n * args.test_frac))
        n_val = max(1, round(n * args.val_frac))
        split["test"] += [(f, c) for f in files[:n_test]]
        split["val"] += [(f, c) for f in files[n_test:n_test + n_val]]
        split["train"] += [(f, c) for f in files[n_test + n_val:]]

    for name, rows in split.items():
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "class"])
            w.writerows(sorted(rows))
        print(f"{name}: {len(rows)} images")
    with open(out / "split_info.json", "w") as fh:
        json.dump({"seed": args.seed, "val_frac": args.val_frac,
                   "test_frac": args.test_frac, "n_classes": len(by_class)}, fh, indent=2)
    print("Wrote split files to", out, "(commit these to the repo)")


def read_split(path: Path):
    with open(path) as fh:
        return [(r["path"], r["class"]) for r in csv.DictReader(fh)]


class UCMercedDataset:
    """Minimal dataset: returns (PIL RGB image, class_name, relative_path).
    Works as a torch Dataset too (has __len__/__getitem__)."""
 
    def __init__(self, root, split_csv):
        self.root = Path(root)
        self.items = read_split(Path(split_csv))
        self.classes = sorted({c for _, c in self.items})
 
    def __len__(self):
        return len(self.items)
 
    def __getitem__(self, i):
        rel, c = self.items[i]
        return Image.open(self.root / rel).convert("RGB"), c, rel


# --------------------------------------------------------------------------- #
# JPEG2000 + metrics
# --------------------------------------------------------------------------- #
# Milestone-2 "full" RD grid: dense where the curve bends (low rates) and where
# learned codecs operate (0.1-1.0 bpp, the range plotted in Wang et al. 2025),
# extended to 3 bpp so any learned-codec point can be bracketed by JPEG2000
# points (needed for matched-bpp interpolation and BD-rate). It contains the
# six M1 rates, so the M1 table can be read off this run.
FULL_RATES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75,
              1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00]


def j2k_roundtrip(img: Image.Image, target_bpp: float, container: str = "j2k"):
    """Encode with OpenJPEG (via Pillow) at a target rate.

    Returns (recon, actual_bpp, encode_seconds, decode_seconds).

    container="j2k" writes the raw JPEG2000 codestream; "jp2" wraps it in the
    JP2 file format, which adds 85 bytes of metadata boxes (~0.0104 bpp on a
    256x256 image). OpenJPEG's rate target covers the whole output, so with
    "jp2" those 85 bytes come out of the image-data budget. Learned codecs are
    charged only for their entropy-coded bitstream, so the raw codestream is
    the fair choice for RD comparisons. M1 used "jp2" (reproduced bit-exactly
    with --container jp2).
    """
    ratio = 24.0 / target_bpp  # 24 bits/pixel for 8-bit RGB
    buf = io.BytesIO()
    t0 = time.perf_counter()
    img.save(
        buf, "JPEG2000",
        quality_mode="rates",
        quality_layers=[ratio],
        irreversible=True,   # 9/7 wavelet (lossy)
        mct=1,               # RGB->YCC colour transform (ignored by old Pillow versions)
        num_resolutions=6,
        no_jp2=(container == "j2k"),
    )
    t_enc = time.perf_counter() - t0
    data = buf.getvalue()
    t0 = time.perf_counter()
    rec = Image.open(io.BytesIO(data)).convert("RGB")  # convert() forces the decode
    t_dec = time.perf_counter() - t0
    bpp = 8.0 * len(data) / (img.width * img.height)
    return rec, bpp, t_enc, t_dec
 
 
def psnr(a: np.ndarray, b: np.ndarray):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
 
 
def make_msssim():
    import torch
    from pytorch_msssim import ms_ssim
 
    def f(a: np.ndarray, b: np.ndarray):
        ta = torch.from_numpy(a).permute(2, 0, 1)[None].float()
        tb = torch.from_numpy(b).permute(2, 0, 1)[None].float()
        return float(ms_ssim(ta, tb, data_range=255.0, size_average=True))
    return f
 
 
def msssim_db(v):
    return -10 * np.log10(max(1 - v, 1e-10))
 
 
def run_eval(args):
    import pandas as pd
    import PIL
 
    ds = UCMercedDataset(args.root, args.split)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from PIL import features
    msssim = make_msssim()
    rates = FULL_RATES if args.full else args.rates
    print(f"Test images: {len(ds)} | classes: {len(ds.classes)} | "
          f"container: {args.container} | rates: {rates}")

    # Decode every test image once; the rate loop re-uses them.
    images = [ds[i] for i in range(len(ds))]

    rows = []
    for ti, target in enumerate(rates):
        for img, cls, rel in images:
            rec, bpp, t_enc, t_dec = j2k_roundtrip(img, target, args.container)
            a, b = np.asarray(img), np.asarray(rec)
            ms = msssim(a, b)
            rows.append(dict(path=rel, **{"class": cls}, target_bpp=target, bpp=bpp,
                             psnr=psnr(a, b), msssim=ms, msssim_db=msssim_db(ms),
                             enc_ms=1e3 * t_enc, dec_ms=1e3 * t_dec))
        print(f"  rate {target:.2f} bpp done ({ti + 1}/{len(rates)})")

    df = pd.DataFrame(rows)
    df.to_csv(out / "jp2k_per_image.csv", index=False)

    def ci95(x):
        # half-width of the 95% confidence interval of the mean (normal approx.;
        # n=210 per rate, so t and z quantiles differ by <1%)
        return 1.96 * x.std(ddof=1) / np.sqrt(len(x))

    agg = (df.groupby("target_bpp")
             .agg(actual_bpp=("bpp", "mean"), bpp_std=("bpp", "std"),
                  psnr_db=("psnr", "mean"), psnr_std=("psnr", "std"),
                  psnr_ci95=("psnr", ci95),
                  msssim=("msssim", "mean"),
                  msssim_db=("msssim_db", "mean"), msssim_db_std=("msssim_db", "std"),
                  msssim_db_ci95=("msssim_db", ci95),
                  enc_ms=("enc_ms", "median"), dec_ms=("dec_ms", "median"),
                  n=("path", "count"))
             .reset_index())
    agg.to_csv(out / "jp2k_baseline_table.csv", index=False)

    # per-class table (needed for Milestone 3, cheap to produce now)
    per_class = (df.groupby(["class", "target_bpp"])
                   .agg(actual_bpp=("bpp", "mean"), psnr_db=("psnr", "mean"),
                        psnr_std=("psnr", "std"), msssim_db=("msssim_db", "mean"),
                        n=("path", "count"))
                   .reset_index())
    per_class.to_csv(out / "jp2k_per_class.csv", index=False)

    with open(out / "env.json", "w") as fh:
        json.dump({"python": platform.python_version(), "pillow": PIL.__version__,
                   "openjpeg": features.version_codec("jpg_2000"),
                   "numpy": np.__version__, "rates": rates,
                   "container": args.container,
                   "codec_params": {"quality_mode": "rates", "irreversible": True,
                                    "mct": 1, "num_resolutions": 6, "layers": 1},
                   "timing": "enc_ms/dec_ms = per-image median wall time, "
                             "single thread, " + platform.processor(),
                   "split": str(args.split)}, fh, indent=2)
 
    print("\nJPEG2000 baseline (mean over test set)")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved to", out)
 
 



# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("split")
    s.add_argument("--root", required=True, help="folder with <class>/<image> subfolders")
    s.add_argument("--out", default="splits")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--val-frac", type=float, default=0.10)
    s.add_argument("--test-frac", type=float, default=0.10)

    e = sp.add_parser("eval")
    e.add_argument("--root", required=True)
    e.add_argument("--split", default="splits/test.csv")
    e.add_argument("--rates", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    e.add_argument("--full", action="store_true",
                   help="use the dense M2 grid FULL_RATES instead of --rates")
    e.add_argument("--container", choices=["j2k", "jp2"], default="j2k",
                   help="j2k = raw codestream (fair bpp, default); "
                        "jp2 = JP2 file wrapper, +85 bytes (what M1 used)")
    e.add_argument("--out", default="results")

    args = p.parse_args()



    if args.cmd == "split":
        make_split(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
