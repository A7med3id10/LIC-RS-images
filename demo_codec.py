#!/usr/bin/env python3
"""Run one learned-codec real-bitstream round trip for a short project demo."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval_lightweight import codec_roundtrip, load_model, psnr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="trained .pth.tar or .pth.zip checkpoint")
    p.add_argument("--image", required=True, help="input image file")
    p.add_argument("--out", default="results/demo_reconstruction.png")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--model", default="depthwise", choices=("depthwise", "standard"),
                   help="fallback architecture for older checkpoints without model_type")
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is not available")
    model, ckpt = load_model(args.ckpt, device, args.model)
    # PIL-backed np.asarray can be read-only; torch.from_numpy warns because
    # writes through the tensor would be undefined. Give the codec owned memory.
    image = np.array(Image.open(args.image).convert("RGB"), dtype=np.uint8, copy=True)
    rec, bpp, enc_s, dec_s = codec_roundtrip(model, image, device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rec).save(out_path)

    report = {
        "checkpoint": str(args.ckpt),
        "model_type": ckpt.get("model_type", args.model),
        "lambda": ckpt.get("lmbda"),
        "image": str(args.image),
        "device": str(device),
        "shape": list(image.shape),
        "actual_bpp": bpp,
        "psnr_db": psnr(image, rec),
        "encode_ms": 1000.0 * enc_s,
        "decode_ms": 1000.0 * dec_s,
        "reconstruction": str(out_path),
    }
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved reconstruction and metrics to", out_path.parent)


if __name__ == "__main__":
    main()
