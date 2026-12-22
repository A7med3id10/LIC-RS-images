<div align="center">
  <img src="img/compression-banner.webp" alt="Satellite codec" width="800">
  <br>
  <sub><i>codec</i></sub>
</div>

<br>

# 🛰️ Learned Image Compression for Remote-Sensing Images

This project studies whether a learned image codec can compress aerial imagery more efficiently than JPEG2000 while preserving reconstruction quality. The intended use case is remote-sensing systems such as small satellites and UAVs, where storage, power, and downlink bandwidth are limited.

## Kaggle Notebook

The public Kaggle notebook at [CSE681LIC](https://www.kaggle.com/code/a7med3id/cse681lic) displays the setup, training, and evaluation cells with their saved outputs. The published run is a five-epoch smoke test, not a final model result; its initial test PSNR was reported as `NaN`.

## 🔬 Approach

The baseline comparison uses:

- **Dataset:** [UC Merced Land Use aerial image dataset](http://weegee.vision.ucmerced.edu/datasets/landuse.html) (also available from this [Kaggle mirror](https://www.kaggle.com/datasets/nguyenquangnhat2100/ucmerced-landuse-dataset)). The project proposal specifies a reproducible sample selected with random seed 42.
- **Learned codec:** CompressAI's pretrained `mbt2018_mean` Mean-Scale Hyperprior.
- **Classical codec:** JPEG2000, encoded at rates corresponding to the learned codec.
- **Metrics:** Actual bitrate in bits per pixel (bpp) and reconstruction PSNR. The proposal also discusses MS-SSIM, runtime, and memory as additional evaluation measures.

The proposal describes a planned edge-focused extension: replace standard convolutions with depthwise-separable convolutions and add lightweight channel-wise context to the entropy model. These are goals for future implementation; the repository currently contains the baseline evaluation script, not that custom codec.

## 📊 JPEG2000 Baseline Results

The following results are reported for the UC Merced test split (210 images). Values are means over the test images.

| Target bpp | Actual bpp | PSNR (dB) | MS-SSIM | MS-SSIM (dB) |
|---:|---:|---:|---:|---:|
| 0.25 | 0.246 | 27.52 | 0.9255 | 11.65 |
| 0.50 | 0.493 | 30.48 | 0.9615 | 14.64 |
| 0.75 | 0.744 | 32.45 | 0.9752 | 16.65 |
| 1.00 | 0.992 | 33.97 | 0.9820 | 18.14 |
| 1.50 | 1.490 | 36.44 | 0.9894 | 20.58 |
| 2.00 | 1.989 | 38.50 | 0.9931 | 22.56 |

## 🗺️ Final JPEG2000 Numbers per Land-Use Class (Milestone 3)

`final_jp2k_tables.py` turns the per-image results of the full JPEG2000 run (17 rates, 0.05–3 bpp, raw codestream) into the final per-class baseline. It re-encodes nothing. Each image's RD curve is interpolated to exact anchor rates (matched bpp), and per-class means get Student-t 95% confidence intervals (n = 10 per class).

```bash
python eval_jp2k.py eval --root UCMerced_LandUse/Images --full --out results/jp2k_rd   # M2 run (deterministic)
python final_jp2k_tables.py --root UCMerced_LandUse/Images                             # -> results/jp2k_final/
python final_jp2k_tables.py --codec "Ours=results/ours/per_image.csv"                  # per-class dPSNR + BD-rate vs JPEG2000
```

The `--codec` CSV needs one row per (image, operating point) with columns `path`, `bpp`, `psnr`, a column naming the operating point (`quality`, `lambda`, `target` or `target_bpp`), and optionally `msssim_db`.

Headline results (test split, 210 images): **30.63 ± 0.58 dB at 0.5 bpp**. The hardest class (parking lot, 25.0 dB) and the easiest (beach, 38.0 dB) differ by about 13 dB at every rate. Parking lot needs 1.15 bpp to reach 30 dB, while beach needs 0.06 bpp. Class explains 43–59% of the PSNR variance at low rates, and image spatial activity predicts PSNR with Spearman ρ = −0.91 at 0.5 bpp. The full table is in [`results/jp2k_final/jp2k_final_table.md`](results/jp2k_final/jp2k_final_table.md).

## 📌 Current scope and caveats

The proposal reports a pilot comparison on 20 images and treats that as the minimum viable baseline result; expanding to 100 images and implementing the lightweight codec modifications are planned work. The evaluation script expects the dataset locally and downloads pretrained CompressAI model weights as needed. Its results are a baseline comparison, not evidence that the planned custom architecture has been implemented or evaluated.

The project proposal notes that the Kaggle-hosted dataset mirror declares CC0, but that declaration may not establish rights for every upstream image. The image files are therefore not included in this repository and should not be redistributed based solely on the mirror's license statement.

## 📚 References

- Minnen, Ballé, and Toderici, [“Joint Autoregressive and Hierarchical Priors for Learned Image Compression”](https://arxiv.org/abs/1809.02736), 2018.
- Bégaint et al., [“CompressAI: a PyTorch library and evaluation platform for learned image compression”](https://arxiv.org/abs/2011.03029), 2020.
- Wang et al., [“Towards an Efficient Remote Sensing Image Compression Network with Visual State Space Model”](https://doi.org/10.3390/rs17030425), 2025.
- Ye et al., [“Map-assisted remote-sensing image compression at extremely low bitrates”](https://doi.org/10.1016/j.isprsjprs.2025.03.005), 2025.
