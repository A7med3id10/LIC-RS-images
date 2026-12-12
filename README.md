<div align="center">
  <img src="img/compression-banner.webp" alt="Satellite codec" width="800">
  <br>
  <sub><i>Learned image compression for remote sensing</i></sub>
</div>

# Learned Image Compression for Remote-Sensing Images

This project studies low-bitrate compression of UC Merced aerial images for storage- and bandwidth-constrained remote-sensing systems. Milestone 2 completes a JPEG2000 rate-distortion baseline on the full test split and trains and evaluates a depthwise-separable learned codec through real entropy-coded bitstreams.

## Dataset and evaluation

- **Dataset:** [UC Merced Land Use](http://weegee.vision.ucmerced.edu/datasets/landuse.html), 2,100 RGB images at 256 × 256 across 21 classes.
- **Split:** Seeded, class-stratified 80/10/10 split (seed 42), with 210 test images and 10 images per class. The split CSVs are in `splits/`.
- **Metrics:** Actual bits per pixel (bpp), RGB PSNR, MS-SSIM, and MS-SSIM in dB (`−10 log10(1 − MS-SSIM)`). Reported means are over test images; confidence intervals are 95% confidence intervals of the mean.
- **Rate accounting:** JPEG2000 bpp uses the complete raw codestream, including its headers. Learned-codec bpp sums CompressAI's entropy-coded strings and excludes external file or transport framing, so the byte scopes are not perfectly symmetric.

The UC Merced image files are not included. The project proposal notes that a Kaggle mirror declares CC0, but this may not establish redistribution rights for every upstream image.

## JPEG2000 baseline

JPEG2000 uses OpenJPEG 2.5.4 through Pillow, with the irreversible 9/7 wavelet, RGB-to-YCC transform, six resolution levels, and one quality layer. Milestone 2 evaluates 17 target rates on all 210 test images using raw codestreams. Means and 95% confidence intervals are shown below; times are median encode/decode milliseconds per image on one CPU thread.

| Target bpp | Actual bpp | PSNR (dB) | MS-SSIM | MS-SSIM (dB) | Encode / decode (ms) |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.050 | 22.00 ± 0.53 | 0.7196 | 5.81 ± 0.23 | 11.6 / 1.5 |
| 0.10 | 0.100 | 24.42 ± 0.55 | 0.8431 | 8.36 ± 0.23 | 11.7 / 1.6 |
| 0.15 | 0.148 | 25.82 ± 0.55 | 0.8880 | 9.85 ± 0.24 | 12.1 / 1.7 |
| 0.20 | 0.197 | 26.85 ± 0.56 | 0.9125 | 10.94 ± 0.24 | 12.1 / 1.7 |
| 0.25 | 0.246 | 27.68 ± 0.56 | 0.9283 | 11.82 ± 0.25 | 12.0 / 1.8 |
| 0.30 | 0.295 | 28.40 ± 0.57 | 0.9393 | 12.57 ± 0.26 | 11.7 / 1.8 |
| 0.40 | 0.394 | 29.61 ± 0.57 | 0.9534 | 13.78 ± 0.28 | 11.6 / 1.9 |
| 0.50 | 0.493 | 30.58 ± 0.58 | 0.9622 | 14.73 ± 0.29 | 11.9 / 2.1 |
| 0.60 | 0.592 | 31.40 ± 0.58 | 0.9686 | 15.59 ± 0.30 | 12.0 / 2.2 |
| 0.75 | 0.743 | 32.51 ± 0.59 | 0.9755 | 16.71 ± 0.32 | 11.7 / 2.4 |
| 1.00 | 0.991 | 34.02 ± 0.59 | 0.9822 | 18.19 ± 0.34 | 12.5 / 2.7 |
| 1.25 | 1.240 | 35.32 ± 0.59 | 0.9866 | 19.49 ± 0.36 | 14.8 / 4.2 |
| 1.50 | 1.490 | 36.48 ± 0.59 | 0.9895 | 20.61 ± 0.38 | 15.1 / 4.6 |
| 1.75 | 1.740 | 37.56 ± 0.59 | 0.9916 | 21.67 ± 0.40 | 16.6 / 5.6 |
| 2.00 | 1.988 | 38.53 ± 0.59 | 0.9931 | 22.60 ± 0.41 | 15.2 / 5.4 |
| 2.50 | 2.488 | 40.32 ± 0.60 | 0.9953 | 24.36 ± 0.44 | 14.8 / 6.0 |
| 3.00 | 2.983 | 41.88 ± 0.60 | 0.9966 | 25.89 ± 0.46 | 14.7 / 6.7 |

The baseline curve rises from 22.00 dB at 0.05 bpp to 41.88 dB at 2.983 bpp. Per-class results and plots are available under `results/jp2k_rd/`.

Run the baseline and plot its curve (with the UC Merced images available locally):

```bash
python eval_jp2k.py eval --root UCMerced_LandUse/Images --full --out results/jp2k_rd
python plot_rd.py --results results/jp2k_rd
```

The default JPEG2000 output is a raw `.j2k` codestream. Use `--container jp2` to reproduce the JP2-container accounting from Milestone 1; the existing Milestone 1 results are retained separately.

## Depthwise-separable learned codec

`para.py` implements `LightweightMBT2018Mean`, based on CompressAI's Mean-Scale Hyperprior (`mbt2018_mean`). Its analysis and synthesis transforms replace spatial convolutions with depthwise spatial and 1 × 1 pointwise convolutions; GDN and inverse GDN are retained. The hyperprior and entropy model use the inherited CompressAI components. The planned channel-wise context extension is out of scope.

The saved experiment uses N = 80, M = 128, λ = 0.01, seed 42, batch size 8, and 100 epochs, with a checkpoint containing 1.83 million parameters. The selected checkpoint is `checkpoints/lightweight_mbt2018_seed42_100epochs.pth.zip`. Training ran on Kaggle, but the checkpoint does not record the accelerator, so no GPU model is specified.

On the 210-image test set, the model's one measured operating point is:

| Actual bpp | PSNR (dB) | MS-SSIM | MS-SSIM (dB) | Encode / decode (ms) |
|---:|---:|---:|---:|---:|
| 0.301 | 27.28 ± 0.49 | 0.9398 ± 0.0057 | 12.74 ± 0.26 | 101.8 / 293.6 |

At the nearby JPEG2000 point of 0.295 bpp, PSNR is 28.40 dB and MS-SSIM is 0.9393. Linear interpolation of JPEG2000 at 0.301 bpp estimates 28.47 dB and 0.9402 MS-SSIM. This preliminary single-point comparison puts the learned result about 1.19 dB lower in PSNR and 0.0004 lower in MS-SSIM; no confidence interval was calculated for the interpolated values. The learned encode and decode medians are about 8.7 and 163 times the nearby JPEG2000 medians in this CPU evaluation. These timings do not establish edge-device suitability; target-device runtime, peak memory, and MAC count have not been measured.

Evaluation output, including per-image and per-class metrics and environment details, is under `results/lightweight_100ep/`. The current result demonstrates an end-to-end real-bitstream round trip, not a full learned-codec rate-distortion curve. The reason for its lower PSNR is not established; undertraining is one hypothesis, but epoch-wise validation-loss output is unavailable.

## Reproduce learned-codec evaluation

With the dataset and Python dependencies installed, evaluate the saved checkpoint on the test split:

```bash
python eval_lightweight.py --root UCMerced_LandUse --ckpts checkpoints/lightweight_mbt2018_seed42_100epochs.pth.zip --out results/lightweight_100ep --tag lightweight_100ep
```

Training is implemented in `train_eval.py`. See `LatexReport/requirements.txt` for the report environment's package list. The public [Kaggle notebook](https://www.kaggle.com/code/a7med3id/cse681lic) contains an earlier five-epoch smoke test; its initial test PSNR was `NaN`, and it is not the 100-epoch result reported above.

## Milestone 3 work

The remaining work is to train and evaluate additional λ checkpoints for a learned rate-distortion curve, create matched-rate plots and comparisons, and run a controlled standard-convolution versus depthwise-separable ablation with N, M, data split, λ, optimizer, and training steps fixed. Pretrained `mbt2018_mean` evaluation on the full test split is also planned if weights are available. The 20-image pretrained pilot described in the proposal is reported but its detailed measurements are not available in the current report artifacts.

## References

- Minnen, Ballé, and Toderici, [“Joint Autoregressive and Hierarchical Priors for Learned Image Compression”](https://arxiv.org/abs/1809.02736), 2018.
- Bégaint et al., [“CompressAI: a PyTorch library and evaluation platform for learned image compression”](https://arxiv.org/abs/2011.03029), 2020.
- Wang et al., [“Towards an Efficient Remote Sensing Image Compression Network with Visual State Space Model”](https://doi.org/10.3390/rs17030425), 2025.
