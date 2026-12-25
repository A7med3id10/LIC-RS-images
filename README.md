<div align="center">
  <img src="img/compression-banner.webp" alt="Learned image compression for remote sensing" width="800">
  <br>
  <sub>Learned image compression for remote-sensing images</sub>
</div>

# Lightweight Learned Compression for UC Merced Images

This repository implements and evaluates a depthwise-separable version of the CompressAI Mean-Scale Hyperprior for RGB aerial images. The project compares its real entropy-coded rate-distortion (RD) curve with a JPEG2000 baseline and the pretrained CompressAI `mbt2018-mean` model. Evaluation uses the UC Merced Land Use test split.

## Current project status

- The JPEG2000 baseline is evaluated at 17 target rates on all 210 test images.
- Our depthwise model has eight evaluated checkpoints, all with `N=192`, `M=320`, seed 42, and a nominal 200-epoch budget. The `lambda=0.00061` checkpoint records epoch 195; the other seven record epoch 200.
- Pretrained MBT2018-mean is evaluated at qualities 1–8 on the same 210 images. Its weights are downloaded by CompressAI when needed.
- The real-bitstream demo, per-image/per-class outputs, comparison plots, and final report source are included in the repository. See [M3 report source](LatexReport/milestone3.tex).
- A trained standard-convolution control has **not** been evaluated. The analytical parameter/MAC comparison is a compute analysis, not a measured RD-quality ablation.

## Dataset and protocol

The dataset is [UC Merced Land Use](http://weegee.vision.ucmerced.edu/datasets/landuse.html): 2,100 RGB images at 256 × 256 pixels in 21 classes. `splits/train.csv`, `splits/val.csv`, and `splits/test.csv` hold a class-stratified 80/10/10 split generated with seed 42: 1,680 train, 210 validation, and 210 test images (10 test images per class). The split files are versioned; the image dataset itself is not included.

All headline RD metrics are computed on the same test split. We report actual bits per pixel (bpp), RGB PSNR, and MS-SSIM; MS-SSIM dB means `-10 log10(1 - MS-SSIM)`. The learned codec rate counts its entropy-coded latent strings. JPEG2000 rate counts the complete raw `.j2k` codestream, including codestream headers. Those byte scopes do not include the same external file framing. Results and timing measurements are specific to the documented implementation and test machine.

## Main results

### Our learned model

The architecture changes the analysis and synthesis transforms (`g_a` and `g_s`) to depthwise spatial convolution followed by pointwise 1 × 1 convolution. GDN and inverse GDN, the hyperprior, and the entropy model are retained from the Mean-Scale Hyperprior implementation. The eight actual-rate points below form the learned RD curve. PSNR/MS-SSIM-dB confidence intervals are 95% intervals over test images, not across independent training runs (only one seed is available).

| Lambda | Actual bpp | PSNR (dB) | MS-SSIM | MS-SSIM (dB) |
|---:|---:|---:|---:|---:|
| 0.00061 | 0.076 | 24.94 ± 0.41 | 0.8672 | 9.23 ± 0.25 |
| 0.0031 | 0.215 | 28.01 ± 0.42 | 0.9443 | 12.91 ± 0.24 |
| 0.05 | 0.795 | 31.48 ± 0.51 | 0.9807 | 17.64 ± 0.28 |
| 0.07997 | 1.031 | 31.88 ± 0.51 | 0.9829 | 18.21 ± 0.29 |
| 0.1902 | 1.472 | 32.07 ± 0.54 | 0.9845 | 18.79 ± 0.32 |
| 0.1887 | 1.497 | 32.09 ± 0.54 | 0.9846 | 18.79 ± 0.31 |
| 0.3511 | 2.051 | 32.23 ± 0.55 | 0.9852 | 19.01 ± 0.33 |
| 0.8317 | 3.008 | 32.52 ± 0.56 | 0.9866 | 19.53 ± 0.35 |

The point order is shown by actual bpp. PSNR gains flatten at the high-rate end. The full machine-readable table is [`results/lightweight_table.csv`](results/lightweight_table.csv), with per-image and per-class data beside it.

### Baselines and interpretation

JPEG2000 uses Pillow/OpenJPEG 2.5.4, irreversible 9/7 wavelet, RGB-to-YCC transform, six resolution levels, one quality layer, and raw codestream output. The pretrained MBT2018-mean sweep uses quality levels 1–8. Since both baseline sweeps were run over the same test images, the plotted PSNR curves can be compared over their overlapping actual-bpp range. MBT is a pretrained external reference, not a controlled same-data/same-training ablation.

At our `lambda=0.05` operating point (0.7945 bpp), linear interpolation in actual bpp between neighboring measured baseline rates gives:

| Method | PSNR (dB) | MS-SSIM | Enc (ms/image) | Dec (ms/image) |
|---|---:|---:|---:|---:|
| Ours, `lambda=0.05` | 31.48 ± 0.51 | 0.9807 | 432.1 | 799.9 |
| JPEG2000, interpolated | 32.83 | 0.9769 | 11.9 | 2.4 |
| Pretrained MBT2018-mean, interpolated | 34.18 | 0.9868 | 255.8 | 293.1 |

The interpolated baseline values have no confidence intervals. JPEG2000 and MBT timing values are also interpolated in actual bpp; MBT times come from per-image medians over the 210 test images at qualities 5 and 6, measured on CPU. At this rate, the learned model is 1.35 dB below JPEG2000 and 2.70 dB below pretrained MBT in PSNR using the displayed rounded values; its MS-SSIM is slightly above JPEG2000. This point does not imply that one method dominates across the whole curve. The cubic-fit BD-rate summary against JPEG2000 over common quality ranges is −7.34% for PSNR and −24.32% for MS-SSIM dB; these are curve-integrated summaries, not pointwise wins. See [`results/m3_supplementary/bd_rate.csv`](results/m3_supplementary/bd_rate.csv) and inspect the curves alongside them.

At fixed actual-bpp anchors, the learned model's mean per-class PSNR gap versus JPEG2000 is +0.76 dB at 0.25 bpp, −0.31 dB at 0.50 bpp, −2.26 dB at 1 bpp, and −6.17 dB at 2 bpp. The full paired per-class anchor and BD-rate results are in [`results/jp2k_final/per_class_vs_jp2k_Ours.csv`](results/jp2k_final/per_class_vs_jp2k_Ours.csv) and Table 6 of the report.

**Limitations:** the eight learned checkpoints use one training seed; there is no trained standard-convolution control, so the effect of the depthwise design on RD quality has not been isolated experimentally. The analytical transform-only MAC estimate is about 8.9× lower for depthwise transforms, but it excludes GDN, hyperprior, entropy coding, and boundary effects. CPU timing is relatively slow (for `lambda=0.05`, median 432 ms encode and 800 ms decode per image in the recorded evaluation) and does not establish suitability for an edge device. Per-class and per-image variation is substantial. These limits are discussed in the report rather than presented as proven advantages.

### Figures and saved outputs

- [`results/rd_comparison.png`](results/rd_comparison.png) and `.pdf`: RD comparison.
- [`results/lightweight_table.csv`](results/lightweight_table.csv): eight learned operating points.
- [`results/jp2k_rd/jp2k_baseline_table.csv`](results/jp2k_rd/jp2k_baseline_table.csv): JPEG2000 aggregate sweep.
- [`results/rd_curve/mbt2018_mean_rd.csv`](results/rd_curve/mbt2018_mean_rd.csv): pretrained MBT quality sweep with actual bpp, PSNR, MS-SSIM dB, and per-image median encode/decode times (`enc_ms_median`, `dec_ms_median`) for 210 test images at each quality.
- `results/*_per_image.csv`, `results/*_per_class.csv`: detailed test-set measurements.
- [`results/m3_supplementary/`](results/m3_supplementary/): BD-rate and per-class comparison outputs.
- [`LatexReport/figures/qualitative_l005_latest.png`](LatexReport/figures/qualitative_l005_latest.png): examples from the current `lambda=0.05` checkpoint.
- [`LatexReport/figures/qualitative_l005_detail.png`](LatexReport/figures/qualitative_l005_detail.png): enlarged agricultural crop and four-times amplified absolute-error map.

## Setup

`LatexReport/requirements.txt` gives recommended package pins for Python 3.12. The captured learned-evaluation record in `results/lightweight_env.json` reports PyTorch 2.15.0+cpu, while the requirements file pins PyTorch 2.2.2 and CompressAI 1.2.6; it is an install target rather than a record of the measured environment. On Windows, run the CompressAI-dependent scripts with `py -3.12`. Runtime and platform differences can affect speed and numerical details. A LaTeX distribution is needed to compile the report PDF.

Place the extracted UC Merced images under `UCMerced_LandUse/<class>/<image>.tif`. The image folder is ignored by Git. Trained checkpoints are also ignored because each is larger than GitHub's regular 100 MB file limit. Obtain the eight `lightweight_mbt2018_N192_M320_lmbda*_seed42_*epochs.pth.zip` files and place them in `checkpoints/` before learned-model evaluation or the demo. Their absence from this repository means a fresh clone cannot run those steps until the checkpoints are supplied. The pretrained MBT model-zoo weights are fetched by CompressAI on first evaluation.

## Reproduce evaluation

Run commands from the repository root after installing dependencies and placing the dataset/checkpoints as described above.

Evaluate JPEG2000 on the saved test split:

```bash
py -3.12 eval_jp2k.py eval --root UCMerced_LandUse --split splits/test.csv --full --out results/jp2k_rd
py -3.12 check_jp2k_reproducibility.py
```

Evaluate all eight learned checkpoints (replace the wildcard with the eight matching checkpoint paths, or omit `--ckpts` to discover checkpoints in `checkpoints/`):

```bash
py -3.12 eval_lightweight.py --root UCMerced_LandUse --split splits/test.csv \
  --checkpoint-dir checkpoints --out results --tag lightweight
```

Evaluate pretrained MBT2018-mean at qualities 1–8 and regenerate the comparison plot:

```bash
py -3.12 eval_mbt2018.py
py -3.12 plot_rd_comparison.py
py -3.12 report_analysis.py
```

The evaluation scripts write aggregate and per-image/per-class CSV files under `results/`. `report_analysis.py` writes supplementary BD-rate and per-class comparison CSVs. The saved aggregate tables in the repository let readers inspect the reported results without rerunning the models.

## Real-bitstream demo

`demo_codec.py` loads one checkpoint, compresses and decompresses one image using the learned entropy codec, saves the reconstruction, and writes a JSON record with actual bpp, PSNR, and encode/decode times. For example:

```bash
py -3.12 demo_codec.py \
  --ckpt checkpoints/lightweight_mbt2018_N192_M320_lmbda0.05_seed42_200epochs.pth.zip \
  --image UCMerced_LandUse/airplane/airplane52.tif \
  --out results/demo_reconstruction.png --device cpu
```

## 🗺️ Final JPEG2000 Numbers per Land-Use Class (Milestone 3)

`final_jp2k_tables.py` turns the per-image results of the full JPEG2000 run (17 rates, 0.05–3 bpp, raw codestream) into the final per-class baseline. It re-encodes nothing. Each image's RD curve is interpolated to exact anchor rates (matched bpp), and per-class means get Student-t 95% confidence intervals (n = 10 per class).

```bash
py -3.12 eval_jp2k.py eval --root UCMerced_LandUse --split splits/test.csv --full --out results/jp2k_rd
py -3.12 final_jp2k_tables.py --root UCMerced_LandUse --codec "Ours=results/lightweight_per_image.csv"
```

The `--codec` CSV needs one row per image and operating point with columns `path`, `bpp`, `psnr`, and an operating-point column (`quality`, `lambda`/`lmbda`, `target` or `target_bpp`); `msssim_db` is optional. The command writes per-class matched-rate deltas and BD-rate to `results/jp2k_final/per_class_vs_jp2k_Ours.csv`.

Headline results (test split, 210 images): **30.63 ± 0.58 dB at 0.5 bpp**. The hardest class (parking lot, 25.0 dB) and the easiest (beach, 38.0 dB) differ by about 13 dB at every rate. Parking lot needs 1.15 bpp to reach 30 dB, while beach needs 0.06 bpp. Class explains 43–59% of the PSNR variance at low rates, and image spatial activity predicts PSNR with Spearman ρ = −0.91 at 0.5 bpp. The full table is in [`results/jp2k_final/jp2k_final_table.md`](results/jp2k_final/jp2k_final_table.md).

## Current scope and caveats

- The learned sweep uses one training seed (42), so the confidence intervals describe variation across test images, not training-run variation.
- There is no trained standard-convolution control. The transform parameter/MAC comparison is analytical and does not establish a quality change or an end-to-end speedup.
- CPU timings are implementation- and machine-specific; no target-edge-device, energy, or peak-memory measurements are available.
- JPEG2000 size includes the raw codestream headers; learned rate counts entropy-coded latent strings. The byte accounting is not identical.
- MBT CPU timings are implementation- and machine-specific. Matched-rate MBT times are interpolated between quality levels 5 and 6 and are not direct measurements at 0.795 bpp.

`check_jp2k_reproducibility.py` compares the rerun with the committed Milestone 2 snapshot for all 3,570 rows and checks `path`, target bpp, actual bpp, PSNR, and MS-SSIM exactly. It excludes encode/decode timings because wall-clock measurements vary by run.



## References

- Minnen, Ballé, and Toderici, ["Joint Autoregressive and Hierarchical Priors for Learned Image Compression"](https://arxiv.org/abs/1809.02736), 2018.
- Bégaint et al., ["CompressAI: a PyTorch library and evaluation platform for learned image compression"](https://arxiv.org/abs/2011.03029), 2020.
- UC Merced, [Land Use Dataset](http://weegee.vision.ucmerced.edu/datasets/landuse.html).
