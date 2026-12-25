#!/usr/bin/env python3
"""Compute reproducible M3 summaries from the saved JPEG2000/learned CSVs.

Writes results/m3_supplementary/bd_rate.csv and per_class_lambda005.csv.
BD-rate uses the standard cubic fit of log-rate as a function of quality and
integrates only over the overlap in quality (no extrapolation).
"""
import csv
import math
from pathlib import Path


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def solve_linear(a, b):
    n = len(b)
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-14:
            raise ValueError("Singular cubic fit")
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            scale = aug[row][col]
            aug[row] = [x - scale * y for x, y in zip(aug[row], aug[col])]
    return [aug[i][-1] for i in range(n)]


def cubic_fit(points, q_min, q_max):
    # Normalize quality to [-1, 1] to keep the normal equations well-scaled.
    rows = []
    for quality, rate in points:
        z = 2.0 * (quality - q_min) / (q_max - q_min) - 1.0
        rows.append(([1.0, z, z * z, z * z * z], math.log(rate)))
    ata = [[sum(r[i] * r[j] for r, _ in rows) for j in range(4)] for i in range(4)]
    aty = [sum(r[i] * y for r, y in rows) for i in range(4)]
    return solve_linear(ata, aty)


def bd_rate(anchor, test):
    qa = [q for q, _ in anchor]
    qt = [q for q, _ in test]
    low, high = max(min(qa), min(qt)), min(max(qa), max(qt))
    if low >= high:
        raise ValueError("RD curves have no common quality interval")
    ca = cubic_fit(anchor, low, high)
    ct = cubic_fit(test, low, high)
    # The mean over [-1, 1] keeps only the even polynomial coefficients.
    mean_log_rate_delta = (ct[0] - ca[0]) + (ct[2] - ca[2]) / 3.0
    return (math.exp(mean_log_rate_delta) - 1.0) * 100.0, low, high


def interpolate(x, points):
    points = sorted(points)
    if x < points[0][0] or x > points[-1][0]:
        raise ValueError(f"Cannot interpolate outside range at x={x}")
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return (y0 + y1) / 2.0
            return y0 + (x - x0) * (y1 - y0) / (x1 - x0)
    return points[-1][1]


def transform_complexity():
    # Dense-kernel MAC estimate for 256x256 RGB, 5x5 stride-2 g_a/g_s.
    enc = [(3, 192, 128), (192, 192, 64), (192, 192, 32), (192, 320, 16)]
    dec = [(320, 192, 16, 32), (192, 192, 32, 64),
           (192, 192, 64, 128), (192, 3, 128, 256)]
    standard_params = sum(25 * ci * co + co for ci, co, _ in enc)
    standard_params += sum(25 * ci * co + co for ci, co, _, _ in dec)
    separable_params = sum(25 * ci + ci * co + ci + co for ci, co, _ in enc)
    separable_params += sum(25 * ci + ci * co + ci + co for ci, co, _, _ in dec)
    standard_macs = sum(h * h * 25 * ci * co for ci, co, h in enc)
    standard_macs += sum(hi * hi * 25 * ci * co for ci, co, hi, _ in dec)
    separable_macs = sum(h * h * (25 * ci + ci * co) for ci, co, h in enc)
    separable_macs += sum(hi * hi * 25 * ci + ho * ho * ci * co
                          for ci, co, hi, ho in dec)
    return {
        "standard_ga_gs_params": standard_params,
        "depthwise_ga_gs_params": separable_params,
        "standard_ga_gs_macs": standard_macs,
        "depthwise_ga_gs_macs": separable_macs,
        "standard_to_depthwise_mac_ratio": standard_macs / separable_macs,
        "method": "MACs count convolution kernels in g_a/g_s at 256x256; excludes GDN, hyperprior, entropy coder, and boundary effects.",
    }


def main():
    root = Path(__file__).resolve().parent
    out_dir = root / "results" / "m3_supplementary"
    out_dir.mkdir(parents=True, exist_ok=True)

    jp = read_csv(root / "results" / "jp2k_rd" / "jp2k_baseline_table.csv")
    lw = read_csv(root / "results" / "lightweight_table.csv")
    metrics = [("PSNR", "psnr_db"), ("MS-SSIM dB", "msssim_db")]
    bd_rows = []
    for name, col in metrics:
        anchor = [(float(r[col]), float(r["actual_bpp"])) for r in jp]
        test = [(float(r[col]), float(r["actual_bpp"])) for r in lw]
        value, low, high = bd_rate(anchor, test)
        bd_rows.append({"metric": name, "bd_rate_percent": value,
                        "quality_min_common": low, "quality_max_common": high,
                        "anchor_points": len(anchor), "learned_points": len(test)})
    with open(out_dir / "bd_rate.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=bd_rows[0].keys())
        writer.writeheader()
        writer.writerows(bd_rows)

    learned_class = [r for r in read_csv(root / "results" / "lightweight_per_class.csv")
                     if math.isclose(float(r["lmbda"]), 0.05, rel_tol=0, abs_tol=1e-12)]
    jp_class = read_csv(root / "results" / "jp2k_rd" / "jp2k_per_class.csv")
    baseline_by_class = {}
    for row in jp_class:
        baseline_by_class.setdefault(row["class"], []).append(
            (float(row["actual_bpp"]), float(row["psnr_db"])))
    class_rows = []
    for row in learned_class:
        bpp = float(row["actual_bpp"])
        jp_psnr = interpolate(bpp, baseline_by_class[row["class"]])
        ours_psnr = float(row["psnr_db"])
        class_rows.append({"class": row["class"], "learned_bpp": bpp,
                           "learned_psnr_db": ours_psnr,
                           "jp2k_psnr_db_interpolated": jp_psnr,
                           "delta_psnr_db_learned_minus_jp2k": ours_psnr - jp_psnr,
                           "learned_msssim_db": float(row["msssim_db"]),
                           "n": int(row["n"])})
    class_rows.sort(key=lambda r: r["delta_psnr_db_learned_minus_jp2k"])
    with open(out_dir / "per_class_lambda005.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=class_rows[0].keys())
        writer.writeheader()
        writer.writerows(class_rows)

    complexity = transform_complexity()
    print("BD-rate (negative = learned uses fewer bits at matched quality):")
    for row in bd_rows:
        print(f"  {row['metric']}: {row['bd_rate_percent']:+.2f}% "
              f"over quality [{row['quality_min_common']:.3f}, {row['quality_max_common']:.3f}]")
    print("\nPer-class PSNR delta at lambda=0.05, hardest 5:")
    for row in class_rows[:5]:
        print(f"  {row['class']}: bpp={row['learned_bpp']:.3f}, "
              f"ours={row['learned_psnr_db']:.2f}, "
              f"JP2K={row['jp2k_psnr_db_interpolated']:.2f}, "
              f"delta={row['delta_psnr_db_learned_minus_jp2k']:+.2f} dB")
    print("\nPer-class PSNR delta, easiest 5:")
    for row in class_rows[-5:]:
        print(f"  {row['class']}: bpp={row['learned_bpp']:.3f}, "
              f"ours={row['learned_psnr_db']:.2f}, "
              f"JP2K={row['jp2k_psnr_db_interpolated']:.2f}, "
              f"delta={row['delta_psnr_db_learned_minus_jp2k']:+.2f} dB")
    print("\nTransform-only parameter/MAC estimate:")
    for key, value in complexity.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
