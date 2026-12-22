import csv
import io
import math
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from compressai.zoo import mbt2018_mean
from pytorch_msssim import ms_ssim


ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "splits" / "test.csv"
DATA_ROOT = ROOT / "UCMerced_LandUse"
with SPLIT.open(newline="", encoding="utf-8") as split_file:
    files = [DATA_ROOT / row["path"] for row in csv.DictReader(split_file)]

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * math.log10(255 ** 2 / mse)


def msssim_db(a, b):
    ta = torch.from_numpy(a).permute(2, 0, 1)[None].float()
    tb = torch.from_numpy(b).permute(2, 0, 1)[None].float()
    value = float(ms_ssim(ta, tb, data_range=255.0, size_average=True))
    return -10 * math.log10(max(1.0 - value, 1e-10))

dev = "cuda" if torch.cuda.is_available() else "cpu"

mbt_bpp_list, mbt_psnr_list, mbt_msssim_db_list = [], [], []
j2k_bpp_list, j2k_psnr_list = [], []

for q in range(1, 9):
    net = mbt2018_mean(quality=q, pretrained=True).eval().to(dev)
    net.update(force=True)
    nb, npsnr, nmsssim_db, jb, jpsnr = [], [], [], [], []

    for f in files:
        img = Image.open(f).convert("RGB")
        w, h = img.size
        
        
        w_pad = (64 - w % 64) % 64
        h_pad = (64 - h % 64) % 64
        if w_pad > 0 or h_pad > 0:
            img = img.crop((0, 0, w + w_pad, h + h_pad))
            w, h = img.size
            
        ref = np.array(img)
        x = torch.from_numpy(ref).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
        
        with torch.no_grad():
            out = net.compress(x)
            rec = net.decompress(out["strings"], out["shape"])["x_hat"]
            
        bpp = sum(len(s[0]) for s in out["strings"]) * 8 / (w * h)
        rec8 = (rec.clamp(0, 1) * 255).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
        nb.append(bpp)
        npsnr.append(psnr(ref, rec8))
        nmsssim_db.append(msssim_db(ref, rec8))

        
        buf = io.BytesIO()
        img.save(buf, format="JPEG2000", quality_mode="rates",
                 quality_layers=[24 / bpp], irreversible=True)
        jb.append(buf.tell() * 8 / (w * h))
        buf.seek(0)
        jpsnr.append(psnr(ref, np.array(Image.open(buf).convert("RGB"))))

    avg_nb, avg_npsnr = np.mean(nb), np.mean(npsnr)
    avg_nmsssim_db = np.mean(nmsssim_db)
    avg_jb, avg_jpsnr = np.mean(jb), np.mean(jpsnr)

    mbt_bpp_list.append(avg_nb)
    mbt_psnr_list.append(avg_npsnr)
    mbt_msssim_db_list.append(avg_nmsssim_db)
    j2k_bpp_list.append(avg_jb)
    j2k_psnr_list.append(avg_jpsnr)

    print(f"q={q}  mbt2018-mean: bpp={avg_nb:.3f} PSNR={avg_npsnr:.2f} | "
          f"JPEG2000: bpp={avg_jb:.3f} PSNR={avg_jpsnr:.2f}")

# Save the eight measured MBT operating points so other plotting/report scripts
# can use the curve without parsing console output. MS-SSIM is not computed here.
out_csv = ROOT / "results" / "rd_curve" / "mbt2018_mean_rd.csv"
out_csv.parent.mkdir(parents=True, exist_ok=True)
with out_csv.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["quality", "actual_bpp", "psnr_db", "msssim_db", "n"])
    writer.writerows((q, bpp, psnr_value, ms_value, len(files))
                     for q, bpp, psnr_value, ms_value in zip(
                         range(1, 9), mbt_bpp_list, mbt_psnr_list, mbt_msssim_db_list))
print("Saved MBT2018-mean RD points to", out_csv)

# ==========================================
# Rate-Distortion Curve  
# ==========================================
plt.figure(figsize=(8, 6), dpi=300)
plt.plot(mbt_bpp_list, mbt_psnr_list, 'o-', color='#1f77b4', linewidth=2, label='mbt2018-mean')
plt.plot(j2k_bpp_list, j2k_psnr_list, 's--', color='#d62728', linewidth=2, label='JPEG2000')

plt.title('Rate-Distortion Performance on UC Merced Dataset', fontsize=14, fontweight='bold')
plt.xlabel('Bitrate [bpp]', fontsize=12)
plt.ylabel('PSNR [dB]', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=11, loc='lower right')
plt.tight_layout()


plt.savefig(ROOT / "results" / "rd_curve" / "mbt2018_mean_rd.png", dpi=300)


# py -3.12 eval_mbt2018.py
