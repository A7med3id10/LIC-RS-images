#!/usr/bin/env python3
"""
Milestone 3 (Student A): final JPEG2000 numbers across land-use classes.

Reads the per-image results of the full M2 run (eval_jp2k.py --full) and writes
the final per-class baseline tables. Nothing is re-encoded here, so the numbers
are exactly the ones behind the M2 RD curve.

What is new compared with the M2 per-class CSV
  * Matched bpp. Every image's own 17-point RD curve is interpolated (linear in
    PSNR vs. log bpp) to exact anchor rates, so all classes and all codecs are
    compared at identical bpp instead of at slightly different actual rates.
  * Uncertainty per class: std over the 10 test images and the 95% CI of the
    mean with the Student-t quantile (n = 10, so the normal approximation used
    for the 210-image mean would be ~13% too narrow).
  * Rate at fixed quality: bpp a class needs to reach 30 dB PSNR.
  * How much of the image-to-image spread is due to class: eta^2 of a one-way
    ANOVA at every anchor rate.
  * Optional (--root): a spatial-activity measure per image (mean luma gradient
    magnitude) and its Spearman correlation with PSNR, which explains the class
    ranking.
  * Optional (--codec): per-class matched-bpp delta PSNR and BD-rate of any other
    codec against JPEG2000, from that codec's per-image CSV (columns path, bpp,
    psnr, optionally msssim_db). This is the hook for the final comparison.

Usage
  py -3.12 final_jp2k_tables.py --root UCMerced_LandUse
  py -3.12 final_jp2k_tables.py --root UCMerced_LandUse \\
      --codec "Ours=results/lightweight_per_image.csv"
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ANCHORS = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
TABLE_ANCHORS = [0.10, 0.25, 0.50, 1.00]  # columns of the report table
QUALITY_TARGET = 30.0                     # dB, for the rate-at-fixed-quality column
METRICS = ["psnr", "msssim_db"]

PRETTY = {"agricultural": "Agricultural", "airplane": "Airplane",
          "baseballdiamond": "Baseball diamond", "beach": "Beach",
          "buildings": "Buildings", "chaparral": "Chaparral",
          "denseresidential": "Dense residential", "forest": "Forest",
          "freeway": "Freeway", "golfcourse": "Golf course", "harbor": "Harbor",
          "intersection": "Intersection", "mediumresidential": "Medium residential",
          "mobilehomepark": "Mobile-home park", "overpass": "Overpass",
          "parkinglot": "Parking lot", "river": "River", "runway": "Runway",
          "sparseresidential": "Sparse residential", "storagetanks": "Storage tanks",
          "tenniscourt": "Tennis court"}


# --------------------------------------------------------------------------- #
# Interpolation helpers
# --------------------------------------------------------------------------- #
def interp_at(bpp, y, targets):
    """Piecewise-linear interpolation of y over log(bpp); NaN outside the range."""
    order = np.argsort(bpp)
    lx, y = np.log(np.asarray(bpp, float)[order]), np.asarray(y, float)[order]
    t = np.log(np.asarray(targets, float))
    out = np.interp(t, lx, y)
    out[(t < lx[0]) | (t > lx[-1])] = np.nan
    return out


def rate_at_quality(bpp, psnr, q):
    """bpp needed to reach PSNR q on a curve (log-bpp linear). Returns
    (value, flag) with flag '<' / '>' when q lies outside the measured range."""
    order = np.argsort(bpp)
    b, p = np.asarray(bpp, float)[order], np.asarray(psnr, float)[order]
    p = np.maximum.accumulate(p)  # quality is non-decreasing in rate
    if q <= p[0]:
        return b[0], "<"
    if q > p[-1]:
        return b[-1], ">"
    return float(np.exp(np.interp(q, p, np.log(b)))), ""


def matched(df, anchors):
    """Per-image values at the anchor rates -> long DataFrame."""
    rows = []
    for (path, cls), g in df.groupby(["path", "class"]):
        vals = {m: interp_at(g["bpp"], g[m], anchors) for m in METRICS if m in g}
        for i, a in enumerate(anchors):
            rows.append(dict(path=path, **{"class": cls}, bpp=a,
                             **{m: v[i] for m, v in vals.items()}))
    return pd.DataFrame(rows)


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    s = x.std(ddof=1)
    return x.mean(), s, stats.t.ppf(0.975, n - 1) * s / np.sqrt(n), n


def bd_rate(r1, p1, r2, p2):
    """Bjontegaard delta rate (%) of curve 2 vs. curve 1 (negative = curve 2
    needs fewer bits). Cubic fit of log-rate vs. PSNR over the overlap."""
    lr1, lr2 = np.log(r1), np.log(r2)
    c1, c2 = np.polyfit(p1, lr1, 3), np.polyfit(p2, lr2, 3)
    lo, hi = max(min(p1), min(p2)), min(max(p1), max(p2))
    if hi <= lo:
        return np.nan
    i1, i2 = np.polyint(c1), np.polyint(c2)
    a1 = np.polyval(i1, hi) - np.polyval(i1, lo)
    a2 = np.polyval(i2, hi) - np.polyval(i2, lo)
    return (np.exp((a2 - a1) / (hi - lo)) - 1) * 100


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def per_class_matched(m):
    rows = []
    for (cls, a), g in m.groupby(["class", "bpp"]):
        r = {"class": cls, "bpp": a}
        for met in METRICS:
            if met in g:
                mu, s, ci, n = mean_ci(g[met])
                r.update({f"{met}": mu, f"{met}_std": s, f"{met}_ci95": ci})
        r["n"] = n
        rows.append(r)
    return pd.DataFrame(rows)


def overall_matched(m):
    rows = []
    for a, g in m.groupby("bpp"):
        r = {"class": "ALL", "bpp": a}
        for met in METRICS:
            mu, s, ci, n = mean_ci(g[met])
            r.update({met: mu, f"{met}_std": s, f"{met}_ci95": ci})
        r["n"] = n
        rows.append(r)
    return pd.DataFrame(rows)


def eta_squared(m):
    """Share of the between-image PSNR variance explained by class (one-way
    ANOVA), plus the F-test p-value, at each anchor."""
    rows = []
    for a, g in m.groupby("bpp"):
        y = g["psnr"].to_numpy()
        ss_tot = ((y - y.mean()) ** 2).sum()
        ss_b = sum(len(h) * (h.mean() - y.mean()) ** 2
                   for _, h in g.groupby("class")["psnr"])
        f, p = stats.f_oneway(*[h.to_numpy() for _, h in g.groupby("class")["psnr"]])
        rows.append(dict(bpp=a, eta2=ss_b / ss_tot, F=f, p=p))
    return pd.DataFrame(rows)


def rate_at_q_table(df, per_class_m):
    """bpp to reach QUALITY_TARGET on each class-mean curve (mean PSNR over the
    class's images at matched anchors is not enough here: we need the whole
    curve, so use the per-target class means of the raw 17-point grid)."""
    rows = []
    for cls, g in df.groupby("class"):
        c = g.groupby("target_bpp").agg(bpp=("bpp", "mean"), psnr=("psnr", "mean"))
        v, flag = rate_at_quality(c["bpp"], c["psnr"], QUALITY_TARGET)
        rows.append({"class": cls, "bpp_at_q": v, "bpp_at_q_flag": flag})
    c = df.groupby("target_bpp").agg(bpp=("bpp", "mean"), psnr=("psnr", "mean"))
    v, flag = rate_at_quality(c["bpp"], c["psnr"], QUALITY_TARGET)
    rows.append({"class": "ALL", "bpp_at_q": v, "bpp_at_q_flag": flag})
    return pd.DataFrame(rows)


def spatial_activity(root, paths):
    """Mean gradient magnitude of the BT.601 luma (0-255 scale) per image."""
    from PIL import Image
    out = {}
    for p in paths:
        a = np.asarray(Image.open(Path(root) / p).convert("RGB"), dtype=np.float64)
        y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        gy, gx = np.gradient(y)
        out[p] = float(np.mean(np.hypot(gx, gy)))
    return pd.Series(out, name="activity")


def compare_codec(name, path, m_ref, df_ref):
    """Per-class matched-bpp delta PSNR and BD-rate of codec `name` vs. JPEG2000."""
    other = pd.read_csv(path)
    if "class" not in other:
        other["class"] = other["path"].str.split("/").str[0]
    m_oth = matched(other, ANCHORS)
    j = m_ref.merge(m_oth, on=["path", "class", "bpp"], suffixes=("_j2k", "_oth"))
    j["dpsnr"] = j["psnr_oth"] - j["psnr_j2k"]
    rows = []
    for cls, g in list(j.groupby("class")) + [("ALL", j)]:
        r = {"class": cls}
        for a, h in g.groupby("bpp"):
            mu, _, ci, _ = mean_ci(h["dpsnr"])
            r[f"dpsnr@{a:g}"], r[f"dpsnr_ci95@{a:g}"] = mu, ci
        ref = df_ref if cls == "ALL" else df_ref[df_ref["class"] == cls]
        oth = other if cls == "ALL" else other[other["class"] == cls]
        cr = ref.groupby("target_bpp")[["bpp", "psnr"]].mean()
        # one RD point per operating point (quality index / lambda / target rate)
        # eval_lightweight.py names this field `lmbda`; accept that spelling too.
        key = next((k for k in ("target_bpp", "quality", "lambda", "lmbda", "target")
                    if k in oth), None)
        if key is None:
            raise SystemExit(f"{path}: needs a column naming the operating point "
                             "(quality, lambda/lmbda, target or target_bpp)")
        co = oth.groupby(key)[["bpp", "psnr"]].mean()
        r["bd_rate_pct"] = bd_rate(cr["bpp"].to_numpy(), cr["psnr"].to_numpy(),
                                   co["bpp"].to_numpy(), co["psnr"].to_numpy())
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Output formatting
# --------------------------------------------------------------------------- #
def build_summary(pc, ov, rq, act):
    """One row per class, ordered hardest -> easiest at 0.5 bpp, plus ALL."""
    both = pd.concat([pc, ov])
    rows = []
    for cls in both["class"].unique():
        g = both[both["class"] == cls].set_index("bpp")
        r = {"class": cls}
        for a in TABLE_ANCHORS:
            r[f"psnr@{a:g}"], r[f"psnr_ci95@{a:g}"] = g.loc[a, "psnr"], g.loc[a, "psnr_ci95"]
        r["msssim_db@0.5"] = g.loc[0.5, "msssim_db"]
        r["msssim_db_ci95@0.5"] = g.loc[0.5, "msssim_db_ci95"]
        q = rq.set_index("class").loc[cls]
        r["bpp@30dB"], r["bpp@30dB_flag"] = q["bpp_at_q"], q["bpp_at_q_flag"]
        if act is not None:
            r["activity"] = act.loc[cls]
        rows.append(r)
    s = pd.DataFrame(rows)
    body = s[s["class"] != "ALL"].sort_values("psnr@0.5").reset_index(drop=True)
    body.insert(1, "rank", range(1, len(body) + 1))
    return pd.concat([body, s[s["class"] == "ALL"]], ignore_index=True)


def fmt_rate(v, flag):
    return {"<": f"$<${v:.2f}", ">": f"$>${v:.2f}"}.get(flag, f"{v:.2f}")


def to_latex(s, has_act):
    cols = "l" + "c" * (len(TABLE_ANCHORS) + 2) + ("c" if has_act else "")
    head = (["Class"] + [f"{a:.2f} bpp" for a in TABLE_ANCHORS]
            + [r"MS-SSIM\,dB @0.5", r"bpp @30\,dB"] + (["Activity"] if has_act else []))
    L = [r"\begin{tabular}{@{}" + cols + "@{}}", r"\toprule",
         r" & \multicolumn{%d}{c}{PSNR (dB) at matched bpp} & & & %s\\"
         % (len(TABLE_ANCHORS), "" if has_act else ""),
         r"\cmidrule(lr){2-%d}" % (len(TABLE_ANCHORS) + 1),
         " & ".join(head) + r" \\", r"\midrule"]
    for _, r in s.iterrows():
        if r["class"] == "ALL":
            L.append(r"\midrule")
            name = r"\textbf{All classes (210)}"
        else:
            name = PRETTY.get(r["class"], r["class"])
        cells = [name]
        for a in TABLE_ANCHORS:
            cells.append(f"${r[f'psnr@{a:g}']:.2f} \\pm {r[f'psnr_ci95@{a:g}']:.2f}$")
        cells.append(f"${r['msssim_db@0.5']:.2f} \\pm {r['msssim_db_ci95@0.5']:.2f}$")
        cells.append(fmt_rate(r["bpp@30dB"], r["bpp@30dB_flag"]))
        if has_act:
            cells.append(f"{r['activity']:.1f}")
        L.append(" & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L).replace(" & & & \\\\", " & & \\\\") + "\n"


def to_markdown(s, has_act):
    head = (["#", "Class"] + [f"PSNR @{a:.2f}" for a in TABLE_ANCHORS]
            + ["MS-SSIM dB @0.5", "bpp @30 dB"] + (["Activity"] if has_act else []))
    L = ["| " + " | ".join(head) + " |", "|" + "---:|" * len(head)]
    for _, r in s.iterrows():
        rk = "" if r["class"] == "ALL" else str(int(r["rank"]))
        name = "**All classes**" if r["class"] == "ALL" else PRETTY.get(r["class"], r["class"])
        cells = [rk, name] + [f"{r[f'psnr@{a:g}']:.2f} ± {r[f'psnr_ci95@{a:g}']:.2f}"
                              for a in TABLE_ANCHORS]
        cells.append(f"{r['msssim_db@0.5']:.2f} ± {r['msssim_db_ci95@0.5']:.2f}")
        cells.append(fmt_rate(r["bpp@30dB"], r["bpp@30dB_flag"]).replace("$", ""))
        if has_act:
            cells.append(f"{r['activity']:.1f}")
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def plot_activity(m, act_img, s, rho, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    g = m[m["bpp"] == 0.5].set_index("path")
    g = g.join(act_img)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.scatter(g["activity"], g["psnr"], s=10, color=BLUE, alpha=0.30,
               linewidths=0, label="test image")
    cm = g.groupby("class")[["activity", "psnr"]].mean()
    ax.scatter(cm["activity"], cm["psnr"], s=34, color=BLUE, edgecolors="white",
               linewidths=1.2, zorder=3, label="class mean")
    body = s[s["class"] != "ALL"]
    # label the 3 hardest / 3 easiest classes and the largest outlier from the
    # trend (residual of a linear fit on class means)
    label = set(body.head(3)["class"]) | set(body.tail(3)["class"])
    fit = np.polyfit(cm["activity"], cm["psnr"], 1)
    label.add((cm["psnr"] - np.polyval(fit, cm["activity"])).abs().idxmax())
    offsets = {"chaparral": (7, -11), "mobilehomepark": (-8, -12)}
    for c, r in cm.iterrows():
        if c in label:
            dx, dy = offsets.get(c, (5, 3))
            ax.annotate(PRETTY[c], (r["activity"], r["psnr"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7.5, color=INK,
                        ha="right" if dx < 0 else "left")
    ax.set_xlabel("Spatial activity (mean luma gradient magnitude)", color=INK)
    ax.set_ylabel("PSNR at 0.5 bpp [dB]", color=INK)
    ax.set_title(f"JPEG2000 quality falls with image activity "
                 f"(Spearman $\\rho$ = {rho:.2f}, 210 test images)",
                 fontsize=10, color=INK)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-image", default="results/jp2k_rd/jp2k_per_image.csv")
    p.add_argument("--root", default=None,
                   help="UC Merced Images folder; enables the spatial-activity analysis")
    p.add_argument("--codec", action="append", default=[],
                   help="NAME=per_image.csv of another codec (repeatable)")
    p.add_argument("--out", default="results/jp2k_final")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.per_image)

    m = matched(df, ANCHORS)
    assert not m[METRICS].isna().any().any(), "anchor outside an image's measured range"
    m.to_csv(out / "jp2k_matched_per_image.csv", index=False)

    pc, ov = per_class_matched(m), overall_matched(m)
    pd.concat([pc, ov]).to_csv(out / "jp2k_per_class_matched.csv", index=False)
    eta = eta_squared(m)
    eta.to_csv(out / "jp2k_class_variance.csv", index=False)
    rq = rate_at_q_table(df, pc)

    act_cls, act_img, rho_info = None, None, {}
    if args.root:
        act_img = spatial_activity(args.root, sorted(df["path"].unique()))
        act_img.rename_axis("path").to_csv(out / "spatial_activity.csv")
        cls_of = df.drop_duplicates("path").set_index("path")["class"]
        act_cls = act_img.groupby(cls_of).mean()
        act_cls.loc["ALL"] = act_img.mean()
        for a in ANCHORS:
            g = m[m["bpp"] == a].set_index("path")["psnr"]
            rho, pv = stats.spearmanr(act_img.loc[g.index], g)
            rho_info[f"{a:g}"] = {"spearman_rho": rho, "p": pv}

    s = build_summary(pc, ov, rq, act_cls)
    s.to_csv(out / "jp2k_final_table.csv", index=False)
    (out / "jp2k_final_table.tex").write_text(to_latex(s, act_cls is not None))
    (out / "jp2k_final_table.md").write_text(to_markdown(s, act_cls is not None),
                                             encoding="utf-8")
    if act_img is not None:
        plot_activity(m, act_img, s, rho_info["0.5"]["spearman_rho"],
                      out / "jp2k_activity_vs_psnr.png")

    for spec in args.codec:
        name, path = spec.split("=", 1)
        compare_codec(name, path, m, df).to_csv(
            out / f"per_class_vs_jp2k_{name}.csv", index=False)

    body = s[s["class"] != "ALL"]
    info = {
        "source": args.per_image, "anchors_bpp": ANCHORS,
        "interpolation": "per image, piecewise linear in PSNR / MS-SSIM dB vs log(bpp)",
        "ci": "95% CI of the mean, Student t (df = n-1)",
        "quality_target_db": QUALITY_TARGET,
        "eta2_psnr_by_class": dict(zip(eta["bpp"].map("{:g}".format), eta["eta2"])),
        "hardest_easiest_at_0.5": [body.iloc[0]["class"], body.iloc[-1]["class"]],
        "gap_db_at_anchor": {f"{a:g}": float(body[f"psnr@{a:g}"].max()
                                             - body[f"psnr@{a:g}"].min())
                             for a in TABLE_ANCHORS},
        "activity_vs_psnr": rho_info,
    }
    (out / "summary.json").write_text(json.dumps(info, indent=2, default=float))

    print(to_markdown(s, act_cls is not None))
    print("Class share of PSNR variance (eta^2):")
    print(eta.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    if rho_info:
        print("Spearman(activity, PSNR@0.5) =", f"{rho_info['0.5']['spearman_rho']:.3f}")
    print("\nWrote", out)


if __name__ == "__main__":
    main()
