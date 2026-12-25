#!/usr/bin/env python3
"""Compare a JPEG2000 rerun with the committed Milestone 2 reference rows."""

import argparse
import io
import subprocess
from pathlib import Path

import pandas as pd


REFERENCE_COMMIT = "b5a4391"
REFERENCE_PATH = "results/jp2k_rd/jp2k_per_image.csv"
CHECK_COLUMNS = ["path", "target_bpp", "bpp", "psnr", "msssim"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-commit", default=REFERENCE_COMMIT)
    parser.add_argument("--current", default=REFERENCE_PATH)
    args = parser.parse_args()

    reference_bytes = subprocess.check_output(
        ["git", "show", f"{args.reference_commit}:{REFERENCE_PATH}"]
    )
    reference = pd.read_csv(io.BytesIO(reference_bytes))
    current = pd.read_csv(Path(args.current))
    for name, frame in (("reference", reference), ("current", current)):
        missing = sorted(set(CHECK_COLUMNS) - set(frame.columns))
        if missing:
            raise SystemExit(f"{name} CSV is missing columns: {', '.join(missing)}")

    if len(reference) != len(current):
        raise SystemExit(
            f"Row count differs: reference={len(reference)}, current={len(current)}"
        )
    try:
        pd.testing.assert_frame_equal(
            reference[CHECK_COLUMNS], current[CHECK_COLUMNS],
            check_dtype=False, check_exact=True,
        )
    except AssertionError as exc:
        raise SystemExit(f"JPEG2000 reproducibility check failed:\n{exc}") from exc
    print(f"PASS: {len(current)} rows match exactly for {', '.join(CHECK_COLUMNS)}")
    print("Timing columns are excluded because wall-clock timings vary by run.")


if __name__ == "__main__":
    main()
