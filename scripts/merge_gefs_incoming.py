"""
Merge an externally downloaded GEFS/R2 package (tar of out/<year>/gefs_<date>.npz, made by download_gefs_r2.py on
another machine) into the GEFS directory. Extracts with the tarfile 'data' filter into --stage, compares every date
present on both sides (arrays must agree), then copies the new dates into --gefs_dir without overwriting.

  python -I scripts/merge_gefs_incoming.py --tar part.tar --stage /root/autodl-tmp/gefs_incoming/stage \
      --gefs_dir /root/autodl-tmp/gefs_r2
"""
import argparse
import glob
import os
import shutil
import tarfile

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gefs_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.stage, exist_ok=True)
    with tarfile.open(a.tar) as tf:
        tf.extractall(a.stage, filter="data")
    inc = {os.path.basename(p): p for p in glob.glob(os.path.join(a.stage, "**", "gefs_*.npz"), recursive=True)}
    have = {os.path.basename(p): p for p in glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz"))}
    both = sorted(set(inc) & set(have))
    diffs = []
    for name in both:
        x, y = np.load(inc[name])["x"].astype(np.float32), np.load(have[name])["x"].astype(np.float32)
        ok = np.isfinite(x) & np.isfinite(y)
        diffs.append(float(np.abs(x[ok] - y[ok]).max()) if ok.any() else float("nan"))
    if both:
        d = np.array(diffs)
        print(f"[merge] {len(both)} dates on both sides: max |diff| over all = {np.nanmax(d):.4g}, "
              f"identical dates {int((d == 0).sum())}/{len(both)}", flush=True)
        if np.nanmax(d) > 0.05:
            raise SystemExit("[merge] the two sources disagree; not merging")
    new = sorted(set(inc) - set(have))
    for name in new:
        year = name[5:9]
        dst = os.path.join(a.gefs_dir, year, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(inc[name], dst)
    total = len(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    print(f"[merge] incoming {len(inc)}, already present {len(both)}, copied {len(new)}; GEFS dir now has {total} dates", flush=True)


if __name__ == "__main__":
    main()
