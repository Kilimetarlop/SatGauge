"""
Initialisation dates (00 UTC of day t0-1) of GEFS Reforecast v2 runs needed for the grid-token dataset, in
download-priority order: validation forecast starts, test forecast starts, training-span starts every --every
days (coarse-to-fine so a partial download already covers the span evenly), then validation-span starts for the
final train+val refit. GEFS/R2 starts on 1984-12-01.

  python -I scripts/make_gefs_dates.py --cache_dir data/grid_cache_finetune --out gefs_dates.txt
"""
import argparse
import datetime as dt
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
GEFS0 = dt.date(1984, 12, 1)


def windows(T, y0, y1, L, P, step):
    cand = np.arange(max(0, y0 - L), y1 - L - P + 1, step)
    return cand[(cand + L >= y0) & (cand + L + P <= y1)] + L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--input_len", type=int, default=400)
    ap.add_argument("--pred_len", type=int, default=64)
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = int(np.load(os.path.join(a.cache_dir, "meta.npy"), allow_pickle=True).item()["T"])
    L, P = a.input_len, a.pred_len
    t_train, t_val = int(T * a.train_ratio), int(T * (a.train_ratio + a.val_ratio))
    init = lambda t0: D0 + dt.timedelta(days=int(t0) - 1)
    seen, rows = set(), []

    def add(t0s, role):
        for t in t0s:
            d = init(t)
            if d >= GEFS0 and d not in seen:
                seen.add(d)
                rows.append((d, role))

    add(windows(T, t_train, t_val, L, P, a.step), "val")
    add(windows(T, t_val, T, L, P, a.step), "test")
    first = (GEFS0 - D0).days + 1                                              # first t0 with a GEFS run at t0-1
    for lo, hi, role in ((max(first, L), t_train - P, "train"), (t_train - P + 1, t_val - P, "trainval")):
        span = np.arange(lo, hi + 1)
        coarse = a.every * 8
        # bit-reversed offsets: after 1/2/4/8 groups the span is covered every 24/12/6/3 days
        for i in range(8):
            add(span[(span - lo) % coarse == a.every * int(f"{i:03b}"[::-1], 2)], role)
    with open(a.out, "w") as f:
        for d, role in rows:
            f.write(f"{d.isoformat()},{role}\n")
    cnt = {r: sum(1 for _, x in rows if x == r) for r in ("val", "test", "train", "trainval")}
    print(f"[dates] {len(rows)} initialisation dates {cnt}; first {rows[0][0]}, train span starts "
          f"{init(max(first, L))} .. {init(t_train - P)} -> {a.out}")


if __name__ == "__main__":
    main()
