"""
National large-scale context for the Hanjiang forecast: CN05.1 precipitation / mean temperature / wind over
China, block-averaged to a coarse grid, as standardised anomalies from the TRAINING-span daily climatology.

Source: the HydroFM corpus data/cn05_national (CN05.1 0.25 deg, 1961-01-01 .. 2022-12-31, X_cells.dat
float32 [T, 3, N_cells] with cells.npz row/col on the 163 x 283 grid). Read-only.

Output in --cache_dir
  ctx_national.npy        float16 [T, 3, Hc, Wc]  standardised anomalies, 0 where a block has no land cells;
                                                  T = the grid cache's T (same day index, start 1961-01-01)
  ctx_national_meta.json  grid, land fraction per block, train span, transforms, checks

Per block: area mean over its valid 0.25 deg cells (blocks with fewer than --min_cells cells are dropped);
precipitation is then log1p-transformed. Climatology: per block and day of year (Feb 29 -> Feb 28, same rule
as build_climatology.py), circular moving average of +-smooth_days, from days [0, train_span) only. The
anomaly is divided by its train-span standard deviation per block and channel. The model only reads days of
its input window.

  python scripts/build_national_context.py --cache_dir dataset/grid_cache_finetune \
      --src <raw>/cn05_national --block 4
"""

import argparse
import datetime as dt
import json
import os
import time

import numpy as np


def doy_index(date):
    d = date.timetuple().tm_yday - 1
    leap = (date.year % 4 == 0 and date.year % 100 != 0) or date.year % 400 == 0
    return d - 1 if (leap and d >= 59) else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="dataset/grid_cache_finetune")
    ap.add_argument("--src", required=True, help="HydroFM data/cn05_national directory")
    ap.add_argument("--block", type=int, default=4, help="block size in 0.25 deg cells (4 -> 1 deg)")
    ap.add_argument("--min_cells", type=int, default=4, help="minimum valid cells per block")
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--start_date", default="1961-01-01")
    ap.add_argument("--smooth_days", type=int, default=15)
    ap.add_argument("--chunk", type=int, default=500)
    args = ap.parse_args()

    meta = np.load(os.path.join(args.cache_dir, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train = int(T * args.train_ratio)
    man = json.load(open(os.path.join(args.src, "manifest.json"), encoding="utf-8"))
    if man["time_start"] != args.start_date:
        raise ValueError(f"corpus starts {man['time_start']}, cache starts {args.start_date}")
    Ts, Cs, N = int(man["T"]), int(man["C"]), int(man["N_cells"])
    if man["element_codes"] != ["pre", "tm", "win"] or Ts < T:
        raise ValueError(f"unexpected corpus layout: {man['element_codes']}, T={Ts}")
    cells = np.load(os.path.join(args.src, "cells.npz"), allow_pickle=False)
    grid = np.load(os.path.join(args.src, "grid.npz"), allow_pickle=False)
    row, col = cells["row"].astype(np.int64), cells["col"].astype(np.int64)
    glat, glon = grid["lat"], grid["lon"]
    X = np.memmap(os.path.join(args.src, "X_cells.dat"), mode="r", dtype=np.float32, shape=(Ts, Cs, N))

    b = args.block
    Hc, Wc = len(glat) // b, len(glon) // b
    keep = (row < Hc * b) & (col < Wc * b)
    r, c = row[keep], col[keep]
    blk = (r // b) * Wc + (c // b)                                   # block id of every kept cell
    count = np.bincount(blk, minlength=Hc * Wc).astype(np.float64)
    valid = count >= args.min_cells
    lat_c = glat[:Hc * b].reshape(Hc, b).mean(1)
    lon_c = glon[:Wc * b].reshape(Wc, b).mean(1)
    print(f"[ctx] {Hc}x{Wc} blocks of {b}x{b} cells ({lat_c[0]:.2f}..{lat_c[-1]:.2f}N, {lon_c[0]:.2f}..{lon_c[-1]:.2f}E), "
          f"{int(valid.sum())} with >= {args.min_cells} cells")

    # 1) block means [T, 3, B] (float32), precipitation log1p
    from scipy.sparse import csr_matrix
    t0 = time.time()
    B = Hc * Wc
    M = csr_matrix((1.0 / count[blk], (np.arange(len(blk)), blk)), shape=(len(blk), B))   # cell -> block mean
    F = np.zeros((T, Cs, B), dtype=np.float32)
    for a in range(0, T, args.chunk):
        z = min(T, a + args.chunk)
        x = np.asarray(X[a:z][:, :, keep], dtype=np.float64).reshape(-1, len(blk))
        F[a:z] = np.asarray(M.T.dot(x.T).T, dtype=np.float32).reshape(z - a, Cs, B)
    F[:, 0] = np.log1p(np.maximum(F[:, 0], 0.0))
    if not np.isfinite(F[:, :, valid]).all():
        raise ValueError("non-finite block means in valid blocks")
    print(f"[ctx] block means {F.shape} ({time.time() - t0:.0f}s)")

    # 2) train-span daily climatology per block, smoothed; anomaly std from the train span (in place, chunked)
    start = dt.date.fromisoformat(args.start_date)
    doy = np.array([doy_index(start + dt.timedelta(days=i)) for i in range(T)])
    s = np.zeros((365, Cs, B)); n = np.zeros(365)
    for a in range(0, t_train, args.chunk):
        z = min(t_train, a + args.chunk)
        np.add.at(s, doy[a:z], F[a:z].astype(np.float64))
        np.add.at(n, doy[a:z], 1.0)
    k = args.smooth_days
    s_sm, n_sm = np.zeros_like(s), np.zeros_like(n)
    for o in range(-k, k + 1):                     # circular moving window over day of year
        s_sm += np.roll(s, -o, axis=0); n_sm += np.roll(n, -o)
    clim = (s_sm / n_sm[:, None, None]).astype(np.float32)          # [365, 3, B]
    ss = np.zeros((Cs, B))
    for a in range(0, T, args.chunk):
        z = min(T, a + args.chunk)
        F[a:z] -= clim[doy[a:z]]
        if a < t_train:
            ss += (F[a:min(z, t_train)].astype(np.float64) ** 2).sum(0)
    sd = np.sqrt(ss / t_train)                                        # anomaly RMS over the train span
    sd = np.where(valid[None], np.maximum(sd, 1e-3), 1.0).astype(np.float32)
    out = np.zeros((T, Cs, Hc, Wc), dtype=np.float16)
    for a in range(0, T, args.chunk):
        z = min(T, a + args.chunk)
        v = F[a:z] / sd[None]
        v[:, :, ~valid] = 0.0
        out[a:z] = v.reshape(z - a, Cs, Hc, Wc).astype(np.float16)
    del F
    np.save(os.path.join(args.cache_dir, "ctx_national.npy"), out)

    # 3) checks: the Hanjiang cache cells against the corpus (same CN05.1 grid), lag-0 temperature correlation
    lat_v = np.load(os.path.join(args.cache_dir, "lat_vals.npy")).astype(np.float64)
    lon_v = np.load(os.path.join(args.cache_dir, "lon_vals.npy")).astype(np.float64)
    mask = np.load(os.path.join(args.cache_dir, "mask.npy")).astype(bool)
    Xc = np.memmap(os.path.join(args.cache_dir, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    cell_of = {(int(rr), int(cc)): i for i, (rr, cc) in enumerate(zip(row, col))}
    pairs = []
    for i in range(H):
        for j in range(W):
            if not mask[i, j]:
                continue
            gi, gj = int(np.argmin(np.abs(glat - lat_v[i]))), int(np.argmin(np.abs(glon - lon_v[j])))
            if abs(glat[gi] - lat_v[i]) < 1e-4 and abs(glon[gj] - lon_v[j]) < 1e-4 and (gi, gj) in cell_of:
                pairs.append((i, j, cell_of[(gi, gj)]))
    tsel = np.arange(0, t_train, 7)
    tm_cache = np.stack([np.asarray(Xc[tsel, 1, i, j]) for i, j, _ in pairs], 1)
    tm_corp = np.asarray(X[tsel, 1][:, [q for _, _, q in pairs]])
    check = {"matched_cells": len(pairs)}
    for lag in (-1, 0, 1):
        sel = tsel[(tsel + lag >= 0) & (tsel + lag < T)]
        a_ = np.stack([np.asarray(Xc[sel, 1, i, j]) for i, j, _ in pairs], 1)
        b_ = np.asarray(X[sel + lag, 1][:, [q for _, _, q in pairs]])
        check[f"tm_corr_lag{lag:+d}"] = round(float(np.corrcoef(a_.ravel(), b_.ravel())[0, 1]), 5)
    check["tm_mean_diff_C"] = round(float((tm_corp - tm_cache).mean()), 4)
    print(f"[check] {check}")
    if check["tm_corr_lag+0"] < max(check["tm_corr_lag-1"], check["tm_corr_lag+1"]):
        raise SystemExit("time alignment check failed")

    hj = [int(np.argmin(np.abs(lat_c - v))) for v in (lat_v.max(), lat_v.min())] + \
         [int(np.argmin(np.abs(lon_c - v))) for v in (lon_v.min(), lon_v.max())]
    info = {"T": T, "C": Cs, "Hc": Hc, "Wc": Wc, "block": b, "min_cells": args.min_cells,
            "vars": ["log1p_pre", "tm", "win"], "start_date": args.start_date, "train_span": t_train,
            "smooth_days": k, "lat": lat_c.round(4).tolist(), "lon": lon_c.round(4).tolist(),
            "land_frac": (count / (b * b)).reshape(Hc, Wc).round(4).tolist(), "valid_blocks": int(valid.sum()),
            "hanjiang_block_rows": hj[:2], "hanjiang_block_cols": hj[2:], "check": check,
            "source": os.path.abspath(args.src), "source_sha256_first_256MB": {
                k_: v_[0]["sha256_first_256MB"] for k_, v_ in man["sources"].items()},
            "note": "standardised anomalies from the train-span climatology; inputs only"}
    with open(os.path.join(args.cache_dir, "ctx_national_meta.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(f"[done] ctx_national.npy {out.shape} float16, {out.nbytes / 2**20:.0f} MB; Hanjiang blocks rows {hj[:2]} cols {hj[2:]}")


if __name__ == "__main__":
    main()
