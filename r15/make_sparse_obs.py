"""R15 gauge density (paper B): the observation field a sparse gauge network would deliver at forecast time.

Gauge cells are the masked cells of a regular lattice with step s (one cell in s x s; the lattice offset holding the most
masked cells is used). Every day and variable, all masked cells are filled by inverse-distance weighting (power 2) of
the gauge cells; gauge cells keep their own values. The climatology, the scored observations and the training targets
stay on the full field (X_dyn.dat); only the inputs that stand for "recent observations" read this file
(--input_dyn of build_climatology / build_teleconnection_prior / build_era5_cnn_prior / build_gefs_cell_expert /
score_dense_val). Output: float32 [T, C, H, W] in --cache_dir, NaN outside the mask.

  python -I make_sparse_obs.py --cache_dir .../regions/huaihe --step 4 --out r15/X_obs_s4.dat
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    lat = np.load(os.path.join(cd, "lat_vals.npy")).astype(np.float64)
    lon = np.load(os.path.join(cd, "lon_vals.npy")).astype(np.float64)
    s = a.step
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    best = max(((oi, oj) for oi in range(s) for oj in range(s)),
               key=lambda o: int((mask & ((ii - o[0]) % s == 0) & ((jj - o[1]) % s == 0)).sum()))
    gmask = mask & ((ii - best[0]) % s == 0) & ((jj - best[1]) % s == 0)
    cells = np.argwhere(mask)
    gauges = np.argwhere(gmask)
    la_c, lo_c = lat[cells[:, 0]], lon[cells[:, 1]]
    la_g, lo_g = lat[gauges[:, 0]], lon[gauges[:, 1]]
    dy = (la_c[:, None] - la_g[None]) * 111.2
    dx = (lo_c[:, None] - lo_g[None]) * 111.2 * np.cos(np.deg2rad(0.5 * (la_c[:, None] + la_g[None])))
    d = np.hypot(dx, dy)
    w = np.where(d < 1e-6, 1e12, 1.0 / np.maximum(d, 1e-6) ** 2)
    w = w / w.sum(1, keepdims=True)                                                # [ncell, ngauge]
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    out_path = os.path.join(cd, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Y = np.full((T, C, H, W), np.nan, dtype=np.float32)
    gi, gj = gauges[:, 0], gauges[:, 1]
    ci, cj = cells[:, 0], cells[:, 1]
    for t0 in range(0, T, 2000):
        t1 = min(T, t0 + 2000)
        xg = np.asarray(X[t0:t1][:, :, gi, gj], dtype=np.float64)                 # [t, C, ngauge]
        Y[t0:t1, :, ci, cj] = np.einsum("tcg,ng->tcn", xg, w).astype(np.float32)
    Y.tofile(out_path)                                                             # raw layout, as X_dyn.dat
    area = 0.25 * 111.2 * 0.25 * 111.2 * np.cos(np.deg2rad(lat.mean()))
    info = {"step": s, "offset": [int(best[0]), int(best[1])], "gauges": int(gmask.sum()), "cells": int(mask.sum()),
            "km2_per_gauge": round(float(mask.sum() * area / gmask.sum()), 0),
            "mean_distance_to_nearest_gauge_km": round(float(np.sort(d, 1)[:, 0].mean()), 1)}
    json.dump(info, open(out_path + ".json", "w"), indent=1)
    print(f"[sparse] {out_path}: {info}", flush=True)


if __name__ == "__main__":
    main()
