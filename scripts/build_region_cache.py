"""
Grid cache for another 12x24 region (0.25 deg) cut from the national CN05.1 corpus (HydroFM cn05_national: daily pre,
tm, win on 15 246 cells, 1961-2022), in the same format as dataset/grid_cache_finetune, for the multi-region study.
Only 1961-01-01 .. 2015-12-31 is written (T = 20088, the protocol of this project); the corpus years 2016-2022
(HydroFM blind test) are never read.

Writes X_dyn.dat [T, 3, H, W] float32 (physical units, NaN outside the corpus cells), mask.npy, lat_vals.npy
(north -> south), lon_vals.npy, meta.npy, dyn_norm.npz (mean/std per variable over the training span, as the original
cache), terrain_stats.npy (static cell attributes from the corpus: CN05.1 0.25-deg elevation, DEM elevation, 3 topo
channels, and 3x3-neighbourhood relief / slope proxies), and ctx_era5_box.npy (ERA5 anomaly box of 21 x 33 points at
1.5 deg around the region, same size and relative position as the Hanjiang box, cut from --era5_ctx).

  python -I scripts/build_region_cache.py --corpus ../HydroFM/data/cn05_national --lat_top 34.25 --lon_left 106.0 \
      --era5_ctx dataset/grid_cache_finetune/ctx_era5.npy --out data/region_hanjiang
"""
import argparse
import json
import os

import numpy as np

T_PROTO = 20088          # 1961-01-01 .. 2015-12-31


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--lat_top", type=float, required=True, help="latitude of the northern row (cell centre)")
    ap.add_argument("--lon_left", type=float, required=True, help="longitude of the western column (cell centre)")
    ap.add_argument("--H", type=int, default=12)
    ap.add_argument("--W", type=int, default=24)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--era5_ctx", default="", help="ctx_era5.npy [T, 7, 41, 67], 1.5 deg, 60N..0N x 60E..159E")
    ap.add_argument("--min_valid", type=float, default=0.5, help="minimum share of corpus cells in the region")
    ap.add_argument("--out", required=True)
    ap.add_argument("--era5_only", type=int, default=0, help="1 = only cut ctx_era5_box.npy into an existing region cache")
    a = ap.parse_args()
    if a.era5_only:
        lat_v, lon_v = np.load(os.path.join(a.out, "lat_vals.npy")), np.load(os.path.join(a.out, "lon_vals.npy"))
        crop_era5(a.era5_ctx, lat_v, lon_v, a.out)
        return
    man = json.load(open(os.path.join(a.corpus, "manifest.json"), encoding="utf-8"))
    TC, C, NC = int(man["T"]), int(man["C"]), int(man["N_cells"])
    cells = np.load(os.path.join(a.corpus, "cells.npz"))
    clat, clon = cells["lat"].astype(np.float64), cells["lon"].astype(np.float64)
    lat_v = a.lat_top - 0.25 * np.arange(a.H)
    lon_v = a.lon_left + 0.25 * np.arange(a.W)
    idx = np.full((a.H, a.W), -1, np.int64)
    key = {(round(la, 3), round(lo, 3)): i for i, (la, lo) in enumerate(zip(clat, clon))}
    for r, la in enumerate(lat_v):
        for c, lo in enumerate(lon_v):
            idx[r, c] = key.get((round(la, 3), round(lo, 3)), -1)
    mask = idx >= 0
    if mask.mean() < a.min_valid:
        raise ValueError(f"only {mask.mean():.0%} of the region is covered by corpus cells")
    os.makedirs(a.out, exist_ok=True)
    Xc = np.memmap(os.path.join(a.corpus, "X_cells.dat"), mode="r", dtype=np.float32, shape=(TC, C, NC))
    X = np.full((T_PROTO, C, a.H, a.W), np.nan, np.float32)
    sel = idx[mask]
    for t0 in range(0, T_PROTO, 2000):                                                 # never beyond 2015-12-31
        t1 = min(t0 + 2000, T_PROTO)
        X[t0:t1][:, :, mask] = np.asarray(Xc[t0:t1][:, :, sel])
    X.tofile(os.path.join(a.out, "X_dyn.dat"))
    t_train = int(T_PROTO * a.train_ratio)
    v = X[:t_train][:, :, mask]
    mean, std = np.nanmean(v, axis=(0, 2)), np.nanstd(v, axis=(0, 2))
    np.savez(os.path.join(a.out, "dyn_norm.npz"), mean=mean.astype(np.float32), std=std.astype(np.float32))
    np.save(os.path.join(a.out, "mask.npy"), mask.astype(np.uint8))
    np.save(os.path.join(a.out, "lat_vals.npy"), lat_v.astype(np.float32))
    np.save(os.path.join(a.out, "lon_vals.npy"), lon_v.astype(np.float32))
    np.save(os.path.join(a.out, "meta.npy"), {"T": T_PROTO, "C": C, "H": a.H, "W": a.W})

    # static attributes from the corpus (elevation sources) + neighbourhood relief
    st = []
    for name, arr in (("elev", cells["elev"]), ("dem", cells["dem"])):
        g = np.full((a.H, a.W), np.nan)
        g[mask] = arr[sel]
        st.append(g)
    for k in range(cells["topo"].shape[1]):
        g = np.full((a.H, a.W), np.nan)
        g[mask] = cells["topo"][sel, k]
        st.append(g)
    e = np.where(mask, st[0], np.nanmean(st[0]))
    p = np.pad(e, 1, mode="edge")
    nb = np.stack([p[i:i + a.H, j:j + a.W] for i in range(3) for j in range(3)])
    st += [nb.std(0), nb.max(0) - nb.min(0), np.abs(p[1:-1, 2:] - p[1:-1, :-2]) + np.abs(p[2:, 1:-1] - p[:-2, 1:-1]),
           np.broadcast_to(lat_v[:, None], (a.H, a.W)), np.broadcast_to(lon_v[None, :], (a.H, a.W))]
    np.save(os.path.join(a.out, "terrain_stats.npy"), np.stack(st).astype(np.float32))
    json.dump({"source": "HydroFM cn05_national (CN05.1 0.25 deg)", "lat_top": a.lat_top, "lon_left": a.lon_left,
               "H": a.H, "W": a.W, "valid_cells": int(mask.sum()),
               "terrain_channels": ["elev_cn05", "dem", "topo0", "topo1", "topo2", "relief_std3x3", "relief_range3x3",
                                    "slope_proxy", "lat", "lon"],
               "dyn_norm_mean": mean.tolist(), "dyn_norm_std": std.tolist()},
              open(os.path.join(a.out, "region_meta.json"), "w"), indent=1)

    if a.era5_ctx:
        crop_era5(a.era5_ctx, lat_v, lon_v, a.out)
    print(f"[region] {a.out}: {int(mask.sum())} valid cells, lat {lat_v[0]}..{lat_v[-1]}, lon {lon_v[0]}..{lon_v[-1]}; "
          f"dyn_norm mean {np.round(mean, 4).tolist()} std {np.round(std, 4).tolist()}")


def crop_era5(era5_ctx, lat_v, lon_v, out):
    if True:
        E = np.load(era5_ctx, mmap_mode="r")                                               # [T, 7, 41, 67]
        clat_c, clon_c = float(np.mean(lat_v)), float(np.mean(lon_v))
        r0 = int(round((60.0 - (clat_c + 15.0)) / 1.5))                                    # Hanjiang: rows 8..28
        c0 = int(round(((clon_c - 27.875) - 60.0) / 1.5))                                  # Hanjiang: cols 14..46
        r0, c0 = min(max(r0, 0), E.shape[2] - 21), min(max(c0, 0), E.shape[3] - 33)
        box = np.asarray(E[:T_PROTO, :, r0:r0 + 21, c0:c0 + 33], dtype=np.float32)
        np.save(os.path.join(out, "ctx_era5_box.npy"), box)
        print(f"[region] ERA5 box rows {r0}..{r0 + 20} ({60 - 1.5 * r0:.1f}..{60 - 1.5 * (r0 + 20):.1f}N), "
              f"cols {c0}..{c0 + 32} ({60 + 1.5 * c0:.1f}..{60 + 1.5 * (c0 + 32):.1f}E)")


if __name__ == "__main__":
    main()
