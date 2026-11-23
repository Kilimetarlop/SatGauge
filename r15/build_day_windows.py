"""R15 EB1: controlled day windows of ERA5 precipitation and water vapour for the leak dose-response experiment.

CN05.1 day d ends at 12 UTC of calendar day d (R_d). A forecast for start t0 is issued after day t0-1, at R_{t0-1}, and
lead 1 targets day t0 (R_{t0-1} .. R_{t0}). From the 6-hourly ERA5 steps of WeatherBench2 (1.5 deg;
total_precipitation_6hr accumulates the 6 h ending at its time stamp, total_column_water_vapour is instantaneous) a 24-h
window ending E hours after R_d is built for every day d:
  e5pr   sum of the four 6-h accumulations stamped R_d + E - 18 h, ..., R_d + E   (mm)
  e5tcwv mean of the four instantaneous values at the same stamps                  (kg m-2)
interpolated bilinearly to the cell centres. Fed to the decoder like the satellite inputs (1-day window, lag 0), the
window of day t0-1 overlaps the lead-1 target day by max(0, E) hours. E = -12 has the timing of a UTC-day product at
lag 1 (the leak-free satellite setting), E = +12 that of a UTC-day product at lag 0.

Also the lag-correlation audit of scripts/audit_modalities.py, fit span only: per-cell correlation of the deseasonalised
window series of day d with the deseasonalised CN05.1 precipitation of days d-1, d, d+1, averaged over the cells.

  python -I build_day_windows.py --cache_dir .../regions/huaihe --era5_dir /root/autodl-tmp/era5_wb2_dl \
      --offsets=-12,-6,0,6,12,18 --diag_out .../results/r15/EB1win_huaihe.json
"""
import argparse
import datetime as dt
import json
import os

import numpy as np

D0 = dt.date(1961, 1, 1)


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def deseason(Y, doy, fitmask):
    """remove a harmonic seasonal cycle per column, fitted where fitmask and finite (as audit_modalities.py)"""
    Hm = harmonics(doy)
    out = np.full_like(Y, np.nan, dtype=np.float64)
    for j in range(Y.shape[1]):
        v = fitmask & np.isfinite(Y[:, j])
        if v.sum() < 200:
            continue
        b = np.linalg.lstsq(Hm[v], Y[v, j], rcond=None)[0]
        out[:, j] = Y[:, j] - Hm @ b
    return out


def corr_cols(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    r = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        v = ok[:, j]
        if v.sum() > 100 and np.std(x[v, j]) > 0 and np.std(y[v, j]) > 0:
            r[j] = np.corrcoef(x[v, j], y[v, j])[0, 1]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--era5_dir", required=True)
    ap.add_argument("--offsets", default="-12,-6,0,6,12,18", help="window end in hours after the end of the CN05.1 day")
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--diag_out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    tp = np.load(os.path.join(a.era5_dir, "total_precipitation_6hr.6h.f32.npy"), mmap_mode="r")
    tc = np.load(os.path.join(a.era5_dir, "total_column_water_vapour.6h.f32.npy"), mmap_mode="r")
    if tp.shape != (T, 4, 41, 67) or tc.shape != (T, 4, 41, 67):
        raise ValueError(f"unexpected ERA5 shapes {tp.shape} {tc.shape}")
    # bilinear weights from the 1.5-deg grid (60N..0N north-first, 60E..159E) to the cell centres
    clat = np.broadcast_to(lat_v[:, None], (H, W)).astype(np.float64)
    clon = np.broadcast_to(lon_v[None, :], (H, W)).astype(np.float64)
    ry, rx = (60.0 - clat) / 1.5, (clon - 60.0) / 1.5
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    rs, cs = slice(r0.min(), r0.max() + 2), slice(c0.min(), c0.max() + 2)
    r0, c0 = r0 - r0.min(), c0 - c0.min()

    def to_cells(F):                                                               # [N, h, w] -> [N, H, W]
        return ((1 - wy) * (1 - wx) * F[:, r0, c0] + (1 - wy) * wx * F[:, r0, c0 + 1]
                + wy * (1 - wx) * F[:, r0 + 1, c0] + wy * wx * F[:, r0 + 1, c0 + 1])

    P = to_cells(np.asarray(tp[:, :, rs, cs], dtype=np.float64).reshape(4 * T, rs.stop - rs.start, cs.stop - cs.start))
    V = to_cells(np.asarray(tc[:, :, rs, cs], dtype=np.float64).reshape(4 * T, rs.stop - rs.start, cs.stop - cs.start))
    if not (np.isfinite(P).all() and np.isfinite(V).all()):
        raise ValueError("ERA5 steps with missing values at the cells")
    # fit-span audit inputs
    t_fit = int(T * a.fit_ratio)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    fitd = np.arange(T) < t_fit
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    pr_obs = deseason(np.asarray(X[:, 0], dtype=np.float64)[:, mask], doy, fitd)
    pr_obs[~fitd] = np.nan
    diag = {"offsets_h": [], "cells": int(mask.sum()), "fit_days": t_fit}
    for E in [int(v) for v in a.offsets.split(",")]:
        if E % 6:
            raise ValueError(f"offset {E} h is not a multiple of 6")
        end = 4 * np.arange(T) + 2 + E // 6                                       # flat 6-h index of R_d + E
        ok = (end - 3 >= 0) & (end < 4 * T)
        Wp = np.full((T, H, W), np.nan)
        Wv = np.full((T, H, W), np.nan)
        e = end[ok]
        Wp[ok] = 1000.0 * np.maximum(P[e] + P[e - 1] + P[e - 2] + P[e - 3], 0.0)
        Wv[ok] = (V[e] + V[e - 1] + V[e - 2] + V[e - 3]) / 4.0
        tag = f"e{E:+03d}"
        np.save(os.path.join(cd, f"e5pr_{tag}.npy"), Wp.astype(np.float32))
        np.save(os.path.join(cd, f"e5tcwv_{tag}.npy"), Wv.astype(np.float32))
        row = {"E": E, "overlap_h": max(0, E)}
        for nm, Wx in (("pr", np.sqrt(np.maximum(Wp, 0.0))), ("tcwv", Wv)):
            z = deseason(Wx[:, mask], doy, fitd)
            z[~fitd] = np.nan
            r = {}
            for lag in (-1, 0, 1):                                                  # window of day d vs CN05.1 day d+lag
                if lag < 0:
                    rr = corr_cols(z[-lag:], pr_obs[:lag])
                elif lag > 0:
                    rr = corr_cols(z[:-lag], pr_obs[lag:])
                else:
                    rr = corr_cols(z, pr_obs)
                r[str(lag)] = round(float(np.nanmean(rr)), 4)
            row[nm] = r
        diag["offsets_h"].append(row)
        print(f"[window] E={E:+d} h (overlap {max(0, E)} h): pr corr with day d-1/d/d+1 {row['pr']}, tcwv {row['tcwv']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.diag_out)), exist_ok=True)
    json.dump(diag, open(a.diag_out, "w"), indent=1)
    print(f"[window] saved {a.diag_out}", flush=True)


if __name__ == "__main__":
    main()
