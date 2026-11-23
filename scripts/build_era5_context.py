"""
ERA5 circulation context (WeatherBench 2, 1.5 deg, daily 00 UTC; 0-60N, 60-159E) as standardised anomalies
from the TRAINING-span daily climatology, on the day index of the grid cache (day 0 = 1961-01-01).

Timing: the 00 UTC analysis of day d is 08:00 Beijing time of day d and assimilates observations up to 09 UTC
(17:00 BJT), before the end of the CN05.1 day d; models read days of their input window only (< t0).

Input: one NetCDF-4 file per year (ERA5_WB2_1p5deg_00UTC_<year>.nc), read with h5py; downloaded data, so run
this with `python -I` and keep scripts outside the data directory.
Output in --cache_dir
  ctx_era5.npy        float16 [T, V, 41, 67]  standardised anomalies (0 where a variable is undefined, e.g. SST
                                              over land)
  ctx_era5_meta.json  variables, grid, per-variable valid mask, train span, file checksums

  python -I scripts/build_era5_context.py --cache_dir dataset/grid_cache_finetune \
      --src <raw>/ERA5_WB2_1p5deg_00UTC_1960-2015
"""

import argparse
import datetime as dt
import hashlib
import json
import os

import h5py
import numpy as np

VARS = ["geopotential_height_500", "mean_sea_level_pressure", "temperature_850", "specific_humidity_850",
        "u_component_of_wind_850", "v_component_of_wind_850", "sea_surface_temperature"]


def doy_index(date):
    d = date.timetuple().tm_yday - 1
    leap = (date.year % 4 == 0 and date.year % 100 != 0) or date.year % 400 == 0
    return d - 1 if (leap and d >= 59) else d


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="dataset/grid_cache_finetune")
    ap.add_argument("--src", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--start_date", default="1961-01-01")
    ap.add_argument("--smooth_days", type=int, default=15)
    args = ap.parse_args()

    meta = np.load(os.path.join(args.cache_dir, "meta.npy"), allow_pickle=True).item()
    T = int(meta["T"]); t_train = int(T * args.train_ratio)
    start = dt.date.fromisoformat(args.start_date)
    end = start + dt.timedelta(days=T - 1)
    ref = dt.date(1960, 1, 1)
    off = (start - ref).days                                   # ERA5 "days since 1960-01-01" -> cache day index
    F = None; got = np.zeros(T, dtype=bool); files = {}; lat = lon = None
    for year in range(start.year, end.year + 1):
        p = os.path.join(args.src, f"ERA5_WB2_1p5deg_00UTC_{year}.nc")
        files[os.path.basename(p)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
        with h5py.File(p, "r") as f:
            units = f["time"].attrs.get("units"); units = units.decode() if isinstance(units, bytes) else str(units)
            cal = f["time"].attrs.get("calendar"); cal = cal.decode() if isinstance(cal, bytes) else str(cal)
            if units != "days since 1960-01-01 00:00:00 UTC" or cal not in ("proleptic_gregorian", "standard", "gregorian"):
                raise ValueError(f"{p}: unexpected time axis {units!r} / {cal!r}")
            t = f["time"][:].astype(np.int64)
            if not np.array_equal(np.diff(t), np.ones(len(t) - 1, dtype=np.int64)):
                raise ValueError(f"{p}: time steps are not daily")
            if (ref + dt.timedelta(days=int(t[0]))).year != year:
                raise ValueError(f"{p}: first day is not in {year}")
            la, lo = f["latitude"][:].astype(np.float64), f["longitude"][:].astype(np.float64)
            if lat is None:
                lat, lon = la, lo
                F = np.full((T, len(VARS), len(lat), len(lon)), np.nan, dtype=np.float32)
            elif not (np.array_equal(la, lat) and np.array_equal(lo, lon)):
                raise ValueError(f"{p}: grid differs from the first file")
            i = t - off
            keep = (i >= 0) & (i < T)
            for k, v in enumerate(VARS):
                d = f[v]
                if d.shape != (len(t), len(lat), len(lon)):
                    raise ValueError(f"{p}: {v} has shape {d.shape}")
                F[i[keep], k] = d[:][keep].astype(np.float32)
            got[i[keep]] = True
    if not got.all():
        raise ValueError(f"{int((~got).sum())} cache days have no ERA5 field")
    if lat[0] < lat[-1]:                                       # north first, like the grids of the caches
        lat, F = lat[::-1], F[:, :, ::-1]

    # valid points per variable: finite on every training day
    valid = np.isfinite(F[:t_train]).all(axis=0)              # [V, nlat, nlon]
    doy = np.array([doy_index(start + dt.timedelta(days=j)) for j in range(T)])
    out = np.zeros(F.shape, dtype=np.float16)
    for k, v in enumerate(VARS):
        x = np.where(valid[k][None], F[:, k], 0.0).astype(np.float64)      # [T, nlat, nlon]
        s = np.zeros((365,) + x.shape[1:]); n = np.zeros(365)
        np.add.at(s, doy[:t_train], x[:t_train]); np.add.at(n, doy[:t_train], 1.0)
        s_sm, n_sm = np.zeros_like(s), np.zeros_like(n)
        for o in range(-args.smooth_days, args.smooth_days + 1):
            s_sm += np.roll(s, -o, axis=0); n_sm += np.roll(n, -o)
        a = x - (s_sm / n_sm[:, None, None])[doy]
        sd = np.sqrt((a[:t_train] ** 2).mean(axis=0))
        a = np.where(valid[k][None] & (sd[None] > 0), a / np.maximum(sd, 1e-12)[None], 0.0)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        out[:, k] = a.astype(np.float16)
        print(f"[era5] {v}: {int(valid[k].sum())} valid points, train-span anomaly RMS {np.sqrt((a[:t_train] ** 2).mean()):.3f}")
    np.save(os.path.join(args.cache_dir, "ctx_era5.npy"), out)
    info = {"T": T, "C": len(VARS), "vars": VARS, "start_date": args.start_date, "train_span": t_train,
            "smooth_days": args.smooth_days, "lat": lat.round(3).tolist(), "lon": lon.round(3).tolist(),
            "valid": valid.astype(int).tolist(), "source": os.path.abspath(args.src), "files": files,
            "note": "standardised anomalies from the train-span climatology; 00 UTC of day d = day d; inputs only"}
    with open(os.path.join(args.cache_dir, "ctx_era5_meta.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    print(f"[done] ctx_era5.npy {out.shape} float16, {out.nbytes / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
