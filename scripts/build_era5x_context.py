"""
Standardised anomalies of the extra ERA5 fields downloaded by scripts/download_wb2_era5.py, made exactly like
ctx_era5.npy (scripts/build_era5_context.py): per-point daily climatology of the TRAINING span (+-15-day circular
smoothing, Feb 29 shares Feb 28), divided by the train-span anomaly RMS; invalid points (non-finite on a training
day, or near-zero variance such as soil moisture over the sea) are 0.

Outputs in --cache_dir:
  ctx_era5x.npy          float16 [T, V, 41, 67]  (0-60N north-first, 60-159E)
  ctx_era5x_meta.json    variables, valid mask, alignment check against ctx_era5 (q850)
  ctx_era5_box10.npy     float16 [T, 7+V, 21, 33]  ctx_era5_box.npy (ctx_era5 rows 8..28, cols 14..46) + the
                         same crop of the new fields - the CNN expert's input with the extra channels
Downloaded data are untrusted: run with `python -I`; this script only reads the .npy arrays.

  python -I scripts/build_era5x_context.py --dl_dir /root/autodl-tmp/era5_wb2_dl --cache_dir <grid_cache_finetune> \
      --vars integrated_vapor_transport,total_column_water_vapour,volumetric_soil_water_layer_1
"""
import argparse
import datetime as dt
import json
import os

import numpy as np


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--vars", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--smooth_days", type=int, default=15)
    ap.add_argument("--start_date", default="1961-01-01")
    a = ap.parse_args()
    meta = np.load(os.path.join(a.cache_dir, "meta.npy"), allow_pickle=True).item()
    T = int(meta["T"])
    t_train = int(T * a.train_ratio)
    start = dt.date.fromisoformat(a.start_date)
    doy = np.array([doy_index(start + dt.timedelta(days=j)) for j in range(T)])
    names = [v.strip() for v in a.vars.split(",") if v.strip()]
    out = np.zeros((T, len(names), 41, 67), dtype=np.float16)
    valid_all = []
    for k, v in enumerate(names):
        x = np.load(os.path.join(a.dl_dir, f"{v}.f32.npy"), mmap_mode="r")
        if x.shape != (T, 41, 67):
            raise ValueError(f"{v}: shape {x.shape}, expected {(T, 41, 67)}")
        x = np.asarray(x, dtype=np.float64)
        valid = np.isfinite(x[:t_train]).all(axis=0)
        x = np.where(valid[None], x, 0.0)
        s = np.zeros((365, 41, 67)); n = np.zeros(365)
        np.add.at(s, doy[:t_train], x[:t_train]); np.add.at(n, doy[:t_train], 1.0)
        s_sm, n_sm = np.zeros_like(s), np.zeros_like(n)
        for o in range(-a.smooth_days, a.smooth_days + 1):
            s_sm += np.roll(s, -o, axis=0); n_sm += np.roll(n, -o)
        an = x - (s_sm / n_sm[:, None, None])[doy]
        sd = np.sqrt((an[:t_train] ** 2).mean(axis=0))
        valid &= sd > 1e-3 * sd[valid].max()                     # drops near-constant points (sea for soil water)
        an = np.where(valid[None], an / np.maximum(sd, 1e-12)[None], 0.0)
        out[:, k] = np.nan_to_num(an, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
        valid_all.append(valid)
        print(f"[era5x] {v}: {int(valid.sum())} valid points, train-span anomaly RMS "
              f"{np.sqrt((out[:t_train, k].astype(np.float64) ** 2).mean()):.3f}", flush=True)

    # alignment check on the training span: new moisture field vs the existing q850 anomalies (lag 0 must win)
    check = {}
    old = np.load(os.path.join(a.cache_dir, "ctx_era5_box.npy"), mmap_mode="r")   # ctx_era5[:, :, 8:29, 14:47]
    if old.shape != (T, 7, 21, 33):
        raise ValueError(f"ctx_era5_box.npy shape {old.shape}")
    if "total_column_water_vapour" in names:
        k = names.index("total_column_water_vapour")
        q = np.asarray(old[:t_train, 3], dtype=np.float32).reshape(t_train, -1)
        w = out[:t_train, k, 8:29, 14:47].astype(np.float32).reshape(t_train, -1)
        for lag in (-1, 0, 1):
            aq, aw = (q[lag:], w[:t_train - lag]) if lag >= 0 else (q[:lag], w[-lag:])
            check[f"corr_q850_tcwv_lag{lag}"] = round(float(np.corrcoef(aq.ravel(), aw.ravel())[0, 1]), 4)
        print(f"[era5x] alignment (train span): {check}", flush=True)
        if max(check, key=check.get) != "corr_q850_tcwv_lag0":
            raise RuntimeError(f"dates look shifted: {check}")

    np.save(os.path.join(a.cache_dir, "ctx_era5x.npy"), out)
    json.dump({"T": T, "train_span": t_train, "start_date": a.start_date, "vars": names, "smooth_days": a.smooth_days,
               "valid": np.stack(valid_all).astype(int).tolist(), "check": check,
               "grid": "0-60N north-first x 60-159E, 1.5 deg, 00 UTC", "source": "WeatherBench2 ERA5 (download_wb2_era5.py)"},
              open(os.path.join(a.cache_dir, "ctx_era5x_meta.json"), "w"))
    box = np.concatenate([np.asarray(old), out[:, :, 8:29, 14:47]], axis=1)
    np.save(os.path.join(a.cache_dir, "ctx_era5_box10.npy"), box.astype(np.float16))
    print(f"[era5x] ctx_era5x.npy {out.shape}; ctx_era5_box10.npy {box.shape}", flush=True)


if __name__ == "__main__":
    main()
