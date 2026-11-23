"""
Stream extra ERA5 single-level fields from the public WeatherBench2 Zarr store (1.5 deg, 6-hourly) and keep only
00 UTC of every cache day (1961-01-01 .. 2015-12-31) over 0-60N, 60-159E, north-first [41, 67] - the grid of
ctx_era5.npy. Raw chunks are decoded in memory and never written to disk. Resumable (per-chunk progress files).

Downloaded bytes are untrusted data: run with `python -I`, outputs go to --out_dir only (no code there).
Needs numpy + numcodecs (an isolated venv; the training environment is not touched).

  /root/autodl-tmp/dlenv/bin/python -I scripts/download_wb2_era5.py --out_dir /root/autodl-tmp/era5_wb2_dl \
      --vars integrated_vapor_transport,total_column_water_vapour,volumetric_soil_water_layer_1 --workers 96
"""
import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.request

import numcodecs
import numpy as np

STORE = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
         "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr")
T_CACHE = 20088              # cache days 1961-01-01 .. 2015-12-31
DAY0 = 731                   # 1961-01-01 = day 731 after 1959-01-01 (1960 is a leap year)
LON = slice(40, 107)         # 60E .. 159E  (lon index = lon / 1.5)
LAT = slice(60, 101)         # 0N .. 60N    (lat index = (lat + 90) / 1.5, ascending)


def fetch(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(min(60, 2 ** (k + 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vars", required=True)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--grid", default="eastasia", choices=["eastasia", "global"],
                    help="eastasia: 0-60N x 60-159E [41, 67]; global: 90N..90S x 0..358.5E [121, 240]")
    ap.add_argument("--hours", default="0", choices=["0", "all"],
                    help="0: 00 UTC of every day (default); all: the four 6-hourly steps 00/06/12/18 UTC of every day "
                         "-> <var>.6h.f32.npy [days, 4, lat, lon] (R15 EB1 day-window experiment)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dec = numcodecs.Blosc()
    meta = json.loads(fetch(STORE + "/.zmetadata"))["metadata"]
    t_attr = meta["time/.zattrs"]
    if t_attr.get("units") != "hours since 1959-01-01":
        raise ValueError(f"unexpected time units {t_attr}")
    tval = np.frombuffer(dec.decode(fetch(STORE + "/time/0")), dtype="<i8")
    if not (tval[:4] == [0, 6, 12, 18]).all():
        raise ValueError("time axis is not 6-hourly from 1959-01-01 00 UTC")
    lat = np.frombuffer(dec.decode(fetch(STORE + "/latitude/0")), dtype="<f8")
    lon = np.frombuffer(dec.decode(fetch(STORE + "/longitude/0")), dtype="<f8")
    if not np.allclose([lat[LAT][0], lat[LAT][-1], lon[LON][0], lon[LON][-1]], [0.0, 60.0, 60.0, 159.0], atol=1e-6):
        raise ValueError(f"grid mismatch: lat {lat[LAT][[0, -1]]}, lon {lon[LON][[0, -1]]}")

    c_first, c_last = (4 * DAY0) // 8, (4 * (DAY0 + T_CACHE - 1)) // 8
    chunks = np.arange(c_first, c_last + 1)
    for var in [v.strip() for v in a.vars.split(",") if v.strip()]:
        z = meta[f"{var}/.zarray"]
        if z["chunks"] != [8, 240, 121] or z["dtype"] != "<f4":
            raise ValueError(f"{var}: unexpected layout {z['chunks']} {z['dtype']}")
        glob_ = a.grid == "global"
        six = a.hours == "all"
        shape = ((T_CACHE, 121, 240) if glob_ else (T_CACHE, 41, 67))
        if six:
            shape = shape[:1] + (4,) + shape[1:]
        tag = (".global" if glob_ else "") + (".6h" if six else "")
        print(f"[{var}] attributes {meta.get(var + '/.zattrs')}", flush=True)
        path = os.path.join(a.out_dir, f"{var}{tag}.f32")
        out = np.lib.format.open_memmap(path + ".npy", mode="r+" if os.path.exists(path + ".npy") else "w+",
                                        dtype=np.float32, shape=shape)
        done_path = os.path.join(a.out_dir, f"{var}{tag}.done.npy")
        done = np.load(done_path) if os.path.exists(done_path) else np.zeros(len(chunks), dtype=bool)
        if not done.any():
            out[:] = np.nan
        todo = [i for i in range(len(chunks)) if not done[i]]
        print(f"[{var}] chunks {chunks[0]}..{chunks[-1]}: {len(todo)} to fetch", flush=True)

        def job(i):
            c = int(chunks[i])
            arr = np.frombuffer(dec.decode(fetch(f"{STORE}/{var}/{c}.0.0")), dtype="<f4").reshape(8, 240, 121)
            rows = []
            for k in (range(8) if six else range(0, 8, 4)):  # positions 0 and 4 of a chunk are 00 UTC
                day = (8 * c + k) // 4 - DAY0
                if 0 <= day < T_CACHE:
                    sub = arr[k] if glob_ else arr[k, LON, LAT]
                    rows.append(((day, (8 * c + k) % 4) if six else day, sub.T[::-1].copy()))   # [lat north-first, lon]
            return i, rows

        t0, n, nbytes = time.time(), 0, 0
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for fut in cf.as_completed([ex.submit(job, i) for i in todo]):
                i, rows = fut.result()
                for day, f in rows:
                    out[day] = f
                done[i] = True
                n += 1
                if n % 500 == 0 or n == len(todo):
                    out.flush()
                    np.save(done_path, done)
                    el = time.time() - t0
                    print(f"[{var}] {n}/{len(todo)} chunks, {el / 60:.1f} min, eta {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
        out.flush()
        np.save(done_path, done)
        miss = int(np.isnan(out).all(axis=(-2, -1)).reshape(T_CACHE, -1).any(axis=1).sum())   # sea-only fields keep NaN on land
        print(f"[{var}] complete: days without data {miss}; value range {np.nanmin(out):.4g} .. {np.nanmax(out):.4g}", flush=True)
        if miss:
            raise RuntimeError(f"{var}: {miss} days missing")
    grid = "90N..90S north-first x 0..358.5E, 1.5 deg" if a.grid == "global" else "0-60N north-first x 60-159E, 1.5 deg"
    grid += ", 00/06/12/18 UTC (axis 1)" if a.hours == "all" else ", 00 UTC"
    json.dump({"vars": a.vars, "store": STORE, "grid": grid, "days": T_CACHE, "day0": "1961-01-01"},
              open(os.path.join(a.out_dir, f"download_done{'_global' if a.grid == 'global' else ''}{'_6h' if a.hours == 'all' else ''}.json"), "w"))


if __name__ == "__main__":
    main()
