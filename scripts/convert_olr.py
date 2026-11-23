"""
Crop NOAA interpolated daily OLR (olr.day.mean.nc, 2.5 deg, UTC daily means from 1974-06-01) to the tropical
Indo-Pacific box used by build_sat_subseasonal.py (20S-30N, 40-180E) and save it as npz with the grid-cache day index
(day 0 = 1961-01-01 UTC day), so the main environment does not need h5py.
  /root/autodl-tmp/dlenv/bin/python -I scripts/convert_olr.py --src olr.day.mean.nc --out olr_trop.npz
"""
import argparse
import datetime as dt

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with h5py.File(a.src, "r") as h:
        units = h["time"].attrs["units"]
        units = units.decode() if isinstance(units, bytes) else str(units)
        assert units.startswith("hours since 1800-01-01"), units
        hours = h["time"][:].astype(np.float64)
        lat, lon = h["lat"][:].astype(np.float64), h["lon"][:].astype(np.float64)
        i_lat = np.where((lat <= 30.0) & (lat >= -20.0))[0]
        i_lon = np.where((lon >= 40.0) & (lon <= 180.0))[0]
        olr = h["olr"][:, i_lat[0]:i_lat[-1] + 1, i_lon[0]:i_lon[-1] + 1].astype(np.float32)
    days = np.round(hours / 24.0 - (dt.date(1961, 1, 1) - dt.date(1800, 1, 1)).days).astype(np.int64)
    olr[(olr < 0) | (olr > 500)] = np.nan
    np.savez_compressed(a.out, olr=olr, days=days, lat=lat[i_lat[0]:i_lat[-1] + 1], lon=lon[i_lon[0]:i_lon[-1] + 1])
    print(f"[olr] {a.out}: {olr.shape}, days {days[0]}..{days[-1]} "
          f"({dt.date(1961, 1, 1) + dt.timedelta(days=int(days[0]))} .. {dt.date(1961, 1, 1) + dt.timedelta(days=int(days[-1]))}), "
          f"missing values {float(np.isnan(olr).mean()):.4f}, gaps in time {int((np.diff(days) != 1).sum())}")


if __name__ == "__main__":
    main()
