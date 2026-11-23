"""
Satellite remote-sensing modality on a grid cache: map the cropped daily satellite products (download_satellite.py,
0.25-deg grid with centres on .125/.375, i.e. offset by half a cell from CN05.1) onto the cache's CN05.1 cells
(mean of the 4 satellite cells around each CN05.1 centre, NaN if all 4 are missing).

  cci_sm   -> sat_sm.npy [T, H, W] float32, ESA CCI soil moisture COMBINED (m3/m3); values > 0.8 are set to NaN
  persiann -> sat_pr.npy [T, H, W] float32, PERSIANN-CDR precipitation (mm/day)
Days before the first satellite year (1983-01-01) are NaN. The consumers (build_gefs_cell_expert.py --sat_files,
flow_lstm.py --sat_sm) build per-cell anomalies against a fit-span climatology and carry an availability flag.

  python -I scripts/build_sat_grid.py --sat_dir /root/autodl-tmp/sat/out_sat --cache_dirs data/grid_cache_finetune,...
"""
import argparse
import datetime as dt
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
PROD = {"cci_sm": ("sat_sm.npy", 0.8), "persiann": ("sat_pr.npy", None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sat_dir", required=True)
    ap.add_argument("--cache_dirs", required=True, help="comma list")
    ap.add_argument("--products", default="cci_sm,persiann")
    ap.add_argument("--years", default="1983-2015")
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    caches = [c for c in a.cache_dirs.split(",") if c]
    geo = {}
    for cd in caches:
        meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
        geo[cd] = (int(meta["T"]), np.load(os.path.join(cd, "lat_vals.npy")).astype(np.float64),
                   np.load(os.path.join(cd, "lon_vals.npy")).astype(np.float64))
    for prod in a.products.split(","):
        name, vmax = PROD[prod]
        out = {cd: np.full((T, len(la), len(lo)), np.nan, np.float32) for cd, (T, la, lo) in geo.items()}
        idx = {}
        for y in range(y0, y1 + 1):
            z = np.load(os.path.join(a.sat_dir, f"{prod}_{y}.npz"), allow_pickle=False)
            data = z["data"].astype(np.float32)
            if vmax is not None:
                data[data > vmax] = np.nan
            slat, slon = z["lat"].astype(np.float64), z["lon"].astype(np.float64)
            t0 = (dt.date(y, 1, 1) - D0).days
            for cd, (T, la, lo) in geo.items():
                if cd not in idx:
                    r = np.array([int(round((slat[0] - (v + 0.125)) / 0.25)) for v in la])          # sat row just north
                    c = np.array([int(round(((v - 0.125) - slon[0]) / 0.25)) for v in lo])          # sat col just west
                    assert r.min() >= 0 and r.max() + 1 < len(slat) and c.min() >= 0 and c.max() + 1 < len(slon), cd
                    assert np.allclose(slat[r] - 0.125, la) and np.allclose(slon[c] + 0.125, lo), cd
                    idx[cd] = (r, c)
                r, c = idx[cd]
                n = min(len(data), T - t0)
                if n <= 0:
                    continue
                q = np.stack([data[:n][:, r][:, :, c], data[:n][:, r + 1][:, :, c],
                              data[:n][:, r][:, :, c + 1], data[:n][:, r + 1][:, :, c + 1]])
                with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore", RuntimeWarning)
                    out[cd][t0:t0 + n] = np.nanmean(q, 0)
        for cd, arr in out.items():
            np.save(os.path.join(cd, name), arr)
            sat_days = arr[(dt.date(y0, 1, 1) - D0).days:]
            print(f"[sat] {cd}/{name}: valid share {float(np.isfinite(sat_days).mean()):.3f} (from {y0}), "
                  f"mean {float(np.nanmean(sat_days)):.3f}", flush=True)


if __name__ == "__main__":
    main()
