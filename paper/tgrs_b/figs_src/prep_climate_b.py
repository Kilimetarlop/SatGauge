"""Climate of China and of the eight grids for paper B Fig. 1 (fit-span years 1961-1998 only; no validation or test day).

Reads the national CN05.1 corpus of HydroFM (X_cells.dat, float32 [day, (pre mm/d, tm degC, win m/s), cell], valid
cells only) with a memory map in chunks, and writes figs_data/climate_cn05_1961_1998.npz:
  lat, lon        cell centres (0.25 deg)
  p_ann           mean annual precipitation (mm yr-1)
  t_ann, w_ann    mean temperature (degC) and wind speed (m s-1)
  grid_<key>      boolean membership of the cells of each grid (12 x 24 cells; the Danjiangkou basin grid keeps its
                  144 cells from figs_data/interp/A_djk.npz)
Run with python -I (the corpus derives from downloaded data)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CN = os.path.abspath(os.path.join(ROOT, "..", "HydroFM", "data", "cn05_national"))
OUT = os.path.join(HERE, "..", "figs_data", "climate_cn05_1961_1998.npz")
REGIONS = {"hanjiang": (34.25, 106.0), "huaihe": (34.75, 113.0), "huaiup": (33.75, 111.75), "xijiang": (25.25, 106.0),
           "loess": (37.75, 106.0), "minjiang": (31.25, 102.5), "songhua": (47.75, 124.0)}


def main():
    man = json.load(open(os.path.join(CN, "manifest.json")))
    T, C, NC = man["T"], man["C"], man["N_cells"]
    t = np.load(os.path.join(CN, "time.npy"))
    i1 = int(np.searchsorted(t, np.datetime64("1999-01-01")))        # 1961-01-01 .. 1998-12-31
    X = np.memmap(os.path.join(CN, "X_cells.dat"), dtype=np.float32, mode="r", shape=(T, C, NC))
    s = np.zeros((C, NC))
    for a in range(0, i1, 730):
        s += X[a:min(a + 730, i1)].astype(np.float64).sum(0)
    mean = s / i1
    cells = np.load(os.path.join(CN, "cells.npz"))
    lat, lon = cells["lat"].astype(float), cells["lon"].astype(float)
    out = dict(lat=lat, lon=lon, p_ann=mean[0] * 365.25, t_ann=mean[1], w_ann=mean[2], days=np.int32(i1))
    for k, (lt, ln) in REGIONS.items():
        out[f"grid_{k}"] = (lat <= lt + 1e-6) & (lat >= lt - 2.75 - 1e-6) & (lon >= ln - 1e-6) & (lon <= ln + 5.75 + 1e-6)
    a = np.load(os.path.join(HERE, "..", "figs_data", "interp", "A_djk.npz"))
    m = a["mask"].astype(bool)
    la, lo = np.asarray(a["lat"], float), np.asarray(a["lon"], float)
    keep = {(round(la[i], 3), round(lo[j], 3)) for i, j in zip(*np.where(m))}
    out["grid_djk"] = np.array([(round(y, 3), round(x, 3)) in keep for y, x in zip(lat, lon)])
    np.savez_compressed(OUT, **out)
    for k in ["djk"] + list(REGIONS):
        g = out[f"grid_{k}"]
        print(f"{k:9s} cells {g.sum():3d}  P {np.median(out['p_ann'][g]):6.0f} mm  T {np.median(out['t_ann'][g]):5.1f} C"
              f"  W {np.median(out['w_ann'][g]):4.1f} m/s")
    print("days", i1, "written: figs_data/climate_cn05_1961_1998.npz")


if __name__ == "__main__":
    sys.exit(main())
