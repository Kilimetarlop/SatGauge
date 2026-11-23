"""Sample fields for paper B's problem-setting figure (run once; reads the local Hanjiang-rectangle cache).

For the validation start t0 = 2002-09-22 on the corrected Danjiangkou grid (144 cells): the gauge wind field of day t0-1
as the full network gives it and as sparse networks (one cell in 4, 16, 64) would give it after inverse-distance filling
(the rule of scripts/r15/make_sparse_obs.py), and the satellite soil moisture and precipitation of UTC day t0-2, the last
day that closes before the issue time.

  python -I prep_setting_sample.py <hanjiang cache dir> <mask_djk.npy> <out npz>
"""
import datetime as dt
import sys

import numpy as np

cache, mask_path, out = sys.argv[1:4]
D0 = dt.date(1961, 1, 1)
T, C, H, W = 20088, 3, 12, 24
t0 = (dt.date(2002, 9, 22) - D0).days
mask = np.load(mask_path).astype(bool)
lat = 34.25 - 0.25 * np.arange(H)
lon = 106.0 + 0.25 * np.arange(W)
X = np.memmap(f"{cache}/X_dyn.dat", mode="r", dtype=np.float32, shape=(T, C, H, W))
wind = np.where(mask, np.asarray(X[t0 - 1, 2], dtype=np.float64), np.nan)
ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
cells = np.argwhere(mask)
sparse, gauges = {}, {}
for s in (2, 4, 8):
    best = max(((a, b) for a in range(s) for b in range(s)),
               key=lambda o: int((mask & ((ii - o[0]) % s == 0) & ((jj - o[1]) % s == 0)).sum()))
    gm = mask & ((ii - best[0]) % s == 0) & ((jj - best[1]) % s == 0)
    g = np.argwhere(gm)
    la_c, lo_c, la_g, lo_g = lat[cells[:, 0]], lon[cells[:, 1]], lat[g[:, 0]], lon[g[:, 1]]
    d = np.hypot((la_c[:, None] - la_g[None]) * 111.2,
                 (lo_c[:, None] - lo_g[None]) * 111.2 * np.cos(np.deg2rad(0.5 * (la_c[:, None] + la_g[None]))))
    w = np.where(d < 1e-6, 1e12, 1.0 / np.maximum(d, 1e-6) ** 2)
    w = w / w.sum(1, keepdims=True)
    f = np.full((H, W), np.nan)
    f[cells[:, 0], cells[:, 1]] = w @ wind[g[:, 0], g[:, 1]]
    sparse[s], gauges[s] = f, gm
sm = np.where(mask, np.load(f"{cache}/sat_sm.npy", mmap_mode="r")[t0 - 2], np.nan)
pr = np.where(mask, np.load(f"{cache}/sat_pr.npy", mmap_mode="r")[t0 - 2], np.nan)
gp = np.where(mask, np.asarray(X[t0 - 2, 0], dtype=np.float64), np.nan)
np.savez_compressed(out, start=np.array(str(dt.date(2002, 9, 22))), mask=mask, lat=lat, lon=lon, wind=wind,
                    wind_s2=sparse[2], wind_s4=sparse[4], wind_s8=sparse[8], gauge_s2=gauges[2], gauge_s4=gauges[4],
                    gauge_s8=gauges[8], sat_sm=sm, sat_pr=pr, gauge_pr_tm2=gp)
print("saved", out, {s: int(gauges[s].sum()) for s in gauges}, "wind range", np.nanmin(wind), np.nanmax(wind))
