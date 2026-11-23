"""Corrected Danjiangkou grid mask on the 12x24 Hanjiang rectangle (0.25 deg): a cell belongs to the basin when at least
half of its 15-arc-s HydroSHEDS pixels lie inside the Danjiangkou catchment (HydroFM basins_hydrosheds.npz).
argv: basins_npz grid_cache_dir region_dir out_npy   (run with python -I)"""
import os
import sys

import numpy as np

bas, gc, rg, out = sys.argv[1:5]
b = np.load(bas)
dl, dn, dm = b["lat"].astype(float), b["lon"].astype(float), b["mask_danjiangkou"].astype(bool)
la_g, lo_g = np.load(os.path.join(gc, "lat_vals.npy")), np.load(os.path.join(gc, "lon_vals.npy"))
la_r, lo_r = np.load(os.path.join(rg, "lat_vals.npy")), np.load(os.path.join(rg, "lon_vals.npy"))
print("rectangles equal:", np.allclose(la_g, la_r), np.allclose(lo_g, lo_r), "lat", la_g[0], la_g[-1], "lon", lo_g[0], lo_g[-1])
m167 = np.load(os.path.join(gc, "mask.npy")).astype(bool)
land = np.load(os.path.join(rg, "mask.npy")).astype(bool)
frac = np.zeros(m167.shape)
for i, la in enumerate(la_g):
    rs = np.abs(dl - la) < 0.125
    for j, lo in enumerate(lo_g):
        cs = np.abs(dn - lo) < 0.125
        frac[i, j] = dm[np.ix_(rs, cs)].mean() if rs.any() and cs.any() else 0.0
djk = frac >= 0.5
print(f"basin pixels inside the rectangle: {dm[np.ix_(np.abs(dl - la_g.mean()) <= 1.5 + 0.125, np.abs(dn - lo_g.mean()) <= 3.0 + 0.125)].sum()} "
      f"of {dm.sum()}")
print(f"cells with share >= 0.5: {djk.sum()} (inside the 167 mask {int((djk & m167).sum())}, outside it {int((djk & ~m167).sum())}); "
      f"167-mask cells with share < 0.5: {int((m167 & ~djk).sum())}; all corrected cells on land: {bool(land[djk].all())}")
for thr in (0.3, 0.4, 0.5, 0.6):
    print(f"   share >= {thr}: {int((frac >= thr).sum())} cells")
rows = np.where(djk.any(1))[0]
print("rows used", rows.min(), rows.max(), "cols used", np.where(djk.any(0))[0].min(), np.where(djk.any(0))[0].max())
np.save(out, djk.astype(np.uint8))
np.save(out.replace(".npy", "_share.npy"), frac.astype(np.float32))
print("saved", out)
