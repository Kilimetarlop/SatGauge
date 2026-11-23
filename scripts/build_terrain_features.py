"""
Static terrain and hydrography features on the forecast grid (rules and arithmetic only).

Sources (read-only, from the HydroFM project):
  - Copernicus GLO-90 DEM tiles; only tiles listed in verified.json are used
    (other files in that folder may be truncated downloads)
  - HydroSHEDS v1 15" flow directions (hyd_as_dir_15s.zip) -> D8 flow accumulation
  - Hanjiang nested basin masks (data/runoff_hanjiang/basins_hydrosheds.npz)

Outputs in --cache_dir:
  terrain_stats.npy  float32 [C, H, W] raw values per 0.25 deg cell (the model standardises)
  terrain_meta.json  channel names, coverage, sources
  dem_hr.npy         float32 [H*f, W*f] elevation (m) at 0.25/f deg for the DEM CNN branch

Licences: Copernicus DEM and HydroSHEDS must be credited as their licences require.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

Image.MAX_IMAGE_PIXELS = None
CHANNELS = [
    "elev_mean_m", "elev_std_m", "elev_p10_m", "elev_p90_m",
    "slope_mean_deg", "slope_p90_deg", "steep_frac_gt25deg", "northness", "eastness",
    "tpi_std_m", "hypsometric_integral", "dem_coverage",
    "log10_upstream_km2_max", "stream_frac_gt50km2",
    "basin_frac_shiquan", "basin_frac_ankang", "basin_frac_baihe",
    "basin_frac_danjiangkou", "basin_frac_huangzhuang",
]
BASINS = ["shiquan", "ankang", "baihe", "danjiangkou", "huangzhuang"]
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def geotiff(path):
    """Array + (lon of left edge, lat of top edge, pixel size x, pixel size y) via Pillow."""
    im = Image.open(path)
    tie, scale = im.tag_v2.get(33922), im.tag_v2.get(33550)
    arr = np.array(im)
    return arr, (float(tie[3]), float(tie[4]), float(scale[0]), float(scale[1]))


class Grid:
    def __init__(self, cache_dir):
        self.lat = np.load(os.path.join(cache_dir, "lat_vals.npy")).astype(np.float64)
        self.lon = np.load(os.path.join(cache_dir, "lon_vals.npy")).astype(np.float64)
        self.mask = np.load(os.path.join(cache_dir, "mask.npy")).astype(bool)
        self.dem_coarse = np.load(os.path.join(cache_dir, "DEM_hw.npy")).astype(np.float32)
        self.H, self.W = len(self.lat), len(self.lon)
        self.step = abs(float(self.lat[1] - self.lat[0]))
        assert self.lat[0] > self.lat[-1], "expects north-first latitude order"
        self.top = float(self.lat.max()) + self.step / 2
        self.left = float(self.lon.min()) - self.step / 2


def dem_mosaic(grid, tiles_dir, res=1 / 1200):
    """GLO-90 mosaic over the grid box at 3 arc-sec, NaN where no verified tile."""
    verified = json.load(open(os.path.join(tiles_dir, "verified.json"), encoding="utf-8"))
    n = int(round(grid.step / res))
    rows, cols = grid.H * n, grid.W * n
    mosaic = np.full((rows, cols), np.nan, dtype=np.float32)
    used = []
    for name in sorted(verified):
        m = re.search(r"N(\d+)_00_E(\d+)_00", name)
        la, lo = int(m.group(1)), int(m.group(2))
        if la + 1 <= grid.top - grid.H * grid.step or la >= grid.top or lo + 1 <= grid.left or lo >= grid.left + grid.W * grid.step:
            continue
        path = os.path.join(tiles_dir, name)
        if os.path.getsize(path) != int(verified[name]):
            continue
        arr, (x0, y0, dx, dy) = geotiff(path)
        if abs(dx - res) > 1e-9 or abs(dy - res) > 1e-9:
            raise ValueError(f"{name}: unexpected pixel size {dx}, {dy}")
        arr = arr.astype(np.float32)
        arr[arr < -1000] = np.nan
        r0 = int(round((grid.top - y0) / res))
        c0 = int(round((x0 - grid.left) / res))
        rs, cs = max(r0, 0), max(c0, 0)
        re_, ce = min(r0 + arr.shape[0], rows), min(c0 + arr.shape[1], cols)
        if rs < re_ and cs < ce:
            mosaic[rs:re_, cs:ce] = arr[rs - r0:re_ - r0, cs - c0:ce - c0]
            used.append(name)
    return mosaic, n, used


def terrain_stats(grid, mosaic, n, res):
    """Per-cell terrain statistics, processed one grid row (strip) at a time."""
    out = np.full((12, grid.H, grid.W), np.nan, dtype=np.float32)
    dy_m = res * 111320.0
    for i in range(grid.H):
        r0, r1 = i * n, (i + 1) * n
        a0, a1 = max(r0 - 6, 0), min(r1 + 6, mosaic.shape[0])
        z = mosaic[a0:a1].astype(np.float64)
        lat_rows = grid.top - (np.arange(a0, a1) + 0.5) * res
        dx_m = (res * 111320.0 * np.cos(np.deg2rad(lat_rows)))[:, None]
        g_n = -np.gradient(z, axis=0) / dy_m              # rows go south
        g_e = np.gradient(z, axis=1) / dx_m
        gmag = np.hypot(g_e, g_n)
        slope = np.degrees(np.arctan(gmag))
        with np.errstate(invalid="ignore", divide="ignore"):
            east, north = -g_e / gmag, -g_n / gmag          # direction of steepest descent
        ok = np.isfinite(z)
        zf = np.where(ok, z, 0.0)
        num, den = uniform_filter(zf, size=11, mode="nearest"), uniform_filter(ok.astype(float), size=11, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            tpi = z - num / den                               # ~1 km topographic position index
        s = slice(r0 - a0, r1 - a0)
        for j in range(grid.W):
            c = slice(j * n, (j + 1) * n)
            zz, sl, tp = z[s, c], slope[s, c], tpi[s, c]
            v = np.isfinite(zz) & np.isfinite(sl)
            cov = float(v.mean())
            out[11, i, j] = cov
            if cov < 0.3:
                continue
            zv, sv = zz[v], sl[v]
            w = sv / max(sv.sum(), 1e-9)
            ev, nv = east[s, c][v], north[s, c][v]
            fin = np.isfinite(ev) & np.isfinite(nv)
            zmin, zmax = zv.min(), zv.max()
            out[:11, i, j] = [
                zv.mean(), zv.std(), np.percentile(zv, 10), np.percentile(zv, 90),
                sv.mean(), np.percentile(sv, 90), (sv > 25).mean(),
                float((w[fin] * nv[fin]).sum()), float((w[fin] * ev[fin]).sum()),
                float(np.nanstd(tp[v])), (zv.mean() - zmin) / max(zmax - zmin, 1e-6),
            ]
    return out


def flow_accumulation(dirs, lat_rows, res):
    """D8 accumulation of cell area (km2); flow leaving the window is dropped."""
    R, C = dirs.shape
    idx = np.arange(R * C).reshape(R, C)
    down = np.full(R * C, -1, dtype=np.int64)
    for code, (dr, dc) in D8.items():
        rr, cc = np.nonzero(dirs == code)
        tr, tc = rr + dr, cc + dc
        ok = (tr >= 0) & (tr < R) & (tc >= 0) & (tc < C)
        down[idx[rr[ok], cc[ok]]] = idx[tr[ok], tc[ok]]
    area = ((res * 111.32) ** 2 * np.cos(np.deg2rad(lat_rows)))[:, None] * np.ones((1, C))
    acc = area.reshape(-1).astype(np.float64)
    indeg = np.bincount(down[down >= 0], minlength=R * C)
    frontier = np.nonzero(indeg == 0)[0]
    while frontier.size:
        d = down[frontier]
        keep = d >= 0
        src, d = frontier[keep], d[keep]
        np.add.at(acc, d, acc[src])
        np.subtract.at(indeg, d, 1)
        d = np.unique(d)
        frontier = d[indeg[d] == 0]
    return acc.reshape(R, C)


def block_reduce(a, n, fn):
    H, W = a.shape[0] // n, a.shape[1] // n
    return fn(a[:H * n, :W * n].reshape(H, n, W, n), axis=(1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="dataset/grid_cache_finetune")
    ap.add_argument("--glo90_dir", default="../HydroFM/external/dem/copernicus_glo90")
    ap.add_argument("--hydrosheds_zip", default="../HydroFM/external/dem/hydrosheds/hyd_as_dir_15s.zip")
    ap.add_argument("--basins", default="../HydroFM/data/runoff_hanjiang/basins_hydrosheds.npz")
    ap.add_argument("--hr_factor", type=int, default=10, help="dem_hr.npy resolution = 0.25 / hr_factor deg")
    ap.add_argument("--stream_km2", type=float, default=50.0)
    args = ap.parse_args()

    grid = Grid(args.cache_dir)
    res = 1 / 1200
    t0 = time.time()
    mosaic, n, used = dem_mosaic(grid, args.glo90_dir, res)
    print(f"[dem] {len(used)} verified tiles, mosaic {mosaic.shape}, coverage {np.isfinite(mosaic).mean():.3f} ({time.time() - t0:.0f}s)")

    stats = terrain_stats(grid, mosaic, n, res)
    print(f"[terrain] stats done ({time.time() - t0:.0f}s)")

    # high-res DEM for the CNN branch: block mean, gaps filled from the coarse DEM
    f = args.hr_factor
    k = n // f
    hr = block_reduce(np.where(np.isfinite(mosaic), mosaic, 0.0), k, np.sum) / np.maximum(
        block_reduce(np.isfinite(mosaic).astype(np.float32), k, np.sum), 1e-6)
    hr_cov = block_reduce(np.isfinite(mosaic).astype(np.float32), k, np.mean)
    coarse_up = np.kron(grid.dem_coarse, np.ones((f, f), dtype=np.float32))
    hr = np.where(hr_cov > 0.5, hr, coarse_up).astype(np.float32)

    # HydroSHEDS: accumulation on the window of the basin masks (15")
    b = dict(np.load(args.basins, allow_pickle=True))
    blat, blon = b["lat"].astype(np.float64), b["lon"].astype(np.float64)
    r15 = 1 / 240
    tmp = tempfile.mkdtemp(prefix="hydrosheds_")
    try:
        with zipfile.ZipFile(args.hydrosheds_zip) as z:
            tif = [m for m in z.namelist() if m.endswith(".tif")][0]
            z.extract(tif, tmp)
        dirs_all, (x0, y0, dx, dy) = geotiff(os.path.join(tmp, tif))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lon_max = x0 + dirs_all.shape[1] * dx
    win_top, win_left = float(blat[0]) + r15 / 2, float(blon[0]) - r15 / 2
    win_right = min(float(blon[-1]) + r15 / 2, lon_max)
    rr0, cc0 = int(round((y0 - win_top) / dy)), int(round((win_left - x0) / dx))
    ncols = int(round((win_right - win_left) / r15))
    dirs = dirs_all[rr0:rr0 + len(blat), cc0:cc0 + ncols].copy()
    del dirs_all
    acc = flow_accumulation(dirs, blat, r15)
    print(f"[hydro] accumulation on {dirs.shape}, max {acc.max():.0f} km2 ({time.time() - t0:.0f}s)")

    m15 = int(round(grid.step / r15))
    gr0 = int(round((win_top - grid.top) / r15))
    gc0 = int(round((grid.left - win_left) / r15))
    sl = (slice(gr0, gr0 + grid.H * m15), slice(gc0, gc0 + grid.W * m15))
    acc_box = acc[sl]
    up_max = block_reduce(np.log10(np.maximum(acc_box, 1e-3)), m15, np.max)
    stream = block_reduce((acc_box > args.stream_km2).astype(np.float32), m15, np.mean)
    basin = [block_reduce(b[f"mask_{name}"][sl].astype(np.float32), m15, np.mean) for name in BASINS]

    feats = np.concatenate([stats, up_max[None], stream[None], np.stack(basin)], axis=0).astype(np.float32)
    # cells without enough DEM coverage: elevation from the coarse DEM, the rest from valid medians
    feats[0] = np.where(np.isfinite(feats[0]), feats[0], grid.dem_coarse)
    for c in range(feats.shape[0]):
        bad = ~np.isfinite(feats[c])
        if bad.any():
            feats[c][bad] = np.nanmedian(feats[c][grid.mask]) if np.isfinite(feats[c][grid.mask]).any() else 0.0

    np.save(os.path.join(args.cache_dir, "terrain_stats.npy"), feats)
    np.save(os.path.join(args.cache_dir, "dem_hr.npy"), hr)
    valid = grid.mask
    meta = {
        "channels": CHANNELS, "shape": list(feats.shape), "dem_hr_shape": list(hr.shape),
        "dem_hr_resolution_deg": grid.step / f,
        "dem_tiles_used": used,
        "valid_cell_dem_coverage_min": round(float(feats[11][valid].min()), 3),
        "corr_elev_mean_vs_DEM_hw": round(float(np.corrcoef(feats[0][valid], grid.dem_coarse[valid])[0, 1]), 4),
        "hydrosheds_window": {"lat_top": win_top, "lon_left": win_left, "lon_right": win_right,
                              "note": "accumulation ignores area beyond the window"},
        "sources": {
            "glo90_dir": args.glo90_dir,
            "hydrosheds_zip": {"path": args.hydrosheds_zip, "sha256": sha256(args.hydrosheds_zip)},
            "basins": {"path": args.basins, "sha256": sha256(args.basins)},
            "credit": "Copernicus DEM GLO-90 (ESA); HydroSHEDS v1 (WWF/USGS)",
        },
        "summary_valid_cells": {name: [round(float(feats[c][valid].min()), 3), round(float(feats[c][valid].max()), 3)]
                                for c, name in enumerate(CHANNELS)},
    }
    with open(os.path.join(args.cache_dir, "terrain_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print("[done]", json.dumps({k: meta[k] for k in ("shape", "dem_hr_shape", "valid_cell_dem_coverage_min",
                                                      "corr_elev_mean_vs_DEM_hw")}))


if __name__ == "__main__":
    main()
