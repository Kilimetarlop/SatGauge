"""
Streamflow stations for a region cache (multi-region study): delineate each gauge from HydroSHEDS 15" flow directions
(outlet = cell of largest flow accumulation within radius r of the given coordinates; r chosen by the closest match to
the official area, delineation QA only), aggregate the basin onto the region's CN05.1 0.25-deg grid (cell centres on
multiples of 0.25 deg, so the 15" window is offset by half a cell), and write for each station
  <cache_dir>/basin_<st>_weights.npz   w [H, W] (basin km2 per cell / basin km2 inside the region), frac [H, W]
  <flow_root>/runoff_<st>/X_cells.dat, manifest.json, time.npy   log daily discharge (flow_lstm.py --flow_dir)
Flows are written for 1961-01-01 .. --flow_end only (default 2010-12-31: the region caches carry no data after).
Discharge below --q_floor (m3/s; a few zero or negative days in the Huai records) is floored before the log.

  python -I scripts/build_flow_stations.py --rasterio_dir <dir with rasterio> --hydrosheds ../HydroFM/external/dem/hydrosheds/hyd_as_dir_15s.zip \
      --flow_csv huaihe.csv --stations "Wangjiaba=wangjiaba:32.433:115.600:30630,..." --cache_dir regions/huaiup --flow_root out/
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys

import numpy as np

D0 = dt.date(1961, 1, 1)
STEP = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
RADII = (0.01, 0.02, 0.05, 0.08)


def cell_area_km2(lat, res_deg):
    R = 6371.0072
    h = np.deg2rad(res_deg) / 2
    return R * R * np.deg2rad(res_deg) * (np.sin(np.deg2rad(lat) + h) - np.sin(np.deg2rad(lat) - h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rasterio_dir", required=True)
    ap.add_argument("--hydrosheds", required=True)
    ap.add_argument("--flow_csv", required=True, help="Date column + one column per station (m3/s)")
    ap.add_argument("--stations", required=True, help="csvcol=name:lat:lon:official_km2, comma separated")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--flow_root", required=True)
    ap.add_argument("--margin", type=float, default=2.0, help="degrees of flow-direction window around the region")
    ap.add_argument("--flow_end", default="2010-12-31")
    ap.add_argument("--q_floor", type=float, default=1.0)
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.rasterio_dir)
    import rasterio
    from rasterio.windows import from_bounds

    lat_v = np.load(os.path.join(a.cache_dir, "lat_vals.npy")).astype(np.float64)          # north -> south
    lon_v = np.load(os.path.join(a.cache_dir, "lon_vals.npy")).astype(np.float64)
    mask = np.load(os.path.join(a.cache_dir, "mask.npy")).astype(bool)
    H, W = len(lat_v), len(lon_v)
    # window edges on CN05.1 cell edges (centre +- 0.125), extended by --margin (multiple of 0.25)
    west, east = lon_v[0] - 0.125 - a.margin, lon_v[-1] + 0.125 + a.margin
    south, north = lat_v[-1] - 0.125 - a.margin, lat_v[0] + 0.125 + a.margin
    with rasterio.open(f"zip://{os.path.abspath(a.hydrosheds)}!/hyd_as_dir_15s.tif") as ds:
        win = from_bounds(west, south, east, north, ds.transform).round_offsets().round_lengths()
        d = ds.read(1, window=win)
        tr = ds.window_transform(win)
    h, w = d.shape
    res = tr.a
    assert abs(res * 240 - 1) < 1e-9 and h % 60 == 0 and w % 60 == 0, (res, h, w)
    lon = tr.c + res * (np.arange(w) + 0.5)
    lat = tr.f - res * (np.arange(h) + 0.5)
    assert abs(tr.c - west) < 1e-6 and abs(tr.f - north) < 1e-6, (tr.c, west, tr.f, north)
    down = np.full(h * w, -1, np.int64)
    rr, cc = np.mgrid[0:h, 0:w].astype(np.int32)
    for code, (dr, dc) in STEP.items():
        m = d == code
        r2, c2 = rr[m] + dr, cc[m] + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        down[(rr[m].astype(np.int64) * w + cc[m])[ok]] = r2[ok].astype(np.int64) * w + c2[ok]
    del rr, cc
    area_row = cell_area_km2(lat, res)
    acc = np.repeat(area_row, w)
    has = down >= 0
    indeg = np.bincount(down[has], minlength=h * w)
    front = np.where((indeg == 0) & has)[0]
    while len(front):
        t = down[front]
        ok = t >= 0
        np.add.at(acc, t[ok], acc[front[ok]])
        np.subtract.at(indeg, t[ok], 1)
        cand = np.unique(t[ok])
        front = cand[(indeg[cand] == 0) & (down[cand] >= 0)]
    order = np.argsort(down[has], kind="stable")
    src, tgt = np.where(has)[0][order], down[has][order]
    st_, en_ = np.searchsorted(tgt, np.arange(h * w), side="left"), np.searchsorted(tgt, np.arange(h * w), side="right")

    def upstream(o):
        m = np.zeros(h * w, bool)
        m[o] = True
        fr = np.array([o])
        while len(fr):
            nxt = np.concatenate([src[st_[i]:en_[i]] for i in fr])
            nxt = nxt[~m[nxt]]
            m[nxt] = True
            fr = nxt
        return m

    def snap(la, lo, r):
        i = np.where(np.abs(lat - la) <= r)[0]
        j = np.where(np.abs(lon - lo) <= r)[0]
        block = acc.reshape(h, w)[np.ix_(i, j)]
        p, q = np.unravel_index(int(block.argmax()), block.shape)
        return int(i[p]), int(j[q])

    # flows
    rows = list(csv.reader(open(a.flow_csv, encoding="utf-8-sig")))
    head = [x.strip() for x in rows[0]]
    dates = [dt.datetime.strptime(r[0].split()[0], "%Y/%m/%d").date() for r in rows[1:]]
    f_end = dt.date.fromisoformat(a.flow_end)
    TF = (f_end - D0).days + 1
    report = {}
    for spec in a.stations.split(","):
        col, rest = spec.split("=")
        name, la, lo, off = rest.split(":")
        la, lo, off = float(la), float(lo), float(off)
        cand = []
        for r in RADII:
            i, j = snap(la, lo, r)
            cand.append((abs(acc[i * w + j] / off - 1), r, i, j))
        err, r, i, j = min(cand)
        m = upstream(i * w + j).reshape(h, w)
        km2 = (m * area_row[:, None]).reshape(h // 60, 60, w // 60, 60).sum((1, 3))             # per 0.25-deg cell
        clat = lat.reshape(h // 60, 60).mean(1)
        clon = lon.reshape(w // 60, 60).mean(1)
        r0 = int(np.argmin(np.abs(clat - lat_v[0])))
        c0 = int(np.argmin(np.abs(clon - lon_v[0])))
        assert np.allclose(clat[r0:r0 + H], lat_v) and np.allclose(clon[c0:c0 + W], lon_v)
        g = km2[r0:r0 + H, c0:c0 + W] * mask
        total = float(km2.sum())
        cover = float(g.sum() / total)
        wgt = g / max(g.sum(), 1e-9)
        cell_area = cell_area_km2(lat_v, 0.25)[:, None] * np.ones((1, W))
        np.savez(os.path.join(a.cache_dir, f"basin_{name}_weights.npz"), w=wgt.astype(np.float32),
                 frac=(g / cell_area).astype(np.float32))
        dist = float(np.hypot((lat[i] - la) * 111.2, (lon[j] - lo) * 111.2 * np.cos(np.deg2rad(la))))
        k = head.index(col)
        q = np.full(TF, np.nan)
        for dd, rw in zip(dates, rows[1:]):
            t = (dd - D0).days
            if 0 <= t < TF and rw[k].strip():
                q[t] = float(rw[k])
        n_floor = int((q < a.q_floor).sum())
        lq = np.log(np.maximum(q, a.q_floor)).astype(np.float32)
        fd = os.path.join(a.flow_root, f"runoff_{name}")
        os.makedirs(fd, exist_ok=True)
        lq[:, None, None].tofile(os.path.join(fd, "X_cells.dat"))
        np.save(os.path.join(fd, "time.npy"), np.array([str(D0 + dt.timedelta(days=t)) for t in range(TF)]))
        rep = {"official_km2": off, "delineated_km2": round(total, 1), "err_pct": round(100 * (total / off - 1), 2), "radius": r,
               "outlet": [float(lat[i]), float(lon[j])], "moved_km": round(dist, 2), "cover_in_region": round(cover, 4),
               "radii_err_pct": {str(c[1]): round(100 * float(c[0]), 1) for c in cand}, "days_floored": n_floor,
               "missing_days": int(np.isnan(q).sum()), "mean_q": round(float(np.nanmean(q)), 2)}
        json.dump({"name": f"runoff_{name}", "T": TF, "C": 1, "N_cells": 1, "stations": [name], "time_start": str(D0),
                   "time_end": str(f_end), "variables": ["logq_m3s"], "source": a.source, "q_floor_m3s": a.q_floor,
                   "channel_notes": {"logq_m3s": "natural log of observed daily mean discharge (m3/s)"},
                   "station_meta": {name: {"lat": la, "lon": lo, "area_km2": off, **rep}}},
                  open(os.path.join(fd, "manifest.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        report[name] = rep
        print(f"{name:10s} official {off:8.0f} delineated {total:9.0f} ({rep['err_pct']:+.1f}%) r={r} outlet ({lat[i]:.3f},{lon[j]:.3f}) "
              f"moved {dist:.1f} km; inside region {100 * cover:.1f}%; radii err% {rep['radii_err_pct']}; floored days {n_floor}; "
              f"missing {rep['missing_days']}; mean q {rep['mean_q']}", flush=True)
    json.dump(report, open(os.path.join(a.cache_dir, "flow_stations.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
