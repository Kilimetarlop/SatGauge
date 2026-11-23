"""
Download NOAA GEFS Reforecast v2 ensemble-mean forecasts (00 UTC runs, 1-degree lat-lon, PSL anonymous FTP)
for a list of initialisation dates, and reduce them to daily fields aligned with CN05.1 days, leads 1..15.

CN05.1 day d covers 12 UTC (d-1) .. 12 UTC (d) (20-20 Beijing time). The forecast issued with observations up
to day t0-1 uses the 00 UTC run of date D = t0-1; its forecast for day D+k (lead k) covers forecast hours
[12+24(k-1), 36+24(k-1)]:
    precip        sum of the four 6-h buckets in the window (mm/day)
    t2m, u10, v10, pwat   mean of the instants 24k-6, 24k, 24k+6, 24k+12 h (18/00/06/12 UTC)
    wspd          mean over those instants of sqrt(u^2+v^2) of the ensemble-mean components
Fields are cropped to --box and saved per date as float16 npz x[C, 15, nlat, nlon] with
C = precip, t2m (degC), wspd, u10, v10, pwat; missing steps are NaN. GRIB files go to --tmp_dir and are
deleted after decoding. Downloads are untrusted data: run with an isolated interpreter (python -I) that has
pygrib, outside the download directory.

  python -I download_gefs_r2.py --dates_file gefs_dates.txt --out_dir /root/autodl-tmp/gefs_r2 \
      --tmp_dir /root/autodl-tmp/gefs_r2_tmp --workers 2
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import os
import shutil
import subprocess
import time

import numpy as np

BASE = "ftp://ftp.cdc.noaa.gov/Projects/Reforecast2"
VARS = ["apcp_sfc", "tmp_2m", "ugrd_10m", "vgrd_10m", "pwat_eatm"]
CH = ["precip", "t2m", "wspd", "u10", "v10", "pwat"]
NLEAD = 15


MEMBER = "mean"      # or sprd (ensemble spread), c00, p01..p10


def url(d, var, t190):
    s = f"{d:%Y%m%d}00"
    return f"{BASE}/{d:%Y}/{d:%Y%m}/{s}/{MEMBER}/latlon/{var}_{s}_{MEMBER}{'_t190' if t190 else ''}.grib2"


def fetch(u, path, tries=4):
    for k in range(tries):
        r = subprocess.run(["curl", "-s", "-S", "--fail", "-m", "900", "-o", path, u], capture_output=True)
        if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 100000:
            return True
        time.sleep(10 * (k + 1))
    return False


def read_grib(paths):
    """instant fields by forecast hour, accumulations by (start, end); the 0-192 h file wins on overlap."""
    import pygrib
    inst, acc = {}, {}
    for p in paths:
        g = pygrib.open(p)
        for m in g:
            if m.stepType == "accum":
                key = (int(m.startStep), int(m.endStep))
                if key not in acc:
                    acc[key] = np.asarray(m.values, dtype=np.float32)
            else:
                key = int(m.endStep)
                if key not in inst:
                    inst[key] = np.asarray(m.values, dtype=np.float32)
        g.close()
    return inst, acc


def process(d, a, rows, cols):
    out = os.path.join(a.out_dir, f"{d:%Y}", f"gefs_{d:%Y%m%d}.npz")
    if os.path.exists(out):
        return "skip"
    tmp = os.path.join(a.tmp_dir, f"{d:%Y%m%d}")
    os.makedirs(tmp, exist_ok=True)
    jobs = [(v, t) for v in VARS for t in (False, True)]
    path = lambda v, t: os.path.join(tmp, f"{v}{'_t190' if t else ''}.grib2")
    with cf.ThreadPoolExecutor(len(jobs)) as ex:
        ok = all(ex.map(lambda vt: fetch(url(d, *vt), path(*vt)), jobs))
    if not ok:
        shutil.rmtree(tmp, ignore_errors=True)
        return "fail"
    crop = lambda x: x[np.ix_(rows, cols)]
    f = {v: read_grib([path(v, False), path(v, True)]) for v in VARS}
    x = np.full((len(CH), NLEAD, len(rows), len(cols)), np.nan, np.float32)
    for k in range(1, NLEAD + 1):
        h0 = 12 + 24 * (k - 1)
        hs = [24 * k - 6, 24 * k, 24 * k + 6, 24 * k + 12]
        if "apcp_sfc" in f:
            acc = f["apcp_sfc"][1]
            bk = [(h, h + 6) for h in range(h0, h0 + 24, 6)]
            if all(b in acc for b in bk):
                x[0, k - 1] = sum(crop(acc[b]) for b in bk)
        if "tmp_2m" in f and all(h in f["tmp_2m"][0] for h in hs):
            x[1, k - 1] = np.mean([crop(f["tmp_2m"][0][h]) for h in hs], axis=0) - (273.15 if MEMBER != "sprd" else 0.0)
        if "ugrd_10m" in f and "vgrd_10m" in f:
            ui, vi = f["ugrd_10m"][0], f["vgrd_10m"][0]
            if all(h in ui and h in vi for h in hs):
                u = np.stack([crop(ui[h]) for h in hs])
                v = np.stack([crop(vi[h]) for h in hs])
                x[2, k - 1] = np.sqrt(u ** 2 + v ** 2).mean(0)
                x[3, k - 1], x[4, k - 1] = u.mean(0), v.mean(0)
        if "pwat_eatm" in f and all(h in f["pwat_eatm"][0] for h in hs):
            x[5, k - 1] = np.mean([crop(f["pwat_eatm"][0][h]) for h in hs], axis=0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out + ".tmp.npz", x=x.astype(np.float16), lat=90.0 - rows, lon=cols.astype(np.float64),
                        channels=np.array(CH), init=np.array(f"{d:%Y-%m-%d}"), member=np.array(MEMBER))
    os.replace(out + ".tmp.npz", out)
    shutil.rmtree(tmp, ignore_errors=True)
    want = [i for i, c in enumerate(CH) if c in ("precip", "t2m", "pwat") and {"precip": "apcp_sfc", "t2m": "tmp_2m", "pwat": "pwat_eatm"}[c] in VARS]
    return "ok" if np.isfinite(x[want]).all() else "ok_with_nan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates_file", required=True, help="one YYYY-MM-DD (initialisation date) per line; extra columns ignored")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_dir", required=True)
    ap.add_argument("--box", default="18,48,90,130", help="lat_min,lat_max,lon_min,lon_max in whole degrees")
    ap.add_argument("--workers", type=int, default=2, help="dates in parallel (each downloads its 10 files in parallel)")
    ap.add_argument("--member", default="mean", help="mean | sprd (ensemble spread) | c00 | p01..p10")
    ap.add_argument("--vars", default=",".join(VARS), help="subset of apcp_sfc,tmp_2m,ugrd_10m,vgrd_10m,pwat_eatm")
    a = ap.parse_args()
    global MEMBER
    MEMBER = a.member
    VARS[:] = [v for v in a.vars.split(",") if v]
    la0, la1, lo0, lo1 = [int(v) for v in a.box.split(",")]
    rows = np.arange(90 - la1, 90 - la0 + 1)            # grid rows run from 90N southwards; keep north -> south
    cols = np.arange(lo0, lo1 + 1)
    dates = []
    for line in open(a.dates_file):
        s = line.strip().split(",")[0]
        if s:
            dates.append(dt.date.fromisoformat(s))
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.tmp_dir, exist_ok=True)
    t0, n, stats = time.time(), 0, {}
    print(f"[gefs] {len(dates)} dates, box {a.box} ({len(rows)}x{len(cols)}), workers {a.workers}", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for d, r in zip(dates, ex.map(lambda d: process(d, a, rows, cols), dates)):
            n += 1
            stats[r] = stats.get(r, 0) + 1
            if r == "fail":
                with open(os.path.join(a.out_dir, "failed_dates.txt"), "a") as fh:
                    fh.write(f"{d}\n")
            if n % 20 == 0 or n == len(dates):
                el = time.time() - t0
                done = stats.get("ok", 0) + stats.get("ok_with_nan", 0)
                eta = el / max(n, 1) * (len(dates) - n) / 3600
                print(f"[gefs] {n}/{len(dates)} {stats} | {el / 60:.1f} min elapsed, ETA {eta:.1f} h", flush=True)
    print(f"[gefs] finished: {stats}", flush=True)


if __name__ == "__main__":
    main()
