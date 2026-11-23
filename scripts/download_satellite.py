"""
Download satellite remote-sensing products and crop them to the China box (15-55N, 70-140E, native 0.25-deg grid), one
npz per product and year (float16, NaN = missing), for the satellite modality of the multimodal model.

  cci_sm    ESA CCI Soil Moisture COMBINED v09.2 (passive + active microwave), daily, 0.25 deg     (CEDA, no login)
  persiann  PERSIANN-CDR v01r01 daily precipitation, 0.25 deg (IR + neural network, GPCP-adjusted) (NOAA NCEI)
  olr       NOAA interpolated daily OLR, 2.5 deg, global (satellite AVHRR)                         (NOAA PSL, one file)
  snow      NOAA CDR Northern Hemisphere snow cover extent, weekly, 88 km                          (NOAA NCEI, one file)

Daily products are downloaded day by day into --tmp_dir, cropped, and the raw file is deleted. A year is written only
when complete; rerunning the same command skips finished years and retries failed days (listed in failed_<product>.txt).

  python -I download_satellite.py --products cci_sm,persiann,olr,snow --years 1983-2015 --out_dir out_sat --tmp_dir tmp --workers 4
Requirements: python3, numpy, h5py.
"""
import argparse
import datetime as dt
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

LAT0, LAT1, LON0, LON1 = 15.0, 55.0, 70.0, 140.0
URL = {
    "cci_sm": "https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/COMBINED/v09.2/{y}/"
              "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{ymd}000000-fv09.2.nc",
    "persiann": "https://www.ncei.noaa.gov/data/precipitation-persiann/access/{y}/PERSIANN-CDR_v01r01_{ymd}_c20140523.nc",
}
SINGLE = {
    "olr": "https://downloads.psl.noaa.gov/Datasets/interp_OLR/olr.day.mean.nc",
    "snow": "https://www.ncei.noaa.gov/data/snow-cover-extent/access/nhsce_v01r01_19661004_20261102.nc",
}


def fetch(url, path, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3 research-download"})
            with urllib.request.urlopen(req, timeout=180) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(path + ".part", path)
            return True
        except Exception as e:                                                           # noqa: BLE001
            last = e
            time.sleep(min(60, 5 * 2 ** k))
    print(f"  failed {url}: {last}", flush=True)
    return False


def crop(product, path):
    with h5py.File(path, "r") as h:
        lat, lon = h["lat"][:].astype(np.float64), h["lon"][:].astype(np.float64)
        if product == "cci_sm":
            v = h["sm"][0].astype(np.float32)                                            # [lat, lon], lat N->S
        else:
            v = h["precipitation"][0].astype(np.float32).T                               # stored [lon, lat]
    lon = np.where(lon > 180, lon - 360, lon)
    i = np.where((lat >= LAT0) & (lat <= LAT1))[0]
    j = np.where((lon >= LON0) & (lon <= LON1))[0]
    out = v[np.ix_(i, j)]
    out[(out < 0) | ~np.isfinite(out)] = np.nan                                          # fill -9999 / -1
    return out.astype(np.float16), lat[i], lon[j]


def one_day(product, d, tmp):
    ymd = d.strftime("%Y%m%d")
    p = os.path.join(tmp, f"{product}_{ymd}.nc")
    if not fetch(URL[product].format(y=d.year, ymd=ymd), p):
        return d, None
    try:
        res = crop(product, p)
    except Exception as e:                                                               # noqa: BLE001
        print(f"  unreadable {p}: {e}", flush=True)
        res = None
    os.remove(p)
    return d, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", default="cci_sm,persiann,olr,snow")
    ap.add_argument("--years", default="1983-2015")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.tmp_dir, exist_ok=True)
    y0, y1 = (int(x) for x in a.years.split("-"))
    for product in a.products.split(","):
        if product in SINGLE:
            p = os.path.join(a.out_dir, os.path.basename(SINGLE[product]))
            if os.path.exists(p):
                print(f"[{product}] exists {p}", flush=True)
            elif fetch(SINGLE[product], p):
                print(f"[{product}] saved {p} ({os.path.getsize(p) / 1e6:.0f} MB)", flush=True)
            continue
        failed = []
        for y in range(y0, y1 + 1):
            out = os.path.join(a.out_dir, f"{product}_{y}.npz")
            if os.path.exists(out):
                print(f"[{product}] {y} done, skipped", flush=True)
                continue
            days = [dt.date(y, 1, 1) + dt.timedelta(days=k) for k in range((dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days)]
            t = time.time()
            with ThreadPoolExecutor(a.workers) as ex:
                res = dict(ex.map(lambda d: one_day(product, d, a.tmp_dir), days))
            ok = {d: r for d, r in res.items() if r is not None}
            miss = [d for d in days if d not in ok]
            if not ok:
                failed += [str(d) for d in days]
                print(f"[{product}] {y}: nothing downloaded", flush=True)
                continue
            _, lat, lon = next(iter(ok.values()))
            data = np.full((len(days), len(lat), len(lon)), np.nan, np.float16)
            for k, d in enumerate(days):
                if d in ok:
                    data[k] = ok[d][0]
            if miss and len(miss) > 5:                                                   # transient errors: retry later
                failed += [str(d) for d in miss]
                print(f"[{product}] {y}: {len(miss)} days failed, year not written (rerun to retry)", flush=True)
                continue
            np.savez_compressed(out, data=data, lat=lat.astype(np.float32), lon=lon.astype(np.float32),
                                dates=np.array([str(d) for d in days]), missing=np.array([str(d) for d in miss]),
                                source=np.array(URL[product]))
            print(f"[{product}] {y}: {len(ok)}/{len(days)} days, {data.shape}, {time.time() - t:.0f}s -> {out}", flush=True)
        with open(os.path.join(a.out_dir, f"failed_{product}.txt"), "w") as f:
            f.write("\n".join(failed))


if __name__ == "__main__":
    main()
