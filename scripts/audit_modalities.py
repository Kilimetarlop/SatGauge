"""
Modality audit on the fit span of a development cache (no validation or test data):
  1) time-base alignment: lag correlation of each modality with the target day (CN05.1 day = 12-12 UTC)
     - satellite precipitation (UTC day d) vs CN05.1 precipitation of days d-1, d, d+1 and the mean of d and d+1
     - satellite soil-moisture increment (UTC day d minus d-1) vs CN05.1 precipitation of days d-1, d, d+1
     - forecast model, lead 1 (initialised 00 UTC of t0-1, aggregated to CN05.1 day t0) vs the anomaly of days
       t0-1, t0, t0+1, per variable
     - reanalysis 850 hPa temperature at 00 UTC of day d (box point nearest the grid centre) vs the grid-mean
       temperature anomaly of days d-1, d, d+1
  2) redundancy: per-cell correlation of satellite precipitation with the gauge grid (aligned), and of the 30-day
     mean soil-moisture anomaly with the 30-day gauge precipitation anomaly ending the same day.
Correlations are of anomalies against a fit-span harmonic climatology, per cell, then averaged over cells.

  python -I scripts/audit_modalities.py --cache_dir data/regions/huaihe --gefs_dir /root/autodl-tmp/gefs_r2 \
      --out ../results/interp/A_huaihe.npz
"""
import argparse
import datetime as dt
import glob
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
SAT0 = (dt.date(1983, 1, 1) - D0).days


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def deseason(Y, doy, fitmask):
    """remove a harmonic seasonal cycle per column, fitted where fitmask and finite"""
    Hm = harmonics(doy)
    out = np.full_like(Y, np.nan, dtype=np.float64)
    for j in range(Y.shape[1]):
        v = fitmask & np.isfinite(Y[:, j])
        if v.sum() < 200:
            continue
        b = np.linalg.lstsq(Hm[v], Y[v, j], rcond=None)[0]
        out[:, j] = Y[:, j] - Hm @ b
    return out


def corr_cols(x, y):
    """per-column correlation over rows where both are finite -> [ncol]"""
    ok = np.isfinite(x) & np.isfinite(y)
    r = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        v = ok[:, j]
        if v.sum() > 100 and np.std(x[v, j]) > 0 and np.std(y[v, j]) > 0:
            r[j] = np.corrcoef(x[v, j], y[v, j])[0, 1]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--era5_box", default="ctx_era5_box.npy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit = int(T * a.fit_ratio)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    obs = np.asarray(X[:t_fit + 2], dtype=np.float64)[:, :, mask]                  # [t, C, n], raw units
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    span = np.arange(t_fit + 2) < t_fit
    out = {}
    lags = np.array([-1, 0, 1])
    # ---- satellite precipitation and soil moisture (UTC days)
    sp = os.path.join(cd, "sat_pr.npy")
    if os.path.exists(sp):
        S = np.load(sp)[:t_fit + 2][:, mask].astype(np.float64)
        Pg = obs[:, 0]
        win = np.arange(t_fit + 2) >= SAT0
        sA = deseason(np.sqrt(np.maximum(S, 0)), doy[:t_fit + 2], span & win)
        gA = deseason(np.sqrt(np.maximum(Pg, 0)), doy[:t_fit + 2], span & win)
        r = []
        for L in lags:
            x = sA[1:-1]
            y = gA[1 + L:len(gA) - 1 + L]
            m = (span & win)[1:-1]
            r.append(corr_cols(np.where(m[:, None], x, np.nan), y))
        both = 0.5 * (gA[1:-1] + gA[2:])                                         # CN05.1 days d and d+1
        rb = corr_cols(np.where((span & win)[1:-1][:, None], sA[1:-1], np.nan), both)
        out["satpr_lag_corr"] = np.stack(r)                                       # [3, n]
        out["satpr_corr_d_d1"] = rb
        print(f"[audit] satellite precipitation vs gauge day d-1/d/d+1: {np.round(np.nanmean(out['satpr_lag_corr'], 1), 3).tolist()}; "
              f"vs mean of days d and d+1: {np.nanmean(rb):.3f}", flush=True)
    ss = os.path.join(cd, "sat_sm.npy")
    if os.path.exists(ss):
        S = np.load(ss)[:t_fit + 2][:, mask].astype(np.float64)
        S[S > 0.8] = np.nan
        inc = np.full_like(S, np.nan)
        inc[1:] = S[1:] - S[:-1]
        Pg = np.sqrt(np.maximum(obs[:, 0], 0))
        win = np.arange(t_fit + 2) >= SAT0
        r = []
        for L in lags:
            x = inc[1:-1]
            y = Pg[1 + L:len(Pg) - 1 + L]
            m = (span & win)[1:-1]
            r.append(corr_cols(np.where(m[:, None], x, np.nan), y))
        out["satsm_inc_lag_corr"] = np.stack(r)
        print(f"[audit] soil-moisture increment vs gauge precipitation day d-1/d/d+1: "
              f"{np.round(np.nanmean(out['satsm_inc_lag_corr'], 1), 3).tolist()}", flush=True)
        # redundancy: 30-day mean soil-moisture anomaly vs 30-day gauge precipitation anomaly (same end day)
        smA = deseason(S, doy[:t_fit + 2], span & win)
        pA = deseason(obs[:, 0], doy[:t_fit + 2], span & win)

        def roll30(Z):
            ok = np.isfinite(Z)
            cs = np.concatenate([np.zeros((1, Z.shape[1])), np.cumsum(np.where(ok, Z, 0), 0)])
            cv = np.concatenate([np.zeros((1, Z.shape[1])), np.cumsum(ok, 0)])
            n = cv[30:] - cv[:-30]
            return np.where(n >= 10, (cs[30:] - cs[:-30]) / np.maximum(n, 1), np.nan)
        m = (span & win)[29:]
        out["sm30_vs_p30_corr"] = corr_cols(np.where(m[:, None], roll30(smA), np.nan), roll30(pA))
        print(f"[audit] 30-day soil moisture vs 30-day gauge precipitation anomaly: {np.nanmean(out['sm30_vs_p30_corr']):.3f}", flush=True)
    # ---- forecast model, lead 1, vs the anomaly of days t0-1, t0, t0+1
    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, g1 = [], []
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    clat = np.broadcast_to(lat_v[:, None], (H, W))[mask]
    clon = np.broadcast_to(lon_v[None, :], (H, W))[mask]
    zg0 = np.load(files[0])
    glat, glon = zg0["lat"].astype(np.float64), zg0["lon"].astype(np.float64)
    ry, rx = (glat[0] - clat) / (glat[0] - glat[1]), (clon - glon[0]) / (glon[1] - glon[0])
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    for f in files:
        zg = np.load(f)
        t = (dt.date.fromisoformat(str(zg["init"])) - D0).days + 1
        if t + 1 >= t_fit or t < 2:
            continue
        x = zg["x"][[0, 1, 2], 0].astype(np.float64)                              # precip, t2m, wspd at lead 1
        if not np.isfinite(x).all():
            continue
        x[0] = np.sqrt(np.maximum(x[0], 0))
        v = ((1 - wy) * (1 - wx) * x[..., r0, c0] + (1 - wy) * wx * x[..., r0, c0 + 1]
             + wy * (1 - wx) * x[..., r0 + 1, c0] + wy * wx * x[..., r0 + 1, c0 + 1])
        t0g.append(t)
        g1.append(v)
    t0g, g1 = np.array(t0g), np.stack(g1)                                         # [N, 3, n]
    ob = obs.copy()
    ob[:, 0] = np.sqrt(np.maximum(ob[:, 0], 0))
    oA = np.stack([deseason(ob[:, v], doy[:t_fit + 2], span) for v in range(C)], 1)   # [t, C, n]
    gr = []
    for v in range(C):
        gA = deseason(g1[:, v], doy[t0g], np.ones(len(t0g), bool))
        gr.append(np.stack([corr_cols(gA, oA[t0g + L, v]) for L in lags]))
    out["nwp_lead1_lag_corr"] = np.stack(gr)                                      # [C, 3, n]
    print(f"[audit] forecast model lead 1 vs anomaly of day t0-1/t0/t0+1 (P, T, W): "
          f"{[np.round(np.nanmean(out['nwp_lead1_lag_corr'][v], 1), 3).tolist() for v in range(C)]}", flush=True)
    # ---- reanalysis 850 hPa temperature at 00 UTC of day d vs grid-mean temperature anomaly of days d-1, d, d+1
    box = np.load(os.path.join(cd, a.era5_box), mmap_mode="r")
    hb, wb = box.shape[2], box.shape[3]
    e = np.asarray(box[:t_fit + 2, 2, hb // 2, wb // 2], dtype=np.float64)       # temperature_850 near the centre
    tm = np.nanmean(oA[:, 1], 1)
    e = e - harmonics(doy[:t_fit + 2]) @ np.linalg.lstsq(harmonics(doy[:t_fit + 2])[span], e[span], rcond=None)[0]
    er = []
    for L in lags:
        d = np.arange(400, t_fit - 1)
        er.append(np.corrcoef(e[d], tm[d + L])[0, 1])
    out["rea_t850_lag_corr"] = np.array(er)
    print(f"[audit] reanalysis T850 (00 UTC day d) vs grid-mean temperature anomaly day d-1/d/d+1: {np.round(er, 3).tolist()}", flush=True)
    out["lags"], out["mask"], out["lat"], out["lon"] = lags, mask, lat_v, lon_v
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    print(f"[audit] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
