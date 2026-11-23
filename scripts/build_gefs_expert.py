"""
GEFS-MOS expert: frozen residual forecasts for leads 1..15 from the GEFS Reforecast v2 ensemble mean (NWP
forecast modality, scripts/download_gefs_r2.py), stacked on the current frozen terms: climatology +
multi-scale persistence + teleconnection prior (--clim_file) + ERA5-CNN expert table (--era5_table, leads 1..7).

Per (lead, variable, grid cell) ridge regression of the residual (standardised units) on
  - GEFS forecast anomalies at the cell, bilinear from 1 degree, raw and 3x3-smoothed, 6 channels
    (precip^0.5, t2m, wind speed, u10, v10, precipitable water); anomalies against a harmonic GEFS
    climatology per channel, lead and cell fitted on the fit span (seasonal and lead-dependent model bias);
  - the base forecast anomaly of the 3 variables at that lead and cell; seasonal harmonics of the target day.
Ridge strength per (lead, variable) by 5-fold CV with interleaved one-year blocks on the fit span; out-of-fold
forecasts for fit-span origins, full-fit forecasts for the others. --features gefs gives a GEFS-only MOS
(NWP reference forecast, no base terms). The fit span ends at int(T * --fit_ratio); a sample is used for
fitting only if all 15 target days lie inside it.

Outputs: --out (sparse table: t0 [N], table [N, 15, C, H, W] float16, leads, lambdas) and, with --dump_split,
forecast dumps of the validation or test windows in the run.py dump format (pred/true/mask/clim, standardised
units; leads > 15 keep the base forecast) for scripts/score_aligned_metrics.py.

  python -I scripts/build_gefs_expert.py --cache_dir data/grid_cache_finetune --fit_ratio 0.7 \
      --gefs_dir /root/autodl-tmp/gefs_r2 --out gefs_mos.npz --dump_split val --dump_out results/VAL_gefs_mos.npz
"""
import argparse
import datetime as dt
import glob
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
NLEAD = 15


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def windows(y0, y1, L, P, step):
    cand = np.arange(max(0, y0 - L), y1 - L - P + 1, step)
    return cand[(cand + L >= y0) & (cand + L + P <= y1)] + L


def smooth3(f):
    """3x3 mean over the last two axes, edges replicated."""
    p = np.pad(f, [(0, 0)] * (f.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
    return sum(p[..., i:i + f.shape[-2], j:j + f.shape[-1]] for i in range(3) for j in range(3)) / 9.0


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def ridge_batched(X, y, lam):
    """X [Nc, N, F], y [Nc, N] (both centred) -> beta [Nc, F]"""
    F = X.shape[-1]
    A = np.einsum("cnf,cng->cfg", X, X) + lam * np.eye(F)[None]
    return np.linalg.solve(A, np.einsum("cnf,cn->cf", X, y)[..., None])[..., 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--fit_ratio", type=float, default=0.7, help="0.7 = development (train span), 0.85 = final refit")
    ap.add_argument("--val_ratio", type=float, default=0.15, help="validation windows (development) span")
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3_mix.npz", help="'' to stack on the linear prior only")
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--features", choices=["full", "gefs"], default="full")
    ap.add_argument("--lams", default="0.3,3,30,300,3000,30000")
    ap.add_argument("--out", default="")
    ap.add_argument("--dump_split", choices=["", "val", "test"], default="")
    ap.add_argument("--dump_out", default="")
    ap.add_argument("--dump_base_out", default="", help="also dump the base forecast (no GEFS term)")
    ap.add_argument("--include_later", type=int, default=0,
                    help="1 = keep starts after the fit/validation span in the table (final refit: fill the test "
                         "origins from inputs only; nothing is scored)")
    a = ap.parse_args()
    cd, L, P = a.cache_dir, 400, 64
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    n = int(mask.sum())
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    clat = np.broadcast_to(lat_v[:, None], (H, W))[mask]
    clon = np.broadcast_to(lon_v[None, :], (H, W))[mask]
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X, dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"], cz["persist_b"]
    tw, tb, tp = cz["tele_w"][:, :, :, mask], cz["tele_b"][:, :, mask], cz["tele_pcs"]
    e5 = e5_fill = None
    if a.era5_table:
        z5 = np.load(os.path.join(cd, a.era5_table))
        e5, e5_fill = z5["table"], int(z5["filled_until"])

    def base_anom(t):
        """frozen-term forecast anomaly for start t: persistence + teleconnection (+ ERA5-CNN leads 1..7) [P, C, n]"""
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        if e5 is not None:
            if t > e5_fill:
                raise ValueError(f"ERA5-CNN table not filled for t0={t}")
            q = e5.shape[1]
            b[:q] += e5[t][:, :, mask].astype(np.float64)
        return b

    # ---- GEFS fields at the cells (bilinear from the 1-degree box; raw and 3x3-smoothed)
    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, raw, smo = [], [], []
    for i, f in enumerate(files):
        zg = np.load(f)
        if i == 0:
            glat, glon, chans = zg["lat"].astype(np.float64), zg["lon"].astype(np.float64), [str(c) for c in zg["channels"]]
            ry = (glat[0] - clat) / (glat[0] - glat[1])                      # rows run north -> south, 1 degree
            rx = (clon - glon[0]) / (glon[1] - glon[0])
            r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
            wy, wx = ry - r0, rx - c0
            interp = lambda fld: ((1 - wy) * (1 - wx) * fld[..., r0, c0] + (1 - wy) * wx * fld[..., r0, c0 + 1]
                                  + wy * (1 - wx) * fld[..., r0 + 1, c0] + wy * wx * fld[..., r0 + 1, c0 + 1])
        x = zg["x"].astype(np.float64)                                         # [6, 15, nlat, nlon]
        if not np.isfinite(x).all():
            continue
        x[0] = np.sqrt(np.maximum(x[0], 0.0))
        d = dt.date.fromisoformat(str(zg["init"]))
        t0g.append((d - D0).days + 1)
        raw.append(interp(x))
        smo.append(interp(smooth3(x)))
    t0g = np.array(t0g)
    order = np.argsort(t0g)
    t0g, raw, smo = t0g[order], np.stack(raw)[order], np.stack(smo)[order]   # [N, 6, 15, n]
    N = len(t0g)
    t_fit = int(T * a.fit_ratio)
    fit = (t0g + NLEAD - 1 < t_fit) & (t0g - K0 >= 0)
    keep = t0g + P <= T
    if a.dump_split != "test" and not a.include_later:   # development: never touch starts after the validation span
        keep &= t0g + P <= int(T * (a.fit_ratio + a.val_ratio))
    if e5 is not None:
        keep &= t0g <= e5_fill
    t0g, raw, smo, fit = t0g[keep], raw[keep], smo[keep], fit[keep]
    N = len(t0g)
    print(f"[gefs] {N} GEFS starts ({int(fit.sum())} in the fit span ending t={t_fit}), channels {chans}", flush=True)

    tdays = t0g[:, None] + np.arange(NLEAD)[None]                                 # [N, 15] target day index
    tdoy = doy[tdays]
    # harmonic GEFS climatology per (channel, lead, cell) on the fit span -> anomalies
    ga_raw, ga_smo = np.empty_like(raw), np.empty_like(smo)
    for k in range(NLEAD):
        Hk = harmonics(tdoy[:, k])                                                 # [N, 7]
        for src, dst in ((raw, ga_raw), (smo, ga_smo)):
            Y = src[:, :, k].reshape(N, -1)
            beta = np.linalg.lstsq(Hk[fit], Y[fit], rcond=None)[0]
            dst[:, :, k] = (Y - Hk @ beta).reshape(N, src.shape[1], n)

    # alignment check: lead-1 GEFS t2m anomaly against observed temperature anomaly on day t0-1, t0, t0+1
    ti = chans.index("t2m")
    for lag in (-1, 0, 1):
        o = A[t0g[fit] + lag, 1]
        g = ga_raw[fit, ti, 0]
        print(f"[align] corr(GEFS lead-1 t2m anomaly, obs temp anomaly day t0{lag:+d}) = "
              f"{np.corrcoef(g.ravel(), o.ravel())[0, 1]:.3f}", flush=True)

    base = np.stack([base_anom(t)[:NLEAD] for t in t0g])                          # [N, 15, C, n]
    target = A[tdays] - base                                                       # [N, 15, C, n] residual anomaly
    years = np.array([(D0 + dt.timedelta(days=int(t))).year for t in t0g])
    folds = years % 5
    lams = [float(v) for v in a.lams.split(",")]
    mos = np.zeros((N, NLEAD, C, n))
    chosen = np.zeros((NLEAD, C))
    for k in range(NLEAD):
        hk = harmonics(tdoy[:, k], 1)[:, 1:]                                       # sin, cos of the target day
        feats = [ga_raw[:, :, k], ga_smo[:, :, k]]                                 # [N, 6, n] each
        if a.features == "full":
            feats.append(base[:, k])                                               # [N, C, n]
        Fk = np.concatenate(feats + [np.repeat(hk[:, :, None], n, axis=2)], 1).transpose(2, 0, 1)   # [n, N, F]
        mu, sd = Fk[:, fit].mean(1, keepdims=True), Fk[:, fit].std(1, keepdims=True) + 1e-9
        Fk = (Fk - mu) / sd
        for v in range(C):
            y = target[:, k, v].T                                                  # [n, N]
            if a.features == "gefs":
                y = A[tdays[:, k], v].T                                            # GEFS-only MOS predicts the anomaly
            sse = []
            for lam in lams:
                e = 0.0
                for f in range(5):
                    tr, te = fit & (folds != f), fit & (folds == f)
                    ym = y[:, tr].mean(1, keepdims=True)
                    xm = Fk[:, tr].mean(1, keepdims=True)
                    b = ridge_batched(Fk[:, tr] - xm, y[:, tr] - ym, lam)
                    e += (((np.einsum("cnf,cf->cn", Fk[:, te] - xm, b) + ym) - y[:, te]) ** 2).sum()
                sse.append(e)
            lam = lams[int(np.argmin(sse))]
            chosen[k, v] = lam
            for f in range(5):                                                     # out-of-fold on the fit span
                tr, te = fit & (folds != f), fit & (folds == f)
                ym, xm = y[:, tr].mean(1, keepdims=True), Fk[:, tr].mean(1, keepdims=True)
                b = ridge_batched(Fk[:, tr] - xm, y[:, tr] - ym, lam)
                mos[te, k, v] = (np.einsum("cnf,cf->cn", Fk[:, te] - xm, b) + ym).T
            ym, xm = y[:, fit].mean(1, keepdims=True), Fk[:, fit].mean(1, keepdims=True)
            b = ridge_batched(Fk[:, fit] - xm, y[:, fit] - ym, lam)
            mos[~fit, k, v] = (np.einsum("cnf,cf->cn", Fk[:, ~fit] - xm, b) + ym).T
        msg = " ".join(f"{['P', 'T', 'W'][v]} lam {chosen[k, v]:g}" for v in range(C))
        oof = [1 - ((mos[fit, k, v] - (target[fit, k, v] if a.features == "full" else A[tdays[fit, k], v])) ** 2).sum()
               / ((target[fit, k, v] if a.features == "full" else A[tdays[fit, k], v]) ** 2).sum() for v in range(C)]
        print(f"[mos] lead {k + 1:2d}: {msg} | out-of-fold residual skill P/T/W " + "/".join(f"{x:+.3f}" for x in oof), flush=True)

    if a.out:
        tab = np.zeros((N, NLEAD, C, H, W), np.float16)
        tab[..., mask] = mos.astype(np.float16)
        np.savez_compressed(os.path.join(cd, a.out), t0=t0g, table=tab, fit=fit, lams=chosen,
                            features=np.array(a.features), leads=np.arange(1, NLEAD + 1))
        print(f"[out] {os.path.join(cd, a.out)}: table {tab.shape}, t0 {t0g.min()}..{t0g.max()}", flush=True)

    if a.dump_split:
        t_a, t_b = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))
        y0, y1 = (t_a, t_b) if a.dump_split == "val" else (t_b, T)
        ws = windows(y0, y1, L, P, 100)
        pos = {int(t): i for i, t in enumerate(t0g)}
        miss = [int(t) for t in ws if int(t) not in pos]
        if miss:
            raise ValueError(f"GEFS missing for {len(miss)} {a.dump_split} starts, e.g. {miss[:3]}")
        idx = np.array([pos[int(t)] for t in ws])

        def floor(f):
            f = f.copy()
            f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0
            return f

        CL = np.stack([clim[doy[t:t + P]] for t in ws])
        TR = np.stack([xs[t:t + P] for t in ws])
        b = np.stack([base_anom(int(t)) for t in ws])                             # [Nw, P, C, n]
        if a.features == "gefs":
            b[:] = 0.0
        pm_ = b.copy()
        pm_[:, :NLEAD] += mos[idx]

        def full(Z):
            o = np.zeros(Z.shape[:-1] + (H, W), np.float32)
            o[..., mask] = Z
            return o
        msk = np.broadcast_to(mask[None, None, None], (len(ws), P, 1, H, W)).astype(np.uint8)
        for out, arr in ((a.dump_out, pm_), (a.dump_base_out, b)):
            if out:
                np.savez_compressed(out, pred=full(floor(CL + arr)).astype(np.float16), true=full(TR), mask=msk,
                                    clim=full(CL))
                print(f"[dump] {a.dump_split} {len(ws)} windows -> {out}", flush=True)


if __name__ == "__main__":
    main()
