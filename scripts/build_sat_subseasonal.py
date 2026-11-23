"""
Subseasonal satellite term (R12): does satellite soil moisture (land memory) or satellite OLR (tropical convection, MJO)
explain the residual that the frozen prior (climatology + multi-scale persistence + teleconnection) leaves at leads
8-15, 16-30 and 31-64?

Target per start t, cell, variable and lead group g: the mean anomaly over the leads of g minus the mean prior forecast
over the same leads. Because the term is constant within a lead group, its effect on the daily MSE averaged over the
leads of g equals its effect on the squared error of the group mean, so the table below is in the same standardised
daily-MSE units as the other experiments.

Features at start t (the forecast is issued after CN05.1 day t-1 = 12 UTC; satellite days are UTC days, so the last
satellite day used is t-1-lag, lag 1 by default):
  sm   cell soil-moisture anomaly (30-day mean, fit-span harmonic climatology per cell) + availability + region mean
  olr  10 leading PCs of the 7-day-mean OLR anomaly over 20S-30N, 40-180E (PCA on the fit span)
Models per cell, variable and lead group (ridge, one penalty per variable and group chosen by 5-fold year-blocked CV on
the fit span):
  ctrl   intercept + linear time trend (absorbs warming / drift of the prior; NOT a satellite effect)
  sm     ctrl + sm features;   olr   ctrl + olr PCs;   both   ctrl + sm + olr
Scores on the validation starts (every 3 days): MSE change of each model vs the prior alone and vs ctrl, moving-block
bootstrap over starts. Validation only.

  python -I scripts/build_sat_subseasonal.py --cache_dir data/regions/loess --olr /root/autodl-tmp/sat/olr_trop.npz \
      --out results/sat/SUBS_loess.json
"""
import argparse
import datetime as dt
import json
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
GROUPS = {"d8-15": (8, 15), "d16-30": (16, 30), "d31-64": (31, 64)}          # 1-based inclusive leads
VARS = ("precip", "temp", "wind")


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def anomaly(S, fitd, Hm, min_valid=200):
    """columns of S [T, m] -> standardised anomaly against a fit-span harmonic climatology (NaN kept)"""
    Z = np.full_like(S, np.nan)
    for j in range(S.shape[1]):
        v = fitd & np.isfinite(S[:, j])
        if v.sum() < min_valid:
            continue
        r = S[:, j] - Hm @ np.linalg.lstsq(Hm[v], S[v, j], rcond=None)[0]
        Z[:, j] = r / (r[v].std() + 1e-6)
    return Z


def window_mean(Z, ends, m):
    """mean of the available values of Z over days [e-m+1, e] for each e in ends -> (mean, availability)"""
    ok = np.isfinite(Z)
    cs = np.concatenate([np.zeros((1,) + Z.shape[1:]), np.cumsum(np.where(ok, Z, 0.0), 0)])
    cv = np.concatenate([np.zeros((1,) + Z.shape[1:]), np.cumsum(ok, 0)])
    n = cv[ends + 1] - cv[ends + 1 - m]
    return np.where(n > 0, (cs[ends + 1] - cs[ends + 1 - m]) / np.maximum(n, 1), 0.0), n / m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--sat_sm", default="sat_sm.npy")
    ap.add_argument("--olr", required=True, help="olr_trop.npz from scripts/convert_olr.py")
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--olr_pcs", type=int, default=10)
    ap.add_argument("--train_step", type=int, default=2)
    ap.add_argument("--lams", default="1,10,100,1000,10000")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit, t_val = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    n = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:t_val], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy_all = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    A = xs - clim[doy_all[:t_val]]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"], cz["persist_b"]                                       # [C, P, F], [C, P]
    tw, tb, tp = cz["tele_w"][:, :, :, mask], cz["tele_b"][:, :, mask], cz["tele_pcs"]
    fitd = np.arange(T) < t_fit
    Hm = harmonics(doy_all)

    # ---- satellite predictors on the day index (day d = UTC day d)
    S = np.load(os.path.join(cd, a.sat_sm))[:, mask].astype(np.float64)               # [T, n]
    Zsm = anomaly(S, fitd, Hm)
    zo = np.load(a.olr)                                                               # scripts/convert_olr.py output
    raw, days = zo["olr"].astype(np.float64), zo["days"].astype(np.int64)            # [days, lat, lon], UTC day index
    O = np.full((T, raw.shape[1] * raw.shape[2]), np.nan)
    keep = (days >= 0) & (days < T)
    O[days[keep]] = raw[keep].reshape(keep.sum(), -1)
    Zo = anomaly(O, fitd, Hm)                                                         # [T, grid]

    # ---- starts: training (fit span, satellite era, every train_step days) and validation (every 3 days)
    t_first = max(int(np.argmax(np.isfinite(S).any(1))), int(np.argmax(np.isfinite(O).any(1)))) + 40 + a.lag
    t_first = max(t_first, 400)
    tr = np.arange(t_first, t_fit - 64 + 1, a.train_step)
    ev = np.arange(t_fit, t_val - 64 + 1, 3)
    allt = np.concatenate([tr, ev])
    ends = allt - 1 - a.lag                                                           # last satellite day used
    sm30, smav = window_mean(Zsm, ends, 30)                                           # [N, n]
    smreg = np.nanmean(np.where(smav > 0, sm30, np.nan), 1, keepdims=True)
    smreg = np.nan_to_num(smreg)
    o7, oav = window_mean(Zo, ends, 7)                                               # [N, grid]
    ftr = np.isin(allt, tr)
    mu, sd = o7[ftr].mean(0), o7[ftr].std(0) + 1e-6
    U, sv, Vt = np.linalg.svd((o7[ftr] - mu) / sd, full_matrices=False)
    pcs = ((o7 - mu) / sd) @ Vt[:a.olr_pcs].T
    pcs = pcs / (pcs[ftr].std(0) + 1e-9)
    expl = (sv[:a.olr_pcs] ** 2 / (sv ** 2).sum()).round(3).tolist()
    trend = ((allt - t_fit) / 3652.5)[:, None]                                        # decades from the end of the fit span

    # ---- targets: group-mean anomaly minus group-mean prior (prior weights averaged over the group's leads)
    res = {}
    out = {"cache": cd, "train_starts": int(len(tr)), "val_starts": int(len(ev)), "lag": a.lag,
           "first_train_start": str(D0 + dt.timedelta(days=int(tr[0]))), "olr_pc_explained": expl, "groups": {}}
    Fx = np.stack([np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0) for t in allt])   # [N, F, C, n]
    rng = np.random.default_rng(0)
    nev = len(ev)
    nb = int(np.ceil(nev / a.block))
    bidx = (rng.integers(0, nev - a.block + 1, size=(2000, nb))[:, :, None] + np.arange(a.block)[None, None]).reshape(2000, -1)[:, :nev]
    years = np.array([(D0 + dt.timedelta(days=int(t))).year for t in tr])
    folds = np.array_split(np.unique(years), 5)
    lams = [float(x) for x in a.lams.split(",")]
    for g, (k0, k1) in GROUPS.items():
        ks = np.arange(k0 - 1, k1)                                                    # 0-based lead index
        pw_g, pb_g = pw[:, ks].mean(1), pb[:, ks].mean(1)                             # [C, F], [C]
        tw_g, tb_g = tw[:, ks].mean(1), tb[:, ks].mean(1)                             # [C, K, n], [C, n]
        prior = np.einsum("tfcn,cf->tcn", Fx, pw_g) + pb_g[None, :, None] + np.einsum("tk,ckn->tcn", tp[allt], tw_g) + tb_g[None]
        obs = (csA[allt + k1] - csA[allt + k0 - 1]) / (k1 - k0 + 1)                   # [N, C, n] group-mean anomaly
        y = obs - prior                                                               # residual of the prior
        gres = {"var": {}}
        for v in range(C):
            designs = {
                "ctrl": lambda c: np.concatenate([np.ones((len(allt), 1)), trend], 1),
                "sm": lambda c: np.concatenate([np.ones((len(allt), 1)), trend, sm30[:, [c]], smav[:, [c]], smreg], 1),
                "olr": lambda c: np.concatenate([np.ones((len(allt), 1)), trend, pcs], 1),
                "both": lambda c: np.concatenate([np.ones((len(allt), 1)), trend, sm30[:, [c]], smav[:, [c]], smreg, pcs], 1),
            }
            preds, chosen = {}, {}
            for name, des in designs.items():
                Xc = [des(c) for c in range(n)]
                best = None
                for lam in (lams if name != "ctrl" else [1e-6]):
                    cv_se = 0.0
                    for fy in folds:
                        te = np.isin(years, fy)
                        trm = ~te
                        for c in range(n):
                            Xt = Xc[c][:len(tr)]
                            R = lam * np.eye(Xt.shape[1]); R[0, 0] = 0.0; R[1, 1] = 0.0          # intercept, trend unpenalised
                            beta = np.linalg.solve(Xt[trm].T @ Xt[trm] + R, Xt[trm].T @ y[:len(tr)][trm, v, c])
                            cv_se += float(((Xt[te] @ beta - y[:len(tr)][te, v, c]) ** 2).sum())
                    if best is None or cv_se < best[0]:
                        best = (cv_se, lam)
                lam = best[1]
                chosen[name] = lam
                p = np.zeros((nev, n))
                for c in range(n):
                    Xt = Xc[c][:len(tr)]
                    R = lam * np.eye(Xt.shape[1]); R[0, 0] = 0.0; R[1, 1] = 0.0
                    beta = np.linalg.solve(Xt.T @ Xt + R, Xt.T @ y[:len(tr), v, c])
                    p[:, c] = Xc[c][len(tr):] @ beta
                preds[name] = p
            ye = y[len(tr):, v]                                                       # [nev, n]
            base_se = (ye ** 2).mean(1)                                               # prior alone, per start
            vres = {"prior_mse_groupmean": round(float(base_se.mean()), 5), "lambda": chosen, "vs_prior": {}, "vs_ctrl": {}}
            se = {k: ((ye - p) ** 2).mean(1) for k, p in preds.items()}
            for k in preds:
                for ref, ref_se, key in (("prior", base_se, "vs_prior"), ("ctrl", se["ctrl"], "vs_ctrl")):
                    if k == "ctrl" and ref == "ctrl":
                        continue
                    d = se[k] - ref_se
                    bs = d[bidx].mean(1)
                    vres[key][k] = {"diff": round(float(d.mean()), 5), "ci95": [round(float(np.percentile(bs, 2.5)), 5),
                                    round(float(np.percentile(bs, 97.5)), 5)], "p_not_better": round(float((bs >= 0).mean()), 4)}
            gres["var"][VARS[v]] = vres
        # all three variables together (the project's MSE = mean of the 3 variables)
        out["groups"][g] = gres
        print(f"[{g}] " + " | ".join(f"{VARS[v]}: " + ", ".join(f"{k} {gres['var'][VARS[v]]['vs_ctrl'][k]['diff']:+.5f} (p={gres['var'][VARS[v]]['vs_ctrl'][k]['p_not_better']:.3f})"
                                                              for k in ("sm", "olr", "both")) + f"; ctrl vs prior {gres['var'][VARS[v]]['vs_prior']['ctrl']['diff']:+.5f}"
                                      for v in range(C)), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[subs] {cd}: {len(tr)} training starts from {out['first_train_start']}, {nev} validation starts; OLR PCs explain {expl}; saved {a.out}")


if __name__ == "__main__":
    main()
