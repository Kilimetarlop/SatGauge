"""
Exact additive decomposition of lead-stacked residual fusion (LSRF) forecasts on the validation starts of a
development cache. Every forecast anomaly is the sum persistence + teleconnection + reanalysis term + forecast
decoder, so the share of each modality is read from the model itself, without a post hoc attribution method.

Outputs (npz):
  cum_mse   [6, 15, C]   MSE of climatology, + persistence, + teleconnection, + reanalysis term, + forecast decoder
                         (stack order), and the final forecast with the precipitation floor of score_dense_val.py
  term_ms   [4, 15, C]   mean square (amplitude) of each term
  sat_*     correlation of the satellite features used in R11 (lag 1) with the observed anomaly and with the final
            residual, by lead and variable (--sat), i.e. the information a satellite modality could still add
  case_*    per case start: maps of the observation, the climatology, and every term for leads 1..7 [7, C, H, W]

  python -I scripts/interp_decompose.py --cache_dir data/regions/huaihe --era5_table era5cnn_tele3.npz \
      --table simple_terrain.npz --sat sat_sm.npy,sat_pr.npy --cases 2007-06-29,2007-07-07 --out ../results/interp/D_huaihe.npz
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_gefs_cell_expert import sat_anomaly, sat_features   # noqa: E402

D0 = dt.date(1961, 1, 1)
Q = 15


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3.npz")
    ap.add_argument("--table", default="simple_terrain.npz", help="LSRF forecast-decoder table")
    ap.add_argument("--sat", default="", help="comma list of satellite grids in cache_dir (sat_sm.npy, sat_pr.npy)")
    ap.add_argument("--sat_lag", type=int, default=1)
    ap.add_argument("--cases", default="", help="comma list of start dates (nearest valid start on or before each)")
    ap.add_argument("--auto_case", type=int, default=1, help="1 = also the wettest validation start (leads 1-3)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train, t_val = int(T * a.train_ratio), int(T * (a.train_ratio + a.val_ratio))
    lo, hi = t_train, t_val
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    raw = np.asarray(X[:hi], dtype=np.float64)
    xs = np.nan_to_num(((raw - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(hi)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :Q], cz["persist_b"][:, :Q]
    tw, tb, tp = cz["tele_w"][:, :Q][:, :, :, mask], cz["tele_b"][:, :Q][:, :, mask], cz["tele_pcs"]
    z5 = np.load(os.path.join(cd, a.era5_table))
    e5, e5_fill = z5["table"], int(z5["filled_until"])
    zt = np.load(os.path.join(cd, a.table))
    pos = {int(t): i for i, t in enumerate(zt["t0"])}
    tab = zt["table"]
    t0s = np.array(sorted(t for t in pos if t >= lo and t + Q <= hi and t <= e5_fill))
    N = len(t0s)
    print(f"[decompose] {N} validation starts {D0 + dt.timedelta(days=int(t0s[0]))} .. {D0 + dt.timedelta(days=int(t0s[-1]))}", flush=True)

    def terms(t):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        per = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None]
        tel = np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        rea = np.zeros_like(per)
        rea[:e5.shape[1]] = e5[t][:, :, mask].astype(np.float64)
        dec = tab[pos[t]][:, :, mask].astype(np.float64)
        return np.stack([per, tel, rea, dec])                                     # [4, Q, C, n]

    TM = np.stack([terms(int(t)) for t in t0s])                                   # [N, 4, Q, C, n]
    tday = t0s[:, None] + np.arange(Q)[None]
    Ya = A[tday]                                                                  # [N, Q, C, n]
    CL = clim[doy[tday]]
    cum = [np.zeros_like(Ya)]
    for j in range(4):
        cum.append(cum[-1] + TM[:, j])
    fin = CL + cum[-1]
    fin[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (fin[:, :, 0] - floor0)) / 10.0
    cum.append(fin - CL)
    cum_mse = np.stack([((Ya - s) ** 2).mean(axis=(0, 3)) for s in cum])          # [6, Q, C]
    term_ms = (TM ** 2).mean(axis=(0, 4))                                         # [4, Q, C]
    drop_mse = np.stack([((Ya - (cum[4] - TM[:, j])) ** 2).mean(axis=(0, 3)) for j in range(4)])   # remove one term, [4, Q, C]
    drop_obs = ((Ya - (TM[:, 2] + TM[:, 3])) ** 2).mean(axis=(0, 3))             # remove the observation term (both parts)
    out = dict(cum_mse=cum_mse, term_ms=term_ms, drop_mse=drop_mse, drop_obs=drop_obs,
               labels=np.array(["climatology", "+persistence", "+teleconnection",
                                                                   "+reanalysis", "+forecast decoder", "final (floored)"]),
               starts=np.int64(N), first=np.array(str(D0 + dt.timedelta(days=int(t0s[0])))),
               last=np.array(str(D0 + dt.timedelta(days=int(t0s[-1])))))
    for j, nm in enumerate(out["labels"]):
        print(f"  {nm:20s} MSE d1 {cum_mse[j, 0].mean():.4f} | d2-3 {cum_mse[j, 1:3].mean():.4f} | d4-7 {cum_mse[j, 3:7].mean():.4f} "
              f"| d8-15 {cum_mse[j, 7:].mean():.4f} | d1-15 {cum_mse[j].mean():.4f}", flush=True)

    R = Ya - cum[-2]                                                              # final residual (before the floor)
    if a.sat:
        for sf in [s for s in a.sat.split(",") if s]:
            is_pr = "pr" in os.path.basename(sf)
            Zs = sat_anomaly(os.path.join(cd, sf), mask, t_train, np.array([doy_index(D0 + dt.timedelta(days=i))
                                                                            for i in range(T)]), sqrt=is_pr)
            wins = (1, 3, 7) if is_pr else (3, 30)
            fs = sat_features(Zs, t0s - a.sat_lag, wins)                         # [N, len(wins)+1, n]
            names = [f"{'pr' if is_pr else 'sm'}_mean{w}" for w in wins]
            c_raw = np.zeros((len(wins), Q, C))
            c_res = np.zeros((len(wins), Q, C))
            for f in range(len(wins)):
                x = fs[:, f]
                ok = fs[:, -1] > 0                                                # some satellite data in the window
                for k in range(Q):
                    for v in range(C):
                        xv, yv, rv = x[ok].ravel(), Ya[:, k, v][ok].ravel(), R[:, k, v][ok].ravel()
                        c_raw[f, k, v] = np.corrcoef(xv, yv)[0, 1]
                        c_res[f, k, v] = np.corrcoef(xv, rv)[0, 1]
            key = "sm" if not is_pr else "pr"
            out[f"sat_{key}_names"] = np.array(names)
            out[f"sat_{key}_corr_obs"] = c_raw
            out[f"sat_{key}_corr_residual"] = c_res
            print(f"[sat] {sf}: corr with observed anomaly d1 {np.round(c_raw[:, 0], 3).tolist()} -> with LSRF residual "
                  f"{np.round(c_res[:, 0], 3).tolist()}", flush=True)
    cases = [c for c in a.cases.split(",") if c]
    if a.auto_case:                                                               # wettest start: leads 1-3 grid-mean precipitation
        wet = int(np.argmax(Ya[:, :3, 0].mean(axis=(1, 2))))
        cases.append(str(D0 + dt.timedelta(days=int(t0s[wet]))))
    for ci, c in enumerate(cases):
        tc = (dt.date.fromisoformat(c) - D0).days
        cand = t0s[t0s <= tc]
        if not len(cand):
            continue
        t = int(cand[-1])
        i = int(np.where(t0s == t)[0][0])

        def g(Z):
            o = np.full(Z.shape[:-1] + (H, W), np.nan, np.float32)
            o[..., mask] = Z
            return o
        out[f"case{ci}_start"] = np.array(str(D0 + dt.timedelta(days=t)))
        out[f"case{ci}_obs"] = g(Ya[i, :7])
        out[f"case{ci}_clim"] = g(CL[i, :7])
        out[f"case{ci}_terms"] = g(TM[i, :, :7])                                  # [4, 7, C, H, W]
        print(f"[case] {c}: start {out[f'case{ci}_start']}", flush=True)
    out["mean"], out["std"], out["mask"] = mean, std, mask
    out["lat"] = np.load(os.path.join(cd, "lat_vals.npy"))
    out["lon"] = np.load(os.path.join(cd, "lon_vals.npy"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    print(f"[decompose] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
