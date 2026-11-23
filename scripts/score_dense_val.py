"""
Dense validation of the lead-1..15 expert tables: every forecast start inside the validation span that has a GEFS
run (about every 3 days, ~1000 starts instead of the 30 model windows), so expert variants that only differ at leads
1..15 can be told apart. Forecast = climatology + frozen linear terms + ERA5-CNN table + GEFS table (each table =
MOS + its expert; 'none' = no GEFS term). Scores per table: MSE (standardised, mean of 3 variables) by lead group,
MSSS and TCC per variable, and paired moving-block bootstrap (blocks of --block consecutive starts) of the MSE
difference against a reference table. Default --split val: validation span only, no test start is read.
--split test (final caches refitted on train+val, only after the user approved a test look): starts from
int(T * (train_ratio + val_ratio)) whose 15 target days end by --test_end; every scored observation must be finite.

  python -I scripts/score_dense_val.py --cache_dir data/grid_cache_finetune --tables a.npz,b.npz --ref a.npz \
      --out results/dense.json
"""
import argparse
import datetime as dt
import json
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
Q = 15
GROUPS = {"d1": (0, 1), "d2-3": (1, 3), "d4-7": (3, 7), "d8-15": (7, 15), "d1-15": (0, 15)}
VARS = ("precip", "temp", "wind")


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def tcc(f, y):
    f = f - f.mean(0)
    y = y - y.mean(0)
    den = np.sqrt((f * f).sum(0) * (y * y).sum(0))
    ok = den > 1e-12
    return float(((f * y).sum(0)[ok] / den[ok]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3_mix.npz")
    ap.add_argument("--tables", required=True, help="comma list of GEFS tables in cache_dir; 'none' = no GEFS term")
    ap.add_argument("--ref", required=True, help="reference table for the paired bootstrap")
    ap.add_argument("--block", type=int, default=10, help="bootstrap block length in consecutive starts (~30 days)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--test_end", default="2015-12-31", help="--split test: last day whose observation may be scored")
    ap.add_argument("--input_dyn", default="", help="observation field available at forecast time (R15 gauge density) for the "
                                                  "linear terms; the scored observations stay on X_dyn.dat")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train, t_val = int(T * a.train_ratio), int(T * (a.train_ratio + a.val_ratio))
    if a.split == "val":
        lo, hi = t_train, t_val
    else:
        lo, hi = t_val, min(T, (dt.date.fromisoformat(a.test_end) - D0).days + 1)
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
    if a.input_dyn:
        Xi = np.memmap(os.path.join(cd, a.input_dyn), mode="r", dtype=np.float32, shape=(T, C, H, W))
        A = np.nan_to_num(((np.asarray(Xi[:hi], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask]) - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :Q], cz["persist_b"][:, :Q]
    tw, tb, tp = cz["tele_w"][:, :Q][:, :, :, mask], cz["tele_b"][:, :Q][:, :, mask], cz["tele_pcs"]
    e5, e5_fill = None, 10 ** 9
    if a.era5_table:
        z5 = np.load(os.path.join(cd, a.era5_table))
        e5, e5_fill = z5["table"], int(z5["filled_until"])

    names = [t.strip() for t in a.tables.split(",") if t.strip()]
    tabs, starts = {}, None
    for nm in names:
        if nm == "none":
            continue
        zt = np.load(os.path.join(cd, nm))
        pos = {int(t): i for i, t in enumerate(zt["t0"])}
        tabs[nm] = (pos, zt["table"])
        s = {t for t in pos if t >= lo and t + Q <= hi and t <= e5_fill}
        starts = s if starts is None else starts & s
    t0s = np.array(sorted(starts))
    N = len(t0s)
    if a.split == "test":                                  # never score a filled (NaN -> 0) observation
        tgt = raw[t0s[:, None] + np.arange(Q)[None]][..., mask]
        if not np.isfinite(tgt).all():
            raise ValueError(f"{int((~np.isfinite(tgt)).sum())} missing observations inside the scored test windows")
    print(f"[dense] {N} {a.split} starts with GEFS ({D0 + dt.timedelta(days=int(t0s[0]))} .. "
          f"{D0 + dt.timedelta(days=int(t0s[-1]))}), leads 1..{Q}", flush=True)

    base = np.empty((N, Q, C, int(mask.sum())))
    for i, t in enumerate(t0s):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        if e5 is not None:
            b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
        base[i] = b
    tday = t0s[:, None] + np.arange(Q)[None]
    CL = clim[doy[tday]]                                                           # [N, Q, C, n]
    Y = xs[tday]
    Ya = Y - CL

    def forecast(nm):
        f = CL + base
        if nm != "none":
            pos, tab = tabs[nm]
            f = f + np.stack([tab[pos[int(t)]][:, :, mask].astype(np.float64) for t in t0s])
        f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0
        return f

    se, res = {}, {}
    for nm in names:
        f = forecast(nm)
        e = (f - Y) ** 2                                                           # [N, Q, C, n]
        se[nm] = e.mean(axis=3)                                                    # [N, Q, C]
        r = {"mse": {g: round(float(se[nm][:, s:t].mean()), 5) for g, (s, t) in GROUPS.items()},
             "msss": {g: [round(float(1 - e[:, s:t, v].sum() / (Ya[:, s:t, v] ** 2).sum()), 4) for v in range(C)]
                      for g, (s, t) in GROUPS.items()},
             "tcc": {g: [round(float(np.mean([tcc(f[:, k, v] - CL[:, k, v], Ya[:, k, v]) for k in range(s, t)])), 3)
                         for v in range(C)] for g, (s, t) in GROUPS.items()}}
        res[nm] = r

    rng = np.random.default_rng(0)
    nb = int(np.ceil(N / a.block))
    starts_b = rng.integers(0, N - a.block + 1, size=(a.boot, nb))
    idx = (starts_b[:, :, None] + np.arange(a.block)[None, None]).reshape(a.boot, -1)[:, :N]
    boot = {}
    for nm in names:
        if nm == a.ref:
            continue
        d = se[nm] - se[a.ref]                                                     # [N, Q, C]
        boot[nm] = {}
        for g, (s, t) in GROUPS.items():
            per = d[:, s:t].mean(axis=(1, 2))
            bs = per[idx].mean(axis=1)
            boot[nm][g] = {"diff": round(float(per.mean()), 5),
                           "ci95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
                           "p_not_better": round(float((bs >= 0).mean()), 4)}
        pv = d.mean(axis=1)                                                        # per variable, all leads
        boot[nm]["by_var_d1-15"] = [round(float(pv[:, v].mean()), 5) for v in range(C)]

    print("\nMSE (standardised, mean of 3 variables), leads 1..15 by group:")
    for nm, r in res.items():
        print(f"  {nm:34s} " + " | ".join(f"{g} {r['mse'][g]:.5f}" for g in GROUPS))
    print("\nMSSS precip/temp/wind by group:")
    for nm, r in res.items():
        print(f"  {nm:34s} " + " | ".join(f"{g} " + "/".join(f"{x:+.3f}" for x in r["msss"][g]) for g in GROUPS))
    print("\nTCC precip/temp/wind by group:")
    for nm, r in res.items():
        print(f"  {nm:34s} " + " | ".join(f"{g} " + "/".join(f"{x:+.2f}" for x in r["tcc"][g]) for g in GROUPS))
    print(f"\nmoving-block bootstrap (block {a.block} starts), MSE(table) - MSE({a.ref}) [95% CI], P(not better):")
    for nm, b in boot.items():
        print(f"  {nm:34s} " + " | ".join(f"{g} {b[g]['diff']:+.5f} [{b[g]['ci95'][0]:+.5f},{b[g]['ci95'][1]:+.5f}] p={b[g]['p_not_better']:.3f}"
                                          for g in GROUPS) + f" | by var {b['by_var_d1-15']}")
    json.dump({"split": a.split, "starts": N, "first": str(D0 + dt.timedelta(days=int(t0s[0]))), "last": str(D0 + dt.timedelta(days=int(t0s[-1]))),
               "ref": a.ref, "results": res, "bootstrap_vs_ref": boot}, open(a.out, "w"), indent=1)
    print(f"\n[dense] saved {a.out}")


if __name__ == "__main__":
    main()
