"""
Daily climatology of the forecast variables on the grid, from the TRAINING span only.

Output in --cache_dir: clim_norm.npz
  clim        float32 [365, C, H, W]  standardised units (dyn_norm.npz of the cache), per cell and
                                      day of year, circular moving average of +-smooth_days
  anom_mse    float32 [C]             mean squared anomaly (x - clim) over the training span and valid
                                      cells, i.e. the MSE of the climatology forecast on train
  train_span, start_date, smooth_days
  persist_w   float32 [C, P, K+M] ridge prior of the model's persistence term: K daily anomalies, then
  persist_b   float32 [C, P]      the mean anomaly of the last n days for each n in persist_means (M)

Day-of-year index 0..364; Feb 29 shares the index of Feb 28 (doy_index below; the dataset and the
model use the same rule). Nothing after the training span is read, so the climatology carries no
information from validation or test years.

  python scripts/build_climatology.py --cache_dir dataset/grid_cache_finetune --train_ratio 0.7
"""

import argparse
import datetime as dt
import os

import numpy as np


def doy_index(date):
    """0..364; Feb 29 -> index of Feb 28."""
    d = date.timetuple().tm_yday - 1
    leap = (date.year % 4 == 0 and date.year % 100 != 0) or date.year % 400 == 0
    if leap and d >= 59:   # Feb 29 (59) -> 58, later days shift back by one
        d -= 1
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="dataset/grid_cache_finetune")
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--start_date", default="1961-01-01")
    ap.add_argument("--smooth_days", type=int, default=15)
    ap.add_argument("--input_len", type=int, default=400)
    ap.add_argument("--pred_len", type=int, default=64)
    ap.add_argument("--persist_k", type=int, default=14, help="days of recent anomalies in the persistence prior")
    ap.add_argument("--persist_lambda", type=float, default=10.0, help="ridge penalty of the persistence prior")
    ap.add_argument("--persist_means", default="",
                    help="comma list of n: the prior also uses the mean anomaly of the last n input days (e.g. 30,90,180,400)")
    ap.add_argument("--out", default="clim_norm.npz", help="output file name inside --cache_dir")
    ap.add_argument("--input_dyn", default="", help="ablation (R15 gauge density): observation field available at forecast time "
                                                  "(same layout as X_dyn.dat, e.g. a sparse-gauge interpolation) for the "
                                                  "persistence inputs; climatology and targets stay on X_dyn.dat")
    args = ap.parse_args()

    meta = np.load(os.path.join(args.cache_dir, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train = int(T * args.train_ratio)
    z = np.load(os.path.join(args.cache_dir, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(args.cache_dir, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(args.cache_dir, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))

    start = dt.date.fromisoformat(args.start_date)
    doy = np.array([doy_index(start + dt.timedelta(days=i)) for i in range(T)])

    s = np.zeros((365, C, H, W)); n = np.zeros((365, C, H, W))
    for t0 in range(0, t_train, 1000):
        t1 = min(t_train, t0 + 1000)
        x = (np.array(X[t0:t1], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
        ok = np.isfinite(x)
        np.add.at(s, doy[t0:t1], np.where(ok, x, 0.0))
        np.add.at(n, doy[t0:t1], ok.astype(np.float64))
    k = args.smooth_days
    idx = (np.arange(365)[:, None] + np.arange(-k, k + 1)[None, :]) % 365
    clim = (s[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1.0)).astype(np.float32)

    se = np.zeros(C); cnt = np.zeros(C)
    for t0 in range(0, t_train, 1000):
        t1 = min(t_train, t0 + 1000)
        x = (np.array(X[t0:t1], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
        e = (x - clim[doy[t0:t1]])[:, :, mask]
        ok = np.isfinite(e)
        se += np.where(ok, e * e, 0.0).sum(axis=(0, 2)); cnt += ok.sum(axis=(0, 2))
    anom_mse = (se / np.maximum(cnt, 1.0)).astype(np.float32)

    # Ridge damped-persistence prior (initialises the model's AnomalyPersistence term): last K days of
    # anomalies (+ mean anomaly of the last n days for each n in --persist_means) -> next P days, per
    # variable, coefficients shared across cells, training windows only.
    K, P, L = args.persist_k, args.pred_len, args.input_len
    means = [int(n) for n in args.persist_means.split(",") if n.strip()]
    if any(n <= 0 or n > L for n in means):
        raise ValueError(f"--persist_means must lie in 1..input_len={L}: {means}")
    A = np.zeros((t_train, C, int(mask.sum())), dtype=np.float32)
    for t0 in range(0, t_train, 1000):
        t1 = min(t_train, t0 + 1000)
        x = (np.array(X[t0:t1], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
        A[t0:t1] = np.nan_to_num((x - clim[doy[t0:t1]])[:, :, mask]).astype(np.float32)
    Ai = A
    if args.input_dyn:
        Xi = np.memmap(os.path.join(args.cache_dir, args.input_dyn), mode="r", dtype=np.float32, shape=(T, C, H, W))
        Ai = np.zeros_like(A)
        for t0 in range(0, t_train, 1000):
            t1 = min(t_train, t0 + 1000)
            x = (np.array(Xi[t0:t1], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
            Ai[t0:t1] = np.nan_to_num((x - clim[doy[t0:t1]])[:, :, mask]).astype(np.float32)
    cs = np.concatenate([np.zeros((1,) + Ai.shape[1:]), np.cumsum(Ai, axis=0, dtype=np.float64)])   # cs[t] = sum Ai[:t]
    starts = np.arange(0, t_train - L - P + 1, 5)
    F = K + len(means)
    persist_w = np.zeros((C, P, F), dtype=np.float32)
    persist_b = np.zeros((C, P), dtype=np.float32)
    for v in range(C):
        feats = [np.stack([Ai[s + L - K:s + L, v].T for s in starts]).reshape(-1, K)]
        for n in means:   # mean anomaly of the last n input days, same order as AnomalyPersistence
            feats.append(np.stack([(cs[s + L, v] - cs[s + L - n, v]) / n for s in starts]).reshape(-1, 1))
        feats.append(np.ones((len(starts) * A.shape[2], 1)))
        Xf = np.concatenate(feats, axis=1).astype(np.float64)
        Y = np.stack([A[s + L:s + L + P, v].T for s in starts]).reshape(-1, P).astype(np.float64)
        reg = args.persist_lambda * np.eye(F + 1); reg[-1, -1] = 0.0
        Wr = np.linalg.solve(Xf.T @ Xf + reg, Xf.T @ Y)   # [F+1, P]
        persist_w[v], persist_b[v] = Wr[:F].T, Wr[F]
        fit = 1 - ((Xf @ Wr - Y) ** 2).mean() / (Y ** 2).mean()
        msg = ", ".join(f"mean{n}d {persist_w[v, :, K + j].mean():+.3f}" for j, n in enumerate(means))
        print(f"[persist] var {v}: train MSSS {fit:+.3f}, lead-1 weight on the last day {persist_w[v, 0, K - 1]:+.3f}"
              + (f"; lead-mean weights {msg}" if msg else ""))

    out = os.path.join(args.cache_dir, args.out)
    np.savez(out, clim=clim, anom_mse=anom_mse, train_span=np.asarray(t_train, dtype=np.int64),
             start_date=np.asarray(args.start_date), smooth_days=np.asarray(k, dtype=np.int64),
             persist_w=persist_w, persist_b=persist_b, persist_k=np.asarray(K, dtype=np.int64),
             persist_means=np.asarray(means, dtype=np.int64))
    print(f"[clim] {out}: clim {clim.shape}, train_span {t_train} days, anom_mse per channel {np.round(anom_mse, 4)}")


if __name__ == "__main__":
    main()
