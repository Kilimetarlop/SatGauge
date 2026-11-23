"""
Re-express a lead-1..15 table relative to the reference base (default climatology + persistence + teleconnection
prior clim_norm_tele3_p14 + ERA5-CNN table), so variants built on different bases can be scored together by
scripts/score_dense_val.py / dump_from_table.py and compared with paired bootstraps in one run.
  --kind rel     the table was built on base B (--src_clim, --src_era5): out = table + B - B0
  --kind anom    the table holds the full forecast anomaly (e.g. GEFS-only MOS): out = table - B0
  --kind zero    no NWP term on base B (needs --like for the start list): out = B - B0
Leads 1..15; rows of the output cover the starts of the input (or of --like).

  python -I scripts/rebase_table.py --cache_dir data/grid_cache_finetune --kind rel --table x.npz \
      --src_clim clim_notele.npz --src_era5 era5cnn_tele3_mix.npz --out x_rb.npz
"""
import argparse
import datetime as dt
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
NLEAD = 15


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--kind", choices=["rel", "anom", "zero"], required=True)
    ap.add_argument("--table", default="")
    ap.add_argument("--like", default="", help="table whose starts are used for --kind zero")
    ap.add_argument("--src_clim", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--src_era5", default="era5cnn_tele3_mix.npz", help="'' = the source base has no ERA5 term")
    ap.add_argument("--ref_clim", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--ref_era5", default="era5cnn_tele3_mix.npz")
    ap.add_argument("--t_end_ratio", type=float, default=0.85, help="anomalies are never read after int(T * this)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_end = int(T * a.t_end_ratio)
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:t_end], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(t_end)])

    def make_base(clim_file, era5_file):
        cz = np.load(os.path.join(cd, clim_file))
        clim = cz["clim"][:, :, mask].astype(np.float64)
        A = xs - clim[doy]
        csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
        K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
        pw, pb = cz["persist_w"][:, :NLEAD], cz["persist_b"][:, :NLEAD]
        tw, tb, tp = cz["tele_w"][:, :NLEAD][:, :, :, mask], cz["tele_b"][:, :NLEAD][:, :, mask], cz["tele_pcs"]
        e5 = np.load(os.path.join(cd, era5_file))["table"] if era5_file else None

        def f(t):
            Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
            b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
            if e5 is not None:
                b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
            return b
        return f, clim

    src = np.load(os.path.join(cd, a.table if a.kind != "zero" else a.like))
    t0s = src["t0"].astype(np.int64)
    keep = t0s + NLEAD <= t_end
    B0f, clim0 = make_base(a.ref_clim, a.ref_era5)
    out = np.zeros((len(t0s), NLEAD, C, H, W), np.float16)
    if a.kind in ("rel", "zero"):
        B1f, clim1 = make_base(a.src_clim, a.src_era5)
        if np.abs(clim1 - clim0).max() > 1e-6:
            raise ValueError("source and reference climatologies differ")
    for i, t in enumerate(t0s):
        if not keep[i]:
            continue
        b0 = B0f(int(t))
        if a.kind == "rel":
            v = src["table"][i][:, :, mask].astype(np.float64) + B1f(int(t)) - b0
        elif a.kind == "anom":
            v = src["table"][i][:, :, mask].astype(np.float64) - b0
        else:
            v = B1f(int(t)) - b0
        out[i][..., mask] = v.astype(np.float16)
    np.savez_compressed(os.path.join(cd, a.out), t0=t0s, table=out, fit=src["fit"] if "fit" in src.files else np.zeros(len(t0s), bool),
                        leads=np.arange(1, NLEAD + 1), source=np.array(f"{a.kind}:{a.table or a.like}"))
    print(f"[rebase] {a.out}: {int(keep.sum())} starts rebased ({a.kind}, source base {a.src_clim}+{a.src_era5 or 'no ERA5'})")


if __name__ == "__main__":
    main()
