"""R15 EB2: false-positive rate of significance rules on null pairs, validation span only (no test start is read).

A null pair is two disjoint seed ensembles of one decoder configuration (build_gefs_cell_expert.py, one table per
seed via --seeds s). Arms are consecutive groups of k seeds from --seeds; every pair of arms of one size is a null pair.
The forecast of an arm = climatology + linear terms + ERA5-CNN + mean of its seed tables, with the precipitation floor
applied after averaging (what a k-seed run of the decoder stores). Rules, per pair and lead group, two-sided 5 %:
  boot   moving-block bootstrap over starts (block 10, 2000 resamples, generator of score_dense_val.py); significant when
         the 95 % interval excludes 0 -- this conditions on the trained models
  theta  boot significant and |diff| > theta_k (fixed in R11 from earlier replicate pairs; lead group d1-15 only)
  hboot  two-level bootstrap: seeds resampled with replacement inside each arm, jointly with the start blocks
Also saved: per-seed and per-arm MSE, so spreads and pooled noise levels can be computed across grids.

  python -I null_pairs.py --cache_dir .../regions/huaihe --era5_table era5cnn_tele3.npz --out .../EB2_huaihe.json
"""
import argparse
import datetime as dt
import itertools
import json
import math
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
Q = 15
GROUPS = {"d1": (0, 1), "d2-3": (1, 3), "d4-7": (3, 7), "d8-15": (7, 15), "d1-15": (0, 15)}


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def multisets(arm):
    """all multisets of len(arm) seeds drawn with replacement from arm, with their multinomial probabilities"""
    k = len(arm)
    out = []
    for ms in itertools.combinations_with_replacement(range(k), k):
        cnt = np.bincount(ms, minlength=k)
        p = math.factorial(k) / np.prod([math.factorial(int(c)) for c in cnt]) / k ** k
        out.append((tuple(arm[i] for i in ms), p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3.npz")
    ap.add_argument("--pattern", default="r15/seed{:02d}.npz", help="seed table path inside cache_dir")
    ap.add_argument("--seeds", default="6,7,8,9,10,11,12,13,14,15,16,17")
    ap.add_argument("--arm_sizes", default="3,6")
    ap.add_argument("--theta", default="3:0.0026,6:0.0018")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    lo, hi = int(T * a.train_ratio), int(T * (a.train_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:hi], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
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

    seeds = [int(s) for s in a.seeds.split(",")]
    tabs, starts = {}, None
    for s in sorted(set(seeds)):
        zt = np.load(os.path.join(cd, a.pattern.format(s)))
        tabs[s] = ({int(t): i for i, t in enumerate(zt["t0"])}, zt["table"])
        st = {t for t in tabs[s][0] if lo <= t and t + Q <= hi and t <= e5_fill}
        starts = st if starts is None else starts & st
    t0s = np.array(sorted(starts))
    N = len(t0s)
    print(f"[null] {N} validation starts ({D0 + dt.timedelta(days=int(t0s[0]))} .. {D0 + dt.timedelta(days=int(t0s[-1]))}), "
          f"{len(tabs)} seed tables", flush=True)
    base = np.empty((N, Q, C, int(mask.sum())))
    for i, t in enumerate(t0s):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
        base[i] = b
    tday = t0s[:, None] + np.arange(Q)[None]
    F0 = clim[doy[tday]] + base                                                    # forecast without the decoder
    Y = xs[tday]
    seed_tab = {s: np.stack([p[1][p[0][int(t)]][:, :, mask] for t in t0s]).astype(np.float32) for s, p in tabs.items()}
    del tabs
    cache = {}

    def per_start(ms):
        """per-start MSE (mean over cells, leads of the group, variables) of the ensemble of the multiset ms"""
        key = tuple(sorted(ms))
        if key not in cache:
            f = F0 + np.mean([seed_tab[s] for s in key], axis=0)
            f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0
            se = ((f - Y) ** 2).mean(axis=3)                                        # [N, Q, C]
            cache[key] = {g: se[:, s:t].mean(axis=(1, 2)) for g, (s, t) in GROUPS.items()}
        return cache[key]

    rng = np.random.default_rng(0)                                                 # as score_dense_val.py
    nb = int(np.ceil(N / a.block))
    sb = rng.integers(0, N - a.block + 1, size=(a.boot, nb))
    idx = (sb[:, :, None] + np.arange(a.block)[None, None]).reshape(a.boot, -1)[:, :N]
    rng2 = np.random.default_rng(1)
    theta = {int(k): float(v) for k, v in (x.split(":") for x in a.theta.split(","))}
    out = {"cache_dir": cd, "starts": N, "seeds": seeds, "block": a.block, "boot": a.boot, "theta": theta,
           "single_mse": {str(s): {g: float(per_start((s,))[g].mean()) for g in GROUPS} for s in seeds}, "sizes": {}}
    for k in [int(v) for v in a.arm_sizes.split(",")]:
        arms = [tuple(seeds[i:i + k]) for i in range(0, len(seeds) - k + 1, k)]
        res = {"arms": arms, "arm_mse": [{g: float(per_start(arm)[g].mean()) for g in GROUPS} for arm in arms], "pairs": []}
        mss = {arm: multisets(arm) for arm in arms}
        for A_, B_ in itertools.combinations(arms, 2):
            pa, pb_ = per_start(A_), per_start(B_)
            PA = {g: np.stack([per_start(m)[g] for m, _ in mss[A_]]) for g in GROUPS}
            PB = {g: np.stack([per_start(m)[g] for m, _ in mss[B_]]) for g in GROUPS}
            qa = np.array([p for _, p in mss[A_]])
            qb = np.array([p for _, p in mss[B_]])
            ia = rng2.choice(len(qa), size=a.boot, p=qa / qa.sum())
            ib = rng2.choice(len(qb), size=a.boot, p=qb / qb.sum())
            row = {"A": list(A_), "B": list(B_)}
            for g in GROUPS:
                d = pa[g] - pb_[g]
                diff = float(d.mean())
                bs = d[idx].mean(axis=1)
                ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                sig_b = ci[0] > 0 or ci[1] < 0
                hb = np.array([(PA[g][ia[j]] - PB[g][ib[j]])[idx[j]].mean() for j in range(a.boot)])
                hci = [float(np.percentile(hb, 2.5)), float(np.percentile(hb, 97.5))]
                r = {"diff": diff, "boot_ci": ci, "boot_sig": bool(sig_b), "hboot_ci": hci,
                     "hboot_sig": bool(hci[0] > 0 or hci[1] < 0), "boot_sd": float(bs.std()), "hboot_sd": float(hb.std())}
                if g == "d1-15" and k in theta:
                    r["theta_sig"] = bool(sig_b and abs(diff) > theta[k])
                row[g] = r
            res["pairs"].append(row)
            print(f"[null] k={k} {A_} vs {B_}: d1-15 diff {row['d1-15']['diff']:+.5f} boot {row['d1-15']['boot_sig']} "
                  f"hboot {row['d1-15']['hboot_sig']} theta {row['d1-15'].get('theta_sig')} | d1 diff {row['d1']['diff']:+.5f} "
                  f"boot {row['d1']['boot_sig']} hboot {row['d1']['hboot_sig']}", flush=True)
        summ = {}
        for g in GROUPS:
            prs = [p[g] for p in res["pairs"]]
            summ[g] = {"n": len(prs), "boot": sum(p["boot_sig"] for p in prs), "hboot": sum(p["hboot_sig"] for p in prs),
                       "rms_diff": float(np.sqrt(np.mean([p["diff"] ** 2 for p in prs]))) if prs else None}
            if g == "d1-15" and k in theta:
                summ[g]["theta"] = sum(p["theta_sig"] for p in prs)
        res["summary"] = summ
        out["sizes"][str(k)] = res
        print(f"[null] k={k} summary: {summ}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[null] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
