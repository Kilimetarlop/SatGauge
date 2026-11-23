"""
Linear national-context (teleconnection) prior for the climatology-anchored model, TRAINING span only.

Inputs in --cache_dir: the clim file holding the local persistence prior (build_climatology.py with
--persist_means) and ctx_national.npy (build_national_context.py).

Features known at forecast start t0 (days < t0 only): national standardised anomaly fields of day t0-1 and
the 7/30/90-day means over land blocks -> PCA fitted on the training forecast starts -> standardised PCs.
Target: Hanjiang anomaly minus the local persistence prior, per variable / lead / cell, days t0..t0+P-1.
One ridge per variable (coefficients per lead and cell); the number of PCs and the penalty of each variable
are chosen by blocked 5-fold cross-validation inside the training span (a gap of P+90 days around every
held-out block), so validation and test years are never read.

Output (--out in --cache_dir): a copy of the input clim file plus
  tele_pcs float32 [T+1, K]        PC scores for every forecast start t0 (rows t0 < 90 are zero)
  tele_w   float32 [C, P, K, H, W] coefficients (zero for PCs beyond a variable's chosen K, invalid cells)
  tele_b   float32 [C, P, H, W]    intercepts (train-span mean residual)
  tele_cv  json table of the cross-validation

  python scripts/build_teleconnection_prior.py --cache_dir dataset/grid_cache_finetune \
      --clim_file clim_norm_ms.npz --out clim_norm_tele.npz
"""

import argparse
import datetime as dt
import json
import os

import numpy as np


def doy_index(date):
    d = date.timetuple().tm_yday - 1
    leap = (date.year % 4 == 0 and date.year % 100 != 0) or date.year % 400 == 0
    return d - 1 if (leap and d >= 59) else d


def load_context(cache_dir, name, T, t_train, start_date, pool=2):
    """Daily context features [T, n] (float32) on valid points: 'national' (CN05.1 1-deg land blocks),
    'era5' (circulation anomalies) or 'era5x' (extra ERA5 fields, build_era5x_context.py), the ERA5 ones
    pool x pool averaged (a pooled point is valid when all its points are). 'era5x@2' or 'era5x@0+1' keeps
    only those variables of the file."""
    name, _, sel = name.partition("@")
    meta = json.load(open(os.path.join(cache_dir, f"ctx_{name}_meta.json"), encoding="utf-8"))
    if int(meta["T"]) != T or int(meta["train_span"]) != t_train or meta["start_date"] != start_date:
        raise ValueError(f"ctx_{name}.npy does not match this cache / split")
    ctx = np.load(os.path.join(cache_dir, f"ctx_{name}.npy"), mmap_mode="r")             # [T, V, h, w]
    if name == "national":
        land = (np.array(meta["land_frac"]) * meta["block"] ** 2 >= int(meta["min_cells"])).reshape(-1)
        return np.asarray(ctx, dtype=np.float32).reshape(T, ctx.shape[1], -1)[:, :, land].reshape(T, -1)
    if name in ("sstg", "tpg"):                                                 # already pooled (build_global_context.py)
        pool = 1
    if name in ("era5", "era5x", "sstg", "tpg"):
        keep = [int(i) for i in sel.split("+")] if sel else list(range(ctx.shape[1]))
        V, h, w = len(keep), ctx.shape[2], ctx.shape[3]
        hp, wp = h // pool, w // pool
        valid = np.array(meta["valid"], dtype=bool)[keep][:, :hp * pool, :wp * pool]
        vpool = valid.reshape(V, hp, pool, wp, pool).all(axis=(2, 4)).reshape(V, -1)  # [V, hp*wp]
        out = []
        for a in range(0, T, 2000):
            b = min(T, a + 2000)
            x = np.asarray(ctx[a:b, keep, :hp * pool, :wp * pool], dtype=np.float32)
            x = x.reshape(b - a, V, hp, pool, wp, pool).mean(axis=(3, 5)).reshape(b - a, V, -1)
            out.append(np.concatenate([x[:, v, vpool[v]] for v in range(V)], axis=1))
        return np.concatenate(out, axis=0)
    raise ValueError(f"unknown context source {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="dataset/grid_cache_finetune")
    ap.add_argument("--clim_file", default="clim_norm_ms.npz")
    ap.add_argument("--out", default="clim_norm_tele.npz")
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--start_date", default="1961-01-01")
    ap.add_argument("--input_len", type=int, default=400)
    ap.add_argument("--pred_len", type=int, default=64)
    ap.add_argument("--ctx", default="national", help="comma list of context sources: national (ctx_national.npy), "
                                                        "era5 (ctx_era5.npy); one PCA per source")
    ap.add_argument("--era5_pool", type=int, default=2, help="average ERA5 over pool x pool points before the PCA")
    ap.add_argument("--means", default="7,30,90", help="mean windows (days) besides the last day")
    ap.add_argument("--pcs", default="5,10,20,30,60", help="candidate numbers of PCs")
    ap.add_argument("--lams", default="100,300,1000,3000,10000,30000", help="candidate ridge penalties")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--short_leads", default="", help="upper leads (days) of short-range groups, e.g. 1,2,3,5,7: each group "
                                                     "gets its own CV choice; later leads keep the per-variable choice")
    ap.add_argument("--short_pcs", default="5,10,20,30,60,100,150,200", help="candidate numbers of PCs for the short-range groups")
    ap.add_argument("--short_lams", default="30,100,300,1000,3000,10000,30000", help="candidate penalties, short-range groups")
    ap.add_argument("--input_dyn", default="", help="ablation (R15 gauge density): observation field available at forecast time "
                                                  "for the persistence inputs; targets stay on X_dyn.dat")
    args = ap.parse_args()

    meta = np.load(os.path.join(args.cache_dir, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train = int(T * args.train_ratio)
    L, P = args.input_len, args.pred_len
    cz = dict(np.load(os.path.join(args.cache_dir, args.clim_file)))
    if int(cz["train_span"]) != t_train:
        raise ValueError(f"{args.clim_file} was fitted on {int(cz['train_span'])} days, this split trains on {t_train}")
    clim, K0 = cz["clim"], int(cz["persist_k"])
    pm = [int(n) for n in np.atleast_1d(cz.get("persist_means", np.zeros(0)))]
    pw, pb = cz["persist_w"], cz["persist_b"]
    if pw.shape != (C, P, K0 + len(pm)):
        raise ValueError(f"persistence prior shape {pw.shape} does not match C={C}, P={P}, K={K0}+{len(pm)}")
    z = np.load(os.path.join(args.cache_dir, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(args.cache_dir, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(args.cache_dir, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))

    # Hanjiang anomalies, training span only
    start = dt.date.fromisoformat(args.start_date)
    doy = np.array([doy_index(start + dt.timedelta(days=i)) for i in range(t_train)])
    A = np.zeros((t_train, C, int(mask.sum())), dtype=np.float32)
    for a in range(0, t_train, 1000):
        b = min(t_train, a + 1000)
        x = (np.array(X[a:b], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
        A[a:b] = np.nan_to_num((x - clim[doy[a:b]])[:, :, mask]).astype(np.float32)

    # context features at t0 (days < t0): last day + window means; one PCA per source
    means = [int(n) for n in args.means.split(",") if n.strip()]
    nmax = max(means + [1])
    sources = [{"name": s.strip(), "G": load_context(args.cache_dir, s.strip(), T, t_train, args.start_date, args.era5_pool)}
               for s in args.ctx.split(",") if s.strip()]
    for src in sources:
        src["cs"] = np.concatenate([np.zeros((1, src["G"].shape[1])), np.cumsum(src["G"], axis=0, dtype=np.float64)])

    def feats(src, t0):
        f = [src["G"][t0 - 1]] + [(src["cs"][t0] - src["cs"][t0 - n]) / n for n in means]
        return np.concatenate([np.asarray(v, dtype=np.float32).reshape(len(t0), -1) for v in f], axis=1)

    starts = np.arange(0, t_train - L - P + 1, args.stride)
    starts = starts[starts + L >= nmax]
    t0s = starts + L
    short_ub = [int(g) for g in args.short_leads.split(",") if g.strip()]
    if short_ub and (short_ub != sorted(set(short_ub)) or short_ub[0] < 1 or short_ub[-1] >= P):
        raise ValueError(f"--short_leads must increase within 1..{P - 1}: {short_ub}")
    short_groups = [np.arange(lo, hi) for lo, hi in zip([0] + short_ub[:-1], short_ub)]
    kmax = max(int(k) for k in args.pcs.split(",") + (args.short_pcs.split(",") if short_ub else []))
    Zs = []
    for src in sources:
        Ftr = feats(src, t0s)
        mu = Ftr.mean(0)
        _, S, Vt = np.linalg.svd(Ftr - mu, full_matrices=False)
        Vt = Vt[:kmax]
        Z = (Ftr - mu) @ Vt.T
        sc = Z.std(0)
        src.update(mu=mu, Vt=Vt, sc=sc)
        Zs.append(Z / sc)
        print(f"[tele] {src['name']}: {Ftr.shape[1]} features, variance explained by {kmax} PCs "
              f"{(S[:kmax] ** 2).sum() / (S ** 2).sum():.3f}")
    Ztr = np.concatenate(Zs, axis=1)                                   # [N, n_sources * kmax]
    ns = len(sources)

    def cols(k):                                                       # first k PCs of every source
        return np.concatenate([np.arange(j * kmax, j * kmax + k) for j in range(ns)])

    print(f"[tele] {len(t0s)} training forecast starts, sources {[s['name'] for s in sources]}")

    # residual of the local persistence prior (target)
    Ai = A
    if args.input_dyn:
        Xi = np.memmap(os.path.join(args.cache_dir, args.input_dyn), mode="r", dtype=np.float32, shape=(T, C, H, W))
        Ai = np.zeros_like(A)
        for a in range(0, t_train, 1000):
            b = min(t_train, a + 1000)
            x = (np.array(Xi[a:b], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
            Ai[a:b] = np.nan_to_num((x - clim[doy[a:b]])[:, :, mask]).astype(np.float32)
    csA = np.concatenate([np.zeros((1,) + Ai.shape[1:]), np.cumsum(Ai, axis=0, dtype=np.float64)])
    R = np.zeros((len(starts), P, C, A.shape[2]), dtype=np.float32)
    for i, s in enumerate(starts):
        Fx = np.concatenate([Ai[s + L - K0:s + L]] + [((csA[s + L] - csA[s + L - n]) / n)[None] for n in pm], 0)
        R[i] = A[s + L:s + L + P] - (np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None])

    # blocked CV inside the training span, per variable
    folds = np.array_split(np.arange(len(starts)), 5)
    gap = P + nmax
    pcs = [int(k) for k in args.pcs.split(",")]
    lams = [float(v) for v in args.lams.split(",")]
    def cv_select(Y, pcs, lams):
        base = np.zeros(1); err = {(k, l): 0.0 for k in pcs for l in lams}
        for f in folds:
            lo, hi = t0s[f[0]], t0s[f[-1]]
            tr = np.where((t0s < lo - gap) | (t0s > hi + gap))[0]
            ym = Y[tr].mean(0)
            base += ((Y[f] - ym) ** 2).sum()
            for k in pcs:
                Zt, Zf = Ztr[tr][:, cols(k)], Ztr[f][:, cols(k)]
                G2, ZY = Zt.T @ Zt, Zt.T @ (Y[tr] - ym)
                for l in lams:
                    Wk = np.linalg.solve(G2 + l * np.eye(G2.shape[0]), ZY)
                    err[(k, l)] += ((Y[f] - ym - Zf @ Wk) ** 2).sum()
        best = min(err, key=err.get)
        return best, float(base[0]), err

    cv = {}
    choice = {}
    for v in range(C):
        Y = R[:, :, v].reshape(len(starts), -1).astype(np.float64)
        best, base, err = cv_select(Y, pcs, lams)
        choice[v] = best
        cv[f"var{v}"] = {"no_tele": base, **{f"k{k}_lam{l:g}": float(e) for (k, l), e in err.items()},
                         "best": f"k{best[0]}_lam{best[1]:g}", "cv_gain": float(1 - err[best] / base)}
        print(f"[tele] var {v}: CV picks {best[0]} PCs, lambda {best[1]:g}; held-out residual MSE "
              f"-{100 * (1 - err[best] / base):.2f}% vs the local prior alone")

    # short-range groups: own CV choice per (variable, group); later leads keep the per-variable choice
    spcs = [int(k) for k in args.short_pcs.split(",")]
    slams = [float(v) for v in args.short_lams.split(",")]
    short_choice = {}
    for v in range(C):
        for g in short_groups:
            Y = R[:, g, v].reshape(len(starts), -1).astype(np.float64)
            best, base, err = cv_select(Y, spcs, slams)
            short_choice[(v, int(g[0]), int(g[-1]))] = best
            cv[f"var{v}_leads{g[0] + 1}-{g[-1] + 1}"] = {"best": f"k{best[0]}_lam{best[1]:g}",
                                                          "cv_gain": float(1 - err[best] / base)}
            print(f"[tele] var {v} leads {g[0] + 1}-{g[-1] + 1}: CV picks {best[0]} PCs, lambda {best[1]:g}; "
                  f"held-out residual MSE -{100 * (1 - err[best] / base):.2f}%")

    # final fit on all training starts (ridge is separable per lead and cell, so fitting a subset of leads
    # gives the same coefficients as fitting all leads with that choice)
    cells = np.argwhere(mask)
    KT = ns * kmax
    tele_w = np.zeros((C, P, KT, H, W), dtype=np.float32)
    tele_b = np.zeros((C, P, H, W), dtype=np.float32)
    n_short = int(short_ub[-1]) if short_ub else 0
    for v in range(C):
        fits = [(np.arange(n_short, P), choice[v])] + [(g, short_choice[(v, int(g[0]), int(g[-1]))]) for g in short_groups]
        for leads, (k, l) in fits:
            cc = cols(int(k))
            Y = R[:, leads, v].reshape(len(starts), -1).astype(np.float64)
            ym = Y.mean(0)
            Zk = Ztr[:, cc]
            Wk = np.linalg.solve(Zk.T @ Zk + l * np.eye(len(cc)), Zk.T @ (Y - ym)).reshape(len(cc), len(leads), -1)
            ymr = ym.reshape(len(leads), -1)
            for c_, (i, j) in enumerate(cells):
                full = np.zeros((len(leads), KT), dtype=np.float32)
                full[:, cc] = Wk[:, :, c_].T
                tele_w[v, leads, :, i, j] = full
                tele_b[v, leads, i, j] = ymr[:, c_]

    # PC scores for every forecast start t0 = 0..T (rows with t0 < nmax stay zero), source blocks of kmax
    tele_pcs = np.zeros((T + 1, KT), dtype=np.float32)
    for a in range(nmax, T + 1, 1000):
        t0 = np.arange(a, min(T + 1, a + 1000))
        for j, src in enumerate(sources):
            tele_pcs[t0, j * kmax:(j + 1) * kmax] = (((feats(src, t0) - src["mu"]) @ src["Vt"].T) / src["sc"]).astype(np.float32)

    out = dict(cz)
    out.update(tele_pcs=tele_pcs, tele_w=tele_w, tele_b=tele_b,
               tele_cv=np.asarray(json.dumps({"choice": {f"var{v}": list(map(float, choice[v])) for v in choice},
                                               "short_choice": {f"var{v}_leads{a + 1}-{b + 1}": list(map(float, kl))
                                                                for (v, a, b), kl in short_choice.items()},
                                               "sources": [s["name"] for s in sources], "kmax_per_source": kmax,
                                               "means": means, "folds": 5, "gap_days": gap, "cv": cv})))
    np.savez_compressed(os.path.join(args.cache_dir, args.out), **out)   # mostly zeros beyond each chosen K
    print(f"[done] {args.out}: tele_pcs {tele_pcs.shape}, tele_w {tele_w.shape}")


if __name__ == "__main__":
    main()
