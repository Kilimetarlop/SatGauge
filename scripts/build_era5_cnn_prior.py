"""
ERA5-CNN expert table for the climatology-anchored model (back-end fusion of the circulation modality).

A small CNN (scripts/probe_era5_cnn.py: raw regional ERA5 fields of days t0-1..t0-D + the last local anomaly
+ day of year) predicts the residual of the linear prior (persistence + teleconnection) for leads 1..Q.
  - training-span origins: OUT-OF-FOLD forecasts (blocked K folds; each fold's models never saw the block nor a
    gap around it), so the downstream network is trained on honest expert forecasts
  - validation origins: an ensemble trained on the training span with early stopping on its last 3 years
    (the procedure scored by the probe); test origins are left empty (filled_until = last validation origin)
Output npz in --cache_dir: table float16 [filled_until+1, Q, C, H, W], filled_until, cfg (json);
the final ensemble's weights go to <out>.models.pt for filling later origins at the final test.

  python scripts/build_era5_cnn_prior.py --cache_dir data/grid_cache_finetune --clim_file clim_norm_tele3.npz \
      --days 1 --seeds 0,1,2,3,4,5,6,7,8,9 --out era5cnn_tele3.npz   (defaults = the selected config P04d)
"""
import argparse
import datetime as dt
import json
import os
import random
import time

import numpy as np
import torch

from probe_era5_cnn import Probe, doy_index


def insample_table(a, ins, Probe, D, box, H, W, he, we, Q, C, nc, nat_dims, mask, dev, predict, o_tr, o_va, Y_tr, A, prior,
                   t_end, t_start):
    """R15 EA2: the table a pipeline WITHOUT out-of-fold fitting would hand to the next term. The saved final ensemble
    forecasts the training-span origins it was fitted on (in-sample) and the later origins as before (those must equal
    the reference table). Also reports the residual skill of the term on the training span, out-of-fold vs in-sample,
    and on the validation origins: the gap is how much smaller the in-sample residual looks than the one met later."""
    models = []
    for st in ins["states"]:
        m = Probe(D * box.shape[1], H, W, he, we, Q * C * nc, a.width, a.dropout, *nat_dims,
                  decoder=a.decoder, mask=mask, q=Q).to(dev)
        m.load_state_dict(st)
        models.append(m)
    p_tr = np.mean([predict(m, o_tr).cpu().numpy() for m in models], axis=0).reshape(len(o_tr), Q, C, nc)
    p_va = np.mean([predict(m, o_va).cpu().numpy() for m in models], axis=0).reshape(len(o_va), Q, C, nc)
    ref_name = a.insample_from[:-len(".models.pt")] if a.insample_from.endswith(".models.pt") else a.insample_from
    zr = np.load(os.path.join(a.cache_dir, ref_name))
    ref = zr["table"]
    if ref.shape != (t_end - Q + 1, Q, C, H, W) or int(zr["filled_until"]) != int(o_va[-1]):
        raise ValueError(f"reference table {ref_name} {ref.shape} does not match this cache")
    table = ref.copy()
    for i, t in enumerate(o_tr):
        g = np.zeros((Q, C, H, W), dtype=np.float32)
        g[:, :, mask] = p_tr[i]
        table[t] = g.astype(np.float16)
    v16 = np.zeros((len(o_va), Q, C, H, W), dtype=np.float32)
    v16[..., mask] = p_va
    dv = float(np.abs(v16.astype(np.float16).astype(np.float32) - ref[o_va].astype(np.float32)).max())
    oof = ref[o_tr][..., mask].astype(np.float32)
    o_v = o_va[o_va + Q <= t_end]
    Y_va = np.stack([A[t:t + Q] for t in o_v]) - prior(o_v)

    def skill(Y, P):
        return np.round(1 - ((Y - P) ** 2).mean(axis=(0, 3)) / (Y ** 2).mean(axis=(0, 3)), 4).tolist()   # [Q][C]

    rep = {"fit_oof": skill(Y_tr, oof), "fit_insample": skill(Y_tr, p_tr), "val": skill(Y_va, p_va[:len(o_v)])}
    cfg = dict(ins["cfg"], insample_from=a.insample_from, out=a.out, val_max_abs_diff=dv, residual_skill=rep,
               minutes=round((time.time() - t_start) / 60, 1))
    out = os.path.join(a.cache_dir, a.out)
    np.savez(out, table=table, filled_until=np.asarray(int(o_va[-1]), dtype=np.int64), cfg=np.asarray(json.dumps(cfg)))
    for k, v in rep.items():
        print(f"[insample] residual skill {k:12s} lead 1: {v[0]}, lead 3: {v[2] if Q > 2 else ''}", flush=True)
    print(f"[insample] {out}: training-span origins in-sample ({len(o_tr)}), later origins as {ref_name} "
          f"(max |diff| {dv:.2e}); {cfg['minutes']} min", flush=True)
    if dv > 2e-3:
        raise RuntimeError(f"later-origin forecasts differ from {ref_name} by {dv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--clim_file", default="clim_norm_tele3.npz")
    ap.add_argument("--box", default="ctx_era5_box.npy")
    ap.add_argument("--nat_box", default="", help="optional regional CN05.1 anomaly field [T, C, h, w] (day t0-1)")
    ap.add_argument("--decoder", default="dense", choices=["dense", "conv"], help="output head")
    ap.add_argument("--leads", type=int, default=7)
    ap.add_argument("--train_ratio", type=float, default=0.7, help="fit span; 0.85 = train+val for the final refit")
    ap.add_argument("--fill_to_end", type=int, default=0, help="1 = also forecast every later origin (test), from inputs only")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--out", required=True, help="npz name inside --cache_dir")
    ap.add_argument("--origins_table", default="",
                    help="ablation (R15 EA1): fit only on training-span origins that are starts (t0) of this table in "
                         "--cache_dir, e.g. the GEFS starts of a decoder table")
    ap.add_argument("--prior_table", default="",
                    help="ablation (R15 EA1): table of a term fitted BEFORE this one (t0, table [N, >=leads, C, H, W], "
                         "out-of-fold on the fit span); its forecasts are subtracted from the targets; implies "
                         "--origins_table of the same file")
    ap.add_argument("--no_local", type=int, default=0,
                    help="ablation (R15 EB3): 1 = no recent observed anomaly input (the local grid is zero)")
    ap.add_argument("--input_dyn", default="",
                    help="ablation (R15 gauge density): observation field available at forecast time (layout of X_dyn.dat) "
                         "for the prior and the recent-anomaly input; targets stay on X_dyn.dat")
    ap.add_argument("--insample_from", default="",
                    help="ablation (R15 EA2): <table>.models.pt of an earlier run inside --cache_dir; nothing is trained. "
                         "Training-span origins get the IN-SAMPLE forecasts of that run's final ensemble instead of the "
                         "out-of-fold ones, later origins its usual forecasts; data settings come from the run's cfg")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    ins = None
    if a.insample_from:
        ins = torch.load(os.path.join(a.cache_dir, a.insample_from), map_location="cpu", weights_only=False)
        for k in ("clim_file", "box", "nat_box", "decoder", "leads", "train_ratio", "fill_to_end", "days", "width", "dropout"):
            if k in ins["cfg"]:
                setattr(a, k, ins["cfg"][k])

    meta = np.load(os.path.join(a.cache_dir, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train = int(T * a.train_ratio)
    t_end = T if a.fill_to_end else int(T * 0.85)      # inputs / forecast origins up to here; targets only < t_train
    L, P, Q, D = 400, 64, a.leads, a.days
    z = np.load(os.path.join(a.cache_dir, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(a.cache_dir, "mask.npy")).astype(bool)
    nc = int(mask.sum())
    X = np.memmap(os.path.join(a.cache_dir, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    cz = np.load(os.path.join(a.cache_dir, a.clim_file))
    clim = cz["clim"]
    start = dt.date(1961, 1, 1)
    doy = np.array([doy_index(start + dt.timedelta(days=i)) for i in range(t_end)])
    xs = (np.asarray(X[:t_end], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
    A = np.nan_to_num((xs - clim[doy])[:, :, mask]).astype(np.float32)          # never past the end of val
    del xs
    Ai = A
    if a.input_dyn:
        Xi = np.memmap(os.path.join(a.cache_dir, a.input_dyn), mode="r", dtype=np.float32, shape=(T, C, H, W))
        xi = (np.asarray(Xi[:t_end], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
        Ai = np.nan_to_num((xi - clim[doy])[:, :, mask]).astype(np.float32)
        del xi
    csA = np.concatenate([np.zeros((1,) + Ai.shape[1:]), np.cumsum(Ai, axis=0, dtype=np.float64)])
    K0 = int(cz["persist_k"])
    pm = [int(n) for n in cz["persist_means"]]
    pw, pb = cz["persist_w"].astype(np.float32), cz["persist_b"].astype(np.float32)
    tpcs = cz["tele_pcs"].astype(np.float32)
    tw = cz["tele_w"][:, :Q][:, :, :, mask].astype(np.float32)                    # [C, Q, K, nc]
    tb = cz["tele_b"][:, :Q][:, :, mask].astype(np.float32)

    def prior(t0s):
        out = np.zeros((len(t0s), Q, C, nc), dtype=np.float32)
        for i0 in range(0, len(t0s), 500):
            t = t0s[i0:i0 + 500]
            Fx = np.concatenate([np.stack([Ai[s - K0:s] for s in t])] +
                                [((csA[t] - csA[t - n]) / n)[:, None].astype(np.float32) for n in pm], axis=1)
            per = np.einsum("nfcm,cpf->npcm", Fx, pw[:, :Q]) + pb[:, :Q].T[None, :, :, None]
            tel = np.einsum("nk,cpkm->npcm", tpcs[t], tw) + tb.transpose(1, 0, 2)[None]
            out[i0:i0 + 500] = per + tel
        return out

    o_tr = np.arange(L, t_train - Q + 1)                       # training-span origins (targets inside train)
    o_va = np.arange(t_train, t_end - Q + 1)                   # later origins (validation, or test when filling to the end)
    sel_file = a.prior_table or a.origins_table
    if sel_file:
        zsel = np.load(os.path.join(a.cache_dir, sel_file))
        o_tr = o_tr[np.isin(o_tr, zsel["t0"].astype(np.int64))]
        print(f"[origins] fit on the {len(o_tr)} training-span origins that are starts of {sel_file}", flush=True)
    Y_tr = np.stack([A[t:t + Q] for t in o_tr]) - prior(o_tr)  # residual of the prior [N, Q, C, nc]
    if a.prior_table:
        tpos = {int(t): i for i, t in enumerate(zsel["t0"])}
        ptab = zsel["table"]                                    # read once (every NpzFile access decompresses again)
        Y_tr = Y_tr - np.stack([ptab[tpos[int(t)]][:Q][:, :, mask].astype(np.float32) for t in o_tr])

    box = torch.from_numpy(np.load(os.path.join(a.cache_dir, a.box), mmap_mode="r")[:t_end].astype(np.float16)).to(dev)
    he, we = box.shape[2], box.shape[3]
    grid = np.zeros((t_end, C, H, W), dtype=np.float32)
    grid[:, :, mask] = Ai
    if a.no_local:
        grid[:] = 0.0
    grid = torch.from_numpy(grid).to(dev)
    ang = 2 * np.pi * doy / 365.0
    cal = torch.from_numpy(np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)).to(dev)
    Yt = torch.from_numpy(Y_tr.reshape(len(o_tr), -1)).to(dev)
    pos = {int(t): i for i, t in enumerate(o_tr)}

    natb = None
    if a.nat_box:
        natb = torch.from_numpy(np.load(os.path.join(a.cache_dir, a.nat_box), mmap_mode="r")[:t_end].astype(np.float16)).to(dev)
    nat_dims = (natb.shape[1], natb.shape[2], natb.shape[3]) if natb is not None else (0, 0, 0)

    def inputs(t0):
        t0 = torch.as_tensor(t0, device=dev)
        e = torch.stack([box[t0 - d] for d in range(1, D + 1)], dim=1).float().flatten(1, 2)
        if natb is None:
            return e, grid[t0 - 1], cal[t0]
        return e, grid[t0 - 1], cal[t0], natb[t0 - 1].float()

    def predict(model, t0s):
        model.eval()
        outs = []
        with torch.no_grad():
            for i0 in range(0, len(t0s), 512):
                outs.append(model(*inputs(t0s[i0:i0 + 512])))
        return torch.cat(outs)

    def fit(fit_o, stop_o, seed):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        model = Probe(D * box.shape[1], H, W, he, we, Q * C * nc, a.width, a.dropout, *nat_dims,
                      decoder=a.decoder, mask=mask, q=Q).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        fi = np.array([pos[int(t)] for t in fit_o])
        si = np.array([pos[int(t)] for t in stop_o])
        best, state, bad = float("inf"), None, 0
        for _ in range(a.epochs):
            model.train()
            perm = np.random.permutation(len(fi))
            for i0 in range(0, len(perm), a.batch):
                idx = fi[perm[i0:i0 + a.batch]]
                loss = ((model(*inputs(o_tr[idx])) - Yt[idx]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            vl = float(((predict(model, o_tr[si]) - Yt[si]) ** 2).mean())
            if vl < best - 1e-6:
                best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(state)
        return model

    if ins is not None:
        insample_table(a, ins, Probe, D, box, H, W, he, we, Q, C, nc, nat_dims, mask, dev, predict, o_tr, o_va, Y_tr, A, prior,
                       t_end, t_start)
        return

    seeds = [int(s) for s in a.seeds.split(",")]
    gap = Q + D + 15
    table = np.zeros((t_end - Q + 1, Q, C, H, W), dtype=np.float16)

    # out-of-fold forecasts on the training span
    oof = np.zeros((len(o_tr), Q, C, nc), dtype=np.float32)
    for k, held in enumerate(np.array_split(np.arange(len(o_tr)), a.folds)):
        lo, hi = o_tr[held[0]], o_tr[held[-1]]
        pool = o_tr[(o_tr < lo - gap) | (o_tr > hi + gap)]
        n_stop = len(pool) // 10                                # early stopping on the pool's last 10% (in time)
        stop_o = pool[-n_stop:]
        fit_o = pool[pool < stop_o[0] - gap]
        preds = [predict(fit(fit_o, stop_o, s), o_tr[held]).cpu().numpy() for s in seeds]
        oof[held] = np.mean(preds, axis=0).reshape(len(held), Q, C, nc)
        print(f"[fold {k}] origins {lo}..{hi}: fit {len(fit_o)}, stop {len(stop_o)}, {time.time() - t_start:.0f}s", flush=True)
    for i, t in enumerate(o_tr):
        g = np.zeros((Q, C, H, W), dtype=np.float32)
        g[:, :, mask] = oof[i]
        table[t] = g.astype(np.float16)
    skill_oof = 1 - ((Y_tr - oof) ** 2).mean(axis=(0, 3)) / (Y_tr ** 2).mean(axis=(0, 3))   # [Q, C]

    # validation origins: ensemble fitted on the training span, early stopping on its last 3 years (as the probe)
    inner_lo = t_train - 3 * 365
    fit_o = o_tr[o_tr <= inner_lo - 15 - Q]
    stop_o = o_tr[o_tr >= inner_lo]
    models = [fit(fit_o, stop_o, s) for s in seeds]
    pv = np.mean([predict(m, o_va).cpu().numpy() for m in models], axis=0).reshape(len(o_va), Q, C, nc)
    for i, t in enumerate(o_va):
        g = np.zeros((Q, C, H, W), dtype=np.float32)
        g[:, :, mask] = pv[i]
        table[t] = g.astype(np.float16)

    cfg = dict(vars(a), filled_until=int(o_va[-1]), t_train=t_train, t_end=t_end,
               oof_skill_by_lead_var=np.round(skill_oof, 4).tolist(), minutes=round((time.time() - t_start) / 60, 1))
    out = os.path.join(a.cache_dir, a.out)
    np.savez(out, table=table, filled_until=np.asarray(int(o_va[-1]), dtype=np.int64), cfg=np.asarray(json.dumps(cfg)))
    torch.save({"cfg": cfg, "states": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models]}, out + ".models.pt")
    print(f"[done] {out}: table {table.shape} float16, filled up to t0={int(o_va[-1])}; out-of-fold residual skill by "
          f"lead (rows) and variable: {np.round(skill_oof, 3).tolist()}; {cfg['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
