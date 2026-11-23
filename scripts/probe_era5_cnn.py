"""
Design probe: can a small CNN that reads the RAW regional ERA5 fields (plus the last local anomaly) add skill on
top of the linear prior (persistence + teleconnection, e.g. clim_norm_tele3.npz) for leads 1..Q?

Fitting and early stopping use the training span only (inner validation = its last 3 years, 15-day gap).
Scored once on the model's validation windows (step 100); test years are never read (arrays stop at t_val).
Inputs at forecast start t0 (first forecast day): ERA5 days t0-1..t0-D (00 UTC = 08 BJT, before the CN05.1 day
boundary), the local anomaly of day t0-1, and the day of year of t0. Target: anomaly - prior, leads 1..Q.

  python scripts/probe_era5_cnn.py --cache_dir data/grid_cache_finetune --clim_file clim_norm_tele3.npz \
      --out results/probe_era5_cnn.json
"""
import argparse
import datetime as dt
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


class Probe(nn.Module):
    def __init__(self, cin_e, H, W, he, we, nout, width=64, dropout=0.3, cin_n=0, hn=0, wn=0,
                 decoder="dense", mask=None, q=None):
        super().__init__()
        w = width
        self.era5 = nn.Sequential(
            nn.Conv2d(cin_e, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, w, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.GELU(), nn.Flatten())
        self.local = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GELU(), nn.Flatten())
        # optional regional observed field (national CN05.1 anomalies around the basin, day t0-1)
        self.nat = None
        if cin_n:
            self.nat = nn.Sequential(
                nn.Conv2d(cin_n, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(), nn.Flatten())
        with torch.no_grad():
            ne = self.era5(torch.zeros(1, cin_e, he, we)).shape[1]
            nl = self.local(torch.zeros(1, 3, H, W)).shape[1]
            nn_ = self.nat(torch.zeros(1, cin_n, hn, wn)).shape[1] if cin_n else 0
        self.decoder = None
        if decoder == "conv":
            # spatial decoder: hidden vector -> coarse (H/4, W/4) map -> two transposed convs -> Q*C maps on the grid
            if mask is None or q is None:
                raise ValueError("decoder='conv' needs the cell mask and the number of leads")
            self.q, self.cv = int(q), int(nout // (int(q) * int(mask.sum())))
            self.register_buffer("cell_mask", torch.as_tensor(mask, dtype=torch.bool), persistent=False)
            self.h4, self.w4 = H // 4, W // 4
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ne + nl + nn_ + 2, 256), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(256, 64 * self.h4 * self.w4), nn.GELU())
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(32, self.q * self.cv, 3, padding=1))
            nn.init.zeros_(self.decoder[-1].weight)   # starts exactly at the prior
            nn.init.zeros_(self.decoder[-1].bias)
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(ne + nl + nn_ + 2, 256), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(256, nout))
            nn.init.zeros_(self.head[-1].weight)   # starts exactly at the prior
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, e, l, c, n=None):
        parts = [self.era5(e), self.local(l), c]
        if self.nat is not None:
            parts.append(self.nat(n))
        h = self.head(torch.cat(parts, dim=1))
        if self.decoder is None:
            return h
        g = self.decoder(h.view(-1, 64, self.h4, self.w4))                     # [B, Q*C, H, W]
        g = g.view(g.size(0), self.q, self.cv, g.size(2), g.size(3))[..., self.cell_mask]   # [B, Q, C, nc]
        return g.flatten(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--clim_file", default="clim_norm_tele3.npz")
    ap.add_argument("--box", default="ctx_era5_box.npy")
    ap.add_argument("--nat_box", default="", help="optional regional CN05.1 anomaly field [T, C, h, w] (day t0-1)")
    ap.add_argument("--decoder", default="dense", choices=["dense", "conv"], help="output head")
    ap.add_argument("--aug_box", default="", help="larger ERA5 field the regional box is cut from (translation augmentation)")
    ap.add_argument("--aug_origin", default="5,7", help="row,col of the regional box inside --aug_box")
    ap.add_argument("--aug_shift", type=int, default=0, help="training crops shifted by U{-k..k} rows and cols")
    ap.add_argument("--init_ckpt", default="", help="start from a nationally pretrained expert (pretrain_era5_cnn_national.py)")
    ap.add_argument("--year_frac", type=float, default=1.0, help="learning-curve check: keep this fraction of the training years (random, fixed seed)")
    ap.add_argument("--leads", type=int, default=7)
    ap.add_argument("--days", type=int, default=3, help="ERA5 days t0-1..t0-days")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    meta = np.load(os.path.join(a.cache_dir, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train, t_val = int(T * 0.7), int(T * 0.85)
    L, P, Q, D = 400, 64, a.leads, a.days
    z = np.load(os.path.join(a.cache_dir, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(a.cache_dir, "mask.npy")).astype(bool)
    nc = int(mask.sum())
    X = np.memmap(os.path.join(a.cache_dir, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    cz = np.load(os.path.join(a.cache_dir, a.clim_file))
    clim = cz["clim"]
    start = dt.date(1961, 1, 1)
    doy = np.array([doy_index(start + dt.timedelta(days=i)) for i in range(t_val)])

    # anomalies and standardised values up to the end of val only
    xs = (np.asarray(X[:t_val], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
    A = np.nan_to_num((xs - clim[doy])[:, :, mask]).astype(np.float32)          # [t_val, C, nc]
    Xabs = np.nan_to_num(xs[:, :, mask]).astype(np.float32)
    del xs
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0, dtype=np.float64)])
    K0 = int(cz["persist_k"])
    pm = [int(n) for n in cz["persist_means"]]
    pw, pb = cz["persist_w"].astype(np.float32), cz["persist_b"].astype(np.float32)
    tpcs = cz["tele_pcs"].astype(np.float32)
    tw = cz["tele_w"][:, :, :, mask].astype(np.float32)                           # [C, P, K, nc]
    tb = cz["tele_b"][:, :, mask].astype(np.float32)                              # [C, P, nc]

    def prior(t0s, nlead):
        out = np.zeros((len(t0s), nlead, C, nc), dtype=np.float32)
        for i0 in range(0, len(t0s), 500):
            t = t0s[i0:i0 + 500]
            Fx = np.concatenate([np.stack([A[s - K0:s] for s in t])] +
                                [((csA[t] - csA[t - n]) / n)[:, None].astype(np.float32) for n in pm], axis=1)   # [n, F, C, nc]
            per = np.einsum("nfcm,cpf->npcm", Fx, pw[:, :nlead]) + pb[:, :nlead].T[None, :, :, None]
            tel = np.einsum("nk,cpkm->npcm", tpcs[t], tw[:, :nlead]) + tb[:, :nlead].transpose(1, 0, 2)[None]
            out[i0:i0 + 500] = per + tel
        return out

    # origins: training span (inner validation = last 3 years), validation windows of the model
    inner_lo = t_train - 3 * 365
    t0_tr = np.arange(L, inner_lo - 15 - Q + 1)
    if a.year_frac < 1.0:                                                       # random subset of whole years
        yrs = np.array([(dt.date(1961, 1, 1) + dt.timedelta(days=int(t))).year for t in t0_tr])
        uy = np.unique(yrs)
        keep_y = np.random.RandomState(123).choice(uy, max(1, int(round(a.year_frac * len(uy)))), replace=False)
        t0_tr = t0_tr[np.isin(yrs, keep_y)]
        print(f"[probe] learning-curve subset: {len(keep_y)} of {len(uy)} training years, {len(t0_tr)} origins", flush=True)
    t0_in = np.arange(inner_lo, t_train - Q + 1)
    cand = np.arange(max(0, t_train - L), t_val - L - P + 1, 100)
    va = cand[(cand + L >= t_train) & (cand + L + P <= t_val)]
    t0_va = va + L

    def target(t0s, nlead):
        return np.stack([A[t:t + nlead] for t in t0s]) - prior(t0s, nlead)        # residual of the prior

    Y_tr, Y_in = target(t0_tr, Q), target(t0_in, Q)
    pri_va = prior(t0_va, P)                                                     # all 64 leads
    print(f"[probe] origins: train {len(t0_tr)}, inner-val {len(t0_in)}, val windows {len(t0_va)}; "
          f"prep {time.time() - t_start:.0f}s", flush=True)

    # inputs on the device
    box = torch.from_numpy(np.load(os.path.join(a.cache_dir, a.box), mmap_mode="r")[:t_val].astype(np.float16)).to(dev)   # [t_val, 7, he, we]
    he, we = box.shape[2], box.shape[3]
    grid = np.zeros((t_val, C, H, W), dtype=np.float32)
    grid[:, :, mask] = A
    grid = torch.from_numpy(grid).to(dev)
    ang = 2 * np.pi * doy / 365.0
    cal = torch.from_numpy(np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)).to(dev)

    natb = None
    if a.nat_box:
        natb = torch.from_numpy(np.load(os.path.join(a.cache_dir, a.nat_box), mmap_mode="r")[:t_val].astype(np.float16)).to(dev)

    augb = None
    if a.aug_box and a.aug_shift > 0:                                           # translation augmentation source
        augb = torch.from_numpy(np.load(os.path.join(a.cache_dir, a.aug_box), mmap_mode="r")[:t_val].astype(np.float16)).to(dev)
        ar0, ac0 = [int(v) for v in a.aug_origin.split(",")]
        assert torch.equal(augb[1000, :, ar0:ar0 + he, ac0:ac0 + we], box[1000]), "--aug_origin does not match --box"

    def batch_inputs(t0, train=False):
        t0 = torch.as_tensor(t0, device=dev)
        if train and augb is not None:
            k = a.aug_shift
            dr = torch.randint(-k, k + 1, (len(t0),), device=dev).clamp(-ar0, augb.shape[2] - he - ar0)
            dc = torch.randint(-k, k + 1, (len(t0),), device=dev).clamp(-ac0, augb.shape[3] - we - ac0)
            full = augb[t0 - 1].float().unfold(2, he, 1).unfold(3, we, 1)       # [B, 7, nr, nc, he, we]
            e = full[torch.arange(len(t0), device=dev), :, ar0 + dr, ac0 + dc]
            if natb is None:
                return e, grid[t0 - 1], cal[t0]
            return e, grid[t0 - 1], cal[t0], natb[t0 - 1].float()
        e = torch.stack([box[t0 - d] for d in range(1, D + 1)], dim=1).float().flatten(1, 2)   # [B, D*7, he, we]
        if natb is None:
            return e, grid[t0 - 1], cal[t0]
        return e, grid[t0 - 1], cal[t0], natb[t0 - 1].float()

    nout = Q * C * nc
    Ytr_t = torch.from_numpy(Y_tr.reshape(len(t0_tr), -1)).to(dev)
    Yin_t = torch.from_numpy(Y_in.reshape(len(t0_in), -1)).to(dev)

    def predict(model, t0s):
        model.eval()
        outs = []
        with torch.no_grad():
            for i0 in range(0, len(t0s), 512):
                outs.append(model(*batch_inputs(t0s[i0:i0 + 512])))
        return torch.cat(outs)

    results = {"args": vars(a), "seeds": {}}
    ens_va, ens_in = [], []
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        model = Probe(D * box.shape[1], H, W, he, we, nout, a.width, a.dropout,
                      *((natb.shape[1], natb.shape[2], natb.shape[3]) if natb is not None else (0, 0, 0)),
                      decoder=a.decoder, mask=mask, q=Q).to(dev)
        if a.init_ckpt:                                                         # map the all-cell head onto the basin cells
            ck = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
            st = dict(ck["state"])
            hw = st["head.4.weight"].view(Q, C, H * W, -1)[:, :, torch.from_numpy(mask.reshape(-1))]
            st["head.4.weight"] = hw.reshape(Q * C * nc, -1)
            st["head.4.bias"] = st["head.4.bias"].view(Q, C, H * W)[:, :, torch.from_numpy(mask.reshape(-1))].reshape(-1)
            model.load_state_dict(st)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        best, best_state, bad, hist = float("inf"), None, 0, []
        base_in = float((Yin_t ** 2).mean())
        for ep in range(a.epochs):
            model.train()
            perm = np.random.permutation(len(t0_tr))
            tl = 0.0
            for i0 in range(0, len(perm), a.batch):
                idx = perm[i0:i0 + a.batch]
                loss = ((model(*batch_inputs(t0_tr[idx], train=True)) - Ytr_t[idx]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tl += float(loss) * len(idx)
            vl = float(((predict(model, t0_in) - Yin_t) ** 2).mean())
            hist.append((ep + 1, round(tl / len(perm), 5), round(vl, 5)))
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(best_state)
        p_in = predict(model, t0_in).cpu().numpy().reshape(len(t0_in), Q, C, nc)
        p_va = predict(model, t0_va).cpu().numpy().reshape(len(t0_va), Q, C, nc)
        ens_in.append(p_in); ens_va.append(p_va)
        results["seeds"][seed] = {"best_inner_mse": best, "inner_base": base_in,
                                  "inner_skill": 1 - best / base_in, "epochs": len(hist), "history": hist}
        print(f"[seed {seed}] epochs {len(hist)}, inner-val residual MSE {best:.5f} vs {base_in:.5f} "
              f"(skill {1 - best / base_in:+.4f})", flush=True)

    # scoring
    true_va = np.stack([Xabs[t:t + P] for t in t0_va])                           # [Nv, P, C, nc]
    clim_va = np.stack([clim[doy[t:t + P]][:, :, mask] for t in t0_va])

    def absf(an):
        f = clim_va + an
        f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0
        return f

    def val_mse(f):
        return float(((f - true_va) ** 2).mean(axis=(0, 1, 3)).mean())

    den = ((true_va - clim_va) ** 2).sum(axis=(0, 3))                             # [P, C]
    G = {"d1": slice(0, 1), "d2-3": slice(1, 3), "d4-7": slice(3, min(7, Q))}

    def msss(f):
        se = ((f - true_va) ** 2).sum(axis=(0, 3))
        return {g: [round(float(1 - se[s, v].sum() / den[s, v].sum()), 4) for v in range(C)] for g, s in G.items()}

    f_prior = absf(pri_va)
    an_ens = pri_va.copy()
    an_ens[:, :Q] += np.mean(ens_va, axis=0)
    f_ens = absf(an_ens)
    per_seed = []
    for p in ens_va:
        an = pri_va.copy(); an[:, :Q] += p
        per_seed.append(round(val_mse(absf(an)), 5))
    Yin_np = Y_in
    e_in = np.mean(ens_in, axis=0)
    inner = {g: [round(float(1 - ((Yin_np[:, s, v] - e_in[:, s, v]) ** 2).sum() / (Yin_np[:, s, v] ** 2).sum()), 4)
                 for v in range(C)] for g, s in G.items()}
    inner_mse_ens = float(((Yin_np - e_in) ** 2).mean())                         # selection criterion (training span)
    results.update(inner_mse_base=round(float((Yin_np ** 2).mean()), 6), inner_mse_ensemble=round(inner_mse_ens, 6),
                   val_mse_prior=round(val_mse(f_prior), 5), val_mse_probe_ensemble=round(val_mse(f_ens), 5),
                   val_mse_probe_per_seed=per_seed, val_msss_prior=msss(f_prior), val_msss_probe=msss(f_ens),
                   inner_val_residual_skill_ensemble=inner, minutes=round((time.time() - t_start) / 60, 1))
    print(json.dumps({k: v for k, v in results.items() if k not in ("seeds", "args")}, indent=1), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
