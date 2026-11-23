"""
GEFS cell expert: static-conditioned, cell-shared decoder on the NWP forecast modality (the place where the
static terrain statistics act on the forecast).

For (start t0, lead k, cell c) one shared MLP predicts the residual left by climatology + frozen linear terms +
ERA5-CNN + GEFS-MOS for the 3 variables from
  - the cell's GEFS anomalies (bilinear from 1 degree, raw and 3x3-smoothed, 6 channels) at leads k-1, k, k+1;
  - the base forecast anomaly and the MOS term at lead k, the cell's last observed anomaly and 7-day mean;
  - a context vector of the whole GEFS field and the last local anomaly grid (small CNN, as the CNN expert);
  - lead embedding, target day of year;
  - a static embedding of the cell, --static: none | id (free embedding per cell) | terrain (19 DEM statistics
    + lat/lon).
Weights are shared over cells (167x the samples of a per-cell fit), so static attributes are the only way the
decoder can tell cells apart. Fitting, folds and outputs as scripts/build_gefs_cnn_expert.py (table = MOS + cell).

  python -I scripts/build_gefs_cell_expert.py --cache_dir data/grid_cache_finetune --fit_ratio 0.7 \
      --gefs_dir /root/autodl-tmp/gefs_r2 --mos gefs_mos.npz --static terrain --out gefs_cell.npz
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

D0 = dt.date(1961, 1, 1)
NLEAD = 15


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def windows(y0, y1, L, P, step):
    cand = np.arange(max(0, y0 - L), y1 - L - P + 1, step)
    return cand[(cand + L >= y0) & (cand + L + P <= y1)] + L


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def sat_anomaly(path, mask, t_fit, doy, sqrt=False, min_valid=200):
    """per-cell standardised anomaly of a daily satellite field [T, nc] against a fit-span harmonic climatology (NaN kept)"""
    S = np.load(path)[:, mask].astype(np.float64)
    if sqrt:
        S = np.sqrt(np.maximum(S, 0.0))
    Hm = harmonics(doy)
    fitd = np.arange(len(S)) < t_fit
    Z = np.full_like(S, np.nan)
    for j in range(S.shape[1]):
        v = fitd & np.isfinite(S[:, j])
        if v.sum() < min_valid:
            continue
        beta = np.linalg.lstsq(Hm[v], S[v, j], rcond=None)[0]
        r = S[:, j] - Hm @ beta
        Z[:, j] = r / (r[v].std() + 1e-6)
    return Z


def sat_features(Z, t0s, windows):
    """mean anomaly over the last m days before each start (available days only, 0 if none) + availability share of
    the shortest window -> [N, len(windows) + 1, nc]"""
    ok = np.isfinite(Z)
    cs = np.concatenate([np.zeros((1, Z.shape[1])), np.cumsum(np.where(ok, Z, 0.0), 0)])
    cv = np.concatenate([np.zeros((1, Z.shape[1])), np.cumsum(ok, 0)])
    out = []
    for t in t0s:
        f = []
        for m in windows:
            n = cv[t] - cv[t - m]
            f.append(np.where(n > 0, (cs[t] - cs[t - m]) / np.maximum(n, 1), 0.0))
        f.append((cv[t] - cv[t - windows[0]]) / windows[0])
        out.append(np.stack(f))
    return np.stack(out).astype(np.float32)


def smooth3(f):
    p = np.pad(f, [(0, 0)] * (f.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
    return sum(p[..., i:i + f.shape[-2], j:j + f.shape[-1]] for i in range(3) for j in range(3)) / 9.0


class CellNet(nn.Module):
    def __init__(self, cin, hg, wg, H, W, nc, fcell, static, mode, nvar=3, width=64, dropout=0.3):
        super().__init__()
        w = width
        self.mode = mode
        self.sdim = 0 if mode == "none" else 16
        if mode == "id":
            self.sid = nn.Embedding(nc, 16)
        elif mode != "none":
            self.register_buffer("static", static, persistent=False)
            self.smlp = nn.Sequential(nn.Linear(static.shape[1], 32), nn.GELU(), nn.Linear(32, 16))
        self.gefs = nn.Sequential(
            nn.Conv2d(cin, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, w, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.GELU(), nn.Flatten())
        self.local = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GELU(), nn.Flatten())
        self.lead = nn.Embedding(NLEAD, 16)
        with torch.no_grad():
            ng = self.gefs(torch.zeros(1, cin, hg, wg)).shape[1]
            nl = self.local(torch.zeros(1, 3, H, W)).shape[1]
        self.ctx = nn.Sequential(nn.Dropout(dropout), nn.Linear(ng + nl, 64), nn.GELU())
        self.no_ctx = False
        self.dec = nn.Sequential(nn.Linear(fcell + 64 + 16 + 2 + self.sdim, 192), nn.GELU(), nn.Dropout(dropout / 3),
                                 nn.Linear(192, 192), nn.GELU(), nn.Linear(192, nvar))
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, g, l, cal, lead, xc):
        """xc [B, nc, fcell] -> residual [B, nvar * nc] (variable-major, as the target layout [C, nc] flattened)"""
        B, nc = xc.shape[:2]
        if self.no_ctx:   # station-embedding network: no field context (Rasp & Lerch 2018 style)
            c = xc.new_zeros(B, 64)
        else:
            c = self.ctx(torch.cat([self.gefs(g), self.local(l)], 1))
        glob = torch.cat([c, self.lead(lead), cal], 1)[:, None].expand(-1, nc, -1)
        parts = [xc, glob]
        if self.mode == "id":
            parts.append(self.sid.weight[None].expand(B, -1, -1))
        elif self.mode != "none":
            parts.append(self.smlp(self.static)[None].expand(B, -1, -1))
        return self.dec(torch.cat(parts, -1)).transpose(1, 2).reshape(B, -1)


def interp_decoder(a, models, later, NLEAD_, C, nc, fcell, dev, Yt, GCp, BM, LastC, Cal, batch_inputs, static, chan_str,
                   clat, clon, terrain_path, mask):
    """What the cell-shared decoder uses, on the starts after the fit span (validation in the development caches):
    - permutation importance: MSE increase of the final forecast when one input group is shuffled across starts
      (terrain: across cells), by lead and variable; groups: forecast-model anomalies at lead k, at leads k-1 and
      k+1, all three, base forecast of the earlier terms, recent observations, season, terrain;
    - gradient sensitivity: mean d(output_v)/d(input feature) and mean |input x gradient| by lead, variable, feature;
    - terrain embedding of every cell (output of the static MLP), per seed."""
    rng = np.random.default_rng(0)
    li = torch.as_tensor(later, device=dev)
    Yl = Yt[li]                                                                     # [Nl, 15, C*nc]
    for m in models:
        m.eval()

    def run(group=None, ip=None, sperm=None):
        saved = None
        if sperm is not None:
            saved = [m.static for m in models]
            for m in models:
                m.static = static[torch.as_tensor(sperm, device=dev)]
        out = torch.zeros(len(later), NLEAD_, Yl.shape[-1], device=dev)
        with torch.no_grad():
            for i0 in range(0, len(later), 128):
                ii = li[i0:i0 + 128]
                jp = ii if ip is None else torch.as_tensor(ip[i0:i0 + 128], device=dev)
                for k in range(NLEAD_):
                    kk = torch.full_like(ii, k)
                    g_, l_, cal_, kk_, xc = batch_inputs(ii, kk)
                    if group in ("nwp_lead", "nwp_adjacent", "nwp_all", "base", "recent_obs"):
                        parts = [GCp[ii, kk], GCp[ii, kk + 1], GCp[ii, kk + 2], BM[ii, kk], LastC[ii]]
                        if group in ("nwp_adjacent", "nwp_all"):
                            parts[0], parts[2] = GCp[jp, kk], GCp[jp, kk + 2]
                        if group in ("nwp_lead", "nwp_all"):
                            parts[1] = GCp[jp, kk + 1]
                        if group == "base":
                            parts[3] = BM[jp, kk]
                        if group == "recent_obs":
                            parts[4] = LastC[jp]
                        xc = torch.cat(parts, 1).transpose(1, 2)
                    if group == "season":
                        cal_ = Cal[jp, kk]
                    out[i0:i0 + 128, k] = sum(m(g_, l_, cal_, kk_, xc) for m in models) / len(models)
        if saved is not None:
            for m, s in zip(models, saved):
                m.static = s
        return out

    def mse_lv(p):
        return ((p - Yl) ** 2).view(len(later), NLEAD_, C, nc).mean(dim=(0, 3)).cpu().numpy()

    mse0 = mse_lv(run())
    groups = ["nwp_lead", "nwp_adjacent", "nwp_all", "base", "recent_obs", "season"] + (["terrain"] if static is not None else [])
    imp = []
    for g in groups:
        reps = []
        for _ in range(a.perm_repeats):
            if g == "terrain":
                reps.append(mse_lv(run(sperm=rng.permutation(nc))) - mse0)
            else:
                reps.append(mse_lv(run(g, later[rng.permutation(len(later))])) - mse0)
        imp.append(np.mean(reps, 0))
        print(f"[interp] {g:12s} MSE increase d1 {imp[-1][0].mean():+.4f} | d2-3 {imp[-1][1:3].mean():+.4f} | "
              f"d4-7 {imp[-1][3:7].mean():+.4f} | d8-15 {imp[-1][7:].mean():+.4f}", flush=True)
    grads = np.zeros((NLEAD_, C, fcell))
    gxi = np.zeros((NLEAD_, C, fcell))
    for k in range(NLEAD_):
        acc = torch.zeros(C, fcell, device=dev)
        acc2 = torch.zeros(C, fcell, device=dev)
        for i0 in range(0, len(later), 128):
            ii = li[i0:i0 + 128]
            kk = torch.full_like(ii, k)
            g_, l_, cal_, kk_, xc = batch_inputs(ii, kk)
            xc = xc.detach().float().requires_grad_(True)
            out = sum(m(g_, l_, cal_, kk_, xc) for m in models) / len(models)    # [B, C*nc]
            for v in range(C):
                gr = torch.autograd.grad(out[:, v * nc:(v + 1) * nc].sum(), xc, retain_graph=v < C - 1)[0]   # [B, nc, f]
                acc[v] += gr.sum(dim=(0, 1))
                acc2[v] += (gr * xc.detach()).abs().sum(dim=(0, 1))
        grads[k] = (acc / (len(later) * nc)).cpu().numpy()
        gxi[k] = (acc2 / (len(later) * nc)).cpu().numpy()
    ch = [c.strip(" '[]") for c in chan_str.split(",")]
    gfe = [f"{c}{s}" for s in ("", "_s3") for c in ch]
    names = [f"{o}:{f}" for o in ("k-1", "k", "k+1") for f in gfe] + ["base_P", "base_T", "base_W", "mos_P", "mos_T", "mos_W",
                                                                        "obs1_P", "obs1_T", "obs1_W", "obs7_P", "obs7_T", "obs7_W"]
    names += [f"extra{i}" for i in range(fcell - len(names))]
    emb = np.zeros((0,))
    if static is not None:
        with torch.no_grad():
            emb = np.stack([m.smlp(static).cpu().numpy() for m in models])        # [S, nc, 16]
    ter = np.load(terrain_path).astype(np.float64)[:, mask].T
    os.makedirs(os.path.dirname(os.path.abspath(a.interp_out)), exist_ok=True)
    np.savez(a.interp_out, mse0=mse0, groups=np.array(groups), importance=np.stack(imp), grads=grads, gxi=gxi,
             features=np.array(names), embedding=emb, terrain=ter, lat=clat, lon=clon, starts=np.int64(len(later)))
    print(f"[interp] saved {a.interp_out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3_mix.npz")
    ap.add_argument("--mos", required=True, help="GEFS-MOS table npz in cache_dir (same starts)")
    ap.add_argument("--static", default="terrain", choices=["none", "id", "terrain"])
    ap.add_argument("--no_ctx", type=int, default=0, help="1 = drop the field-context branch (station-embedding network)")
    ap.add_argument("--mos_zero", type=int, default=0, help="1 = no MOS stage: fit the base residual directly (table = cell term only)")
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--sat_files", default="", help="satellite modality (build_sat_grid.py), comma list of sat_sm.npy and/or "
                                                    "sat_pr.npy in cache_dir: per-cell anomaly features at t0 added to the cell inputs")
    ap.add_argument("--sat_lag", type=int, default=1,
                    help="extra days of satellite lag: satellite days are UTC (00-24 UTC = 08-08 Beijing) while CN05.1 days end at "
                         "20 Beijing (12 UTC); the forecast is issued after CN05.1 day t0-1, so UTC day t0-1 would run 12 h into the "
                         "lead-1 target day. 1 = use satellite days up to t0-2 (ends 08 Beijing of day t0-1), leakage-free")
    ap.add_argument("--input_dyn", default="", help="ablation (R15 gauge density): observation field available at forecast "
                                                  "time (layout of X_dyn.dat) for the prior and the recent-anomaly inputs; "
                                                  "targets stay on X_dyn.dat")
    ap.add_argument("--no_obs", type=int, default=0, help="ablation (R15 EB3): 1 = no recent observed anomalies among the cell "
                                                      "inputs (gauge outage); use with a prior file whose linear terms are zero")
    ap.add_argument("--sat_windows", default="", help="override the satellite mean windows (days), e.g. 1; default 1,3,7 for "
                                                      "precipitation files ('pr' in the name), 3,30 otherwise")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump_split", choices=["", "val", "test"], default="")
    ap.add_argument("--dump_out", default="")
    ap.add_argument("--interp_out", default="", help="npz: input-group permutation importance, gradient sensitivities and "
                                                    "terrain embeddings of the final ensemble on the starts after the fit span")
    ap.add_argument("--save_models", default="", help="torch file for the final ensemble (starts after the fit span)")
    ap.add_argument("--perm_repeats", type=int, default=2)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    cd, L, P = a.cache_dir, 400, 64
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    nc = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X, dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    A = xs - clim[doy]
    Ai = A
    if a.input_dyn:
        Xi = np.memmap(os.path.join(cd, a.input_dyn), mode="r", dtype=np.float32, shape=(T, C, H, W))
        Ai = np.nan_to_num(((np.asarray(Xi, dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask]) - clim[doy]
    csA = np.concatenate([np.zeros((1,) + Ai.shape[1:]), np.cumsum(Ai, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"], cz["persist_b"]
    tw, tb, tp = cz["tele_w"][:, :, :, mask], cz["tele_b"][:, :, mask], cz["tele_pcs"]
    e5 = e5_fill = None
    if a.era5_table:
        z5 = np.load(os.path.join(cd, a.era5_table))
        e5, e5_fill = z5["table"], int(z5["filled_until"])
    zm = np.load(os.path.join(cd, a.mos))
    mos_t0, mos_tab = zm["t0"].astype(np.int64), zm["table"]
    mos_pos = {int(t): i for i, t in enumerate(mos_t0)}

    def base_anom(t):
        Fx = np.concatenate([Ai[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        if e5 is not None:
            if t > e5_fill:
                raise ValueError(f"ERA5-CNN table not filled for t0={t}")
            b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
        return b

    # ---- GEFS fields (box), anomalies against a harmonic climatology per channel, lead, grid point (fit span)
    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, fld = [], []
    for f in files:
        zg = np.load(f)
        x = zg["x"].astype(np.float32)
        if not np.isfinite(x).all():
            continue
        t = (dt.date.fromisoformat(str(zg["init"])) - D0).days + 1
        if t not in mos_pos:
            continue
        x[0] = np.sqrt(np.maximum(x[0], 0.0))
        t0g.append(t)
        fld.append(x.transpose(1, 0, 2, 3))                                       # [15, 6, hg, wg]
    t0g = np.array(t0g)
    order = np.argsort(t0g)
    t0g, fld = t0g[order], np.stack(fld)[order]                                   # [N, 15, 6, hg, wg]
    N, _, CG, hg, wg = fld.shape
    t_fit = int(T * a.fit_ratio)
    fit = (t0g + NLEAD - 1 < t_fit) & (t0g - K0 >= 0)
    tdoy = doy[t0g[:, None] + np.arange(NLEAD)[None]]                             # [N, 15]
    for k in range(NLEAD):
        Hk = harmonics(tdoy[:, k])
        Y = fld[:, k].reshape(N, -1).astype(np.float64)
        beta = np.linalg.lstsq(Hk[fit], Y[fit], rcond=None)[0]
        fld[:, k] = (Y - Hk @ beta).reshape(N, CG, hg, wg).astype(np.float32)
    sd = fld[fit].std(axis=(0, 1, 3, 4), keepdims=True) + 1e-6
    fld = fld / sd
    # GEFS at the cells (bilinear, raw and smoothed) and static cell attributes
    zg0 = np.load(files[0])
    glat, glon = zg0["lat"].astype(np.float64), zg0["lon"].astype(np.float64)
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    clat = np.broadcast_to(lat_v[:, None], (H, W))[mask]
    clon = np.broadcast_to(lon_v[None, :], (H, W))[mask]
    ry, rx = (glat[0] - clat) / (glat[0] - glat[1]), (clon - glon[0]) / (glon[1] - glon[0])
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    interp = lambda f: ((1 - wy) * (1 - wx) * f[..., r0, c0] + (1 - wy) * wx * f[..., r0, c0 + 1]
                        + wy * (1 - wx) * f[..., r0 + 1, c0] + wy * wx * f[..., r0 + 1, c0 + 1])
    gcell = np.concatenate([interp(fld), interp(smooth3(fld))], 2).astype(np.float32)   # [N, 15, 12, nc]
    static = None
    if a.static == "terrain":
        ter = np.load(os.path.join(cd, "terrain_stats.npy")).astype(np.float64)[:, mask].T      # [nc, 19]
        st = [np.nan_to_num(ter), clat[:, None], clon[:, None]]
        st = np.concatenate(st, 1)
        st = (st - st.mean(0)) / (st.std(0) + 1e-9)
        static = torch.from_numpy(st.astype(np.float32)).to(dev)
    print(f"[gefs] {N} starts ({int(fit.sum())} in the fit span), box {hg}x{wg}, {CG} channels", flush=True)

    base = np.stack([base_anom(t)[:NLEAD] for t in t0g])                          # [N, 15, C, nc]
    mos = np.stack([mos_tab[mos_pos[int(t)]][:, :, mask].astype(np.float64) for t in t0g])
    if a.mos_zero:
        mos[:] = 0.0
    target = (A[t0g[:, None] + np.arange(NLEAD)[None]] - base - mos).astype(np.float32)   # [N, 15, C, nc]

    # ---- tensors on the device; sample = (start i, lead k)
    G = torch.from_numpy(fld.astype(np.float16)).to(dev)                          # [N, 15, 6, hg, wg]
    pad = torch.zeros_like(G[:, :1])
    Gp = torch.cat([pad, G, pad], 1)                                               # lead k-1..k+1 -> index k..k+2
    loc = np.zeros((N, C, H, W), np.float32)
    loc[:, :, mask] = Ai[t0g - 1]
    Loc = torch.from_numpy(loc).to(dev)
    ang = 2 * np.pi * tdoy / 365.0
    Cal = torch.from_numpy(np.stack([np.sin(ang), np.cos(ang)], -1).astype(np.float32)).to(dev)   # [N, 15, 2]
    Yt = torch.from_numpy(target.reshape(N, NLEAD, -1)).to(dev)                   # [N, 15, C*nc]
    GC = torch.from_numpy(gcell).to(dev)                                           # [N, 15, 12, nc]
    GCp = torch.cat([torch.zeros_like(GC[:, :1]), GC, torch.zeros_like(GC[:, :1])], 1)
    BM = torch.from_numpy(np.concatenate([base, mos], 2).astype(np.float32)).to(dev)   # [N, 15, 6, nc]
    last = np.stack([Ai[t0g - 1], np.stack([(csA[t] - csA[t - 7]) / 7 for t in t0g])], 1).reshape(N, 2 * C, nc)
    if a.no_obs:
        last = last[:, :0]
    for sf in [x for x in a.sat_files.split(",") if x]:
        is_pr = "pr" in os.path.basename(sf)
        Zs = sat_anomaly(os.path.join(cd, sf), mask, t_fit, doy, sqrt=is_pr)
        wins = tuple(int(v) for v in a.sat_windows.split(",")) if a.sat_windows else ((1, 3, 7) if is_pr else (3, 30))
        fs = sat_features(Zs, t0g - a.sat_lag, wins)
        last = np.concatenate([last, fs], 1)
        print(f"[sat] {sf}: {fs.shape[1]} features (last satellite day t0-{1 + a.sat_lag}), availability at the starts "
              f"{float(fs[:, -1].mean()):.3f}", flush=True)
    LastC = torch.from_numpy(last.astype(np.float32)).to(dev)                      # [N, 6, nc]
    fcell = 3 * GC.shape[2] + BM.shape[2] + LastC.shape[1]

    def batch_inputs(ii, kk):
        g = torch.stack([Gp[ii, kk], Gp[ii, kk + 1], Gp[ii, kk + 2]], 1).flatten(1, 2).float()
        xc = torch.cat([GCp[ii, kk], GCp[ii, kk + 1], GCp[ii, kk + 2], BM[ii, kk], LastC[ii]], 1).transpose(1, 2)
        return g, Loc[ii], Cal[ii, kk], kk, xc

    def predict(model, idx):
        model.eval()
        out = torch.zeros(len(idx), NLEAD, Yt.shape[-1], device=dev)
        with torch.no_grad():
            for i0 in range(0, len(idx), 128):
                ii = torch.as_tensor(idx[i0:i0 + 128], device=dev)
                for k in range(NLEAD):
                    kk = torch.full_like(ii, k)
                    out[i0:i0 + 128, k] = model(*batch_inputs(ii, kk))
        return out

    def fit_model(fit_i, stop_i, seed):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        model = CellNet(3 * CG, hg, wg, H, W, nc, fcell, static, a.static, C, a.width, a.dropout).to(dev)
        model.no_ctx = bool(a.no_ctx)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        pairs = np.stack(np.meshgrid(fit_i, np.arange(NLEAD), indexing="ij"), -1).reshape(-1, 2)
        best, state, bad = float("inf"), None, 0
        for _ in range(a.epochs):
            model.train()
            perm = np.random.permutation(len(pairs))
            for i0 in range(0, len(perm), a.batch):
                pr = torch.as_tensor(pairs[perm[i0:i0 + a.batch]], device=dev)
                ii, kk = pr[:, 0], pr[:, 1]
                loss = ((model(*batch_inputs(ii, kk)) - Yt[ii, kk]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            vl = float(((predict(model, stop_i) - Yt[torch.as_tensor(stop_i, device=dev)]) ** 2).mean())
            if vl < best - 1e-6:
                best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(state)
        return model

    seeds = [int(s) for s in a.seeds.split(",")]
    fit_idx = np.where(fit)[0]
    gap_days = NLEAD + 15
    cnn = np.zeros((N, NLEAD, C * nc), np.float32)
    for f, held in enumerate(np.array_split(fit_idx, a.folds)):
        lo, hi = t0g[held[0]], t0g[held[-1]]
        pool = fit_idx[(t0g[fit_idx] < lo - gap_days) | (t0g[fit_idx] > hi + gap_days)]
        n_stop = max(len(pool) // 10, 1)
        stop_i, fit_i = pool[-n_stop:], pool[:-n_stop]
        fit_i = fit_i[t0g[fit_i] < t0g[stop_i[0]] - gap_days]
        preds = [predict(fit_model(fit_i, stop_i, s), held).cpu().numpy() for s in seeds]
        cnn[held] = np.mean(preds, 0)
        print(f"[fold {f}] starts {lo}..{hi}: fit {len(fit_i)}, stop {len(stop_i)}, {time.time() - t_start:.0f}s", flush=True)
    later = np.where(~fit)[0]
    if len(later):
        inner_lo = t_fit - 3 * 365
        stop_i = fit_idx[t0g[fit_idx] >= inner_lo]
        fit_i = fit_idx[t0g[fit_idx] < inner_lo - gap_days]
        models = [fit_model(fit_i, stop_i, s) for s in seeds]
        cnn[later] = np.mean([predict(m, later).cpu().numpy() for m in models], 0)
        if a.save_models:
            torch.save({"cfg": vars(a), "fcell": int(fcell), "nc": nc,
                        "states": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models]}, a.save_models)
            print(f"[models] saved {a.save_models}", flush=True)
        if a.interp_out:
            interp_decoder(a, models, later, NLEAD, C, nc, fcell, dev, Yt, GCp, BM, LastC, Cal, batch_inputs, static,
                           str(np.load(files[0])["channels"].tolist()), clat, clon, os.path.join(cd, "terrain_stats.npy"), mask)
    cnn = cnn.reshape(N, NLEAD, C, nc)
    y = target[fit]
    skill = [[round(float(1 - ((cnn[fit][:, k, v] - y[:, k, v]) ** 2).sum() / (y[:, k, v] ** 2).sum()), 3) for v in range(C)]
             for k in range(NLEAD)]
    print(f"[cell:{a.static}] out-of-fold residual skill over MOS by lead (rows) P/T/W: {skill}", flush=True)

    if a.out:
        tab = np.zeros((N, NLEAD, C, H, W), np.float16)
        tab[..., mask] = (mos + cnn).astype(np.float16)
        np.savez_compressed(os.path.join(cd, a.out), t0=t0g, table=tab, fit=fit, leads=np.arange(1, NLEAD + 1),
                            cfg=np.asarray(json.dumps(dict(vars(a), oof_skill=skill, minutes=round((time.time() - t_start) / 60, 1)))))
        print(f"[out] {os.path.join(cd, a.out)}: table {tab.shape} (MOS + cell expert)", flush=True)

    if a.dump_split and a.dump_out:
        t_a, t_b = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))
        y0, y1 = (t_a, t_b) if a.dump_split == "val" else (t_b, T)
        ws = windows(y0, y1, L, P, 100)
        pos = {int(t): i for i, t in enumerate(t0g)}
        miss = [int(t) for t in ws if int(t) not in pos]
        if miss:
            raise ValueError(f"GEFS missing for {len(miss)} {a.dump_split} starts, e.g. {miss[:3]}")
        idx = np.array([pos[int(t)] for t in ws])
        CL = np.stack([clim[doy[t:t + P]] for t in ws])
        TR = np.stack([xs[t:t + P] for t in ws])
        b = np.stack([base_anom(int(t)) for t in ws])
        b[:, :NLEAD] += mos[idx] + cnn[idx]
        f = CL + b
        f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0

        def full(Z):
            o = np.zeros(Z.shape[:-1] + (H, W), np.float32)
            o[..., mask] = Z
            return o
        msk = np.broadcast_to(mask[None, None, None], (len(ws), P, 1, H, W)).astype(np.uint8)
        np.savez_compressed(a.dump_out, pred=full(f).astype(np.float16), true=full(TR), mask=msk, clim=full(CL))
        print(f"[dump] {a.dump_split} {len(ws)} windows -> {a.dump_out}", flush=True)


if __name__ == "__main__":
    main()
