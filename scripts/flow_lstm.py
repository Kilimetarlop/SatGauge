"""
Streamflow forecasting at Baihe (Hanjiang, 59 115 km2, daily, 1982-2012) driven by the meteorological forecasts of
the multimodal model: how much does each forcing source improve the flow forecast, lead by lead?

An encoder-decoder LSTM reads the last --hist days of (log flow, basin precipitation, basin temperature, season) and,
for leads 1..P, the basin-mean precipitation and temperature of a forcing source:
    obs     observed future forcing (upper bound, not a forecast)
    clim    climatology of the meteorological model (no weather information)
    nogefs  forecast of the model without the NWP modality (climatology + persistence + teleconnection + ERA5-CNN)
    gefs    final forecast with the NWP modality (+ GEFS expert table, leads 1..15)
Each source gets its own LSTM trained with that kind of forcing on the same training starts (GEFS starts of the fit
span, where every source exists; the GEFS and ERA5 terms there are out-of-fold), so a forecast-trained model is
compared with forecast-trained models. Output: log flow; predicted as a correction of the last observed log flow.

Evaluation on every GEFS start in the chosen span (dense): NSE and KGE of daily flow, NSE of log flow, by lead group;
reference forecasts: persistence of the last observed flow and the daily flow climatology (fit span); paired
moving-block bootstrap of the flow MSE between sources. Basin weights: --weights (fraction of each 0.25 deg cell in the
HydroSHEDS basin, cos-lat weighted, normalised over valid cells).

  python scripts/flow_lstm.py --cache_dir data/grid_cache_finetune --flow_dir data/runoff_hanjiang \
      --weights basin_baihe_weights.npz --gefs_table gefs_split_full.npz --out results/FLOW_val.json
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

D0 = dt.date(1961, 1, 1)
SOURCES = ("obs", "clim", "nogefs", "gefs")
GROUPS = {"d1": (0, 1), "d2-3": (1, 3), "d4-7": (3, 7), "d8-15": (7, 15), "d16-30": (15, 30), "d31-64": (30, 64)}


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


class FlowNet(nn.Module):
    def __init__(self, nh, nf, hid=128, dropout=0.2):
        super().__init__()
        self.enc = nn.LSTM(nh, hid, batch_first=True)
        self.dec = nn.LSTM(nf, hid, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, xh, xf, last):
        _, hc = self.enc(xh)
        y, _ = self.dec(xf, hc)
        return last[:, None] + self.out(self.drop(y))[..., 0]


def scores(qf, qo, lf, lo):
    """qf, qo [N, L] flow (m3/s); lf, lo log flow -> NSE, KGE, NSE(log)"""
    e = qf - qo
    nse = 1 - (e ** 2).sum() / ((qo - qo.mean()) ** 2).sum()
    r = np.corrcoef(qf.ravel(), qo.ravel())[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (qf.std() / qo.std() - 1) ** 2 + (qf.mean() / qo.mean() - 1) ** 2)
    nsel = 1 - ((lf - lo) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    return float(nse), float(kge), float(nsel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--flow_dir", required=True, help="runoff_hanjiang dataset (X_cells.dat, time.npy, manifest.json)")
    ap.add_argument("--weights", default="basin_baihe_weights.npz")
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3_mix.npz")
    ap.add_argument("--gefs_table", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--eval_split", choices=["val", "test"], default="val")
    ap.add_argument("--hist", type=int, default=365)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--pretrain_obs", type=int, default=0,
                    help="1 = first train on observed forcing at every day of the fit span, then fine-tune per source")
    ap.add_argument("--perfect_prog", type=int, default=0,
                    help="1 (with --pretrain_obs 1) = drive the observed-forcing model with each source, no per-source training")
    ap.add_argument("--loss", choices=["log", "logq"], default="log",
                    help="log: MSE of standardised log flow; logq: + MSE of flow scaled by its fit-span std")
    ap.add_argument("--sat_sm", default="", help="satellite soil moisture on the grid (build_sat_grid.py sat_sm.npy in cache_dir): "
                                                 "basin-mean anomaly (5-day trailing mean of available days) + availability "
                                                 "added to the history inputs")
    ap.add_argument("--sat_lag", type=int, default=1, help="extra days of satellite lag (UTC satellite days vs the 20-20 Beijing "
                                                           "CN05.1 day; 1 = history day d carries satellite days up to d-1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    cd, P, Hh = a.cache_dir, a.P, a.hist
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit, t_b = int(T * a.train_ratio), int(T * (a.train_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    wb = np.load(os.path.join(cd, a.weights))["w"].astype(np.float64)[mask]          # [n], sums to 1
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    raw = np.nan_to_num(np.asarray(X, dtype=np.float64)[:, :, mask])                   # physical units [T, C, n]
    xs = (raw - mean[None, :, None]) / std[None, :, None]
    obs_b = np.einsum("tcn,n->tc", raw[:, :2], wb)                                     # basin precip (mm/d), temp (C)

    # flow series aligned to the grid day index
    man = json.load(open(os.path.join(a.flow_dir, "manifest.json"), encoding="utf-8"))
    TF = int(man["T"])
    F = np.memmap(os.path.join(a.flow_dir, "X_cells.dat"), mode="r", dtype=np.float32, shape=(TF, int(man["C"]), int(man["N_cells"])))
    logq = np.asarray(F[:, man["variables"].index("logq_m3s"), 0], dtype=np.float64)
    off = (dt.date.fromisoformat(man["time_start"]) - D0).days
    LQ = np.full(T, np.nan)
    LQ[off:off + TF] = logq
    f_end = off + TF                                                                  # first day without flow
    # test protection: development never reads flow at or after the end of the validation span
    if a.eval_split == "val":
        LQ[t_b:] = np.nan

    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"], cz["persist_b"]
    tw, tb, tp = cz["tele_w"][:, :, :, mask], cz["tele_b"][:, :, mask], cz["tele_pcs"]
    z5 = np.load(os.path.join(cd, a.era5_table))
    e5, e5_fill = z5["table"], int(z5["filled_until"])
    zg = np.load(os.path.join(cd, a.gefs_table))
    gtab, gpos = zg["table"], {int(t): i for i, t in enumerate(zg["t0"])}

    def forcing(t, src):
        """basin precip, temp for days t..t+P-1 [P, 2] from a source"""
        if src == "obs":
            return obs_b[t:t + P]
        cl = clim[doy[t:t + P]]
        f = cl.copy()
        if src in ("nogefs", "gefs"):
            Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
            b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
            b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
            if src == "gefs":
                g = gtab[gpos[t]][:, :, mask].astype(np.float64)
                b[:g.shape[0]] += g
            f = f + b
        f[:, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, 0] - floor0)) / 10.0
        phys = f[:, :2] * std[None, :2, None] + mean[None, :2, None]
        phys[:, 0] = np.maximum(phys[:, 0], 0.0)
        return np.einsum("pcn,n->pc", phys, wb)

    # starts: GEFS runs where all inputs exist
    g_t0 = np.array(sorted(gpos))
    ok = (g_t0 - Hh >= off) & (g_t0 <= e5_fill) & (g_t0 - K0 >= 0)
    tr = g_t0[ok & (g_t0 + P <= t_fit)]
    if a.eval_split == "val":
        ev = g_t0[ok & (g_t0 >= t_fit) & (g_t0 + P <= min(t_b, f_end))]
    else:
        ev = g_t0[ok & (g_t0 >= t_b) & (g_t0 + P <= f_end)]
    print(f"[flow] training starts {len(tr)} ({D0 + dt.timedelta(days=int(tr[0]))} .. {D0 + dt.timedelta(days=int(tr[-1]))}); "
          f"{a.eval_split} starts {len(ev)} ({D0 + dt.timedelta(days=int(ev[0]))} .. {D0 + dt.timedelta(days=int(ev[-1]))})", flush=True)

    # standardisation (fit span)
    fit_days = np.arange(off, t_fit)
    lq_m, lq_s = np.nanmean(LQ[fit_days]), np.nanstd(LQ[fit_days])
    pf_m, pf_s = obs_b[fit_days].mean(0), obs_b[fit_days].std(0)
    lq_clim = np.array([np.nanmean(LQ[fit_days][doy[fit_days] == d]) for d in range(365)])
    ang = 2 * np.pi * doy / 365.0
    sc = np.stack([np.sin(ang), np.cos(ang)], 1)

    sat_h = None
    if a.sat_sm:
        S = np.load(os.path.join(cd, a.sat_sm))[:, mask].astype(np.float64)                # [T, n]
        hk = np.stack([np.ones(T)] + [g(h * ang) for h in range(1, 4) for g in (np.cos, np.sin)], -1)
        Z = np.full_like(S, np.nan)
        for j in range(S.shape[1]):
            v = (np.arange(T) < t_fit) & np.isfinite(S[:, j])
            if v.sum() >= 200:
                r = S[:, j] - hk @ np.linalg.lstsq(hk[v], S[v, j], rcond=None)[0]
                Z[:, j] = r / (r[v].std() + 1e-6)
        okz = np.isfinite(Z)
        wv = (okz * wb[None]).sum(1)
        zb = np.where(wv >= 0.3, (np.where(okz, Z, 0.0) * wb[None]).sum(1) / np.maximum(wv, 1e-9), np.nan)
        okb = np.isfinite(zb)
        cs = np.concatenate([[0.0], np.cumsum(np.where(okb, zb, 0.0))])
        cv = np.concatenate([[0.0], np.cumsum(okb)])
        t_ = np.arange(1, T + 1)
        n5 = cv[t_] - cv[np.maximum(t_ - 5, 0)]
        sm5 = np.where(n5 > 0, (cs[t_] - cs[np.maximum(t_ - 5, 0)]) / np.maximum(n5, 1), 0.0)
        sat_h = np.stack([sm5, n5 / 5.0], 1)                                               # day d uses days d-4..d
        if a.sat_lag > 0:                                                                  # shift: day d uses d-4-lag..d-lag
            sat_h = np.concatenate([np.zeros((a.sat_lag, 2)), sat_h[:-a.sat_lag]], 0)
        fd = np.arange(off, t_fit)
        print(f"[flow] satellite soil moisture: basin availability {float(okb[fd].mean()):.3f} over the fit span, "
              f"{float(okb[t_fit:t_b].mean()):.3f} over validation", flush=True)

    def hist_inputs(t0s):
        out = []
        for t in t0s:
            d = np.arange(t - Hh, t)
            parts = [((LQ[d] - lq_m) / lq_s)[:, None], (obs_b[d] - pf_m) / pf_s, sc[d]]
            if sat_h is not None:
                parts.append(sat_h[d])
            out.append(np.concatenate(parts, 1))
        return np.stack(out).astype(np.float32)

    def fut_inputs(t0s, src):
        out = []
        for t in t0s:
            d = np.arange(t, t + P)
            out.append(np.concatenate([(forcing(int(t), src) - pf_m) / pf_s, sc[d], (np.arange(P) / P)[:, None]], 1))
        return np.stack(out).astype(np.float32)

    def targets(t0s):
        return np.stack([(LQ[t:t + P] - lq_m) / lq_s for t in t0s]).astype(np.float32)

    seeds = [int(s) for s in a.seeds.split(",")]
    srcs = [s for s in a.sources.split(",") if s]
    Xh_tr, Y_tr = torch.from_numpy(hist_inputs(tr)).to(dev), torch.from_numpy(targets(tr)).to(dev)
    Xh_ev = torch.from_numpy(hist_inputs(ev)).to(dev)
    last_tr, last_ev = Xh_tr[:, -1, 0], Xh_ev[:, -1, 0]
    if not torch.isfinite(Y_tr).all() or not torch.isfinite(Xh_tr).all():
        raise ValueError("missing flow inside the training windows")
    n_stop = max(len(tr) // 10, 1)
    fit_i, stop_i = np.arange(len(tr) - n_stop - P // 3), np.arange(len(tr) - n_stop, len(tr))   # last 10% in time stops

    q_scale = float(np.nanstd(np.exp(LQ[fit_days])))

    def loss_fn(pred, y):
        l = ((pred - y) ** 2).mean()
        if a.loss == "logq":
            qp = torch.exp(pred * lq_s + lq_m) / q_scale
            qy = torch.exp(y * lq_s + lq_m) / q_scale
            l = l + ((qp - qy) ** 2).mean()
        return l

    def train(net, Xh, Xf, Y, last, fit_idx, stop_idx, lr, epochs):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        best, state, bad = float("inf"), None, 0
        for ep in range(epochs):
            net.train()
            perm = np.random.permutation(fit_idx)
            for i0 in range(0, len(perm), a.batch):
                b = torch.as_tensor(perm[i0:i0 + a.batch], device=dev)
                loss = loss_fn(net(Xh[b], Xf[b], last[b]), Y[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                st = torch.as_tensor(stop_idx, device=dev)
                vl = float(loss_fn(net(Xh[st], Xf[st], last[st]), Y[st]))
            if vl < best - 1e-6:
                best, bad, state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        net.load_state_dict(state)
        return net

    pre_states = {}
    if a.pretrain_obs:
        all_t0 = np.arange(max(off + Hh, K0), t_fit - P + 1)
        Xh_all = torch.from_numpy(hist_inputs(all_t0)).to(dev)
        Xf_all = torch.from_numpy(fut_inputs(all_t0, "obs")).to(dev)
        Y_all = torch.from_numpy(targets(all_t0)).to(dev)
        ns = max(len(all_t0) // 10, 1)
        for seed in seeds:
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            net = FlowNet(Xh_all.shape[-1], Xf_all.shape[-1], a.hid).to(dev)
            net = train(net, Xh_all, Xf_all, Y_all, Xh_all[:, -1, 0], np.arange(len(all_t0) - ns - P), np.arange(len(all_t0) - ns, len(all_t0)), a.lr, a.epochs)
            pre_states[seed] = {k: v.clone() for k, v in net.state_dict().items()}
        print(f"[flow] pretrained on observed forcing at {len(all_t0)} daily starts, {time.time() - t_start:.0f}s", flush=True)
        del Xh_all, Xf_all, Y_all

    preds = {}
    for src in srcs:
        Xf_tr = torch.from_numpy(fut_inputs(tr, src)).to(dev)
        Xf_ev = torch.from_numpy(fut_inputs(ev, src)).to(dev)
        ens = []
        for seed in seeds:
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            net = FlowNet(Xh_tr.shape[-1], Xf_tr.shape[-1], a.hid).to(dev)
            lr = a.lr
            if seed in pre_states:
                net.load_state_dict(pre_states[seed])
                lr = a.lr * 0.3
            if not (a.perfect_prog and seed in pre_states):   # perfect prognosis: observed-forcing model, no fine-tuning
                net = train(net, Xh_tr, Xf_tr, Y_tr, last_tr, fit_i, stop_i, lr, a.epochs)
            net.eval()
            with torch.no_grad():
                ens.append(net(Xh_ev, Xf_ev, last_ev).cpu().numpy())
        preds[src] = np.mean(ens, 0) * lq_s + lq_m                                     # log flow [N, P]
        print(f"[flow] {src}: trained {len(seeds)} seeds, {time.time() - t_start:.0f}s", flush=True)

    lo = np.stack([LQ[t:t + P] for t in ev])
    if not np.isfinite(lo).all():
        raise ValueError("missing flow in the evaluation windows")
    np.savez_compressed(a.out.replace(".json", "_pred.npz"), t0=ev, y_log=lo, **{f"log_{k}": v for k, v in preds.items()})
    preds["persistence"] = np.repeat(LQ[ev - 1][:, None], P, axis=1)
    preds["flow climatology"] = np.stack([lq_clim[doy[t:t + P]] for t in ev])
    qo = np.exp(lo)
    res = {}
    for name, lf in preds.items():
        qf = np.exp(lf)
        res[name] = {g: dict(zip(("nse", "kge", "nse_log"), [round(x, 4) for x in scores(qf[:, s:e], qo[:, s:e], lf[:, s:e], lo[:, s:e])]))
                     for g, (s, e) in GROUPS.items()}
        res[name]["all"] = dict(zip(("nse", "kge", "nse_log"), [round(x, 4) for x in scores(qf, qo, lf, lo)]))
    # paired moving-block bootstrap of the flow MSE between sources
    rng = np.random.default_rng(0)
    N = len(ev)
    nb = int(np.ceil(N / a.block))
    idx = (rng.integers(0, N - a.block + 1, size=(2000, nb))[:, :, None] + np.arange(a.block)[None, None]).reshape(2000, -1)[:, :N]
    boot = {}
    pairs = [("gefs", "nogefs"), ("nogefs", "clim"), ("gefs", "clim"), ("gefs", "persistence"), ("obs", "gefs")]
    for x, y in pairs:
        if x not in preds or y not in preds:
            continue
        d = (np.exp(preds[x]) - qo) ** 2 - (np.exp(preds[y]) - qo) ** 2                # [N, P]
        boot[f"{x} - {y}"] = {}
        for g, (s, e) in list(GROUPS.items()) + [("all", (0, P))]:
            per = d[:, s:e].mean(1)
            bs = per[idx].mean(1)
            boot[f"{x} - {y}"][g] = {"diff_mse_q": round(float(per.mean()), 1),
                                     "ci95": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                                     "p_not_better": round(float((bs >= 0).mean()), 4)}
    print(f"\n{a.eval_split}: NSE of daily flow by lead group (KGE in brackets); {N} starts")
    for name, r in res.items():
        print(f"  {name:18s} " + " | ".join(f"{g} {r[g]['nse']:+.3f}({r[g]['kge']:+.2f})" for g in list(GROUPS) + ["all"]))
    print("NSE of log flow:")
    for name, r in res.items():
        print(f"  {name:18s} " + " | ".join(f"{g} {r[g]['nse_log']:+.3f}" for g in list(GROUPS) + ["all"]))
    print("paired moving-block bootstrap, flow MSE difference (m3/s)^2 [95% CI], P(first not better):")
    for k, b in boot.items():
        print(f"  {k:20s} " + " | ".join(f"{g} {b[g]['diff_mse_q']:+.0f} [{b[g]['ci95'][0]:+.0f},{b[g]['ci95'][1]:+.0f}] p={b[g]['p_not_better']:.3f}"
                                          for g in list(GROUPS) + ["all"]))
    json.dump({"split": a.eval_split, "starts": N, "train_starts": int(len(tr)), "results": res, "bootstrap": boot,
               "cfg": vars(a), "minutes": round((time.time() - t_start) / 60, 1)}, open(a.out, "w"), indent=1)
    print(f"[flow] saved {a.out}")


if __name__ == "__main__":
    main()
