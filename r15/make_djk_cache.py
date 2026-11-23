"""R15: corrected Danjiangkou grid cache for paper B (validation only).

The Hanjiang-rectangle region cache (regions/hanjiang, 12x24 at 0.25 deg, all 288 land cells) restricted to the 144 cells
whose 15-arc-s HydroSHEDS Danjiangkou share is >= 0.5 (mask_djk.npy, computed locally from HydroFM
basins_hydrosheds.npz). Large inputs are symlinked; mask.npy, dyn_norm.npz (training span over the masked cells, as
scripts/build_region_cache.py), meta.npy and region_meta.json are written. The model pipeline then runs as for any region.

  python -I make_djk_cache.py --src /root/autodl-tmp/TimeDART/data/regions/hanjiang --mask mask_djk.npy \
      --out /root/autodl-tmp/TimeDART/data/regions/djk
"""
import argparse
import json
import os

import numpy as np

LINK = ["X_dyn.dat", "ctx_era5.npy", "ctx_era5_box.npy", "ctx_era5_meta.json", "ctx_national.npy",
        "ctx_national_meta.json", "lat_vals.npy", "lon_vals.npy", "terrain_stats.npy", "sat_pr.npy", "sat_sm.npy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in LINK:
        s = os.path.realpath(os.path.join(a.src, f))
        if not os.path.exists(s):
            raise FileNotFoundError(s)
        d = os.path.join(a.out, f)
        if os.path.lexists(d):
            os.remove(d)
        os.symlink(s, d)
    meta = np.load(os.path.join(a.src, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    land = np.load(os.path.join(a.src, "mask.npy")).astype(bool)
    m = np.load(a.mask).astype(bool)
    if m.shape != (H, W) or (m & ~land).any():
        raise ValueError(f"mask {m.shape} does not fit the {H}x{W} land mask")
    X = np.memmap(os.path.join(a.src, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    t_train = int(T * a.train_ratio)
    v = np.asarray(X[:t_train])[:, :, m]
    if not np.isfinite(v).all():
        raise ValueError(f"{int((~np.isfinite(v)).sum())} missing values inside the training span")
    mean, std = v.mean(axis=(0, 2)), v.std(axis=(0, 2))
    np.savez(os.path.join(a.out, "dyn_norm.npz"), mean=mean.astype(np.float32), std=std.astype(np.float32))
    np.save(os.path.join(a.out, "mask.npy"), m.astype(np.uint8))
    np.save(os.path.join(a.out, "meta.npy"), meta)
    rm = json.load(open(os.path.join(a.src, "region_meta.json"), encoding="utf-8"))
    rm.update(valid_cells=int(m.sum()), dyn_norm_mean=mean.tolist(), dyn_norm_std=std.tolist(),
              mask_source="Danjiangkou catchment (HydroFM basins_hydrosheds.npz, HydroSHEDS 15 arc-s), cell share >= 0.5",
              parent_cache=os.path.realpath(a.src))
    json.dump(rm, open(os.path.join(a.out, "region_meta.json"), "w"), indent=1)
    print(f"[djk] {a.out}: {int(m.sum())} cells; dyn_norm mean {np.round(mean, 4).tolist()} std {np.round(std, 4).tolist()}")


if __name__ == "__main__":
    main()
