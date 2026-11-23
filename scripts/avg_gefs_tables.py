"""
Average GEFS expert tables (same starts, each = MOS + its own expert) into one table, and optionally average the
matching run.py-format forecast dumps. Used for the cell + CNN expert combination.

  python -I scripts/avg_gefs_tables.py --cache_dir data/grid_cache_finetune --tables a.npz,b.npz --out ab.npz \
      --dumps da.npz,db.npz --dump_out dab.npz
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dumps", default="")
    ap.add_argument("--dump_out", default="")
    a = ap.parse_args()
    zs = [np.load(os.path.join(a.cache_dir, t)) for t in a.tables.split(",")]
    for z in zs[1:]:
        if not np.array_equal(z["t0"], zs[0]["t0"]):
            raise ValueError("tables have different forecast starts")
    tab = np.mean([z["table"].astype(np.float32) for z in zs], 0).astype(np.float16)
    np.savez_compressed(os.path.join(a.cache_dir, a.out), t0=zs[0]["t0"], table=tab, fit=zs[0]["fit"],
                        leads=zs[0]["leads"], sources=np.array(a.tables))
    print(f"[avg] {a.out}: table {tab.shape} = mean of {a.tables}")
    if a.dumps and a.dump_out:
        ds = [np.load(d) for d in a.dumps.split(",")]
        for d in ds[1:]:
            if np.abs(d["true"] - ds[0]["true"]).max() > 1e-5:
                raise ValueError("dumps cover different windows")
        pred = np.mean([d["pred"].astype(np.float32) for d in ds], 0).astype(np.float16)
        np.savez_compressed(a.dump_out, pred=pred, true=ds[0]["true"], mask=ds[0]["mask"], clim=ds[0]["clim"])
        print(f"[avg] dump -> {a.dump_out}")


if __name__ == "__main__":
    main()
