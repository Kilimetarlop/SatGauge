"""
Merge two ERA5-CNN expert tables by lead: leads 1..split from --a, leads split+1..Q from --b.
The split is chosen on the training span (inner validation of scripts/probe_era5_cnn.py), never on val/test.

  python scripts/merge_era5_cnn_tables.py --cache_dir data/grid_cache_finetune --a era5cnn_tele3.npz \
      --b era5cnn_tele3_wide.npz --split 3 --out era5cnn_tele3_mix.npz
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--a", required=True, help="table used for leads 1..split")
    ap.add_argument("--b", required=True, help="table used for the later leads")
    ap.add_argument("--split", type=int, default=3, help="leads 1..split from --a (inner-validation choice)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    za, zb = np.load(os.path.join(a.cache_dir, a.a)), np.load(os.path.join(a.cache_dir, a.b))
    ta, tb = za["table"], zb["table"]
    if ta.shape != tb.shape or int(za["filled_until"]) != int(zb["filled_until"]):
        raise ValueError(f"tables differ: {ta.shape} / {tb.shape}, filled {int(za['filled_until'])} / {int(zb['filled_until'])}")
    if not 0 < a.split < ta.shape[1]:
        raise ValueError(f"--split must lie in 1..{ta.shape[1] - 1}")
    out = ta.copy()
    out[:, a.split:] = tb[:, a.split:]
    cfg = {"merged": {"leads_1_to_split": a.a, "later_leads": a.b, "split": a.split},
           "cfg_a": json.loads(str(za["cfg"])), "cfg_b": json.loads(str(zb["cfg"]))}
    np.savez(os.path.join(a.cache_dir, a.out), table=out, filled_until=za["filled_until"], cfg=np.asarray(json.dumps(cfg)))
    print(f"[merge] {a.out}: leads 1..{a.split} from {a.a}, {a.split + 1}..{ta.shape[1]} from {a.b}; table {out.shape}")


if __name__ == "__main__":
    main()
