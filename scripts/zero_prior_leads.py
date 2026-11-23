"""
Copy a prior file with the persistence and teleconnection terms of one variable switched off from a given lead on
(the forecast there falls back to climatology). Used for precipitation beyond two weeks: its training-span
out-of-fold skill there is < 0.01 (scripts/build_prior_calibration.py) and daily precipitation is not
predictable beyond about two weeks.

  python scripts/zero_prior_leads.py --cache_dir data/grid_cache_finetune --clim_file clim_norm_tele3.npz \
      --var 0 --from_lead 15 --out clim_norm_tele3_p14.npz
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--clim_file", required=True)
    ap.add_argument("--var", type=int, default=0, help="0 = precipitation")
    ap.add_argument("--from_lead", type=int, default=15, help="first lead (1-based) forecast as climatology")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = dict(np.load(os.path.join(a.cache_dir, a.clim_file)))
    k = a.from_lead - 1
    for key in ("persist_w", "persist_b", "tele_w", "tele_b"):
        if key in z:
            arr = z[key].copy()
            arr[a.var, k:] = 0
            z[key] = arr
    note = {"source": a.clim_file, "var": a.var, "climatology_from_lead": a.from_lead}
    z["zeroed_leads"] = np.asarray(json.dumps(note))
    np.savez_compressed(os.path.join(a.cache_dir, a.out), **z)
    print(f"[zero] {a.out}: var {a.var} persistence + teleconnection terms set to 0 from lead {a.from_lead}")


if __name__ == "__main__":
    main()
