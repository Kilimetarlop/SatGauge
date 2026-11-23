"""
Crops of ctx_era5.npy (north-first 60N..0N x 60E..159E, 1.5 deg) used by the ERA5-CNN experts:
  ctx_era5_box.npy         rows 8..28,  cols 14..46 -> 48N..18N x 81E..129E   [T, 7, 21, 33]
  ctx_era5_wide.npy        rows 3..40,  cols 7..54  -> 55.5N..0N x 70.5E..141E [T, 7, 38, 48]
  ctx_era5_wide_pool2.npy  ctx_era5_wide averaged 2 x 2 (3 deg)               [T, 7, 19, 24]
(the same windows as the development cache)

  python scripts/crop_era5_boxes.py --cache_dir data/grid_cache_final
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    m = json.load(open(os.path.join(cd, "ctx_era5_meta.json"), encoding="utf-8"))
    x = np.load(os.path.join(cd, "ctx_era5.npy"), mmap_mode="r")
    T = x.shape[0]
    specs = {"box": (8, 29, 14, 47), "wide": (3, 41, 7, 55)}
    for name, (r0, r1, c0, c1) in specs.items():
        crop = np.ascontiguousarray(x[:, :, r0:r1, c0:c1]).astype(np.float16)
        np.save(os.path.join(cd, f"ctx_era5_{name}.npy"), crop)
        meta = {"T": m["T"], "train_span": m["train_span"], "start_date": m["start_date"], "rows": [r0, r1], "cols": [c0, c1],
                "lat_north": 60 - 1.5 * r0, "lat_south": 60 - 1.5 * (r1 - 1), "lon_west": 60 + 1.5 * c0, "lon_east": 60 + 1.5 * (c1 - 1),
                "valid": np.array(m["valid"], dtype=bool)[:, r0:r1, c0:c1].astype(int).tolist(), "source": "crop of ctx_era5.npy"}
        json.dump(meta, open(os.path.join(cd, f"ctx_era5_{name}_meta.json"), "w", encoding="utf-8"))
        print(f"[crop] ctx_era5_{name}.npy {crop.shape}, finite {bool(np.isfinite(crop).all())}", flush=True)
        if name == "wide":
            p = crop.astype(np.float32).reshape(T, crop.shape[1], 19, 2, 24, 2).mean(axis=(3, 5)).astype(np.float16)
            np.save(os.path.join(cd, "ctx_era5_wide_pool2.npy"), p)
            print(f"[crop] ctx_era5_wide_pool2.npy {p.shape}", flush=True)


if __name__ == "__main__":
    main()
