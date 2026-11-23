"""R15 summary (paper B): forecast skill and satellite value against gauge density, validation only.

Levels: G0 full network (final decoder and its satellite variant, exp_record/sat and r15/DENSE_djk), G1 sparse networks
(r15/G1s<step>_<grid>.json, step 2 and 4), G2 no recent gauge observations (r15/EB3_<grid>.json). Per grid and level:
MSE of the forecast without satellites, satellite gain (MSE with minus without, 95% start-bootstrap interval) and the
retraining difference of the same level (seeds 3-5 minus 0-2). Prints a table and writes r15/gauge_density_summary.json.

  python summarize_gauge_density.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
R15 = os.path.join(ROOT, "exp_record", "r15")
SAT = os.path.join(ROOT, "exp_record", "sat")
GRIDS = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
GROUPS = ["d1", "d2-3", "d4-7", "d8-15", "d1-15"]


def level_g0(g):
    if g == "djk":
        d = json.load(open(os.path.join(R15, "DENSE_djk.json")))
        r, b = d["results"], d["bootstrap_vs_ref"]
        return dict(mse=r["simple_terrain.npz"]["mse"], sat={k: b["simple_terrain_sat1.npz"][k] for k in GROUPS},
                    rep={k: b["simple_terrain_rep.npz"][k] for k in GROUPS}, none=r["none"]["mse"])
    d1 = json.load(open(os.path.join(SAT, f"DENSE_sat1_{g}.json")))
    dr = json.load(open(os.path.join(SAT, f"DENSE_rep_{g}.json")))
    rep = dr["bootstrap_vs_ref"]["simple_terrain.npz"]                    # seeds 0-2 minus 3-5: flip the sign
    rep = {k: dict(rep[k], diff=-rep[k]["diff"]) for k in GROUPS}
    return dict(mse=d1["results"]["simple_terrain.npz"]["mse"], sat={k: d1["bootstrap_vs_ref"]["simple_terrain_sat1.npz"][k] for k in GROUPS},
                rep=rep, none=None)


def level_file(path, pre):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    r, b = d["results"], d["bootstrap_vs_ref"]
    return dict(mse=r[f"r15/{pre}_nosat.npz"]["mse"], sat={k: b[f"r15/{pre}_sat.npz"][k] for k in GROUPS},
                rep={k: b[f"r15/{pre}_rep.npz"][k] for k in GROUPS}, none=r["none"]["mse"])


def main():
    out = {}
    for g in GRIDS:
        out[g] = {"G0": level_g0(g),
                  "G1s2": level_file(os.path.join(R15, f"G1s2_{g}.json"), "g1s2"),
                  "G1s4": level_file(os.path.join(R15, f"G1s4_{g}.json"), "g1s4"),
                  "G1s8": level_file(os.path.join(R15, f"G1s8_{g}.json"), "g1s8"),
                  "G2": level_file(os.path.join(R15, f"EB3_{g}.json"), "g2")}
    for grp in ("d1", "d1-15"):
        print(f"\n== {grp}: MSE without satellites | satellite gain x1e3 [CI] | retraining diff x1e3")
        for g in GRIDS:
            row = []
            for lv in ("G0", "G1s2", "G1s4", "G1s8", "G2"):
                x = out[g][lv]
                if x is None:
                    row.append(f"{lv}: -")
                    continue
                s = x["sat"][grp]
                row.append(f"{lv}: {x['mse'][grp]:.4f} | {1e3 * s['diff']:+.1f} [{1e3 * s['ci95'][0]:+.1f},{1e3 * s['ci95'][1]:+.1f}] | "
                           f"{1e3 * x['rep'][grp]['diff']:+.1f}")
            print(f"{g:9s} " + "  ||  ".join(row))
    for lv in ("G0", "G1s2", "G1s4", "G1s8", "G2"):
        reps = [out[g][lv]["rep"]["d1-15"]["diff"] for g in GRIDS if out[g][lv] is not None]
        if reps:
            print(f"{lv}: 2 x RMS of retraining differences (d1-15) = {2e3 * np.sqrt(np.mean(np.square(reps))):.2f} e-3 over {len(reps)} grids")
    json.dump(out, open(os.path.join(R15, "gauge_density_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
