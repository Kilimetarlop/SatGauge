# v68c (R15 EB1, paper B): day-boundary leak dose-response. ERA5 6-hourly precipitation and water vapour summed over
# 24-h windows ending E h after the end of the CN05.1 day (overlap with the lead-1 target max(0, E) h), given to the
# final decoder as an extra cell modality (1-day window, lag 0). Validation only.
import os

ROOT = "/root/autodl-tmp/TimeDART"
PY = "/root/miniconda3/bin/python"
DLPY = "/root/autodl-tmp/dlenv/bin/python"
G = "/root/autodl-tmp/gefs_r2"
REG = f"{ROOT}/data/regions"
RES = f"{ROOT}/results/r15"
LOG = f"{ROOT}/logs/r15"
E5DIR = "/root/autodl-tmp/era5_wb2_dl"
E5 = "era5cnn_tele3.npz"
DEC = f"--fit_ratio 0.7 --gefs_dir {G} --era5_table {E5} --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1"
OFFS = [-12, -6, 0, 6, 12, 18]
GRIDS = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
lines = ["# v68c R15 EB1: leak dose-response with controlled ERA5 day windows (paper-B grids); validation only"]


def q(name, cmd, done, mem=None, gpu=None, after=()):
    s = name
    if mem:
        s += f" @mem={mem}"
    if gpu:
        s += f" @gpu={gpu}"
    if after:
        s += " @after=" + ",".join(after)
    s += f" @done={done} cd code && {cmd}"
    lines.append(s)


q("E1_dl", f"{DLPY} -I scripts/download_wb2_era5.py --out_dir {E5DIR} --vars total_precipitation_6hr,total_column_water_vapour "
  f"--hours all --workers 96", f"{E5DIR}/download_done_6h.json", gpu="cpu")
for g in GRIDS:
    R = f"{REG}/{g}"
    pre = ("D_prep",) if g == "djk" else ()
    q(f"E1_{g}_win", f"{PY} -I r15/build_day_windows.py --cache_dir {R} --era5_dir {E5DIR} --offsets={','.join(map(str, OFFS))} "
      f"--diag_out {RES}/EB1win_{g}.json > {LOG}/E1_{g}_win.log 2>&1", f"{RES}/EB1win_{g}.json", gpu="cpu", after=("E1_dl",) + pre)
    names, tabs = [], []
    for E in OFFS:
        tag = f"e{E:+03d}"
        nm = f"E1_{g}_{tag}"
        q(nm, f"mkdir -p {R}/r15 && {PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} {DEC} --sat_files e5pr_{tag}.npy,e5tcwv_{tag}.npy "
          f"--sat_lag 0 --sat_windows 1 --seeds 0,1,2 --out r15/eb1_{tag}.npz", f"{R}/r15/eb1_{tag}.npz", mem=4,
          after=(f"E1_{g}_win",) + (("D_mos",) if g == "djk" else ()))
        names.append(nm)
        tabs.append(f"r15/eb1_{tag}.npz")
    q(f"E1_{g}_score", f"{PY} -I scripts/score_dense_val.py --cache_dir {R} --era5_table {E5} --tables simple_terrain.npz,{','.join(tabs)} "
      f"--ref simple_terrain.npz --out {RES}/EB1_{g}.json > {LOG}/EB1_{g}.log 2>&1", f"{RES}/EB1_{g}.json", gpu="cpu",
      after=tuple(names) + (("D_simple",) if g == "djk" else ()))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v68c_eb1.txt")
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
print(out, len(lines) - 1, "jobs")
