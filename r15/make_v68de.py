# v68d (R15 EA1, paper A): fusion order and staging, and v68e (R15 EB3, paper B): satellites under a gauge outage.
# Validation only. Criteria are written in exp_record/R15 before the results.
import os

ROOT = "/root/autodl-tmp/TimeDART"
PY = "/root/miniconda3/bin/python"
G = "/root/autodl-tmp/gefs_r2"
REG = f"{ROOT}/data/regions"
RES = f"{ROOT}/results/r15"
LOG = f"{ROOT}/logs/r15"
REGIONS = ["hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
CNN = "--clim_file clim_norm_tele3.npz --width 64 --dropout 0.3 --days 1 --seeds 0,1,2,3,4,5,6,7,8,9"
DECA = f"--fit_ratio 0.7 --gefs_dir {G} --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1"


def writer():
    lines = []

    def q(name, cmd, done, mem=None, gpu=None, after=()):
        s = name
        if mem:
            s += f" @mem={mem}"
        if gpu:
            s += f" @gpu={gpu}"
        if after:
            s += " @after=" + ",".join(after)
        s += f" @done={done} cd code && mkdir -p {RES} {LOG} && {cmd}"
        lines.append(s)
    return lines, q


# ---------------- v68d: EA1 on the paper-A grids
lines, q = writer()
lines.append("# v68d R15 EA1: staged (LSRF) vs swapped vs joint training of the two learned terms; validation only")
grids = {"hjbasin": (f"{ROOT}/data/grid_cache_finetune", "era5cnn_tele3_mix.npz")}
grids.update({g: (f"{REG}/{g}", "era5cnn_tele3.npz") for g in REGIONS})
for g, (R, E5) in grids.items():
    p = f"EA1_{g}_"
    q(p + "o1g_re", f"mkdir -p {R}/r15 && {PY} scripts/build_era5_cnn_prior.py --cache_dir {R} {CNN} --origins_table gefs_mos_full.npz "
      f"--out r15/era5cnn_o1g.npz", f"{R}/r15/era5cnn_o1g.npz", mem=4)
    q(p + "o1g_dec", f"{PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} {DECA} --era5_table r15/era5cnn_o1g.npz --seeds 0,1,2 "
      f"--out r15/ea1_o1g_dec.npz", f"{R}/r15/ea1_o1g_dec.npz", mem=4, after=(p + "o1g_re",))
    q(p + "o4g_dec", f"mkdir -p {R}/r15 && {PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} {DECA} --era5_table '' --seeds 0,1,2 "
      f"--out r15/ea1_o4g_dec.npz", f"{R}/r15/ea1_o4g_dec.npz", mem=4)
    q(p + "o4g_re", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} {CNN} --prior_table r15/ea1_o4g_dec.npz "
      f"--out r15/era5cnn_o4g.npz", f"{R}/r15/era5cnn_o4g.npz", mem=4, after=(p + "o4g_dec",))
    q(p + "o5g", f"mkdir -p {R}/r15 && {PY} -I r15/joint_fusion.py --cache_dir {R} --gefs_dir {G} --seeds 0,1,2,3,4,5,6,7,8,9 "
      f"--out_re r15/ea1_o5g_re.npz --out_dec r15/ea1_o5g_dec.npz", f"{R}/r15/ea1_o5g_dec.npz", mem=4)
    v = (f"O1={E5}:simple_terrain.npz,O0=none:r15/ea1_o4g_dec.npz,O1g=r15/era5cnn_o1g.npz:r15/ea1_o1g_dec.npz,"
         f"O4g=r15/era5cnn_o4g.npz:r15/ea1_o4g_dec.npz,O5g=r15/ea1_o5g_re.npz:r15/ea1_o5g_dec.npz")
    q(p + "score", f"{PY} -I r15/order_score.py --cache_dir {R} --variants {v} --ref O1 --out {RES}/EA1_{g}.json > {LOG}/EA1_{g}.log 2>&1",
      f"{RES}/EA1_{g}.json", gpu="cpu", after=(p + "o1g_dec", p + "o4g_re", p + "o5g"))
here = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(here, "v68d_ea1.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
print("v68d", len(lines) - 1, "jobs")

# ---------------- v68e: EB3 on the paper-B grids
lines, q = writer()
lines.append("# v68e R15 EB3: gauge outage (no recent in-situ observations at the forecast time) with and without satellites")
for g in ["djk"] + REGIONS:
    R = f"{REG}/{g}"
    p = f"EB3_{g}_"
    zp = f"{PY} -I scripts/zero_prior_leads.py --cache_dir {R} --from_lead 1"
    q(p + "clim", f"mkdir -p {R}/r15 && {zp} --clim_file clim_norm_tele3_p14.npz --var 0 --out r15/clim_g2_a.npz && "
      f"{zp} --clim_file r15/clim_g2_a.npz --var 1 --out r15/clim_g2_b.npz && {zp} --clim_file r15/clim_g2_b.npz --var 2 --out r15/clim_g2.npz",
      f"{R}/r15/clim_g2.npz", gpu="cpu")
    q(p + "re", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} --clim_file r15/clim_g2.npz --no_local 1 --width 64 --dropout 0.3 "
      f"--days 1 --seeds 0,1,2,3,4,5,6,7,8,9 --out r15/era5cnn_g2.npz", f"{R}/r15/era5cnn_g2.npz", mem=4, after=(p + "clim",))
    dec = f"{PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} {DECA} --clim_file r15/clim_g2.npz --era5_table r15/era5cnn_g2.npz --no_obs 1"
    var = {"nosat": "--seeds 0,1,2", "rep": "--seeds 3,4,5", "sat": "--sat_files sat_sm.npy,sat_pr.npy --sat_lag 1 --seeds 0,1,2",
           "satsm": "--sat_files sat_sm.npy --sat_lag 1 --seeds 0,1,2", "satpr": "--sat_files sat_pr.npy --sat_lag 1 --seeds 0,1,2"}
    for k, arg in var.items():
        q(p + k, f"{dec} {arg} --out r15/g2_{k}.npz", f"{R}/r15/g2_{k}.npz", mem=4, after=(p + "re",))
    tabs = ",".join(f"r15/g2_{k}.npz" for k in var) + ",none"
    q(p + "score", f"{PY} -I scripts/score_dense_val.py --cache_dir {R} --clim_file r15/clim_g2.npz --era5_table r15/era5cnn_g2.npz "
      f"--tables {tabs} --ref r15/g2_nosat.npz --out {RES}/EB3_{g}.json > {LOG}/EB3_{g}.log 2>&1", f"{RES}/EB3_{g}.json", gpu="cpu",
      after=tuple(p + k for k in var))
open(os.path.join(here, "v68e_eb3.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
print("v68e", len(lines) - 1, "jobs")
